"""Read-only live PostgreSQL corpus audit and frozen manifest exporter."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
from typing import Any

import psycopg

from backend.app.core.config import settings
from backend.evals.config import (
    CHUNKS_FINAL_DIR,
    CORPUS_MANIFEST_PATH,
    eval_config,
)
from backend.evals.matching import parse_canonical_section_id

_SOURCE_IDX_RE = re.compile(r"^(\d+)_")


def _source_sort_key(source: str) -> tuple[int, str]:
    m = _SOURCE_IDX_RE.match(source)
    return (int(m.group(1)) if m else 10**9, source)


def compute_chunk_id(heading: str, content_sha1: str) -> str:
    """Match RetrieverService._doc_identity fallback format exactly."""
    digest16 = content_sha1[:16]
    clean_heading = heading.strip()
    return f"{clean_heading}#{digest16}" if clean_heading else digest16


def _summarize_lengths(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {"count": 0, "min": 0, "median": 0, "mean": 0.0, "max": 0, "total_chars": 0}
    return {
        "count": len(lengths),
        "min": min(lengths),
        "median": int(statistics.median(lengths)),
        "mean": round(statistics.mean(lengths), 2),
        "max": max(lengths),
        "total_chars": sum(lengths),
    }


def _reconstruct_toc_records(raw_rows: list[tuple[str, str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Order rows by 0000_..4017_ source prefix and reconstruct TOC stack."""
    ordered = sorted(
        raw_rows,
        key=lambda r: _source_sort_key(str((r[2] or {}).get("source") or "")),
    )

    stack: list[tuple[int, str, str]] = []  # (level, heading, source)
    records: list[dict[str, Any]] = []

    for order_idx, (langchain_id, content, meta) in enumerate(ordered):
        meta = meta or {}
        source = str(meta.get("source") or "")
        heading = str(meta.get("heading") or "").strip()
        level = int(meta.get("level") or 0)

        while stack and stack[-1][0] >= level:
            stack.pop()

        parent_source = stack[-1][2] if stack else None
        toc_path = " > ".join([item[1] for item in stack] + [heading])
        stack.append((level, heading, source))

        content_bytes = content.encode("utf-8")
        content_sha1 = hashlib.sha1(content_bytes).hexdigest()
        chunk_id = compute_chunk_id(heading, content_sha1)
        char_len = len(content)
        canonical_section_id = parse_canonical_section_id(heading, toc_path=toc_path)

        records.append(
            {
                "toc_order": order_idx,
                "langchain_id": str(langchain_id),
                "source": source,
                "heading": heading,
                "level": level,
                "parent_source": parent_source,
                "toc_path": toc_path,
                "canonical_section_id": canonical_section_id,
                "content_sha1": content_sha1,
                "chunk_id": chunk_id,
                "char_len": char_len,
                "is_mega_chunk": char_len > eval_config.mega_chunk_char_threshold,
                "is_huge_chunk": char_len > eval_config.huge_chunk_char_threshold,
                "is_micro_chunk": char_len < eval_config.micro_chunk_char_threshold,
            }
        )

    return records


def audit_chunks_final(chunks_dir: Path = CHUNKS_FINAL_DIR) -> dict[str, Any]:
    """Compute summary parity statistics for on-disk chunks_final/ JSON files."""
    if not chunks_dir.exists():
        return {"exists": False, "file_count": 0}

    files = sorted(chunks_dir.glob("*.json"))
    lengths: list[int] = []
    levels: Counter[int] = Counter()
    headings: list[str] = []
    canonical_parsed = 0
    mega_count = 0
    huge_count = 0
    micro_count = 0
    numeric_rejected = 0

    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        content = str(data.get("content") or "")
        heading = str(data.get("heading") or "").strip()
        level = int(data.get("level") if data.get("level") is not None else -1)
        char_len = len(content)

        lengths.append(char_len)
        levels[level] += 1
        headings.append(heading)
        if char_len > eval_config.mega_chunk_char_threshold:
            mega_count += 1
        if char_len > eval_config.huge_chunk_char_threshold:
            huge_count += 1
        if char_len < eval_config.micro_chunk_char_threshold:
            micro_count += 1

        sec_id = parse_canonical_section_id(heading, toc_path=None)
        if sec_id is not None:
            canonical_parsed += 1
        elif heading and heading[0].isdigit():
            numeric_rejected += 1

    heading_counts = Counter(headings)
    duplicate_headings = sum(1 for c in heading_counts.values() if c > 1)

    return {
        "exists": True,
        "path": str(chunks_dir),
        "file_count": len(files),
        "level_distribution": {str(k): levels[k] for k in sorted(levels)},
        "char_len_stats": _summarize_lengths(lengths),
        "mega_chunk_count": mega_count,
        "huge_chunk_count": huge_count,
        "micro_chunk_count": micro_count,
        "unique_headings": len(heading_counts),
        "duplicate_headings": duplicate_headings,
        "canonical_parsed_without_toc": canonical_parsed,
        "rejected_numeric_artifact_headings": numeric_rejected,
    }


def fetch_live_pg_docs(
    pg_conn_str: str | None = None,
    table_name: str | None = None,
) -> list[tuple[str, str, dict[str, Any]]]:
    """Read-only SELECT of all rows from pg_docs_topicwise."""
    conn_str = pg_conn_str or settings.pg_connection_string
    tbl = table_name or settings.table_name
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tbl):
        raise ValueError(f"Invalid table_name: {tbl!r}")

    query = (
        f"SELECT langchain_id::text, content, langchain_metadata "
        f"FROM {tbl}"
    )
    with psycopg.connect(
        conn_str,
        options="-c default_transaction_read_only=on",
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            return list(cur.fetchall())


def build_live_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize live DB corpus records."""
    lengths = [r["char_len"] for r in records]
    levels = Counter(r["level"] for r in records)
    mega_chunks = [
        {
            "source": r["source"],
            "heading": r["heading"],
            "char_len": r["char_len"],
            "canonical_section_id": r["canonical_section_id"],
        }
        for r in records
        if r["is_mega_chunk"]
    ]
    canon_ids = [r["canonical_section_id"] for r in records if r["canonical_section_id"]]
    canon_dups = {k: v for k, v in Counter(canon_ids).items() if v > 1}

    return {
        "row_count": len(records),
        "unique_sources": len({r["source"] for r in records}),
        "unique_headings": len({r["heading"] for r in records}),
        "unique_chunk_ids": len({r["chunk_id"] for r in records}),
        "unique_content_sha1s": len({r["content_sha1"] for r in records}),
        "canonical_section_parsed_count": len(canon_ids),
        "canonical_section_null_count": len(records) - len(canon_ids),
        "canonical_section_unique_count": len(set(canon_ids)),
        "canonical_section_collision_count": len(canon_dups),
        "level_distribution": {str(k): levels[k] for k in sorted(levels)},
        "char_len_stats": _summarize_lengths(lengths),
        "mega_chunk_count": len(mega_chunks),
        "mega_chunks": sorted(mega_chunks, key=lambda x: x["char_len"], reverse=True),
        "huge_chunk_count": sum(1 for r in records if r["is_huge_chunk"]),
        "micro_chunk_count": sum(1 for r in records if r["is_micro_chunk"]),
    }


def export_corpus_manifest(
    output_path: Path = CORPUS_MANIFEST_PATH,
    *,
    pg_conn_str: str | None = None,
    table_name: str | None = None,
    chunks_final_dir: Path = CHUNKS_FINAL_DIR,
) -> dict[str, Any]:
    """Audit live DB + chunks_final parity and write corpus_manifest.json."""
    raw_rows = fetch_live_pg_docs(pg_conn_str=pg_conn_str, table_name=table_name)
    records = _reconstruct_toc_records(raw_rows)
    live_summary = build_live_summary(records)
    chunks_final_summary = audit_chunks_final(chunks_final_dir)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_database": settings.postgres_db,
        "source_table": table_name or settings.table_name,
        "summary": {
            "live_db": live_summary,
            "chunks_final_parity": chunks_final_summary,
            "row_delta_live_minus_chunks_final": (
                live_summary["row_count"] - chunks_final_summary.get("file_count", 0)
            ),
        },
        "records": records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load_corpus_manifest(path: Path = CORPUS_MANIFEST_PATH) -> dict[str, Any]:
    """Load a previously exported corpus_manifest.json."""
    return json.loads(path.read_text(encoding="utf-8"))


def build_manifest_indexes(
    manifest: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build ``(by_chunk_id, by_source)`` lookup dicts from a loaded manifest."""
    records = manifest.get("records", [])
    by_chunk_id = {str(r["chunk_id"]): r for r in records if r.get("chunk_id")}
    by_source = {str(r["source"]): r for r in records if r.get("source")}
    return by_chunk_id, by_source


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only audit of live pg_docs_topicwise and export corpus_manifest.json"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CORPUS_MANIFEST_PATH,
        help="Output path for corpus_manifest.json",
    )
    args = parser.parse_args()
    manifest = export_corpus_manifest(output_path=args.output)
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
