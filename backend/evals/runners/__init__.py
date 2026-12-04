"""Shared utilities for PostgreSQL 18 RAG evaluation runners."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from backend.evals.config import CORPUS_MANIFEST_PATH, REPORTS_DIR, eval_config
from backend.evals.corpus_audit import build_manifest_indexes, load_corpus_manifest
from backend.evals.retrieval_metrics import QueryRetrievalMetrics
from backend.evals.stats import (
    benjamini_hochberg,
    fisher_paired_randomization_test,
    paired_bootstrap_ci,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts, skipping blank lines."""
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} of {path} must be a JSON object")
            records.append(obj)
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> Path:
    """Write an iterable of dicts as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def load_dataset(
    path: Path,
    *,
    split: str | None = None,
    strata: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load golden dataset JSONL with optional split, stratum, and limit filtering."""
    records = load_jsonl(path)
    if split and split != "all":
        records = [r for r in records if str(r.get("split") or "") == split]
    if strata:
        allowed = set(strata)
        records = [r for r in records if str(r.get("stratum") or "") in allowed]
    if limit is not None and limit > 0:
        records = records[:limit]
    return records


def load_manifest_lookup(
    manifest_path: Path = CORPUS_MANIFEST_PATH,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load (by_chunk_id, by_source) indexes from corpus_manifest.json if present."""
    if not manifest_path.exists():
        return {}, {}
    manifest = load_corpus_manifest(manifest_path)
    return build_manifest_indexes(manifest)


def format_history_str(conversation_history: Any) -> str:
    """Convert dataset conversation_history into SessionMemory-compatible text."""
    if not conversation_history:
        return ""
    if isinstance(conversation_history, str):
        return conversation_history.strip()
    if not isinstance(conversation_history, Sequence):
        return ""

    lines: list[str] = []
    for turn in conversation_history:
        if isinstance(turn, str):
            if turn.strip():
                lines.append(turn.strip())
            continue
        if not isinstance(turn, dict):
            continue
        if "role" in turn and "content" in turn:
            role_raw = str(turn.get("role") or "user").strip().lower()
            role = "Assistant" if role_raw in {"assistant", "ai", "model"} else "User"
            content = str(turn.get("content") or "").strip()
            if content:
                lines.append(f"{role}: {content}")
        else:
            if turn.get("user"):
                lines.append(f"User: {str(turn['user']).strip()}")
            if turn.get("assistant"):
                lines.append(f"Assistant: {str(turn['assistant']).strip()}")
    return "\n".join(lines)


def latency_percentiles(values: Sequence[float]) -> dict[str, float]:
    """Compute count, mean, p50, p95, p99, max for latency values in ms."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": len(clean),
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def build_metric_cis(
    per_query: Sequence[QueryRetrievalMetrics],
    session_group_by_qid: dict[str, str],
    metric_names: Sequence[str],
    *,
    baseline_per_query: dict[str, dict[str, float]] | None = None,
    n_resamples: int = eval_config.bootstrap_resamples,
    seed: int = eval_config.bootstrap_seed,
) -> dict[str, Any]:
    """Compute 95% cluster bootstrap CIs (and paired delta + Fisher + BH-FDR vs baseline)."""
    q_ans = [q for q in per_query if q.in_q_ans]
    out: dict[str, Any] = {}
    delta_entries: list[tuple[str, float]] = []

    for metric in metric_names:
        aligned_a: list[float] = []
        aligned_b: list[float] = []
        gids: list[str] = []
        for q in q_ans:
            if metric not in q.metrics:
                continue
            val_a = float(q.metrics[metric])
            if baseline_per_query is not None:
                b_metrics = baseline_per_query.get(q.query_id)
                if b_metrics is None or metric not in b_metrics:
                    continue
                aligned_b.append(float(b_metrics[metric]))
            aligned_a.append(val_a)
            gids.append(session_group_by_qid.get(q.query_id, q.query_id))

        if not aligned_a:
            continue

        if baseline_per_query is not None and aligned_b:
            boot = paired_bootstrap_ci(
                aligned_a,
                aligned_b,
                session_group_ids=gids,
                n_resamples=n_resamples,
                seed=seed,
            )
            rand = fisher_paired_randomization_test(
                aligned_a,
                aligned_b,
                session_group_ids=gids,
                n_resamples=min(eval_config.randomization_resamples, max(1000, n_resamples * 2)),
                seed=seed,
            )
            entry: dict[str, Any] = {
                "n_items": boot.n_items,
                "n_clusters": boot.n_clusters,
                "mean": round(boot.mean_a, 6),
                "ci95": [round(boot.ci_a[0], 6), round(boot.ci_a[1], 6)],
                "baseline_mean": round(boot.mean_b or 0.0, 6),
                "baseline_ci95": [
                    round((boot.ci_b or (0.0, 0.0))[0], 6),
                    round((boot.ci_b or (0.0, 0.0))[1], 6),
                ],
                "delta_mean": round(boot.mean_delta or 0.0, 6),
                "delta_ci95": [
                    round((boot.ci_delta or (0.0, 0.0))[0], 6),
                    round((boot.ci_delta or (0.0, 0.0))[1], 6),
                ],
                "p_value": round(rand.p_value, 6),
            }
            delta_entries.append((metric, rand.p_value))
        else:
            boot = paired_bootstrap_ci(
                aligned_a,
                session_group_ids=gids,
                n_resamples=n_resamples,
                seed=seed,
            )
            entry = {
                "n_items": boot.n_items,
                "n_clusters": boot.n_clusters,
                "mean": round(boot.mean_a, 6),
                "ci95": [round(boot.ci_a[0], 6), round(boot.ci_a[1], 6)],
            }
        out[metric] = entry

    if delta_entries:
        fdr = benjamini_hochberg([p for _, p in delta_entries], q=eval_config.fdr_q)
        for idx, (metric, _) in enumerate(delta_entries):
            out[metric]["fdr_adjusted_p"] = round(fdr.adjusted_p_values[idx], 6)
            out[metric]["fdr_significant"] = fdr.rejected[idx]

    return out


def write_json_report(
    report: dict[str, Any],
    output_path: Path | None,
    *,
    prefix: str,
    reports_dir: Path = REPORTS_DIR,
) -> Path:
    """Persist an evaluation report JSON file under backend/evals/reports/ by default."""
    if output_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = reports_dir / f"{prefix}_{stamp}.json"
    else:
        target = output_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
