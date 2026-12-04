"""Canonical PG18 section parsing, RelevantGroup OR/AND matching, and fixed-rank dedup."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Sequence

# False-positive numeric artifact patterns from chunks_final/
_IPV4_RE = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.(?:\d{1,3}|\*)(?:/\d+)?(?:\s|$)")
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}(?:\.|\s|$)")
_BARE_NUM_OR_VERSION_RE = re.compile(r"^\d+(?:\.\d+)*\.?$")
_BARE_SINGLE_NUM_PROSE_RE = re.compile(r"^\d+\.\s+")

# Genuine PG18 heading patterns
_CHAPTER_RE = re.compile(r"^Chapter\s+(\d{1,2})\.\s+\S")
_APPENDIX_RE = re.compile(r"^Appendix\s+([A-Z])\.\s+\S")
_PART_RE = re.compile(r"^Part\s+([IVX]+)\.\s+\S")
_MULTI_NUM_SECTION_RE = re.compile(
    r"^(?:Chapter\s+)?(\d{1,2}(?:\.\d+){1,4})\.?\s+[\"'\u201c\u2018]?[A-Za-z]"
)
_APPENDIX_SECTION_RE = re.compile(
    r"^([A-Z](?:\.\d+){1,5})\.?\s+[\"'\u201c\u2018]?[A-Za-z0-9]"
)
_PREFACE_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+\S")

_REF_CATEGORIES = frozenset(
    {
        "SQL Commands",
        "PostgreSQL Client Applications",
        "PostgreSQL Server Applications",
    }
)


def _slugify(text: str) -> str:
    """Normalize a PG18 reference title into a deterministic ASCII-safe slug."""
    cleaned = re.sub(r"[^\w\s.-]", "", text.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned.strip("_") or "section"


def _parse_direct_heading(heading: str, *, in_preface: bool = False) -> str | None:
    """Parse canonical section ID solely from a heading (ignoring parent context)."""
    h = heading.strip()
    if not h or "\n" in h or "\r" in h:
        return None

    # Reject chunks_final/ numeric artifacts (IPv4s, years, bare version literals)
    if _IPV4_RE.match(h) or _YEAR_RE.match(h) or _BARE_NUM_OR_VERSION_RE.match(h):
        return None

    if h == "Preface":
        return "preface"
    if h == "Bibliography":
        return "bibliography"
    if h == "Index":
        return "index"

    if in_preface:
        m_pref = _PREFACE_NUM_RE.match(h)
        if m_pref:
            return f"preface:{m_pref.group(1)}"

    m_part = _PART_RE.match(h)
    if m_part:
        return f"part:{m_part.group(1)}"

    m_chap = _CHAPTER_RE.match(h)
    if m_chap:
        return f"ch:{int(m_chap.group(1))}"

    m_app = _APPENDIX_RE.match(h)
    if m_app:
        return f"app:{m_app.group(1)}"

    m_app_sec = _APPENDIX_SECTION_RE.match(h)
    if m_app_sec:
        return m_app_sec.group(1)

    m_num = _MULTI_NUM_SECTION_RE.match(h)
    if m_num:
        sec = m_num.group(1)
        parts = [int(p) for p in sec.split(".")]
        # PG18 chapters span 1..70 and sections never use .0 sub-numbers (rejects 10.0.0.1 etc.)
        if 1 <= parts[0] <= 80 and 0 not in parts:
            return sec
        return None

    # Reject bare single-number list prose (e.g. "1. The name of the table")
    if _BARE_SINGLE_NUM_PROSE_RE.match(h):
        return None

    return None


def parse_canonical_section_id(
    heading: str,
    toc_path: str | None = None,
) -> str | None:
    """Parse canonical PG18 section ID from heading and optional TOC breadcrumb.

    Examples:
        - "11.8. Partial Indexes" -> "11.8"
        - "Chapter 13. Concurrency Control" -> "ch:13"
        - "E.1.3.1. Overview" -> "E.1.3.1"
        - "Description" under "Part VI. Reference > SQL Commands > CREATE INDEX" -> "ref:CREATE_INDEX#Description"
        - "1. The name of the table" -> None (chunks_final list prose artifact)
        - "192.168.1.1" -> None (IPv4 artifact)
        - "1992" -> None (year artifact)
    """
    h = (heading or "").strip()
    if not h or "\n" in h or "\r" in h:
        return None

    parts = [p.strip() for p in toc_path.split(" > ") if p.strip()] if toc_path else []
    in_preface = bool(parts and parts[0] == "Preface")

    direct = _parse_direct_heading(h, in_preface=in_preface)
    if direct is not None:
        return direct

    # Reject chunks_final numeric artifacts before attempting TOC parent fallback
    if (
        _IPV4_RE.match(h)
        or _YEAR_RE.match(h)
        or _BARE_NUM_OR_VERSION_RE.match(h)
        or _BARE_SINGLE_NUM_PROSE_RE.match(h)
    ):
        return None

    if not parts:
        return None

    # Part VI. Reference -> SQL Commands / Client Apps / Server Apps
    if parts[0] == "Part VI. Reference":
        if len(parts) == 2 and parts[1] in _REF_CATEGORIES:
            return f"ref:{_slugify(parts[1])}"
        if len(parts) >= 3 and parts[1] in _REF_CATEGORIES:
            base = f"ref:{_slugify(parts[2])}"
            if len(parts) == 3:
                return base
            sub_slug = "/".join(_slugify(p) for p in parts[3:])
            return f"{base}#{sub_slug}"

    # Chapter 34.14 Embedded SQL Commands (ECPG)
    if any(p.startswith("34.14.") for p in parts[:-1]):
        idx = next(i for i, p in enumerate(parts) if p.startswith("34.14."))
        if len(parts) > idx + 1:
            cmd = _slugify(parts[idx + 1])
            if len(parts) == idx + 2:
                return f"ecpg:{cmd}"
            sub_slug = "/".join(_slugify(p) for p in parts[idx + 2 :])
            return f"ecpg:{cmd}#{sub_slug}"

    # Appendix G.1 / G.2 Additional Supplied Programs
    for idx, p in enumerate(parts[:-1]):
        if p.startswith("G.1.") or p.startswith("G.2."):
            if len(parts) > idx + 1:
                app = _slugify(parts[idx + 1])
                if len(parts) == idx + 2:
                    return f"ref:{app}"
                sub_slug = "/".join(_slugify(sub) for sub in parts[idx + 2 :])
                return f"ref:{app}#{sub_slug}"

    # Fallback: attach unnumbered subheading to nearest canonical ancestor
    anc_in_preface = parts[0] == "Preface"
    for idx in range(len(parts) - 2, -1, -1):
        anc_id = _parse_direct_heading(parts[idx], in_preface=anc_in_preface)
        if anc_id is not None:
            sub_slug = "/".join(_slugify(sub) for sub in parts[idx + 1 :])
            return f"{anc_id}#{sub_slug}"

    return None


def is_section_child(child_sec: str, parent_sec: str) -> bool:
    """Return True if ``child_sec`` is strictly nested under ``parent_sec`` in PG18 TOC."""
    if not child_sec or not parent_sec or child_sec == parent_sec:
        return False

    # Chapter parent: "ch:11" -> "11.8", "11.8.1", "ch:11#..."
    if parent_sec.startswith("ch:"):
        chap_num = parent_sec[3:]
        return (
            child_sec == chap_num
            or child_sec.startswith(f"{chap_num}.")
            or child_sec.startswith(f"{parent_sec}#")
        )

    # Appendix parent: "app:E" -> "E.1", "E.1.3.1", "app:E#..."
    if parent_sec.startswith("app:"):
        letter = parent_sec[4:]
        return (
            child_sec.startswith(f"{letter}.")
            or child_sec.startswith(f"{parent_sec}#")
        )

    # Sub-slug or dotted child hierarchy
    return (
        child_sec.startswith(f"{parent_sec}.")
        or child_sec.startswith(f"{parent_sec}#")
        or (
            "#" in parent_sec
            and child_sec.startswith(f"{parent_sec}/")
        )
    )


@dataclass(frozen=True)
class RelevantGroup:
    """A single logical evidence group (OR-equivalence class) for a query."""

    group_id: str
    grade: int = 3
    match_mode: str = "any"
    chunk_ids: tuple[str, ...] = ()
    canonical_sections: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    content_sha1s: tuple[str, ...] = ()
    toc_paths: tuple[str, ...] = ()
    exact_chunk_only: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RelevantGroup:
        return cls(
            group_id=str(data["group_id"]),
            grade=int(data.get("grade", 3)),
            match_mode=str(data.get("match_mode", "any")),
            chunk_ids=tuple(str(x) for x in data.get("chunk_ids", ())),
            canonical_sections=tuple(str(x) for x in data.get("canonical_sections", ())),
            sources=tuple(str(x) for x in data.get("sources", ())),
            content_sha1s=tuple(str(x) for x in data.get("content_sha1s", ())),
            toc_paths=tuple(str(x) for x in data.get("toc_paths", ())),
            exact_chunk_only=bool(data.get("exact_chunk_only", False)),
        )


@dataclass(frozen=True)
class CandidateRef:
    """Normalized representation of a retrieved chunk for matching."""

    chunk_id: str
    source: str = ""
    content_sha1: str = ""
    heading: str = ""
    toc_path: str | None = None
    canonical_section_id: str | None = None
    is_mega_chunk: bool = False

    @classmethod
    def from_any(
        cls,
        item: CandidateRef | dict[str, Any] | str,
        manifest_by_chunk_id: dict[str, dict[str, Any]] | None = None,
        manifest_by_source: dict[str, dict[str, Any]] | None = None,
    ) -> CandidateRef:
        if isinstance(item, CandidateRef):
            cand = item
        elif isinstance(item, str):
            row = (manifest_by_chunk_id or {}).get(item) or (manifest_by_source or {}).get(item)
            if row is not None:
                cand = cls(
                    chunk_id=str(row.get("chunk_id", item)),
                    source=str(row.get("source", "")),
                    content_sha1=str(row.get("content_sha1", "")),
                    heading=str(row.get("heading", "")),
                    toc_path=row.get("toc_path"),
                    canonical_section_id=row.get("canonical_section_id"),
                    is_mega_chunk=bool(row.get("is_mega_chunk", False)),
                )
            else:
                heading = item.rsplit("#", 1)[0] if "#" in item else ""
                cand = cls(chunk_id=item, heading=heading)
        else:
            cid = str(item.get("chunk_id") or "")
            src = str(item.get("source") or "")
            row = None
            if cid and manifest_by_chunk_id:
                row = manifest_by_chunk_id.get(cid)
            if row is None and src and manifest_by_source:
                row = manifest_by_source.get(src)
            merged = {**(row or {}), **item}
            heading = str(merged.get("heading") or merged.get("title") or "")
            toc_path = merged.get("toc_path")
            canonical = merged.get("canonical_section_id")
            if canonical is None and heading:
                canonical = parse_canonical_section_id(heading, toc_path=toc_path)
            char_len = merged.get("char_len")
            is_mega = bool(
                merged.get("is_mega_chunk")
                or (isinstance(char_len, int) and char_len > 100_000)
            )
            cand = cls(
                chunk_id=cid or str(merged.get("chunk_id") or src),
                source=src or str(merged.get("source") or ""),
                content_sha1=str(merged.get("content_sha1") or ""),
                heading=heading,
                toc_path=toc_path,
                canonical_section_id=canonical,
                is_mega_chunk=is_mega,
            )

        if cand.canonical_section_id is None and cand.heading:
            return CandidateRef(
                chunk_id=cand.chunk_id,
                source=cand.source,
                content_sha1=cand.content_sha1,
                heading=cand.heading,
                toc_path=cand.toc_path,
                canonical_section_id=parse_canonical_section_id(
                    cand.heading, toc_path=cand.toc_path
                ),
                is_mega_chunk=cand.is_mega_chunk,
            )
        return cand


@dataclass(frozen=True)
class RankedMatch:
    """Per-rank match result preserving fixed rank index 1..m."""

    rank: int
    chunk_id: str
    matched_group_id: str | None
    match_type: str  # "exact" | "child" | "parent" | "none"
    raw_rel: int
    dedup_rel: int


def match_candidate_to_group(
    candidate: CandidateRef,
    group: RelevantGroup,
) -> tuple[int, str]:
    """Score a single candidate against one RelevantGroup.

    Returns ``(grade, match_type)`` where ``match_type`` is one of
    ``"exact"``, ``"child"``, ``"parent"``, or ``"none"``.
    """
    if group.grade <= 0:
        return 0, "none"

    # 1. Exact identity match (snapshot chunk_id, source, or content_sha1)
    if (
        (candidate.chunk_id and candidate.chunk_id in group.chunk_ids)
        or (candidate.source and candidate.source in group.sources)
        or (candidate.content_sha1 and candidate.content_sha1 in group.content_sha1s)
    ):
        return group.grade, "exact"

    if group.exact_chunk_only:
        return 0, "none"

    cand_sec = candidate.canonical_section_id
    if cand_sec and group.canonical_sections:
        if cand_sec in group.canonical_sections:
            return group.grade, "exact"

        # Mega chunks (>100k chars) never receive parent/child promotion credit.
        if not candidate.is_mega_chunk:
            for target_sec in group.canonical_sections:
                if is_section_child(cand_sec, target_sec):
                    return min(group.grade, 2), "child"
            for target_sec in group.canonical_sections:
                if is_section_child(target_sec, cand_sec):
                    return min(group.grade, 2), "parent"

    # Optional TOC breadcrumb containment fallback when canonical_section_id is absent
    if (
        candidate.toc_path
        and group.toc_paths
        and not candidate.is_mega_chunk
    ):
        for target_toc in group.toc_paths:
            if candidate.toc_path == target_toc:
                return group.grade, "exact"
            if candidate.toc_path.startswith(f"{target_toc} > "):
                return min(group.grade, 2), "child"
            if target_toc.startswith(f"{candidate.toc_path} > "):
                return min(group.grade, 2), "parent"

    return 0, "none"


def evaluate_ranked_matches(
    ranked_candidates: Sequence[CandidateRef | dict[str, Any] | str],
    relevant_groups: Iterable[RelevantGroup | dict[str, Any]],
    *,
    manifest_by_chunk_id: dict[str, dict[str, Any]] | None = None,
    manifest_by_source: dict[str, dict[str, Any]] | None = None,
) -> list[RankedMatch]:
    """Match a ranked list against RelevantGroups with fixed-rank dedup anti-inflation.

    For each 1-indexed rank ``i``:
    - ``raw_rel`` is the relevance grade of the best matching group for item ``d_i``.
    - ``dedup_rel`` equals ``raw_rel`` on the first occurrence of ``group_id``
      in ranks ``1..i`` and ``0`` on subsequent occurrences of that ``group_id``
      (without shifting rank indices).
    """
    groups = [
        g if isinstance(g, RelevantGroup) else RelevantGroup.from_dict(g)
        for g in relevant_groups
    ]
    seen_groups: set[str] = set()
    results: list[RankedMatch] = []

    for rank_idx, item in enumerate(ranked_candidates, start=1):
        cand = CandidateRef.from_any(
            item,
            manifest_by_chunk_id=manifest_by_chunk_id,
            manifest_by_source=manifest_by_source,
        )
        matches: list[tuple[int, int, int, str, str]] = []
        for g in groups:
            grade, mtype = match_candidate_to_group(cand, g)
            if grade > 0:
                # Prefer unseen groups first, then higher grade, then exact > child > parent
                unseen_priority = 1 if g.group_id not in seen_groups else 0
                type_priority = {"exact": 3, "child": 2, "parent": 1}.get(mtype, 0)
                matches.append((unseen_priority, grade, type_priority, g.group_id, mtype))

        if not matches:
            results.append(
                RankedMatch(
                    rank=rank_idx,
                    chunk_id=cand.chunk_id,
                    matched_group_id=None,
                    match_type="none",
                    raw_rel=0,
                    dedup_rel=0,
                )
            )
            continue

        matches.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
        _, best_grade, _, best_group_id, best_mtype = matches[0]
        if best_group_id in seen_groups:
            dedup_rel = 0
        else:
            seen_groups.add(best_group_id)
            dedup_rel = best_grade

        results.append(
            RankedMatch(
                rank=rank_idx,
                chunk_id=cand.chunk_id,
                matched_group_id=best_group_id,
                match_type=best_mtype,
                raw_rel=best_grade,
                dedup_rel=dedup_rel,
            )
        )

    return results
