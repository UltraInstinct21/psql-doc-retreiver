"""Retrieval evaluation metrics (P@k, R@k, HR@k, MRR@k, MAP@k, NDCG@k, retention, agreement)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Sequence

from backend.evals.matching import (
    CandidateRef,
    RankedMatch,
    RelevantGroup,
    evaluate_ranked_matches,
)


def precision_at_k(
    matches: Sequence[RankedMatch],
    k: int,
    *,
    mode: str = "strict_penalize_dup",
) -> float:
    """Compute Precision@k at fixed ranks 1..min(m, k) with denominator k.

    Args:
        matches: Per-rank match records from ``evaluate_ranked_matches``.
        k: Cutoff >= 1.
        mode: ``"strict_penalize_dup"`` (uses ``dedup_rel > 0``) or
              ``"lenient_p"`` (uses ``raw_rel > 0``).
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if mode not in {"strict_penalize_dup", "lenient_p"}:
        raise ValueError(f"Unsupported precision mode: {mode!r}")

    top = matches[:k]
    if mode == "strict_penalize_dup":
        hits = sum(1 for m in top if m.dedup_rel > 0)
    else:
        hits = sum(1 for m in top if m.raw_rel > 0)
    return hits / float(k)


def recall_at_k(
    matches: Sequence[RankedMatch],
    num_relevant_groups: int,
    k: int,
) -> float | None:
    """Compute Recall@k using deduplicated group hits.

    Returns ``None`` when ``num_relevant_groups <= 0`` (excluded from Q_ans).
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if num_relevant_groups <= 0:
        return None
    hits = sum(1 for m in matches[:k] if m.dedup_rel > 0)
    return hits / float(num_relevant_groups)


def hit_rate_at_k(
    matches: Sequence[RankedMatch],
    num_relevant_groups: int,
    k: int,
) -> float | None:
    """Compute HitRate@k (1.0 if at least one group hit in top k, else 0.0)."""
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if num_relevant_groups <= 0:
        return None
    return 1.0 if any(m.dedup_rel > 0 for m in matches[:k]) else 0.0


def reciprocal_rank_at_k(
    matches: Sequence[RankedMatch],
    num_relevant_groups: int,
    k: int,
) -> float | None:
    """Compute Reciprocal Rank@k (1/rank of first deduplicated hit in 1..k)."""
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if num_relevant_groups <= 0:
        return None
    for m in matches[:k]:
        if m.dedup_rel > 0:
            return 1.0 / float(m.rank)
    return 0.0


def average_precision_at_k(
    matches: Sequence[RankedMatch],
    num_relevant_groups: int,
    k: int,
) -> float | None:
    """Compute AP@k normalized by min(|R_q|, k) so AP@k stays in [0, 1]."""
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if num_relevant_groups <= 0:
        return None

    denom = min(num_relevant_groups, k)
    running_hits = 0
    prec_sum = 0.0
    for m in matches[:k]:
        if m.dedup_rel > 0:
            running_hits += 1
            prec_sum += running_hits / float(m.rank)
    return prec_sum / float(denom)


def dcg_at_k(matches: Sequence[RankedMatch], k: int) -> float:
    """Compute DCG@k using exponential gain ``(2^dedup_rel - 1) / log2(i + 1)``."""
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    dcg = 0.0
    for m in matches[:k]:
        if m.dedup_rel > 0:
            gain = (2 ** m.dedup_rel) - 1
            dcg += gain / math.log2(m.rank + 1)
    return dcg


def idcg_at_k(relevant_groups: Iterable[RelevantGroup | dict[str, Any]], k: int) -> float:
    """Compute ideal DCG@k from ground-truth group grades sorted descending."""
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    grades = sorted(
        (
            g.grade if isinstance(g, RelevantGroup) else int(g.get("grade", 3))
            for g in relevant_groups
        ),
        reverse=True,
    )
    positive_grades = [g for g in grades if g > 0][:k]
    idcg = 0.0
    for rank_idx, grade in enumerate(positive_grades, start=1):
        idcg += ((2 ** grade) - 1) / math.log2(rank_idx + 1)
    return idcg


def ndcg_at_k(
    matches: Sequence[RankedMatch],
    relevant_groups: Sequence[RelevantGroup | dict[str, Any]],
    k: int,
) -> float | None:
    """Compute NDCG@k. Returns ``None`` if ``IDCG@k == 0`` (exclude from Q_ans)."""
    idcg = idcg_at_k(relevant_groups, k)
    if idcg <= 0.0:
        return None
    return dcg_at_k(matches, k) / idcg


def recall_retention(recall_post: float | None, recall_pool: float | None) -> float | None:
    """Compute recall retention ratio ``R@5 / R@20``. Returns None if pool recall == 0."""
    if recall_post is None or recall_pool is None or recall_pool <= 0.0:
        return None
    return recall_post / recall_pool


def hard_negative_suppression_rate(
    ranked_candidates: Sequence[CandidateRef | dict[str, Any] | str],
    hard_negative_chunk_ids: Sequence[str],
    relevant_groups: Sequence[RelevantGroup | dict[str, Any]],
    *,
    top_k: int = 5,
    pool_chunk_ids: Sequence[str] | None = None,
    manifest_by_chunk_id: dict[str, dict[str, Any]] | None = None,
    manifest_by_source: dict[str, dict[str, Any]] | None = None,
) -> float | None:
    """Fraction of present hard negatives demoted below all true positives or out of top_k.

    Returns ``None`` if no hard negatives appear in ``pool_chunk_ids`` (or in
    ``ranked_candidates`` when ``pool_chunk_ids`` is omitted).
    """
    if not hard_negative_chunk_ids:
        return None

    hn_set = set(hard_negative_chunk_ids)
    ranked_refs = [
        CandidateRef.from_any(
            c,
            manifest_by_chunk_id=manifest_by_chunk_id,
            manifest_by_source=manifest_by_source,
        )
        for c in ranked_candidates
    ]
    rank_by_id: dict[str, int] = {}
    for idx, ref in enumerate(ranked_refs, start=1):
        if ref.chunk_id not in rank_by_id:
            rank_by_id[ref.chunk_id] = idx
        if ref.source and ref.source not in rank_by_id:
            rank_by_id[ref.source] = idx

    if pool_chunk_ids is not None:
        present_hns = [hn for hn in hn_set if hn in set(pool_chunk_ids)]
    else:
        present_hns = [hn for hn in hn_set if hn in rank_by_id]

    if not present_hns:
        return None

    matches = evaluate_ranked_matches(
        ranked_refs,
        relevant_groups,
        manifest_by_chunk_id=manifest_by_chunk_id,
        manifest_by_source=manifest_by_source,
    )
    tp_ranks = [m.rank for m in matches if m.raw_rel > 0]
    max_tp_rank = max(tp_ranks) if tp_ranks else None

    suppressed = 0
    for hn in present_hns:
        hn_rank = rank_by_id.get(hn)
        if hn_rank is None or hn_rank > top_k:
            suppressed += 1
        elif max_tp_rank is not None and hn_rank > max_tp_rank:
            suppressed += 1
    return suppressed / float(len(present_hns))


def kendall_tau(order_a: Sequence[str], order_b: Sequence[str]) -> float | None:
    """Compute Kendall's tau between two permutations of the exact same ID set."""
    if len(order_a) < 2 or len(order_a) != len(order_b):
        return None
    if len(set(order_a)) != len(order_a) or set(order_a) != set(order_b):
        return None

    pos_b = {ident: i for i, ident in enumerate(order_b)}
    conc = 0
    disc = 0
    for i in range(len(order_a)):
        for j in range(i + 1, len(order_a)):
            diff = pos_b[order_a[i]] - pos_b[order_a[j]]
            if diff < 0:
                conc += 1
            elif diff > 0:
                disc += 1
    denom = conc + disc
    return (conc - disc) / float(denom) if denom > 0 else None


def overlap_at_k(order_a: Sequence[str], order_b: Sequence[str], k: int) -> float:
    """Compute Jaccard overlap@k between top-k prefixes of two ranked ID lists."""
    if k <= 0:
        return 0.0
    sa = set(order_a[:k])
    sb = set(order_b[:k])
    union = sa | sb
    return len(sa & sb) / float(len(union)) if union else 0.0


@dataclass(frozen=True)
class QueryRetrievalMetrics:
    """Per-query metric bundle across requested cutoffs."""

    query_id: str
    in_q_ans: bool
    num_relevant_groups: int
    metrics: dict[str, float]


def evaluate_query_retrieval(
    query_id: str,
    ranked_candidates: Sequence[CandidateRef | dict[str, Any] | str],
    relevant_groups: Sequence[RelevantGroup | dict[str, Any]],
    *,
    cutoffs: Sequence[int] = (1, 3, 5, 20),
    hard_negative_chunk_ids: Sequence[str] = (),
    pool_chunk_ids: Sequence[str] | None = None,
    manifest_by_chunk_id: dict[str, dict[str, Any]] | None = None,
    manifest_by_source: dict[str, dict[str, Any]] | None = None,
) -> QueryRetrievalMetrics:
    """Evaluate all retrieval metrics for a single query across cutoffs."""
    groups = [
        g if isinstance(g, RelevantGroup) else RelevantGroup.from_dict(g)
        for g in relevant_groups
    ]
    positive_groups = [g for g in groups if g.grade > 0]
    if not positive_groups or idcg_at_k(positive_groups, max(cutoffs)) <= 0.0:
        return QueryRetrievalMetrics(
            query_id=query_id,
            in_q_ans=False,
            num_relevant_groups=len(positive_groups),
            metrics={},
        )

    matches = evaluate_ranked_matches(
        ranked_candidates,
        positive_groups,
        manifest_by_chunk_id=manifest_by_chunk_id,
        manifest_by_source=manifest_by_source,
    )
    num_rel = len(positive_groups)
    out: dict[str, float] = {}

    for k in cutoffs:
        out[f"P@{k}_strict"] = precision_at_k(matches, k, mode="strict_penalize_dup")
        out[f"P@{k}_lenient"] = precision_at_k(matches, k, mode="lenient_p")

        r = recall_at_k(matches, num_rel, k)
        hr = hit_rate_at_k(matches, num_rel, k)
        rr = reciprocal_rank_at_k(matches, num_rel, k)
        ap = average_precision_at_k(matches, num_rel, k)
        ndcg = ndcg_at_k(matches, positive_groups, k)

        if r is not None:
            out[f"Recall@{k}"] = r
        if hr is not None:
            out[f"HitRate@{k}"] = hr
        if rr is not None:
            out[f"MRR@{k}"] = rr
        if ap is not None:
            out[f"MAP@{k}"] = ap
        if ndcg is not None:
            out[f"NDCG@{k}"] = ndcg

    if "Recall@5" in out and "Recall@20" in out:
        ret = recall_retention(out["Recall@5"], out["Recall@20"])
        if ret is not None:
            out["RecallRetention@5/20"] = ret

    if hard_negative_chunk_ids:
        hn_supp = hard_negative_suppression_rate(
            ranked_candidates,
            hard_negative_chunk_ids,
            positive_groups,
            top_k=5 if 5 in cutoffs else cutoffs[0],
            pool_chunk_ids=pool_chunk_ids,
            manifest_by_chunk_id=manifest_by_chunk_id,
            manifest_by_source=manifest_by_source,
        )
        if hn_supp is not None:
            out["HardNegSuppression@5"] = hn_supp

    return QueryRetrievalMetrics(
        query_id=query_id,
        in_q_ans=True,
        num_relevant_groups=num_rel,
        metrics=out,
    )


def aggregate_retrieval_metrics(
    per_query: Sequence[QueryRetrievalMetrics],
) -> dict[str, Any]:
    """Mean-aggregate per-query metrics over answerable queries (Q_ans)."""
    q_ans = [q for q in per_query if q.in_q_ans]
    excluded = len(per_query) - len(q_ans)

    metric_names: list[str] = []
    seen_names: set[str] = set()
    for q in q_ans:
        for name in q.metrics:
            if name not in seen_names:
                seen_names.add(name)
                metric_names.append(name)

    means: dict[str, float] = {}
    counts: dict[str, int] = {}
    for name in metric_names:
        vals = [q.metrics[name] for q in q_ans if name in q.metrics]
        if vals:
            means[name] = sum(vals) / float(len(vals))
            counts[name] = len(vals)

    # Macro recall retention ratio if both Recall@5 and Recall@20 are present
    if "Recall@5" in means and "Recall@20" in means and means["Recall@20"] > 0.0:
        means["MacroRecallRetention@5/20"] = means["Recall@5"] / means["Recall@20"]

    return {
        "total_queries": len(per_query),
        "q_ans_count": len(q_ans),
        "excluded_count": excluded,
        "means": means,
        "counts": counts,
    }
