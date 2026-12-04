"""Query rewriter evaluation runner: Arm 0 (raw) vs Arm 1 (rewritten) vs Arm 2 (multi-query)."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from backend.evals.config import CORPUS_MANIFEST_PATH, GOLDEN_DATASET_PATH, REPORTS_DIR, eval_config

os.environ.setdefault("RERANKER_TIMEOUT_S", str(eval_config.reranker_timeout_s))

from backend.evals.leakage_check import cosine_similarity, tokenize_normalized, unigram_jaccard
from backend.evals.matching import CandidateRef, RelevantGroup, evaluate_ranked_matches
from backend.evals.retrieval_metrics import (
    QueryRetrievalMetrics,
    aggregate_retrieval_metrics,
    evaluate_query_retrieval,
)
from backend.evals.runners import (
    build_metric_cis,
    format_history_str,
    load_dataset,
    load_jsonl,
    load_manifest_lookup,
    write_json_report,
    write_jsonl,
)
from backend.evals.runners.run_retrieval_eval import _id_list_to_refs, _trace_candidates_by_id

INTENT_CLASSES: tuple[str, ...] = (
    "sql_syntax",
    "definition",
    "how_to",
    "debugging",
    "conceptual",
    "api_lookup",
    "configuration",
)

_SQL_VERBS_OF_INTEREST = frozenset(
    {
        "select",
        "insert",
        "update",
        "delete",
        "merge",
        "vacuum",
        "analyze",
        "explain",
        "reindex",
        "create",
        "alter",
        "drop",
        "show",
        "copy",
        "truncate",
    }
)
_CLI_OR_VERSION_RE = re.compile(r"(?:--[a-z0-9-]+|\bpg18\b|\bpostgresql\s+18\b|\b18\b)", re.I)
_SNAKE_IDENT_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")


def extract_query_constraints(record: dict[str, Any]) -> list[str]:
    """Extract SQL verbs, snake_case GUCs/functions, CLI flags, and required entities to preserve."""
    raw = str(record.get("query") or "")
    constraints: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        key = tok.strip().lower()
        if key and key not in seen:
            seen.add(key)
            constraints.append(key)

    for tok in re.findall(r"[a-z_][a-z0-9_]*", raw.lower()):
        if tok in _SQL_VERBS_OF_INTEREST:
            _add(tok)
    for m in _SNAKE_IDENT_RE.finditer(raw.lower()):
        _add(m.group(0))
    for m in _CLI_OR_VERSION_RE.finditer(raw.lower()):
        _add(m.group(0))
    # Only enforce required_entities that actually appeared in the raw query.
    for ent in record.get("required_entities") or []:
        ent_s = str(ent).strip().lower()
        if ent_s and ent_s in raw.lower():
            _add(ent_s)
    return constraints


def compute_intent_macro_f1(
    expected_intents: Sequence[str],
    predicted_intents: Sequence[str],
    *,
    labels: Sequence[str] = INTENT_CLASSES,
) -> dict[str, Any]:
    """Compute overall accuracy and per-class / macro F1 across the 7 rewriter intent classes."""
    if not expected_intents:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class": {}}

    correct = sum(1 for e, p in zip(expected_intents, predicted_intents) if e == p)
    accuracy = correct / float(len(expected_intents))

    per_class: dict[str, dict[str, Any]] = {}
    f1_vals: list[float] = []
    for label in labels:
        tp = sum(1 for e, p in zip(expected_intents, predicted_intents) if e == label and p == label)
        fp = sum(1 for e, p in zip(expected_intents, predicted_intents) if e != label and p == label)
        fn = sum(1 for e, p in zip(expected_intents, predicted_intents) if e == label and p != label)
        support = sum(1 for e in expected_intents if e == label)
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[label] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            f1_vals.append(f1)

    macro_f1 = (sum(f1_vals) / float(len(f1_vals))) if f1_vals else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def _default_embed_fn() -> Callable[[str], list[float]] | None:
    try:
        from backend.app.services.retriever import _build_embedding_model

        model = _build_embedding_model()
        # Probe once lazily only when called by wrapping
        return lambda text: list(model.embed_query(text))
    except Exception:
        return None


async def _collect_rewriter_traces(
    records: Sequence[dict[str, Any]],
    *,
    top_k: int,
    candidate_k: int,
    compute_embeddings: bool,
) -> list[dict[str, Any]]:
    from backend.app.services.rag_service import RAGService

    rag = RAGService()
    await rag.initialize()
    embed_fn = _default_embed_fn() if compute_embeddings else None
    traces: list[dict[str, Any]] = []
    try:
        for rec in records:
            raw_q = str(rec["query"])
            history_str = format_history_str(rec.get("conversation_history"))
            rw_res = await rag.rewrite_with_trace(raw_q, history=history_str)
            plan = rw_res.plan

            # Arm 0: raw query, conceptual baseline
            _, trace_arm0 = await rag.retriever.retrieve_with_trace(
                search_queries=[raw_q],
                rerank_query=raw_q,
                intent="conceptual",
                top_k=top_k,
                candidate_k=candidate_k,
            )
            # Arm 1: single rewritten_query
            rq = plan.rewritten_query or raw_q
            _, trace_arm1 = await rag.retriever.retrieve_with_trace(
                search_queries=[rq],
                rerank_query=plan.rerank_query or rq,
                intent=plan.intent,
                top_k=top_k,
                candidate_k=candidate_k,
            )
            # Arm 2: full multi-query search_queries
            sq = plan.search_queries or [rq]
            _, trace_arm2 = await rag.retriever.retrieve_with_trace(
                search_queries=sq,
                rerank_query=plan.rerank_query or rq,
                intent=plan.intent,
                top_k=top_k,
                candidate_k=candidate_k,
            )

            cos_raw_rw: float | None = None
            cos_rw_resolved: float | None = None
            if embed_fn is not None:
                try:
                    emb_rw = await asyncio.to_thread(embed_fn, rq)
                    if str(rec.get("stratum") or "") == "multi_turn":
                        gold_res = str(rec.get("resolved_query") or raw_q)
                        emb_res = await asyncio.to_thread(embed_fn, gold_res)
                        cos_rw_resolved = cosine_similarity(emb_rw, emb_res)
                    else:
                        emb_raw = await asyncio.to_thread(embed_fn, raw_q)
                        cos_raw_rw = cosine_similarity(emb_raw, emb_rw)
                except Exception:
                    cos_raw_rw = None
                    cos_rw_resolved = None

            traces.append(
                {
                    "query_id": rec["query_id"],
                    "query": raw_q,
                    "rewrite": plan.model_dump(),
                    "rewrite_fallback": rw_res.fallback,
                    "rewrite_ms": rw_res.latency_ms,
                    "cosine_raw_vs_rewritten": cos_raw_rw,
                    "cosine_rewritten_vs_resolved": cos_rw_resolved,
                    "arm0_trace": trace_arm0.model_dump(),
                    "arm1_trace": trace_arm1.model_dump(),
                    "arm2_trace": trace_arm2.model_dump(),
                }
            )
    finally:
        await rag.close()
    return traces


def _subquery_marginal_attribution(
    subquery_hits: Sequence[dict[str, Any]],
    cand_map: dict[str, dict[str, Any]],
    relevant_groups: Sequence[dict[str, Any]],
    *,
    manifest_by_chunk_id: dict[str, dict[str, Any]],
    manifest_by_source: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute marginal unique chunks & unique relevant group hits per subquery index."""
    seen_ids: set[str] = set()
    seen_rel_groups: set[str] = set()
    groups = [RelevantGroup.from_dict(g) for g in relevant_groups if int(g.get("grade", 3)) > 0]

    per_sub: list[dict[str, Any]] = []
    for idx, sub in enumerate(subquery_hits):
        combined: list[str] = []
        seen_local: set[str] = set()
        for cid in list(sub.get("vector_ids") or []) + list(sub.get("fts_ids") or []):
            if cid not in seen_local:
                seen_local.add(cid)
                combined.append(cid)

        new_ids = [cid for cid in combined if cid not in seen_ids]
        seen_ids.update(new_ids)

        marginal_rel_groups = 0
        if groups and new_ids:
            refs = _id_list_to_refs(new_ids, cand_map)
            matches = evaluate_ranked_matches(
                refs,
                groups,
                manifest_by_chunk_id=manifest_by_chunk_id,
                manifest_by_source=manifest_by_source,
            )
            for m in matches:
                if m.matched_group_id and m.matched_group_id not in seen_rel_groups:
                    seen_rel_groups.add(m.matched_group_id)
                    marginal_rel_groups += 1

        per_sub.append(
            {
                "subquery_index": idx,
                "query": str(sub.get("query") or ""),
                "marginal_unique_candidates": len(new_ids),
                "marginal_unique_relevant_groups": marginal_rel_groups,
                "cumulative_union_candidates": len(seen_ids),
            }
        )
    return per_sub


def evaluate_rewriter_traces(
    records: Sequence[dict[str, Any]],
    traces: Sequence[dict[str, Any]],
    *,
    manifest_by_chunk_id: dict[str, dict[str, Any]],
    manifest_by_source: dict[str, dict[str, Any]],
    candidate_k: int = eval_config.default_candidate_k,
    top_k: int = eval_config.default_top_k,
    bootstrap_resamples: int = eval_config.bootstrap_resamples,
) -> dict[str, Any]:
    """Evaluate Arm 0/1/2 recall gains, subquery attribution, intent F1, and constraint/cosine drift."""
    trace_by_qid = {str(t.get("query_id") or ""): t for t in traces}
    session_group_by_qid = {
        str(r["query_id"]): str(r.get("session_group_id") or r["query_id"])
        for r in records
    }

    arm_pq: dict[str, list[QueryRetrievalMetrics]] = {"arm0": [], "arm1": [], "arm2": []}
    expected_intents: list[str] = []
    predicted_intents: list[str] = []

    constraint_retention_rates: list[float] = []
    standalone_cosines: list[float] = []
    standalone_jaccards: list[float] = []
    multiturn_cosines: list[float] = []
    multiturn_jaccards: list[float] = []
    drift_alerts: list[dict[str, Any]] = []
    rewrite_fallbacks = 0

    subquery_agg: dict[int, dict[str, int]] = {}
    union_growth_arm2_minus_arm0: list[int] = []

    for rec in records:
        qid = str(rec["query_id"])
        tr = trace_by_qid.get(qid)
        if tr is None:
            continue

        rw = tr.get("rewrite") or {}
        if tr.get("rewrite_fallback"):
            rewrite_fallbacks += 1

        exp_intent = str(rec.get("expected_intent") or "")
        pred_intent = str(rw.get("intent") or "")
        if exp_intent:
            expected_intents.append(exp_intent)
            predicted_intents.append(pred_intent)

        raw_q = str(rec.get("query") or "")
        rewritten_q = str(rw.get("rewritten_query") or raw_q)
        constraints = extract_query_constraints(rec)
        if constraints:
            kept = sum(1 for c in constraints if c in rewritten_q.lower())
            constraint_retention_rates.append(kept / float(len(constraints)))

        is_multiturn = str(rec.get("stratum") or "") == "multi_turn"
        if is_multiturn:
            gold_res = str(rec.get("resolved_query") or raw_q)
            multiturn_jaccards.append(unigram_jaccard(rewritten_q, gold_res, strip_quoted=False))
            if tr.get("cosine_rewritten_vs_resolved") is not None:
                multiturn_cosines.append(float(tr["cosine_rewritten_vs_resolved"]))
        else:
            standalone_jaccards.append(unigram_jaccard(raw_q, rewritten_q, strip_quoted=False))
            cos_val = tr.get("cosine_raw_vs_rewritten")
            if cos_val is not None:
                cfloat = float(cos_val)
                standalone_cosines.append(cfloat)
                if cfloat < 0.85:
                    drift_alerts.append(
                        {
                            "query_id": qid,
                            "cosine": round(cfloat, 4),
                            "raw_query": raw_q,
                            "rewritten_query": rewritten_q,
                        }
                    )

        rel_groups = rec.get("relevant_groups") or []
        for arm_name, trace_key in (("arm0", "arm0_trace"), ("arm1", "arm1_trace"), ("arm2", "arm2_trace")):
            t_dict = tr.get(trace_key) or {}
            cand_map = _trace_candidates_by_id(t_dict)
            fusion_ids = list(t_dict.get("fusion_order_ids") or [])[:candidate_k]
            qm = evaluate_query_retrieval(
                qid,
                _id_list_to_refs(fusion_ids, cand_map),
                rel_groups,
                cutoffs=(top_k, candidate_k),
                manifest_by_chunk_id=manifest_by_chunk_id,
                manifest_by_source=manifest_by_source,
            )
            arm_pq[arm_name].append(qm)

        arm0_union = int((tr.get("arm0_trace") or {}).get("total_union_candidates") or 0)
        arm2_trace = tr.get("arm2_trace") or {}
        arm2_union = int(arm2_trace.get("total_union_candidates") or 0)
        union_growth_arm2_minus_arm0.append(arm2_union - arm0_union)

        sub_attr = _subquery_marginal_attribution(
            arm2_trace.get("subquery_hits") or [],
            _trace_candidates_by_id(arm2_trace),
            rel_groups,
            manifest_by_chunk_id=manifest_by_chunk_id,
            manifest_by_source=manifest_by_source,
        )
        for item in sub_attr:
            idx = int(item["subquery_index"])
            bucket = subquery_agg.setdefault(
                idx,
                {"queries": 0, "marginal_unique_candidates": 0, "marginal_unique_relevant_groups": 0},
            )
            bucket["queries"] += 1
            bucket["marginal_unique_candidates"] += int(item["marginal_unique_candidates"])
            bucket["marginal_unique_relevant_groups"] += int(item["marginal_unique_relevant_groups"])

    arm_means = {arm: aggregate_retrieval_metrics(pq)["means"] for arm, pq in arm_pq.items()}
    arm0_map = {q.query_id: q.metrics for q in arm_pq["arm0"] if q.in_q_ans}
    target_metrics = [f"Recall@{candidate_k}", f"NDCG@{top_k}", f"MRR@{top_k}"]

    arm2_vs_arm0 = build_metric_cis(
        arm_pq["arm2"],
        session_group_by_qid,
        [m for m in target_metrics if m in arm_means["arm2"]],
        baseline_per_query=arm0_map,
        n_resamples=bootstrap_resamples,
    )
    arm1_vs_arm0 = build_metric_cis(
        arm_pq["arm1"],
        session_group_by_qid,
        [m for m in target_metrics if m in arm_means["arm1"]],
        baseline_per_query=arm0_map,
        n_resamples=bootstrap_resamples,
    )

    subquery_summary = {
        f"subquery_{idx}": {
            "queries": b["queries"],
            "avg_marginal_unique_candidates": round(b["marginal_unique_candidates"] / max(1, b["queries"]), 3),
            "avg_marginal_unique_relevant_groups": round(b["marginal_unique_relevant_groups"] / max(1, b["queries"]), 3),
        }
        for idx, b in sorted(subquery_agg.items())
    }

    return {
        "report_type": "rewriter_eval",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "candidate_k": candidate_k,
            "top_k": top_k,
            "bootstrap_resamples": bootstrap_resamples,
        },
        "counts": {
            "queries_evaluated": len(arm_pq["arm0"]),
            "q_ans_count": sum(1 for q in arm_pq["arm0"] if q.in_q_ans),
            "rewrite_fallbacks": rewrite_fallbacks,
        },
        "arm_means": arm_means,
        "arm2_vs_arm0": arm2_vs_arm0,
        "arm1_vs_arm0": arm1_vs_arm0,
        "subquery_attribution": subquery_summary,
        "avg_union_candidate_growth_arm2_minus_arm0": (
            round(sum(union_growth_arm2_minus_arm0) / len(union_growth_arm2_minus_arm0), 3)
            if union_growth_arm2_minus_arm0
            else 0.0
        ),
        "intent_classification": compute_intent_macro_f1(expected_intents, predicted_intents),
        "drift_and_constraints": {
            "constraint_retention_mean": (
                round(sum(constraint_retention_rates) / len(constraint_retention_rates), 4)
                if constraint_retention_rates
                else None
            ),
            "standalone_cosine_mean": (
                round(sum(standalone_cosines) / len(standalone_cosines), 4)
                if standalone_cosines
                else None
            ),
            "standalone_jaccard_mean": (
                round(sum(standalone_jaccards) / len(standalone_jaccards), 4)
                if standalone_jaccards
                else None
            ),
            "multiturn_coreference_cosine_mean": (
                round(sum(multiturn_cosines) / len(multiturn_cosines), 4)
                if multiturn_cosines
                else None
            ),
            "multiturn_coreference_jaccard_mean": (
                round(sum(multiturn_jaccards) / len(multiturn_jaccards), 4)
                if multiturn_jaccards
                else None
            ),
            "cosine_drift_alerts_below_0_85": drift_alerts,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate QueryRewriter across Arm 0 (raw), Arm 1 (rewritten), Arm 2 (multi-query)."
    )
    parser.add_argument("--dataset", type=Path, default=GOLDEN_DATASET_PATH, help="Path to golden JSONL dataset.")
    parser.add_argument("--manifest", type=Path, default=CORPUS_MANIFEST_PATH, help="Path to corpus_manifest.json.")
    parser.add_argument("--split", default="ci_regression", help="Dataset split filter (default: ci_regression).")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries.")
    parser.add_argument("--top-k", type=int, default=eval_config.default_top_k, help="Top-k cutoff (default: 5).")
    parser.add_argument("--candidate-k", type=int, default=eval_config.default_candidate_k, help="Fusion candidate_k cutoff (default: 20).")
    parser.add_argument("--skip-embeddings", action="store_true", help="Skip qwen3-embedding:8b cosine drift calls during live run.")
    parser.add_argument("--offline-traces", type=Path, default=None, help="Replay saved rewriter traces JSONL.")
    parser.add_argument("--save-traces", type=Path, default=None, help="Save live rewriter traces to JSONL.")
    parser.add_argument("--bootstrap-resamples", type=int, default=eval_config.bootstrap_resamples, help="Bootstrap resamples.")
    parser.add_argument("--output", type=Path, default=None, help="Output report JSON path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_dataset(args.dataset, split=args.split, limit=args.limit)
    if not records:
        raise SystemExit(f"No records matched in {args.dataset} (split={args.split!r}).")

    by_cid, by_src = load_manifest_lookup(args.manifest)
    if args.offline_traces is not None:
        traces = load_jsonl(args.offline_traces)
    else:
        traces = asyncio.run(
            _collect_rewriter_traces(
                records,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                compute_embeddings=not args.skip_embeddings,
            )
        )
        if args.save_traces is not None:
            write_jsonl(args.save_traces, traces)

    report = evaluate_rewriter_traces(
        records,
        traces,
        manifest_by_chunk_id=by_cid,
        manifest_by_source=by_src,
        candidate_k=args.candidate_k,
        top_k=args.top_k,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    report_path = write_json_report(report, args.output, prefix="rewriter_eval", reports_dir=REPORTS_DIR)
    print(
        json.dumps(
            {
                "report_path": str(report_path),
                "arm_means": report["arm_means"],
                "intent_classification": {
                    "accuracy": report["intent_classification"]["accuracy"],
                    "macro_f1": report["intent_classification"]["macro_f1"],
                },
                "drift_and_constraints": report["drift_and_constraints"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
