"""Paired BGE vs Jev reranker lift evaluation runner."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Sequence

from backend.evals.config import CORPUS_MANIFEST_PATH, GOLDEN_DATASET_PATH, REPORTS_DIR, eval_config

os.environ.setdefault("RERANKER_TIMEOUT_S", str(eval_config.reranker_timeout_s))

from backend.app.services.jev_reranker import _resolve_api_key
from backend.evals.retrieval_metrics import (
    QueryRetrievalMetrics,
    aggregate_retrieval_metrics,
    evaluate_query_retrieval,
    kendall_tau,
    overlap_at_k,
    recall_retention,
)
from backend.evals.runners import (
    build_metric_cis,
    format_history_str,
    latency_percentiles,
    load_dataset,
    load_jsonl,
    load_manifest_lookup,
    write_json_report,
    write_jsonl,
)
from backend.evals.runners.run_retrieval_eval import (
    _extract_candidate_refs_from_chunks,
    _id_list_to_refs,
    _trace_candidates_by_id,
)


async def _collect_compare_traces(
    records: Sequence[dict[str, Any]],
    *,
    top_k: int,
    candidate_k: int,
    use_rewriter: bool,
) -> list[dict[str, Any]]:
    from backend.app.services.rag_service import RAGService
    from backend.app.services.retriever import RetrieverService

    traces: list[dict[str, Any]] = []
    if use_rewriter:
        rag = RAGService()
        await rag.initialize()
        try:
            for rec in records:
                history_str = format_history_str(rec.get("conversation_history"))
                plan = await rag.rewrite(rec["query"], history=history_str)
                cmp_res = await rag.retriever.compare_rerankers(
                    search_queries=plan.search_queries or [rec["query"]],
                    rerank_query=plan.rerank_query or plan.rewritten_query or rec["query"],
                    intent=plan.intent,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    include_eval_trace=True,
                )
                traces.append(_serialize_compare_trace(rec, cmp_res))
        finally:
            await rag.close()
    else:
        retriever = RetrieverService()
        await retriever.initialize()
        try:
            for rec in records:
                q_text = str(rec.get("resolved_query") or rec["query"])
                intent = str(rec.get("expected_intent") or "conceptual")
                cmp_res = await retriever.compare_rerankers(
                    search_queries=[q_text],
                    rerank_query=q_text,
                    intent=intent,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    include_eval_trace=True,
                )
                traces.append(_serialize_compare_trace(rec, cmp_res))
        finally:
            await retriever.close()
    return traces


def _serialize_compare_trace(rec: dict[str, Any], cmp_res: dict[str, Any]) -> dict[str, Any]:
    trace = cmp_res.get("eval_trace")
    trace_dict = trace.model_dump() if hasattr(trace, "model_dump") else (trace or {})
    return {
        "query_id": rec["query_id"],
        "query": rec["query"],
        "fusion_order": list(cmp_res.get("fusion_order") or []),
        "bge": {
            "backend": cmp_res["bge"].get("backend"),
            "latency_ms": float(cmp_res["bge"].get("latency_ms") or 0.0),
            "error": cmp_res["bge"].get("error"),
            "chunks": _extract_candidate_refs_from_chunks(cmp_res["bge"].get("chunks") or []),
        },
        "jev": {
            "backend": cmp_res["jev"].get("backend"),
            "latency_ms": float(cmp_res["jev"].get("latency_ms") or 0.0),
            "error": cmp_res["jev"].get("error"),
            "input_tokens": int(cmp_res["jev"].get("input_tokens") or 0),
            "output_tokens": int(cmp_res["jev"].get("output_tokens") or 0),
            "calls": int(cmp_res["jev"].get("calls") or 0),
            "chunks": _extract_candidate_refs_from_chunks(cmp_res["jev"].get("chunks") or []),
        },
        "metrics": dict(cmp_res.get("metrics") or {}),
        "eval_trace": trace_dict,
    }


def evaluate_compare_traces(
    records: Sequence[dict[str, Any]],
    traces: Sequence[dict[str, Any]],
    *,
    manifest_by_chunk_id: dict[str, dict[str, Any]],
    manifest_by_source: dict[str, dict[str, Any]],
    candidate_k: int = eval_config.default_candidate_k,
    top_k: int = eval_config.default_top_k,
    bootstrap_resamples: int = eval_config.bootstrap_resamples,
) -> dict[str, Any]:
    """Compute paired BGE vs Jev lift, Fisher randomization p-values, agreement, latency, and tokens."""
    trace_by_qid = {str(t.get("query_id") or ""): t for t in traces}
    session_group_by_qid = {
        str(r["query_id"]): str(r.get("session_group_id") or r["query_id"])
        for r in records
    }

    fusion_pq: list[QueryRetrievalMetrics] = []
    bge_pq: list[QueryRetrievalMetrics] = []
    jev_pq: list[QueryRetrievalMetrics] = []

    taus: list[float] = []
    ov1: list[float] = []
    ov3: list[float] = []
    ov5: list[float] = []

    bge_latencies: list[float] = []
    jev_latencies: list[float] = []
    jev_in_tokens = 0
    jev_out_tokens = 0
    jev_calls = 0
    bge_errors = 0
    jev_errors = 0

    refuse_max_jev_scores: list[float] = []
    qans_max_jev_scores: list[float] = []

    for rec in records:
        qid = str(rec["query_id"])
        tr = trace_by_qid.get(qid)
        if tr is None:
            continue

        eval_trace = tr.get("eval_trace") or {}
        cand_map = _trace_candidates_by_id(eval_trace)
        fusion_ids = list(tr.get("fusion_order") or eval_trace.get("fusion_order_ids") or [])[:candidate_k]

        bge_info = tr.get("bge") or {}
        jev_info = tr.get("jev") or {}
        bge_latencies.append(float(bge_info.get("latency_ms") or 0.0))
        jev_latencies.append(float(jev_info.get("latency_ms") or 0.0))
        jev_in_tokens += int(jev_info.get("input_tokens") or 0)
        jev_out_tokens += int(jev_info.get("output_tokens") or 0)
        jev_calls += int(jev_info.get("calls") or 0)
        if bge_info.get("error"):
            bge_errors += 1
        if jev_info.get("error"):
            jev_errors += 1

        # Pool-level full orders from eval_trace.candidates when available
        pool_cands = [c for c in (eval_trace.get("candidates") or []) if c.get("chunk_id") in set(fusion_ids)]
        bge_full = [
            c["chunk_id"]
            for c in sorted(
                (c for c in pool_cands if c.get("bge_rank") is not None),
                key=lambda x: int(x["bge_rank"]),
            )
        ]
        jev_full = [
            c["chunk_id"]
            for c in sorted(
                (c for c in pool_cands if c.get("jev_rank") is not None),
                key=lambda x: int(x["jev_rank"]),
            )
        ]

        bge_top_refs = bge_info.get("chunks") or _id_list_to_refs(bge_full[:top_k], cand_map)
        jev_top_refs = jev_info.get("chunks") or _id_list_to_refs(jev_full[:top_k], cand_map)

        if bge_full and jev_full:
            tau = kendall_tau(bge_full, jev_full)
            if tau is not None:
                taus.append(tau)
            ov1.append(overlap_at_k(bge_full, jev_full, 1))
            ov3.append(overlap_at_k(bge_full, jev_full, 3))
            ov5.append(overlap_at_k(bge_full, jev_full, 5))
        else:
            b_ids = [str(c.get("chunk_id") or c.get("source") or "") for c in bge_top_refs]
            j_ids = [str(c.get("chunk_id") or c.get("source") or "") for c in jev_top_refs]
            if b_ids and j_ids:
                ov1.append(overlap_at_k(b_ids, j_ids, 1))
                ov3.append(overlap_at_k(b_ids, j_ids, 3))
                ov5.append(overlap_at_k(b_ids, j_ids, 5))
            if (tr.get("metrics") or {}).get("kendall_tau") is not None:
                taus.append(float(tr["metrics"]["kendall_tau"]))

        # Track calibrated Jev max score for OOD refuse vs Q_ans threshold calibration
        jev_scores = [float(c["jev_score"]) for c in pool_cands if c.get("jev_score") is not None]
        if jev_scores:
            max_jev = max(jev_scores)
            if str(rec.get("expected_behavior") or "answer") == "refuse":
                refuse_max_jev_scores.append(max_jev)
            else:
                qans_max_jev_scores.append(max_jev)

        rel_groups = rec.get("relevant_groups") or []
        hard_negs = rec.get("hard_negative_chunk_ids") or []
        fus_qm = evaluate_query_retrieval(
            qid,
            _id_list_to_refs(fusion_ids, cand_map),
            rel_groups,
            cutoffs=(top_k, candidate_k),
            manifest_by_chunk_id=manifest_by_chunk_id,
            manifest_by_source=manifest_by_source,
        )
        bge_qm = evaluate_query_retrieval(
            qid,
            bge_top_refs,
            rel_groups,
            cutoffs=(1, 3, top_k),
            hard_negative_chunk_ids=hard_negs,
            pool_chunk_ids=fusion_ids,
            manifest_by_chunk_id=manifest_by_chunk_id,
            manifest_by_source=manifest_by_source,
        )
        jev_qm = evaluate_query_retrieval(
            qid,
            jev_top_refs,
            rel_groups,
            cutoffs=(1, 3, top_k),
            hard_negative_chunk_ids=hard_negs,
            pool_chunk_ids=fusion_ids,
            manifest_by_chunk_id=manifest_by_chunk_id,
            manifest_by_source=manifest_by_source,
        )
        if fus_qm.in_q_ans:
            r_fus = fus_qm.metrics.get(f"Recall@{candidate_k}")
            for qm in (bge_qm, jev_qm):
                ret = recall_retention(qm.metrics.get(f"Recall@{top_k}"), r_fus)
                if ret is not None:
                    qm.metrics[f"RecallRetention@{top_k}/{candidate_k}"] = ret

        fusion_pq.append(fus_qm)
        bge_pq.append(bge_qm)
        jev_pq.append(jev_qm)

    fus_agg = aggregate_retrieval_metrics(fusion_pq)
    bge_agg = aggregate_retrieval_metrics(bge_pq)
    jev_agg = aggregate_retrieval_metrics(jev_pq)

    bge_map = {q.query_id: q.metrics for q in bge_pq if q.in_q_ans}
    fus_map = {q.query_id: q.metrics for q in fusion_pq if q.in_q_ans}
    compare_metrics = sorted(
        set(bge_agg["means"].keys()) & set(jev_agg["means"].keys())
    )
    # Paired comparison: Jev vs BGE (delta = Jev - BGE, with Fisher + BH-FDR)
    jev_vs_bge = build_metric_cis(
        jev_pq,
        session_group_by_qid,
        compare_metrics,
        baseline_per_query=bge_map,
        n_resamples=bootstrap_resamples,
    )
    # Pre -> Post lift vs Fusion at top_k
    lift_metrics = [f"NDCG@{top_k}", f"MRR@{top_k}", f"Recall@{top_k}"]
    bge_vs_fusion = build_metric_cis(
        bge_pq,
        session_group_by_qid,
        [m for m in lift_metrics if m in fus_agg["means"]],
        baseline_per_query=fus_map,
        n_resamples=bootstrap_resamples,
    )
    jev_vs_fusion = build_metric_cis(
        jev_pq,
        session_group_by_qid,
        [m for m in lift_metrics if m in fus_agg["means"]],
        baseline_per_query=fus_map,
        n_resamples=bootstrap_resamples,
    )

    return {
        "report_type": "compare_rerankers_eval",
        "status": "completed",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "candidate_k": candidate_k,
            "top_k": top_k,
            "bootstrap_resamples": bootstrap_resamples,
        },
        "counts": {
            "queries_evaluated": len(fusion_pq),
            "q_ans_count": bge_agg["q_ans_count"],
            "bge_errors": bge_errors,
            "jev_errors": jev_errors,
        },
        "fusion_means": fus_agg["means"],
        "bge_means": bge_agg["means"],
        "jev_means": jev_agg["means"],
        "paired_jev_vs_bge": jev_vs_bge,
        "bge_lift_over_fusion": bge_vs_fusion,
        "jev_lift_over_fusion": jev_vs_fusion,
        "agreement": {
            "kendall_tau_mean": round(sum(taus) / len(taus), 6) if taus else None,
            "overlap_at_1_mean": round(sum(ov1) / len(ov1), 6) if ov1 else None,
            "overlap_at_3_mean": round(sum(ov3) / len(ov3), 6) if ov3 else None,
            "overlap_at_5_mean": round(sum(ov5) / len(ov5), 6) if ov5 else None,
        },
        "latency_ms": {
            "bge": latency_percentiles(bge_latencies),
            "jev": latency_percentiles(jev_latencies),
        },
        "jev_usage": {
            "calls": jev_calls,
            "input_tokens": jev_in_tokens,
            "output_tokens": jev_out_tokens,
            "avg_input_tokens_per_query": round(jev_in_tokens / max(1, len(fusion_pq)), 2),
            "avg_output_tokens_per_query": round(jev_out_tokens / max(1, len(fusion_pq)), 2),
        },
        "jev_calibration": {
            "q_ans_max_score_mean": (
                round(sum(qans_max_jev_scores) / len(qans_max_jev_scores), 4)
                if qans_max_jev_scores
                else None
            ),
            "refuse_max_score_mean": (
                round(sum(refuse_max_jev_scores) / len(refuse_max_jev_scores), 4)
                if refuse_max_jev_scores
                else None
            ),
            "refuse_pruned_below_0_1_rate": (
                round(sum(1 for s in refuse_max_jev_scores if s < 0.1) / len(refuse_max_jev_scores), 4)
                if refuse_max_jev_scores
                else None
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paired BGE vs Jev reranker lift evaluation via compare_rerankers or offline traces."
    )
    parser.add_argument("--dataset", type=Path, default=GOLDEN_DATASET_PATH, help="Path to golden JSONL dataset.")
    parser.add_argument("--manifest", type=Path, default=CORPUS_MANIFEST_PATH, help="Path to corpus_manifest.json.")
    parser.add_argument("--split", default="ci_regression", help="Dataset split filter (default: ci_regression).")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries.")
    parser.add_argument("--top-k", type=int, default=eval_config.default_top_k, help="Top-k cutoff (default: 5).")
    parser.add_argument("--candidate-k", type=int, default=eval_config.default_candidate_k, help="Frozen fusion candidate pool size.")
    parser.add_argument("--use-rewriter", action="store_true", help="Run live QueryRewriter instead of resolved_query.")
    parser.add_argument("--offline-traces", type=Path, default=None, help="Replay saved compare traces JSONL.")
    parser.add_argument("--save-traces", type=Path, default=None, help="Save live compare traces to JSONL.")
    parser.add_argument("--allow-jev-fallback", action="store_true", help="Run even if JEV_API_KEY is missing (records Jev fallback).")
    parser.add_argument("--bootstrap-resamples", type=int, default=eval_config.bootstrap_resamples, help="Bootstrap resamples.")
    parser.add_argument("--output", type=Path, default=None, help="Output report JSON path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_dataset(args.dataset, split=args.split, limit=args.limit)
    if not records:
        raise SystemExit(f"No records matched in {args.dataset} (split={args.split!r}).")

    if args.offline_traces is None and not _resolve_api_key() and not args.allow_jev_fallback:
        skipped = {
            "report_type": "compare_rerankers_eval",
            "status": "skipped_missing_jev_api_key",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "reason": "JEV_API_KEY / OPENCODE_API_KEY (or ~/.local/share/opencode/auth.json) is not configured. Pass --offline-traces or --allow-jev-fallback.",
            "records_matched": len(records),
        }
        report_path = write_json_report(skipped, args.output, prefix="compare_eval", reports_dir=REPORTS_DIR)
        print(json.dumps({"report_path": str(report_path), **skipped}, indent=2))
        return 0

    by_cid, by_src = load_manifest_lookup(args.manifest)
    if args.offline_traces is not None:
        traces = load_jsonl(args.offline_traces)
    else:
        traces = asyncio.run(
            _collect_compare_traces(
                records,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                use_rewriter=args.use_rewriter,
            )
        )
        if args.save_traces is not None:
            write_jsonl(args.save_traces, traces)

    report = evaluate_compare_traces(
        records,
        traces,
        manifest_by_chunk_id=by_cid,
        manifest_by_source=by_src,
        candidate_k=args.candidate_k,
        top_k=args.top_k,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    report_path = write_json_report(report, args.output, prefix="compare_eval", reports_dir=REPORTS_DIR)
    print(
        json.dumps(
            {
                "report_path": str(report_path),
                "status": report["status"],
                "bge_means": report["bge_means"],
                "jev_means": report["jev_means"],
                "agreement": report["agreement"],
                "jev_usage": report["jev_usage"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
