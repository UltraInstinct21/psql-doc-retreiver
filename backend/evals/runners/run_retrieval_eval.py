"""Gate 1 retrieval evaluation runner across Vector, FTS, Fusion, and BGE Rerank stages."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Sequence

from backend.evals.config import CORPUS_MANIFEST_PATH, GOLDEN_DATASET_PATH, REPORTS_DIR, eval_config

# Ensure eval reranker timeout >= 30s before backend.app.core.config is imported.
os.environ.setdefault("RERANKER_TIMEOUT_S", str(eval_config.reranker_timeout_s))

from backend.evals.retrieval_metrics import (
    QueryRetrievalMetrics,
    aggregate_retrieval_metrics,
    evaluate_query_retrieval,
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

DEFAULT_STAGES = ("vector_only", "fts_only", "fusion", "bge")


def _extract_candidate_refs_from_chunks(chunks: Sequence[Any]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for ch in chunks:
        if isinstance(ch, dict):
            refs.append(
                {
                    "chunk_id": str(ch.get("chunk_id") or ""),
                    "source": str(ch.get("source") or ""),
                    "content_sha1": str(ch.get("content_sha1") or ""),
                    "heading": str(ch.get("heading") or ch.get("title") or ""),
                    "level": ch.get("level"),
                }
            )
        else:
            refs.append(
                {
                    "chunk_id": str(getattr(ch, "chunk_id", "") or ""),
                    "source": str(getattr(ch, "source", "") or ""),
                    "content_sha1": str(getattr(ch, "content_sha1", "") or ""),
                    "heading": str(getattr(ch, "title", "") or ""),
                    "level": getattr(ch, "level", None),
                }
            )
    return refs


def _trace_candidates_by_id(trace_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for item in trace_dict.get("candidates") or []:
        cid = str(item.get("chunk_id") or "")
        if cid:
            by_id[cid] = {
                "chunk_id": cid,
                "source": str(item.get("source") or ""),
                "content_sha1": str(item.get("content_sha1") or ""),
                "heading": str(item.get("title") or item.get("heading") or ""),
                "level": item.get("level"),
            }
    return by_id


def _id_list_to_refs(ids: Sequence[str], cand_map: dict[str, dict[str, Any]]) -> list[dict[str, Any] | str]:
    return [cand_map[cid] if cid in cand_map else cid for cid in ids]


async def _collect_live_traces(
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
                rw_res = await rag.rewrite_with_trace(rec["query"], history=history_str)
                plan = rw_res.plan
                chunks, trace = await rag.retriever.retrieve_with_trace(
                    search_queries=plan.search_queries or [rec["query"]],
                    rerank_query=plan.rerank_query or plan.rewritten_query or rec["query"],
                    intent=plan.intent,
                    top_k=top_k,
                    candidate_k=candidate_k,
                )
                trace_dict = trace.model_dump()
                trace_dict["telemetry"]["rewrite_ms"] = rw_res.latency_ms
                trace_dict["telemetry"]["rewrite_fallback"] = rw_res.fallback
                trace_dict["telemetry"]["rewriter_in_tokens"] = rw_res.in_tokens
                trace_dict["telemetry"]["rewriter_out_tokens"] = rw_res.out_tokens
                trace_dict["raw_rewrite_output"] = rw_res.raw_output
                traces.append(
                    {
                        "query_id": rec["query_id"],
                        "query": rec["query"],
                        "resolved_query": rec.get("resolved_query") or rec["query"],
                        "rewrite": plan.model_dump(),
                        "bge_chunks": _extract_candidate_refs_from_chunks(chunks),
                        "eval_trace": trace_dict,
                    }
                )
        finally:
            await rag.close()
    else:
        retriever = RetrieverService()
        await retriever.initialize()
        try:
            for rec in records:
                q_text = str(rec.get("resolved_query") or rec["query"])
                intent = str(rec.get("expected_intent") or "conceptual")
                chunks, trace = await retriever.retrieve_with_trace(
                    search_queries=[q_text],
                    rerank_query=q_text,
                    intent=intent,
                    top_k=top_k,
                    candidate_k=candidate_k,
                )
                traces.append(
                    {
                        "query_id": rec["query_id"],
                        "query": rec["query"],
                        "resolved_query": q_text,
                        "rewrite": {
                            "intent": intent,
                            "rewritten_query": q_text,
                            "search_queries": [q_text],
                            "rerank_query": q_text,
                        },
                        "bge_chunks": _extract_candidate_refs_from_chunks(chunks),
                        "eval_trace": trace.model_dump(),
                    }
                )
        finally:
            await retriever.close()

    return traces


def _load_baseline_stage_metrics(
    baseline_path: Path | None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Load per-stage, per-query metrics from a prior retrieval report JSON."""
    if baseline_path is None:
        return {}
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    per_stage: dict[str, dict[str, dict[str, float]]] = {}
    for stage, stage_data in (raw.get("stages") or {}).items():
        pq = stage_data.get("per_query") or {}
        if isinstance(pq, dict):
            per_stage[stage] = {
                str(qid): {str(m): float(v) for m, v in mdict.items()}
                for qid, mdict in pq.items()
                if isinstance(mdict, dict)
            }
    return per_stage


def evaluate_retrieval_traces(
    records: Sequence[dict[str, Any]],
    traces: Sequence[dict[str, Any]],
    *,
    manifest_by_chunk_id: dict[str, dict[str, Any]],
    manifest_by_source: dict[str, dict[str, Any]],
    candidate_k: int = eval_config.default_candidate_k,
    top_k: int = eval_config.default_top_k,
    baseline_path: Path | None = None,
    bootstrap_resamples: int = eval_config.bootstrap_resamples,
    max_p95_retrieval_ms: float | None = None,
) -> dict[str, Any]:
    """Compute multi-stage retrieval metrics, CIs, latencies, fallbacks, and Gate 1 verdict."""
    trace_by_qid = {str(t.get("query_id") or ""): t for t in traces}
    session_group_by_qid = {
        str(r["query_id"]): str(r.get("session_group_id") or r["query_id"])
        for r in records
    }
    baseline_by_stage = _load_baseline_stage_metrics(baseline_path)

    stage_cutoffs: dict[str, tuple[int, ...]] = {
        "vector_only": (5, candidate_k),
        "fts_only": (5, candidate_k),
        "fusion": (5, candidate_k),
        "bge": (1, 3, top_k),
    }

    stage_per_query: dict[str, list[QueryRetrievalMetrics]] = {s: [] for s in DEFAULT_STAGES}
    stratum_bge_per_query: dict[str, list[QueryRetrievalMetrics]] = {}
    stratum_fusion_per_query: dict[str, list[QueryRetrievalMetrics]] = {}

    rewrite_latencies: list[float] = []
    dense_latencies: list[float] = []
    fts_latencies: list[float] = []
    fusion_latencies: list[float] = []
    rerank_latencies: list[float] = []
    total_latencies: list[float] = []
    retrieval_plus_rerank_latencies: list[float] = []

    rewrite_fallbacks = 0
    rerank_fallbacks = 0
    vector_error_queries = 0
    fts_error_queries = 0
    missing_traces = 0

    for rec in records:
        qid = str(rec["query_id"])
        stratum = str(rec.get("stratum") or "unknown")
        tr = trace_by_qid.get(qid)
        if tr is None:
            missing_traces += 1
            continue

        eval_trace = tr.get("eval_trace") or {}
        tel = eval_trace.get("telemetry") or {}
        cand_map = _trace_candidates_by_id(eval_trace)

        rewrite_latencies.append(float(tel.get("rewrite_ms") or 0.0))
        dense_ms = float(tel.get("dense_ms") or 0.0)
        fts_ms = float(tel.get("fts_ms") or 0.0)
        fusion_ms = float(tel.get("fusion_ms") or 0.0)
        rerank_ms = float(tel.get("rerank_ms") or 0.0)
        total_ms = float(tel.get("total_ms") or 0.0)
        dense_latencies.append(dense_ms)
        fts_latencies.append(fts_ms)
        fusion_latencies.append(fusion_ms)
        rerank_latencies.append(rerank_ms)
        total_latencies.append(total_ms)
        retrieval_plus_rerank_latencies.append(dense_ms + fts_ms + fusion_ms + rerank_ms)

        if tel.get("rewrite_fallback"):
            rewrite_fallbacks += 1
        if tel.get("rerank_fallback"):
            rerank_fallbacks += 1
        if tel.get("vector_errors"):
            vector_error_queries += 1
        if tel.get("fts_errors"):
            fts_error_queries += 1

        rel_groups = rec.get("relevant_groups") or []
        hard_negs = rec.get("hard_negative_chunk_ids") or []
        fusion_ids = list(eval_trace.get("fusion_order_ids") or [])[:candidate_k]

        stage_lists: dict[str, Sequence[Any]] = {
            "vector_only": _id_list_to_refs(
                list(eval_trace.get("vector_only_ids") or [])[:candidate_k],
                cand_map,
            ),
            "fts_only": _id_list_to_refs(
                list(eval_trace.get("fts_only_ids") or [])[:candidate_k],
                cand_map,
            ),
            "fusion": _id_list_to_refs(fusion_ids, cand_map),
            "bge": tr.get("bge_chunks")
            or _id_list_to_refs(
                [
                    c["chunk_id"]
                    for c in sorted(
                        (c for c in (eval_trace.get("candidates") or []) if c.get("bge_rank") is not None),
                        key=lambda x: int(x["bge_rank"]),
                    )[:top_k]
                ],
                cand_map,
            ),
        }

        stage_results_for_q: dict[str, QueryRetrievalMetrics] = {}
        for stage in DEFAULT_STAGES:
            cutoffs = tuple(sorted(set(stage_cutoffs[stage])))
            qm = evaluate_query_retrieval(
                qid,
                stage_lists[stage],
                rel_groups,
                cutoffs=cutoffs,
                hard_negative_chunk_ids=hard_negs,
                pool_chunk_ids=fusion_ids if stage == "bge" else None,
                manifest_by_chunk_id=manifest_by_chunk_id,
                manifest_by_source=manifest_by_source,
            )
            stage_results_for_q[stage] = qm
            stage_per_query[stage].append(qm)

        # Attach cross-stage RecallRetention@5/20 = BGE R@5 / Fusion R@20
        fusion_q = stage_results_for_q["fusion"]
        bge_q = stage_results_for_q["bge"]
        if bge_q.in_q_ans and fusion_q.in_q_ans:
            r_bge_5 = bge_q.metrics.get(f"Recall@{top_k}")
            r_fus_20 = fusion_q.metrics.get(f"Recall@{candidate_k}")
            ret = recall_retention(r_bge_5, r_fus_20)
            if ret is not None:
                bge_q.metrics[f"RecallRetention@{top_k}/{candidate_k}"] = ret

        stratum_bge_per_query.setdefault(stratum, []).append(bge_q)
        stratum_fusion_per_query.setdefault(stratum, []).append(fusion_q)

    evaluated_count = len(records) - missing_traces
    stages_summary: dict[str, Any] = {}
    for stage in DEFAULT_STAGES:
        pq_list = stage_per_query[stage]
        agg = aggregate_retrieval_metrics(pq_list)
        key_metrics = sorted(agg["means"].keys())
        cis = build_metric_cis(
            pq_list,
            session_group_by_qid,
            key_metrics,
            baseline_per_query=baseline_by_stage.get(stage),
            n_resamples=bootstrap_resamples,
        )
        stages_summary[stage] = {
            **agg,
            "bootstrap_cis": cis,
            "per_query": {q.query_id: q.metrics for q in pq_list if q.in_q_ans},
        }

    # Macro BGE Recall@top_k / Fusion Recall@candidate_k retention
    fus_r20 = stages_summary["fusion"]["means"].get(f"Recall@{candidate_k}")
    bge_r5 = stages_summary["bge"]["means"].get(f"Recall@{top_k}")
    macro_cross_ret = recall_retention(bge_r5, fus_r20)
    if macro_cross_ret is not None:
        stages_summary["bge"]["means"][f"MacroRecallRetention@{top_k}/{candidate_k}"] = macro_cross_ret

    per_stratum: dict[str, Any] = {}
    for stratum in sorted(stratum_bge_per_query):
        per_stratum[stratum] = {
            "fusion": aggregate_retrieval_metrics(stratum_fusion_per_query[stratum])["means"],
            "bge": aggregate_retrieval_metrics(stratum_bge_per_query[stratum])["means"],
            "total": len(stratum_bge_per_query[stratum]),
            "q_ans": sum(1 for q in stratum_bge_per_query[stratum] if q.in_q_ans),
        }

    denom = float(evaluated_count) if evaluated_count > 0 else 1.0
    reliability = {
        "evaluated_queries": evaluated_count,
        "missing_traces": missing_traces,
        "rewrite_fallback_count": rewrite_fallbacks,
        "rewrite_fallback_rate": round(rewrite_fallbacks / denom, 6),
        "rerank_fallback_count": rerank_fallbacks,
        "rerank_fallback_rate": round(rerank_fallbacks / denom, 6),
        "vector_error_queries": vector_error_queries,
        "vector_error_rate": round(vector_error_queries / denom, 6),
        "fts_error_queries": fts_error_queries,
        "fts_error_rate": round(fts_error_queries / denom, 6),
    }

    latencies = {
        "rewrite_ms": latency_percentiles(rewrite_latencies),
        "dense_ms": latency_percentiles(dense_latencies),
        "fts_ms": latency_percentiles(fts_latencies),
        "fusion_ms": latency_percentiles(fusion_latencies),
        "rerank_ms": latency_percentiles(rerank_latencies),
        "retrieval_plus_rerank_ms": latency_percentiles(retrieval_plus_rerank_latencies),
        "total_ms": latency_percentiles(total_latencies),
    }

    # Gate 1 checks (eval_plan.md §6.3)
    gate1_failures: list[str] = []
    if evaluated_count == 0:
        gate1_failures.append("No queries evaluated")
    if rerank_fallbacks > 0:
        gate1_failures.append(f"rerank_fallback_count={rerank_fallbacks} > 0")
    if vector_error_queries > 0:
        gate1_failures.append(f"vector_error_queries={vector_error_queries} > 0")
    if fts_error_queries > 0:
        gate1_failures.append(f"fts_error_queries={fts_error_queries} > 0")

    if baseline_by_stage:
        fus_r_ci = stages_summary["fusion"]["bootstrap_cis"].get(f"Recall@{candidate_k}", {})
        if "delta_ci95" in fus_r_ci and fus_r_ci["delta_ci95"][0] < -0.015:
            gate1_failures.append(
                f"Fusion Recall@{candidate_k} 95% delta lower bound {fus_r_ci['delta_ci95'][0]:.4f} < -0.015"
            )
        for mname in (f"NDCG@{top_k}", f"MRR@{top_k}"):
            bge_ci = stages_summary["bge"]["bootstrap_cis"].get(mname, {})
            if "delta_ci95" in bge_ci and bge_ci["delta_ci95"][0] < -0.020:
                gate1_failures.append(
                    f"BGE {mname} 95% delta lower bound {bge_ci['delta_ci95'][0]:.4f} < -0.020"
                )

    if max_p95_retrieval_ms is not None:
        p95 = latencies["retrieval_plus_rerank_ms"]["p95"]
        if p95 > max_p95_retrieval_ms:
            gate1_failures.append(
                f"retrieval+rerank p95={p95:.1f}ms > {max_p95_retrieval_ms:.1f}ms"
            )

    return {
        "report_type": "retrieval_eval_gate1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "candidate_k": candidate_k,
            "top_k": top_k,
            "bootstrap_resamples": bootstrap_resamples,
            "baseline_path": str(baseline_path) if baseline_path else None,
            "max_p95_retrieval_ms": max_p95_retrieval_ms,
        },
        "reliability": reliability,
        "latencies": latencies,
        "stages": stages_summary,
        "per_stratum": per_stratum,
        "gate1": {
            "passed": len(gate1_failures) == 0,
            "failures": gate1_failures,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gate 1 retrieval evaluation (Vector/FTS/Fusion/BGE) on golden_v1.jsonl or offline traces."
    )
    parser.add_argument("--dataset", type=Path, default=GOLDEN_DATASET_PATH, help="Path to golden JSONL dataset.")
    parser.add_argument("--manifest", type=Path, default=CORPUS_MANIFEST_PATH, help="Path to corpus_manifest.json.")
    parser.add_argument("--split", default="ci_regression", help="Dataset split filter (default: ci_regression; 'all' for all).")
    parser.add_argument("--stratum", action="append", default=None, help="Optional stratum filter (repeatable).")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries evaluated.")
    parser.add_argument("--top-k", type=int, default=eval_config.default_top_k, help="Final rerank cutoff (default: 5).")
    parser.add_argument("--candidate-k", type=int, default=eval_config.default_candidate_k, help="Fusion pool size (default: 20).")
    parser.add_argument("--use-rewriter", action="store_true", help="Run live QueryRewriter before retrieval instead of resolved_query.")
    parser.add_argument("--offline-traces", type=Path, default=None, help="Replay saved trace JSONL instead of calling live DB/Ollama.")
    parser.add_argument("--save-traces", type=Path, default=None, help="Save collected live traces to JSONL for deterministic replay.")
    parser.add_argument("--baseline", type=Path, default=None, help="Prior retrieval_eval report JSON for paired delta Gate 1 checks.")
    parser.add_argument("--bootstrap-resamples", type=int, default=eval_config.bootstrap_resamples, help="Bootstrap resamples (default: 5000).")
    parser.add_argument("--max-p95-ms", type=float, default=None, help="Optional p95 retrieval+rerank latency ceiling (ms) for Gate 1.")
    parser.add_argument("--output", type=Path, default=None, help="Output report JSON path (defaults to backend/evals/reports/).")
    parser.add_argument("--fail-on-gate", action="store_true", help="Exit with code 1 if Gate 1 fails.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_dataset(args.dataset, split=args.split, strata=args.stratum, limit=args.limit)
    if not records:
        raise SystemExit(f"No records matched in {args.dataset} (split={args.split!r}).")

    by_cid, by_src = load_manifest_lookup(args.manifest)
    if args.offline_traces is not None:
        traces = load_jsonl(args.offline_traces)
    else:
        traces = asyncio.run(
            _collect_live_traces(
                records,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                use_rewriter=args.use_rewriter,
            )
        )
        if args.save_traces is not None:
            write_jsonl(args.save_traces, traces)

    report = evaluate_retrieval_traces(
        records,
        traces,
        manifest_by_chunk_id=by_cid,
        manifest_by_source=by_src,
        candidate_k=args.candidate_k,
        top_k=args.top_k,
        baseline_path=args.baseline,
        bootstrap_resamples=args.bootstrap_resamples,
        max_p95_retrieval_ms=args.max_p95_ms,
    )
    report_path = write_json_report(
        report,
        args.output,
        prefix="retrieval_eval",
        reports_dir=REPORTS_DIR,
    )
    summary = {
        "report_path": str(report_path),
        "gate1": report["gate1"],
        "reliability": report["reliability"],
        "stage_means": {
            stage: report["stages"][stage]["means"]
            for stage in DEFAULT_STAGES
        },
        "retrieval_plus_rerank_ms": report["latencies"]["retrieval_plus_rerank_ms"],
    }
    print(json.dumps(summary, indent=2))
    if args.fail_on_gate and not report["gate1"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
