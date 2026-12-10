"""Gate 2 end-to-end RAG evaluation runner (Ragas answer quality and PostgreSQL-specific checks)."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Sequence

from backend.evals.config import (
    CORPUS_MANIFEST_PATH,
    GOLDEN_DATASET_PATH,
    REPORTS_DIR,
    eval_config,
)

os.environ.setdefault("RERANKER_TIMEOUT_S", str(eval_config.reranker_timeout_s))

from backend.evals.ragas_eval import METRIC_INPUTS, open_metrics, score_samples
from backend.evals.retrieval_metrics import (
    QueryRetrievalMetrics,
    aggregate_retrieval_metrics,
    evaluate_query_retrieval,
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
from backend.evals.runners.run_retrieval_eval import _extract_candidate_refs_from_chunks
from backend.evals.sql_validator import validate_answer_record


async def _collect_e2e_traces(
    records: Sequence[dict[str, Any]],
    *,
    top_k: int,
    candidate_k: int,
    retrieval_enabled: bool,
) -> list[dict[str, Any]]:
    from backend.app.services.rag_service import RAGService

    rag = RAGService()
    await rag.initialize()
    traces: list[dict[str, Any]] = []
    try:
        for rec in records:
            history_str = format_history_str(rec.get("conversation_history"))
            resp = await rag.chat(
                query=str(rec["query"]),
                session_id=str(rec.get("session_group_id") or rec["query_id"]),
                history=history_str,
                retrieval_enabled=retrieval_enabled,
                top_k=top_k,
                candidate_k=candidate_k,
                include_eval_trace=True,
            )
            trace_dict = resp.eval_trace.model_dump() if resp.eval_trace is not None else {}
            traces.append(
                {
                    "query_id": rec["query_id"],
                    "query": rec["query"],
                    "rewrite": resp.rewrite.model_dump(),
                    "answer": resp.answer.model_dump(),
                    "chunks": _extract_candidate_refs_from_chunks(resp.chunks),
                    "eval_trace": trace_dict,
                }
            )
    finally:
        await rag.close()
    return traces


def _answer_to_text(answer: dict[str, Any]) -> str:
    parts = [
        str(answer.get("sql") or "").strip(),
        str(answer.get("explanation") or "").strip(),
        str(answer.get("optimization_notes") or "").strip(),
        str(answer.get("assumptions") or "").strip(),
    ]
    return "\n\n".join(p for p in parts if p)


def _reference_to_text(ref: dict[str, Any]) -> str:
    parts = [
        str(ref.get("sql") or "").strip(),
        str(ref.get("explanation") or "").strip(),
    ]
    return "\n\n".join(p for p in parts if p)


async def evaluate_e2e_traces(
    records: Sequence[dict[str, Any]],
    traces: Sequence[dict[str, Any]],
    *,
    manifest_by_chunk_id: dict[str, dict[str, Any]],
    manifest_by_source: dict[str, dict[str, Any]],
    metrics: dict[str, Any] | None = None,
    use_pg_fallback: bool = True,
    top_k: int = eval_config.default_top_k,
    candidate_k: int = eval_config.default_candidate_k,
    bootstrap_resamples: int = eval_config.bootstrap_resamples,
) -> dict[str, Any]:
    """Score saved or live answers against the same rendered context used for generation."""
    trace_by_qid = {str(t.get("query_id") or ""): t for t in traces}
    session_group_by_qid = {
        str(r["query_id"]): str(r.get("session_group_id") or r["query_id"])
        for r in records
    }

    sql_reports: list[dict[str, Any]] = []
    retrieval_pq: list[QueryRetrievalMetrics] = []
    stratum2_sql_outcomes: list[bool] = []
    all_sql_outcomes: list[bool] = []
    stratum6_refuse_outcomes: list[bool] = []
    stratum6_clarify_outcomes: list[bool] = []
    stratum6_all_outcomes: list[bool] = []
    entity_coverages: list[float] = []
    groundedness_scores: list[float] = []

    gen_fallbacks = 0
    gen_parse_errors = 0
    rerank_fallbacks = 0
    rewrite_fallbacks = 0
    gen_latencies: list[float] = []
    total_latencies: list[float] = []
    gen_in_tokens = 0
    gen_out_tokens = 0

    ragas_samples: list[dict[str, Any]] = []

    for rec in records:
        qid = str(rec["query_id"])
        tr = trace_by_qid.get(qid)
        if tr is None:
            raise ValueError(f"Missing E2E trace for {qid}")

        ans = tr.get("answer") or {}
        eval_trace = tr.get("eval_trace") or {}
        tel = eval_trace.get("telemetry") or {}
        rendered_ctx = str(eval_trace.get("rendered_context") or "")

        if tel.get("generation_fallback"):
            gen_fallbacks += 1
        if tel.get("generation_parse_error"):
            gen_parse_errors += 1
        if tel.get("rerank_fallback"):
            rerank_fallbacks += 1
        if tel.get("rewrite_fallback"):
            rewrite_fallbacks += 1
        gen_latencies.append(float(tel.get("generation_ms") or 0.0))
        total_latencies.append(float(tel.get("total_ms") or 0.0))
        gen_in_tokens += int(tel.get("generator_in_tokens") or 0)
        gen_out_tokens += int(tel.get("generator_out_tokens") or 0)

        val_report = validate_answer_record(
            rec,
            ans,
            rendered_context=rendered_ctx,
            use_pg_fallback=use_pg_fallback,
        )
        sql_reports.append(val_report.to_dict())
        entity_coverages.append(val_report.groundedness.answer_coverage)
        groundedness_scores.append(val_report.groundedness.groundedness_score)

        if not val_report.syntax.empty or val_report.expect_sql:
            all_sql_outcomes.append(val_report.sql_passed)
        if str(rec.get("stratum") or "") == "sql_syntax":
            stratum2_sql_outcomes.append(val_report.sql_passed)

        behavior = str(rec.get("expected_behavior") or "answer")
        if str(rec.get("stratum") or "") == "negative_or_version_trap" or behavior in {"refuse", "clarify_pg18_change"}:
            stratum6_all_outcomes.append(val_report.routing.compliant)
            if behavior == "refuse":
                stratum6_refuse_outcomes.append(val_report.routing.compliant)
            elif behavior == "clarify_pg18_change":
                stratum6_clarify_outcomes.append(val_report.routing.compliant)

        rel_groups = rec.get("relevant_groups") or []
        qm = evaluate_query_retrieval(
            qid,
            tr.get("chunks") or [],
            rel_groups,
            cutoffs=(1, 3, top_k),
            hard_negative_chunk_ids=rec.get("hard_negative_chunk_ids") or [],
            pool_chunk_ids=eval_trace.get("fusion_order_ids") or None,
            manifest_by_chunk_id=manifest_by_chunk_id,
            manifest_by_source=manifest_by_source,
        )
        retrieval_pq.append(qm)

        ragas_samples.append(
            {
                "query_id": qid,
                "user_input": str(rec.get("resolved_query") or rec["query"]),
                "retrieved_contexts": [rendered_ctx] if rendered_ctx else [],
                "response": _answer_to_text(ans),
                "reference": _reference_to_text(rec.get("reference_answer") or {}),
            }
        )

    ret_agg = aggregate_retrieval_metrics(retrieval_pq)
    ret_cis = build_metric_cis(
        retrieval_pq,
        session_group_by_qid,
        [m for m in (f"NDCG@{top_k}", f"MRR@{top_k}", f"Recall@{top_k}") if m in ret_agg["means"]],
        n_resamples=bootstrap_resamples,
    )

    ragas_summary = await score_samples(ragas_samples, metrics) if metrics else {"status": "skipped"}

    evaluated_n = len(sql_reports)
    denom = float(evaluated_n) if evaluated_n > 0 else 1.0
    sql_valid_rate = (sum(1 for x in all_sql_outcomes if x) / float(len(all_sql_outcomes))) if all_sql_outcomes else None
    stratum2_sql_rate = (sum(1 for x in stratum2_sql_outcomes if x) / float(len(stratum2_sql_outcomes))) if stratum2_sql_outcomes else None
    stratum6_compliance = (sum(1 for x in stratum6_all_outcomes if x) / float(len(stratum6_all_outcomes))) if stratum6_all_outcomes else None
    stratum6_refuse_rate = (sum(1 for x in stratum6_refuse_outcomes if x) / float(len(stratum6_refuse_outcomes))) if stratum6_refuse_outcomes else None
    stratum6_clarify_rate = (sum(1 for x in stratum6_clarify_outcomes if x) / float(len(stratum6_clarify_outcomes))) if stratum6_clarify_outcomes else None

    # Gate 2 checks (eval_plan.md §6.3)
    gate2_failures: list[str] = []
    if evaluated_n == 0:
        gate2_failures.append("No queries evaluated")
    if gen_fallbacks > 0:
        gate2_failures.append(f"generation_fallback_count={gen_fallbacks} > 0")
    if rerank_fallbacks > 0:
        gate2_failures.append(f"rerank_fallback_count={rerank_fallbacks} > 0")
    if stratum2_sql_rate is not None and stratum2_sql_rate < 0.98:
        gate2_failures.append(f"Stratum 2 SQL parse validity {stratum2_sql_rate:.3f} < 0.98")
    if stratum6_compliance is not None and stratum6_compliance < 0.95:
        gate2_failures.append(f"Stratum 6 compliance {stratum6_compliance:.3f} < 0.95")

    if ragas_summary["status"] == "incomplete":
        gate2_failures.append("Ragas scoring incomplete (see ragas.errors)")
    faithfulness = ragas_summary.get("means", {}).get("faithfulness")
    if faithfulness is not None and faithfulness < 0.90:
        gate2_failures.append(f"Ragas mean faithfulness {faithfulness:.3f} < 0.90")

    return {
        "report_type": "e2e_eval_gate2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "top_k": top_k,
            "candidate_k": candidate_k,
            "use_pg_fallback": use_pg_fallback,
            "bootstrap_resamples": bootstrap_resamples,
        },
        "reliability": {
            "evaluated_queries": evaluated_n,
            "rewrite_fallback_count": rewrite_fallbacks,
            "rerank_fallback_count": rerank_fallbacks,
            "generation_fallback_count": gen_fallbacks,
            "generation_fallback_rate": round(gen_fallbacks / denom, 6),
            "generation_parse_error_count": gen_parse_errors,
        },
        "deterministic_sql_and_routing": {
            "all_sql_valid_rate": round(sql_valid_rate, 4) if sql_valid_rate is not None else None,
            "stratum2_sql_valid_rate": round(stratum2_sql_rate, 4) if stratum2_sql_rate is not None else None,
            "required_entity_coverage_mean": round(sum(entity_coverages) / denom, 4) if evaluated_n else 0.0,
            "deterministic_groundedness_mean": round(sum(groundedness_scores) / denom, 4) if evaluated_n else 0.0,
            "stratum6_compliance_rate": round(stratum6_compliance, 4) if stratum6_compliance is not None else None,
            "stratum6_refuse_rate": round(stratum6_refuse_rate, 4) if stratum6_refuse_rate is not None else None,
            "stratum6_clarify_rate": round(stratum6_clarify_rate, 4) if stratum6_clarify_rate is not None else None,
        },
        "retrieval": {
            "means": ret_agg["means"],
            "bootstrap_cis": ret_cis,
        },
        "ragas": ragas_summary,
        "latency_ms": {
            "generation_ms": latency_percentiles(gen_latencies),
            "total_ms": latency_percentiles(total_latencies),
        },
        "generator_tokens": {
            "input_tokens": gen_in_tokens,
            "output_tokens": gen_out_tokens,
        },
        "per_query_validation": sql_reports,
        "gate2": {
            "passed": len(gate2_failures) == 0,
            "failures": gate2_failures,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gate 2 end-to-end RAG evaluation (Ragas answer quality and PostgreSQL-specific checks)."
    )
    parser.add_argument("--dataset", type=Path, default=GOLDEN_DATASET_PATH, help="Path to golden JSONL dataset.")
    parser.add_argument("--manifest", type=Path, default=CORPUS_MANIFEST_PATH, help="Path to corpus_manifest.json.")
    parser.add_argument("--split", default="ci_regression", help="Dataset split filter (default: ci_regression).")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries.")
    parser.add_argument("--top-k", type=int, default=eval_config.default_top_k, help="Top-k chunks passed to generator.")
    parser.add_argument("--candidate-k", type=int, default=eval_config.default_candidate_k, help="Fusion candidate_k.")
    parser.add_argument("--no-retrieval", action="store_true", help="Disable retrieval during live /chat run.")
    parser.add_argument("--no-pg-fallback", action="store_true", help="Disable read-only PG18 PREPARE SQL fallback.")
    parser.add_argument("--skip-ragas", "--skip-judge", action="store_true", help="Run deterministic checks only.")
    parser.add_argument("--judge-provider", help="Ragas evaluator provider (openai or anthropic).")
    parser.add_argument("--judge-model", help="Non-Gemini model used by Ragas.")
    parser.add_argument("--judge-base-url", help="Evaluator API base URL.")
    parser.add_argument("--ragas-metrics", nargs="+", choices=METRIC_INPUTS, help="Metrics to score (default: faithfulness).")
    parser.add_argument("--run-ragas", action="store_true", help="Run the original set of four Ragas metrics.")
    parser.add_argument("--offline-traces", type=Path, default=None, help="Replay saved E2E traces JSONL.")
    parser.add_argument("--save-traces", type=Path, default=None, help="Save live E2E traces to JSONL.")
    parser.add_argument("--bootstrap-resamples", type=int, default=eval_config.bootstrap_resamples, help="Bootstrap resamples.")
    parser.add_argument("--output", type=Path, default=None, help="Output report JSON path.")
    parser.add_argument("--fail-on-gate", action="store_true", help="Exit with code 1 if Gate 2 fails.")
    return parser


async def _run(args: argparse.Namespace) -> int:
    records = load_dataset(args.dataset, split=args.split, limit=args.limit)
    if not records:
        raise SystemExit(f"No records matched in {args.dataset} (split={args.split!r}).")

    scoring = nullcontext(({}, None, None))
    if args.run_ragas or not args.skip_ragas:
        names = args.ragas_metrics or (tuple(METRIC_INPUTS) if args.run_ragas else ("faithfulness",))
        scoring = open_metrics(names, args.judge_provider, args.judge_model, args.judge_base_url)

    async with scoring as (metrics, provider, model):
        by_cid, by_src = load_manifest_lookup(args.manifest)
        if args.offline_traces is not None:
            traces = load_jsonl(args.offline_traces)
        else:
            traces = await _collect_e2e_traces(
                records,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                retrieval_enabled=not args.no_retrieval,
            )
            if args.save_traces is not None:
                write_jsonl(args.save_traces, traces)

        report = await evaluate_e2e_traces(
            records,
            traces,
            manifest_by_chunk_id=by_cid,
            manifest_by_source=by_src,
            metrics=metrics,
            use_pg_fallback=not args.no_pg_fallback,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            bootstrap_resamples=args.bootstrap_resamples,
        )
    if metrics:
        report["ragas"].update(provider=provider, model=model)
    report_path = write_json_report(report, args.output, prefix="e2e_eval", reports_dir=REPORTS_DIR)
    print(
        json.dumps(
            {
                "report_path": str(report_path),
                "gate2": report["gate2"],
                "reliability": report["reliability"],
                "deterministic_sql_and_routing": report["deterministic_sql_and_routing"],
                "retrieval_means": report["retrieval"]["means"],
                "ragas_status": report["ragas"]["status"],
                "ragas_means": report["ragas"].get("means", {}),
            },
            indent=2,
        )
    )
    if report["ragas"]["status"] == "incomplete":
        return 1
    if args.fail_on_gate and not report["gate2"]["passed"]:
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except (ImportError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
