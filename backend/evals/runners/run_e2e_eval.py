"""Gate 2 end-to-end RAG evaluation runner (/chat + sql_validator + cross-family judge + RAGAS)."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Sequence

from backend.evals.config import (
    CALIBRATION_DATASET_PATH,
    CORPUS_MANIFEST_PATH,
    GOLDEN_DATASET_PATH,
    REPORTS_DIR,
    eval_config,
)

os.environ.setdefault("RERANKER_TIMEOUT_S", str(eval_config.reranker_timeout_s))

from backend.evals.judge import (
    BINARY_CRITERIA,
    CrossFamilyJudge,
    JudgeEndpointConfig,
    PointwiseJudgment,
    calibrate_judge_against_human,
    run_optional_ragas_deepeval,
)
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


async def _run_judge_batch(
    judge: CrossFamilyJudge,
    records: Sequence[dict[str, Any]],
    trace_by_qid: dict[str, dict[str, Any]],
) -> dict[str, PointwiseJudgment]:
    judgments: dict[str, PointwiseJudgment] = {}
    for rec in records:
        qid = str(rec["query_id"])
        tr = trace_by_qid.get(qid)
        if tr is None:
            continue
        eval_trace = tr.get("eval_trace") or {}
        rendered_context = str(eval_trace.get("rendered_context") or "")
        ans = tr.get("answer") or {}
        judgments[qid] = await judge.score_pointwise(
            query_id=qid,
            query=str(rec.get("resolved_query") or rec["query"]),
            rendered_context=rendered_context,
            answer_payload=ans,
            key_nuggets=rec.get("key_nuggets") or (),
            expected_behavior=str(rec.get("expected_behavior") or "answer"),
        )
    return judgments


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


def evaluate_e2e_traces(
    records: Sequence[dict[str, Any]],
    traces: Sequence[dict[str, Any]],
    *,
    manifest_by_chunk_id: dict[str, dict[str, Any]],
    manifest_by_source: dict[str, dict[str, Any]],
    judge: CrossFamilyJudge | None = None,
    skip_judge: bool = False,
    run_ragas: bool = False,
    use_pg_fallback: bool = True,
    calibration_records: Sequence[dict[str, Any]] | None = None,
    top_k: int = eval_config.default_top_k,
    candidate_k: int = eval_config.default_candidate_k,
    bootstrap_resamples: int = eval_config.bootstrap_resamples,
) -> dict[str, Any]:
    """Run deterministic SQL/Stratum 6 checks, retrieval quality, optional cross-family judge & RAGAS."""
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
            continue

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
                "query": str(rec.get("resolved_query") or rec["query"]),
                "rendered_context": rendered_ctx,
                "answer_text": _answer_to_text(ans),
                "reference_answer_text": _reference_to_text(rec.get("reference_answer") or {}),
            }
        )

    ret_agg = aggregate_retrieval_metrics(retrieval_pq)
    ret_cis = build_metric_cis(
        retrieval_pq,
        session_group_by_qid,
        [m for m in (f"NDCG@{top_k}", f"MRR@{top_k}", f"Recall@{top_k}") if m in ret_agg["means"]],
        n_resamples=bootstrap_resamples,
    )

    judge_summary: dict[str, Any] = {"status": "skipped"}
    judgments_by_qid: dict[str, PointwiseJudgment] = {}
    if not skip_judge and judge is not None:
        if not judge.is_configured:
            judge_summary = {
                "status": "skipped_missing_api_key",
                "model": judge.config.model,
                "provider": judge.config.provider,
                "reason": "Set EVAL_JUDGE_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY to enable cross-family judge.",
            }
        else:
            judgments_by_qid = asyncio.run(_run_judge_batch(judge, records, trace_by_qid))
            valid_judgments = [j for j in judgments_by_qid.values() if not j.error and j.criteria]
            crit_means: dict[str, float] = {}
            for crit in BINARY_CRITERIA:
                vals = [j.criteria[crit].verdict for j in valid_judgments if crit in j.criteria]
                if vals:
                    crit_means[crit] = round(sum(vals) / float(len(vals)), 4)
            judge_summary = {
                "status": "completed",
                "model": judge.config.model,
                "provider": judge.config.provider,
                "judged_count": len(valid_judgments),
                "error_count": len(judgments_by_qid) - len(valid_judgments),
                "criterion_pass_rates": crit_means,
                "overall_pass_rate": (
                    round(sum(j.pass_rate for j in valid_judgments) / len(valid_judgments), 4)
                    if valid_judgments
                    else None
                ),
                "per_query": {qid: j.to_dict() for qid, j in judgments_by_qid.items()},
            }
            if calibration_records:
                judge_summary["calibration"] = calibrate_judge_against_human(
                    calibration_records,
                    list(judgments_by_qid.values()),
                )

    ragas_summary = (
        run_optional_ragas_deepeval(ragas_samples)
        if run_ragas
        else {"status": "skipped_flag_not_set", "context_source": "eval_trace.rendered_context"}
    )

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

    crit_rates = judge_summary.get("criterion_pass_rates") or {}
    if "strictly_grounded_in_context" in crit_rates and crit_rates["strictly_grounded_in_context"] < 0.90:
        gate2_failures.append(
            f"Judge strictly_grounded_in_context={crit_rates['strictly_grounded_in_context']:.3f} < 0.90"
        )
    cal = judge_summary.get("calibration")
    if isinstance(cal, dict) and cal.get("aligned_items", 0) > 0 and not cal.get("gate_passed", True):
        gate2_failures.append(
            f"Judge calibration kappa failed (macro={cal.get('macro_kappa')}, min={cal.get('min_kappa')})"
        )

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
        "judge": judge_summary,
        "ragas_deepeval": ragas_summary,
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
        description="Gate 2 end-to-end RAG evaluation (/chat + sql_validator + cross-family judge + RAGAS)."
    )
    parser.add_argument("--dataset", type=Path, default=GOLDEN_DATASET_PATH, help="Path to golden JSONL dataset.")
    parser.add_argument("--manifest", type=Path, default=CORPUS_MANIFEST_PATH, help="Path to corpus_manifest.json.")
    parser.add_argument("--split", default="ci_regression", help="Dataset split filter (default: ci_regression).")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries.")
    parser.add_argument("--top-k", type=int, default=eval_config.default_top_k, help="Top-k chunks passed to generator.")
    parser.add_argument("--candidate-k", type=int, default=eval_config.default_candidate_k, help="Fusion candidate_k.")
    parser.add_argument("--no-retrieval", action="store_true", help="Disable retrieval during live /chat run.")
    parser.add_argument("--no-pg-fallback", action="store_true", help="Disable read-only PG18 PREPARE SQL fallback.")
    parser.add_argument("--skip-judge", action="store_true", help="Skip cross-family LLM judge scoring.")
    parser.add_argument("--judge-provider", default=None, help="Judge provider override ('anthropic' or 'openai').")
    parser.add_argument("--judge-model", default=None, help="Non-Gemini judge model override.")
    parser.add_argument("--judge-base-url", default=None, help="Optional OpenAI-compatible judge endpoint URL.")
    parser.add_argument("--run-ragas", action="store_true", help="Run optional RAGAS/DeepEval adapter over rendered_context.")
    parser.add_argument("--calibration-file", type=Path, default=None, help=f"Optional human calibration JSONL (e.g. {CALIBRATION_DATASET_PATH}).")
    parser.add_argument("--offline-traces", type=Path, default=None, help="Replay saved E2E traces JSONL.")
    parser.add_argument("--save-traces", type=Path, default=None, help="Save live E2E traces to JSONL.")
    parser.add_argument("--bootstrap-resamples", type=int, default=eval_config.bootstrap_resamples, help="Bootstrap resamples.")
    parser.add_argument("--output", type=Path, default=None, help="Output report JSON path.")
    parser.add_argument("--fail-on-gate", action="store_true", help="Exit with code 1 if Gate 2 fails.")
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
            _collect_e2e_traces(
                records,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                retrieval_enabled=not args.no_retrieval,
            )
        )
        if args.save_traces is not None:
            write_jsonl(args.save_traces, traces)

    judge: CrossFamilyJudge | None = None
    if not args.skip_judge:
        cfg = JudgeEndpointConfig.from_env(
            provider=args.judge_provider,
            model=args.judge_model,
            base_url=args.judge_base_url,
        )
        judge = CrossFamilyJudge(cfg)

    cal_records = load_jsonl(args.calibration_file) if args.calibration_file and args.calibration_file.exists() else None
    report = evaluate_e2e_traces(
        records,
        traces,
        manifest_by_chunk_id=by_cid,
        manifest_by_source=by_src,
        judge=judge,
        skip_judge=args.skip_judge,
        run_ragas=args.run_ragas,
        use_pg_fallback=not args.no_pg_fallback,
        calibration_records=cal_records,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    report_path = write_json_report(report, args.output, prefix="e2e_eval", reports_dir=REPORTS_DIR)
    print(
        json.dumps(
            {
                "report_path": str(report_path),
                "gate2": report["gate2"],
                "reliability": report["reliability"],
                "deterministic_sql_and_routing": report["deterministic_sql_and_routing"],
                "retrieval_means": report["retrieval"]["means"],
                "judge_status": report["judge"].get("status"),
            },
            indent=2,
        )
    )
    if args.fail_on_gate and not report["gate2"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
