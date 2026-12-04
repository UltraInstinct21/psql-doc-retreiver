"""Unit tests for Pydantic schemas, EvalTrace models, and backwards-compatibility."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from backend.app.schemas.chat import (
    AnswerPayload,
    CandidateTraceItem,
    ChatRequest,
    ChatResponse,
    CompareMetrics,
    CompareRequest,
    CompareResponse,
    EvalTrace,
    QueryRewritePlan,
    RerankerBranch,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
    RewriteRequest,
    RewriteResponse,
    StageTelemetry,
    SubqueryHitTrace,
)


class TestSchemas(unittest.TestCase):
    def test_retrieved_chunk_additive_defaults_backwards_compat(self) -> None:
        chunk = RetrievedChunk(
            title="CREATE INDEX",
            score=0.91,
            snippet="CREATE INDEX constructs an index...",
            content="CREATE INDEX constructs an index on the specified columns.",
            source="1750_CREATE_INDEX.json",
        )
        self.assertEqual(chunk.rank, 0)
        self.assertEqual(chunk.scoring_method, "reranked")
        self.assertEqual(chunk.chunk_id, "")
        self.assertEqual(chunk.content_sha1, "")
        self.assertIsNone(chunk.level)
        self.assertIsNone(chunk.raw_vector_distance)
        self.assertIsNone(chunk.raw_fts_rank)
        self.assertEqual(chunk.matched_subqueries, [])

    def test_retrieved_chunk_additive_fields_populated(self) -> None:
        chunk = RetrievedChunk(
            title="11.8. Partial Indexes",
            score=0.85,
            snippet="Partial index",
            content="Full content",
            source="0245_11_8__Partial_Indexes.json",
            rank=1,
            chunk_id="11.8. Partial Indexes#0123456789abcdef",
            content_sha1="0123456789abcdef" * 2 + "01234567",
            level=3,
            raw_vector_distance=0.18,
            raw_fts_rank=0.42,
            matched_subqueries=["partial index", "WHERE predicate"],
        )
        self.assertEqual(chunk.chunk_id, "11.8. Partial Indexes#0123456789abcdef")
        self.assertEqual(len(chunk.content_sha1), 40)
        self.assertEqual(chunk.level, 3)
        self.assertAlmostEqual(chunk.raw_vector_distance or 0.0, 0.18)
        self.assertAlmostEqual(chunk.raw_fts_rank or 0.0, 0.42)
        self.assertEqual(chunk.matched_subqueries, ["partial index", "WHERE predicate"])

    def test_request_include_eval_trace_defaults_false_and_validation(self) -> None:
        chat_req = ChatRequest(query="What is io_method?")
        self.assertFalse(chat_req.include_eval_trace)
        self.assertTrue(chat_req.retrieval_enabled)
        self.assertIsNone(chat_req.candidate_k)
        self.assertIsNone(chat_req.top_k)

        rw_req = RewriteRequest(query="What is io_method?")
        self.assertFalse(rw_req.include_eval_trace)

        ret_req = RetrievalRequest(query="What is io_method?")
        self.assertFalse(ret_req.include_eval_trace)
        self.assertIsNone(ret_req.candidate_k)

        cmp_req = CompareRequest(query="What is io_method?")
        self.assertFalse(cmp_req.include_eval_trace)
        self.assertIsNone(cmp_req.candidate_k)

        for cls in (ChatRequest, RewriteRequest, RetrievalRequest, CompareRequest):
            with self.assertRaises(ValidationError):
                cls(query="")

    def test_response_eval_trace_defaults_none_and_roundtrips(self) -> None:
        plan = QueryRewritePlan(rewritten_query="io_method default")
        chunk = RetrievedChunk(
            title="19.4.5",
            score=0.9,
            snippet="io_method",
            content="io_method defaults to worker",
            source="19_4_5.json",
        )
        ans = AnswerPayload(sql="SHOW io_method;", explanation="Defaults to worker.")

        rw_resp = RewriteResponse(query="q", rewrite=plan)
        ret_resp = RetrievalResponse(query="q", rewrite=plan, chunks=[chunk])
        cmp_resp = CompareResponse(
            query="q",
            rewrite=plan,
            bge=RerankerBranch(backend="bge", chunks=[chunk]),
            jev=RerankerBranch(backend="jev", chunks=[chunk]),
            metrics=CompareMetrics(candidate_k=1, top_k=1),
        )
        chat_resp = ChatResponse(query="q", rewrite=plan, answer=ans, chunks=[chunk])

        for resp in (rw_resp, ret_resp, cmp_resp, chat_resp):
            self.assertIsNone(resp.eval_trace)

        trace = EvalTrace(
            candidate_k_requested=20,
            total_union_candidates=25,
            vector_only_ids=["c1", "c2"],
            fts_only_ids=["c2", "c1"],
            fusion_order_ids=["c1"],
            subquery_hits=[SubqueryHitTrace(query="q", vector_ids=["c1"], fts_ids=["c2"])],
            candidates=[
                CandidateTraceItem(
                    chunk_id="c1",
                    content_sha1="a" * 40,
                    title="19.4.5",
                    source="19_4_5.json",
                    level=4,
                    branch_presence="both",
                    vector_rank=1,
                    fts_rank=2,
                    fusion_rank=1,
                    vector_score=1.0,
                    fts_score=0.5,
                    fusion_score=0.7,
                )
            ],
            rendered_context="TITLE: 19.4.5",
            raw_rewrite_output='{"intent":"configuration"}',
            raw_generator_output='{"sql":"SHOW io_method;"}',
            telemetry=StageTelemetry(rewrite_ms=10.0, total_ms=50.0, generator_in_tokens=100),
        )
        dumped = trace.model_dump()
        reloaded = EvalTrace.model_validate(dumped)
        self.assertEqual(reloaded.candidate_k_requested, 20)
        self.assertEqual(reloaded.total_union_candidates, 25)
        self.assertEqual(reloaded.candidates[0].branch_presence, "both")
        self.assertEqual(reloaded.telemetry.generator_in_tokens, 100)


if __name__ == "__main__":
    unittest.main()
