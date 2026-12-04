"""Unit tests for RetrieverService math helpers, intent weights, FTS connection safety, and EvalTrace."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from backend.app.services import retriever as retriever_mod
from backend.app.services.jev_reranker import JevRerankOutcome
from backend.app.services.retriever import (
    RetrieverService,
    _distance_to_similarity,
    _doc_identity,
    _kendall_tau,
    _min_max_norm,
    _overlap_at_k,
)
from backend.tests.conftest import FakeAsyncpgConnection, FakeVectorStore, make_doc


class _FakeBGEReranker:
    def __init__(self, scores: list[float] | None = None, error: Exception | None = None) -> None:
        self.scores = scores
        self.error = error
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.append(pairs)
        if self.error is not None:
            raise self.error
        if self.scores is not None:
            return list(self.scores[: len(pairs)])
        return [float(len(pairs) - idx) for idx in range(len(pairs))]


class TestRetrieverMathHelpers(unittest.TestCase):
    def test_doc_identity_variants(self) -> None:
        explicit = make_doc("body", heading="Description", chunk_id="explicit-id-1")
        self.assertEqual(_doc_identity(explicit), "explicit-id-1")

        text_a = "Partial index body A"
        text_b = "Partial index body B"
        sha_a = hashlib.sha1(text_a.encode("utf-8")).hexdigest()[:16]
        doc_a = make_doc(text_a, heading="Description")
        doc_b = make_doc(text_b, heading="Description")
        self.assertEqual(_doc_identity(doc_a), f"Description#{sha_a}")
        self.assertNotEqual(_doc_identity(doc_a), _doc_identity(doc_b))

        no_heading = make_doc(text_a, heading="   ")
        self.assertEqual(_doc_identity(no_heading), sha_a)

    def test_distance_to_similarity(self) -> None:
        self.assertAlmostEqual(_distance_to_similarity(0.0), 1.0)
        self.assertAlmostEqual(_distance_to_similarity(0.25), 0.75)
        self.assertAlmostEqual(_distance_to_similarity(1.0), 0.0)
        self.assertAlmostEqual(_distance_to_similarity(1.75), 0.0)
        self.assertAlmostEqual(_distance_to_similarity(-0.3), 1.0)
        self.assertAlmostEqual(_distance_to_similarity("bad"), 0.0)  # type: ignore[arg-type]

    def test_min_max_norm(self) -> None:
        self.assertEqual(_min_max_norm({}), {})
        self.assertEqual(_min_max_norm({"a": 5.0}), {"a": 1.0})
        self.assertEqual(_min_max_norm({"a": 2.5, "b": 2.5}), {"a": 1.0, "b": 1.0})
        normed = _min_max_norm({"lo": 1.0, "mid": 3.0, "hi": 5.0})
        self.assertAlmostEqual(normed["lo"], 0.0)
        self.assertAlmostEqual(normed["mid"], 0.5)
        self.assertAlmostEqual(normed["hi"], 1.0)

    def test_kendall_tau(self) -> None:
        self.assertIsNone(_kendall_tau([], []))
        self.assertIsNone(_kendall_tau(["a"], ["a"]))
        self.assertIsNone(_kendall_tau(["a", "b"], ["a", "c"]))
        self.assertAlmostEqual(_kendall_tau(["a", "b", "c"], ["a", "b", "c"]) or 0.0, 1.0)
        self.assertAlmostEqual(_kendall_tau(["a", "b", "c"], ["c", "b", "a"]) or 0.0, -1.0)
        # 1 discordant pair out of 3: (2 - 1) / 3 = 1/3
        self.assertAlmostEqual(_kendall_tau(["a", "b", "c"], ["a", "c", "b"]) or 0.0, 1.0 / 3.0)

    def test_overlap_at_k(self) -> None:
        self.assertAlmostEqual(_overlap_at_k(["a", "b"], ["a", "b"], 0), 0.0)
        self.assertAlmostEqual(_overlap_at_k([], [], 3), 0.0)
        self.assertAlmostEqual(_overlap_at_k(["a", "b", "c"], ["a", "d", "e"], 1), 1.0)
        # top-3: {a,b,c} & {a,d,e} = {a}, union size 5 -> 1/5
        self.assertAlmostEqual(_overlap_at_k(["a", "b", "c"], ["a", "d", "e"], 3), 0.2)


class TestRetrieverAsyncBehavior(unittest.IsolatedAsyncioTestCase):
    async def test_fixed_intent_weights_all_seven_intents(self) -> None:
        doc_vec = make_doc("vector only content", heading="VecDoc", chunk_id="vec-only")
        doc_fts = make_doc("fts only content", heading="FtsDoc", chunk_id="fts-only")

        expected_weights = {
            "sql_syntax": (0.4, 0.6),
            "api_lookup": (0.4, 0.6),
            "configuration": (0.4, 0.6),
            "entity": (0.4, 0.6),
            "code": (0.4, 0.6),
            "syntax": (0.4, 0.6),
            "conceptual": (0.7, 0.3),
            "definition": (0.7, 0.3),
            "explanation": (0.7, 0.3),
            "how_to": (0.5, 0.5),
            "debugging": (0.5, 0.5),
            "unknown_intent": (0.5, 0.5),
        }

        for intent, (v_w, f_w) in expected_weights.items():
            svc = RetrieverService()
            svc._initialized = True
            svc._store = FakeVectorStore(default_results=[(doc_vec, 0.1)])
            svc._fetch_fts_results_with_error = AsyncMock(  # type: ignore[method-assign]
                return_value=([(doc_fts, 0.9)], 1.0, None)
            )
            pool = await svc._collect_candidates(["test query"], intent=intent, candidate_k=10)
            # Single-item branch min-max normalizes to 1.0; missing branch gets 0.0.
            self.assertAlmostEqual(pool.fusion_scores["vec-only"], v_w, msg=f"intent={intent}")
            self.assertAlmostEqual(pool.fusion_scores["fts-only"], f_w, msg=f"intent={intent}")

    async def test_fetch_fts_results_closes_connection_on_error_and_parses_rows(self) -> None:
        svc = RetrieverService()
        err_conn = FakeAsyncpgConnection(fetch_error=RuntimeError("FTS query failed"))

        with patch.object(retriever_mod.asyncpg, "connect", AsyncMock(return_value=err_conn)):
            results, elapsed_ms, err = await svc._fetch_fts_results_with_error("bad & query", limit=5)

        self.assertEqual(results, [])
        self.assertGreaterEqual(elapsed_ms, 0.0)
        self.assertEqual(err, "RuntimeError: FTS query failed")
        self.assertTrue(err_conn.closed)
        self.assertEqual(err_conn.close_calls, 1)

        # Wrapper _fetch_fts_results also closes connection on error and returns []
        err_conn2 = FakeAsyncpgConnection(fetch_error=ValueError("syntax"))
        with patch.object(retriever_mod.asyncpg, "connect", AsyncMock(return_value=err_conn2)):
            wrapped = await svc._fetch_fts_results("bad", limit=5)
        self.assertEqual(wrapped, [])
        self.assertEqual(err_conn2.close_calls, 1)

        # Happy path: handles JSON-string and dict langchain_metadata and closes connection
        ok_conn = FakeAsyncpgConnection(
            rows=[
                {
                    "content": "CREATE INDEX docs",
                    "langchain_metadata": '{"heading": "CREATE INDEX", "source": "s1.json", "level": 3}',
                    "rank": 0.88,
                },
                {
                    "content": "VACUUM docs",
                    "langchain_metadata": {"heading": "VACUUM", "source": "s2.json", "level": 3},
                    "rank": 0.44,
                },
            ]
        )
        with patch.object(retriever_mod.asyncpg, "connect", AsyncMock(return_value=ok_conn)):
            ok_results, _, ok_err = await svc._fetch_fts_results_with_error("CREATE INDEX", limit=5)
        self.assertIsNone(ok_err)
        self.assertEqual(len(ok_results), 2)
        self.assertEqual(ok_results[0][0].metadata["heading"], "CREATE INDEX")
        self.assertAlmostEqual(ok_results[0][1], 0.88)
        self.assertEqual(ok_results[1][0].metadata["heading"], "VACUUM")
        self.assertEqual(ok_conn.close_calls, 1)

    async def test_eval_trace_full_union_pool_and_truncation_boundary(self) -> None:
        # 5 distinct union docs: 3 from vector, 3 from FTS (c2 in both).
        d1 = make_doc("doc 1 body", heading="H1", source="s1.json", level=3, chunk_id="c1")
        d2 = make_doc("doc 2 body", heading="H2", source="s2.json", level=3, chunk_id="c2")
        d3 = make_doc("doc 3 body", heading="H3", source="s3.json", level=3, chunk_id="c3")
        d4 = make_doc("doc 4 body", heading="H4", source="s4.json", level=4, chunk_id="c4")
        d5 = make_doc("doc 5 body", heading="H5", source="s5.json", level=4, chunk_id="c5")

        svc = RetrieverService()
        svc._initialized = True
        svc._store = FakeVectorStore(
            results_by_query={
                "q1": [(d1, 0.1), (d2, 0.2), (d3, 0.6)],
                "q2": [(d2, 0.15)],
            }
        )

        async def fake_fts(query: str, limit: int):
            if query == "q1":
                return [(d2, 0.9), (d4, 0.5)], 2.0, None
            return [(d5, 0.2)], 1.5, None

        svc._fetch_fts_results_with_error = fake_fts  # type: ignore[method-assign]
        fake_bge = _FakeBGEReranker(scores=[1.5, 4.0, 2.0])  # ranks for candidate_k=3

        with patch.object(retriever_mod, "_build_reranker", return_value=fake_bge):
            chunks, trace = await svc.retrieve_with_trace(
                search_queries=["q1", "q2"],
                rerank_query="q1",
                intent="conceptual",
                top_k=2,
                candidate_k=3,
            )

        self.assertEqual(len(chunks), 2)
        self.assertEqual(trace.candidate_k_requested, 3)
        self.assertEqual(trace.total_union_candidates, 5)
        self.assertEqual(len(trace.fusion_order_ids), 3)
        self.assertEqual(len(trace.candidates), 5)
        self.assertEqual(trace.vector_only_ids, ["c1", "c2", "c3"])
        self.assertEqual(trace.fts_only_ids, ["c2", "c4", "c5"])
        self.assertEqual(len(trace.subquery_hits), 2)

        # First 3 candidates (fusion_rank <= 3) must have BGE scores/ranks; last 2 must be None.
        for item in trace.candidates[:3]:
            self.assertLessEqual(item.fusion_rank, 3)
            self.assertIsNotNone(item.bge_raw)
            self.assertIsNotNone(item.bge_norm)
            self.assertIsNotNone(item.bge_rank)
        for item in trace.candidates[3:]:
            self.assertGreater(item.fusion_rank, 3)
            self.assertIsNone(item.bge_raw)
            self.assertIsNone(item.bge_norm)
            self.assertIsNone(item.bge_rank)

        by_id = {c.chunk_id: c for c in trace.candidates}
        self.assertEqual(by_id["c2"].branch_presence, "both")
        self.assertEqual(by_id["c2"].matched_subqueries, ["q1", "q2"])
        self.assertEqual(by_id["c1"].branch_presence, "vector_only")
        self.assertEqual(by_id["c4"].branch_presence, "fts_only")
        self.assertFalse(trace.telemetry.rerank_fallback)

    async def test_compare_rerankers_eval_trace_and_error_fallbacks(self) -> None:
        d1 = make_doc("doc 1 body", heading="H1", chunk_id="c1")
        d2 = make_doc("doc 2 body", heading="H2", chunk_id="c2")
        d3 = make_doc("doc 3 body", heading="H3", chunk_id="c3")

        svc = RetrieverService()
        svc._initialized = True
        svc._store = FakeVectorStore(
            default_results=[(d1, 0.1), (d2, 0.3), (d3, 0.8)],
        )
        svc._fetch_fts_results_with_error = AsyncMock(  # type: ignore[method-assign]
            return_value=([(d3, 0.9), (d1, 0.4)], 1.0, None)
        )
        fake_bge = _FakeBGEReranker(scores=[3.0, 1.0])
        fake_jev = JevRerankOutcome(
            scores=[0.4, 0.9],
            latency_ms=42.0,
            input_tokens=110,
            output_tokens=12,
            calls=1,
            error=None,
            backend="jev/jev-1.13-free",
        )

        with patch.object(retriever_mod, "_build_reranker", return_value=fake_bge), patch(
            "backend.app.services.jev_reranker.rerank_with_jev",
            AsyncMock(return_value=fake_jev),
        ):
            res = await svc.compare_rerankers(
                search_queries=["q1"],
                rerank_query="q1",
                intent="sql_syntax",
                top_k=1,
                candidate_k=2,
                include_eval_trace=True,
            )

        trace = res["eval_trace"]
        self.assertEqual(trace.total_union_candidates, 3)
        self.assertEqual(trace.candidate_k_requested, 2)
        self.assertEqual(trace.telemetry.jev_in_tokens, 110)
        self.assertEqual(trace.telemetry.jev_out_tokens, 12)
        # Candidate beyond candidate_k=2 must have both bge_* and jev_* as None
        self.assertIsNone(trace.candidates[2].bge_raw)
        self.assertIsNone(trace.candidates[2].jev_score)
        self.assertIsNotNone(trace.candidates[0].jev_score)
        self.assertIsNotNone(trace.candidates[0].bge_raw)

        # Verify BGE failure falls back to fusion_fallback and sets telemetry
        failing_bge = _FakeBGEReranker(error=TimeoutError("rerank timeout"))
        with patch.object(retriever_mod, "_build_reranker", return_value=failing_bge):
            fb_chunks, fb_trace = await svc.retrieve_with_trace(
                search_queries=["q1"],
                rerank_query="q1",
                top_k=2,
                candidate_k=2,
            )
        self.assertTrue(all(c.scoring_method == "fusion_fallback" for c in fb_chunks))
        self.assertTrue(fb_trace.telemetry.rerank_fallback)
        self.assertIn("TimeoutError", fb_trace.telemetry.rerank_error or "")


if __name__ == "__main__":
    unittest.main()
