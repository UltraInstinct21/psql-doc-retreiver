"""API contract tests for /api/v1/health, /rewrite, /retrieval, /compare, and /chat."""

from __future__ import annotations

import json
import unittest
import uuid

from backend.tests.conftest import (
    FakeRAGService,
    FakeSessionMemory,
    make_sample_chunk,
    mounted_test_client,
)


class TestAPIRoutes(unittest.TestCase):
    def test_health_route(self) -> None:
        rag = FakeRAGService(generation_enabled=True)
        with mounted_test_client(rag) as client:
            resp = client.get("/api/v1/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["app_name"], "postgres-rag-api")
        self.assertEqual(data["table_name"], "pg_docs_topicwise")
        self.assertTrue(data["retrieval_enabled"])
        self.assertTrue(data["generation_enabled"])

    def test_rewrite_route_backwards_compat_and_eval_trace(self) -> None:
        rag = FakeRAGService()
        with mounted_test_client(rag) as client:
            # Default (include_eval_trace omitted -> False)
            r_default = client.post("/api/v1/rewrite", json={"query": "How do partial indexes work?"})
            self.assertEqual(r_default.status_code, 200)
            body_default = r_default.json()
            self.assertEqual(body_default["query"], "How do partial indexes work?")
            self.assertIsNone(body_default["eval_trace"])
            self.assertIn("search_queries", body_default["rewrite"])

            # Explicit include_eval_trace=False
            r_false = client.post(
                "/api/v1/rewrite",
                json={"query": "How do partial indexes work?", "include_eval_trace": False},
            )
            self.assertEqual(r_false.status_code, 200)
            self.assertIsNone(r_false.json()["eval_trace"])

            # Opt-in include_eval_trace=True
            r_true = client.post(
                "/api/v1/rewrite",
                json={"query": "How do partial indexes work?", "include_eval_trace": True},
            )
            self.assertEqual(r_true.status_code, 200)
            body_true = r_true.json()
            self.assertIsNotNone(body_true["eval_trace"])
            self.assertEqual(body_true["eval_trace"]["raw_rewrite_output"], '{"intent":"conceptual"}')
            self.assertEqual(body_true["eval_trace"]["telemetry"]["rewriter_in_tokens"], 45)
            self.assertEqual(body_true["eval_trace"]["telemetry"]["rewriter_out_tokens"], 19)

            # Empty query validation -> 422
            r_bad = client.post("/api/v1/rewrite", json={"query": ""})
            self.assertEqual(r_bad.status_code, 422)

    def test_retrieval_route_backwards_compat_and_eval_trace(self) -> None:
        chunks = [make_sample_chunk(rank=1, chunk_id="c1"), make_sample_chunk(rank=2, chunk_id="c2")]
        rag = FakeRAGService(chunks=chunks)
        with mounted_test_client(rag) as client:
            r_off = client.post(
                "/api/v1/retrieval",
                json={"query": "partial indexes", "top_k": 2, "include_eval_trace": False},
            )
            self.assertEqual(r_off.status_code, 200)
            d_off = r_off.json()
            self.assertIsNone(d_off["eval_trace"])
            self.assertEqual(len(d_off["chunks"]), 2)
            self.assertEqual(d_off["chunks"][0]["chunk_id"], "c1")

            r_on = client.post(
                "/api/v1/retrieval",
                json={"query": "partial indexes", "top_k": 1, "candidate_k": 12, "include_eval_trace": True},
            )
            self.assertEqual(r_on.status_code, 200)
            d_on = r_on.json()
            self.assertEqual(len(d_on["chunks"]), 1)
            self.assertIsNotNone(d_on["eval_trace"])
            self.assertEqual(d_on["eval_trace"]["candidate_k_requested"], 12)
            self.assertEqual(rag.retriever.retrieve_calls[-1]["candidate_k"], 12)

    def test_compare_route_backwards_compat_and_eval_trace(self) -> None:
        chunks = [make_sample_chunk(rank=1, chunk_id="c1"), make_sample_chunk(rank=2, chunk_id="c2")]
        rag = FakeRAGService(chunks=chunks)
        with mounted_test_client(rag) as client:
            r_off = client.post(
                "/api/v1/compare",
                json={"query": "CREATE INDEX", "top_k": 2, "candidate_k": 15, "include_eval_trace": False},
            )
            self.assertEqual(r_off.status_code, 200)
            d_off = r_off.json()
            self.assertIsNone(d_off["eval_trace"])
            self.assertEqual(d_off["bge"]["backend"], "BAAI/bge-reranker-base")
            self.assertEqual(d_off["jev"]["backend"], "jev/jev-1.13-free")
            self.assertEqual(d_off["metrics"]["top_k"], 2)

            r_on = client.post(
                "/api/v1/compare",
                json={"query": "CREATE INDEX", "top_k": 2, "candidate_k": 15, "include_eval_trace": True},
            )
            self.assertEqual(r_on.status_code, 200)
            d_on = r_on.json()
            self.assertIsNotNone(d_on["eval_trace"])
            self.assertEqual(d_on["eval_trace"]["candidate_k_requested"], 15)
            self.assertEqual(d_on["eval_trace"]["candidates"][0]["jev_score"], 0.85)
            self.assertEqual(d_on["eval_trace"]["telemetry"]["rewriter_in_tokens"], 45)

    def test_chat_route_with_and_without_eval_trace_and_memory(self) -> None:
        rag = FakeRAGService()
        session_id = str(uuid.uuid4())
        mem = FakeSessionMemory(initial_history={session_id: [("What is AIO?", "Async I/O.")]})

        with mounted_test_client(rag, mem) as client:
            # Auto-generated session_id & include_eval_trace=False
            r_off = client.post(
                "/api/v1/chat",
                json={"query": "Show partial index syntax"},
            )
            self.assertEqual(r_off.status_code, 200)
            d_off = r_off.json()
            self.assertIsNone(d_off["eval_trace"])
            self.assertTrue(uuid.UUID(d_off["session_id"]))
            self.assertEqual(len(d_off["chunks"]), 1)
            self.assertIn("CREATE INDEX", d_off["answer"]["sql"])

            # Existing session_id & include_eval_trace=True & candidate_k
            r_on = client.post(
                "/api/v1/chat",
                json={
                    "query": "How does io_method configure it?",
                    "session_id": session_id,
                    "top_k": 3,
                    "candidate_k": 25,
                    "include_eval_trace": True,
                },
            )
            self.assertEqual(r_on.status_code, 200)
            d_on = r_on.json()
            self.assertEqual(d_on["session_id"], session_id)
            self.assertIsNotNone(d_on["eval_trace"])
            self.assertEqual(d_on["eval_trace"]["candidate_k_requested"], 25)
            self.assertIn("TITLE:", d_on["eval_trace"]["rendered_context"])
            self.assertIn("User: What is AIO?", rag.chat_calls[-1]["history"])
            # Memory saved JSON-serialized AnswerPayload
            self.assertEqual(mem.save_calls[-1][0], session_id)
            saved_ans = json.loads(mem.save_calls[-1][2])
            self.assertIn("sql", saved_ans)

            # retrieval_enabled=False with include_eval_trace=True
            r_noret = client.post(
                "/api/v1/chat",
                json={
                    "query": "Explain MVCC",
                    "retrieval_enabled": False,
                    "include_eval_trace": True,
                },
            )
            self.assertEqual(r_noret.status_code, 200)
            d_noret = r_noret.json()
            self.assertFalse(d_noret["retrieval_enabled"])
            self.assertEqual(d_noret["chunks"], [])
            self.assertEqual(d_noret["eval_trace"]["candidate_k_requested"], 0)


if __name__ == "__main__":
    unittest.main()
