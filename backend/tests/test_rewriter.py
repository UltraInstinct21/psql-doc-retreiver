"""Unit tests for QueryRewriter plan normalization, regex fallback, and trace capture."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend.app.services import rewriter as rewriter_mod
from backend.app.services.rewriter import QueryRewriter
from backend.tests.conftest import FakeChain, FakeUsageMessage


def _build_offline_rewriter() -> QueryRewriter:
    with patch.object(rewriter_mod, "settings", SimpleNamespace(gemini_api_key=None, gemini_model="gemini-2.5-flash", query_rewrite_limit=4)):
        return QueryRewriter()


class TestQueryRewriter(unittest.TestCase):
    def test_default_plan(self) -> None:
        rw = _build_offline_rewriter()
        plan = rw._default_plan("How do partial indexes work?")
        self.assertEqual(plan.intent, "conceptual")
        self.assertEqual(plan.rewritten_query, "How do partial indexes work?")
        self.assertEqual(plan.search_queries, ["How do partial indexes work?"])
        self.assertEqual(plan.rerank_query, "How do partial indexes work?")

    def test_normalize_plan_prepends_raw_query_and_respects_limit(self) -> None:
        rw = _build_offline_rewriter()
        raw = """{
            "intent": "sql_syntax",
            "rewritten_query": "CREATE INDEX partial WHERE predicate",
            "search_queries": ["q1", "q2", "q3", "q4", "q5"],
            "rerank_query": "PostgreSQL CREATE INDEX partial WHERE",
            "entities": {"table_name": "orders", "function_name": null},
            "difficulty": "advanced"
        }"""
        with patch.object(rewriter_mod, "settings", SimpleNamespace(query_rewrite_limit=4)):
            plan, fallback = rw._normalize_plan_with_trace(raw, "raw user query")

        self.assertFalse(fallback)
        self.assertEqual(plan.intent, "sql_syntax")
        self.assertEqual(plan.difficulty, "advanced")
        self.assertEqual(plan.entities["table_name"], "orders")
        # Raw query prepended at index 0 and list truncated to query_rewrite_limit=4
        self.assertEqual(plan.search_queries, ["raw user query", "q1", "q2", "q3"])

    def test_normalize_plan_does_not_duplicate_raw_query(self) -> None:
        rw = _build_offline_rewriter()
        raw = '{"intent": "configuration", "rewritten_query": "io_method", "search_queries": ["q1", "io_method default", "q3"]}'
        with patch.object(rewriter_mod, "settings", SimpleNamespace(query_rewrite_limit=4)):
            plan = rw._normalize_plan(raw, "io_method default")
        self.assertEqual(plan.search_queries, ["q1", "io_method default", "q3"])

    def test_normalize_plan_regex_json_fence_fallback(self) -> None:
        rw = _build_offline_rewriter()
        raw = (
            "Here is the rewrite plan:\n"
            "```json\n"
            '{"intent": "api_lookup", "rewritten_query": "uuidv7 function", '
            '"search_queries": ["uuidv7 PostgreSQL 18"], "rerank_query": "uuidv7"}\n'
            "```\n"
            "Hope that helps!"
        )
        with patch.object(rewriter_mod, "settings", SimpleNamespace(query_rewrite_limit=4)):
            plan, fallback = rw._normalize_plan_with_trace(raw, "uuidv7?")

        self.assertFalse(fallback)
        self.assertEqual(plan.intent, "api_lookup")
        self.assertEqual(plan.rewritten_query, "uuidv7 function")
        self.assertEqual(plan.search_queries, ["uuidv7?", "uuidv7 PostgreSQL 18"])

    def test_normalize_plan_invalid_json_or_non_dict_returns_default(self) -> None:
        rw = _build_offline_rewriter()
        for bad_raw in ("not json at all", "[1, 2, 3]", "{broken json}"):
            plan, fallback = rw._normalize_plan_with_trace(bad_raw, "fallback query")
            self.assertTrue(fallback)
            self.assertEqual(plan.intent, "conceptual")
            self.assertEqual(plan.search_queries, ["fallback query"])


class TestQueryRewriterAsync(unittest.IsolatedAsyncioTestCase):
    async def test_rewrite_with_trace_no_chain_fallback(self) -> None:
        rw = _build_offline_rewriter()
        rw._chain = None
        res = await rw.rewrite_with_trace("What is io_method?")
        self.assertTrue(res.fallback)
        self.assertIsNone(res.raw_output)
        self.assertEqual(res.latency_ms, 0.0)
        self.assertEqual(res.plan.rewritten_query, "What is io_method?")

    async def test_rewrite_with_trace_success_and_tokens(self) -> None:
        rw = _build_offline_rewriter()
        payload = '{"intent": "configuration", "rewritten_query": "io_method default PostgreSQL 18", "search_queries": ["io_method worker io_uring"], "rerank_query": "io_method configuration"}'
        rw._chain = FakeChain(
            FakeUsageMessage(
                content=payload,
                usage_metadata={"input_tokens": 64, "output_tokens": 28},
            )
        )
        with patch.object(rewriter_mod, "settings", SimpleNamespace(query_rewrite_limit=4)):
            res = await rw.rewrite_with_trace("io_method default", history="User: hi")

        self.assertFalse(res.fallback)
        self.assertEqual(res.raw_output, payload)
        self.assertEqual(res.in_tokens, 64)
        self.assertEqual(res.out_tokens, 28)
        self.assertGreaterEqual(res.latency_ms, 0.0)
        self.assertEqual(res.plan.intent, "configuration")
        self.assertEqual(rw._chain.calls[0]["history"], "User: hi")

        # rewrite() returns the QueryRewritePlan directly
        plan = await rw.rewrite("io_method default")
        self.assertEqual(plan.intent, "configuration")

    async def test_rewrite_with_trace_chain_exception_fallback(self) -> None:
        rw = _build_offline_rewriter()
        rw._chain = FakeChain(error=RuntimeError("API quota exceeded"))
        res = await rw.rewrite_with_trace("SELECT 1")
        self.assertTrue(res.fallback)
        self.assertIsNone(res.raw_output)
        self.assertEqual(res.plan.rewritten_query, "SELECT 1")


if __name__ == "__main__":
    unittest.main()
