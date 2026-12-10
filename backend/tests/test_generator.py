"""Unit tests for AnswerGenerator context building, JSON parsing, and trace capture."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend.app.schemas.chat import QueryRewritePlan, RetrievedChunk
from backend.app.services import generator as generator_mod
from backend.app.services.generator import AnswerGenerator
from backend.tests.conftest import FakeChain, FakeUsageMessage


def _build_offline_generator() -> AnswerGenerator:
    with patch.object(
        generator_mod,
        "settings",
        SimpleNamespace(gemini_api_key=None, gemini_model="gemini-2.5-flash", max_context_chars_per_chunk=4000),
    ):
        return AnswerGenerator()


def _chunk(*, content: str, snippet: str = "fallback snippet", title: str = "T", source: str = "S") -> RetrievedChunk:
    return RetrievedChunk(
        title=title,
        score=0.99,
        snippet=snippet,
        content=content,
        source=source,
    )


class TestAnswerGenerator(unittest.TestCase):
    def test_default_answer(self) -> None:
        gen = _build_offline_generator()
        ans = gen._default_answer()
        self.assertEqual(ans.sql, "")
        self.assertEqual(ans.explanation, "Set GEMINI_API_KEY to enable answer generation.")

    def test_build_context_uses_full_content_with_char_cap_and_snippet_fallback(self) -> None:
        gen = _build_offline_generator()
        self.assertEqual(gen._build_context([]), "")

        long_body = "A" * 300 + "TAIL_MARKER"
        c_full = _chunk(content=long_body, snippet="A" * 240, title="19.4.5", source="19_4_5.json")
        c_empty_content = _chunk(content="   ", snippet="short fallback snippet", title="Fallback", source="fb.json")

        # Beyond 240-char snippet (no starvation), capped at max_context_chars_per_chunk
        with patch.object(generator_mod, "settings", SimpleNamespace(max_context_chars_per_chunk=305)):
            rendered = gen._build_context([c_full, c_empty_content])

        self.assertIn("TITLE: 19.4.5\nSOURCE: 19_4_5.json\nCONTENT: " + ("A" * 300) + "TAIL_", rendered)
        self.assertNotIn("TAIL_MARKER", rendered)
        self.assertIn("TITLE: Fallback\nSOURCE: fb.json\nCONTENT: short fallback snippet", rendered)
        self.assertIn("\n\n---\n\n", rendered)
        # Scores must not leak into LLM context
        self.assertNotIn("0.99", rendered)

    def test_build_context_selects_query_relevant_passage_from_long_chunk(self) -> None:
        gen = _build_offline_generator()
        intro = "General cluster options overview. " * 30
        target = "Directory --swap mode recommends --sync-method=fsync when swapping directories. "
        tail = "Additional unrelated options text. " * 10
        chunk = _chunk(content=intro + target + tail, title="Options", source="options.json")

        with patch.object(generator_mod, "settings", SimpleNamespace(max_context_chars_per_chunk=320)):
            rendered = gen._build_context([chunk], query="How do I run pg_upgrade using directory swapping?")

        self.assertIn("--sync-method=fsync", rendered)
        self.assertIn("--swap", rendered)

    def test_parse_payload_regex_fence_and_error_fallbacks(self) -> None:
        gen = _build_offline_generator()

        fenced = (
            "Sure, here is the response:\n"
            "```json\n"
            '{"sql": "SHOW io_method;", "explanation": "Default is worker.", '
            '"optimization_notes": "Use io_uring on Linux.", "assumptions": "PG 18"}\n'
            "```"
        )
        ans, fallback, err = gen._parse_payload_with_trace(fenced)
        self.assertFalse(fallback)
        self.assertIsNone(err)
        self.assertEqual(ans.sql, "SHOW io_method;")
        self.assertEqual(ans.explanation, "Default is worker.")
        self.assertEqual(ans.optimization_notes, "Use io_uring on Linux.")
        self.assertEqual(ans.assumptions, "PG 18")

        # Direct _parse_payload delegates cleanly
        self.assertEqual(gen._parse_payload(fenced).sql, "SHOW io_method;")

        # JSON null / "None" / "N/A" in sql normalize to "" and list assumptions flatten cleanly
        import json
        for null_sql in (None, "None", "null", "N/A"):
            payload = json.dumps(
                {
                    "sql": null_sql,
                    "explanation": "No SQL needed.",
                    "optimization_notes": None,
                    "assumptions": ["PG 18", "Linux"],
                }
            )
            parsed, fb, perr = gen._parse_payload_with_trace(payload)
            self.assertFalse(fb)
            self.assertIsNone(perr)
            self.assertEqual(parsed.sql, "")
            self.assertEqual(parsed.optimization_notes, "")
            self.assertEqual(parsed.assumptions, "PG 18; Linux")

        # Invalid JSON and non-dict JSON trigger _default_answer + parse_error
        for bad in ("plain text without braces", "[1, 2, 3]", "{invalid: json}"):
            bad_ans, bad_fb, bad_err = gen._parse_payload_with_trace(bad)
            self.assertTrue(bad_fb)
            self.assertIsNotNone(bad_err)
            self.assertEqual(bad_ans, gen._default_answer())


class TestAnswerGeneratorAsync(unittest.IsolatedAsyncioTestCase):
    async def test_generate_with_trace_no_chain(self) -> None:
        gen = _build_offline_generator()
        gen._chain = None
        chunks = [_chunk(content="Full body beyond 240 chars " + "x" * 260)]
        rewrite = QueryRewritePlan(rewritten_query="io_method")

        res = await gen.generate_with_trace("What is io_method?", rewrite, chunks)
        self.assertTrue(res.fallback)
        self.assertEqual(res.parse_error, "GEMINI_API_KEY not configured")
        self.assertIn("Full body beyond 240 chars", res.rendered_context)
        self.assertEqual(res.answer, gen._default_answer())

    async def test_generate_with_trace_success_and_error(self) -> None:
        gen = _build_offline_generator()
        chunks = [_chunk(content="io_method defaults to worker in PG18.")]
        rewrite = QueryRewritePlan(rewritten_query="io_method")
        raw_json = '{"sql": "SHOW io_method;", "explanation": "worker", "optimization_notes": "", "assumptions": "PG18"}'
        gen._chain = FakeChain(
            FakeUsageMessage(
                content=raw_json,
                usage_metadata={"input_tokens": 120, "output_tokens": 35},
            )
        )

        res = await gen.generate_with_trace("io_method?", rewrite, chunks, history="User: prev")
        self.assertFalse(res.fallback)
        self.assertIsNone(res.parse_error)
        self.assertEqual(res.raw_output, raw_json)
        self.assertEqual(res.in_tokens, 120)
        self.assertEqual(res.out_tokens, 35)
        self.assertIn("io_method defaults to worker in PG18.", res.rendered_context)
        self.assertEqual(res.answer.sql, "SHOW io_method;")

        ans = await gen.generate("io_method?", rewrite, chunks)
        self.assertEqual(ans.sql, "SHOW io_method;")

        # Chain failure fallback
        gen._chain = FakeChain(error=ConnectionError("upstream reset"))
        err_res = await gen.generate_with_trace("io_method?", rewrite, chunks)
        self.assertTrue(err_res.fallback)
        self.assertIsNone(err_res.raw_output)
        self.assertIn("ConnectionError", err_res.parse_error or "")
        self.assertEqual(err_res.answer, gen._default_answer())


if __name__ == "__main__":
    unittest.main()
