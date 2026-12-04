"""Unit tests for Jev reranker batching, 4000-char doc cap, and error/missing-key fallbacks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from backend.app.services import jev_reranker
from backend.app.services.jev_reranker import (
    MAX_CHARS_PER_DOC,
    _chunks,
    _doc_state,
    _resolve_api_key,
    rerank_with_jev,
)


class _FakeAsyncClient:
    def __init__(
        self,
        *,
        posted_payloads: list[dict],
        error: Exception | None = None,
        status_code: int = 200,
    ) -> None:
        self._posted = posted_payloads
        self._error = error
        self._status_code = status_code

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def post(self, endpoint: str, json: dict, timeout: float) -> httpx.Response:
        self._posted.append({"endpoint": endpoint, "json": json, "timeout": timeout})
        if self._error is not None:
            raise self._error
        req = httpx.Request("POST", endpoint)
        if self._status_code >= 400:
            return httpx.Response(self._status_code, json={"error": "bad gateway"}, request=req)

        docs_dict = json["state"]["documents"]
        answers = {}
        for idx, doc_key in enumerate(sorted(docs_dict.keys())):
            title = docs_dict[doc_key]["title"]
            # Encode deterministic score based on title index; test clamping on D00 if needed
            if title == "CLAMP_HIGH":
                val: float | str = 1.7
            elif title == "CLAMP_LOW":
                val = -0.4
            elif title == "BAD_VAL":
                val = "not-a-float"
            else:
                val = round(0.9 - 0.1 * idx, 4)
            answers[doc_key] = {"noul": val}

        body = {
            "answers": answers,
            "usage": {"input_tokens": 100 + len(docs_dict), "output_tokens": 10 * len(docs_dict)},
        }
        return httpx.Response(200, json=body, request=req)


class TestJevRerankerHelpers(unittest.TestCase):
    def test_max_chars_per_doc_and_doc_state(self) -> None:
        self.assertEqual(MAX_CHARS_PER_DOC, 4000)
        long_text = "Z" * 5200
        state = _doc_state("", long_text)
        self.assertEqual(state["title"], "Untitled")
        self.assertEqual(len(state["text"]), 4000)

    def test_chunks_partitioning(self) -> None:
        self.assertEqual(list(_chunks(5, 2)), [[0, 1], [2, 3], [4]])
        self.assertEqual(list(_chunks(0, 5)), [])

    def test_resolve_api_key_env_and_auth_file_fallback(self) -> None:
        with patch.object(jev_reranker, "settings", SimpleNamespace(jev_api_key="env-secret")):
            self.assertEqual(_resolve_api_key(), "env-secret")

        with tempfile.TemporaryDirectory() as tmpdir:
            auth_file = Path(tmpdir) / ".local" / "share" / "opencode" / "auth.json"
            auth_file.parent.mkdir(parents=True, exist_ok=True)
            auth_file.write_text(json.dumps({"opencode": {"key": "file-secret"}}))
            with patch.object(jev_reranker, "settings", SimpleNamespace(jev_api_key=None)), patch.object(
                Path, "home", return_value=Path(tmpdir)
            ):
                self.assertEqual(_resolve_api_key(), "file-secret")

            # Missing auth file -> None
            with patch.object(jev_reranker, "settings", SimpleNamespace(jev_api_key=None)), patch.object(
                Path, "home", return_value=Path(tmpdir) / "nonexistent"
            ):
                self.assertIsNone(_resolve_api_key())


class TestJevRerankerAsync(unittest.IsolatedAsyncioTestCase):
    async def test_empty_docs_and_missing_key_fallbacks(self) -> None:
        out_empty = await rerank_with_jev("query", [], api_key="k")
        self.assertEqual(out_empty.scores, [])
        self.assertEqual(out_empty.calls, 0)
        self.assertIsNone(out_empty.error)

        with patch.object(jev_reranker, "_resolve_api_key", return_value=None):
            out_no_key = await rerank_with_jev(
                "query",
                [("Doc1", "text1"), ("Doc2", "text2")],
                api_key=None,
            )
        self.assertEqual(out_no_key.scores, [0.0, 0.0])
        self.assertEqual(out_no_key.calls, 0)
        self.assertIn("missing API key", out_no_key.error or "")

    async def test_batching_char_cap_and_score_clamping(self) -> None:
        posted: list[dict] = []
        docs = [
            ("CLAMP_HIGH", "A" * 4500),
            ("CLAMP_LOW", "B" * 200),
            ("BAD_VAL", "C" * 200),
            ("Doc3", "D" * 200),
            ("Doc4", "E" * 200),
        ]

        def client_factory(**kwargs):
            return _FakeAsyncClient(posted_payloads=posted)

        with patch.object(jev_reranker.httpx, "AsyncClient", side_effect=client_factory):
            out = await rerank_with_jev(
                "partial indexes",
                docs,
                api_key="test-key",
                max_docs_per_call=2,
                timeout_s=15.0,
                endpoint="https://example.invalid/systemone",
                model="jev-test",
            )

        self.assertIsNone(out.error)
        self.assertEqual(out.backend, "jev/jev-test")
        self.assertEqual(out.calls, 3)  # 5 docs / batch size 2 -> 3 calls
        self.assertEqual(len(posted), 3)
        # Verify 4000-char cap in outgoing payload
        first_batch_doc0 = posted[0]["json"]["state"]["documents"]["D00"]["text"]
        self.assertEqual(len(first_batch_doc0), 4000)
        self.assertEqual(posted[0]["timeout"], 15.0)
        # Clamping & bad-float handling
        self.assertEqual(out.scores[0], 1.0)
        self.assertEqual(out.scores[1], 0.0)
        self.assertEqual(out.scores[2], 0.0)
        self.assertAlmostEqual(out.scores[3], 0.8)
        self.assertAlmostEqual(out.scores[4], 0.9)
        # Aggregated token accounting: (102+20) + (102+20) + (101+10) = 305 in, 50 out
        self.assertEqual(out.input_tokens, 305)
        self.assertEqual(out.output_tokens, 50)

    async def test_httpx_http_status_and_timeout_error_fallbacks(self) -> None:
        docs = [("Doc1", "body1"), ("Doc2", "body2")]
        posted: list[dict] = []

        with patch.object(
            jev_reranker.httpx,
            "AsyncClient",
            side_effect=lambda **kw: _FakeAsyncClient(posted_payloads=posted, status_code=502),
        ):
            out_502 = await rerank_with_jev("q", docs, api_key="k", max_docs_per_call=10)
        self.assertEqual(out_502.scores, [0.0, 0.0])
        self.assertIn("HTTPStatusError", out_502.error or "")

        with patch.object(
            jev_reranker.httpx,
            "AsyncClient",
            side_effect=lambda **kw: _FakeAsyncClient(
                posted_payloads=posted,
                error=httpx.ReadTimeout("timed out"),
            ),
        ):
            out_to = await rerank_with_jev("q", docs, api_key="k", max_docs_per_call=10)
        self.assertEqual(out_to.scores, [0.0, 0.0])
        self.assertIn("ReadTimeout", out_to.error or "")


if __name__ == "__main__":
    unittest.main()
