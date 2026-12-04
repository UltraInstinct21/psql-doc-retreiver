"""Jev reranker via opencode zen provider (TypeSafe SystemOne shape).

Endpoint: https://opencode.ai/zen/v1/systemone (configurable via JEV_ENDPOINT)
Model: jev-1.13-free (configurable via JEV_MODEL)
Auth: Bearer JEV_API_KEY (or OPENCODE_API_KEY, or ~/.local/share/opencode/auth.json).

Shape mirrors hev/jev-rerank: one state carries query + up to N candidate
documents, one Noul question per document evaluated in parallel. The Noul
probability (0-1, calibrated) is the rerank score — usable as sort key AND
absolute prune threshold (unlike BGE min-max norms which are relative).
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from backend.app.core.config import settings

# Domain-neutral phrasing from hev/jev-rerank prompt.yaml (generic-1).
JEV_QUESTION_TEMPLATE = "Document `documents.{id}` is relevant to `query`: it contains information that answers or directly addresses it."
JEV_CRITERIA = {
    "true": "The document contains information that answers the query or directly addresses what it asks about.",
    "false": "The document is only loosely related, on a similar topic, or does not address what the query asks about.",
}

# Per-doc text cap so a 30-doc state stays inside the ~32k token budget.
MAX_CHARS_PER_DOC = 4000


@dataclass
class JevRerankOutcome:
    scores: list[float]  # aligned with input docs order
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    error: str | None = None
    backend: str = field(default="")


def _resolve_api_key() -> str | None:
    if settings.jev_api_key:
        return settings.jev_api_key
    # Fallback: opencode auth file (zen provider uses the opencode API key).
    try:
        auth_path = Path.home() / ".local" / "share" / "opencode" / "auth.json"
        data = json.loads(auth_path.read_text())
        key = (data.get("opencode") or {}).get("key")
        return key or None
    except Exception:
        return None


def _doc_state(title: str, text: str) -> dict:
    return {"title": title or "Untitled", "text": (text or "")[:MAX_CHARS_PER_DOC]}


def _chunks(n: int, size: int):
    for start in range(0, n, size):
        yield list(range(start, min(start + size, n)))


async def _score_batch(
    client: httpx.AsyncClient,
    endpoint: str,
    headers: dict,
    model: str,
    query: str,
    batch_idx: list[int],
    states: list[dict],
    timeout_s: float,
) -> tuple[dict[int, float], int, int]:
    ids = {f"D{j:02d}": i for j, i in enumerate(batch_idx)}
    payload = {
        "model": model,
        "state": {
            "query": query,
            "documents": {k: states[i] for k, i in ids.items()},
        },
        "questions": {
            k: {
                "type": "noul",
                "instructions": JEV_QUESTION_TEMPLATE.format(id=k),
                "criteria": JEV_CRITERIA,
            }
            for k in ids
        },
    }
    resp = await client.post(endpoint, json=payload, timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()
    answers = data.get("answers", {})
    usage = data.get("usage", {}) or {}
    out: dict[int, float] = {}
    for key, global_i in ids.items():
        ans = answers.get(key, {})
        try:
            out[global_i] = float(max(0.0, min(1.0, ans.get("noul", 0.0))))
        except (TypeError, ValueError):
            out[global_i] = 0.0
    return out, int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)


async def rerank_with_jev(
    query: str,
    docs: list[tuple[str, str]],  # (title, text) per candidate, order = fusion order
    *,
    endpoint: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_docs_per_call: int | None = None,
    timeout_s: float | None = None,
) -> JevRerankOutcome:
    """Score candidates with Jev. Returns scores aligned with input order."""
    endpoint = endpoint or settings.jev_endpoint
    model = model or settings.jev_model
    key = api_key or _resolve_api_key()
    max_docs = max_docs_per_call or settings.jev_max_docs_per_call
    timeout = timeout_s or settings.jev_timeout_s
    backend = f"jev/{model}"

    if not docs:
        return JevRerankOutcome(scores=[], latency_ms=0.0, backend=backend)
    if not key:
        return JevRerankOutcome(
            scores=[0.0] * len(docs),
            latency_ms=0.0,
            backend=backend,
            error="missing API key: set JEV_API_KEY (opencode zen key)",
        )

    states = [_doc_state(t, x) for t, x in docs]
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    started = time.perf_counter()
    merged: dict[int, float] = {}
    in_tok = out_tok = 0
    calls = 0
    try:
        async with httpx.AsyncClient(headers=headers) as client:
            batches = list(_chunks(len(docs), max(1, max_docs)))
            # Sequential by default (single call for <=30 docs); gather for larger lists.
            results = await asyncio.gather(
                *(
                    _score_batch(client, endpoint, headers, model, query, b, states, timeout)
                    for b in batches
                )
            )
            for score_map, it, ot in results:
                merged.update(score_map)
                in_tok += it
                out_tok += ot
                calls += 1
    except Exception as exc:
        elapsed = (time.perf_counter() - started) * 1000.0
        return JevRerankOutcome(
            scores=[0.0] * len(docs),
            latency_ms=elapsed,
            input_tokens=in_tok,
            output_tokens=out_tok,
            calls=calls,
            error=f"{type(exc).__name__}: {exc}",
            backend=backend,
        )
    elapsed = (time.perf_counter() - started) * 1000.0
    return JevRerankOutcome(
        scores=[merged.get(i, 0.0) for i in range(len(docs))],
        latency_ms=elapsed,
        input_tokens=in_tok,
        output_tokens=out_tok,
        calls=calls,
        backend=backend,
    )
