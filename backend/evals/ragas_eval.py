"""Ragas metrics for the answer and the exact context shown to the generator."""

from __future__ import annotations

from contextlib import asynccontextmanager
import math
import os
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urlsplit


METRIC_INPUTS = {
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "context_recall": ("user_input", "reference", "retrieved_contexts"),
    "factual_correctness": ("response", "reference"),
    "noise_sensitivity": ("user_input", "response", "reference", "retrieved_contexts"),
}


@asynccontextmanager
async def open_metrics(
    names: Sequence[str], provider: str | None, model: str | None, base_url: str | None,
) -> AsyncIterator[tuple[dict[str, Any], str, str]]:
    model = (model or os.getenv("EVAL_JUDGE_MODEL") or "").strip()
    if not model or "gemini" in model.lower():
        raise ValueError("Set --judge-model or EVAL_JUDGE_MODEL to a non-Gemini evaluator model.")
    provider = provider or os.getenv("EVAL_JUDGE_PROVIDER") or ("anthropic" if "claude" in model.lower() else "openai")
    provider = provider.strip().lower()
    if provider == "openai_compatible":
        provider = "openai"
    if provider not in {"openai", "anthropic"}:
        raise ValueError(f"Unsupported Ragas provider: {provider}")

    base_url = base_url or os.getenv("EVAL_JUDGE_BASE_URL") or os.getenv(f"{provider.upper()}_BASE_URL")
    key = os.getenv("EVAL_JUDGE_API_KEY") or os.getenv(f"{provider.upper()}_API_KEY")
    local = urlsplit(base_url or "").hostname in {"localhost", "127.0.0.1", "::1"}
    if local:
        key = os.getenv("EVAL_JUDGE_API_KEY") or "local"
    if not key:
        raise ValueError(f"Set EVAL_JUDGE_API_KEY or {provider.upper()}_API_KEY for Ragas, or use --skip-ragas.")

    try:
        from instructor import Mode
        from ragas.llms import llm_factory
        from ragas.metrics.collections import ContextRecall, FactualCorrectness, Faithfulness, NoiseSensitivity

        if provider == "anthropic":
            from anthropic import AsyncAnthropic as Client
        else:
            from openai import AsyncOpenAI as Client
    except ImportError as exc:
        raise ImportError(f"Install backend/requirements-eval.txt to run Ragas ({exc}).") from exc

    # The previous judge accepted full request URLs. SDKs append these paths.
    if base_url:
        suffix = "/v1/messages" if provider == "anthropic" else "/chat/completions"
        base_url = base_url.rstrip("/").removesuffix(suffix)
    classes = {
        "faithfulness": Faithfulness,
        "context_recall": ContextRecall,
        "factual_correctness": FactualCorrectness,
        "noise_sensitivity": NoiseSensitivity,
    }
    async with Client(api_key=key, base_url=base_url) as client:
        mode = None
        if provider == "anthropic":
            mode = Mode.ANTHROPIC_JSON
        elif local:
            mode = Mode.JSON_SCHEMA
        llm = llm_factory(model, provider=provider, client=client, mode=mode, max_tokens=4096)
        yield {name: classes[name](llm=llm) for name in names}, provider, model


async def score_samples(samples: Sequence[dict[str, Any]], metrics: dict[str, Any]) -> dict[str, Any]:
    per_query = {}
    errors = {}
    values: dict[str, list[float]] = {name: [] for name in metrics}
    for sample in samples:
        qid = sample["query_id"]
        scores = {}
        for name, metric in metrics.items():
            inputs = {key: sample[key] for key in METRIC_INPUTS[name]}
            try:
                result = await metric.ascore(**inputs)
                score = float(result.value)
            except Exception as exc:
                # Provider exceptions can contain credentials or the complete prompt.
                errors.setdefault(qid, {})[name] = type(exc).__name__
                scores[name] = None
                continue
            if math.isfinite(score):
                scores[name] = score
                values[name].append(score)
            else:
                errors.setdefault(qid, {})[name] = "Metric returned a non-finite score"
                scores[name] = None
        per_query[qid] = scores
    return {
        "status": "incomplete" if errors or not samples else "completed",
        "context_source": "eval_trace.rendered_context",
        "means": {name: sum(scores) / len(scores) if scores else None for name, scores in values.items()},
        "scored_counts": {name: len(scores) for name, scores in values.items()},
        "per_query": per_query,
        "errors": errors,
    }
