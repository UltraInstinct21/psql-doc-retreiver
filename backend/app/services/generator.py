from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.app.core.config import settings
from backend.app.schemas.chat import AnswerPayload, RetrievedChunk, QueryRewritePlan


def _coerce_text_field(val: Any, *, blank_sentinels: frozenset[str] = frozenset()) -> str:
    """Normalize LLM JSON scalar/list/null field into clean text."""
    if val is None:
        return ""
    if isinstance(val, list):
        parts = [str(item).strip() for item in val if item is not None and str(item).strip()]
        return "; ".join(parts)
    text = str(val).strip()
    if blank_sentinels and text.lower() in blank_sentinels:
        return ""
    return text


@dataclass
class GenerationTraceResult:
    answer: AnswerPayload
    raw_output: str | None = None
    rendered_context: str = ""
    latency_ms: float = 0.0
    fallback: bool = False
    parse_error: str | None = None
    in_tokens: int = 0
    out_tokens: int = 0


class AnswerGenerator:
    def __init__(self) -> None:
        self._chain = None
        self._parser = StrOutputParser()
        self._logger = logging.getLogger(__name__)
        if settings.gemini_api_key:
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    """
You are a PostgreSQL documentation assistant.

Return JSON only with keys:
- sql
- explanation
- optimization_notes
- assumptions

Rules:
- Answer using the provided context only.
- If the user asks for SQL, put the query in sql.
- If no SQL query applies (conceptual, configuration, CLI, or out-of-scope refusal answers), set sql to "" (never "None", "null", or shell commands).
- Keep explanation concise and technical.
- Keep optimization_notes focused on query performance or schema guidance.
- Keep assumptions explicit and minimal.
- Use conversation history for follow-up context.
- Do not add markdown or code fences.
""",
                ),
                (
                    "user",
                    "CONVERSATION_HISTORY:\n{history}\n\nQUESTION:\n{question}\n\nREWRITE:\n{rewrite}\n\nCONTEXT:\n{context}\n\nReturn JSON only.",
                ),
            ])
            llm = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                temperature=0.2,
                google_api_key=settings.gemini_api_key,
            )
            self._chain = prompt | llm

    def _default_answer(self) -> AnswerPayload:
        return AnswerPayload(
            sql="",
            explanation="Set GEMINI_API_KEY to enable answer generation.",
            optimization_notes="",
            assumptions="",
        )

    def _build_context(self, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return ""
        blocks = []
        max_chars = settings.max_context_chars_per_chunk
        # Scores are for the dashboard inspector only — not passed to the LLM
        # to avoid biasing generation toward score magnitude.
        for chunk in chunks:
            raw_content = (chunk.content or "").strip()
            if raw_content:
                body = raw_content[:max_chars] if max_chars > 0 else raw_content
            else:
                body = (chunk.snippet or "").strip()
            blocks.append(
                f"TITLE: {chunk.title}\nSOURCE: {chunk.source}\nCONTENT: {body}"
            )
        return "\n\n---\n\n".join(blocks)

    def _parse_payload_with_trace(self, raw: str) -> tuple[AnswerPayload, bool, str | None]:
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError(f"Expected JSON object, got {type(data).__name__}")
        except Exception as err:
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                try:
                    data = json.loads(m.group(0))
                    if not isinstance(data, dict):
                        raise ValueError(f"Expected JSON object, got {type(data).__name__}")
                except Exception as err2:
                    self._logger.warning(
                        "Failed to parse extracted JSON from generator output, returning default answer. err1=%s err2=%s output=%r",
                        err,
                        err2,
                        raw,
                    )
                    return self._default_answer(), True, f"{type(err2).__name__}: {err2}"
            else:
                self._logger.warning(
                    "Failed to parse generator LLM output, returning default answer. error=%s output=%r",
                    err,
                    raw,
                )
                return self._default_answer(), True, f"{type(err).__name__}: {err}"

        return (
            AnswerPayload(
                sql=_coerce_text_field(
                    data.get("sql"),
                    blank_sentinels=frozenset({"none", "null", "n/a", "na"}),
                ),
                explanation=_coerce_text_field(data.get("explanation")),
                optimization_notes=_coerce_text_field(data.get("optimization_notes")),
                assumptions=_coerce_text_field(data.get("assumptions")),
            ),
            False,
            None,
        )

    def _parse_payload(self, raw: str) -> AnswerPayload:
        answer, _, _ = self._parse_payload_with_trace(raw)
        return answer

    async def generate_with_trace(
        self,
        question: str,
        rewrite: QueryRewritePlan,
        chunks: list[RetrievedChunk],
        history: str = "",
    ) -> GenerationTraceResult:
        rendered_context = self._build_context(chunks)
        if not self._chain:
            return GenerationTraceResult(
                answer=self._default_answer(),
                raw_output=None,
                rendered_context=rendered_context,
                latency_ms=0.0,
                fallback=True,
                parse_error="GEMINI_API_KEY not configured",
            )

        started = time.perf_counter()
        try:
            result = await self._chain.ainvoke(
                {
                    "question": question,
                    "rewrite": rewrite.model_dump_json(),
                    "context": rendered_context,
                    "history": history,
                }
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            raw = self._parser.invoke(result)
            usage = getattr(result, "usage_metadata", None) or {}
            in_tokens = int(usage.get("input_tokens") or 0)
            out_tokens = int(usage.get("output_tokens") or 0)
            answer, fallback, parse_error = self._parse_payload_with_trace(raw)
            return GenerationTraceResult(
                answer=answer,
                raw_output=raw,
                rendered_context=rendered_context,
                latency_ms=latency_ms,
                fallback=fallback,
                parse_error=parse_error,
                in_tokens=in_tokens,
                out_tokens=out_tokens,
            )
        except Exception as err:
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._logger.warning("Answer generation failed due to network/API error: %s. Returning default answer.", err)
            return GenerationTraceResult(
                answer=self._default_answer(),
                raw_output=None,
                rendered_context=rendered_context,
                latency_ms=latency_ms,
                fallback=True,
                parse_error=f"{type(err).__name__}: {err}",
            )

    async def generate(self, question: str, rewrite: QueryRewritePlan, chunks: list[RetrievedChunk], history: str = "") -> AnswerPayload:
        result = await self.generate_with_trace(question, rewrite, chunks, history=history)
        return result.answer
