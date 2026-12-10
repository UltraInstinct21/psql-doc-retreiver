from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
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


_WORD = re.compile(r"(?:--)?\w+(?:[-.=]\w+)*")
_QUERY_FILLER = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "what", "when", "where",
    "which", "who", "why", "how", "can", "could", "should", "would", "must", "may",
    "might", "will", "does", "did", "done", "are", "was", "were", "been", "being",
    "have", "has", "had", "not", "but", "into", "onto", "upon", "over", "under",
    "about", "after", "before", "between", "through", "during", "without", "within",
    "you", "your", "they", "them", "their", "its", "use", "uses", "used", "using",
    "run", "running", "make", "get", "also", "still", "only", "both", "each", "more",
    "most", "other", "some", "such", "than", "then", "while", "whether",
    "postgres", "postgresql", "pg17", "pg18",
})


def _stem_term(word: str) -> str:
    """Lightweight suffix normalization for matching inflected query terms in excerpts."""
    w = word.lstrip("-")
    for suf in ("ing", "ed"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            base = w[: -len(suf)]
            if len(base) >= 2 and base[-1] == base[-2] and base[-1] not in "lsz":
                base = base[:-1]
            return base
    for suf in ("es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _passage(content: str, max_chars: int, query_terms: set[str]) -> str:
    """Pick the highest TF-IDF contiguous excerpt; ties preserve the earlier passage."""
    if max_chars <= 0 or len(content) <= max_chars:
        return content
    if not query_terms or max_chars < 2:
        return content[:max_chars]
    step = max(1, max_chars // 4)
    last_start = len(content) - max_chars
    starts = list(range(0, last_start, step))
    if not starts or starts[-1] != last_start:
        starts.append(last_start)

    win_counts: list[dict[str, int]] = []
    df: dict[str, int] = {}
    for start in starts:
        counts: dict[str, int] = {}
        for word in _WORD.findall(content[start : start + max_chars].lower()):
            stem = _stem_term(word)
            if stem in query_terms:
                counts[stem] = counts.get(stem, 0) + 1
        win_counts.append(counts)
        for term in counts:
            df[term] = df.get(term, 0) + 1

    n_win = len(starts)
    best_start, best_score = 0, -1.0
    for start, counts in zip(starts, win_counts):
        score = sum(
            (1.0 + math.log(tf)) * (math.log((n_win + 1.0) / (df[term] + 0.5)) + 1.0)
            for term, tf in counts.items()
        )
        if score > best_score:
            best_start, best_score = start, score
    return content[best_start : best_start + max_chars]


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
- Ground every technical claim, including flags, defaults, and performance advice, in the provided documentation. Use the history and rewrite only to interpret the question.
- If the documentation answers only part of the question, answer that part and identify the missing evidence. If the request is outside the documentation, explicitly state that it is outside the scope of the provided PostgreSQL documentation.
- If the question assumes older PostgreSQL behavior that changed in PostgreSQL 18, explicitly correct the misconception using the exact PostgreSQL 18 flags, keywords, or commands from the documentation.
- If the question asks how to write or use SQL syntax (or asks for a SQL command/query), put a minimal valid PostgreSQL SQL statement in sql, using placeholder names when needed.
- If no SQL query applies (conceptual, configuration, CLI, or out-of-scope refusal answers), set sql to "" (never "None", "null", or shell commands).
- Keep explanation concise and technical.
- Leave optimization_notes and assumptions empty unless needed for this answer and supported by the supplied context.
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

    def _build_context(self, chunks: list[RetrievedChunk], query: str = "") -> str:
        if not chunks:
            return ""
        terms = {_stem_term(w) for w in _WORD.findall(query.lower()) if len(w) >= 3 and w not in _QUERY_FILLER}
        blocks = []
        max_chars = settings.max_context_chars_per_chunk
        # Scores are for the dashboard inspector only — not passed to the LLM
        # to avoid biasing generation toward score magnitude.
        for chunk in chunks:
            raw_content = (chunk.content or "").strip()
            if raw_content:
                body = _passage(raw_content, max_chars, terms)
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
        rendered_context = self._build_context(chunks, f"{question} {rewrite.rerank_query}")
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
