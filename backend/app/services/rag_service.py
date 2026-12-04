from __future__ import annotations

import time

from backend.app.core.config import settings
from backend.app.schemas.chat import ChatResponse, EvalTrace, QueryRewritePlan, RetrievedChunk
from backend.app.services.generator import AnswerGenerator
from backend.app.services.retriever import RetrieverService
from backend.app.services.rewriter import QueryRewriter, RewriteTraceResult


def apply_rewrite_trace(
    trace: EvalTrace,
    rw_res: RewriteTraceResult,
    *,
    total_ms: float | None = None,
) -> EvalTrace:
    """Attach rewriter outputs and telemetry onto an EvalTrace instance."""
    trace.raw_rewrite_output = rw_res.raw_output
    trace.telemetry.rewrite_ms = rw_res.latency_ms
    trace.telemetry.rewrite_fallback = rw_res.fallback
    trace.telemetry.rewriter_in_tokens = rw_res.in_tokens
    trace.telemetry.rewriter_out_tokens = rw_res.out_tokens
    if total_ms is not None:
        trace.telemetry.total_ms = total_ms
    return trace


class RAGService:
    def __init__(self) -> None:
        self.rewriter = QueryRewriter()
        self.retriever = RetrieverService()
        self.generator = AnswerGenerator()

    async def initialize(self) -> None:
        await self.retriever.initialize()

    async def close(self) -> None:
        await self.retriever.close()

    async def rewrite(self, query: str, history: str = "") -> QueryRewritePlan:
        return await self.rewriter.rewrite(query, history=history)

    async def rewrite_with_trace(self, query: str, history: str = "") -> RewriteTraceResult:
        return await self.rewriter.rewrite_with_trace(query, history=history)

    async def chat(
        self,
        query: str,
        session_id: str | None = None,
        history: str = "",
        retrieval_enabled: bool = True,
        top_k: int | None = None,
        candidate_k: int | None = None,
        include_eval_trace: bool = False,
    ) -> ChatResponse:
        resolved_top_k = top_k or settings.top_k
        resolved_candidate_k = candidate_k or max(settings.retrieval_k, resolved_top_k)

        if not include_eval_trace:
            rewrite = await self.rewrite(query, history=history)
            chunks: list[RetrievedChunk] = []
            if retrieval_enabled:
                chunks = await self.retriever.retrieve(
                    search_queries=rewrite.search_queries,
                    rerank_query=rewrite.rerank_query,
                    intent=rewrite.intent,
                    top_k=resolved_top_k,
                    candidate_k=resolved_candidate_k,
                )
            answer = await self.generator.generate(rewrite.rewritten_query, rewrite, chunks, history=history)
            return ChatResponse(
                query=query,
                session_id=session_id or "",
                rewrite=rewrite,
                answer=answer,
                chunks=chunks,
                retrieval_enabled=retrieval_enabled,
            )

        started = time.perf_counter()
        rw_res = await self.rewrite_with_trace(query, history=history)
        rewrite = rw_res.plan

        chunks = []
        if retrieval_enabled:
            chunks, trace = await self.retriever.retrieve_with_trace(
                search_queries=rewrite.search_queries,
                rerank_query=rewrite.rerank_query,
                intent=rewrite.intent,
                top_k=resolved_top_k,
                candidate_k=resolved_candidate_k,
            )
        else:
            trace = EvalTrace(candidate_k_requested=0)

        gen_res = await self.generator.generate_with_trace(
            rewrite.rewritten_query, rewrite, chunks, history=history
        )
        total_ms = (time.perf_counter() - started) * 1000.0

        apply_rewrite_trace(trace, rw_res, total_ms=total_ms)
        trace.rendered_context = gen_res.rendered_context
        trace.raw_generator_output = gen_res.raw_output
        trace.telemetry.generation_ms = gen_res.latency_ms
        trace.telemetry.generation_fallback = gen_res.fallback
        trace.telemetry.generation_parse_error = gen_res.parse_error
        trace.telemetry.generator_in_tokens = gen_res.in_tokens
        trace.telemetry.generator_out_tokens = gen_res.out_tokens

        return ChatResponse(
            query=query,
            session_id=session_id or "",
            rewrite=rewrite,
            answer=gen_res.answer,
            chunks=chunks,
            retrieval_enabled=retrieval_enabled,
            eval_trace=trace,
        )

    async def health(self) -> dict:
        return {
            "status": "ok",
            "app_name": settings.app_name,
            "table_name": settings.table_name,
            "retrieval_enabled": True,
            "generation_enabled": bool(settings.gemini_api_key),
        }
