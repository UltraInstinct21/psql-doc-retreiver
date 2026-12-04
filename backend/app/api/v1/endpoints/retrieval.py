import time

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_rag_service
from backend.app.core.config import settings
from backend.app.schemas.chat import RetrievalRequest, RetrievalResponse
from backend.app.services.rag_service import RAGService, apply_rewrite_trace

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


@router.post("", response_model=RetrievalResponse)
async def retrieval(payload: RetrievalRequest, rag_service: RAGService = Depends(get_rag_service)):
    top_k = payload.top_k or settings.top_k
    candidate_k = payload.candidate_k or max(settings.retrieval_k, top_k)

    if not payload.include_eval_trace:
        rewrite = await rag_service.rewrite(payload.query)
        chunks = await rag_service.retriever.retrieve(
            search_queries=rewrite.search_queries,
            rerank_query=rewrite.rerank_query,
            intent=rewrite.intent,
            top_k=top_k,
            candidate_k=candidate_k,
        )
        return RetrievalResponse(query=payload.query, rewrite=rewrite, chunks=chunks)

    started = time.perf_counter()
    rw_res = await rag_service.rewrite_with_trace(payload.query)
    rewrite = rw_res.plan
    chunks, trace = await rag_service.retriever.retrieve_with_trace(
        search_queries=rewrite.search_queries,
        rerank_query=rewrite.rerank_query,
        intent=rewrite.intent,
        top_k=top_k,
        candidate_k=candidate_k,
    )
    total_ms = (time.perf_counter() - started) * 1000.0
    apply_rewrite_trace(trace, rw_res, total_ms=total_ms)
    return RetrievalResponse(query=payload.query, rewrite=rewrite, chunks=chunks, eval_trace=trace)
