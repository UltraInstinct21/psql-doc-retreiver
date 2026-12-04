import time

from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_rag_service
from backend.app.core.config import settings
from backend.app.schemas.chat import CompareRequest, CompareResponse
from backend.app.services.rag_service import RAGService, apply_rewrite_trace

router = APIRouter(prefix="/compare", tags=["compare"])


@router.post("", response_model=CompareResponse)
async def compare(payload: CompareRequest, rag_service: RAGService = Depends(get_rag_service)):
    top_k = payload.top_k or settings.top_k
    candidate_k = payload.candidate_k or max(settings.retrieval_k, top_k)

    if not payload.include_eval_trace:
        rewrite = await rag_service.rewrite(payload.query)
        result = await rag_service.retriever.compare_rerankers(
            search_queries=rewrite.search_queries,
            rerank_query=rewrite.rerank_query,
            intent=rewrite.intent,
            top_k=top_k,
            candidate_k=candidate_k,
        )
        return CompareResponse(
            query=payload.query,
            rewrite=rewrite,
            bge=result["bge"],
            jev=result["jev"],
            metrics=result["metrics"],
        )

    started = time.perf_counter()
    rw_res = await rag_service.rewrite_with_trace(payload.query)
    rewrite = rw_res.plan
    result = await rag_service.retriever.compare_rerankers(
        search_queries=rewrite.search_queries,
        rerank_query=rewrite.rerank_query,
        intent=rewrite.intent,
        top_k=top_k,
        candidate_k=candidate_k,
        include_eval_trace=True,
    )
    total_ms = (time.perf_counter() - started) * 1000.0
    trace = apply_rewrite_trace(result["eval_trace"], rw_res, total_ms=total_ms)
    return CompareResponse(
        query=payload.query,
        rewrite=rewrite,
        bge=result["bge"],
        jev=result["jev"],
        metrics=result["metrics"],
        eval_trace=trace,
    )
