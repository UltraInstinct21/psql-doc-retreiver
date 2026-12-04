from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_rag_service
from backend.app.schemas.chat import EvalTrace, RewriteRequest, RewriteResponse
from backend.app.services.rag_service import RAGService, apply_rewrite_trace

router = APIRouter(prefix="/rewrite", tags=["rewrite"])


@router.post("", response_model=RewriteResponse)
async def rewrite(payload: RewriteRequest, rag_service: RAGService = Depends(get_rag_service)):
    if not payload.include_eval_trace:
        rewrite_plan = await rag_service.rewrite(payload.query)
        return RewriteResponse(query=payload.query, rewrite=rewrite_plan)

    rw_res = await rag_service.rewrite_with_trace(payload.query)
    trace = apply_rewrite_trace(EvalTrace(), rw_res, total_ms=rw_res.latency_ms)
    return RewriteResponse(query=payload.query, rewrite=rw_res.plan, eval_trace=trace)
