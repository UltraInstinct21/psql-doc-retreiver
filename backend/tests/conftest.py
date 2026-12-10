"""Shared fakes, factories, and TestClient helpers for zero-DB / zero-API tests.

Designed to work identically under ``python -m unittest`` and ``pytest``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
from typing import Any, Iterator

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from backend.app.api.dependencies import get_memory, get_rag_service
from backend.app.main import app
from backend.app.schemas.chat import (
    AnswerPayload,
    CandidateTraceItem,
    ChatResponse,
    EvalTrace,
    QueryRewritePlan,
    RetrievedChunk,
    StageTelemetry,
    SubqueryHitTrace,
)
from backend.app.services.rewriter import RewriteTraceResult


def make_doc(
    content: str,
    *,
    heading: str = "11.8. Partial Indexes",
    source: str = "0245_11_8__Partial_Indexes.json",
    level: int | None = 3,
    chunk_id: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Document:
    meta: dict[str, Any] = {"heading": heading, "source": source}
    if level is not None:
        meta["level"] = level
    if chunk_id is not None:
        meta["chunk_id"] = chunk_id
    if extra_meta:
        meta.update(extra_meta)
    return Document(page_content=content, metadata=meta)


def make_sample_rewrite(
    query: str = "How do partial indexes work in PostgreSQL 18?",
    *,
    intent: str = "conceptual",
    search_queries: list[str] | None = None,
) -> QueryRewritePlan:
    queries = search_queries if search_queries is not None else [query, "partial index WHERE predicate"]
    return QueryRewritePlan(
        intent=intent,
        rewritten_query=f"PostgreSQL 18 {query}",
        search_queries=queries,
        rerank_query=query,
        entities={
            "table_name": None,
            "function_name": None,
            "api": None,
            "class_name": None,
            "library_name": None,
        },
        difficulty="intermediate",
    )


def make_sample_chunk(
    *,
    title: str = "11.8. Partial Indexes",
    content: str = "A partial index is an index built over a subset of a table defined by a WHERE predicate.",
    source: str = "0245_11_8__Partial_Indexes.json",
    rank: int = 1,
    score: float = 0.92,
    chunk_id: str | None = None,
    level: int | None = 3,
    scoring_method: str = "reranked",
) -> RetrievedChunk:
    sha1 = hashlib.sha1(content.encode("utf-8")).hexdigest()
    cid = chunk_id or f"{title}#{sha1[:16]}"
    return RetrievedChunk(
        title=title,
        score=score,
        snippet=content[:240],
        content=content,
        source=source,
        rank=rank,
        scoring_method=scoring_method,
        vector_score=0.88,
        fts_score=0.75,
        fusion_score=0.84,
        rerank_raw=2.4,
        rerank_norm=score,
        chunk_id=cid,
        content_sha1=sha1,
        level=level,
        raw_vector_distance=0.12,
        raw_fts_rank=0.65,
        matched_subqueries=["partial index"],
    )


def make_sample_trace(
    *,
    candidate_k_requested: int = 20,
    chunks: list[RetrievedChunk] | None = None,
    rendered_context: str = "TITLE: 11.8. Partial Indexes\nSOURCE: 0245_11_8__Partial_Indexes.json\nCONTENT: Partial index docs.",
) -> EvalTrace:
    chunks = chunks if chunks is not None else [make_sample_chunk()]
    ids = [c.chunk_id for c in chunks]
    candidates = [
        CandidateTraceItem(
            chunk_id=c.chunk_id,
            content_sha1=c.content_sha1,
            title=c.title,
            source=c.source,
            level=c.level,
            branch_presence="both",
            vector_rank=idx,
            fts_rank=idx,
            fusion_rank=idx,
            raw_vector_distance=c.raw_vector_distance,
            raw_fts_score=c.raw_fts_rank,
            vector_score=c.vector_score or 0.0,
            fts_score=c.fts_score or 0.0,
            fusion_score=c.fusion_score or 0.0,
            bge_raw=c.rerank_raw,
            bge_norm=c.rerank_norm,
            bge_rank=idx,
            jev_score=0.85,
            jev_rank=idx,
            matched_subqueries=list(c.matched_subqueries),
        )
        for idx, c in enumerate(chunks, start=1)
    ]
    return EvalTrace(
        candidate_k_requested=candidate_k_requested,
        total_union_candidates=len(ids),
        vector_only_ids=list(ids),
        fts_only_ids=list(ids),
        fusion_order_ids=list(ids),
        subquery_hits=[
            SubqueryHitTrace(
                query="partial index",
                vector_ids=list(ids),
                fts_ids=list(ids),
                vector_ms=4.5,
                fts_ms=3.2,
            )
        ],
        candidates=candidates,
        rendered_context=rendered_context,
        raw_rewrite_output='{"intent":"conceptual"}',
        raw_generator_output='{"sql":"","explanation":"Partial index explanation."}',
        telemetry=StageTelemetry(
            rewrite_ms=12.0,
            dense_ms=4.5,
            fts_ms=3.2,
            fusion_ms=0.8,
            rerank_ms=18.0,
            generation_ms=25.0,
            total_ms=63.5,
            rewriter_in_tokens=50,
            rewriter_out_tokens=20,
            generator_in_tokens=150,
            generator_out_tokens=45,
        ),
    )


def FakeUsageMessage(
    content: str,
    usage_metadata: dict[str, int] | None = None,
) -> AIMessage:
    """Create a real LangChain AIMessage carrying optional token usage metadata."""
    normalized_usage = None
    if usage_metadata is not None:
        in_tok = int(usage_metadata.get("input_tokens", 0))
        out_tok = int(usage_metadata.get("output_tokens", 0))
        normalized_usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": int(usage_metadata.get("total_tokens", in_tok + out_tok)),
        }
    return AIMessage(content=content, usage_metadata=normalized_usage)


class FakeChain:
    def __init__(
        self,
        response: Any = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def ainvoke(self, payload: dict[str, Any]) -> Any:
        self.calls.append(payload)
        if self.error is not None:
            raise self.error
        return self.response


class FakeVectorStore:
    def __init__(
        self,
        results_by_query: dict[str, list[tuple[Document, float]]] | None = None,
        *,
        default_results: list[tuple[Document, float]] | None = None,
        error_queries: dict[str, Exception] | None = None,
    ) -> None:
        self.results_by_query = results_by_query or {}
        self.default_results = default_results or []
        self.error_queries = error_queries or {}
        self.calls: list[tuple[str, int]] = []

    async def asimilarity_search_with_score(self, query: str, k: int = 20) -> list[tuple[Document, float]]:
        self.calls.append((query, k))
        if query in self.error_queries:
            raise self.error_queries[query]
        pairs = self.results_by_query.get(query, self.default_results)
        return list(pairs[:k])


class FakeAsyncpgConnection:
    def __init__(
        self,
        rows: list[dict[str, Any]] | None = None,
        *,
        fetch_error: Exception | None = None,
    ) -> None:
        self.rows = rows or []
        self.fetch_error = fetch_error
        self.closed = False
        self.close_calls = 0
        self.fetch_calls: list[tuple[Any, ...]] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((sql, *args))
        if self.fetch_error is not None:
            raise self.fetch_error
        limit = next((a for a in args if isinstance(a, int)), len(self.rows))
        return list(self.rows[:limit])

    async def close(self) -> None:
        self.closed = True
        self.close_calls += 1


class FakeSessionMemory:
    def __init__(self, initial_history: dict[str, list[tuple[str, str]]] | None = None) -> None:
        self._store: dict[str, list[tuple[str, str]]] = {
            k: list(v) for k, v in (initial_history or {}).items()
        }
        self.get_calls: list[tuple[str, int]] = []
        self.save_calls: list[tuple[str, str, str]] = []
        self.clear_calls: list[str] = []

    async def get_recent_context(self, session_id: str, last_k: int = 5) -> str:
        self.get_calls.append((session_id, last_k))
        turns = self._store.get(session_id, [])[-last_k:]
        lines: list[str] = []
        for u, a in turns:
            lines.append(f"User: {u}")
            lines.append(f"Assistant: {a}")
        return "\n".join(lines)

    async def save_turn(self, session_id: str, user_query: str, assistant_answer: str) -> None:
        self.save_calls.append((session_id, user_query, assistant_answer))
        self._store.setdefault(session_id, []).append((user_query, assistant_answer))

    async def clear_session(self, session_id: str) -> None:
        self.clear_calls.append(session_id)
        self._store.pop(session_id, None)


class FakeRetrieverService:
    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self.chunks = chunks if chunks is not None else [make_sample_chunk()]
        self.retrieve_calls: list[dict[str, Any]] = []
        self.compare_calls: list[dict[str, Any]] = []

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def retrieve_with_trace(
        self,
        search_queries: list[str],
        rerank_query: str,
        intent: str = "conceptual",
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], EvalTrace]:
        self.retrieve_calls.append(
            {
                "search_queries": list(search_queries),
                "rerank_query": rerank_query,
                "intent": intent,
                "top_k": top_k,
                "candidate_k": candidate_k,
            }
        )
        effective_top_k = top_k or 5
        selected = list(self.chunks[:effective_top_k])
        trace = make_sample_trace(
            candidate_k_requested=candidate_k or 20,
            chunks=selected,
        )
        return selected, trace

    async def retrieve(
        self,
        search_queries: list[str],
        rerank_query: str,
        intent: str = "conceptual",
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        chunks, _ = await self.retrieve_with_trace(
            search_queries=search_queries,
            rerank_query=rerank_query,
            intent=intent,
            top_k=top_k,
            candidate_k=candidate_k,
        )
        return chunks

    async def compare_rerankers(
        self,
        search_queries: list[str],
        rerank_query: str,
        intent: str = "conceptual",
        top_k: int | None = None,
        candidate_k: int | None = None,
        include_eval_trace: bool = False,
    ) -> dict[str, Any]:
        self.compare_calls.append(
            {
                "search_queries": list(search_queries),
                "rerank_query": rerank_query,
                "intent": intent,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "include_eval_trace": include_eval_trace,
            }
        )
        effective_top_k = top_k or 5
        selected = list(self.chunks[:effective_top_k])
        jev_chunks = [
            c.model_copy(update={"score": 0.85, "rerank_raw": 0.85, "rerank_norm": 0.85})
            for c in selected
        ]
        result: dict[str, Any] = {
            "fusion_order": [c.chunk_id for c in selected],
            "bge": {
                "chunks": selected,
                "latency_ms": 14.2,
                "error": None,
                "backend": "BAAI/bge-reranker-base",
            },
            "jev": {
                "chunks": jev_chunks,
                "latency_ms": 120.5,
                "error": None,
                "backend": "jev/jev-1.13-free",
                "input_tokens": 200,
                "output_tokens": 12,
                "calls": 1,
            },
            "metrics": {
                "overlap_at_1": 1.0,
                "overlap_at_3": 1.0,
                "overlap_at_5": 1.0,
                "kendall_tau": 1.0 if len(selected) >= 2 else None,
                "candidate_k": len(selected),
                "top_k": min(effective_top_k, len(selected)),
            },
        }
        if include_eval_trace:
            result["eval_trace"] = make_sample_trace(
                candidate_k_requested=candidate_k or 20,
                chunks=selected,
            )
        return result


class FakeRAGService:
    def __init__(
        self,
        *,
        chunks: list[RetrievedChunk] | None = None,
        generation_enabled: bool = True,
    ) -> None:
        self.retriever = FakeRetrieverService(chunks=chunks)
        self.generation_enabled = generation_enabled
        self.rewrite_calls: list[tuple[str, str, bool]] = []
        self.chat_calls: list[dict[str, Any]] = []

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "app_name": "postgres-rag-api",
            "table_name": "pg_docs_topicwise",
            "retrieval_enabled": True,
            "generation_enabled": self.generation_enabled,
        }

    async def rewrite(self, query: str, history: str = "") -> QueryRewritePlan:
        self.rewrite_calls.append((query, history, False))
        return make_sample_rewrite(query)

    async def rewrite_with_trace(self, query: str, history: str = "") -> RewriteTraceResult:
        self.rewrite_calls.append((query, history, True))
        return RewriteTraceResult(
            plan=make_sample_rewrite(query),
            raw_output='{"intent":"conceptual"}',
            latency_ms=11.5,
            fallback=False,
            in_tokens=45,
            out_tokens=19,
        )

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
        self.chat_calls.append(
            {
                "query": query,
                "session_id": session_id,
                "history": history,
                "retrieval_enabled": retrieval_enabled,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "include_eval_trace": include_eval_trace,
            }
        )
        rewrite = make_sample_rewrite(query)
        chunks: list[RetrievedChunk] = []
        trace: EvalTrace | None = None
        if retrieval_enabled:
            if include_eval_trace:
                chunks, trace = await self.retriever.retrieve_with_trace(
                    rewrite.search_queries,
                    rewrite.rerank_query,
                    intent=rewrite.intent,
                    top_k=top_k,
                    candidate_k=candidate_k,
                )
            else:
                chunks = await self.retriever.retrieve(
                    rewrite.search_queries,
                    rewrite.rerank_query,
                    intent=rewrite.intent,
                    top_k=top_k,
                    candidate_k=candidate_k,
                )
        elif include_eval_trace:
            trace = make_sample_trace(candidate_k_requested=0, chunks=[])

        answer = AnswerPayload(
            sql="CREATE INDEX idx_active ON orders (id) WHERE active;",
            explanation="Partial indexes index only rows satisfying a WHERE predicate.",
            optimization_notes="Smaller index footprint improves cache hit rate.",
            assumptions="Assumes PostgreSQL 18.",
        )
        return ChatResponse(
            query=query,
            session_id=session_id or "",
            rewrite=rewrite,
            answer=answer,
            chunks=chunks,
            retrieval_enabled=retrieval_enabled,
            eval_trace=trace,
        )


@contextmanager
def mounted_test_client(
    rag_service: FakeRAGService | None = None,
    memory: FakeSessionMemory | None = None,
) -> Iterator[TestClient]:
    """Yield a FastAPI TestClient wired to fake services (never runs Postgres lifespan)."""
    rag = rag_service or FakeRAGService()
    mem = memory or FakeSessionMemory()
    prev_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_memory] = lambda: mem
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(prev_overrides)


# Optional pytest fixtures when pytest is installed.
try:
    import pytest  # type: ignore
except ImportError:
    pytest = None  # type: ignore

if pytest is not None:

    @pytest.fixture
    def fake_rag_service() -> FakeRAGService:
        return FakeRAGService()

    @pytest.fixture
    def fake_memory() -> FakeSessionMemory:
        return FakeSessionMemory()

    @pytest.fixture
    def test_client(
        fake_rag_service: FakeRAGService,
        fake_memory: FakeSessionMemory,
    ) -> Iterator[TestClient]:
        with mounted_test_client(fake_rag_service, fake_memory) as client:
            yield client
