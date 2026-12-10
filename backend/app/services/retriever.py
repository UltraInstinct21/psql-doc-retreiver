from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
import re
import time
from functools import lru_cache
from itertools import combinations

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

import asyncpg
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from sentence_transformers import CrossEncoder

from backend.app.core.config import settings
from backend.app.schemas.chat import (
    CandidateTraceItem,
    EvalTrace,
    RetrievedChunk,
    StageTelemetry,
    SubqueryHitTrace,
)


def _pick_reranker_device() -> str:
    if settings.reranker_device == "auto":
        return "cuda" if torch and torch.cuda.is_available() else "cpu"
    if settings.reranker_device == "cuda" and not (torch and torch.cuda.is_available()):
        return "cpu"
    return settings.reranker_device


@lru_cache(maxsize=1)
def _build_embedding_model() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model="qwen3-embedding:8b",
        dimensions=1024,
    )


@lru_cache(maxsize=1)
def _build_reranker() -> CrossEncoder:
    return CrossEncoder(
        settings.reranker_model,
        max_length=512,
        device=_pick_reranker_device(),
        trust_remote_code=True,
        cache_folder=os.path.expanduser("~/.cache/huggingface"),
    )


def _content_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _doc_level(doc) -> int | None:
    raw = (doc.metadata or {}).get("level")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _doc_identity(doc) -> str:
    meta = doc.metadata or {}
    if meta.get("chunk_id"):
        return str(meta["chunk_id"])
    # Hash content so distinct chunks sharing a heading don't collapse.
    digest = _content_sha1(doc.page_content)[:16]
    heading = str(meta.get("heading") or "").strip()
    return f"{heading}#{digest}" if heading else digest


def _distance_to_similarity(distance: float) -> float:
    """Cosine distance (0=identical) -> similarity in 0-1. Clipped."""
    try:
        sim = 1.0 - float(distance)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, sim))


def _min_max_norm(values: dict[str, float]) -> dict[str, float]:
    """Per-query min-max normalization to 0-1. All-equal -> 1.0."""
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if hi <= lo:
        return {k: 1.0 for k in values}
    span = hi - lo
    return {k: (v - lo) / span for k, v in values.items()}


_FTS_STOPWORDS = frozenset({
    "postgres", "postgresql", "pg", "pg17", "pg18",
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "can", "could", "should", "would", "may", "might", "must", "will", "shall",
    "do", "does", "did", "done", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "get", "gets", "got", "make", "makes", "made",
    "use", "uses", "used", "using", "need", "needs", "want", "wants",
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "for", "of",
    "in", "on", "at", "to", "from", "by", "with", "about", "into", "through",
    "during", "before", "after", "above", "below", "between", "under", "over",
    "without", "within", "along", "across", "against", "than", "that", "this",
    "these", "those", "it", "its", "they", "them", "their", "you", "your", "i", "we",
    "my", "our", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "too", "very",
    "just", "still", "also", "while", "instead", "rather", "whether",
})
_FTS_IDENT_STOPWORDS = frozenset({"no", "or", "and", "not", "the", "of", "to", "in", "on", "by", "for", "with"})


def _fts_query(text: str, *, max_terms: int = 10) -> tuple[str, str, str | None]:
    """Build phrase-free GIN filter query, ranking query, and exact-identifier regex.

    Avoids quoted/hyphenated phrase operators (<->) in websearch_to_tsquery so PostgreSQL
    resolves the GIN index without lossy heap rechecks over the 5 multi-MB container rows.
    """
    raw_words = list(dict.fromkeys(re.findall(r"(?:--)?\w+(?:[.-]\w+)*", text.lower())))
    identifiers = [
        w
        for w in raw_words
        if ("_" in w or w.startswith("--") or any(c.isdigit() for c in w))
        and w not in _FTS_STOPWORDS
        and not w.isdecimal()
    ]
    alnum_tokens = list(dict.fromkeys(re.findall(r"[a-z0-9]+", text.lower())))
    terms = [w for w in alnum_tokens if w not in _FTS_STOPWORDS and not w.isdecimal() and len(w) > 1]
    if not terms:
        terms = [w for w in alnum_tokens if w != "or" and not w.isdecimal()] or [w for w in alnum_tokens if w != "or"]
    if not terms:
        return "", "", None

    id_parts: list[str] = []
    ident_clauses: list[str] = []
    for ident in identifiers:
        parts = [
            t
            for t in re.findall(r"[a-z0-9]+", ident)
            if t not in _FTS_IDENT_STOPWORDS and not t.isdecimal() and len(t) > 1
        ]
        if parts:
            ident_clauses.append(" ".join(parts))
            for part in parts:
                if part not in id_parts:
                    id_parts.append(part)

    id_part_set = set(id_parts)
    ranked_terms = sorted(terms, key=lambda w: (w in id_part_set, len(w)), reverse=True)[:max_terms]
    rank_query = " OR ".join(ranked_terms)

    clauses = list(ident_clauses)
    non_id = [w for w in ranked_terms if w not in id_part_set]
    if len(ranked_terms) >= 2:
        pair_pool = (id_parts + non_id)[:8]
        for a, b in combinations(pair_pool, 2):
            clauses.append(f"{a} {b}")
    if not clauses:
        clauses = list(ranked_terms)
    filter_query = " OR ".join(dict.fromkeys(clauses))

    exact = "|".join(re.escape(w) for w in identifiers)
    identifier_pattern = rf"(?<![[:alnum:]_])({exact})(?![[:alnum:]_])" if exact else None
    return filter_query, rank_query, identifier_pattern


def _chunk_to_result(
    doc,
    *,
    score: float,
    rank: int,
    scoring_method: str,
    vector_score: float | None,
    fts_score: float | None,
    fusion_score: float | None,
    rerank_raw: float | None,
    rerank_norm: float | None,
    chunk_id: str | None = None,
    content_sha1: str | None = None,
    level: int | None = None,
    raw_vector_distance: float | None = None,
    raw_fts_rank: float | None = None,
    matched_subqueries: list[str] | None = None,
) -> RetrievedChunk:
    title = str((doc.metadata or {}).get("heading") or "Untitled")
    source = str((doc.metadata or {}).get("source") or settings.table_name)
    snippet = re.sub(r"\s+", " ", doc.page_content).strip()[:240]
    return RetrievedChunk(
        title=title,
        score=float(max(0.0, min(1.0, score))),
        snippet=snippet,
        content=doc.page_content,
        source=source,
        rank=int(rank),
        scoring_method=scoring_method,
        vector_score=vector_score,
        fts_score=fts_score,
        fusion_score=fusion_score,
        rerank_raw=rerank_raw,
        rerank_norm=rerank_norm,
        chunk_id=chunk_id if chunk_id is not None else _doc_identity(doc),
        content_sha1=content_sha1 if content_sha1 is not None else _content_sha1(doc.page_content),
        level=level if level is not None else _doc_level(doc),
        raw_vector_distance=raw_vector_distance,
        raw_fts_rank=raw_fts_rank,
        matched_subqueries=list(matched_subqueries or []),
    )


def _kendall_tau(order_a: list[str], order_b: list[str]) -> float | None:
    """Kendall tau between two rankings over the same ident set. Pure-python."""
    if len(order_a) < 2 or set(order_a) != set(order_b):
        return None
    pos_b = {ident: i for i, ident in enumerate(order_b)}
    conc = disc = 0
    for i in range(len(order_a)):
        for j in range(i + 1, len(order_a)):
            a = pos_b[order_a[i]] - pos_b[order_a[j]]
            if a < 0:
                conc += 1
            elif a > 0:
                disc += 1
    denom = conc + disc
    return (conc - disc) / denom if denom else None


def _overlap_at_k(order_a: list[str], order_b: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    sa, sb = set(order_a[:k]), set(order_b[:k])
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


@dataclass
class _CandidatePool:
    full_fusion_idents: list[str] = field(default_factory=list)
    ranked_idents: list[str] = field(default_factory=list)
    doc_map: dict[str, Document] = field(default_factory=dict)
    vector_scores: dict[str, float] = field(default_factory=dict)
    fts_scores: dict[str, float] = field(default_factory=dict)
    fusion_scores: dict[str, float] = field(default_factory=dict)
    best_distance: dict[str, float] = field(default_factory=dict)
    best_fts: dict[str, float] = field(default_factory=dict)
    vector_only_ids: list[str] = field(default_factory=list)
    fts_only_ids: list[str] = field(default_factory=list)
    matched_subqueries: dict[str, list[str]] = field(default_factory=dict)
    subquery_hits: list[SubqueryHitTrace] = field(default_factory=list)
    vector_errors: list[str] = field(default_factory=list)
    fts_errors: list[str] = field(default_factory=list)
    dense_ms: float = 0.0
    fts_ms: float = 0.0
    fusion_ms: float = 0.0


class RetrieverService:
    def __init__(self) -> None:
        self._engine = None
        self._store = None
        self._initialized = False
        self._logger = logging.getLogger(__name__)

    async def initialize(self) -> None:
        if self._initialized:
            return

        self._engine = PGEngine.from_connection_string(settings.connection_string)
        self._store = await PGVectorStore.create(
            engine=self._engine,
            table_name=settings.table_name,
            embedding_service=_build_embedding_model(),
        )
        self._initialized = True
        # Pre-warm reranker in background task so initial requests don't block
        asyncio.create_task(asyncio.to_thread(self._warmup_reranker))

    def _warmup_reranker(self) -> None:
        try:
            _build_reranker()
        except Exception as exc:
            self._logger.warning("Background reranker warmup failed: %s", exc)

    async def close(self) -> None:
        if self._engine:
            try:
                await self._engine.close()
            except Exception as exc:
                self._logger.warning("Failed to close PGEngine: %s", exc)
            self._engine = None
            self._initialized = False

    async def _fetch_fts_results_with_error(
        self, query: str, limit: int
    ) -> tuple[list[tuple[Document, float]], float, str | None]:
        filter_query, rank_query, identifier_pattern = _fts_query(query)
        if not filter_query:
            return [], 0.0, None
        db_url = settings.connection_string.replace("postgresql+asyncpg://", "postgresql://")
        conn = None
        started = time.perf_counter()
        try:
            conn = await asyncpg.connect(db_url)
            # The five oversized TOC containers duplicate their indexed child sections.
            rows = await conn.fetch(
                f"""
                WITH q AS (
                    SELECT websearch_to_tsquery('english', $1) AS filt,
                           websearch_to_tsquery('english', $2) AS terms
                )
                SELECT content, langchain_metadata,
                       ts_rank(to_tsvector('english', content), q.terms, 1)
                       + ts_rank(to_tsvector('english', coalesce(langchain_metadata->>'heading', '')), q.terms)
                       + CASE WHEN $4::text IS NOT NULL AND content ~* $4 THEN 1.0 ELSE 0.0 END AS rank
                FROM {settings.table_name}, q
                WHERE octet_length(content) <= 100000
                  AND to_tsvector('english', content) @@ q.filt
                ORDER BY rank DESC, langchain_id
                LIMIT $3;
                """,
                filter_query,
                rank_query,
                limit,
                identifier_pattern,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            err_msg = f"{type(exc).__name__}: {exc}"
            self._logger.warning("FTS search failed for query=%r: %s", query, err_msg)
            return [], elapsed_ms, err_msg
        finally:
            if conn is not None:
                try:
                    await conn.close()
                except Exception as close_exc:
                    self._logger.warning("Failed to close FTS asyncpg connection: %s", close_exc)

        results = []
        for row in rows:
            meta = json.loads(row["langchain_metadata"]) if isinstance(row["langchain_metadata"], str) else row["langchain_metadata"]
            doc = Document(page_content=row["content"], metadata=meta)
            results.append((doc, float(row["rank"])))
        return results, elapsed_ms, None

    async def _fetch_fts_results(self, query: str, limit: int) -> list[tuple[Document, float]]:
        results, _, _ = await self._fetch_fts_results_with_error(query, limit)
        return results

    async def _collect_candidates(
        self,
        search_queries: list[str],
        intent: str,
        candidate_k: int,
    ) -> _CandidatePool:
        """Run vector + FTS searches and fuse. Shared by retrieve() and compare()."""
        # Keep best raw value per doc across all search queries:
        # vector -> lowest cosine distance; fts -> highest ts_rank_cd.
        best_distance: dict[str, float] = {}
        best_fts: dict[str, float] = {}
        doc_map: dict[str, Document] = {}
        matched_subqueries: dict[str, list[str]] = {}
        subquery_hits: list[SubqueryHitTrace] = []
        vector_errors: list[str] = []
        fts_errors: list[str] = []
        total_dense_ms = 0.0
        total_fts_ms = 0.0

        for search_query in search_queries:
            vec_ids: list[str] = []
            fts_ids: list[str] = []
            vec_err: str | None = None

            # Vector Search
            v_start = time.perf_counter()
            try:
                pairs = await self._store.asimilarity_search_with_score(search_query, k=candidate_k)
                vec_ms = (time.perf_counter() - v_start) * 1000.0
                for doc, distance in pairs:
                    ident = _doc_identity(doc)
                    doc_map[ident] = doc
                    vec_ids.append(ident)
                    dist = float(distance)
                    if ident not in best_distance or dist < best_distance[ident]:
                        best_distance[ident] = dist
                    subs = matched_subqueries.setdefault(ident, [])
                    if search_query not in subs:
                        subs.append(search_query)
            except Exception as exc:
                vec_ms = (time.perf_counter() - v_start) * 1000.0
                vec_err = f"{type(exc).__name__}: {exc}"
                vector_errors.append(vec_err)
                self._logger.warning("Vector search failed for query=%r: %s", search_query, vec_err)
            total_dense_ms += vec_ms

            # FTS Search
            fts_pairs, fts_ms, fts_err = await self._fetch_fts_results_with_error(search_query, limit=candidate_k)
            total_fts_ms += fts_ms
            if fts_err:
                fts_errors.append(fts_err)
            for doc, rank_value in fts_pairs:
                ident = _doc_identity(doc)
                doc_map[ident] = doc
                fts_ids.append(ident)
                val = float(rank_value)
                if ident not in best_fts or val > best_fts[ident]:
                    best_fts[ident] = val
                subs = matched_subqueries.setdefault(ident, [])
                if search_query not in subs:
                    subs.append(search_query)

            subquery_hits.append(
                SubqueryHitTrace(
                    query=search_query,
                    vector_ids=vec_ids,
                    fts_ids=fts_ids,
                    vector_ms=vec_ms,
                    fts_ms=fts_ms,
                    vector_error=vec_err,
                    fts_error=fts_err,
                )
            )

        if not doc_map:
            return _CandidatePool(
                subquery_hits=subquery_hits,
                vector_errors=vector_errors,
                fts_errors=fts_errors,
                dense_ms=total_dense_ms,
                fts_ms=total_fts_ms,
                fusion_ms=0.0,
            )

        fusion_start = time.perf_counter()
        # Normalize each branch to 0-1 (per query batch, min-max).
        # Missing branch -> 0.0 (explicit, not a sentinel rank).
        raw_vector_sim = {ident: _distance_to_similarity(best_distance[ident]) for ident in doc_map if ident in best_distance}
        raw_fts = {ident: best_fts[ident] for ident in doc_map if ident in best_fts}
        norm_vector = _min_max_norm(raw_vector_sim)
        norm_fts = _min_max_norm(raw_fts)
        vector_scores = {ident: norm_vector.get(ident, 0.0) for ident in doc_map}
        fts_scores = {ident: norm_fts.get(ident, 0.0) for ident in doc_map}

        vector_only_ids = sorted(best_distance, key=lambda i: best_distance[i])
        fts_only_ids = sorted(best_fts, key=lambda i: best_fts[i], reverse=True)
        vector_rank_map = {ident: rank for rank, ident in enumerate(vector_only_ids, start=1)}
        fts_rank_map = {ident: rank for rank, ident in enumerate(fts_only_ids, start=1)}

        # Weighted Reciprocal Rank Fusion (k=60, 0.70 vector + 0.30 FTS), normalized
        # by (k + 1) so scores stay in [0, 1] (rank-1 in both branches = 1.0).
        rrf_k = 60.0
        v_weight = 0.70
        f_weight = 0.30
        fusion_scores = {
            ident: (
                (v_weight * ((rrf_k + 1.0) / (rrf_k + vector_rank_map[ident])) if ident in vector_rank_map else 0.0)
                + (f_weight * ((rrf_k + 1.0) / (rrf_k + fts_rank_map[ident])) if ident in fts_rank_map else 0.0)
            )
            for ident in doc_map
        }

        # Sort by fusion score descending, keep full union + truncated candidate pool
        full_fusion_idents = sorted(fusion_scores, key=lambda i: fusion_scores[i], reverse=True)
        ranked_idents = full_fusion_idents[:candidate_k]
        fusion_ms = (time.perf_counter() - fusion_start) * 1000.0

        return _CandidatePool(
            full_fusion_idents=full_fusion_idents,
            ranked_idents=ranked_idents,
            doc_map=doc_map,
            vector_scores=vector_scores,
            fts_scores=fts_scores,
            fusion_scores=fusion_scores,
            best_distance=best_distance,
            best_fts=best_fts,
            vector_only_ids=vector_only_ids,
            fts_only_ids=fts_only_ids,
            matched_subqueries=matched_subqueries,
            subquery_hits=subquery_hits,
            vector_errors=vector_errors,
            fts_errors=fts_errors,
            dense_ms=total_dense_ms,
            fts_ms=total_fts_ms,
            fusion_ms=fusion_ms,
        )

    async def _rerank_bge(
        self,
        docs: list,
        ranked_idents: list[str],
        doc_map: dict,
        vector_scores: dict[str, float],
        fts_scores: dict[str, float],
        fusion_scores: dict[str, float],
        rerank_query: str,
        top_k: int,
        *,
        best_distance: dict[str, float] | None = None,
        best_fts: dict[str, float] | None = None,
        matched_subqueries: dict[str, list[str]] | None = None,
    ) -> tuple[list[RetrievedChunk], float, str | None, list[float]]:
        """Run local BGE cross-encoder. Returns (chunks, latency_ms, error, raw_scores)."""
        started = time.perf_counter()
        try:
            reranker = _build_reranker()
            rerank_raw_list = await asyncio.wait_for(
                asyncio.to_thread(reranker.predict, [(rerank_query, doc.page_content) for doc in docs]),
                timeout=settings.reranker_timeout_s,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            raw_by_ident = {ident: float(rerank_raw_list[i]) for i, ident in enumerate(ranked_idents)}
            norm_by_ident = _min_max_norm(raw_by_ident)
            bge_top_indices = sorted(range(len(docs)), key=lambda i: raw_by_ident[ranked_idents[i]], reverse=True)[:top_k]

            # Reorder only the final top_k BGE selections using RRF(bge_rank, vector_rank)
            # so full-document dense ranking can rescue canonical sections truncated at BGE's 512-token limit.
            if best_distance:
                vec_order = sorted(best_distance, key=lambda ident: best_distance[ident])
                vec_rank_map = {ident: r for r, ident in enumerate(vec_order, start=1)}
                rrf_k = 60.0
                bge_rank_in_top = {idx: r for r, idx in enumerate(bge_top_indices, start=1)}
                order = sorted(
                    bge_top_indices,
                    key=lambda idx: (
                        (1.0 / (rrf_k + bge_rank_in_top[idx]))
                        + (
                            1.0 / (rrf_k + vec_rank_map[ranked_idents[idx]])
                            if ranked_idents[idx] in vec_rank_map
                            else 0.0
                        ),
                        raw_by_ident[ranked_idents[idx]],
                    ),
                    reverse=True,
                )
            else:
                order = bge_top_indices
            results = []
            for final_rank, i in enumerate(order, start=1):
                ident = ranked_idents[i]
                results.append(
                    _chunk_to_result(
                        docs[i],
                        score=norm_by_ident[ident],
                        rank=final_rank,
                        scoring_method="reranked",
                        vector_score=vector_scores[ident],
                        fts_score=fts_scores[ident],
                        fusion_score=fusion_scores[ident],
                        rerank_raw=raw_by_ident[ident],
                        rerank_norm=norm_by_ident[ident],
                        chunk_id=ident,
                        raw_vector_distance=best_distance.get(ident) if best_distance else None,
                        raw_fts_rank=best_fts.get(ident) if best_fts else None,
                        matched_subqueries=matched_subqueries.get(ident) if matched_subqueries else None,
                    )
                )
            return results, latency_ms, None, [raw_by_ident[i] for i in ranked_idents]
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            err_msg = f"{type(exc).__name__}: {exc}"
            self._logger.warning("BGE rerank failed, falling back to fusion scores: %s", err_msg)
            # Fallback: same 0-1 scale, fusion score is the final score.
            results = []
            for final_rank, ident in enumerate(ranked_idents[:top_k], start=1):
                results.append(
                    _chunk_to_result(
                        doc_map[ident],
                        score=fusion_scores[ident],
                        rank=final_rank,
                        scoring_method="fusion_fallback",
                        vector_score=vector_scores[ident],
                        fts_score=fts_scores[ident],
                        fusion_score=fusion_scores[ident],
                        rerank_raw=None,
                        rerank_norm=None,
                        chunk_id=ident,
                        raw_vector_distance=best_distance.get(ident) if best_distance else None,
                        raw_fts_rank=best_fts.get(ident) if best_fts else None,
                        matched_subqueries=matched_subqueries.get(ident) if matched_subqueries else None,
                    )
                )
            return results, latency_ms, err_msg, []

    def _build_eval_trace(
        self,
        pool: _CandidatePool,
        *,
        candidate_k_requested: int,
        bge_ms: float = 0.0,
        bge_err: str | None = None,
        bge_raw: list[float] | None = None,
        jev_out=None,
        total_ms: float = 0.0,
    ) -> EvalTrace:
        vector_rank_map = {ident: r for r, ident in enumerate(pool.vector_only_ids, start=1)}
        fts_rank_map = {ident: r for r, ident in enumerate(pool.fts_only_ids, start=1)}
        candidate_set = set(pool.ranked_idents)

        bge_raw_by_ident: dict[str, float] = {}
        bge_norm_by_ident: dict[str, float] = {}
        bge_rank_by_ident: dict[str, int] = {}
        if bge_raw and not bge_err and len(bge_raw) == len(pool.ranked_idents):
            bge_raw_by_ident = {ident: bge_raw[i] for i, ident in enumerate(pool.ranked_idents)}
            bge_norm_by_ident = _min_max_norm(bge_raw_by_ident)
            bge_full_order = sorted(pool.ranked_idents, key=lambda ident: bge_raw_by_ident[ident], reverse=True)
            bge_rank_by_ident = {ident: r for r, ident in enumerate(bge_full_order, start=1)}

        jev_by_ident: dict[str, float] = {}
        jev_rank_by_ident: dict[str, int] = {}
        if jev_out is not None and not jev_out.error and len(jev_out.scores) == len(pool.ranked_idents):
            jev_by_ident = {ident: float(jev_out.scores[i]) for i, ident in enumerate(pool.ranked_idents)}
            jev_full_order = sorted(pool.ranked_idents, key=lambda ident: jev_by_ident[ident], reverse=True)
            jev_rank_by_ident = {ident: r for r, ident in enumerate(jev_full_order, start=1)}

        candidates: list[CandidateTraceItem] = []
        for fusion_rank, ident in enumerate(pool.full_fusion_idents, start=1):
            doc = pool.doc_map[ident]
            in_vec = ident in pool.best_distance
            in_fts = ident in pool.best_fts
            if in_vec and in_fts:
                branch_presence = "both"
            elif in_vec:
                branch_presence = "vector_only"
            else:
                branch_presence = "fts_only"

            in_pool = ident in candidate_set
            candidates.append(
                CandidateTraceItem(
                    chunk_id=ident,
                    content_sha1=_content_sha1(doc.page_content),
                    title=str((doc.metadata or {}).get("heading") or "Untitled"),
                    source=str((doc.metadata or {}).get("source") or settings.table_name),
                    level=_doc_level(doc),
                    branch_presence=branch_presence,
                    vector_rank=vector_rank_map.get(ident),
                    fts_rank=fts_rank_map.get(ident),
                    fusion_rank=fusion_rank,
                    raw_vector_distance=pool.best_distance.get(ident),
                    raw_fts_score=pool.best_fts.get(ident),
                    vector_score=pool.vector_scores.get(ident, 0.0),
                    fts_score=pool.fts_scores.get(ident, 0.0),
                    fusion_score=pool.fusion_scores.get(ident, 0.0),
                    bge_raw=bge_raw_by_ident.get(ident) if in_pool else None,
                    bge_norm=bge_norm_by_ident.get(ident) if in_pool else None,
                    bge_rank=bge_rank_by_ident.get(ident) if in_pool else None,
                    jev_score=jev_by_ident.get(ident) if in_pool else None,
                    jev_rank=jev_rank_by_ident.get(ident) if in_pool else None,
                    matched_subqueries=list(pool.matched_subqueries.get(ident, [])),
                )
            )

        jev_err = jev_out.error if jev_out is not None else None
        if bge_err and jev_err:
            rerank_error = f"bge={bge_err}; jev={jev_err}"
        elif jev_out is not None and bge_err:
            rerank_error = f"bge={bge_err}"
        elif jev_err:
            rerank_error = f"jev={jev_err}"
        else:
            rerank_error = bge_err

        telemetry = StageTelemetry(
            dense_ms=pool.dense_ms,
            fts_ms=pool.fts_ms,
            fusion_ms=pool.fusion_ms,
            rerank_ms=bge_ms + (jev_out.latency_ms if jev_out is not None else 0.0),
            total_ms=total_ms,
            rerank_fallback=bool(bge_err or jev_err),
            rerank_error=rerank_error,
            vector_errors=list(pool.vector_errors),
            fts_errors=list(pool.fts_errors),
            jev_in_tokens=jev_out.input_tokens if jev_out is not None else 0,
            jev_out_tokens=jev_out.output_tokens if jev_out is not None else 0,
        )

        return EvalTrace(
            candidate_k_requested=candidate_k_requested,
            total_union_candidates=len(pool.full_fusion_idents),
            vector_only_ids=list(pool.vector_only_ids),
            fts_only_ids=list(pool.fts_only_ids),
            fusion_order_ids=list(pool.ranked_idents),
            subquery_hits=list(pool.subquery_hits),
            candidates=candidates,
            telemetry=telemetry,
        )

    async def retrieve_with_trace(
        self,
        search_queries: list[str],
        rerank_query: str,
        intent: str = "conceptual",
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], EvalTrace]:
        started = time.perf_counter()
        await self.initialize()

        top_k = top_k or settings.top_k
        candidate_k = candidate_k or settings.retrieval_k

        pool = await self._collect_candidates(search_queries, intent, candidate_k)
        if not pool.ranked_idents:
            total_ms = (time.perf_counter() - started) * 1000.0
            trace = self._build_eval_trace(pool, candidate_k_requested=candidate_k, total_ms=total_ms)
            return [], trace

        docs = [pool.doc_map[ident] for ident in pool.ranked_idents]
        chunks, bge_ms, bge_err, bge_raw = await self._rerank_bge(
            docs,
            pool.ranked_idents,
            pool.doc_map,
            pool.vector_scores,
            pool.fts_scores,
            pool.fusion_scores,
            rerank_query,
            top_k,
            best_distance=pool.best_distance,
            best_fts=pool.best_fts,
            matched_subqueries=pool.matched_subqueries,
        )
        total_ms = (time.perf_counter() - started) * 1000.0
        trace = self._build_eval_trace(
            pool,
            candidate_k_requested=candidate_k,
            bge_ms=bge_ms,
            bge_err=bge_err,
            bge_raw=bge_raw,
            total_ms=total_ms,
        )
        return chunks, trace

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
    ) -> dict:
        """Side-by-side: identical fusion candidates, BGE vs Jev (zen) scoring.

        Returns dict with bge/jev branches (chunks + latency + meta) and
        agreement metrics (overlap@k, kendall tau) over the candidate pool.
        """
        from backend.app.services.jev_reranker import rerank_with_jev

        started = time.perf_counter()
        await self.initialize()
        top_k = top_k or settings.top_k
        candidate_k = candidate_k or settings.retrieval_k

        pool = await self._collect_candidates(search_queries, intent, candidate_k)
        if not pool.ranked_idents:
            empty_result: dict = {
                "fusion_order": [],
                "bge": {"chunks": [], "latency_ms": 0.0, "error": None, "backend": settings.reranker_model},
                "jev": {
                    "chunks": [],
                    "latency_ms": 0.0,
                    "error": None,
                    "backend": settings.jev_model,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "calls": 0,
                },
                "metrics": {
                    "overlap_at_1": 0.0,
                    "overlap_at_3": 0.0,
                    "overlap_at_5": 0.0,
                    "kendall_tau": None,
                    "candidate_k": 0,
                    "top_k": top_k,
                },
            }
            if include_eval_trace:
                total_ms = (time.perf_counter() - started) * 1000.0
                empty_result["eval_trace"] = self._build_eval_trace(
                    pool, candidate_k_requested=candidate_k, total_ms=total_ms
                )
            return empty_result

        docs = [pool.doc_map[ident] for ident in pool.ranked_idents]

        bge_chunks, bge_ms, bge_err, bge_raw = await self._rerank_bge(
            docs,
            pool.ranked_idents,
            pool.doc_map,
            pool.vector_scores,
            pool.fts_scores,
            pool.fusion_scores,
            rerank_query,
            top_k,
            best_distance=pool.best_distance,
            best_fts=pool.best_fts,
            matched_subqueries=pool.matched_subqueries,
        )

        jev_pairs = [
            (str((doc.metadata or {}).get("heading") or "Untitled"), doc.page_content)
            for doc in docs
        ]
        jev_out = await rerank_with_jev(rerank_query, jev_pairs)
        # Map Jev scores (aligned with fusion order) back to idents, sort desc.
        jev_by_ident = {ident: float(jev_out.scores[i]) for i, ident in enumerate(pool.ranked_idents)}
        jev_order_idx = sorted(range(len(docs)), key=lambda i: jev_out.scores[i], reverse=True)[:top_k]
        jev_chunks: list[RetrievedChunk] = []
        for final_rank, i in enumerate(jev_order_idx, start=1):
            ident = pool.ranked_idents[i]
            jev_chunks.append(
                _chunk_to_result(
                    docs[i],
                    score=jev_by_ident[ident],  # calibrated 0-1, no min-max
                    rank=final_rank,
                    scoring_method="reranked" if not jev_out.error else "fusion_fallback",
                    vector_score=pool.vector_scores[ident],
                    fts_score=pool.fts_scores[ident],
                    fusion_score=pool.fusion_scores[ident],
                    rerank_raw=jev_by_ident[ident],
                    rerank_norm=jev_by_ident[ident],
                    chunk_id=ident,
                    raw_vector_distance=pool.best_distance.get(ident),
                    raw_fts_rank=pool.best_fts.get(ident),
                    matched_subqueries=pool.matched_subqueries.get(ident),
                )
            )

        # Agreement metrics over FULL candidate pool (fusion-ordered idents reranked).
        if bge_raw and not bge_err:
            bge_raw_by_ident = {ident: bge_raw[i] for i, ident in enumerate(pool.ranked_idents)}
            bge_full_order = sorted(pool.ranked_idents, key=lambda i: bge_raw_by_ident[i], reverse=True)
        else:
            # Fallback path returns fusion order.
            bge_full_order = list(pool.ranked_idents)
        jev_full_order = sorted(pool.ranked_idents, key=lambda i: jev_by_ident[i], reverse=True)

        k = min(top_k, len(pool.ranked_idents))
        metrics = {
            "overlap_at_1": _overlap_at_k(bge_full_order, jev_full_order, min(1, len(pool.ranked_idents))),
            "overlap_at_3": _overlap_at_k(bge_full_order, jev_full_order, min(3, len(pool.ranked_idents))),
            "overlap_at_5": _overlap_at_k(bge_full_order, jev_full_order, min(5, len(pool.ranked_idents))),
            "kendall_tau": _kendall_tau(bge_full_order, jev_full_order),
            "candidate_k": len(pool.ranked_idents),
            "top_k": k,
        }
        result: dict = {
            "fusion_order": pool.ranked_idents,
            "bge": {
                "chunks": bge_chunks,
                "latency_ms": bge_ms,
                "error": bge_err,
                "backend": settings.reranker_model,
            },
            "jev": {
                "chunks": jev_chunks,
                "latency_ms": jev_out.latency_ms,
                "error": jev_out.error,
                "backend": jev_out.backend,
                "input_tokens": jev_out.input_tokens,
                "output_tokens": jev_out.output_tokens,
                "calls": jev_out.calls,
            },
            "metrics": metrics,
        }
        if include_eval_trace:
            total_ms = (time.perf_counter() - started) * 1000.0
            result["eval_trace"] = self._build_eval_trace(
                pool,
                candidate_k_requested=candidate_k,
                bge_ms=bge_ms,
                bge_err=bge_err,
                bge_raw=bge_raw,
                jev_out=jev_out,
                total_ms=total_ms,
            )
        return result
