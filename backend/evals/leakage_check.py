"""Automated data-leakage and split-isolation gates for evaluation datasets."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Iterable, Sequence

from backend.evals.config import eval_config

_QUOTED_SPAN_RE = re.compile(r"`[^`]+`|'[^']+'|\"[^\"]+\"")
_WORD_RE = re.compile(r"[a-z0-9_]+")


def _strip_excluded(
    text: str,
    *,
    strip_quoted: bool = True,
    excluded_terms: Iterable[str] = (),
) -> str:
    cleaned = text.lower()
    if strip_quoted:
        cleaned = _QUOTED_SPAN_RE.sub(" ", cleaned)
    for term in excluded_terms:
        t = term.strip().lower()
        if t:
            cleaned = re.sub(rf"(?<!\w){re.escape(t)}(?!\w)", " ", cleaned)
    return cleaned


def tokenize_normalized(
    text: str,
    *,
    strip_quoted: bool = False,
    excluded_terms: Iterable[str] = (),
) -> list[str]:
    """Normalize text to lowercase alphanumeric/underscore tokens."""
    cleaned = _strip_excluded(
        text,
        strip_quoted=strip_quoted,
        excluded_terms=excluded_terms,
    )
    return _WORD_RE.findall(cleaned)


def unigram_jaccard(
    query: str,
    target_text: str,
    *,
    excluded_terms: Iterable[str] = (),
    strip_quoted: bool = True,
) -> float:
    """Compute unigram Jaccard similarity excluding quoted SQL identifiers/GUCs."""
    q_tokens = set(
        tokenize_normalized(query, strip_quoted=strip_quoted, excluded_terms=excluded_terms)
    )
    t_tokens = set(
        tokenize_normalized(target_text, strip_quoted=strip_quoted, excluded_terms=excluded_terms)
    )
    union = q_tokens | t_tokens
    if not union:
        return 0.0
    return len(q_tokens & t_tokens) / float(len(union))


def rouge1_recall(
    query: str,
    target_text: str,
    *,
    excluded_terms: Iterable[str] = (),
    strip_quoted: bool = True,
) -> float:
    """Compute ROUGE-1 recall of ``query`` against ``target_text``."""
    q_tokens = tokenize_normalized(
        query, strip_quoted=strip_quoted, excluded_terms=excluded_terms
    )
    t_tokens = tokenize_normalized(
        target_text, strip_quoted=strip_quoted, excluded_terms=excluded_terms
    )
    if not t_tokens:
        return 0.0
    q_counts = Counter(q_tokens)
    t_counts = Counter(t_tokens)
    overlap = sum(min(q_counts[tok], t_counts[tok]) for tok in t_counts)
    return overlap / float(len(t_tokens))


def has_verbatim_heading(
    query: str,
    heading: str,
    *,
    min_heading_words: int = eval_config.leakage_min_verbatim_heading_words,
) -> bool:
    """Return True if a heading of >= min_heading_words appears verbatim in query."""
    h_tokens = tokenize_normalized(heading, strip_quoted=False)
    if len(h_tokens) < min_heading_words:
        return False
    q_tokens = tokenize_normalized(query, strip_quoted=False)
    if len(q_tokens) < len(h_tokens):
        return False
    n = len(h_tokens)
    h_tuple = tuple(h_tokens)
    return any(tuple(q_tokens[i : i + n]) == h_tuple for i in range(len(q_tokens) - n + 1))


def find_verbatim_body_spans(
    query: str,
    target_body: str,
    *,
    max_allowed_tokens: int = eval_config.leakage_max_verbatim_body_tokens,
) -> list[str]:
    """Return any verbatim > max_allowed_tokens spans shared by query and target_body."""
    span_len = max_allowed_tokens + 1
    q_tokens = tokenize_normalized(query, strip_quoted=False)
    t_tokens = tokenize_normalized(target_body, strip_quoted=False)
    if len(q_tokens) < span_len or len(t_tokens) < span_len:
        return []

    t_ngrams = {tuple(t_tokens[i : i + span_len]) for i in range(len(t_tokens) - span_len + 1)}
    matches: list[str] = []
    for i in range(len(q_tokens) - span_len + 1):
        gram = tuple(q_tokens[i : i + span_len])
        if gram in t_ngrams:
            matches.append(" ".join(gram))
    return matches


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("Vectors must be non-empty and have equal length")
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class LeakageCheckResult:
    """Outcome of all automated leakage gates for a single query-target pair."""

    passed: bool
    unigram_jaccard: float
    rouge1_recall: float
    verbatim_heading_hit: bool
    verbatim_body_spans: tuple[str, ...] = ()
    embedding_cosine: float | None = None
    failure_reasons: tuple[str, ...] = field(default_factory=tuple)


def check_query_leakage(
    query: str,
    target_heading: str,
    target_body: str,
    *,
    excluded_terms: Iterable[str] = (),
    is_verbatim_error_message: bool = False,
    query_embedding: Sequence[float] | None = None,
    heading_embedding: Sequence[float] | None = None,
    embed_fn: Callable[[str], Sequence[float]] | None = None,
    max_unigram_jaccard: float = eval_config.leakage_max_unigram_jaccard,
    max_rouge1_recall: float = eval_config.leakage_max_rouge1_recall,
    min_verbatim_heading_words: int = eval_config.leakage_min_verbatim_heading_words,
    max_verbatim_body_tokens: int = eval_config.leakage_max_verbatim_body_tokens,
    max_embedding_cosine: float = eval_config.leakage_max_embedding_cosine,
) -> LeakageCheckResult:
    """Run all automated leakage gates (lexical, verbatim, optional embedding cosine)."""
    reasons: list[str] = []

    jaccard = unigram_jaccard(query, target_body, excluded_terms=excluded_terms)
    r1_recall = rouge1_recall(query, target_body, excluded_terms=excluded_terms)
    if jaccard > max_unigram_jaccard:
        reasons.append(f"unigram_jaccard={jaccard:.3f} > {max_unigram_jaccard:.2f}")
    if r1_recall > max_rouge1_recall:
        reasons.append(f"rouge1_recall={r1_recall:.3f} > {max_rouge1_recall:.2f}")

    heading_hit = has_verbatim_heading(
        query,
        target_heading,
        min_heading_words=min_verbatim_heading_words,
    )
    if heading_hit:
        reasons.append(f"verbatim_heading_match({target_heading!r})")

    body_spans: list[str] = []
    if not is_verbatim_error_message:
        body_spans = find_verbatim_body_spans(
            query,
            target_body,
            max_allowed_tokens=max_verbatim_body_tokens,
        )
        if body_spans:
            reasons.append(f"verbatim_body_span({body_spans[0]!r})")

    emb_cos: float | None = None
    if query_embedding is None and embed_fn is not None:
        query_embedding = embed_fn(query)
    if heading_embedding is None and embed_fn is not None and target_heading:
        heading_embedding = embed_fn(target_heading)
    if query_embedding is not None and heading_embedding is not None:
        emb_cos = cosine_similarity(query_embedding, heading_embedding)
        if emb_cos > max_embedding_cosine:
            reasons.append(f"embedding_cosine={emb_cos:.3f} > {max_embedding_cosine:.2f}")

    return LeakageCheckResult(
        passed=len(reasons) == 0,
        unigram_jaccard=jaccard,
        rouge1_recall=r1_recall,
        verbatim_heading_hit=heading_hit,
        verbatim_body_spans=tuple(body_spans),
        embedding_cosine=emb_cos,
        failure_reasons=tuple(reasons),
    )


def check_split_isolation(records: Sequence[dict[str, Any]]) -> list[str]:
    """Verify ci_regression and heldout_calibration share zero query_ids or session_group_ids."""
    split_queries: dict[str, set[str]] = {}
    split_sessions: dict[str, set[str]] = {}
    for rec in records:
        split = str(rec.get("split") or "")
        qid = str(rec.get("query_id") or "")
        sgid = str(rec.get("session_group_id") or qid)
        if qid:
            split_queries.setdefault(split, set()).add(qid)
        if sgid:
            split_sessions.setdefault(split, set()).add(sgid)

    errors: list[str] = []
    ci_q = split_queries.get("ci_regression", set())
    ho_q = split_queries.get("heldout_calibration", set())
    if ci_q & ho_q:
        errors.append(f"Overlapping query_ids across splits: {sorted(ci_q & ho_q)[:5]}")

    ci_s = split_sessions.get("ci_regression", set())
    ho_s = split_sessions.get("heldout_calibration", set())
    if ci_s & ho_s:
        errors.append(
            f"Overlapping session_group_ids across splits: {sorted(ci_s & ho_s)[:5]}"
        )
    return errors


def check_prompt_isolation(
    query: str,
    prompt_examples: Sequence[str],
    *,
    max_unigram_jaccard: float = 0.85,
) -> list[str]:
    """Assert a query does not duplicate or near-duplicate few-shot prompt examples."""
    q_norm = " ".join(tokenize_normalized(query, strip_quoted=False))
    if not q_norm:
        return []
    hits: list[str] = []
    for idx, example in enumerate(prompt_examples):
        ex_norm = " ".join(tokenize_normalized(example, strip_quoted=False))
        if not ex_norm:
            continue
        if q_norm == ex_norm or q_norm in ex_norm:
            hits.append(f"exact_or_substring_match_prompt_example[{idx}]")
            continue
        jac = unigram_jaccard(query, example, strip_quoted=False)
        if jac > max_unigram_jaccard:
            hits.append(f"near_dup_prompt_example[{idx}]:jaccard={jac:.3f}")
    return hits

