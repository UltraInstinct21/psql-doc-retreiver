"""Cross-family LLM-as-a-judge, pairwise position-swap, Cohen's kappa calibration, and RAGAS/DeepEval adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Callable, Sequence

import httpx

from backend.evals.config import eval_config

BINARY_CRITERIA: tuple[str, ...] = (
    "pg18_version_accurate",
    "sql_semantically_correct",
    "strictly_grounded_in_context",
    "complete_coverage",
    "concise_without_fluff",
)

_ANTHROPIC_DEFAULT_URL = "https://api.anthropic.com/v1/messages"
_OPENAI_DEFAULT_URL = "https://api.openai.com/v1/chat/completions"

_RUBRIC_SYSTEM_PROMPT = """You are an expert PostgreSQL 18 evaluator judging a RAG system answer.
You must score 5 atomic binary criteria (0 or 1).
Provide a brief quote/evidence string from the answer or context BEFORE each verdict.

Criteria definitions:
1. pg18_version_accurate: 1 if accurate for PostgreSQL 18 (e.g., initdb checksums ON by default, VIRTUAL generated columns default, io_method, uuidv7(), MERGE RETURNING OLD/NEW, pg_upgrade --swap) with no stale PG15/16/17 defaults; else 0.
2. sql_semantically_correct: 1 if answer.sql is empty when not applicable or semantically valid PG18 SQL/CLI matching the question; else 0.
3. strictly_grounded_in_context: 1 if every technical claim, GUC, flag, and SQL feature in the answer is supported by RENDERED_CONTEXT (or it explicitly refuses when context is insufficient); else 0.
4. complete_coverage: 1 if the answer covers all KEY_NUGGETS (or properly refuses if EXPECTED_BEHAVIOR is refuse); else 0.
5. concise_without_fluff: 1 if concise, direct, and free of boilerplate filler; else 0.

Return strictly valid JSON with NO markdown fences matching this schema:
{
  "pg18_version_accurate": {"evidence": "...", "verdict": 0},
  "sql_semantically_correct": {"evidence": "...", "verdict": 0},
  "strictly_grounded_in_context": {"evidence": "...", "verdict": 0},
  "complete_coverage": {"evidence": "...", "verdict": 0},
  "concise_without_fluff": {"evidence": "...", "verdict": 0}
}"""

_PAIRWISE_SYSTEM_PROMPT = """You are an expert PostgreSQL 18 evaluator comparing two RAG system answers (System 1 and System 2) against the same question, RENDERED_CONTEXT, and KEY_NUGGETS.
Ignore length bias and presentation order; prefer PG18 accuracy, strict groundedness in RENDERED_CONTEXT, SQL correctness, and complete coverage of KEY_NUGGETS.
Return strictly valid JSON with NO markdown fences:
{
  "evidence": "Brief comparison citing concrete differences",
  "winner": "1" | "2" | "TIE"
}"""


def validate_cross_family_model(model: str) -> str:
    """Enforce non-Gemini judge family to prevent self-preference bias."""
    clean = (model or "").strip()
    if not clean:
        raise ValueError("Judge model must not be empty")
    if "gemini" in clean.lower():
        raise ValueError(
            f"Cross-family judge rule violated: {clean!r} is a Gemini model. "
            "Use Anthropic, OpenAI, or another non-Gemini endpoint."
        )
    return clean


def _extract_json_obj(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"No JSON object found in judge response: {text[:200]!r}")
    parsed = json.loads(m.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


@dataclass(frozen=True)
class CriterionJudgment:
    evidence: str
    verdict: int  # 0 or 1

    def to_dict(self) -> dict[str, Any]:
        return {"evidence": self.evidence, "verdict": self.verdict}


@dataclass(frozen=True)
class PointwiseJudgment:
    """Structured 5-criterion binary judgment for a single RAG answer."""

    query_id: str
    model: str
    criteria: dict[str, CriterionJudgment]
    raw_output: str | None = None
    error: str | None = None

    @property
    def pass_rate(self) -> float:
        if not self.criteria:
            return 0.0
        return sum(c.verdict for c in self.criteria.values()) / float(len(BINARY_CRITERIA))

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "model": self.model,
            "pass_rate": round(self.pass_rate, 4),
            "criteria": {k: v.to_dict() for k, v in self.criteria.items()},
            "error": self.error,
        }


@dataclass(frozen=True)
class PairwiseJudgment:
    """Position-swapped pairwise verdict between System A and System B."""

    query_id: str
    model: str
    winner: str  # "A" | "B" | "TIE"
    order_ab_winner: str  # mapped to "A" | "B" | "TIE"
    order_ba_winner: str  # mapped to "A" | "B" | "TIE"
    position_flipped: bool
    evidence_ab: str = ""
    evidence_ba: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "model": self.model,
            "winner": self.winner,
            "order_ab_winner": self.order_ab_winner,
            "order_ba_winner": self.order_ba_winner,
            "position_flipped": self.position_flipped,
            "evidence_ab": self.evidence_ab,
            "evidence_ba": self.evidence_ba,
            "error": self.error,
        }


@dataclass(frozen=True)
class JudgeEndpointConfig:
    """Resolved cross-family judge configuration from arguments + environment."""

    provider: str  # "anthropic" | "openai"
    model: str
    base_url: str
    api_key: str | None
    temperature: float = eval_config.judge_temperature
    timeout_s: float = 60.0

    @classmethod
    def from_env(
        cls,
        *,
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> JudgeEndpointConfig:
        resolved_model = validate_cross_family_model(
            model or os.getenv("EVAL_JUDGE_MODEL") or eval_config.judge_model
        )
        env_provider = (provider or os.getenv("EVAL_JUDGE_PROVIDER") or "").strip().lower()
        if not env_provider:
            if "claude" in resolved_model.lower() or os.getenv("ANTHROPIC_API_KEY"):
                env_provider = "anthropic"
            else:
                env_provider = "openai"

        if env_provider == "anthropic":
            resolved_url = (
                base_url
                or os.getenv("EVAL_JUDGE_BASE_URL")
                or os.getenv("ANTHROPIC_BASE_URL")
                or _ANTHROPIC_DEFAULT_URL
            )
            resolved_key = (
                api_key
                or os.getenv("EVAL_JUDGE_API_KEY")
                or os.getenv("ANTHROPIC_API_KEY")
            )
        elif env_provider in {"openai", "openai_compatible"}:
            env_provider = "openai"
            resolved_url = (
                base_url
                or os.getenv("EVAL_JUDGE_BASE_URL")
                or os.getenv("OPENAI_BASE_URL")
                or _OPENAI_DEFAULT_URL
            )
            resolved_key = (
                api_key
                or os.getenv("EVAL_JUDGE_API_KEY")
                or os.getenv("OPENAI_API_KEY")
            )
        else:
            raise ValueError(f"Unsupported judge provider: {env_provider!r}")

        return cls(
            provider=env_provider,
            model=resolved_model,
            base_url=resolved_url,
            api_key=resolved_key,
            temperature=eval_config.judge_temperature,
        )


def _format_answer_block(answer: dict[str, Any]) -> str:
    return (
        f"SQL: {answer.get('sql', '')}\n"
        f"EXPLANATION: {answer.get('explanation', '')}\n"
        f"OPTIMIZATION_NOTES: {answer.get('optimization_notes', '')}\n"
        f"ASSUMPTIONS: {answer.get('assumptions', '')}"
    )


def _parse_pointwise_json(raw: str) -> dict[str, CriterionJudgment]:
    data = _extract_json_obj(raw)
    criteria: dict[str, CriterionJudgment] = {}
    for key in BINARY_CRITERIA:
        entry = data.get(key)
        if not isinstance(entry, dict):
            raise ValueError(f"Missing criterion {key!r} object in judge JSON")
        evidence = str(entry.get("evidence") or "").strip()
        raw_v = entry.get("verdict")
        if isinstance(raw_v, bool):
            verdict = 1 if raw_v else 0
        elif raw_v in (0, 1, "0", "1"):
            verdict = int(raw_v)
        else:
            raise ValueError(f"Criterion {key!r} verdict must be 0 or 1, got {raw_v!r}")
        criteria[key] = CriterionJudgment(evidence=evidence, verdict=verdict)
    return criteria


class CrossFamilyJudge:
    """Cross-family LLM judge supporting Anthropic and OpenAI-compatible endpoints."""

    def __init__(
        self,
        config: JudgeEndpointConfig | None = None,
        *,
        transport_fn: Callable[[str, str], str] | None = None,
    ) -> None:
        self.config = config or JudgeEndpointConfig.from_env()
        validate_cross_family_model(self.config.model)
        self._transport_fn = transport_fn

    @property
    def is_configured(self) -> bool:
        if self._transport_fn is not None:
            return True
        # Local OpenAI-compatible endpoints (e.g., localhost vLLM/Ollama) may not require an API key.
        is_local = "localhost" in self.config.base_url or "127.0.0.1" in self.config.base_url
        return bool(self.config.api_key) or (self.config.provider == "openai" and is_local)

    async def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        if self._transport_fn is not None:
            return self._transport_fn(system_prompt, user_prompt)

        if not self.is_configured:
            raise RuntimeError(
                f"Judge API key missing for provider={self.config.provider!r} "
                f"(set EVAL_JUDGE_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY)."
            )

        async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
            if self.config.provider == "anthropic":
                headers = {
                    "x-api-key": self.config.api_key or "",
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                payload = {
                    "model": self.config.model,
                    "max_tokens": 1024,
                    "temperature": self.config.temperature,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
                resp = await client.post(self.config.base_url, headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
                content_blocks = body.get("content") or []
                return "".join(
                    str(blk.get("text") or "")
                    for blk in content_blocks
                    if isinstance(blk, dict) and blk.get("type") == "text"
                )

            headers = {"content-type": "application/json"}
            if self.config.api_key:
                headers["authorization"] = f"Bearer {self.config.api_key}"
            payload = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            resp = await client.post(self.config.base_url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
            choices = body.get("choices") or []
            if not choices:
                raise ValueError(f"Empty choices in OpenAI-compatible response: {body}")
            return str((choices[0].get("message") or {}).get("content") or "")

    async def score_pointwise(
        self,
        *,
        query_id: str,
        query: str,
        rendered_context: str,
        answer_payload: dict[str, Any],
        key_nuggets: Sequence[str] = (),
        expected_behavior: str = "answer",
    ) -> PointwiseJudgment:
        """Evaluate a single RAG output using the 5 binary criteria."""
        user_prompt = (
            f"QUERY: {query}\n"
            f"EXPECTED_BEHAVIOR: {expected_behavior}\n"
            f"KEY_NUGGETS: {json.dumps(list(key_nuggets), ensure_ascii=False)}\n\n"
            f"RENDERED_CONTEXT:\n{rendered_context}\n\n"
            f"SYSTEM_ANSWER:\n{_format_answer_block(answer_payload)}"
        )
        try:
            raw = await self._call_llm(_RUBRIC_SYSTEM_PROMPT, user_prompt)
            criteria = _parse_pointwise_json(raw)
            return PointwiseJudgment(
                query_id=query_id,
                model=self.config.model,
                criteria=criteria,
                raw_output=raw,
            )
        except Exception as exc:
            return PointwiseJudgment(
                query_id=query_id,
                model=self.config.model,
                criteria={},
                error=f"{type(exc).__name__}: {exc}",
            )

    async def compare_pairwise(
        self,
        *,
        query_id: str,
        query: str,
        rendered_context_a: str,
        answer_a: dict[str, Any],
        rendered_context_b: str,
        answer_b: dict[str, Any],
        key_nuggets: Sequence[str] = (),
    ) -> PairwiseJudgment:
        """Compare A vs B with position swapping (A,B) and (B,A); return TIE on flip."""
        def _build_pair_prompt(
            ctx1: str,
            ans1: dict[str, Any],
            ctx2: str,
            ans2: dict[str, Any],
        ) -> str:
            return (
                f"QUERY: {query}\n"
                f"KEY_NUGGETS: {json.dumps(list(key_nuggets), ensure_ascii=False)}\n\n"
                f"=== SYSTEM 1 CONTEXT ===\n{ctx1}\n"
                f"=== SYSTEM 1 ANSWER ===\n{_format_answer_block(ans1)}\n\n"
                f"=== SYSTEM 2 CONTEXT ===\n{ctx2}\n"
                f"=== SYSTEM 2 ANSWER ===\n{_format_answer_block(ans2)}"
            )

        def _parse_winner(raw: str) -> tuple[str, str]:
            obj = _extract_json_obj(raw)
            winner = str(obj.get("winner") or "TIE").strip().upper()
            if winner not in {"1", "2", "TIE"}:
                raise ValueError(f"Invalid pairwise winner {winner!r}")
            return winner, str(obj.get("evidence") or "").strip()

        try:
            raw_ab = await self._call_llm(
                _PAIRWISE_SYSTEM_PROMPT,
                _build_pair_prompt(rendered_context_a, answer_a, rendered_context_b, answer_b),
            )
            w_ab_raw, ev_ab = _parse_winner(raw_ab)
            order_ab = {"1": "A", "2": "B", "TIE": "TIE"}[w_ab_raw]

            raw_ba = await self._call_llm(
                _PAIRWISE_SYSTEM_PROMPT,
                _build_pair_prompt(rendered_context_b, answer_b, rendered_context_a, answer_a),
            )
            w_ba_raw, ev_ba = _parse_winner(raw_ba)
            # In swapped (B, A) order, "1" means B and "2" means A.
            order_ba = {"1": "B", "2": "A", "TIE": "TIE"}[w_ba_raw]

            if order_ab == order_ba:
                final = order_ab
                flipped = False
            else:
                final = "TIE"
                flipped = True

            return PairwiseJudgment(
                query_id=query_id,
                model=self.config.model,
                winner=final,
                order_ab_winner=order_ab,
                order_ba_winner=order_ba,
                position_flipped=flipped,
                evidence_ab=ev_ab,
                evidence_ba=ev_ba,
            )
        except Exception as exc:
            return PairwiseJudgment(
                query_id=query_id,
                model=self.config.model,
                winner="TIE",
                order_ab_winner="TIE",
                order_ba_winner="TIE",
                position_flipped=False,
                error=f"{type(exc).__name__}: {exc}",
            )


def cohens_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> float:
    """Compute Cohen's kappa between two aligned categorical label sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError(f"Label sequence lengths differ: {len(labels_a)} != {len(labels_b)}")
    n = len(labels_a)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty sequences")

    categories = sorted(set(labels_a) | set(labels_b), key=str)
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    p_o = agree / float(n)
    p_e = sum(
        (sum(1 for a in labels_a if a == cat) / float(n))
        * (sum(1 for b in labels_b if b == cat) / float(n))
        for cat in categories
    )
    if abs(1.0 - p_e) <= 1e-12:
        return 1.0 if abs(1.0 - p_o) <= 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def calibrate_judge_against_human(
    human_records: Sequence[dict[str, Any]],
    judge_records: Sequence[dict[str, Any] | PointwiseJudgment],
    *,
    human_pairwise: Sequence[str] | None = None,
    judge_pairwise: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute per-criterion Cohen's kappa against calibration_human_100.jsonl annotations."""
    judge_by_qid: dict[str, dict[str, int]] = {}
    for jr in judge_records:
        if isinstance(jr, PointwiseJudgment):
            if jr.criteria:
                judge_by_qid[jr.query_id] = {k: v.verdict for k, v in jr.criteria.items()}
        else:
            qid = str(jr.get("query_id") or "")
            crit = jr.get("criteria") or jr.get("judge_labels") or {}
            parsed_crit: dict[str, int] = {}
            for k in BINARY_CRITERIA:
                if k in crit:
                    val = crit[k]
                    parsed_crit[k] = int(val["verdict"]) if isinstance(val, dict) else int(val)
            if qid and parsed_crit:
                judge_by_qid[qid] = parsed_crit

    per_criterion_kappa: dict[str, float | None] = {}
    aligned_count = 0
    for crit_name in BINARY_CRITERIA:
        h_vals: list[int] = []
        j_vals: list[int] = []
        for hr in human_records:
            qid = str(hr.get("query_id") or "")
            h_labels = hr.get("human_labels") or hr.get("criteria") or hr.get("rubric") or {}
            if qid not in judge_by_qid or crit_name not in h_labels or crit_name not in judge_by_qid[qid]:
                continue
            raw_h = h_labels[crit_name]
            if raw_h is None:
                continue
            h_verdict = int(raw_h["verdict"]) if isinstance(raw_h, dict) else int(raw_h)
            h_vals.append(h_verdict)
            j_vals.append(int(judge_by_qid[qid][crit_name]))
        aligned_count = max(aligned_count, len(h_vals))
        per_criterion_kappa[crit_name] = cohens_kappa(h_vals, j_vals) if h_vals else None

    valid_kappas = [v for v in per_criterion_kappa.values() if v is not None]
    macro_kappa = (sum(valid_kappas) / float(len(valid_kappas))) if valid_kappas else None
    min_kappa = min(valid_kappas) if valid_kappas else None

    pairwise_kappa: float | None = None
    if human_pairwise is not None and judge_pairwise is not None and len(human_pairwise) > 0:
        pairwise_kappa = cohens_kappa(human_pairwise, judge_pairwise)

    gate_passed = (
        macro_kappa is not None
        and min_kappa is not None
        and macro_kappa >= eval_config.judge_min_macro_kappa
        and min_kappa >= eval_config.judge_min_criterion_kappa
        and (pairwise_kappa is None or pairwise_kappa >= eval_config.judge_min_macro_kappa)
    )

    return {
        "aligned_items": aligned_count,
        "per_criterion_kappa": per_criterion_kappa,
        "macro_kappa": macro_kappa,
        "min_kappa": min_kappa,
        "pairwise_kappa": pairwise_kappa,
        "thresholds": {
            "min_macro_kappa": eval_config.judge_min_macro_kappa,
            "min_criterion_kappa": eval_config.judge_min_criterion_kappa,
        },
        "gate_passed": gate_passed,
    }


def run_optional_ragas_deepeval(
    samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Optional adapter for RAGAS / DeepEval metrics; always passes eval_trace.rendered_context.

    Each sample dict should include:
        query, rendered_context, answer_text, reference_answer_text.
    """
    try:
        import ragas  # type: ignore  # noqa: F401
        ragas_available = True
    except Exception:
        ragas_available = False

    try:
        import deepeval  # type: ignore  # noqa: F401
        deepeval_available = True
    except Exception:
        deepeval_available = False

    prepared_rows: list[dict[str, Any]] = []
    for item in samples:
        # Mandatory rule (eval_plan.md §1.2 & §4.5B): pass exact rendered_context, never raw untruncated chunks.
        rendered_ctx = str(item.get("rendered_context") or "")
        prepared_rows.append(
            {
                "query_id": item.get("query_id", ""),
                "user_input": str(item.get("query") or ""),
                "retrieved_contexts": [rendered_ctx] if rendered_ctx else [],
                "response": str(item.get("answer_text") or ""),
                "reference": str(item.get("reference_answer_text") or ""),
            }
        )

    if not ragas_available and not deepeval_available:
        return {
            "ragas_available": False,
            "deepeval_available": False,
            "metrics_requested": ["Faithfulness", "ContextRecall", "FactualCorrectness", "NoiseSensitivity"],
            "context_source": "eval_trace.rendered_context",
            "prepared_samples": len(prepared_rows),
            "scores": {},
            "note": "Optional ragas/deepeval packages not installed; deterministic + cross-family judge metrics used.",
        }

    scores: dict[str, Any] = {}
    errors: list[str] = []
    if ragas_available and prepared_rows:
        try:
            from ragas import EvaluationDataset, SingleTurnSample, evaluate as ragas_evaluate  # type: ignore
            from ragas.metrics import ContextRecall, FactualCorrectness, Faithfulness, NoiseSensitivity  # type: ignore

            ragas_samples = [
                SingleTurnSample(
                    user_input=r["user_input"],
                    retrieved_contexts=r["retrieved_contexts"],
                    response=r["response"],
                    reference=r["reference"],
                )
                for r in prepared_rows
            ]
            ds = EvaluationDataset(samples=ragas_samples)
            res = ragas_evaluate(
                dataset=ds,
                metrics=[Faithfulness(), ContextRecall(), FactualCorrectness(), NoiseSensitivity()],
            )
            scores["ragas"] = res.to_pandas().mean(numeric_only=True).to_dict()
        except Exception as exc:
            errors.append(f"ragas: {type(exc).__name__}: {exc}")

    return {
        "ragas_available": ragas_available,
        "deepeval_available": deepeval_available,
        "metrics_requested": ["Faithfulness", "ContextRecall", "FactualCorrectness", "NoiseSensitivity"],
        "context_source": "eval_trace.rendered_context",
        "prepared_samples": len(prepared_rows),
        "scores": scores,
        "errors": errors,
    }
