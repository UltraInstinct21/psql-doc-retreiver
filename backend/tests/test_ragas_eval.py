"""Regression coverage for saved-trace Ragas scoring."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from backend.evals.runners.run_e2e_eval import evaluate_e2e_traces


class RagasReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_scores_exact_context_and_reports_partial_failures(self):
        records = [
            {"query_id": qid, "query": "Follow-up?", "resolved_query": "Resolved question",
             "reference_answer": {"explanation": "Reference answer"}}
            for qid in ("a", "b")
        ]
        traces = [
            {"query_id": qid, "answer": {"explanation": "Generated answer"},
             "chunks": [{"content": "Full untruncated chunk"}],
             "eval_trace": {"rendered_context": "  Context shown to generator\n"}}
            for qid in ("b", "a")
        ]
        faithfulness = AsyncMock()
        faithfulness.ascore.side_effect = [SimpleNamespace(value=0.8), SimpleNamespace(value=float("nan"))]
        correctness = AsyncMock()
        correctness.ascore.return_value = SimpleNamespace(value=1.0)
        report = await evaluate_e2e_traces(
            records, traces, metrics={"faithfulness": faithfulness, "factual_correctness": correctness},
            manifest_by_chunk_id={}, manifest_by_source={}, use_pg_fallback=False,
        )
        faithfulness.ascore.assert_awaited_with(
            user_input="Resolved question", response="Generated answer",
            retrieved_contexts=["  Context shown to generator\n"],
        )
        correctness.ascore.assert_awaited_with(response="Generated answer", reference="Reference answer")
        ragas = report["ragas"]
        self.assertEqual(ragas["status"], "incomplete")
        self.assertEqual(ragas["scored_counts"], {"faithfulness": 1, "factual_correctness": 2})
        self.assertEqual(ragas["per_query"]["b"], {"faithfulness": None, "factual_correctness": 1.0})
        self.assertIn("faithfulness", ragas["errors"]["b"])
        self.assertEqual(ragas["means"]["faithfulness"], 0.8)
        self.assertFalse(report["gate2"]["passed"])

    async def test_partial_replay_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "Missing E2E trace for absent"):
            await evaluate_e2e_traces(
                [{"query_id": "absent"}], [], manifest_by_chunk_id={}, manifest_by_source={},
            )
