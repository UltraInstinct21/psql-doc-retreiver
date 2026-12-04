"""Unit tests for backend/evals/{matching,retrieval_metrics,stats,leakage_check}.py."""

from __future__ import annotations

import math
import unittest

from scipy import stats as scipy_stats

from backend.evals.leakage_check import (
    check_prompt_isolation,
    check_query_leakage,
    check_split_isolation,
    find_verbatim_body_spans,
    has_verbatim_heading,
    rouge1_recall,
    unigram_jaccard,
)
from backend.evals.matching import (
    CandidateRef,
    RelevantGroup,
    evaluate_ranked_matches,
    is_section_child,
    parse_canonical_section_id,
)
from backend.evals.retrieval_metrics import (
    aggregate_retrieval_metrics,
    average_precision_at_k,
    evaluate_query_retrieval,
    hard_negative_suppression_rate,
    hit_rate_at_k,
    kendall_tau,
    ndcg_at_k,
    overlap_at_k,
    precision_at_k,
    recall_at_k,
    recall_retention,
    reciprocal_rank_at_k,
)
from backend.evals.stats import (
    benjamini_hochberg,
    fisher_paired_randomization_test,
    mcnemar_from_counts,
    mcnemar_test,
    paired_bootstrap_ci,
)


class TestMatching(unittest.TestCase):
    def test_canonical_pg18_section_parser_and_artifact_rejection(self) -> None:
        self.assertEqual(parse_canonical_section_id("11.8. Partial Indexes"), "11.8")
        self.assertEqual(parse_canonical_section_id("Chapter 13. Concurrency Control"), "ch:13")
        self.assertEqual(parse_canonical_section_id("Appendix E. Release Notes"), "app:E")
        self.assertEqual(parse_canonical_section_id("E.1.3.1. Overview"), "E.1.3.1")
        self.assertEqual(
            parse_canonical_section_id(
                "Description",
                toc_path="Part VI. Reference > SQL Commands > CREATE INDEX > Description",
            ),
            "ref:CREATE_INDEX#Description",
        )
        self.assertEqual(
            parse_canonical_section_id(
                "Options",
                toc_path="Part VI. Reference > PostgreSQL Client Applications > initdb > Options",
            ),
            "ref:initdb#Options",
        )
        self.assertEqual(
            parse_canonical_section_id(
                "CONNECT",
                toc_path="Chapter 34. ECPG > 34.14. Embedded SQL Commands > CONNECT",
            ),
            "ecpg:CONNECT",
        )
        self.assertEqual(
            parse_canonical_section_id(
                "oid2name",
                toc_path="Appendix G. Additional Supplied Programs > G.1. Client Applications > oid2name",
            ),
            "ref:oid2name",
        )

        # Reject chunks_final/ numeric artifacts even if toc_path is provided
        for artifact in (
            "1. The name of the table",
            "192.168.1.1",
            "192.168.1.*",
            "1992",
            "18.0",
            "10.0.0.1 Testing",
        ):
            self.assertIsNone(
                parse_canonical_section_id(artifact, toc_path="Part VI. Reference > SQL Commands > CREATE INDEX"),
                msg=f"Expected None for artifact={artifact!r}",
            )

    def test_is_section_child_hierarchy(self) -> None:
        self.assertTrue(is_section_child("11.8", "ch:11"))
        self.assertTrue(is_section_child("11.8.1", "11.8"))
        self.assertTrue(is_section_child("E.1.3", "app:E"))
        self.assertTrue(is_section_child("ref:CREATE_INDEX#Description", "ref:CREATE_INDEX"))
        self.assertFalse(is_section_child("11.8", "11.8"))
        self.assertFalse(is_section_child("12.1", "ch:11"))

    def test_fixed_rank_dedup_and_mega_chunk_exclusion(self) -> None:
        groups = [
            RelevantGroup(
                group_id="g1",
                grade=3,
                chunk_ids=("11.8#canon",),
                canonical_sections=("11.8",),
            ),
            RelevantGroup(
                group_id="g2",
                grade=2,
                chunk_ids=("19.4#io",),
                canonical_sections=("19.4",),
            ),
        ]
        ranked = [
            CandidateRef(chunk_id="11.8.1#child", canonical_section_id="11.8.1"),  # rank 1: child of g1 -> min(3,2)=2
            CandidateRef(chunk_id="11.8#canon", canonical_section_id="11.8"),      # rank 2: dup g1 -> raw=3, dedup=0
            CandidateRef(chunk_id="mega#sql", canonical_section_id="ch:11", is_mega_chunk=True),  # rank 3: mega excluded!
            CandidateRef(chunk_id="19.4#io", canonical_section_id="19.4"),         # rank 4: exact g2 -> raw=2, dedup=2
        ]
        matches = evaluate_ranked_matches(ranked, groups)
        self.assertEqual([m.rank for m in matches], [1, 2, 3, 4])

        self.assertEqual(matches[0].matched_group_id, "g1")
        self.assertEqual(matches[0].match_type, "child")
        self.assertEqual(matches[0].raw_rel, 2)
        self.assertEqual(matches[0].dedup_rel, 2)

        self.assertEqual(matches[1].matched_group_id, "g1")
        self.assertEqual(matches[1].match_type, "exact")
        self.assertEqual(matches[1].raw_rel, 3)
        self.assertEqual(matches[1].dedup_rel, 0)

        # Mega chunk must NOT receive parent promotion credit for ch:11 -> 11.8
        self.assertEqual(matches[2].match_type, "none")
        self.assertEqual(matches[2].dedup_rel, 0)

        self.assertEqual(matches[3].matched_group_id, "g2")
        self.assertEqual(matches[3].dedup_rel, 2)

        # exact_chunk_only=True suppresses canonical_section / child matching
        strict_group = [
            RelevantGroup(
                group_id="g_strict",
                grade=3,
                chunk_ids=("11.8#canon",),
                canonical_sections=("11.8",),
                exact_chunk_only=True,
            )
        ]
        strict_matches = evaluate_ranked_matches(
            [CandidateRef(chunk_id="11.8.1#child", canonical_section_id="11.8.1")],
            strict_group,
        )
        self.assertEqual(strict_matches[0].match_type, "none")


class TestRetrievalMetrics(unittest.TestCase):
    def test_child_before_canonical_ndcg_and_fixed_rank_dedup_metrics(self) -> None:
        groups = [
            RelevantGroup(
                group_id="g1",
                grade=3,
                chunk_ids=("11.8#canon",),
                canonical_sections=("11.8",),
            )
        ]
        # Rank 1: child (dedup_rel=2, gain=3); Rank 2: canonical (raw_rel=3, dedup_rel=0)
        ranked = [
            CandidateRef(chunk_id="11.8.1#child", canonical_section_id="11.8.1"),
            CandidateRef(chunk_id="11.8#canon", canonical_section_id="11.8"),
        ]
        matches = evaluate_ranked_matches(ranked, groups)

        # Strict P@2 penalizes duplicate group hit (1/2 = 0.5); lenient_p counts both (2/2 = 1.0)
        self.assertAlmostEqual(precision_at_k(matches, 2, mode="strict_penalize_dup"), 0.5)
        self.assertAlmostEqual(precision_at_k(matches, 2, mode="lenient_p"), 1.0)
        # Recall@2 never exceeds 1.0
        self.assertAlmostEqual(recall_at_k(matches, 1, 2) or 0.0, 1.0)
        self.assertAlmostEqual(hit_rate_at_k(matches, 1, 2) or 0.0, 1.0)
        self.assertAlmostEqual(reciprocal_rank_at_k(matches, 1, 2) or 0.0, 1.0)
        self.assertAlmostEqual(average_precision_at_k(matches, 1, 2) or 0.0, 1.0)
        # Child at rank 1 gets gain 2^2-1=3; IDCG@2 gets 2^3-1=7 -> NDCG@2 = 3/7
        self.assertAlmostEqual(ndcg_at_k(matches, groups, 2) or 0.0, 3.0 / 7.0)

    def test_ap_bounded_when_num_relevant_exceeds_k(self) -> None:
        groups = [RelevantGroup(group_id=f"g{i}", grade=3, chunk_ids=(f"c{i}",)) for i in range(1, 5)]
        ranked = [CandidateRef(chunk_id="c1"), CandidateRef(chunk_id="c2")]
        matches = evaluate_ranked_matches(ranked, groups)
        # |R_q|=4, k=2 -> normalized by min(4,2)=2 -> AP@2 = 1.0
        self.assertAlmostEqual(average_precision_at_k(matches, 4, 2) or 0.0, 1.0)
        self.assertAlmostEqual(recall_retention(0.5, 0.8) or 0.0, 0.625)
        self.assertIsNone(recall_retention(0.5, 0.0))

    def test_stratum_6_refuse_vs_clarify_pg18_change_and_hard_neg_suppression(self) -> None:
        # Stratum 6 "refuse" (|R_q| = 0): excluded from Q_ans
        refuse_res = evaluate_query_retrieval(
            query_id="pg18-ood-001",
            ranked_candidates=["c_random"],
            relevant_groups=[],
            cutoffs=(1, 5),
        )
        self.assertFalse(refuse_res.in_q_ans)
        self.assertEqual(refuse_res.metrics, {})

        # Stratum 6 "clarify_pg18_change" (|R_q| > 0): included in Q_ans + hard_neg suppression
        clarify_groups = [
            RelevantGroup(group_id="g_initdb", grade=3, chunk_ids=("initdb#1",)),
        ]
        # Pool has 3 hard negatives:
        # - hn1 at rank 2 (above TP? Wait: TP is at rank 1, hn1 at rank 2 -> below max_tp_rank?
        #   Wait: max_tp_rank=1, so hn1 rank 2 > 1 -> suppressed!
        #   Let's put hn_bad at rank 1 (NOT suppressed), TP at rank 2, hn_good1 at rank 3 (> max_tp_rank=2 -> suppressed),
        #   and hn_good2 at rank 6 (> top_k=5 -> suppressed) -> 2/3 suppressed!)
        ranked = ["hn_bad", "initdb#1", "hn_good1", "other1", "other2", "hn_good2"]
        clarify_res = evaluate_query_retrieval(
            query_id="pg18-trap-004",
            ranked_candidates=ranked,
            relevant_groups=clarify_groups,
            cutoffs=(1, 5, 20),
            hard_negative_chunk_ids=("hn_bad", "hn_good1", "hn_good2"),
            pool_chunk_ids=ranked,
        )
        self.assertTrue(clarify_res.in_q_ans)
        self.assertAlmostEqual(clarify_res.metrics["MRR@5"], 0.5)
        self.assertAlmostEqual(clarify_res.metrics["HardNegSuppression@5"], 2.0 / 3.0)

        # Direct hard_negative_suppression_rate check when no hard negatives present in pool -> None
        self.assertIsNone(
            hard_negative_suppression_rate(["initdb#1"], ["hn_absent"], clarify_groups, top_k=5)
        )

        agg = aggregate_retrieval_metrics([refuse_res, clarify_res])
        self.assertEqual(agg["total_queries"], 2)
        self.assertEqual(agg["q_ans_count"], 1)
        self.assertEqual(agg["excluded_count"], 1)
        self.assertAlmostEqual(agg["means"]["MRR@5"], 0.5)

    def test_kendall_tau_and_overlap(self) -> None:
        self.assertAlmostEqual(kendall_tau(["a", "b", "c"], ["a", "b", "c"]) or 0.0, 1.0)
        self.assertIsNone(kendall_tau(["a", "b"], ["a", "a"]))
        self.assertAlmostEqual(overlap_at_k(["a", "b", "c"], ["b", "d", "a"], 2), 1.0 / 3.0)


class TestStats(unittest.TestCase):
    def test_cluster_bootstrap_ci(self) -> None:
        scores_a = [0.9, 0.85, 0.8, 0.75, 0.95, 0.88]
        scores_b = [0.7, 0.65, 0.7, 0.60, 0.80, 0.72]
        # 2 multi-turn sessions (s1 has 2 turns, s2 has 2 turns) + 2 singletons -> 4 clusters
        sessions = ["s1", "s1", "s2", "s2", "q3", "q4"]

        res1 = paired_bootstrap_ci(
            scores_a,
            scores_b,
            session_group_ids=sessions,
            n_resamples=1000,
            seed=42,
        )
        res2 = paired_bootstrap_ci(
            scores_a,
            scores_b,
            session_group_ids=sessions,
            n_resamples=1000,
            seed=42,
        )
        self.assertEqual(res1.n_items, 6)
        self.assertEqual(res1.n_clusters, 4)
        self.assertEqual(res1.ci_delta, res2.ci_delta)
        self.assertGreater(res1.mean_delta or 0.0, 0.0)
        self.assertGreater((res1.ci_delta or (0.0, 0.0))[0], 0.0)

    def test_fisher_paired_randomization_exact_and_cluster_mc(self) -> None:
        # 5 clusters -> 2^5 = 32 exact sign flips, all positive diffs -> exact two-sided p = 2/32 = 0.0625
        a = [0.9, 0.8, 0.7, 0.85, 0.95, 0.6]
        b = [0.7, 0.6, 0.5, 0.65, 0.75, 0.4]
        sessions = ["s1", "s1", "s2", "s3", "s4", "s5"]
        exact_res = fisher_paired_randomization_test(
            a, b, session_group_ids=sessions, n_resamples=1000, seed=42
        )
        self.assertTrue(exact_res.exact)
        self.assertEqual(exact_res.n_clusters, 5)
        self.assertEqual(exact_res.n_resamples, 32)
        self.assertAlmostEqual(exact_res.p_value, 2.0 / 32.0)

        # Monte Carlo path when 2^G > n_resamples
        many_a = [0.8 + 0.01 * (i % 5) for i in range(25)]
        many_b = [0.6 + 0.01 * (i % 5) for i in range(25)]
        mc_res = fisher_paired_randomization_test(many_a, many_b, n_resamples=500, seed=42)
        self.assertFalse(mc_res.exact)
        self.assertLess(mc_res.p_value, 0.01)

        # Identical arrays -> p=1.0
        tie_res = fisher_paired_randomization_test(a, a)
        self.assertEqual(tie_res.p_value, 1.0)

    def test_mcnemar_exact_and_edwards_chi2(self) -> None:
        # b+c = 12 < 25 -> exact binomial
        res_exact = mcnemar_from_counts(10, 2, n_items=30)
        self.assertEqual(res_exact.method, "exact_binomial")
        self.assertIsNone(res_exact.statistic)
        expected_p = float(scipy_stats.binomtest(2, n=12, p=0.5, alternative="two-sided").pvalue)
        self.assertAlmostEqual(res_exact.p_value, expected_p)

        # b+c = 30 >= 25 -> Edwards continuity-corrected chi2
        res_chi2 = mcnemar_from_counts(24, 6, n_items=50)
        self.assertEqual(res_chi2.method, "edwards_chi2")
        expected_stat = ((abs(24 - 6) - 1.0) ** 2) / 30.0
        self.assertAlmostEqual(res_chi2.statistic or 0.0, expected_stat)
        self.assertAlmostEqual(res_chi2.p_value, float(scipy_stats.chi2.sf(expected_stat, df=1)))

        # Binary sequence helper
        outcomes_a = [1, 1, 1, 0, 1, 1]
        outcomes_b = [1, 0, 0, 1, 0, 0]  # b=4 (A=1,B=0), c=1 (A=0,B=1)
        seq_res = mcnemar_test(outcomes_a, outcomes_b)
        self.assertEqual(seq_res.b, 4)
        self.assertEqual(seq_res.c, 1)
        self.assertEqual(seq_res.n_items, 6)

        # Zero discordant
        zero_res = mcnemar_from_counts(0, 0, n_items=10)
        self.assertEqual(zero_res.p_value, 1.0)

    def test_benjamini_hochberg_matches_scipy(self) -> None:
        pvals = [0.004, 0.04, 0.03, 0.50, 0.001]
        res = benjamini_hochberg(pvals, q=0.05)
        scipy_adj = scipy_stats.false_discovery_control(pvals, method="bh")
        for got, exp in zip(res.adjusted_p_values, scipy_adj):
            self.assertAlmostEqual(got, float(exp), places=10)
        self.assertEqual(res.rejected, (True, True, True, False, True))


class TestLeakageCheck(unittest.TestCase):
    def test_lexical_verbatim_and_cosine_gates(self) -> None:
        target_heading = "Asynchronous I/O Resource Consumption"
        target_body = (
            "PostgreSQL 18 introduces asynchronous I/O controlled by `io_method`. "
            "Supported values include worker, sync, and io_uring when built with liburing support."
        )

        clean_query = "How do I pick between worker and io_uring in PG18?"
        clean_res = check_query_leakage(
            clean_query,
            target_heading,
            target_body,
            excluded_terms=("io_method", "io_uring", "worker"),
            embed_fn=lambda s: [1.0, 0.0] if "pick" in s else [0.0, 1.0],
        )
        self.assertTrue(clean_res.passed)
        self.assertLessEqual(clean_res.unigram_jaccard, 0.40)
        self.assertLessEqual(clean_res.rouge1_recall, 0.40)
        self.assertFalse(clean_res.verbatim_heading_hit)
        self.assertEqual(clean_res.verbatim_body_spans, ())
        self.assertAlmostEqual(clean_res.embedding_cosine or 0.0, 0.0)

        # Verbatim heading (>= 4 words) + > 5 token body span + high cosine
        leaky_query = (
            "Explain Asynchronous I/O Resource Consumption where "
            "supported values include worker sync and io_uring when built"
        )
        leaky_res = check_query_leakage(
            leaky_query,
            target_heading,
            target_body,
            query_embedding=[1.0, 0.0],
            heading_embedding=[0.99, 0.01],
        )
        self.assertFalse(leaky_res.passed)
        self.assertTrue(leaky_res.verbatim_heading_hit)
        self.assertGreater(len(leaky_res.verbatim_body_spans), 0)
        self.assertGreater(leaky_res.embedding_cosine or 0.0, 0.88)

        # is_verbatim_error_message=True waives body span check
        err_res = check_query_leakage(
            "Why does supported values include worker sync and io_uring when built happen?",
            "Short",
            target_body,
            is_verbatim_error_message=True,
        )
        self.assertEqual(err_res.verbatim_body_spans, ())

    def test_split_and_prompt_isolation(self) -> None:
        bad_records = [
            {"query_id": "q1", "session_group_id": "sg1", "split": "ci_regression"},
            {"query_id": "q1", "session_group_id": "sg2", "split": "heldout_calibration"},
            {"query_id": "q2", "session_group_id": "sg1", "split": "heldout_calibration"},
        ]
        errors = check_split_isolation(bad_records)
        self.assertEqual(len(errors), 2)

        ok_records = [
            {"query_id": "q1", "session_group_id": "sg1", "split": "ci_regression"},
            {"query_id": "q2", "session_group_id": "sg2", "split": "heldout_calibration"},
        ]
        self.assertEqual(check_split_isolation(ok_records), [])

        prompt_hits = check_prompt_isolation(
            "code to see all entries in customers table",
            ["code to see all entries in customers table", "another example"],
        )
        self.assertEqual(len(prompt_hits), 1)
        self.assertEqual(
            check_prompt_isolation("What is io_method in PG18?", ["code to see all entries in customers table"]),
            [],
        )

    def test_token_helpers_directly(self) -> None:
        self.assertLess(unigram_jaccard("Check `io_method`", "Setting `io_method` controls AIO"), 0.5)
        self.assertAlmostEqual(rouge1_recall("alpha beta", "alpha beta gamma delta"), 0.5)
        self.assertTrue(has_verbatim_heading("Explain Partial Indexes Overview Here", "Partial Indexes Overview Here"))
        self.assertFalse(has_verbatim_heading("Explain Partial Indexes", "Partial Indexes"))  # < 4 words
        self.assertEqual(
            find_verbatim_body_spans("one two three four five six seven", "zero one two three four five six eight"),
            ["one two three four five six"],
        )


if __name__ == "__main__":
    unittest.main()
