"""Statistical testing: paired cluster bootstrap CIs, Fisher randomization, McNemar, BH-FDR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats as scipy_stats

from backend.evals.config import eval_config


@dataclass(frozen=True)
class BootstrapCIResult:
    """95% paired (or single-system) bootstrap confidence interval summary."""

    n_items: int
    n_clusters: int
    n_resamples: int
    seed: int
    alpha: float
    mean_a: float
    ci_a: tuple[float, float]
    mean_b: float | None = None
    ci_b: tuple[float, float] | None = None
    mean_delta: float | None = None
    ci_delta: tuple[float, float] | None = None


@dataclass(frozen=True)
class RandomizationTestResult:
    """Fisher paired randomization (sign-flip) test result."""

    n_items: int
    n_clusters: int
    n_resamples: int
    exact: bool
    observed_delta: float
    p_value: float


@dataclass(frozen=True)
class McNemarResult:
    """McNemar paired binary test result."""

    n_items: int
    b: int  # A=1, B=0
    c: int  # A=0, B=1
    discordant: int
    method: str  # "exact_binomial" | "edwards_chi2"
    statistic: float | None
    p_value: float


@dataclass(frozen=True)
class BHFDRResult:
    """Benjamini-Hochberg FDR multiple-testing adjustment result."""

    q: float
    p_values: tuple[float, ...]
    adjusted_p_values: tuple[float, ...]
    rejected: tuple[bool, ...]


def _build_clusters(
    values: np.ndarray,
    session_group_ids: Sequence[str] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate query values into ``(cluster_sums, cluster_sizes)``."""
    n = len(values)
    if session_group_ids is None:
        return values.astype(np.float64), np.ones(n, dtype=np.float64)

    if len(session_group_ids) != n:
        raise ValueError(
            f"session_group_ids length ({len(session_group_ids)}) != values length ({n})"
        )

    cluster_map: dict[str, list[int]] = {}
    for idx, gid in enumerate(session_group_ids):
        cluster_map.setdefault(str(gid), []).append(idx)

    sums = np.empty(len(cluster_map), dtype=np.float64)
    sizes = np.empty(len(cluster_map), dtype=np.float64)
    for c_idx, idxs in enumerate(cluster_map.values()):
        sums[c_idx] = float(np.sum(values[idxs]))
        sizes[c_idx] = float(len(idxs))
    return sums, sizes


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float] | None = None,
    *,
    session_group_ids: Sequence[str] | None = None,
    n_resamples: int = eval_config.bootstrap_resamples,
    seed: int = eval_config.bootstrap_seed,
    alpha: float = eval_config.ci_alpha,
) -> BootstrapCIResult:
    """Compute paired bootstrap confidence intervals with optional session clustering.

    When ``scores_b`` is provided, computes CIs for ``A``, ``B``, and ``A - B``
    using identical cluster resamples so pairing is preserved.
    """
    arr_a = np.asarray(scores_a, dtype=np.float64)
    if arr_a.ndim != 1 or len(arr_a) == 0:
        raise ValueError("scores_a must be a non-empty 1D sequence")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be > 0")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")

    sums_a, sizes = _build_clusters(arr_a, session_group_ids)
    n_clusters = len(sums_a)
    rng = np.random.default_rng(seed)

    sample_idx = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    denom = np.sum(sizes[sample_idx], axis=1)
    boot_a = np.sum(sums_a[sample_idx], axis=1) / denom

    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_a = (float(np.percentile(boot_a, low_pct)), float(np.percentile(boot_a, high_pct)))
    mean_a = float(np.mean(arr_a))

    if scores_b is None:
        return BootstrapCIResult(
            n_items=len(arr_a),
            n_clusters=n_clusters,
            n_resamples=n_resamples,
            seed=seed,
            alpha=alpha,
            mean_a=mean_a,
            ci_a=ci_a,
        )

    arr_b = np.asarray(scores_b, dtype=np.float64)
    if arr_b.shape != arr_a.shape:
        raise ValueError(f"scores_b shape {arr_b.shape} != scores_a shape {arr_a.shape}")

    sums_b, _ = _build_clusters(arr_b, session_group_ids)
    boot_b = np.sum(sums_b[sample_idx], axis=1) / denom
    boot_delta = boot_a - boot_b

    return BootstrapCIResult(
        n_items=len(arr_a),
        n_clusters=n_clusters,
        n_resamples=n_resamples,
        seed=seed,
        alpha=alpha,
        mean_a=mean_a,
        ci_a=ci_a,
        mean_b=float(np.mean(arr_b)),
        ci_b=(float(np.percentile(boot_b, low_pct)), float(np.percentile(boot_b, high_pct))),
        mean_delta=float(np.mean(arr_a - arr_b)),
        ci_delta=(
            float(np.percentile(boot_delta, low_pct)),
            float(np.percentile(boot_delta, high_pct)),
        ),
    )


def fisher_paired_randomization_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    session_group_ids: Sequence[str] | None = None,
    n_resamples: int = eval_config.randomization_resamples,
    seed: int = eval_config.bootstrap_seed,
) -> RandomizationTestResult:
    """Two-sided Fisher paired randomization test with cluster-level sign flips.

    Flips signs at the ``session_group_id`` cluster level so intra-session turns
    remain paired. Uses exact enumeration when ``2**n_clusters <= n_resamples``
    and Monte Carlo sign flips otherwise.
    """
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    if arr_a.ndim != 1 or len(arr_a) == 0:
        raise ValueError("scores_a must be a non-empty 1D sequence")
    if arr_b.shape != arr_a.shape:
        raise ValueError(f"scores_b shape {arr_b.shape} != scores_a shape {arr_a.shape}")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be > 0")

    diffs = arr_a - arr_b
    cluster_sums, cluster_sizes = _build_clusters(diffs, session_group_ids)
    n_clusters = len(cluster_sums)
    total_items = float(np.sum(cluster_sizes))
    obs_sum = float(np.sum(cluster_sums))
    obs_delta = obs_sum / total_items
    abs_obs = abs(obs_sum)

    if abs_obs <= 1e-15:
        return RandomizationTestResult(
            n_items=len(arr_a),
            n_clusters=n_clusters,
            n_resamples=n_resamples,
            exact=True,
            observed_delta=0.0,
            p_value=1.0,
        )

    # Exact test when cluster count is small enough (2^G <= n_resamples)
    if n_clusters <= 20 and (1 << n_clusters) <= n_resamples:
        total_perms = 1 << n_clusters
        ints = np.arange(total_perms, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n_clusters, dtype=np.uint32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_sums = signs @ cluster_sums
        extreme = int(np.sum(np.abs(perm_sums) >= abs_obs - 1e-12))
        return RandomizationTestResult(
            n_items=len(arr_a),
            n_clusters=n_clusters,
            n_resamples=total_perms,
            exact=True,
            observed_delta=obs_delta,
            p_value=extreme / float(total_perms),
        )

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, n_clusters))
    perm_sums = signs @ cluster_sums
    extreme = int(np.sum(np.abs(perm_sums) >= abs_obs - 1e-12))
    p_value = (extreme + 1.0) / float(n_resamples + 1.0)
    return RandomizationTestResult(
        n_items=len(arr_a),
        n_clusters=n_clusters,
        n_resamples=n_resamples,
        exact=False,
        observed_delta=obs_delta,
        p_value=p_value,
    )


def mcnemar_from_counts(b: int, c: int, *, n_items: int | None = None) -> McNemarResult:
    """Compute McNemar's test directly from discordant pair counts (b, c).

    Uses exact two-sided binomial test when ``b + c < 25`` and Edwards
    continuity-corrected chi-squared test otherwise.
    """
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b}, c={c}")

    discordant = b + c
    total = n_items if n_items is not None else discordant
    if discordant == 0:
        return McNemarResult(
            n_items=total,
            b=b,
            c=c,
            discordant=0,
            method="exact_binomial",
            statistic=0.0,
            p_value=1.0,
        )

    if discordant < eval_config.mcnemar_exact_threshold:
        res = scipy_stats.binomtest(
            min(b, c),
            n=discordant,
            p=0.5,
            alternative="two-sided",
        )
        return McNemarResult(
            n_items=total,
            b=b,
            c=c,
            discordant=discordant,
            method="exact_binomial",
            statistic=None,
            p_value=float(res.pvalue),
        )

    chi2_stat = ((abs(b - c) - 1.0) ** 2) / float(discordant)
    p_val = float(scipy_stats.chi2.sf(chi2_stat, df=1))
    return McNemarResult(
        n_items=total,
        b=b,
        c=c,
        discordant=discordant,
        method="edwards_chi2",
        statistic=float(chi2_stat),
        p_value=p_val,
    )


def mcnemar_test(
    outcomes_a: Sequence[bool | int],
    outcomes_b: Sequence[bool | int],
) -> McNemarResult:
    """Run McNemar's paired test on binary outcomes (A vs B)."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(
            f"outcomes_a ({len(outcomes_a)}) != outcomes_b ({len(outcomes_b)})"
        )
    if not outcomes_a:
        raise ValueError("outcomes_a must be non-empty")

    b = 0
    c = 0
    for a, bb in zip(outcomes_a, outcomes_b):
        va = bool(a)
        vb = bool(bb)
        if va and not vb:
            b += 1
        elif vb and not va:
            c += 1
    return mcnemar_from_counts(b, c, n_items=len(outcomes_a))


def benjamini_hochberg(
    p_values: Sequence[float],
    *,
    q: float = eval_config.fdr_q,
) -> BHFDRResult:
    """Apply Benjamini-Hochberg FDR step-up procedure at level ``q``."""
    if not p_values:
        return BHFDRResult(q=q, p_values=(), adjusted_p_values=(), rejected=())
    if not (0.0 < q <= 1.0):
        raise ValueError(f"q must be in (0, 1], got {q}")

    arr = np.asarray(p_values, dtype=np.float64)
    if np.any((arr < 0.0) | (arr > 1.0) | np.isnan(arr)):
        raise ValueError("All p_values must lie in [0, 1]")

    m = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_p = arr[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_adj = sorted_p * m / ranks

    # Enforce monotonicity from right to left and clamp at 1.0
    adj_sorted = np.minimum.accumulate(raw_adj[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)

    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    rejected = tuple(bool(val <= q) for val in adj)
    return BHFDRResult(
        q=q,
        p_values=tuple(float(x) for x in arr),
        adjusted_p_values=tuple(float(x) for x in adj),
        rejected=rejected,
    )
