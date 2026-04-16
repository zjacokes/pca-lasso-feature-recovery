"""Statistical comparison tools.

Three methods for comparing paired method-vs-method scores across repeated CV:

1. **Bootstrap confidence intervals** on the difference of means. Distribution-
   free, gives a direct effect-size estimate. This is the primary comparison.

2. **Harrell-Davis shift functions** comparing deciles of the two score
   distributions. Useful for seeing *where* two methods differ (e.g. tails vs
   median), not just whether they differ on average.

3. **Paired Wilcoxon signed-rank test**. Included because reviewers expect it,
   but with the caveat that repeated CV produces correlated samples, so the
   reported p-values are uncorrected and should be read as informal effect
   indicators rather than rigorous tests. The bootstrap CIs in (1) and the
   shift functions in (2) are the more defensible comparisons.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.stats import wilcoxon


def bootstrap_paired_diff_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    random_state: int = 0,
) -> Dict[str, float]:
    """Bootstrap percentile CI on the paired mean difference ``a - b``.

    Resamples the pairs (preserving the pairing from repeated CV) and returns
    the observed difference along with the bootstrap CI bounds.

    Returns
    -------
    dict with keys ``mean_diff``, ``ci_low``, ``ci_high``, ``alpha``, ``n_boot``.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match shape: {a.shape} vs {b.shape}")

    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 2:
        return {
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "alpha": alpha,
            "n_boot": 0,
        }

    rng = np.random.default_rng(random_state)
    diffs = a - b
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "alpha": alpha,
        "n_boot": n_boot,
    }


def harrell_davis_quantile(x: np.ndarray, q: float) -> float:
    """Harrell-Davis estimator of the q-th quantile.

    Smoother than the empirical quantile; relevant here because we compute
    shift functions at multiple quantiles and want stable estimates from
    modest sample sizes (e.g. 20 CV repeats).
    """
    from scipy.stats import beta

    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0:
        return float("nan")
    a = (n + 1) * q
    b = (n + 1) * (1 - q)
    # Weight each order statistic by the Beta CDF difference.
    i = np.arange(1, n + 1)
    weights = beta.cdf(i / n, a, b) - beta.cdf((i - 1) / n, a, b)
    return float(np.sum(weights * x))


def shift_function(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    quantiles: Tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
    n_boot: int = 2000,
    alpha: float = 0.05,
    random_state: int = 0,
) -> Dict[str, np.ndarray]:
    """Harrell-Davis shift function with bootstrap CIs at each quantile.

    For each requested quantile q, estimates the shift ``Q_a(q) - Q_b(q)`` and
    bootstrap-percentile CI. A non-uniform shift across quantiles indicates
    that the two methods differ in distributional shape, not just location.

    Returns a dict of arrays (all length ``len(quantiles)``):
        ``quantiles``, ``shift``, ``ci_low``, ``ci_high``.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    rng = np.random.default_rng(random_state)
    qs = np.array(quantiles)

    if len(a) < 2 or len(b) < 2:
        nan_arr = np.full(len(qs), np.nan)
        return {"quantiles": qs, "shift": nan_arr, "ci_low": nan_arr, "ci_high": nan_arr}

    shifts = np.array([harrell_davis_quantile(a, q) - harrell_davis_quantile(b, q) for q in qs])

    boot_shifts = np.empty((n_boot, len(qs)))
    for i in range(n_boot):
        a_star = rng.choice(a, size=len(a), replace=True)
        b_star = rng.choice(b, size=len(b), replace=True)
        for j, q in enumerate(qs):
            boot_shifts[i, j] = harrell_davis_quantile(a_star, q) - harrell_davis_quantile(b_star, q)

    lo = np.percentile(boot_shifts, 100 * alpha / 2, axis=0)
    hi = np.percentile(boot_shifts, 100 * (1 - alpha / 2), axis=0)

    return {"quantiles": qs, "shift": shifts, "ci_low": lo, "ci_high": hi}


def wilcoxon_paired(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test on ``a`` vs ``b``.

    **Important caveat**: when ``scores_a`` and ``scores_b`` come from repeated
    cross-validation on the same dataset, the N paired observations are *not*
    independent — they share data across folds and resampling correlates them.
    The resulting p-value is uncorrected and tends to be anticonservative.
    Prefer ``bootstrap_paired_diff_ci`` and ``shift_function`` for defensible
    comparisons; use this only for conventional reporting.

    Returns a dict with ``statistic`` and ``p_value``.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 2:
        return {"statistic": float("nan"), "p_value": float("nan")}

    try:
        stat, p = wilcoxon(a, b)
    except ValueError:
        # Raised when all differences are zero.
        return {"statistic": 0.0, "p_value": 1.0}
    return {"statistic": float(stat), "p_value": float(p)}
