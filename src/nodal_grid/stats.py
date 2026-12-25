"""Paired bootstrap confidence intervals, Wilcoxon signed-rank tests, and stochastic value metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 4000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> dict[str, float]:
    """Nonparametric percentile bootstrap CI for the sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": float(np.mean(arr)),
        "ci_lo": lo,
        "ci_hi": hi,
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
    }


def bootstrap_cvar_ci(
    values: np.ndarray,
    tail_alpha: float = 0.95,
    n_boot: int = 4000,
    ci_alpha: float = 0.05,
    seed: int = 12345,
) -> dict[str, float]:
    """Nonparametric bootstrap 95% CI for empirical CVaR_alpha (upper tail)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]

    def _cvar(x: np.ndarray) -> float:
        q = float(np.quantile(x, tail_alpha))
        tail = x[x >= q]
        return float(np.mean(tail)) if tail.size > 0 else q

    est = _cvar(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.array([_cvar(arr[row]) for row in idx], dtype=np.float64)
    return {
        "cvar": est,
        "ci_lo": float(np.quantile(boots, ci_alpha / 2.0)),
        "ci_hi": float(np.quantile(boots, 1.0 - ci_alpha / 2.0)),
    }


def paired_comparison(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_boot: int = 4000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired bootstrap CI and Wilcoxon signed-rank test on diff = a_vals - b_vals."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    boot = bootstrap_mean_ci(diff, n_boot=n_boot, seed=seed)
    nonzero = diff[np.abs(diff) > 1e-12]
    if nonzero.size < 3:
        p_val = 1.0
        stat = 0.0
    else:
        res = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
        stat = float(res.statistic)
        p_val = float(res.pvalue)
    pct_change = float(100.0 * np.mean(diff) / max(abs(float(np.mean(b))), 1e-9))
    win_rate = float(np.mean(diff < -1e-9))  # fraction where a < b (lower cost)
    return {
        "diff_mean": boot["mean"],
        "diff_ci_lo": boot["ci_lo"],
        "diff_ci_hi": boot["ci_hi"],
        "pct_change": pct_change,
        "wilcoxon_stat": stat,
        "wilcoxon_p": p_val,
        "a_better_frac": win_rate,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise error rate adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]
