"""Significance tests for signals observed many times per day.

Rows within a day are not independent: the signal is persistent and forward
returns overlap. The day is therefore the unit of resampling here. The
row-level test is included only so the study can measure how badly it fails.

Inputs are (n_days, n_minutes) arrays. Every Monte Carlo p-value uses
(b + 1) / (m + 1), so it can never be exactly zero (Phipson & Smyth, 2010).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def mc_pvalue(null: np.ndarray, observed: float, two_sided: bool = True) -> float:
    null = np.asarray(null, dtype=float)
    hits = np.abs(null) >= abs(observed) if two_sided else null >= observed
    return float((hits.sum() + 1) / (len(null) + 1))


def row_level_pvalue(signal: np.ndarray, fwd: np.ndarray) -> float:
    """Pearson test that treats every minute as independent. Do not use."""
    return float(stats.pearsonr(signal.ravel(), fwd.ravel()).pvalue)


def day_swap_test(signal: np.ndarray, fwd: np.ndarray, n_perm: int = 999,
                  rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Reassign whole days of signal to other days' returns.

    Keeps each day's internal dependence and the time-of-day pattern, and
    breaks only the link being tested. Returns (mean signal*return, p-value).
    """
    rng = rng or np.random.default_rng()
    cross = (signal - signal.mean()) @ (fwd - fwd.mean()).T / signal.size
    d = np.arange(len(cross))
    observed = float(np.trace(cross))
    null = np.array([cross[rng.permutation(d), d].sum() for _ in range(n_perm)])
    return observed, mc_pvalue(null, observed)


def day_bootstrap_ci(daily: np.ndarray, n_boot: int = 2000, level: float = 0.95,
                     rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """Mean of one value per day, with a percentile interval over days."""
    rng = rng or np.random.default_rng()
    daily = np.asarray(daily, dtype=float)
    draws = daily[rng.integers(0, len(daily), (n_boot, len(daily)))].mean(axis=1)
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return float(daily.mean()), float(lo), float(hi)


def sharpe(daily: np.ndarray, periods: int = 252) -> float:
    """Annualized Sharpe. `daily` must include a zero for every idle day."""
    daily = np.asarray(daily, dtype=float)
    sd = daily.std(ddof=1)
    return float(daily.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0


def best_of_n_test(daily_by_variant: np.ndarray, n_perm: int = 999,
                   rng: np.random.Generator | None = None) -> dict:
    """Test the best of several variants, uncorrected and search-corrected.

    `daily_by_variant` is (n_variants, n_days) of daily P&L. The null flips
    the sign of whole days, jointly across variants, which preserves their
    correlation. It assumes daily P&L is symmetric around zero under the null.
    The corrected p-value compares the best Sharpe with the null distribution
    of the *best* Sharpe rather than of a single pre-chosen variant.
    """
    rng = rng or np.random.default_rng()
    x = np.asarray(daily_by_variant, dtype=float)
    n = x.shape[1]
    second = (x**2).mean(axis=1)

    def sharpes(mean: np.ndarray) -> np.ndarray:
        var = np.maximum(second - mean**2, 1e-300) * n / (n - 1)
        return mean / np.sqrt(var) * np.sqrt(252)

    observed = sharpes(x.mean(axis=1))
    best = int(np.argmax(observed))
    null = sharpes(rng.choice([-1.0, 1.0], (n_perm, n)) @ x.T / n)
    return {
        "best": best,
        "sharpe": float(observed[best]),
        "p_uncorrected": mc_pvalue(null[:, best], observed[best], two_sided=False),
        "p_corrected": mc_pvalue(null.max(axis=1), observed[best], two_sided=False),
    }
