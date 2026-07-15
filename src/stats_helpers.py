"""
Robustness-check helpers shared across research questions.

Generic, no real-data dependency — mirrored into public_portfolio_repo/
unchanged per GIT_WORKFLOW.md.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10_000,
    ci: float = 0.95,
    random_state: int | None = None,
) -> tuple[float, float, float]:
    """
    Block-naive bootstrap CI for a statistic. NOTE: for autocorrelated
    intraday data, prefer `block_bootstrap_ci` below — this plain version
    is only valid when `values` are close to i.i.d. (e.g. already one
    observation per trading day).

    Returns (point_estimate, ci_low, ci_high).
    """
    rng = np.random.default_rng(random_state)
    point = statistic(values)
    n = len(values)
    boot_stats = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        boot_stats[i] = statistic(sample)
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(boot_stats, [alpha, 1 - alpha])
    return point, lo, hi


def block_bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    block_size: int = 20,
    n_boot: int = 10_000,
    ci: float = 0.95,
    random_state: int | None = None,
) -> tuple[float, float, float]:
    """
    Moving-block bootstrap CI. Preserves local autocorrelation structure
    by resampling contiguous blocks rather than individual points — use
    this for any statistic computed over intraday time series data.

    `block_size` should be chosen based on the data's autocorrelation
    length (e.g. estimate via ACF before picking this) — don't leave it
    at the default without checking.
    """
    rng = np.random.default_rng(random_state)
    point = statistic(values)
    n = len(values)
    n_blocks = int(np.ceil(n / block_size))
    boot_stats = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([values[s : s + block_size] for s in starts])[:n]
        boot_stats[i] = statistic(sample)
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(boot_stats, [alpha, 1 - alpha])
    return point, lo, hi


def permutation_test(
    x: np.ndarray,
    y: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    n_perm: int = 10_000,
    random_state: int | None = None,
) -> tuple[float, float]:
    """
    Two-sided permutation test. Shuffles `x` relative to `y` to build a
    null distribution for `statistic(x, y)` — e.g. use with
    `statistic = lambda a, b: np.corrcoef(a, b)[0, 1]` to test whether an
    observed correlation is distinguishable from chance.

    Returns (observed_statistic, p_value).
    """
    rng = np.random.default_rng(random_state)
    observed = statistic(x, y)
    null_stats = np.empty(n_perm)
    x_shuffled = x.copy()
    for i in range(n_perm):
        rng.shuffle(x_shuffled)
        null_stats[i] = statistic(x_shuffled, y)
    p_value = np.mean(np.abs(null_stats) >= np.abs(observed))
    return observed, p_value


def placebo_shuffle_test(
    signal: np.ndarray,
    returns: np.ndarray,
    strategy_fn: Callable[[np.ndarray], np.ndarray],
    pnl_fn: Callable[[np.ndarray, np.ndarray], float],
    n_shuffles: int = 1_000,
    random_state: int | None = None,
) -> tuple[float, float]:
    """
    Placebo test for a full strategy, not just a correlation: shuffles the
    signal (breaking any real relationship to returns) and re-runs the
    strategy's P&L calculation. If the real strategy's P&L doesn't clearly
    beat the shuffled-signal distribution, the "edge" is not distinguishable
    from noise given how the strategy_fn/pnl_fn are constructed.

    `strategy_fn` maps signal -> positions. `pnl_fn` maps
    (positions, returns) -> total P&L or Sharpe, whatever you're comparing.

    Returns (observed_pnl, p_value against the shuffled null).
    """
    rng = np.random.default_rng(random_state)
    real_positions = strategy_fn(signal)
    observed = pnl_fn(real_positions, returns)

    shuffled_signal = signal.copy()
    null_pnls = np.empty(n_shuffles)
    for i in range(n_shuffles):
        rng.shuffle(shuffled_signal)
        positions = strategy_fn(shuffled_signal)
        null_pnls[i] = pnl_fn(positions, returns)

    p_value = np.mean(null_pnls >= observed)
    return observed, p_value
