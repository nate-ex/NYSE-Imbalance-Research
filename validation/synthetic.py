"""Synthetic afternoon sessions with a known, controllable edge.

Nothing here is fitted to real data. Parameters are round numbers chosen to
reproduce three features that make intraday inference hard: a persistent
signal, fat-tailed returns with volatility clustering across days, and
overlapping forward-return labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import lfilter


@dataclass(frozen=True)
class Session:
    signal: np.ndarray  # (days, minutes) unit-variance order-flow signal
    ret: np.ndarray     # (days, minutes) return over the minute after each signal
    vol: np.ndarray     # (days,) true per-minute volatility


def ar1(rng: np.random.Generator, days: int, minutes: int, phi: float) -> np.ndarray:
    """Stationary, unit-variance AR(1), restarted every day."""
    shocks = rng.standard_normal((days, minutes)) * np.sqrt(1 - phi**2)
    shocks[:, 0] /= np.sqrt(1 - phi**2)
    return lfilter([1.0], [1.0, -phi], shocks, axis=1)


def simulate(rng: np.random.Generator, days: int = 250, minutes: int = 120, phi: float = 0.97,
             edge_bps: float = 0.0, base_vol: float = 3e-4, vol_drift: float = 0.0) -> Session:
    """`edge_bps`: expected next-minute return, in bps, per unit of signal.
    `vol_drift`: total change in log volatility from the first to the last day."""
    signal = ar1(rng, days, minutes, phi)
    log_vol = 0.35 * ar1(rng, 1, days, 0.95)[0] + vol_drift * np.linspace(0, 1, days)
    vol = base_vol * np.exp(log_vol)
    noise = rng.standard_t(5, (days, minutes)) / np.sqrt(5 / 3)
    return Session(signal, edge_bps * 1e-4 * signal + vol[:, None] * noise, vol)


def forward_return(ret: np.ndarray, horizon: int) -> np.ndarray:
    """Return over the next `horizon` minutes; rows running past the close are dropped."""
    c = np.cumsum(np.pad(ret, ((0, 0), (1, 0))), axis=1)
    return c[:, horizon:] - c[:, :-horizon]


def timestamps(days: int, minutes: int, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Flattened row timestamps and label end times, in row-major order."""
    d = pd.bdate_range("2020-01-02", periods=days).to_numpy()[:, None]
    t = d + np.timedelta64(14 * 60, "m") + np.arange(minutes)[None, :] * np.timedelta64(1, "m")
    t = pd.Series(t.ravel())
    return t, t + pd.Timedelta(minutes=horizon)
