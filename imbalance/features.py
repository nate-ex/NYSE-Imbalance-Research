"""Market-wide imbalance features on a one-minute grid.

At each minute, the market-wide imbalance is the sum of every symbol's latest
message that day. A message counts only once it has arrived, and nothing
carries over from one day to the next. All arrays are (days, minutes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from imbalance.feed import MINUTES, OPEN

HORIZON = 10  # minutes; the forward window every hypothesis is tested on


def latest_by_symbol(messages: pd.DataFrame, days: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Latest signed dollar imbalance, and share of ADV, per (day, minute, symbol).

    A message stamped inside minute m is first usable at the end of minute m.
    NaN until a symbol's first message of the day.
    """
    if not messages["side"].isin([-1, 1]).all() or (messages["shares"] < 0).any():
        raise ValueError("side must be +1 or -1 and shares non-negative")
    day = messages["time"].dt.normalize()
    d = days.get_indexer(day)
    m = ((messages["time"] - day - OPEN) // pd.Timedelta(minutes=1)).to_numpy()
    if (d < 0).any() or (m < 0).any() or (m >= MINUTES).any():
        raise ValueError("message outside the session")
    codes, _ = pd.factorize(messages["symbol"], sort=True)
    signed = (messages["side"] * messages["shares"]).to_numpy(float)
    out = []
    for value in (signed * messages["last_price"].to_numpy(), signed / messages["adv_shares"].to_numpy()):
        grid = np.full((len(days), MINUTES, codes.max() + 1), np.nan)
        grid[d, m, codes] = value  # messages are time-sorted, so the last one in a minute wins
        out.append(_ffill(grid))
    return out[0], out[1]


def _ffill(x: np.ndarray) -> np.ndarray:
    """Forward-fill along minutes, within each day."""
    idx = np.where(np.isnan(x), 0, np.arange(x.shape[1])[None, :, None])
    np.maximum.accumulate(idx, axis=1, out=idx)
    return np.take_along_axis(x, idx, axis=1)


def _lag(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[:, n:] = x[:, :-n]
    return out


def _minutes_since_flip(sign: np.ndarray) -> np.ndarray:
    age = np.zeros_like(sign)
    for t in range(1, sign.shape[1]):
        age[:, t] = np.where(sign[:, t] == sign[:, t - 1], age[:, t - 1] + 1, 0)
    return age


def build(messages: pd.DataFrame, bars: pd.DataFrame) -> dict[str, np.ndarray]:
    days = pd.DatetimeIndex(bars["time"].dt.normalize().unique())
    close = bars["close"].to_numpy().reshape(len(days), MINUTES)
    dollars, of_adv = latest_by_symbol(messages.sort_values("time", kind="stable"), days)

    level = np.nansum(dollars, axis=2)
    sign = np.sign(level)
    reporting = np.maximum((~np.isnan(dollars)).sum(axis=2), 1)
    net_breadth = ((dollars > 0).sum(axis=2) - (dollars < 0).sum(axis=2)) / reporting
    ret = np.diff(np.log(close), axis=1, prepend=np.nan)
    so_far = close / close[:, :1] - 1
    f = {
        "level": level,
        "level_adv": np.nansum(of_adv, axis=2),
        "persistence": sign * _minutes_since_flip(sign),
        "change_5": level - _lag(level, 5),
        "change_15": level - _lag(level, 15),
        "breadth": net_breadth,
        "agreement": sign * sum(sign == _lag(sign, n) for n in (5, 15, 30)),
        # Positive when flow is one way and price has not followed.
        "divergence": sign * (np.sign(so_far) != sign),
        "abs_level": np.abs(level),
        "abs_change_5": np.abs(level - _lag(level, 5)),
        "abs_breadth": np.abs(net_breadth),
        "rv_30": np.sqrt(pd.DataFrame((ret**2).T).rolling(30, min_periods=30).mean().to_numpy().T),
    }
    fwd = np.full_like(close, np.nan)
    fwd[:, :-HORIZON] = close[:, HORIZON:] / close[:, :-HORIZON] - 1
    return {**f, "fwd": fwd, "abs_fwd": np.abs(fwd)}
