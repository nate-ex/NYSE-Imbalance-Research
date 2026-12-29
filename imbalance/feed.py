"""A simulated closing-imbalance feed with a known truth.

The output has the shape of a raw feed: irregular, per-symbol messages, plus
one-minute index bars. Every parameter is a round number chosen for
illustration. Nothing is fitted to, or copied from, a real feed.

Two worlds can be simulated:
  null      imbalances say nothing about the index
  planted   a rising imbalance predicts a small index move in its direction,
            and a large imbalance of either sign makes the index more volatile.
            Sizes were set so a study of this length can usually detect them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from validation.synthetic import ar1

OPEN = pd.Timedelta(hours=14)  # the simulated session is the last two hours
MINUTES = 120


@dataclass(frozen=True)
class World:
    name: str
    drift_bps: float = 0.0  # next-minute return per unit of standardized 5-minute change
    vol_gain: float = 0.0   # log-volatility per unit of standardized |imbalance|


NULL = World("null")
PLANTED = World("planted", drift_bps=0.5, vol_gain=0.5)


def simulate(world: World, days: int = 250, symbols: int = 40, seed: int = 0,
             update_prob: float = 0.35) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (messages, bars).

    messages: time, symbol, side (+1 buy, -1 sell), shares, last_price, adv_shares
    bars:     time, close   (time is when the minute ENDS)
    """
    rng = np.random.default_rng(seed)
    adv = np.exp(rng.normal(15.0, 1.0, symbols)).round()
    price = np.exp(rng.normal(4.2, 0.5, symbols))
    dates = pd.bdate_range("2020-01-02", periods=days).to_numpy()

    # Each symbol follows a market-wide factor plus its own persistent noise.
    common = ar1(rng, days, MINUTES, 0.985)
    own = ar1(rng, days * symbols, MINUTES, 0.97).reshape(days, symbols, MINUTES)
    pressure = 0.55 * common[:, None, :] + 0.85 * own
    shares = np.rint(pressure * 0.02 * adv[None, :, None])

    sent = rng.random(shares.shape) < update_prob  # symbols report irregularly
    d, s, m = np.nonzero(sent & (shares != 0))
    seconds = rng.integers(0, 60, len(d))
    time = dates[d] + OPEN.to_timedelta64() + (m * 60 + seconds).astype("timedelta64[s]")
    q = shares[d, s, m]
    messages = pd.DataFrame({"time": time, "symbol": s, "side": np.sign(q).astype(int), "shares": np.abs(q),
                             "last_price": price[s].round(2), "adv_shares": adv[s]})
    messages = messages.sort_values(["time", "symbol"], ignore_index=True)

    # The index reacts to what the feed has already shown, one minute later.
    level = (shares * price[None, :, None]).sum(axis=1)
    change = np.zeros_like(level)
    change[:, 5:] = level[:, 5:] - level[:, :-5]
    z_level, z_change = level / level.std(), change / change.std()
    base = 3e-4 * np.exp(0.35 * ar1(rng, 1, days, 0.95)[0])[:, None]
    noise = rng.standard_t(5, (days, MINUTES)) / np.sqrt(5 / 3)
    ret = np.empty((days, MINUTES))
    ret[:, 0] = base[:, 0] * noise[:, 0]
    vol = base * np.exp(world.vol_gain * (np.abs(z_level) - np.abs(z_level).mean()))
    ret[:, 1:] = world.drift_bps * 1e-4 * z_change[:, :-1] + vol[:, :-1] * noise[:, 1:]
    end = dates[:, None] + OPEN.to_timedelta64() + (np.arange(1, MINUTES + 1) * 60).astype("timedelta64[s]")[None, :]
    bars = pd.DataFrame({"time": end.ravel(), "close": (500 * np.exp(np.cumsum(ret, axis=1))).ravel()})
    return messages, bars
