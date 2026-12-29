"""The hypothesis list and the one procedure applied to every hypothesis.

Fixed before any data is generated:
  1. The first 80% of days are for development. The rest are held out.
  2. Each hypothesis is one feature, tested for what it adds beyond controls.
  3. The p-value reassigns whole days of the feature to other days.
  4. Holm's correction covers the whole family.
  5. Survivors get exactly one look at the held-out days.
  6. A surviving directional signal must also beat trading costs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from imbalance.features import HORIZON
from validation.inference import mc_pvalue, row_level_pvalue

ALPHA = 0.05
DEV_SHARE = 0.8
WARMUP = 30  # minutes before every feature exists


@dataclass(frozen=True)
class Hypothesis:
    id: str
    feature: str
    target: str  # "fwd" for direction, "abs_fwd" for size of move
    claim: str
    controls: tuple[str, ...] = ()


FLOW = ("level",)
FAMILY = (
    Hypothesis("D1", "level", "fwd", "Net buying pushes the index up"),
    Hypothesis("D2", "level_adv", "fwd", "Scaling by normal volume sharpens the signal", FLOW),
    Hypothesis("D3", "persistence", "fwd", "A long-standing imbalance matters more than a fresh one", FLOW),
    Hypothesis("D4", "change_5", "fwd", "A growing imbalance predicts, beyond its level", FLOW),
    Hypothesis("D5", "breadth", "fwd", "Agreement across stocks matters beyond dollars", FLOW),
    Hypothesis("D6", "agreement", "fwd", "The same sign at several lookbacks predicts", FLOW),
    Hypothesis("D7", "divergence", "fwd", "Price catches up when it has not followed flow", FLOW),
    Hypothesis("S1", "abs_level", "abs_fwd", "Large imbalances come before larger moves", ("rv_30",)),
    Hypothesis("S2", "abs_change_5", "abs_fwd", "Fast-changing imbalances come before larger moves",
               ("rv_30", "abs_level")),
    Hypothesis("S3", "abs_breadth", "abs_fwd", "One-sided participation comes before larger moves",
               ("rv_30", "abs_level")),
)


@dataclass
class Holdout:
    """Splits days once, and refuses a second look at the held-out part."""

    data: dict[str, np.ndarray]
    looks: int = field(default=0, init=False)

    def __post_init__(self):
        self.cut = int(len(self.data["fwd"]) * DEV_SHARE)

    def development(self) -> dict[str, np.ndarray]:
        return {k: v[: self.cut] for k, v in self.data.items()}

    def open_once(self) -> dict[str, np.ndarray]:
        if self.looks:
            raise RuntimeError("the holdout has already been used")
        self.looks += 1
        return {k: v[self.cut :] for k, v in self.data.items()}


def _window(x: np.ndarray) -> np.ndarray:
    """Minutes where every feature and the full forward window exist."""
    return x[:, WARMUP:-HORIZON]


def _residual(y: np.ndarray, controls: list[np.ndarray]) -> np.ndarray:
    """Remove time-of-day means and controls. Shape (days, minutes)."""
    y = y - y.mean(axis=0)
    if not controls:
        return y
    c = np.column_stack([(x - x.mean(axis=0)).ravel() for x in controls])
    c = c / c.std(axis=0)
    beta, *_ = np.linalg.lstsq(c, y.ravel(), rcond=None)
    return y - (c @ beta).reshape(y.shape)


def test(h: Hypothesis, data: dict[str, np.ndarray], rng: np.random.Generator, n_perm: int = 1999,
         n_boot: int = 1000) -> dict:
    """Partial effect of one feature, with day-level inference.

    `effect_bps` is the change in the target per standard deviation of the
    feature, holding the controls fixed. `p_row_level` treats every minute as
    independent. It is reported only to show how far off that is.
    """
    controls = [_window(data[c]) for c in h.controls]
    x = _residual(_window(data[h.feature]).astype(float), controls)
    y = _residual(_window(data[h.target]), controls)
    x = x / x.std()
    days = np.arange(len(x))
    cross = x @ y.T / x.size
    observed = float(np.trace(cross))
    null = np.array([cross[rng.permutation(days), days].sum() for _ in range(n_perm)])
    pick = rng.integers(0, len(days), (n_boot, len(days)))
    top, bottom = np.diag(cross), (x**2).sum(axis=1) / x.size
    boot = top[pick].sum(axis=1) / bottom[pick].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    quarters = [np.sign(top[part].sum()) for part in np.array_split(days, 4)]
    return {"id": h.id, "claim": h.claim, "effect_bps": observed * 1e4, "ci_lo": lo * 1e4, "ci_hi": hi * 1e4,
            "p": mc_pvalue(null, observed), "p_row_level": row_level_pvalue(x, y),
            "same_sign_quarters": int(sum(s == np.sign(observed) for s in quarters))}


def holm(p: np.ndarray, alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Holm step-down adjusted p-values, and which are rejected."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted, adjusted <= alpha


def trade_value(h: Hypothesis, data: dict[str, np.ndarray], threshold: float) -> dict:
    """Gross result of trading a directional feature when it is unusually strong.

    Trades do not overlap: one decision every HORIZON minutes, held for
    HORIZON minutes. `threshold` must come from development data.
    """
    x, y = _window(data[h.feature])[:, ::HORIZON], _window(data["fwd"])[:, ::HORIZON]
    on = np.abs(x) > threshold
    gross = (np.sign(x) * y)[on]
    return {"trades": int(on.sum()), "hit_rate": float((gross > 0).mean()), "breakeven_bps": float(gross.mean() * 1e4)}


def run(data: dict[str, np.ndarray], seed: int = 0, cost_bps: float = 1.0, n_perm: int = 1999) -> pd.DataFrame:
    """The full procedure, from development tests to verdicts."""
    rng = np.random.default_rng(seed)
    split = Holdout(data)
    dev = split.development()
    table = pd.DataFrame([test(h, dev, rng, n_perm) for h in FAMILY])
    table["p_holm"], table["survives"] = holm(table["p"].to_numpy())
    table["verdict"] = "rejected"
    survivors = [h for h, keep in zip(FAMILY, table["survives"], strict=True) if keep]
    if survivors:
        final = split.open_once()
        for h in survivors:
            row = table["id"] == h.id
            check = test(h, final, rng, n_perm)
            same_way = np.sign(check["effect_bps"]) == np.sign(table.loc[row, "effect_bps"].item())
            confirmed = check["p"] <= ALPHA and same_way
            table.loc[row, ["holdout_effect_bps", "holdout_p"]] = check["effect_bps"], check["p"]
            if not confirmed:
                table.loc[row, "verdict"] = "not confirmed"
            elif h.target == "abs_fwd":
                table.loc[row, "verdict"] = "confirmed, size only"
            else:
                cut = float(np.quantile(np.abs(_window(dev[h.feature])), 0.8))
                value = trade_value(h, final, cut)
                table.loc[row, list(value)] = list(value.values())
                good = value["breakeven_bps"] > cost_bps
                table.loc[row, "verdict"] = "confirmed, tradeable" if good else "confirmed, below cost"
    return table
