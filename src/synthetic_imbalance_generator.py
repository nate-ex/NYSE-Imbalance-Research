"""
Generates synthetic NYSE-imbalance-shaped data for demo purposes only.

This does NOT attempt to replicate the real statistical properties of the
actual feed — that would risk leaking information about the real data's
structure into a public repo. It exists purely so the methodology code in
this repo (CV scheme, stats helpers, backtest scaffolding) has something
matching-shape to run against, so a visitor to this repo can clone it and
actually execute the pipeline end to end.

Output schema matches src/data_validation.py's EXPECTED_COLUMNS.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_imbalances(
    n_days: int = 60,
    tickers: tuple[str, ...] = ("SPY_SYNTH", "SYN_A", "SYN_B", "SYN_C"),
    seed: int | None = 42,
) -> pd.DataFrame:
    """
    Produces one row per (ticker, minute) from 14:00 to 16:00 ET, for
    `n_days` synthetic trading days starting 2024-01-02.

    Values are drawn from simple, clearly-fake distributions (a random
    walk in imbalance side, uniform pair_off, geometric-Brownian-ish
    last_sale) — this is a structural demo dataset, not a statistical
    model of real market behavior.
    """
    rng = np.random.default_rng(seed)
    minutes = pd.date_range("14:00", "16:00", freq="1min").time
    dates = pd.bdate_range("2024-01-02", periods=n_days)

    rows = []
    for date in dates:
        for ticker in tickers:
            price = 400 + rng.normal(0, 5)
            prev_side = rng.choice([1, -1])
            for t in minutes:
                # random walk in side with some persistence
                if rng.random() < 0.15:
                    side = -prev_side
                else:
                    side = prev_side
                flip_on = int(side != prev_side)
                prev_side = side

                pair_off = float(rng.uniform(1e5, 5e8))
                price += rng.normal(0, 0.05)

                rows.append(
                    {
                        "ticker": ticker,
                        "time": pd.Timestamp.combine(date, t),
                        "imbalance_side": int(side),
                        "pair_off": round(pair_off, 2),
                        "last_sale": round(price, 2),
                        "flip_on": flip_on,
                    }
                )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_synthetic_imbalances()
    out_path = "data/synthetic/synthetic_imbalances.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
