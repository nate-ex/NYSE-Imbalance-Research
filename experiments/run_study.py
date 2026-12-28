"""Run every experiment and write results/*.csv and results/*.png.

    python -m experiments.run_study            # full study, about 5 minutes on 2 cores
    python -m experiments.run_study --quick    # smoke test, a few seconds

All randomness flows from SEED, so a rerun reproduces the committed tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from experiments.figures import draw_all
from validation import inference as inf
from validation.splits import PurgedKFold, WalkForwardSplit
from validation.synthetic import ar1, forward_return, simulate, timestamps

SEED = 20261228
HORIZON = 10
ALPHA = 0.05


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z**2 / n
    mid, half = (p + z**2 / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return mid - half, mid + half


def rate_row(hits: np.ndarray, **labels) -> dict:
    lo, hi = wilson(int(hits.sum()), len(hits))
    return {**labels, "rate": hits.mean(), "ci_lo": lo, "ci_hi": hi, "n_sims": len(hits)}


def exp1_row_vs_day(rng, n_null: int, n_alt: int) -> pd.DataFrame:
    """Rejection rate at 5% as the true edge grows from zero."""
    rows = []
    for edge in (0.0, 0.02, 0.04, 0.06, 0.08, 0.12):
        p = []
        for _ in range(n_null if edge == 0 else n_alt):
            s = simulate(rng, edge_bps=edge)
            sig, fwd = s.signal[:, : 1 - HORIZON], forward_return(s.ret, HORIZON)
            p.append((inf.row_level_pvalue(sig, fwd), inf.day_swap_test(sig, fwd, 199, rng)[1]))
        p = np.array(p)
        for j, test in enumerate(("row-level", "day-swap")):
            rows.append(rate_row(p[:, j] <= ALPHA, edge_bps_per_min=edge, test=test))
    return pd.DataFrame(rows)


def variant_pnl(s, threshold: float, hold: int, cost_bps: float = 0.0) -> np.ndarray:
    """Daily P&L of sign(signal) trades taken when |signal| > threshold.

    Trades are non-overlapping and last `hold` minutes. Days without a trade
    stay in the series as zeros. `cost_bps` is charged once per round trip.
    """
    fwd = forward_return(s.ret, hold)[:, ::hold]
    sig = s.signal[:, : s.ret.shape[1] - hold + 1][:, ::hold]
    pos = np.sign(sig) * (np.abs(sig) > threshold)
    return (pos * fwd - np.abs(pos) * cost_bps * 1e-4).sum(axis=1) / fwd.shape[1]


def exp2_search(rng, n_sims: int) -> pd.DataFrame:
    """How often the best of N variants looks significant on pure noise."""
    grid = [(th, h) for th in np.linspace(0, 1.8, 10) for h in (5, 10, 15, 20, 30)]
    out = {n: [] for n in (1, 5, 20, 50)}
    for _ in range(n_sims):
        s = simulate(rng)
        pnl = np.array([variant_pnl(s, th, h) for th, h in grid])
        order = rng.permutation(len(grid))
        for n in out:
            r = inf.best_of_n_test(pnl[order[:n]], 199, rng)
            out[n].append((r["p_uncorrected"], r["p_corrected"], r["sharpe"]))
    rows = []
    for n, vals in out.items():
        v = np.array(vals)
        for j, test in enumerate(("uncorrected", "search-corrected")):
            rows.append(rate_row(v[:, j] <= ALPHA, n_variants=n, test=test,
                                 median_best_sharpe=np.median(v[:, 2])))
    return pd.DataFrame(rows)


def exp3_leakage(rng, n_sims: int, days: int = 120, minutes: int = 120) -> pd.DataFrame:
    """Out-of-fold correlation of a random forest that has nothing to learn."""
    t, end = timestamps(days, minutes, HORIZON)
    keep = np.tile(np.arange(minutes) <= minutes - HORIZON, days)
    t, end = t[keep].reset_index(drop=True), end[keep].reset_index(drop=True)
    rows = []
    for sim in range(n_sims):
        s = simulate(rng, days=days, minutes=minutes)
        y = forward_return(s.ret, HORIZON).ravel()
        x = np.column_stack([ar1(rng, days, minutes, 0.995).ravel()[keep] for _ in range(4)])
        splits = {
            "shuffled K-fold": KFold(5, shuffle=True, random_state=sim).split(x),
            "purged K-fold": PurgedKFold(5).split(t, end),
            "walk-forward": WalkForwardSplit(5).split(t, end),
        }
        for name, folds in splits.items():
            pred, truth = [], []
            for tr, te in folds:
                rf = RandomForestRegressor(60, min_samples_leaf=5, max_features=2, n_jobs=-1, random_state=sim)
                pred.append(rf.fit(x[tr], y[tr]).predict(x[te]))
                truth.append(y[te])
            ic = np.corrcoef(np.concatenate(pred), np.concatenate(truth))[0, 1]
            rows.append({"sim": sim, "splitter": name, "oos_corr": ic})
    return pd.DataFrame(rows)


def exp4_drift(rng, n_sims: int, days: int = 500, minutes: int = 60) -> pd.DataFrame:
    """Error in forecasting average move size when volatility trends."""
    t, _ = timestamps(days, minutes, 1)
    end = t + pd.Timedelta(minutes=1)
    rows = []
    for drift in (0.0, 0.5, 1.0):
        for sim in range(n_sims):
            move = np.abs(simulate(rng, days=days, minutes=minutes, vol_drift=drift).ret).ravel()
            for name, sp in (("purged K-fold", PurgedKFold(6)), ("walk-forward", WalkForwardSplit(6))):
                err = [abs(np.log(move[tr].mean() / move[te].mean())) for tr, te in sp.split(t, end)]
                rows.append({"vol_drift": drift, "sim": sim, "splitter": name, "abs_log_error": np.mean(err)})
    return pd.DataFrame(rows).groupby(["vol_drift", "splitter"], as_index=False).agg(
        abs_log_error=("abs_log_error", "mean"), se=("abs_log_error", "sem"), n_sims=("sim", "size"))


def exp5_costs(rng, days: int = 1000) -> pd.DataFrame:
    """One real but small edge, priced at increasing round-trip costs."""
    s = simulate(rng, days=days, edge_bps=0.08)
    _, p = inf.day_swap_test(s.signal[:, : 1 - HORIZON], forward_return(s.ret, HORIZON), 999, rng)
    rows = []
    for cost in np.arange(0, 1.51, 0.125):
        daily = variant_pnl(s, 1.0, HORIZON, cost)
        mean, lo, hi = inf.day_bootstrap_ci(daily * 1e4, rng=rng)
        rows.append({"round_trip_cost_bps": cost, "sharpe": inf.sharpe(daily), "mean_daily_bps": mean,
                     "ci_lo": lo, "ci_hi": hi, "signal_p_value": p})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    q = a.quick
    a.out.mkdir(parents=True, exist_ok=True)
    seeds = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(5)]
    tables = {
        "1_row_vs_day": exp1_row_vs_day(seeds[0], 20 if q else 2000, 10 if q else 400),
        "2_variant_search": exp2_search(seeds[1], 20 if q else 1000),
        "3_leakage": exp3_leakage(seeds[2], 1 if q else 30, days=20 if q else 120),
        "4_drift": exp4_drift(seeds[3], 3 if q else 200),
        "5_costs": exp5_costs(seeds[4], 100 if q else 1000),
    }
    for name, df in tables.items():
        df.to_csv(a.out / f"{name}.csv", index=False, float_format="%.6g")
        print(f"\n== {name}\n{df.round(3).to_string(index=False, max_rows=14)}")
    draw_all(tables, a.out)


if __name__ == "__main__":
    main()
