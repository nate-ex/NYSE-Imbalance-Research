"""Run the imbalance study on simulated feeds, many times, and grade it.

    python -m experiments.run_imbalance_study            # about 2 minutes on 2 cores
    python -m experiments.run_imbalance_study --quick

Because the truth is known, this measures two things a real study cannot:
how often the procedure claims something that is not there, and how often it
finds something that is.
"""

from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from experiments.figures import draw_imbalance
from imbalance.features import build
from imbalance.feed import NULL, PLANTED, World, simulate
from imbalance.study import ALPHA, run


def one_study(seed: int, world: World, days: int, n_perm: int) -> pd.DataFrame:
    return run(build(*simulate(world, days=days, seed=seed)), seed=seed, n_perm=n_perm).assign(seed=seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    days, n_perm, n_null, n_planted = (60, 99, 4, 4) if a.quick else (250, 999, 500, 200)

    runs = {}
    with Pool() as pool:
        for world, n in ((NULL, n_null), (PLANTED, n_planted)):
            job = partial(one_study, world=world, days=days, n_perm=n_perm)
            runs[world.name] = pd.concat(pool.map(job, range(n)), ignore_index=True)

    null = runs["null"].assign(naive=lambda d: d["p_row_level"] <= ALPHA, uncorrected=lambda d: d["p"] <= ALPHA,
                               confirmed=lambda d: d["verdict"].str.startswith("confirmed"))
    stages = {"Row-level tests, no correction": "naive", "Day-level tests, no correction": "uncorrected",
              "Day-level tests with Holm": "survives", "Holm, then one holdout look": "confirmed"}
    false = pd.DataFrame([{"procedure": k, "studies": n_null, "share_with_false_claim": null.groupby("seed")[v].any().mean()}
                          for k, v in stages.items()])
    planted = runs["planted"]
    found = planted.assign(confirmed=planted["verdict"].str.startswith("confirmed")).groupby(["id", "claim"]).agg(
        survives=("survives", "mean"), confirmed=("confirmed", "mean"), mean_effect_bps=("effect_bps", "mean"))
    found = found.reset_index().assign(planted=lambda d: d["id"].isin(["D4", "S1"]), studies=n_planted)

    false.to_csv(a.out / "imbalance_false_claims.csv", index=False, float_format="%.4g")
    found.to_csv(a.out / "imbalance_detection.csv", index=False, float_format="%.4g")
    for name, df in runs.items():  # always the first seed, never a chosen one
        first = df[df["seed"] == 0].drop(columns="seed")
        first.to_csv(a.out / f"imbalance_example_{name}.csv", index=False, float_format="%.4g")
        cols = ["id", "effect_bps", "ci_lo", "ci_hi", "p", "p_holm", "verdict"]
        print(f"\n== {name}, seed 0\n{first[cols].round(3).to_string(index=False)}")
    print("\n", false.to_string(index=False), "\n\n", found.round(3).to_string(index=False))
    draw_imbalance(false, found, a.out)


if __name__ == "__main__":
    main()
