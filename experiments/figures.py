"""Figures for the README. Static, light background."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold",
})


def _rates(ax, df, x, styles, xlabel, title, categorical=False):
    for test, color in styles:
        d = df[df["test"] == test]
        xs = np.arange(len(d)) if categorical else d[x]
        ax.errorbar(xs, d["rate"], yerr=[d["rate"] - d["ci_lo"], d["ci_hi"] - d["rate"]],
                    color=color, marker="o", ms=6, lw=2, elinewidth=1, label=test)
        if categorical:
            ax.set_xticks(xs, d[x])
    ax.axhline(0.05, color=MUTED, lw=1, ls="--")
    ax.annotate("5% target", (0.62, 0.045), xycoords=("axes fraction", "data"), ha="center", va="top",
                color=MUTED, fontsize=9)
    ax.set(xlabel=xlabel, ylabel="Share of simulations with p ≤ 0.05", title=title, ylim=(0, 1.02))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")


def draw_all(t: dict, out: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    _rates(ax[0], t["1_row_vs_day"], "edge_bps_per_min", [("row-level", ORANGE), ("day-swap", BLUE)],
           "True edge (bps per minute per unit of signal)", "Treating minutes as independent")
    _rates(ax[1], t["2_variant_search"], "n_variants", [("uncorrected", ORANGE), ("search-corrected", BLUE)],
           "Strategy variants tried (true edge is zero)", "Reporting the best of N", categorical=True)
    fig.savefig(out / "false_positives.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    d = t["3_leakage"]
    names = ["shuffled K-fold", "purged K-fold", "walk-forward"]
    jitter = np.random.default_rng(0)
    for i, (n, c) in enumerate(zip(names, (ORANGE, AQUA, BLUE), strict=True)):
        v = d.loc[d["splitter"] == n, "oos_corr"].to_numpy()
        ax[0].scatter(i + jitter.uniform(-0.12, 0.12, len(v)), v, color=c, s=26, alpha=0.75, lw=0)
        ax[0].hlines(v.mean(), i - 0.25, i + 0.25, color=INK, lw=2)
        ax[0].annotate(f"mean {v.mean():+.2f}", (i, v.max()), xytext=(0, 8), textcoords="offset points",
                       ha="center", fontsize=9)
    ax[0].axhline(0, color=MUTED, lw=1, ls="--")
    ax[0].set_xticks(range(3), names)
    ax[0].set(xlim=(-0.5, 2.5), ylim=(-0.12, 0.7), ylabel="Out-of-fold correlation",
              title="Skill found in pure noise, by splitter")

    c = t["5_costs"]
    ax[1].plot(c["round_trip_cost_bps"], c["sharpe"], color=BLUE, lw=2)
    ax[1].axhline(0, color=MUTED, lw=1, ls="--")
    s = c["sharpe"].to_numpy()
    if s[0] > 0 > s[-1]:
        be = float(np.interp(0, -s, c["round_trip_cost_bps"]))
        ax[1].plot([be], [0], "o", color=BLUE, ms=8)
        ax[1].annotate(f"break-even {be:.2f} bps", (be, 0), xytext=(8, 8), textcoords="offset points")
    ax[1].set(xlabel="Round-trip cost (bps)", ylabel="Annualized Sharpe", title="A real edge can still be untradeable")
    fig.savefig(out / "leakage_and_costs.png", dpi=160)
    plt.close(fig)


def draw_imbalance(false, found, out: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    y = np.arange(len(false))[::-1]
    v = false["share_with_false_claim"].to_numpy()
    ax[0].barh(y, v, height=0.55, color=[ORANGE, ORANGE, BLUE, BLUE])
    for yi, vi in zip(y, v, strict=True):
        ax[0].annotate(f"{vi:.1%}", (max(vi, 0.05), yi), xytext=(6, 0), textcoords="offset points", va="center")
    ax[0].axvline(0.05, color=MUTED, lw=1, ls="--")
    ax[0].set_yticks(y, false["procedure"])
    ax[0].set(xlim=(0, 1.12), xlabel="Studies claiming at least one effect (dashed line: 5%)",
              title="Nothing is there: how often is something found?")

    d = found.sort_values(["planted", "survives"])
    y = np.arange(len(d))
    ax[1].barh(y, d["survives"], height=0.6, color=np.where(d["planted"], BLUE, "#b8b8b8"))
    for yi, vi in zip(y, d["survives"], strict=True):
        ax[1].annotate(f"{vi:.0%}", (vi, yi), xytext=(5, 0), textcoords="offset points", va="center")
    names = {"D1": "Level", "D2": "Level / volume", "D3": "Persistence", "D4": "5-minute change (planted)",
             "D5": "Breadth", "D6": "Agreement", "D7": "Divergence", "S1": "Size of level (planted)",
             "S2": "Size of change", "S3": "Size of breadth"}
    ax[1].set_yticks(y, [f"{i}  {names[i]}" for i in d["id"]])
    ax[1].set(xlim=(0, 1.12), xlabel="Studies where the effect survives Holm's correction",
              title="Two effects are planted: are they found?")
    for a in ax:
        a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.savefig(out / "imbalance_study.png", dpi=160)
    plt.close(fig)
