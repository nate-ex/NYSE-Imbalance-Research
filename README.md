# How intraday backtests fool you

A simulation study of four common shortcuts in testing intraday trading
signals: how often each one "finds" an edge that does not exist, and what
the honest version costs in statistical power.

**All data here is synthetic.** The true edge is set in code, so every method
can be graded against a known answer. Nothing in this repo is evidence about
a real market or a real trading signal.

## Results

With no true edge in the data:

| Shortcut | What it reports | Honest version |
|---|---|---|
| Treat every minute as independent | Significant at 5% in **49%** of simulations | Swap whole days: **4.6%** |
| Report the best of 50 variants | Significant in **38%** of simulations, median best Sharpe 1.45 | Correct for the search: **6.0%** |
| Shuffled K-fold with overlapping labels | Out-of-fold correlation of **+0.59** | Walk-forward: **-0.01** |

With a small real edge, ignoring trading costs is the trap. The signal is
significant (p = 0.001) and shows a Sharpe of 3.4 before costs, but it breaks
even at 1.14 bps per round trip and loses money beyond that.

![False positive rates for row-level and uncorrected tests](results/false_positives.png)

![Leakage by splitter, and Sharpe against cost](results/leakage_and_costs.png)

**Honesty costs power.** At an edge of 0.04 bps per minute, the day-swap test
finds the effect 44% of the time. The row-level test reports 88%, but since it
also reports 49% when nothing is there, that number means little.

**One effect did not show up.** Purged K-fold trains on data from after the
test block, so it could look too good when volatility drifts. In the
experiment built to show this, its volatility forecast error matched
walk-forward (0.352 against 0.351 at the largest drift). The two splitters are
kept separate because they answer different questions, not because this study
shows a gap.

## Method

Each simulated day has 120 one-minute steps. The signal is a persistent AR(1)
process. Returns are Student-t with volatility that clusters across days.
Labels are 10-minute forward returns, so neighbouring rows share up to 90% of
their label. That overlap, together with the persistent signal, is what breaks
row-level statistics.

- **Day-swap test:** reassign whole days of signal to other days' returns.
  This keeps the dependence within each day and breaks only the link under test.
- **Search correction:** compare the best Sharpe with the null distribution of
  the *best* Sharpe across all variants, flipping day signs jointly.
- **Walk-forward:** train only on rows whose labels are known before the test
  block starts. Blocks never split a day.
- **P-values** use `(b + 1) / (m + 1)`, so none can be exactly zero.

Error bars in the figures are 95% Wilson intervals. The null experiments use
2,000 simulations (row-level against day-swap), 1,000 (search) and 30 (leakage).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.13
pip install -r requirements.txt
python -m pytest
python -m experiments.run_study --quick --out /tmp/results   # seconds
python -m experiments.run_study                              # about 5 minutes
```

Seeds are fixed. The full run rewrites the tables in `results/`.

## Layout

| Path | Contents |
|---|---|
| `validation/splits.py` | Walk-forward and purged K-fold splitters |
| `validation/inference.py` | Day-swap test, search correction, day bootstrap |
| `validation/synthetic.py` | Data generator with a planted edge |
| `experiments/run_study.py` | The five experiments |
| `tests/` | Leakage, false-positive-rate and power checks |

## Limitations

- The simulator has no intraday volatility pattern, jumps, or bid-ask bounce.
  The size of each effect depends on the persistence and overlap chosen here.
- The search correction assumes daily P&L is symmetric around zero under the
  null, which is false for strongly skewed strategies.
- Costs are a flat charge per round trip. There is no market impact.
- The cost experiment is one simulated history, not a distribution.

## References

- M. López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018 (purging and embargo).
- B. Phipson and G. Smyth, "Permutation P-values Should Never Be Zero," 2010.
- H. White, "A Reality Check for Data Snooping," *Econometrica*, 2000 (testing the best of many).

MIT license. Developed by Nathan Exelbirt.
