# NYSE Imbalance Research

Do NYSE closing-auction imbalances predict where the index goes next, or how
far it moves?

I researched this question on a proprietary imbalance feed that I can't share.
This repo shows the research design in full, running on a simulated feed: the
hypotheses, the features, the tests, and the rules for rejecting an idea. **No
real data or real results appear here.**

Simulation adds something a real study can't have: the true answer is known,
so the research design itself can be graded.

## Does the design work?

![False claims by procedure, and detection of planted effects](results/imbalance_study.png)

**When nothing is there** (500 simulated studies, ten hypotheses each):

| Procedure | Studies that claim at least one effect |
|---|---|
| Treat every minute as independent | **99.0%** |
| Resample whole days | 36.6% |
| Resample whole days, and correct for ten hypotheses | **4.0%** |
| The same, then confirm once on held-out days | 0.2% |

**When two effects are planted** (200 studies), the design finds the 5-minute
change effect in 94% of studies and the size effect in 100%. Demanding
confirmation on the held-out 20% of days lowers those to 63% and 96%. That is
the price of the last row above.

One result needs care. D1 survives in 38% of the planted studies although
nothing was planted on the level itself. It is not a false alarm: the simulated
imbalance drifts back toward zero, so a high level comes before falling
imbalance, and falling imbalance is what moves the index. A real relationship
can point at the wrong cause.

## Hypotheses

Each asks what one feature adds beyond its controls, over the next 10 minutes.

| | Claim | Controls |
|---|---|---|
| D1 | Net buying pushes the index up | time of day |
| D2 | Scaling by normal volume sharpens the signal | level |
| D3 | A long-standing imbalance matters more than a fresh one | level |
| D4 | A growing imbalance predicts, beyond its level | level |
| D5 | Agreement across stocks matters beyond dollars | level |
| D6 | The same sign at several lookbacks predicts | level |
| D7 | Price catches up when it has not followed flow | level |
| S1 | Large imbalances come before larger moves | recent volatility |
| S2 | Fast-changing imbalances come before larger moves | volatility, size of level |
| S3 | One-sided participation comes before larger moves | volatility, size of level |

Time of day is removed in every test. D hypotheses are about direction, S about
the size of the move.

## Rules, fixed in advance

1. The last 20% of days are held out. The code refuses a second look at them.
2. P-values come from reassigning whole days of the feature to other days,
   because minutes within a day are not independent.
3. Holm's correction covers all ten hypotheses.
4. Survivors are tested once on the held-out days, and must keep their sign.
5. A directional signal must also beat a 1 bp round-trip cost, in trades that
   do not overlap.

**From raw messages to features.** The simulated feed sends irregular messages
per stock. At each minute, the market-wide imbalance adds up every stock's
latest message that day. A message counts only after it arrives, and nothing
carries over from the day before. A test changes all later messages and prices
and checks that no earlier feature moves.

## Why these tests

A second study isolates the shortcuts that this design avoids.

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

<details>
<summary>How the second study works</summary>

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

</details>

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.13
pip install -r requirements.txt
python -m pytest
python -m experiments.run_imbalance_study            # about 2 minutes
python -m experiments.run_study                      # about 5 minutes
```

Add `--quick --out /tmp/results` to either for a run of a few seconds. Seeds
are fixed, and the full runs rewrite the tables in `results/`.

## Layout

| Path | Contents |
|---|---|
| `imbalance/feed.py` | Simulated imbalance messages and index bars |
| `imbalance/features.py` | Market-wide features from raw messages |
| `imbalance/study.py` | Hypotheses, tests, Holm correction, one-time holdout |
| `validation/` | Day-level inference, walk-forward splits, search correction |
| `experiments/` | Both studies and their figures |
| `tests/` | Look-ahead, leakage and error-rate checks |

## Limitations

- The simulated feed is not fitted to a real one, so effect sizes and detection
  rates here say nothing about real imbalances.
- The planted effects were sized to be detectable with a year of data.
- Costs are a flat charge per round trip. There is no market impact.
- The simulators have no price jumps or bid-ask bounce.
- The search correction in the second study assumes daily P&L is symmetric
  around zero when there is no edge.

## References

- M. López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018 (purging and embargo).
- B. Phipson and G. Smyth, "Permutation P-values Should Never Be Zero," 2010.
- H. White, "A Reality Check for Data Snooping," *Econometrica*, 2000 (testing the best of many).
- S. Holm, "A Simple Sequentially Rejective Multiple Test Procedure," 1979.

MIT license. Developed by Nathan Exelbirt.
