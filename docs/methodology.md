# Methodology

*This document describes the research approach, kept in sync with the
private project's methodology as it evolves. Specific findings/numbers
are illustrative placeholders until real (private) results are sanitized
down to what's safe to describe here — headline conclusions only, no
real data, no data that would let someone reverse-engineer the real
feed's statistical properties.*

## The problem

A naive fixed-threshold rule on order imbalance ("if imbalance exceeds X,
take a directional position") is easy to implement but discards
information: it treats a barely-over-threshold imbalance the same as an
extreme one, ignores how much time remains before the close, and ignores
whether the imbalance is a persistent signal or a fresh reversal.

## Research discipline

1. **Pre-registration.** Each research question states its hypothesis and
   test before results are examined, and that hypothesis section is never
   edited retroactively to match what was found — see the question-log
   convention in the private research repo.
2. **A real benchmark, not a strawman.** Every candidate model is compared
   against a faithful replication of the existing simple threshold rule,
   not against "doing nothing."
3. **Time-respecting cross-validation.** Standard k-fold CV shuffles rows,
   which leaks future information into training folds for time series.
   This project uses purged, embargoed walk-forward CV
   (`src/time_series_cv.py`) instead.
4. **A final untouched test set.** A block of the most recent data is held
   out and examined exactly once, after methodology is finalized on the
   development set — not used for any tuning decision.
5. **Robustness over prettiness.** Every promising result gets a block
   bootstrap confidence interval (not just a point estimate), a
   permutation/placebo test, and a per-year breakdown to check for
   regime-dependence before being treated as real.
6. **Economic, not just statistical, significance.** A statistically
   significant effect that doesn't survive realistic transaction costs
   isn't a tradeable edge.

## Status

Early stage — CV/validation harness and question-tracking framework are
built; empirical results are still in progress on the private research
side.
