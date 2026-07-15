# NYSE Imbalance → SPY Close-Return Research (Methodology Demo)

A research framework for testing whether order-imbalance signals carry
statistically robust, economically meaningful predictive power for equity
index returns into the market close — built with an emphasis on avoiding
the usual ways this kind of analysis fools itself (look-ahead bias,
overfitting, multiple-testing inflation, regime-dependent "edges" that are
really just noise).

**This repo contains methodology and architecture only.** All data here
is synthetic (`data/synthetic/`), generated to match the shape of a real
proprietary feed without encoding any of its actual statistical
properties. See `docs/methodology.md` for the real research write-up.

## Why this exists

Most retail/naive backtests of intraday signals fail for boring,
avoidable reasons: leakage from using future information, cross-validation
schemes that don't respect time ordering, p-hacking across too many
parameter choices, and reporting backtest Sharpe without transaction
costs. This project's core contribution isn't a specific trading signal —
it's a CV/validation harness (`src/time_series_cv.py`) and a set of
robustness checks (`src/stats_helpers.py`) designed specifically to catch
those failure modes in intraday financial data, plus the discipline of
pre-registering hypotheses before looking at results (see
`docs/methodology.md`).

## Layout

- `src/time_series_cv.py` — purged, embargoed walk-forward CV. Standard
  k-fold leaks on this kind of data; this doesn't.
- `src/stats_helpers.py` — block bootstrap CIs, permutation tests, and a
  placebo-shuffle test for validating a strategy's P&L isn't just noise.
- `src/data_validation.py` — schema/sanity checks for imbalance-shaped
  data.
- `src/synthetic_imbalance_generator.py` — generates the demo dataset in
  `data/synthetic/`.
- `docs/methodology.md` — the actual research approach and findings
  write-up (kept current as the real, private research progresses —
  numbers here are illustrative, not the real results).

## Running the demo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/synthetic_imbalance_generator.py   # regenerate demo data
```
