"""
Validation for raw NYSE imbalance data files.

Schema as described (to be confirmed/adjusted once sample files are
reviewed):
    ticker       : str
    time         : timestamp (expected within ~2:00pm-4:00pm ET window)
    imbalance_side : {1, -1}   (1 = buy, -1 = sell)
    pair_off     : numeric (paired/matched shares at this timestamp)
    last_sale    : numeric (last trade price)
    flip_on      : {0, 1}      (1 if imbalance side changed vs. this
                                 ticker's prior timestamp, else 0)

This file has a real-data dependency in the sense that it encodes the real
schema, but contains no actual data values — safe to mirror into
public_portfolio_repo/ per GIT_WORKFLOW.md once finalized, since the
public repo's synthetic generator needs to produce data matching this same
shape.
"""

from __future__ import annotations

import pandas as pd

EXPECTED_COLUMNS = {
    "ticker": "object",
    "time": "datetime64[ns]",
    "imbalance_side": "int64",
    "pair_off": "float64",
    "last_sale": "float64",
    "flip_on": "int64",
}

MARKET_WINDOW_START = "14:00"
MARKET_WINDOW_END = "16:00"


class ValidationReport:
    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def ok(self) -> bool:
        return len(self.errors) == 0

    def __repr__(self) -> str:
        lines = [f"ValidationReport(ok={self.ok()})"]
        for e in self.errors:
            lines.append(f"  ERROR: {e}")
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        return "\n".join(lines)


def validate_imbalance_file(df: pd.DataFrame) -> ValidationReport:
    """Run structural + sanity checks on a raw imbalance dataframe."""
    report = ValidationReport()

    # --- structural checks ---
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        report.errors.append(f"Missing expected columns: {sorted(missing_cols)}")
        return report  # can't do much else without the columns

    extra_cols = set(df.columns) - set(EXPECTED_COLUMNS)
    if extra_cols:
        report.warnings.append(f"Unexpected extra columns present: {sorted(extra_cols)}")

    if not pd.api.types.is_datetime64_any_dtype(df["time"]):
        report.warnings.append(
            "`time` column is not parsed as datetime — parse before validation "
            "for the time-window check to run."
        )

    # --- value checks ---
    bad_side = ~df["imbalance_side"].isin([1, -1])
    if bad_side.any():
        report.errors.append(
            f"{bad_side.sum()} rows have imbalance_side outside {{1, -1}}."
        )

    bad_flip = ~df["flip_on"].isin([0, 1])
    if bad_flip.any():
        report.errors.append(f"{bad_flip.sum()} rows have flip_on outside {{0, 1}}.")

    if (df["pair_off"] < 0).any():
        report.errors.append("Negative pair_off values found.")

    if (df["last_sale"] <= 0).any():
        report.errors.append("Non-positive last_sale values found.")

    if df["ticker"].isna().any():
        report.errors.append("Null ticker values found.")

    dupes = df.duplicated(subset=["ticker", "time"]).sum()
    if dupes:
        report.warnings.append(
            f"{dupes} duplicate (ticker, time) rows — confirm whether this is "
            "expected (e.g. multiple updates within the same reported second)."
        )

    # --- time window check ---
    if pd.api.types.is_datetime64_any_dtype(df["time"]):
        times = df["time"].dt.time
        window_start = pd.to_datetime(MARKET_WINDOW_START).time()
        window_end = pd.to_datetime(MARKET_WINDOW_END).time()
        outside_window = ~times.between(window_start, window_end)
        if outside_window.any():
            report.warnings.append(
                f"{outside_window.sum()} rows fall outside the expected "
                f"{MARKET_WINDOW_START}-{MARKET_WINDOW_END} window."
            )

    # --- flip_on logic check (spot-checkable, not exhaustive) ---
    if {"ticker", "time", "imbalance_side", "flip_on"}.issubset(df.columns):
        df_sorted = df.sort_values(["ticker", "time"])
        prev_side = df_sorted.groupby("ticker")["imbalance_side"].shift(1)
        expected_flip = (df_sorted["imbalance_side"] != prev_side).astype("Int64")
        # First observation per ticker has no prior side — exclude from check.
        has_prior = prev_side.notna()
        mismatch = has_prior & (expected_flip != df_sorted["flip_on"])
        if mismatch.any():
            report.warnings.append(
                f"{mismatch.sum()} rows where flip_on doesn't match "
                "(side changed vs. prior timestamp for that ticker) — "
                "confirm this against the real flip_on definition before "
                "trusting the field, in case the definition is subtler "
                "than a simple side-change check."
            )

    return report


def load_and_validate(path: str) -> tuple[pd.DataFrame, ValidationReport]:
    df = pd.read_csv(path, parse_dates=["time"])
    report = validate_imbalance_file(df)
    return df, report


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python data_validation.py <path_to_csv>")
        sys.exit(1)

    df, report = load_and_validate(sys.argv[1])
    print(report)
