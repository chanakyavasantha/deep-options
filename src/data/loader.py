"""
OptionsDX data loader.

Loads SPY EOD options data from the extracted OptionsDX .txt files.
Each file covers one calendar month; rows are one option contract per
(quote_date, expiry, strike) triple.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Columns emitted by OptionsDX that we actually use
_KEEP = [
    "QUOTE_DATE",
    "UNDERLYING_LAST",
    "EXPIRE_DATE",
    "DTE",
    "C_DELTA", "C_GAMMA", "C_VEGA", "C_THETA",
    "C_IV", "C_BID", "C_ASK", "C_VOLUME",
    "STRIKE",
    "P_BID", "P_ASK", "P_VOLUME",
    "P_DELTA", "P_GAMMA", "P_VEGA", "P_THETA",
    "P_IV",
    "STRIKE_DISTANCE_PCT",
]

_DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def _find_txt_files(data_dir: Path) -> list[Path]:
    pattern = str(data_dir / "**" / "spy_eod_*.txt")
    files = sorted(glob.glob(pattern, recursive=True))
    return [Path(f) for f in files]


def _parse_size_col(series: pd.Series) -> pd.Series:
    """'11 x 23' → take the bid side (first number) as float."""
    return (
        series.astype(str)
        .str.split(r"\s*x\s*", regex=True)
        .str[0]
        .replace("", np.nan)
        .astype(float)
    )


def load_month(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        skipinitialspace=True,
        on_bad_lines="skip",
        low_memory=False,
    )
    df.columns = df.columns.str.strip().str.replace(r"[\[\]]", "", regex=True)

    # Parse size columns that look like "11 x 23"
    for col in ("C_SIZE", "P_SIZE"):
        if col in df.columns:
            df[col] = _parse_size_col(df[col])

    # Keep only the columns we need (ignore missing ones gracefully)
    keep = [c for c in _KEEP if c in df.columns]
    df = df[keep].copy()

    # Parse dates
    df["QUOTE_DATE"] = pd.to_datetime(df["QUOTE_DATE"].astype(str).str.strip(), errors="coerce")
    df["EXPIRE_DATE"] = pd.to_datetime(df["EXPIRE_DATE"].astype(str).str.strip(), errors="coerce")

    # Numeric coercion
    numeric_cols = [c for c in df.columns if c not in ("QUOTE_DATE", "EXPIRE_DATE")]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    return df.dropna(subset=["QUOTE_DATE", "UNDERLYING_LAST", "STRIKE"])


def load_range(
    start: str = "2020-01-01",
    end: str = "2023-12-31",
    data_dir: Optional[Path] = None,
    dte_min: int = 7,
    dte_max: int = 60,
    moneyness_pct: float = 0.10,
) -> pd.DataFrame:
    """
    Load all monthly files whose dates fall in [start, end] and apply
    initial filters to keep a tractable subset:
      - DTE between dte_min and dte_max
      - Strike within moneyness_pct of the underlying (near-ATM)

    Parameters
    ----------
    start, end : str  — ISO date strings
    data_dir   : Path — override the default data/ directory
    dte_min/max: filter on days-to-expiry
    moneyness_pct: keep |STRIKE_DISTANCE_PCT| <= this value
    """
    data_dir = data_dir or _DATA_ROOT
    files = _find_txt_files(data_dir)
    if not files:
        raise FileNotFoundError(f"No spy_eod_*.txt files found under {data_dir}")

    t0 = pd.Timestamp(start)
    t1 = pd.Timestamp(end)

    frames: list[pd.DataFrame] = []
    for f in files:
        # Quick filename date check to skip obviously out-of-range files
        stem = f.stem  # e.g. spy_eod_202101
        try:
            month_ts = pd.Timestamp(stem[-6:] + "01")
        except Exception:
            month_ts = t0  # can't tell — include it

        if month_ts < t0.replace(day=1) or month_ts > t1:
            continue

        df = load_month(f)
        frames.append(df)

    if not frames:
        raise ValueError(f"No data loaded for range {start} → {end}")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[
        (combined["QUOTE_DATE"] >= t0) & (combined["QUOTE_DATE"] <= t1)
    ]

    # DTE filter
    if "DTE" in combined.columns:
        combined = combined[
            (combined["DTE"] >= dte_min) & (combined["DTE"] <= dte_max)
        ]

    # Near-ATM filter
    if "STRIKE_DISTANCE_PCT" in combined.columns:
        combined = combined[
            combined["STRIKE_DISTANCE_PCT"].abs() <= moneyness_pct
        ]

    combined = combined.sort_values(["QUOTE_DATE", "EXPIRE_DATE", "STRIKE"]).reset_index(drop=True)
    return combined


def get_daily_atm_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse to one row per (quote_date, expiry) by selecting the
    contract closest to ATM (minimum |STRIKE_DISTANCE_PCT|).
    Kept for EDA use. Use get_target_dte_series() for RL training.
    """
    idx = (
        df.groupby(["QUOTE_DATE", "EXPIRE_DATE"])["STRIKE_DISTANCE_PCT"]
        .apply(lambda s: s.abs().idxmin())
    )
    snapshot = df.loc[idx.values].copy()
    snapshot["MID_IV"] = (snapshot["C_IV"] + snapshot["P_IV"]) / 2
    snapshot["C_MID"] = (snapshot["C_BID"] + snapshot["C_ASK"]) / 2
    snapshot["P_MID"] = (snapshot["P_BID"] + snapshot["P_ASK"]) / 2
    return snapshot.reset_index(drop=True)


def get_target_dte_series(
    df: pd.DataFrame,
    target_dte: int = 30,
    moneyness_pct: float = 0.05,
) -> pd.DataFrame:
    """
    Build a TRUE daily time series: exactly one row per trading day.

    For each QUOTE_DATE, selects the single option contract whose DTE is
    closest to `target_dte` AND whose strike is closest to ATM.
    This eliminates the multi-expiry ambiguity so that row i+1 is always
    the next calendar trading day — making lookback windows meaningful.

    Parameters
    ----------
    df         : output of load_range()
    target_dte : aim for contracts with this many days to expiry (default 30)
    moneyness_pct : pre-filter to strikes within this % of spot (default 5%)

    Returns
    -------
    DataFrame with one row per QUOTE_DATE, sorted ascending, with added
    columns: C_MID, P_MID, MID_IV, SPREAD_PCT, LOG_RETURN, REALISED_VOL_20.
    """
    # Pre-filter to near-ATM to avoid selecting deep ITM/OTM
    sub = df[df["STRIKE_DISTANCE_PCT"].abs() <= moneyness_pct].copy()

    # Score each row: how close is its DTE to target_dte?
    sub["_dte_dist"] = (sub["DTE"] - target_dte).abs()

    # For each date, pick the row with smallest DTE distance;
    # break ties by smallest |STRIKE_DISTANCE_PCT|
    sub = sub.sort_values(["QUOTE_DATE", "_dte_dist", "STRIKE_DISTANCE_PCT"])
    daily = sub.groupby("QUOTE_DATE", as_index=False).first()
    daily = daily.drop(columns=["_dte_dist"])

    # Derived columns used by OptionsEnv
    daily["C_MID"] = (daily["C_BID"] + daily["C_ASK"]) / 2
    daily["P_MID"] = (daily["P_BID"] + daily["P_ASK"]) / 2
    daily["MID_IV"] = (daily["C_IV"].fillna(0) + daily["P_IV"].fillna(0)) / 2

    # Bid-ask spread as % of mid (transaction cost proxy)
    daily["SPREAD_PCT"] = (daily["C_ASK"] - daily["C_BID"]) / daily["C_MID"].replace(0, np.nan)

    # Daily log return of the underlying
    daily = daily.sort_values("QUOTE_DATE").reset_index(drop=True)
    daily["LOG_RETURN"] = np.log(
        daily["UNDERLYING_LAST"] / daily["UNDERLYING_LAST"].shift(1)
    )

    # 20-day realised volatility (annualised)
    daily["REALISED_VOL_20"] = (
        daily["LOG_RETURN"].rolling(20).std() * np.sqrt(252)
    )

    return daily.reset_index(drop=True)
