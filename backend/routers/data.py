"""
/api/data — dataset summary and sample endpoints.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from pathlib import Path
from fastapi import APIRouter, HTTPException, Query

router = APIRouter()


@router.get("/summary")
def data_summary(
    start: str = Query("2021-01-01"),
    end: str = Query("2021-03-31"),
):
    """Return basic summary stats for the loaded date range."""
    try:
        from src.data.loader import load_range, get_target_dte_series
        df = load_range(start=start, end=end)
        snap = get_target_dte_series(df)

        return {
            "rows": len(df),
            "daily_rows": len(snap),
            "date_start": str(df["QUOTE_DATE"].min().date()),
            "date_end": str(df["QUOTE_DATE"].max().date()),
            "trade_days": int(df["QUOTE_DATE"].nunique()),
            "underlying_min": round(float(df["UNDERLYING_LAST"].min()), 2),
            "underlying_max": round(float(df["UNDERLYING_LAST"].max()), 2),
            "mean_iv": round(float(df["C_IV"].mean()), 4),
            "mean_dte": round(float(df["DTE"].mean()), 1),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sample")
def data_sample(n: int = Query(20, le=200)):
    """Return n rows from the pre-built sample CSV."""
    try:
        import pandas as pd
        sample_path = Path(__file__).resolve().parents[2] / "data" / "sample" / "spy_atm_sample.csv"
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail="Sample not found — run setup.ipynb first")
        df = pd.read_csv(sample_path).head(n)
        return df.to_dict(orient="records")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
