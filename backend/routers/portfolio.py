"""
/api/portfolio — metrics, equity curve, and trade history from latest run artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

router = APIRouter()

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


@router.get("/state")
def portfolio_state():
    run_summary = _read_json(RESULTS / "run_summary.json")
    if not run_summary:
        return {
            "status": "no_run",
            "message": "No completed run found yet",
            "capital": 100_000.0,
            "position": "flat",
            "entry_price": None,
            "unrealised_pnl": 0.0,
            "total_pnl": 0.0,
            "n_trades": 0,
        }
    metrics = run_summary.get("metrics", {})
    return {
        "status": "ready",
        "run_id": run_summary.get("run_id"),
        "algorithm": run_summary.get("algo"),
        "capital": 100_000.0,
        "position": "flat",
        "entry_price": None,
        "unrealised_pnl": 0.0,
        "total_pnl": round(float(metrics.get("mean_episode_return", 0.0)) * 100_000.0, 2),
        "n_trades": run_summary.get("trade_count", 0),
    }


@router.get("/trades")
def trade_history(limit: int = Query(50, ge=1, le=1000)):
    trades = _read_json(RESULTS / "trade_log_latest.json")
    if not trades:
        return []
    return trades[-limit:]


@router.get("/equity")
def equity_curve():
    payload = _read_json(RESULTS / "equity_curve_data.json")
    if not payload:
        return {"series": [], "message": "No equity curve yet"}
    values = payload.get("values", [])
    series = [{"step": i, "portfolio_value": float(v)} for i, v in enumerate(values)]
    return {"series": series}


@router.get("/metrics")
def performance_metrics():
    run_summary = _read_json(RESULTS / "run_summary.json")
    metrics = _read_json(RESULTS / "eval_metrics.json")
    if not metrics:
        return {"status": "no_run", "message": "No metrics yet — run training first"}

    response = {
        "status": "ready",
        "run_id": run_summary.get("run_id") if run_summary else None,
        "algorithm": run_summary.get("algo") if run_summary else None,
        "mean_episode_return": metrics.get("mean_episode_return"),
        "std_episode_return": metrics.get("std_episode_return"),
        "sharpe_ratio": metrics.get("sharpe_ratio"),
        "max_drawdown": metrics.get("max_drawdown"),
        "win_rate": metrics.get("win_rate"),
        "mean_trades_per_ep": metrics.get("mean_trades_per_ep"),
        "n_episodes": metrics.get("n_episodes"),
        "buy_and_hold_return": metrics.get("buy_and_hold_return"),
        "excess_return": metrics.get("excess_return"),
    }
    return response


@router.get("/comparison")
def d2_vs_d3_comparison():
    payload = _read_json(RESULTS / "comparison_d2_vs_d3.json")
    if not payload:
        raise HTTPException(status_code=404, detail="No comparison artifact yet")
    return payload
