"""
/api/portfolio — current position and trade history.
"""

from fastapi import APIRouter

router = APIRouter()

# Stub — will be populated from the running OptionsEnv during training
_portfolio = {
    "capital": 100_000.0,
    "position": "flat",
    "entry_price": None,
    "unrealised_pnl": 0.0,
    "total_pnl": 0.0,
    "n_trades": 0,
}

_trades: list[dict] = []


@router.get("/state")
def portfolio_state():
    return _portfolio


@router.get("/trades")
def trade_history(limit: int = 50):
    return _trades[-limit:]


@router.get("/metrics")
def performance_metrics():
    """Return backtest performance metrics (populated after training)."""
    import numpy as np
    if not _trades:
        return {"message": "No trades yet — run training first"}

    pnls = [t["pnl"] for t in _trades if "pnl" in t]
    rets = np.array(pnls) / 100_000.0
    sharpe = float(np.mean(rets) / (np.std(rets) + 1e-8)) * np.sqrt(252)
    cum = np.cumsum(pnls)
    drawdown = float(np.min(cum - np.maximum.accumulate(cum)))
    win_rate = float(np.mean([p > 0 for p in pnls]))

    return {
        "cumulative_pnl": round(float(np.sum(pnls)), 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown": round(drawdown, 2),
        "win_rate": round(win_rate, 3),
        "n_trades": len(pnls),
    }
