"""
DeepOptions Gymnasium environment.

Expects a TRUE daily time series — one row per trading day — produced by
src.data.loader.get_target_dte_series(). Each row represents the ATM
option contract closest to target_dte for that calendar day.

State (10 floats):
    [log_return_5d,        5-day cumulative log return of underlying
     log_return_20d,       20-day cumulative log return
     iv_rank,              MID_IV normalised to [0,1] over rolling 252-day window
     realised_vol_20,      20-day realised vol (annualised), clipped to [0,1]
     dte_norm,             DTE / target_dte  (so 1.0 = exactly on target)
     c_delta,              call delta
     c_theta_norm,         daily theta / C_MID  (theta bleed as % of premium)
     c_vega_norm,          vega / C_MID
     spread_pct,           bid-ask spread / mid  (transaction cost proxy)
     position]             current position: 0=flat, 1=long call, -1=long put

Actions:
    0 = Hold
    1 = Buy Call   (open long call; ignored if already in position)
    2 = Buy Put    (open long put;  ignored if already in position)
    3 = Sell-to-Close (close any open position; ignored if flat)

Reward:
    Sharpe ratio of the last `reward_window` step-returns.
    Encourages consistent positive returns, not high-variance wins.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


class OptionsEnv(gym.Env):
    metadata = {"render_modes": []}

    HOLD       = 0
    BUY_CALL   = 1
    BUY_PUT    = 2
    SELL_CLOSE = 3

    def __init__(
        self,
        df: pd.DataFrame,
        initial_capital: float = 100_000.0,
        contract_multiplier: int = 100,
        transaction_cost_pct: float = 0.001,
        reward_window: int = 20,
        episode_length: int = 60,
        target_dte: int = 30,
        seed: Optional[int] = None,
    ):
        super().__init__()

        # Validate input — must be the single-row-per-day series
        required = {"QUOTE_DATE", "UNDERLYING_LAST", "DTE", "C_MID", "P_MID",
                    "C_DELTA", "C_GAMMA", "C_THETA", "C_VEGA", "MID_IV", "SPREAD_PCT"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"DataFrame is missing columns: {missing}. "
                "Pass the output of get_target_dte_series() — one row per trading day."
            )

        self.df = df.sort_values("QUOTE_DATE").reset_index(drop=True)
        self.dates = pd.to_datetime(self.df["QUOTE_DATE"].values)
        self.n = len(self.df)

        self.initial_capital = initial_capital
        self.multiplier = contract_multiplier
        self.tc_pct = transaction_cost_pct
        self.reward_window = reward_window
        self.episode_length = episode_length
        self.target_dte = target_dte

        # Pre-compute rolling IV percentile rank (252-day window)
        iv = self.df["MID_IV"].fillna(method="ffill").fillna(0.2)
        self._iv_rank = iv.rolling(252, min_periods=20).rank(pct=True).fillna(0.5).values

        # Pre-compute 5- and 20-day cumulative log returns on underlying
        log_ret = np.log(
            self.df["UNDERLYING_LAST"] / self.df["UNDERLYING_LAST"].shift(1)
        ).fillna(0).values
        self._cum_ret5  = pd.Series(log_ret).rolling(5,  min_periods=1).sum().values
        self._cum_ret20 = pd.Series(log_ret).rolling(20, min_periods=1).sum().values
        self._realised_vol = (
            pd.Series(log_ret).rolling(20, min_periods=5).std().fillna(0.15) * np.sqrt(252)
        ).clip(0, 1).values

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

        self._rng = np.random.default_rng(seed)
        self._step_returns: list[float] = []

        # Trade log — populated during rollout
        self.trade_log: list[dict] = []
        self.reset()

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Random start so each episode covers a different market regime
        max_start = max(0, self.n - self.episode_length - 1)
        self._cursor = int(self._rng.integers(20, max_start + 1))  # skip first 20 (warmup)
        self._end = self._cursor + self.episode_length

        self.capital = self.initial_capital
        self.position  = 0      # 0=flat, 1=long call, -1=long put
        self.entry_price  = 0.0
        self.entry_date   = None
        self._step_returns = []
        self.trade_log = []

        return self._observe(), {}

    def step(self, action: int):
        row = self.df.iloc[self._cursor]
        pnl = 0.0
        executed = False

        # ---- Execute action ----
        if action == self.BUY_CALL and self.position == 0:
            self.position    = 1
            self.entry_price = float(row["C_MID"])
            self.entry_date  = row["QUOTE_DATE"]
            cost = self.entry_price * self.multiplier * (1 + self.tc_pct)
            self.capital -= cost
            executed = True
            self.trade_log.append({
                "date": str(row["QUOTE_DATE"])[:10],
                "action": "BUY_CALL",
                "strike": float(row["STRIKE"]),
                "dte": int(row["DTE"]),
                "price": round(self.entry_price, 2),
            })

        elif action == self.BUY_PUT and self.position == 0:
            self.position    = -1
            self.entry_price = float(row["P_MID"])
            self.entry_date  = row["QUOTE_DATE"]
            cost = self.entry_price * self.multiplier * (1 + self.tc_pct)
            self.capital -= cost
            executed = True
            self.trade_log.append({
                "date": str(row["QUOTE_DATE"])[:10],
                "action": "BUY_PUT",
                "strike": float(row["STRIKE"]),
                "dte": int(row["DTE"]),
                "price": round(self.entry_price, 2),
            })

        elif action == self.SELL_CLOSE and self.position != 0:
            exit_price = float(row["C_MID"] if self.position == 1 else row["P_MID"])
            gross = exit_price * self.multiplier
            net   = gross * (1 - self.tc_pct)
            pnl   = net - self.entry_price * self.multiplier
            self.capital += self.entry_price * self.multiplier + pnl  # return cost basis + pnl
            executed = True
            self.trade_log.append({
                "date":   str(row["QUOTE_DATE"])[:10],
                "action": "SELL_CLOSE",
                "strike": float(row["STRIKE"]),
                "dte":    int(row["DTE"]),
                "price":  round(exit_price, 2),
                "pnl":    round(pnl, 2),
            })
            self.position = 0

        # Mark-to-market unrealised PnL for open positions (HOLD or no-op)
        elif self.position == 1:
            cur = float(row["C_MID"])
            pnl = (cur - self.entry_price) * self.multiplier

        elif self.position == -1:
            cur = float(row["P_MID"])
            pnl = (cur - self.entry_price) * self.multiplier

        # ---- Reward ----
        step_ret = pnl / self.initial_capital
        self._step_returns.append(step_ret)
        reward = self._sharpe_reward()

        # ---- Advance cursor ----
        self._cursor += 1
        terminated = self._cursor >= self._end

        # Force-close at episode end
        if terminated and self.position != 0:
            row_last = self.df.iloc[min(self._cursor, self.n - 1)]
            exit_price = float(row_last["C_MID"] if self.position == 1 else row_last["P_MID"])
            pnl_close = (exit_price - self.entry_price) * self.multiplier
            self.capital += self.entry_price * self.multiplier + pnl_close
            self.position = 0

        info = {
            "pnl": pnl,
            "capital": self.capital,
            "position": self.position,
            "date": str(row["QUOTE_DATE"])[:10],
        }

        return self._observe(), reward, terminated, False, info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _observe(self) -> np.ndarray:
        i = min(self._cursor, self.n - 1)
        row = self.df.iloc[i]

        c_mid = max(float(row["C_MID"]), 1e-6)
        theta = float(row.get("C_THETA", 0.0))
        vega  = float(row.get("C_VEGA",  0.0))

        obs = np.array([
            float(self._cum_ret5[i]),
            float(self._cum_ret20[i]),
            float(self._iv_rank[i]),
            float(self._realised_vol[i]),
            float(row["DTE"]) / self.target_dte,
            float(row.get("C_DELTA", 0.5)),
            theta / c_mid,                        # theta bleed as fraction of premium
            vega  / c_mid,                        # vega exposure as fraction of premium
            float(row.get("SPREAD_PCT", 0.02)),
            float(self.position),
        ], dtype=np.float32)

        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)

    def _sharpe_reward(self) -> float:
        window = self._returns_window()
        if len(window) < 2:
            return float(window[-1]) if window else 0.0
        mu    = np.mean(window)
        sigma = np.std(window) + 1e-8
        return float(mu / sigma)

    def _returns_window(self) -> list[float]:
        return self._step_returns[-self.reward_window:]

    def portfolio_value(self) -> float:
        """Current marked-to-market portfolio value."""
        if self.position == 0:
            return self.capital
        i = min(self._cursor, self.n - 1)
        row = self.df.iloc[i]
        cur = float(row["C_MID"] if self.position == 1 else row["P_MID"])
        unrealised = (cur - self.entry_price) * self.multiplier
        return self.capital + unrealised
