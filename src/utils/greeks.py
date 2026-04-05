"""
Black-Scholes Greeks — used as a fallback when OptionsDX fields are NaN.
All functions assume European options on a non-dividend-paying asset.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float):
    if T <= 0 or sigma <= 0:
        return np.nan, np.nan
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    if np.isnan(d1):
        return max(0.0, S - K) if option_type == "call" else max(0.0, K - S)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    d1, _ = _d1_d2(S, K, T, r, sigma)
    if np.isnan(d1):
        return 1.0 if option_type == "call" else -1.0
    return norm.cdf(d1) if option_type == "call" else norm.cdf(d1) - 1


def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    d1, _ = _d1_d2(S, K, T, r, sigma)
    if np.isnan(d1):
        return 0.0
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def theta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    if np.isnan(d1):
        return 0.0
    term1 = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if option_type == "call":
        return (term1 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    return (term1 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365


def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    d1, _ = _d1_d2(S, K, T, r, sigma)
    if np.isnan(d1):
        return 0.0
    return S * norm.pdf(d1) * np.sqrt(T) / 100  # per 1% IV change


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    tol: float = 1e-6,
    max_iter: int = 200,
) -> float:
    """Newton-Raphson IV solver. Returns NaN if it fails to converge."""
    if T <= 0 or market_price <= 0:
        return np.nan
    sigma = 0.2  # initial guess
    for _ in range(max_iter):
        price = bs_price(S, K, T, r, sigma, option_type)
        v = vega(S, K, T, r, sigma) * 100  # undo the /100 in vega()
        if abs(v) < 1e-10:
            break
        sigma -= (price - market_price) / v
        if sigma <= 0:
            sigma = 1e-6
        if abs(price - market_price) < tol:
            return sigma
    return np.nan


def fill_missing_greeks(df, r: float = 0.05):
    """
    Vectorised fallback: for rows where C_IV or C_DELTA is NaN,
    recompute from Black-Scholes using UNDERLYING_LAST, STRIKE, DTE.
    Operates in-place and returns the DataFrame.
    """
    import pandas as pd

    mask = df["C_IV"].isna() | (df["C_IV"] == 0)
    if not mask.any():
        return df

    sub = df.loc[mask].copy()
    S = sub["UNDERLYING_LAST"].values
    K = sub["STRIKE"].values
    T = (sub["DTE"].values / 365.0).clip(1 / 365)
    mid = ((sub["C_BID"].fillna(0) + sub["C_ASK"].fillna(0)) / 2).values

    iv = np.array([
        implied_volatility(mid[i], S[i], K[i], T[i], r)
        for i in range(len(sub))
    ])
    iv = np.where(np.isnan(iv), 0.2, iv)

    df.loc[mask, "C_IV"] = iv
    df.loc[mask, "C_DELTA"] = np.array([delta(S[i], K[i], T[i], r, iv[i]) for i in range(len(sub))])
    df.loc[mask, "C_GAMMA"] = np.array([gamma(S[i], K[i], T[i], r, iv[i]) for i in range(len(sub))])
    df.loc[mask, "C_THETA"] = np.array([theta(S[i], K[i], T[i], r, iv[i]) for i in range(len(sub))])
    df.loc[mask, "C_VEGA"] = np.array([vega(S[i], K[i], T[i], r, iv[i]) for i in range(len(sub))])
    return df
