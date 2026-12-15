"""Technical indicators. Inputs are date-indexed DataFrames with open/high/low/close/volume
(split-adjusted levels, so they match tradeable prices) and close_adj (also dividend-
adjusted, used for returns and relative strength)."""
from __future__ import annotations

import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()],
                     axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Wilder ATR."""
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def total_return(df: pd.DataFrame, n: int) -> float:
    s = df["close_adj"]
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else float("nan")


def percentile_ranks(values: dict[str, float]) -> dict[str, float]:
    """0-100 rank of each value among all (NaNs excluded)."""
    s = pd.Series(values).dropna()
    if s.empty:
        return {}
    return (s.rank(pct=True) * 100).to_dict()


def adv_usd(df: pd.DataFrame, n: int = 20) -> float:
    w = df.iloc[-n:]
    return float((w["close"] * w["volume"]).mean())


def chandelier_stop(df: pd.DataFrame, n_atr: float, lookback: int = 22, atr_n: int = 20) -> float:
    """Trailing stop: highest high of the lookback minus n x ATR."""
    return float(df["high"].iloc[-lookback:].max() - n_atr * atr(df, atr_n).iloc[-1])
