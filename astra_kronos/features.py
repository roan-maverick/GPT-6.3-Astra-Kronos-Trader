# Edited manually.
"""Classic indicators computed from the history. They give GPT-6.3 Astra context
that the forecast alone does not carry (where price sits, how stretched it is)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / length, adjust=False).mean()  # Wilder smoothing


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0)


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff().dropna()


def context(df: pd.DataFrame) -> dict:
    """A compact snapshot of the market at the last closed candle."""
    close = df["close"]
    last = float(close.iloc[-1])
    a = float(atr(df).iloc[-1])
    e20, e50 = float(ema(close, 20).iloc[-1]), float(ema(close, 50).iloc[-1])
    e200 = float(ema(close, 200).iloc[-1]) if len(df) >= 200 else float("nan")
    if not np.isnan(e200) and e20 > e50 > e200:
        stack = "BULLISH"
    elif not np.isnan(e200) and e20 < e50 < e200:
        stack = "BEARISH"
    else:
        stack = "MIXED"
    vol_avg = float(df["volume"].tail(20).mean())
    n = min(24, len(df) - 1)
    return {
        "last_close": last,
        "atr": a,
        "atr_pct": a / last * 100 if last else None,
        "ema_20": e20,
        "ema_50": e50,
        "ema_200": None if np.isnan(e200) else e200,
        "ema_stack": stack,
        "distance_from_ema20_atr": (last - e20) / a if a else None,
        "rsi_14": float(rsi(close).iloc[-1]),
        "change_last_24_bars_pct": (last / float(close.iloc[-1 - n]) - 1) * 100 if n > 0 else 0.0,
        "relative_volume": float(df["volume"].iloc[-1]) / vol_avg if vol_avg > 0 else None,
        "range_high_100": float(df["high"].tail(100).max()),
        "range_low_100": float(df["low"].tail(100).min()),
    }
