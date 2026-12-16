# Edited manually.
"""Scoring: how good were the trades, and how good were the forecasts themselves."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def crps_samples(samples: np.ndarray, y: float) -> float:
    """Continuous ranked probability score of an ensemble (lower is better).

    CRPS = E|X - y| - 0.5 E|X - X'|, with the second term computed exactly from the
    sorted samples.
    """
    x = np.sort(np.asarray(samples, dtype=float))
    n = x.size
    term1 = np.abs(x - y).mean()
    i = np.arange(1, n + 1)
    term2 = ((2 * i - n - 1) * x).sum() / (n * n)
    return float(term1 - term2)


def spearman(a, b) -> float:
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(a.rank().corr(b.rank()))


def forecast_stats(records: list[dict]) -> dict:
    """Records hold p_up, median, q10, q90 (returns) and crps for each forecast, plus the realized return."""
    if not records:
        return {"forecasts": 0}
    df = pd.DataFrame(records)
    up = (df["realized"] > 0).astype(float)
    base = float(up.mean())
    brier = float(((df["p_up"] - up) ** 2).mean())
    brier_clim = float(((base - up) ** 2).mean())
    nonzero = df[(df["median"] != 0) & (df["realized"] != 0)]
    hit = float((np.sign(nonzero["median"]) == np.sign(nonzero["realized"])).mean()) if len(nonzero) else float("nan")
    bins = np.linspace(0, 1, 6)
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (df["p_up"] >= lo) & ((df["p_up"] < hi) if hi < 1 else (df["p_up"] <= hi))
        if m.any():
            cal.append({"p_up_bin": f"{lo:.1f}-{hi:.1f}", "count": int(m.sum()),
                        "mean_p_up": float(df.loc[m, "p_up"].mean()), "realized_up_rate": float(up[m].mean())})
    return {
        "forecasts": int(len(df)),
        "direction_hit_rate": hit,
        "rank_ic": spearman(df["median"], df["realized"]),
        "brier": brier,
        "brier_climatology": brier_clim,
        "brier_skill": 1 - brier / brier_clim if brier_clim > 0 else float("nan"),
        "coverage_80": float(((df["realized"] >= df["q10"]) & (df["realized"] <= df["q90"])).mean()),
        "mean_crps_pct": float(df["crps"].mean() * 100),
        "base_rate_up": base,
        "calibration": cal,
    }


def trade_stats(trades: list[dict]) -> dict:
    if not trades:
        return {"trades": 0}
    r = np.array([t["r_multiple"] for t in trades], dtype=float)
    pnl = np.array([t["pnl"] for t in trades], dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    pred = np.array([t.get("ev_r_pred", np.nan) for t in trades], dtype=float)
    return {
        "trades": int(len(trades)),
        "longs": int(sum(t["side"] == "LONG" for t in trades)),
        "shorts": int(sum(t["side"] == "SHORT" for t in trades)),
        "win_rate": float((pnl > 0).mean()),
        "avg_r": float(r.mean()),
        "median_r": float(np.median(r)),
        "best_r": float(r.max()),
        "worst_r": float(r.min()),
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.size else float("inf"),
        "net_pnl": float(pnl.sum()),
        "avg_bars_held": float(np.mean([t["bars_held"] for t in trades])),
        "predicted_ev_r": float(np.nanmean(pred)) if np.isfinite(pred).any() else float("nan"),
        "exits": {k: int(sum(t["exit_reason"] == k for t in trades)) for k in ("TARGET", "STOP", "TIME")},
    }


def equity_stats(equity: pd.Series, bars_per_year: float) -> dict:
    eq = equity.dropna()
    if len(eq) < 2:
        return {}
    rets = eq.pct_change().dropna()
    total = float(eq.iloc[-1] / eq.iloc[0] - 1)
    years = len(eq) / bars_per_year
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) if years > 0 and eq.iloc[-1] > 0 else float("nan")
    dd = eq / eq.cummax() - 1
    sd = float(rets.std())
    downside = float(rets[rets < 0].std())
    max_dd = float(dd.min())
    return {
        "total_return": total,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "sharpe": float(rets.mean() / sd * math.sqrt(bars_per_year)) if sd > 0 else 0.0,
        "sortino": float(rets.mean() / downside * math.sqrt(bars_per_year)) if downside > 0 else 0.0,
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 and np.isfinite(cagr) else float("nan"),
    }
