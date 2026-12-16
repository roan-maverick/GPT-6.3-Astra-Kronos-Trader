# Edited manually.
"""Walk-forward backtest.

At every forecast point t the engine sees only candles up to and including t. The trade,
if any, enters at the open of t+1 and is managed candle by candle on real data with fees,
slippage and gap fills. Every forecast is also scored against what really happened
(direction hit rate, RankIC, Brier skill, interval coverage, CRPS), whether or not it
led to a trade.

Forecasts are cached on disk, so a long Kronos run can be stopped and resumed, and the
same forecasts can be replayed with different rules or with GPT-6.3 Astra switched on.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .astra import AstraClient
from .data import bars_per_year, normalize
from .execution import check_exit, entry_fill, time_exit_fill, trade_pnl
from .forecast import BracketConfig, LONG, RegimeConfig
from .metrics import crps_samples
from .pipeline import evaluate
from .risk import position_size
from .strategy import PolicyConfig


@dataclass
class BacktestConfig:
    lookback: int = 512
    horizon: int = 24
    step: int = 6
    n_paths: int = 64
    initial_equity: float = 10_000.0
    risk_pct: float = 1.0
    max_leverage: float = 3.0
    fee_bps: float = 5.0
    slippage_bps: float = 2.0
    stop_atr: float = 1.5
    target_r: float = 2.0
    seed: int = 42
    blind: bool = True
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)

    @property
    def bracket(self) -> BracketConfig:
        return BracketConfig(stop_atr=self.stop_atr, target_r=self.target_r,
                             fee_bps=self.fee_bps, slippage_bps=self.slippage_bps)


@dataclass
class BacktestResult:
    symbol: str
    interval: str
    engine: str
    use_astra: bool
    config: dict
    start: str
    end: str
    trades: list
    equity: pd.DataFrame
    trading: dict
    performance: dict
    benchmark: dict
    forecasting: dict
    astra: dict
    forecast_points: list

    def summary(self) -> dict:
        return {
            "symbol": self.symbol, "interval": self.interval, "engine": self.engine, "astra": self.use_astra,
            "period": f"{self.start} to {self.end}",
            **{f"perf.{k}": v for k, v in self.performance.items()},
            **{f"bench.{k}": v for k, v in self.benchmark.items()},
            **{f"trades.{k}": v for k, v in self.trading.items() if k != "exits"},
            **{f"forecast.{k}": v for k, v in self.forecasting.items() if k != "calibration"},
            **{f"astra.{k}": v for k, v in self.astra.items()},
        }

    def save(self, out_dir: str | Path, name: str | None = None) -> dict:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        name = name or f"backtest_{self.symbol}_{self.interval}_{self.engine}{'_astra' if self.use_astra else ''}"
        payload = {k: v for k, v in asdict_safe(self).items() if k not in ("equity", "forecast_points")}
        (out / f"{name}.json").write_text(json.dumps(_clean(payload), indent=2))
        pd.DataFrame(self.trades).to_csv(out / f"{name}_trades.csv", index=False)
        self.equity.to_csv(out / f"{name}_equity.csv", index=False)
        from .dashboard import render_backtest_report

        (out / f"{name}.html").write_text(render_backtest_report(self))
        return {"json": out / f"{name}.json", "html": out / f"{name}.html", "trades": out / f"{name}_trades.csv"}


def asdict_safe(result: BacktestResult) -> dict:
    return {f: getattr(result, f) for f in result.__dataclass_fields__}


def _clean(obj):
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else round(obj, 6)
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return _clean(obj.item())
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


class ForecastCache:
    def __init__(self, directory: str | Path | None):
        self.dir = Path(directory) if directory else None

    def key(self, *parts) -> str:
        return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]

    def get(self, key: str) -> np.ndarray | None:
        if not self.dir:
            return None
        f = self.dir / f"{key}.npy"
        return np.load(f) if f.exists() else None

    def put(self, key: str, paths: np.ndarray) -> None:
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
            np.save(self.dir / f"{key}.npy", paths.astype(np.float32))


def engine_signature(engine) -> str:
    parts = [getattr(engine, "name", type(engine).__name__)]
    for attr in ("model_id", "tokenizer_id", "temperature", "top_p", "max_context", "window", "block"):
        if hasattr(engine, attr):
            parts.append(f"{attr}={getattr(engine, attr)}")
    return ",".join(parts)


def run_backtest(
    df: pd.DataFrame,
    engine,
    cfg: BacktestConfig | None = None,
    *,
    symbol: str,
    interval: str,
    astra: AstraClient | None = None,
    cache_dir: str | Path | None = ".cache/forecasts",
    start: str | pd.Timestamp | None = None,
    progress: bool = True,
) -> BacktestResult:
    cfg = cfg or BacktestConfig()
    df = normalize(df)
    n = len(df)
    ts = df["timestamps"]
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    first = cfg.lookback - 1
    if start is not None:
        first = max(first, int(ts.searchsorted(pd.Timestamp(start))))
    if first >= n - 2:
        raise ValueError(f"need more than lookback ({cfg.lookback}) + 2 candles; got {n}")

    cache = ForecastCache(cache_dir)
    sig = engine_signature(engine)
    use_astra = astra is not None and astra.configured
    rules = {"risk_per_trade_pct": cfg.risk_pct, "stop_atr": cfg.stop_atr, "target_r": cfg.target_r,
             "allowed_sides": [s for s, ok in (("LONG", cfg.policy.allow_long), ("SHORT", cfg.policy.allow_short)) if ok]}

    equity = cfg.initial_equity
    busy_until = -1
    trades: list[dict] = []
    records: list[dict] = []
    points: list[dict] = []
    astra_calls = approvals = 0
    astra_cost = 0.0
    points_idx = list(range(first, n - 1, cfg.step))
    t0 = time.time()

    for k, i in enumerate(points_idx):
        history = df.iloc[i - cfg.lookback + 1: i + 1]
        key = cache.key(sig, symbol, interval, ts.iloc[i].isoformat(), cfg.horizon, cfg.n_paths, cfg.lookback, cfg.seed)
        paths = cache.get(key)
        if paths is None:
            paths = engine.sample_paths(history, cfg.horizon, cfg.n_paths, interval=interval, seed=cfg.seed + i)
            cache.put(key, paths)

        flat = i >= busy_until
        signal = evaluate(
            history, paths, symbol=symbol, interval=interval, engine_name=engine.name,
            bracket=cfg.bracket, regime_cfg=cfg.regime, policy_cfg=cfg.policy,
            astra=astra if (use_astra and flat) else None, blind=cfg.blind, rules=rules,
        )
        fc = signal.forecast
        if i + cfg.horizon < n:
            term = paths[:, -1, 3] / c[i] - 1
            records.append({
                "p_up": fc.p_up, "median": float(np.median(term)),
                "q10": float(np.percentile(term, 10)), "q90": float(np.percentile(term, 90)),
                "realized": c[i + cfg.horizon] / c[i] - 1, "crps": crps_samples(term, c[i + cfg.horizon] / c[i] - 1),
            })
        points.append({"time": ts.iloc[i].isoformat(), "p_up": fc.p_up, "regime": fc.regime,
                       "action": signal.action, "quant_action": signal.policy.action})
        if signal.astra is not None:
            astra_calls += 1
            astra_cost += signal.astra.cost_usd
            approvals += int(signal.plan is not None)

        if flat and signal.plan is not None:
            trade = _simulate(df, i, signal, equity, cfg, o, h, l, c)
            if trade:
                trades.append(trade)
                equity += trade["pnl"]
                busy_until = trade["exit_index"]

        if progress and (k % 25 == 0 or k == len(points_idx) - 1):
            rate = (k + 1) / max(time.time() - t0, 1e-9)
            print(f"  [{k + 1}/{len(points_idx)}] {ts.iloc[i]}  trades={len(trades)}  equity={equity:,.2f}"
                  f"  ({rate:.2f} forecasts/s)", flush=True)

    curve = _equity_curve(df, first, trades, cfg.initial_equity, o, c)
    bpy = bars_per_year(interval)
    bench = curve["benchmark"]
    return BacktestResult(
        symbol=symbol, interval=interval, engine=engine.name, use_astra=use_astra,
        config=_clean({**{k: v for k, v in asdict(cfg).items() if k not in ("policy", "regime")},
                       "policy": asdict(cfg.policy), "regime": asdict(cfg.regime), "engine_signature": sig}),
        start=ts.iloc[first].isoformat(), end=ts.iloc[-1].isoformat(),
        trades=trades, equity=curve,
        trading=metrics.trade_stats(trades),
        performance=metrics.equity_stats(curve.set_index("timestamps")["equity"], bpy),
        benchmark=metrics.equity_stats(bench.set_axis(curve["timestamps"]), bpy),
        forecasting=metrics.forecast_stats(records),
        astra={"enabled": use_astra, "calls": astra_calls, "approved": approvals, "cost_usd": round(astra_cost, 4)},
        forecast_points=points,
    )


def _simulate(df, i, signal, equity, cfg, o, h, l, c) -> dict | None:
    n = len(df)
    plan = signal.plan
    side, d = plan.side, (1.0 if plan.side == LONG else -1.0)
    entry = entry_fill(side, o[i + 1], cfg.slippage_bps)
    if (entry - plan.stop) * d <= 0 or (plan.target - entry) * d <= 0:
        return None  # gapped through a level before entry
    qty = position_size(equity, cfg.risk_pct * plan.size_multiplier, entry, plan.stop)
    qty = min(qty, equity * cfg.max_leverage / entry)
    if qty <= 0:
        return None
    last = min(i + plan.horizon_bars, n - 1)
    reason, fill, j = "TIME", None, last
    for j in range(i + 1, last + 1):
        hit = check_exit(side, plan.stop, plan.target, o[j], h[j], l[j], cfg.slippage_bps)
        if hit:
            reason, fill = hit
            break
    if fill is None:
        reason, fill, j = "TIME", time_exit_fill(side, c[last], cfg.slippage_bps), last
    pnl, fees = trade_pnl(side, qty, entry, fill, cfg.fee_bps)
    ts = df["timestamps"]
    return {
        "entry_time": ts.iloc[i + 1].isoformat(), "exit_time": ts.iloc[j].isoformat(),
        "entry_index": i + 1, "exit_index": j, "side": side,
        "entry": entry, "exit": fill, "stop": plan.stop, "target": plan.target, "qty": qty,
        "pnl": pnl, "fees": fees, "r_multiple": pnl / (qty * abs(entry - plan.stop)),
        "exit_reason": reason, "bars_held": j - i,
        "ev_r_pred": plan.ev_r_net, "p_target_pred": plan.p_target, "confidence": plan.confidence,
        "size_multiplier": plan.size_multiplier, "source": plan.source,
        "regime": signal.forecast.regime, "p_up": signal.forecast.p_up,
        "astra_thesis": signal.astra.thesis if signal.astra else "",
    }


def _equity_curve(df, first, trades, initial, o, c) -> pd.DataFrame:
    n = len(df)
    eq = np.full(n, np.nan)
    cash = initial
    by_entry = {t["entry_index"]: t for t in trades}
    open_t = None
    for b in range(first, n):
        if open_t is None and b in by_entry:
            open_t = by_entry[b]
        mark = cash
        if open_t is not None:
            d = 1.0 if open_t["side"] == LONG else -1.0
            if b >= open_t["exit_index"]:
                cash += open_t["pnl"]
                mark = cash
                open_t = None
            else:
                mark = cash + (c[b] - open_t["entry"]) * d * open_t["qty"]
        eq[b] = mark
    out = pd.DataFrame({"timestamps": df["timestamps"], "equity": eq, "close": c})
    out = out.iloc[first:].reset_index(drop=True)
    out["benchmark"] = initial * out["close"] / out["close"].iloc[0]
    return out
