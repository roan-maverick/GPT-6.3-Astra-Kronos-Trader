# Edited manually.
"""Turn sampled futures into decision-ready statistics.

Given N sampled paths of the next H candles, this module measures:

* the forecast cone: percentiles of the close at every future step
* P(up): the share of paths that finish above the last close
* agreement, signal-to-noise and volatility ratio, which classify the regime
* for a long and a short bracket (ATR stop, R-multiple target): the probability of
  hitting the target first, the stop first or neither, and the expected value in R
  after fees and slippage, measured path by path, candle by candle

Stops are checked before targets inside the same candle, so the estimates are
conservative.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import features
from .data import future_timestamps

LONG, SHORT = "LONG", "SHORT"
TRENDING_UP, TRENDING_DOWN, CHOPPY, VOLATILE = "TRENDING_UP", "TRENDING_DOWN", "CHOPPY", "VOLATILE"
QUANTILES = (5, 10, 25, 50, 75, 90, 95)
CONE = (10, 25, 50, 75, 90)


@dataclass
class RegimeConfig:
    trend_prob: float = 0.62      # share of paths that must agree on the direction
    min_snr: float = 0.25         # |mean log return| / std across paths
    volatile_ratio: float = 1.6   # forecast volatility / realized volatility


@dataclass
class BracketConfig:
    stop_atr: float = 1.5         # stop distance in ATR
    target_r: float = 2.0         # target distance in R (multiples of the stop distance)
    fee_bps: float = 5.0          # per side, in basis points of notional
    slippage_bps: float = 2.0     # per side


@dataclass
class TradeOutlook:
    side: str
    entry: float
    stop: float
    target: float
    risk: float
    target_r: float
    p_target: float
    p_stop: float
    p_time: float
    p_one_r: float
    ev_r: float
    cost_r: float
    ev_r_net: float
    mfe_atr_p50: float
    mae_atr_p50: float
    median_bars_to_target: float | None


@dataclass
class Forecast:
    symbol: str
    interval: str
    as_of: str
    horizon: int
    n_paths: int
    engine: str
    last_close: float
    atr: float
    p_up: float
    expected_return_pct: float
    median_return_pct: float
    quantiles_pct: dict
    agreement: float
    snr: float
    forecast_vol_pct: float
    hist_vol_pct: float
    vol_ratio: float
    regime: str
    expected_high_p90: float
    expected_low_p10: float
    cone: list
    sample_paths: list
    long: TradeOutlook
    short: TradeOutlook
    context: dict = field(default_factory=dict)

    @property
    def p_down(self) -> float:
        return 1.0 - self.p_up

    def outlook(self, side: str) -> TradeOutlook:
        return self.long if side == LONG else self.short

    def to_dict(self, include_paths: bool = True) -> dict:
        d = asdict(self)
        if not include_paths:
            d.pop("sample_paths")
        return d

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_round(self.to_dict()), indent=2))
        return path


def _first_hit(mask: np.ndarray) -> np.ndarray:
    """Index of the first True along the last axis, or the axis length when none."""
    any_hit = mask.any(axis=1)
    return np.where(any_hit, mask.argmax(axis=1), mask.shape[1])


def bracket_outlook(paths: np.ndarray, side: str, entry: float, stop: float, target: float,
                    atr: float, cost_bps: float = 0.0) -> TradeOutlook:
    """Simulate a bracket order on every sampled path."""
    horizon = paths.shape[1]
    hi, lo, cl = paths[..., 1], paths[..., 2], paths[..., 3]
    d = 1.0 if side == LONG else -1.0
    risk = abs(entry - stop)
    if risk <= 0:
        raise ValueError("stop must differ from entry")
    target_r = abs(target - entry) / risk
    one_r = entry + d * risk
    if side == LONG:
        stop_hit, tgt_hit, one_hit = lo <= stop, hi >= target, hi >= one_r
        mfe, mae = hi.max(axis=1) - entry, entry - lo.min(axis=1)
    else:
        stop_hit, tgt_hit, one_hit = hi >= stop, lo <= target, lo <= one_r
        mfe, mae = entry - lo.min(axis=1), hi.max(axis=1) - entry

    t_stop, t_tgt, t_one = _first_hit(stop_hit), _first_hit(tgt_hit), _first_hit(one_hit)
    stopped = (t_stop < horizon) & (t_stop <= t_tgt)          # a tie counts as a stop
    targeted = (t_tgt < horizon) & (t_tgt < t_stop)
    timed = ~(stopped | targeted)
    r_time = (cl[:, -1] - entry) * d / risk
    r = np.where(stopped, -1.0, np.where(targeted, target_r, r_time))

    cost_r = 2 * cost_bps / 1e4 * entry / risk
    ev = float(r.mean())
    bars = t_tgt[targeted]
    return TradeOutlook(
        side=side, entry=entry, stop=stop, target=target, risk=risk, target_r=target_r,
        p_target=float(targeted.mean()), p_stop=float(stopped.mean()), p_time=float(timed.mean()),
        p_one_r=float(((t_one < horizon) & (t_one < t_stop)).mean()),
        ev_r=ev, cost_r=cost_r, ev_r_net=ev - cost_r,
        mfe_atr_p50=float(np.median(mfe) / atr) if atr else 0.0,
        mae_atr_p50=float(np.median(mae) / atr) if atr else 0.0,
        median_bars_to_target=float(np.median(bars) + 1) if bars.size else None,
    )


def classify_regime(p_up: float, snr: float, vol_ratio: float, cfg: RegimeConfig) -> str:
    if vol_ratio >= cfg.volatile_ratio:
        return VOLATILE
    if p_up >= cfg.trend_prob and snr >= cfg.min_snr:
        return TRENDING_UP
    if p_up <= 1 - cfg.trend_prob and snr >= cfg.min_snr:
        return TRENDING_DOWN
    return CHOPPY


def analyze(
    history: pd.DataFrame,
    paths: np.ndarray,
    *,
    symbol: str,
    interval: str,
    engine: str,
    bracket: BracketConfig | None = None,
    regime_cfg: RegimeConfig | None = None,
    keep_paths: int = 30,
) -> Forecast:
    bracket = bracket or BracketConfig()
    regime_cfg = regime_cfg or RegimeConfig()
    n, horizon = paths.shape[0], paths.shape[1]
    last = float(history["close"].iloc[-1])
    atr = float(features.atr(history).iloc[-1])
    closes = paths[..., 3]

    log_term = np.log(closes[:, -1] / last)
    term = closes[:, -1] / last - 1
    p_up = float((term > 0).mean())
    sd = float(log_term.std())
    snr = float(abs(log_term.mean()) / sd) if sd > 0 else 0.0
    hist_lr = features.log_returns(history["close"].tail(500))
    hist_vol = float(hist_lr.std() * np.sqrt(horizon)) if len(hist_lr) > 2 else 0.0
    vol_ratio = sd / hist_vol if hist_vol > 0 else 1.0

    future = future_timestamps(history["timestamps"].iloc[-1], interval, horizon)
    pct = np.percentile(closes, CONE, axis=0)
    cone = [
        {"step": i + 1, "time": future.iloc[i].isoformat(), **{f"p{q}": float(pct[k, i]) for k, q in enumerate(CONE)}}
        for i in range(horizon)
    ]

    risk = bracket.stop_atr * atr
    cost = bracket.fee_bps + bracket.slippage_bps
    long = bracket_outlook(paths, LONG, last, last - risk, last + bracket.target_r * risk, atr, cost)
    short = bracket_outlook(paths, SHORT, last, last + risk, last - bracket.target_r * risk, atr, cost)

    rng = np.random.default_rng(0)
    keep = rng.choice(n, size=min(keep_paths, n), replace=False)
    return Forecast(
        symbol=symbol, interval=interval, as_of=pd.Timestamp(history["timestamps"].iloc[-1]).isoformat(),
        horizon=horizon, n_paths=n, engine=engine, last_close=last, atr=atr,
        p_up=p_up,
        expected_return_pct=float(term.mean() * 100),
        median_return_pct=float(np.median(term) * 100),
        quantiles_pct={f"q{q:02d}": float(v * 100) for q, v in zip(QUANTILES, np.percentile(term, QUANTILES))},
        agreement=abs(2 * p_up - 1), snr=snr,
        forecast_vol_pct=sd * 100, hist_vol_pct=hist_vol * 100, vol_ratio=float(vol_ratio),
        regime=classify_regime(p_up, snr, vol_ratio, regime_cfg),
        expected_high_p90=float(np.percentile(paths[..., 1].max(axis=1), 90)),
        expected_low_p10=float(np.percentile(paths[..., 2].min(axis=1), 10)),
        cone=cone,
        sample_paths=[[float(x) for x in closes[i]] for i in keep],
        long=long, short=short,
        context=features.context(history),
    )


def _round(obj, nd: int = 6):
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return None
        return float(f"{obj:.{nd}g}")
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, nd) for v in obj]
    return obj


def astra_packet(fc: Forecast, history: pd.DataFrame, candidate: dict | None, *, blind: bool = False,
                 recent: int = 12, rules: dict | None = None) -> dict:
    """The compact JSON that GPT-6.3 Astra reads.

    blind=True rebases every price to 100 and hides the symbol and dates, so the model
    cannot recognise a historical period it may remember. Use it for backtests.
    """
    scale = 100.0 / fc.last_close if blind else 1.0
    px = lambda x: None if x is None else x * scale  # noqa: E731

    def outlook(o: TradeOutlook) -> dict:
        return {
            "entry": px(o.entry), "stop": px(o.stop), "target": px(o.target), "target_r": o.target_r,
            "p_target_first": o.p_target, "p_stop_first": o.p_stop, "p_neither": o.p_time,
            "p_plus_1r_before_stop": o.p_one_r, "ev_r_net": o.ev_r_net, "cost_r": o.cost_r,
            "median_favorable_excursion_atr": o.mfe_atr_p50, "median_adverse_excursion_atr": o.mae_atr_p50,
            "median_bars_to_target": o.median_bars_to_target,
        }

    ctx = dict(fc.context)
    for k in ("last_close", "atr", "ema_20", "ema_50", "ema_200", "range_high_100", "range_low_100"):
        if ctx.get(k) is not None:
            ctx[k] = ctx[k] * scale
    vol_avg = float(history["volume"].tail(50).mean()) or 1.0
    candles = [
        [px(float(r.open)), px(float(r.high)), px(float(r.low)), px(float(r.close)), float(r.volume) / vol_avg]
        for r in history.tail(recent).itertuples()
    ]
    steps = sorted({max(1, fc.horizon // 4), max(1, fc.horizon // 2), fc.horizon})
    cand = None
    if candidate:
        cand = dict(candidate)
        for k in ("entry", "stop", "target"):
            if cand.get(k) is not None:
                cand[k] = cand[k] * scale
    return _round({
        "schema": "astra-kronos/forecast-v1",
        "asset": "ASSET (anonymized)" if blind else fc.symbol,
        "interval": fc.interval,
        "as_of": "T0" if blind else fc.as_of,
        "price_scale": "rebased: last close = 100" if blind else "raw",
        "forecaster": {"engine": fc.engine, "paths": fc.n_paths, "horizon_bars": fc.horizon},
        "distribution": {
            "p_up": fc.p_up, "agreement": fc.agreement, "signal_to_noise": fc.snr,
            "expected_return_pct": fc.expected_return_pct, "median_return_pct": fc.median_return_pct,
            "terminal_return_quantiles_pct": fc.quantiles_pct,
            "forecast_vol_pct": fc.forecast_vol_pct, "realized_vol_pct_same_horizon": fc.hist_vol_pct,
            "vol_ratio": fc.vol_ratio, "regime": fc.regime,
            "range_high_p90": px(fc.expected_high_p90), "range_low_p10": px(fc.expected_low_p10),
            "cone": [{"step": c["step"], "p10": px(c["p10"]), "p50": px(c["p50"]), "p90": px(c["p90"])}
                     for c in fc.cone if c["step"] in steps],
        },
        "long_bracket": outlook(fc.long),
        "short_bracket": outlook(fc.short),
        "quant_candidate": cand,
        "market_context": ctx,
        "recent_candles": {"columns": ["open", "high", "low", "close", "relative_volume"], "rows": candles},
        "rules": rules or {},
    }, nd=5)
