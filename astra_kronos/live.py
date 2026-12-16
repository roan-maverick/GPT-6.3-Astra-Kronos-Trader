# Edited manually.
"""The live paper-trading loop: wake at every candle close, forecast, decide, alert."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .astra import AstraClient
from .dashboard import render_forecast
from .data import fetch_klines, interval_seconds
from .forecast import BracketConfig, RegimeConfig
from .notify import Telegram, format_event, format_signal
from .paper import PaperAccount
from .pipeline import evaluate
from .strategy import PolicyConfig


@dataclass
class LiveConfig:
    symbol: str = "BTCUSDT"
    interval: str = "1h"
    market: str = "spot"
    lookback: int = 512
    horizon: int = 24
    n_paths: int = 100
    risk_pct: float = 1.0
    alert_min_confidence: int = 60
    state_dir: str = "state"
    bracket: BracketConfig = field(default_factory=BracketConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)


def _sleep_until_next_close(interval: str, grace: float = 4.0) -> None:
    step = interval_seconds(interval)
    now = time.time()
    wake = (now // step + 1) * step + grace
    time.sleep(max(1.0, wake - now))


def run_once(cfg: LiveConfig, engine, account: PaperAccount, astra: AstraClient | None, telegram: Telegram,
             df: pd.DataFrame | None = None) -> dict:
    state = Path(cfg.state_dir)
    df = df if df is not None else fetch_klines(cfg.symbol, cfg.interval, bars=cfg.lookback, market=cfg.market)
    # 1) manage the open position with every candle closed since the last run
    new = df if account.last_bar is None else df[df["timestamps"] > pd.Timestamp(account.last_bar)]
    if account.last_bar is None:
        new = df.tail(1)
    for r in new.itertuples():
        for event in account.on_bar(pd.Timestamp(r.timestamps).isoformat(), r.open, r.high, r.low, r.close):
            print(format_event(event, cfg.symbol))
            telegram.send(format_event(event, cfg.symbol))

    # 2) forecast and decide
    paths = engine.sample_paths(df, cfg.horizon, cfg.n_paths, interval=cfg.interval)
    rules = {"risk_per_trade_pct": cfg.risk_pct, "stop_atr": cfg.bracket.stop_atr, "target_r": cfg.bracket.target_r}
    signal = evaluate(df, paths, symbol=cfg.symbol, interval=cfg.interval, engine_name=engine.name,
                      bracket=cfg.bracket, regime_cfg=cfg.regime, policy_cfg=cfg.policy,
                      astra=astra if account.position is None else None, rules=rules)
    if signal.plan and account.position is None:
        account.queue(signal.plan, signal.astra.thesis if signal.astra else "")
        if signal.plan.confidence >= cfg.alert_min_confidence:
            telegram.send(format_signal(signal))

    # 3) persist state, journal and dashboard
    tag = f"{cfg.symbol}_{cfg.interval}"
    account.save(state / f"{tag}_account.json")
    summary = signal.summary()
    state.mkdir(parents=True, exist_ok=True)
    (state / f"{tag}_signal.json").write_text(json.dumps(summary, indent=2, default=str))
    with (state / f"{tag}_journal.jsonl").open("a") as f:
        f.write(json.dumps(summary, default=str) + "\n")
    (state / f"{tag}_dashboard.html").write_text(
        render_forecast(df, signal, account=account.summary(float(df["close"].iloc[-1]))))
    fc = signal.forecast
    print(f"[{fc.as_of}] {cfg.symbol} {cfg.interval} close {fc.last_close:.6g} | P(up) {fc.p_up:.0%} | {fc.regime} | "
          f"quant {signal.policy.action} | final {signal.action}"
          + (" (holding open position)" if account.position is not None else "")
          + (f" | Astra {signal.astra.decision} ({signal.astra.confidence})" if signal.astra else ""))
    return summary


def run_live(cfg: LiveConfig, engine, astra: AstraClient | None = None, telegram: Telegram | None = None,
             once: bool = False) -> None:
    telegram = telegram or Telegram()
    account_path = Path(cfg.state_dir) / f"{cfg.symbol}_{cfg.interval}_account.json"
    account = PaperAccount.load(account_path, risk_pct=cfg.risk_pct, fee_bps=cfg.bracket.fee_bps,
                                slippage_bps=cfg.bracket.slippage_bps)
    print(f"Paper trading {cfg.symbol} {cfg.interval} with {engine.name}"
          f"{' + GPT-6.3 Astra' if astra and astra.configured else ''}. State: {Path(cfg.state_dir).resolve()}")
    while True:
        try:
            run_once(cfg, engine, account, astra, telegram)
        except Exception as err:  # keep the loop alive through network hiccups
            print(f"error: {err}")
        if once:
            return
        _sleep_until_next_close(cfg.interval)
