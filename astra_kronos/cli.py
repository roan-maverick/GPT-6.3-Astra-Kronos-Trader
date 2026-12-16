# Edited manually.
"""Command line: astra-kronos <command> [options]

  setup      download the Kronos source and model weights, report the device
  forecast   sample futures for one market and write a JSON packet and an HTML chart
  signal     forecast + quant rules + GPT-6.3 Astra review -> one trade plan
  backtest   walk-forward backtest with fees, slippage and forecast scoring
  compare    the same backtest for Kronos and for the no-skill bootstrap baseline
  live       paper-trade every candle close, with optional Telegram alerts
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines, existing environment variables win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("market")
    g.add_argument("--symbol", default="BTCUSDT")
    g.add_argument("--interval", default="1h")
    g.add_argument("--market", default="spot", choices=["spot", "futures"])
    g.add_argument("--csv", help="read candles from a CSV file instead of Binance")
    g = p.add_argument_group("forecast")
    g.add_argument("--engine", default="kronos", choices=["kronos", "bootstrap"])
    g.add_argument("--model", default="kronos-small", choices=["kronos-mini", "kronos-small", "kronos-base"])
    g.add_argument("--device", default=None, help="cuda:0, mps or cpu (auto by default)")
    g.add_argument("--lookback", type=int, default=512)
    g.add_argument("--horizon", type=int, default=24)
    g.add_argument("--paths", type=int, default=100)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--top-p", type=float, default=0.9)
    g = p.add_argument_group("rules")
    g.add_argument("--stop-atr", type=float, default=1.5)
    g.add_argument("--target-r", type=float, default=2.0)
    g.add_argument("--fee-bps", type=float, default=5.0)
    g.add_argument("--slippage-bps", type=float, default=2.0)
    g.add_argument("--min-ev", type=float, default=0.15)
    g.add_argument("--min-prob", type=float, default=0.58)
    g.add_argument("--no-trend-filter", action="store_true")
    g.add_argument("--long-only", action="store_true")
    g.add_argument("--risk-pct", type=float, default=1.0)
    g = p.add_argument_group("GPT-6.3 Astra")
    g.add_argument("--no-astra", action="store_true", help="quant rules only")
    g.add_argument("--effort", default=None, help="reasoning effort, e.g. low, medium, high")
    g.add_argument("--out", default="reports")


def _engine(a):
    from .kronos_engine import BootstrapEngine, KronosEngine

    if a.engine == "bootstrap":
        return BootstrapEngine(window=a.lookback)
    eng = KronosEngine.preset(a.model, device=a.device, temperature=a.temperature, top_p=a.top_p)
    eng.max_context = min(eng.max_context, a.lookback)
    return eng


def _configs(a):
    from .forecast import BracketConfig, RegimeConfig
    from .strategy import PolicyConfig

    bracket = BracketConfig(stop_atr=a.stop_atr, target_r=a.target_r, fee_bps=a.fee_bps, slippage_bps=a.slippage_bps)
    policy = PolicyConfig(min_ev_r=a.min_ev, min_direction_prob=a.min_prob,
                          require_trend_regime=not a.no_trend_filter, allow_short=not a.long_only)
    return bracket, RegimeConfig(), policy


def _astra(a):
    if a.no_astra:
        return None
    from .astra import AstraClient

    client = AstraClient(reasoning_effort=a.effort)
    if not client.configured:
        print("GPT-6.3 Astra: no OPENAI_API_KEY set, running the quant rules only.")
        return None
    return client


def _candles(a, bars: int):
    from .data import fetch_klines, load_csv

    if a.csv:
        df = load_csv(a.csv)
        return df.tail(bars).reset_index(drop=True)
    return fetch_klines(a.symbol, a.interval, bars=bars, market=a.market)


def cmd_setup(a) -> None:
    from .vendor import ensure_kronos

    path = ensure_kronos()
    print(f"Kronos source: {path}")
    eng = _engine(a)
    if a.engine == "kronos":
        eng.load()
        print(f"Loaded {eng.model_id} on {eng.device}")
    print("Ready.")


def cmd_forecast(a, with_astra: bool = False) -> None:
    from .dashboard import render_forecast
    from .pipeline import evaluate

    df = _candles(a, a.lookback)
    eng = _engine(a)
    bracket, regime, policy = _configs(a)
    paths = eng.sample_paths(df, a.horizon, a.paths, interval=a.interval)
    signal = evaluate(df, paths, symbol=a.symbol, interval=a.interval, engine_name=eng.name, bracket=bracket,
                      regime_cfg=regime, policy_cfg=policy, astra=_astra(a) if with_astra else None,
                      rules={"risk_per_trade_pct": a.risk_pct, "stop_atr": a.stop_atr, "target_r": a.target_r})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{'signal' if with_astra else 'forecast'}_{a.symbol}_{a.interval}"
    signal.forecast.save(out / f"{stem}_forecast.json")
    (out / f"{stem}.json").write_text(json.dumps(signal.summary(), indent=2, default=str))
    (out / f"{stem}.html").write_text(render_forecast(df, signal))
    _print_signal(signal)
    print(f"\nWrote {out / (stem + '.html')} and {out / (stem + '.json')}")


def _print_signal(signal) -> None:
    fc = signal.forecast
    q = fc.quantiles_pct
    print(f"\n{fc.symbol} {fc.interval}  close {fc.last_close:.6g}  ({fc.as_of} UTC)")
    print(f"{fc.engine}: {fc.n_paths} futures x {fc.horizon} candles")
    print(f"  P(up) {fc.p_up:.0%}   median {fc.median_return_pct:+.2f}%   80% range {q['q10']:+.2f}% to {q['q90']:+.2f}%")
    print(f"  regime {fc.regime}   vol ratio {fc.vol_ratio:.2f}x   signal/noise {fc.snr:.2f}")
    for o in (fc.long, fc.short):
        print(f"  {o.side:<5} bracket: target first {o.p_target:.0%}, stop first {o.p_stop:.0%}, EV {o.ev_r_net:+.2f}R")
    print(f"Quant: {signal.policy.action}  ({'; '.join(signal.policy.reasons)})")
    if signal.astra:
        a = signal.astra
        print(f"GPT-6.3 Astra: {a.decision} (confidence {a.confidence}, size x{a.size_multiplier:.2f}"
              f"{', cached' if a.cached else f', ${a.cost_usd:.4f}'})")
        print(f"  {a.thesis}")
    for n in signal.notes:
        print(f"  note: {n}")
    p = signal.plan
    print(f"FINAL: {signal.action}" + (f"  entry {p.entry:.6g}  stop {p.stop:.6g}  target {p.target:.6g}  ({p.target_r:.2f}R)" if p else ""))


def _bt_config(a):
    from .backtest import BacktestConfig

    bracket, regime, policy = _configs(a)
    return BacktestConfig(lookback=a.lookback, horizon=a.horizon, step=a.step, n_paths=a.paths,
                          risk_pct=a.risk_pct, fee_bps=a.fee_bps, slippage_bps=a.slippage_bps,
                          stop_atr=a.stop_atr, target_r=a.target_r, blind=not a.no_blind,
                          policy=policy, regime=regime)


def _bt_candles(a):
    from .data import interval_seconds

    bars = a.lookback + int(a.days * 86400 / interval_seconds(a.interval)) + 1
    return _candles(a, bars)


def cmd_backtest(a) -> None:
    from .backtest import run_backtest

    df = _bt_candles(a)
    res = run_backtest(df, _engine(a), _bt_config(a), symbol=a.symbol, interval=a.interval, astra=_astra(a))
    files = res.save(a.out)
    _print_bt(res)
    print(f"\nReport: {files['html']}")


def _print_bt(res) -> None:
    p, b, t, f = res.performance, res.benchmark, res.trading, res.forecasting
    pct = lambda x: "n/a" if x is None or x != x else f"{x * 100:+.1f}%"  # noqa: E731
    print(f"\n{res.symbol} {res.interval} | {res.engine}{' + GPT-6.3 Astra' if res.use_astra else ''} | {res.start} to {res.end}")
    print(f"  return {pct(p.get('total_return'))} (buy and hold {pct(b.get('total_return'))})   "
          f"max drawdown {pct(p.get('max_drawdown'))}   Sharpe {p.get('sharpe', 0):.2f}")
    if t.get("trades"):
        print(f"  trades {t['trades']}   win rate {t['win_rate']:.0%}   avg {t['avg_r']:+.2f}R   "
              f"profit factor {t['profit_factor']:.2f}   predicted EV {t['predicted_ev_r']:+.2f}R")
    else:
        print("  no trades")
    if f.get("forecasts"):
        print(f"  forecasts {f['forecasts']}   direction hit {f['direction_hit_rate']:.1%}   RankIC {f['rank_ic']:+.3f}   "
              f"Brier skill {f['brier_skill']:+.3f}   80% coverage {f['coverage_80']:.0%}")
    if res.astra.get("enabled"):
        print(f"  GPT-6.3 Astra: {res.astra['calls']} reviews, {res.astra['approved']} approved, ${res.astra['cost_usd']:.2f}")


def cmd_compare(a) -> None:
    from .backtest import run_backtest
    from .kronos_engine import BootstrapEngine

    df = _bt_candles(a)
    cfg = _bt_config(a)
    rows = []
    for eng in (_engine(a), BootstrapEngine(window=a.lookback)):
        print(f"\nRunning {eng.name} ...")
        res = run_backtest(df, eng, cfg, symbol=a.symbol, interval=a.interval, astra=None)
        res.save(a.out)
        _print_bt(res)
        rows.append(res)
    keys = [("Return", "performance", "total_return", True), ("Max drawdown", "performance", "max_drawdown", True),
            ("Sharpe", "performance", "sharpe", False), ("Trades", "trading", "trades", False),
            ("Win rate", "trading", "win_rate", True), ("Average R", "trading", "avg_r", False),
            ("Direction hit rate", "forecasting", "direction_hit_rate", True), ("RankIC", "forecasting", "rank_ic", False),
            ("Brier skill", "forecasting", "brier_skill", False), ("80% coverage", "forecasting", "coverage_80", True)]
    fmt = lambda v, pc: "n/a" if v is None or v != v else (f"{v * 100:.1f}%" if pc else f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = [f"| Metric | {rows[0].engine} | {rows[1].engine} (no skill) |", "|---|---|---|"]
    for label, grp, k, pc in keys:
        lines.append(f"| {label} | {fmt(getattr(rows[0], grp).get(k), pc)} | {fmt(getattr(rows[1], grp).get(k), pc)} |")
    table = "\n".join(lines)
    print("\n" + table)
    out = Path(a.out) / f"compare_{a.symbol}_{a.interval}.md"
    out.write_text(f"# {a.symbol} {a.interval}: {rows[0].engine} vs bootstrap baseline\n\n{table}\n")
    print(f"\nWrote {out}")


def cmd_live(a) -> None:
    from .live import LiveConfig, run_live
    from .notify import Telegram

    bracket, regime, policy = _configs(a)
    cfg = LiveConfig(symbol=a.symbol, interval=a.interval, market=a.market, lookback=a.lookback, horizon=a.horizon,
                     n_paths=a.paths, risk_pct=a.risk_pct, alert_min_confidence=a.alert_confidence,
                     state_dir=a.state_dir, bracket=bracket, regime=regime, policy=policy)
    tg = Telegram()
    if not tg.configured:
        print("Telegram: not configured (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to get alerts).")
    run_live(cfg, _engine(a), _astra(a), tg, once=a.once)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="astra-kronos", description="Kronos forecasts the next candles; GPT-6.3 Astra decides.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, helptext in (("setup", "download Kronos and its weights"), ("forecast", "Kronos forecast only"),
                           ("signal", "forecast + GPT-6.3 Astra decision"), ("backtest", "walk-forward backtest"),
                           ("compare", "Kronos vs no-skill baseline"), ("live", "paper-trade every candle close")):
        p = sub.add_parser(name, help=helptext)
        _common(p)
        if name in ("backtest", "compare"):
            p.add_argument("--days", type=float, default=90, help="test period length")
            p.add_argument("--step", type=int, default=6, help="forecast every N candles")
            p.add_argument("--no-blind", action="store_true", help="show Astra the real symbol and prices")
        if name == "live":
            p.add_argument("--once", action="store_true", help="run one cycle and exit (cron, Colab)")
            p.add_argument("--state-dir", default="state")
            p.add_argument("--alert-confidence", type=int, default=60)
    a = parser.parse_args(argv)
    if a.cmd in ("backtest", "compare"):
        a.paths = a.paths if "--paths" in (argv or sys.argv) else 64
    {"setup": cmd_setup, "forecast": cmd_forecast, "signal": lambda x: cmd_forecast(x, with_astra=True),
     "backtest": cmd_backtest, "compare": cmd_compare, "live": cmd_live}[a.cmd](a)


if __name__ == "__main__":
    main()
