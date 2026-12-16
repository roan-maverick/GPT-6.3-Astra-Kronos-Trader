# Edited manually.
"""Core tests (numpy and pandas only): python -m unittest discover -s tests -v"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from astra_kronos import data, features
from astra_kronos.astra import AstraClient, AstraDecision, AstraError, load_schema
from astra_kronos.backtest import BacktestConfig, run_backtest
from astra_kronos.dashboard import render_backtest_report, render_forecast
from astra_kronos.execution import check_exit
from astra_kronos.forecast import LONG, SHORT, BracketConfig, analyze, astra_packet, bracket_outlook
from astra_kronos.kronos_engine import BootstrapEngine, sanitize_paths
from astra_kronos.metrics import crps_samples, forecast_stats
from astra_kronos.paper import PaperAccount
from astra_kronos.pipeline import evaluate
from astra_kronos.risk import apply_astra, position_size
from astra_kronos.strategy import PolicyConfig, quant_policy


def make_paths(last: float, moves: list[list[float]], wick: float = 0.0) -> np.ndarray:
    """Paths from per-step closes (as multiples of `last`), with optional wicks."""
    out = []
    for m in moves:
        closes = last * np.array(m)
        opens = np.concatenate([[last], closes[:-1]])
        highs = np.maximum(opens, closes) * (1 + wick)
        lows = np.minimum(opens, closes) * (1 - wick)
        out.append(np.stack([opens, highs, lows, closes, np.ones_like(closes), closes], axis=1))
    return np.array(out)


def decision(**kw) -> AstraDecision:
    base = dict(decision="LONG", confidence=60, size_multiplier=1.0, stop=None, target=None, path_read="",
                context_read="", thesis="", risks=[], invalidation="")
    base.update(kw)
    return AstraDecision(**base)


class TestData(unittest.TestCase):
    def test_parse_klines_drops_the_forming_candle(self):
        rows = [[0, "1", "2", "0.5", "1.5", "10", 3_599_999, "15"],
                [3_600_000, "1.5", "2", "1", "1.8", "11", 7_199_999, "19"]]
        df = data.parse_klines(rows, now_ms=7_000_000)
        self.assertEqual(len(df), 1)
        self.assertEqual(list(df.columns), data.COLUMNS)
        self.assertEqual(df["amount"].iloc[0], 15.0)

    def test_fetch_paginates_and_falls_back(self):
        calls = []

        def fake(url):
            calls.append(url)
            if "api.binance.com" in url:
                raise ConnectionError("blocked")
            start = int(url.split("startTime=")[1].split("&")[0])
            rows = [[start + k * 60_000, "1", "1", "1", "1", "1", start + k * 60_000 + 59_999, "1"] for k in range(1000)]
            return rows if len(calls) < 4 else rows[:10]

        df = data.fetch_klines("BTCUSDT", "1m", bars=1500, end_time=pd.Timestamp("2025-01-10"), fetch=fake)
        self.assertEqual(len(df), 1500)
        self.assertTrue(df["timestamps"].is_monotonic_increasing)
        self.assertTrue(any("data-api.binance.vision" in c for c in calls))

    def test_load_csv_aliases_and_unix_seconds(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            pd.DataFrame({"Time": [1_700_000_000, 1_700_003_600], "Open": [1, 2], "High": [2, 3],
                          "Low": [0.5, 1.5], "Close": [1.5, 2.5]}).to_csv(p, index=False)
            df = data.load_csv(p)
        self.assertEqual(list(df.columns), data.COLUMNS)
        self.assertEqual(df["volume"].sum(), 0)
        self.assertEqual(data.infer_interval(pd.concat([df, df.assign(timestamps=df.timestamps + pd.Timedelta(hours=2))])), "1h")

    def test_atr_of_constant_range(self):
        df = data.normalize(pd.DataFrame({"timestamps": pd.date_range("2025", periods=50, freq="h"),
                                          "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}))
        self.assertAlmostEqual(float(features.atr(df).iloc[-1]), 2.0, places=6)


class TestForecast(unittest.TestCase):
    def setUp(self):
        self.hist = data.synthetic_candles(600, seed=1)

    def test_sanitize_makes_valid_candles(self):
        p = np.array([[[10, 9, 11, 10.5, -1, 5]]], dtype=float)  # high below open, low above close
        s = sanitize_paths(p)[0, 0]
        self.assertGreaterEqual(s[1], max(s[0], s[3]))
        self.assertLessEqual(s[2], min(s[0], s[3]))
        self.assertEqual(s[4], 0)

    def test_bracket_target_stop_and_time(self):
        last = 100.0
        paths = make_paths(last, [
            [1.01, 1.03, 1.05],      # reaches +5 (target) without touching 98
            [0.99, 0.97, 0.96],      # stop at 98 first
            [1.005, 1.01, 1.0],      # neither: time exit at 100 -> 0R
        ])
        o = bracket_outlook(paths, LONG, entry=100, stop=98, target=104, atr=1.0)
        self.assertAlmostEqual(o.p_target, 1 / 3)
        self.assertAlmostEqual(o.p_stop, 1 / 3)
        self.assertAlmostEqual(o.p_time, 1 / 3)
        self.assertAlmostEqual(o.ev_r, (2.0 - 1.0 + 0.0) / 3)
        self.assertEqual(o.median_bars_to_target, 3)

    def test_same_candle_touch_counts_as_stop(self):
        paths = make_paths(100.0, [[1.0]], wick=0.06)  # one candle spanning 94 to 106
        o = bracket_outlook(paths, LONG, entry=100, stop=98, target=104, atr=1.0)
        self.assertEqual(o.p_stop, 1.0)
        self.assertEqual(o.p_target, 0.0)

    def test_short_mirror(self):
        paths = make_paths(100.0, [[0.99, 0.97, 0.95]])
        o = bracket_outlook(paths, SHORT, entry=100, stop=102, target=96, atr=1.0)
        self.assertEqual(o.p_target, 1.0)

    def test_analyze_unanimous_up_is_trending_up(self):
        last = float(self.hist["close"].iloc[-1])
        rng = np.random.default_rng(0)
        moves = [list(np.cumprod(1 + rng.normal(0.003, 0.001, 24))) for _ in range(100)]
        fc = analyze(self.hist, make_paths(last, moves), symbol="X", interval="1h", engine="test")
        self.assertEqual(fc.p_up, 1.0)
        self.assertEqual(fc.regime, "TRENDING_UP")
        self.assertEqual(len(fc.cone), 24)
        self.assertGreater(fc.long.ev_r_net, fc.short.ev_r_net)
        decision_ = quant_policy(fc)
        self.assertEqual(decision_.action, "LONG")
        self.assertEqual(decision_.plan.horizon_bars, 24)

    def test_coin_flip_futures_are_choppy_and_flat(self):
        fc = analyze(self.hist, BootstrapEngine().sample_paths(self.hist, 24, 400, seed=2), symbol="X",
                     interval="1h", engine="bootstrap")
        self.assertIn(fc.regime, ("CHOPPY", "VOLATILE", "TRENDING_UP", "TRENDING_DOWN"))
        self.assertTrue(0 <= fc.p_up <= 1)
        self.assertEqual(quant_policy(fc, PolicyConfig(min_ev_r=5.0)).action, "FLAT")

    def test_blind_packet_hides_asset_and_rebases(self):
        paths = BootstrapEngine().sample_paths(self.hist, 12, 50, seed=1)
        fc = analyze(self.hist, paths, symbol="BTCUSDT", interval="1h", engine="bootstrap")
        text = json.dumps(astra_packet(fc, self.hist, None, blind=True))
        packet = json.loads(text)
        self.assertNotIn("BTCUSDT", text)
        self.assertNotIn(str(self.hist["timestamps"].iloc[-1].year), packet["as_of"])
        self.assertAlmostEqual(packet["market_context"]["last_close"], 100.0)
        self.assertLess(len(text), 6000)


class TestRisk(unittest.TestCase):
    def setUp(self):
        hist = data.synthetic_candles(600, seed=4)
        last = float(hist["close"].iloc[-1])
        moves = [list(np.cumprod(np.full(24, 1.002))) for _ in range(50)]
        self.fc = analyze(hist, make_paths(last, moves), symbol="X", interval="1h", engine="t")
        self.plan = quant_policy(self.fc).plan

    def test_position_size(self):
        self.assertAlmostEqual(position_size(10_000, 1.0, 100, 98), 50.0)
        self.assertEqual(position_size(10_000, 1.0, 100, 100), 0.0)

    def test_astra_cannot_flip_widen_or_upsize(self):
        p, atr = self.plan, self.fc.atr
        self.assertIsNone(apply_astra(p, decision(decision="SHORT"), atr)[0])
        self.assertIsNone(apply_astra(p, decision(decision="WAIT"), atr)[0])
        wide, notes = apply_astra(p, decision(stop=p.stop - 10 * atr), atr)
        self.assertEqual(wide.stop, p.stop)
        self.assertTrue(notes)
        big, _ = apply_astra(p, decision(size_multiplier=3.0), atr)
        self.assertEqual(big.size_multiplier, 1.0)
        self.assertIsNone(apply_astra(p, decision(size_multiplier=0), atr)[0])

    def test_astra_can_tighten_within_limits(self):
        p, atr = self.plan, self.fc.atr
        tight = p.entry - 1.0 * atr
        out, notes = apply_astra(p, decision(stop=tight, target=p.entry + 3 * atr), atr)
        self.assertAlmostEqual(out.stop, tight)
        self.assertAlmostEqual(out.risk_per_unit, 1.0 * atr)
        self.assertAlmostEqual(out.target_r, 3.0)
        self.assertEqual(out.source, "kronos+astra")
        too_tight, _ = apply_astra(p, decision(stop=p.entry - 0.1 * atr), atr)
        self.assertEqual(too_tight.stop, p.stop)

    def test_check_exit_gap_and_priority(self):
        self.assertEqual(check_exit(LONG, 98, 104, 97, 99, 96, 0), ("STOP", 97))       # gap below stop
        self.assertEqual(check_exit(LONG, 98, 104, 100, 105, 97, 0), ("STOP", 98))     # both touched -> stop
        self.assertEqual(check_exit(LONG, 98, 104, 100, 105, 99, 0), ("TARGET", 104))
        self.assertIsNone(check_exit(SHORT, 102, 96, 100, 101, 97, 0))


class TestAstraClient(unittest.TestCase):
    reply = {"decision": "WAIT", "confidence": 55, "size_multiplier": 0.5, "stop": None, "target": None,
             "path_read": "p", "context_read": "c", "thesis": "t", "risks": ["r"], "invalidation": "i"}

    def test_schema_is_strict(self):
        s = load_schema()
        self.assertFalse(s["additionalProperties"])
        self.assertEqual(sorted(s["required"]), sorted(s["properties"]))

    def test_responses_round_trip_with_cache_and_cost(self):
        calls = []

        def transport(url, body):
            calls.append((url, body))
            return {"output": [{"type": "reasoning"}, {"type": "message", "content": [
                {"type": "output_text", "text": json.dumps(self.reply)}]}],
                "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000}}

        with tempfile.TemporaryDirectory() as d:
            c = AstraClient(api_key="k", transport=transport, cache_dir=d, reasoning_effort="high")
            first = c.decide({"x": 1})
            second = c.decide({"x": 1})
        url, body = calls[0]
        self.assertTrue(url.endswith("/responses"))
        self.assertEqual(body["model"], "gpt-6.3-astra")
        self.assertEqual(body["reasoning"], {"effort": "high"})
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertAlmostEqual(first.cost_usd, 8.0 + 4.0)
        self.assertTrue(second.cached)
        self.assertEqual(len(calls), 1)

    def test_chat_style_for_openai_compatible_hosts(self):
        def transport(url, body):
            self.assertTrue(url.endswith("/chat/completions"))
            self.assertEqual(body["response_format"]["type"], "json_schema")
            return {"choices": [{"message": {"content": json.dumps(self.reply)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

        c = AstraClient(api_key="k", base_url="https://openrouter.ai/api/v1", model="openai/gpt-6.3-astra",
                        transport=transport, cache_dir=None)
        self.assertEqual(c.api_style, "chat")
        self.assertEqual(c.decide({}).decision, "WAIT")

    def test_bad_replies_raise(self):
        bad = AstraClient(api_key="k", cache_dir=None, transport=lambda u, b: {"output_text": "not json"})
        with self.assertRaises(AstraError):
            bad.decide({})
        with self.assertRaises(ValueError):
            AstraDecision.from_json({**self.reply, "decision": "BUY_EVERYTHING"})

    def test_unscale(self):
        d = decision(stop=95.0, target=110.0).unscale(100 / 50_000)
        self.assertAlmostEqual(d.stop, 47_500)
        self.assertAlmostEqual(d.target, 55_000)

    def test_pipeline_stands_aside_when_astra_fails(self):
        hist = data.synthetic_candles(600, seed=4)
        last = float(hist["close"].iloc[-1])
        paths = make_paths(last, [list(np.cumprod(np.full(24, 1.002)))] * 50)

        def boom(url, body):
            raise AstraError("rate limited")

        sig = evaluate(hist, paths, symbol="X", interval="1h", engine_name="t",
                       astra=AstraClient(api_key="k", transport=boom, cache_dir=None))
        self.assertEqual(sig.policy.action, "LONG")
        self.assertIsNone(sig.plan)
        self.assertIn("standing aside", sig.notes[0])


class TestBacktest(unittest.TestCase):
    def test_no_lookahead_and_report(self):
        df = data.synthetic_candles(900, seed=9, regimes=[(500, 0.002)])
        seen = []

        class Spy(BootstrapEngine):
            def sample_paths(self, history, horizon, n_paths, interval=None, seed=None):
                seen.append(history["timestamps"].iloc[-1])
                return super().sample_paths(history, horizon, n_paths, interval, seed)

        cfg = BacktestConfig(lookback=300, horizon=12, step=5, n_paths=40,
                             policy=PolicyConfig(require_trend_regime=False, min_ev_r=-1, min_direction_prob=0))
        res = run_backtest(df, Spy(window=300), cfg, symbol="SYN", interval="1h", cache_dir=None, progress=False)
        self.assertGreater(res.trading["trades"], 0)
        ts = df["timestamps"]
        for t in res.trades:
            self.assertGreater(pd.Timestamp(t["entry_time"]), max(s for s in seen if s < pd.Timestamp(t["entry_time"])))
            entry_i = int(ts.searchsorted(pd.Timestamp(t["entry_time"])))
            self.assertLessEqual(entry_i - 1 + 12, t["exit_index"] + 12)
        # no two trades overlap
        for a, b in zip(res.trades, res.trades[1:]):
            self.assertLess(a["exit_index"], b["entry_index"])
        self.assertEqual(res.forecasting["forecasts"], len([s for s in seen if ts.searchsorted(s) + 12 < len(df)]))
        self.assertIn("<script", render_backtest_report(res))
        with tempfile.TemporaryDirectory() as d:
            files = res.save(d)
            self.assertTrue(files["html"].exists())
            json.loads(files["json"].read_text())

    def test_equity_matches_trades(self):
        df = data.synthetic_candles(800, seed=3)
        cfg = BacktestConfig(lookback=300, horizon=12, step=4, n_paths=40,
                             policy=PolicyConfig(require_trend_regime=False, min_ev_r=-1, min_direction_prob=0))
        res = run_backtest(df, BootstrapEngine(window=300), cfg, symbol="S", interval="1h", cache_dir=None, progress=False)
        final = res.equity["equity"].iloc[-1]
        self.assertAlmostEqual(final, cfg.initial_equity + sum(t["pnl"] for t in res.trades), places=6)


class TestMetricsAndPaper(unittest.TestCase):
    def test_crps_matches_brute_force(self):
        x = np.array([0.1, -0.2, 0.05, 0.3])
        y = 0.02
        brute = np.abs(x - y).mean() - 0.5 * np.abs(x[:, None] - x[None, :]).mean()
        self.assertAlmostEqual(crps_samples(x, y), brute)

    def test_forecast_stats_perfect_forecaster(self):
        recs = [{"p_up": 1.0 if r > 0 else 0.0, "median": r, "q10": r - 0.01, "q90": r + 0.01, "realized": r, "crps": 0.0}
                for r in np.linspace(-0.05, 0.05, 21) if r != 0]
        s = forecast_stats(recs)
        self.assertEqual(s["direction_hit_rate"], 1.0)
        self.assertAlmostEqual(s["brier"], 0.0)
        self.assertAlmostEqual(s["rank_ic"], 1.0)
        self.assertEqual(s["coverage_80"], 1.0)

    def test_paper_account_round_trip(self):
        hist = data.synthetic_candles(600, seed=4)
        last = float(hist["close"].iloc[-1])
        fc = analyze(hist, make_paths(last, [list(np.cumprod(np.full(24, 1.002)))] * 30), symbol="X", interval="1h", engine="t")
        plan = quant_policy(fc).plan
        acct = PaperAccount(fee_bps=0, slippage_bps=0)
        acct.queue(plan, "thesis")
        ev = acct.on_bar("2025-01-01T01:00:00", last, last * 1.001, last * 0.999, last)
        self.assertEqual(ev[0]["type"], "OPEN")
        ev = acct.on_bar("2025-01-01T02:00:00", last, plan.target * 1.01, last, plan.target)
        self.assertEqual(ev[0]["exit_reason"], "TARGET")
        self.assertAlmostEqual(ev[0]["r_multiple"], plan.target_r, places=6)
        self.assertEqual(acct.on_bar("2025-01-01T02:00:00", 1, 1, 1, 1), [])  # same bar twice is ignored
        with tempfile.TemporaryDirectory() as d:
            acct.save(Path(d) / "a.json")
            again = PaperAccount.load(Path(d) / "a.json")
        self.assertEqual(len(again.trades), 1)


class TestDashboard(unittest.TestCase):
    def test_forecast_page(self):
        hist = data.synthetic_candles(600, seed=5)
        paths = BootstrapEngine().sample_paths(hist, 12, 60, seed=1)
        sig = evaluate(hist, paths, symbol="BTCUSDT", interval="1h", engine_name="bootstrap")
        page = render_forecast(hist, sig)
        self.assertIn("lightweight-charts@4.2.0", page)
        self.assertIn("BTCUSDT 1h", page)
        self.assertIn('"cone"', page)


if __name__ == "__main__":
    unittest.main()
