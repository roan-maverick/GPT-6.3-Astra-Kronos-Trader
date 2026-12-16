# Edited manually.
"""Self-contained HTML views built on TradingView's open-source Lightweight Charts.

* render_forecast: real candles, the Kronos cone (p10/p25/p50/p75/p90), a sample of the
  individual futures, the trade plan and GPT-6.3 Astra's verdict.
* render_backtest_report: equity versus buy and hold, trades on the price chart, and
  the trading and forecasting scorecards.
"""

from __future__ import annotations

import html
import json
import math

import pandas as pd

LWC = "https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"

CSS = """
*{box-sizing:border-box}body{margin:0;background:#0b0e14;color:#d1d4dc;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
header{padding:18px 24px;border-bottom:1px solid #1e2230;display:flex;justify-content:space-between;align-items:baseline;gap:16px;flex-wrap:wrap}
h1{font-size:18px;margin:0;color:#fff;letter-spacing:.2px}h1 span{color:#7f8aa3;font-weight:400}
h2{font-size:13px;text-transform:uppercase;letter-spacing:1px;color:#7f8aa3;margin:0 0 10px}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:0;min-height:calc(100vh - 62px)}
.chart{border-right:1px solid #1e2230;min-height:560px}
aside{padding:18px 20px;overflow:auto}
.card{background:#10141f;border:1px solid #1e2230;border-radius:10px;padding:14px 16px;margin-bottom:14px}
.verdict{font-size:26px;font-weight:700;letter-spacing:.5px}
.LONG{color:#26a69a}.SHORT{color:#ef5350}.FLAT,.WAIT,.SKIP{color:#9aa4bf}
table{width:100%;border-collapse:collapse}td{padding:4px 0;border-bottom:1px solid #161b28;vertical-align:top}
td:first-child{color:#7f8aa3}td:last-child{text-align:right;color:#e6e9ef}
.muted{color:#7f8aa3;font-size:12px}.legend{font-size:12px;color:#7f8aa3}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;padding:18px 24px}
.kpi{background:#10141f;border:1px solid #1e2230;border-radius:10px;padding:12px 14px}.kpi b{display:block;font-size:20px;color:#fff}
.section{padding:0 24px 24px}.pane{height:420px;border:1px solid #1e2230;border-radius:10px;margin-bottom:16px}
ul{margin:6px 0 0 18px;padding:0}
@media(max-width:900px){.wrap{grid-template-columns:1fr}.chart{border-right:0}}
"""


def _t(ts) -> int:
    return int(pd.Timestamp(ts).timestamp())


def _f(x, nd=2, pct=False, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    s = f"{x * 100 if pct else x:{'+' if sign else ''},.{nd}f}"
    return s + ("%" if pct else "")


def _rows(pairs) -> str:
    return "<table>" + "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in pairs) + "</table>"


def render_forecast(history: pd.DataFrame, signal, title: str | None = None, account: dict | None = None) -> str:
    fc = signal.forecast
    hist = history.tail(160)
    candles = [{"time": _t(r.timestamps), "open": r.open, "high": r.high, "low": r.low, "close": r.close}
               for r in hist.itertuples()]
    t0 = _t(hist["timestamps"].iloc[-1])
    anchor = {"time": t0, "value": fc.last_close}
    cone = {q: [anchor] + [{"time": _t(c["time"]), "value": c[q]} for c in fc.cone] for q in ("p10", "p25", "p50", "p75", "p90")}
    times = [_t(c["time"]) for c in fc.cone]
    samples = [[anchor] + [{"time": tt, "value": v} for tt, v in zip(times, path)] for path in fc.sample_paths]
    plan = signal.plan
    levels = []
    if plan:
        levels = [("ENTRY", plan.entry, "#d1d4dc"), ("STOP", plan.stop, "#ef5350"), ("TARGET", plan.target, "#26a69a")]
    data = {"candles": candles, "cone": cone, "samples": samples,
            "levels": [{"title": a, "price": b, "color": c} for a, b, c in levels]}

    o = fc.outlook(plan.side) if plan else None
    verdict = signal.action
    a = signal.astra
    side_rows = [
        ("Paths", f"{fc.n_paths} x {fc.horizon} candles"),
        ("P(up) / P(down)", f"{fc.p_up:.0%} / {fc.p_down:.0%}"),
        ("Median move", _f(fc.median_return_pct / 100, 2, pct=True, sign=True)),
        ("80% range", f"{_f(fc.quantiles_pct['q10'] / 100, 2, True, True)} to {_f(fc.quantiles_pct['q90'] / 100, 2, True, True)}"),
        ("Regime", fc.regime.replace("_", " ").title()),
        ("Vol ratio", f"{fc.vol_ratio:.2f}x"),
    ]
    bracket = []
    for name, ob in (("Long", fc.long), ("Short", fc.short)):
        bracket.append((f"{name}: target / stop first", f"{ob.p_target:.0%} / {ob.p_stop:.0%}"))
        bracket.append((f"{name}: expected value", f"{ob.ev_r_net:+.2f}R"))
    plan_rows = []
    if plan:
        plan_rows = [("Entry", _f(plan.entry, 4)), ("Stop", _f(plan.stop, 4)), ("Target", _f(plan.target, 4)),
                     ("Reward / risk", f"{plan.target_r:.2f}R"), ("Size multiplier", f"{plan.size_multiplier:.2f}"),
                     ("Confidence", f"{plan.confidence}")]
    astra_html = ""
    if a:
        astra_html = (f"<div class='card'><h2>GPT-6.3 Astra</h2><div class='verdict {a.decision}'>{a.decision}"
                      f" <span class='muted'>confidence {a.confidence}</span></div>"
                      f"<p>{html.escape(a.thesis)}</p><p class='muted'>{html.escape(a.path_read)}</p>"
                      f"<p class='muted'>{html.escape(a.context_read)}</p>"
                      + ("<b>Risks</b><ul>" + "".join(f"<li>{html.escape(r)}</li>" for r in a.risks) + "</ul>" if a.risks else "")
                      + f"<p class='muted'>Invalidation: {html.escape(a.invalidation)}</p></div>")
    reasons = signal.policy.reasons + signal.notes
    acct = ""
    if account:
        acct = "<div class='card'><h2>Paper account</h2>" + _rows([
            ("Equity", _f(account.get("equity"), 2)), ("Open position", account.get("position_text", "none")),
            ("Closed trades", str(account.get("trades", 0))), ("Net P&L", _f(account.get("net_pnl"), 2, sign=True))]) + "</div>"
    title = title or f"{fc.symbol} {fc.interval}"
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} | GPT-6.3 Astra x Kronos</title><style>{CSS}</style><script src="{LWC}"></script></head><body>
<header><h1>{html.escape(title)} <span>GPT-6.3 Astra x Kronos</span></h1>
<div class="legend">as of {html.escape(fc.as_of)} UTC &middot; engine {html.escape(fc.engine)} &middot; grey: sampled futures &middot; blue: median and 50% / 80% bands</div></header>
<div class="wrap"><div class="chart" id="chart"></div><aside>
<div class="card"><h2>Decision</h2><div class="verdict {verdict}">{verdict}</div>{_rows(plan_rows) if plan_rows else ''}</div>
{astra_html}
<div class="card"><h2>Forecast distribution</h2>{_rows(side_rows)}</div>
<div class="card"><h2>Bracket odds</h2>{_rows(bracket)}</div>
<div class="card"><h2>Why</h2><ul>{''.join(f'<li>{html.escape(r)}</li>' for r in reasons)}</ul></div>
{acct}<p class="muted">Probabilistic forecast, not financial advice.</p></aside></div>
<script>
const D={json.dumps(data)};
const el=document.getElementById('chart');
const chart=LightweightCharts.createChart(el,{{autoSize:true,layout:{{background:{{color:'#0b0e14'}},textColor:'#9aa4bf'}},
grid:{{vertLines:{{color:'#141824'}},horzLines:{{color:'#141824'}}}},timeScale:{{timeVisible:true,rightOffset:4}},rightPriceScale:{{borderColor:'#1e2230'}}}});
const cs=chart.addCandlestickSeries({{upColor:'#26a69a',downColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',borderVisible:false}});
cs.setData(D.candles);
for(const p of D.samples){{const s=chart.addLineSeries({{color:'rgba(160,170,195,0.16)',lineWidth:1,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false}});s.setData(p);}}
const band=(q,c,w,st)=>{{const s=chart.addLineSeries({{color:c,lineWidth:w,lineStyle:st,priceLineVisible:false,lastValueVisible:false}});s.setData(D.cone[q]);}};
band('p10','rgba(41,98,255,0.55)',1,2);band('p90','rgba(41,98,255,0.55)',1,2);
band('p25','rgba(41,98,255,0.8)',1,0);band('p75','rgba(41,98,255,0.8)',1,0);band('p50','#2962ff',3,0);
for(const lv of D.levels){{cs.createPriceLine({{price:lv.price,color:lv.color,lineWidth:1,lineStyle:2,axisLabelVisible:true,title:lv.title}});}}
chart.timeScale().fitContent();
</script></body></html>"""


def render_backtest_report(result) -> str:
    eq = result.equity
    equity = [{"time": _t(t), "value": float(v)} for t, v in zip(eq["timestamps"], eq["equity"]) if v == v]
    bench = [{"time": _t(t), "value": float(v)} for t, v in zip(eq["timestamps"], eq["benchmark"])]
    price = [{"time": _t(t), "value": float(v)} for t, v in zip(eq["timestamps"], eq["close"])]
    markers = []
    for t in result.trades:
        long = t["side"] == "LONG"
        markers.append({"time": _t(t["entry_time"]), "position": "belowBar" if long else "aboveBar",
                        "color": "#26a69a" if long else "#ef5350", "shape": "arrowUp" if long else "arrowDown",
                        "text": t["side"][0] if len(result.trades) <= 40 else ""})
        markers.append({"time": _t(t["exit_time"]), "position": "aboveBar" if long else "belowBar",
                        "color": "#9aa4bf", "shape": "circle",
                        "text": f"{t['r_multiple']:+.1f}R" if len(result.trades) <= 40 else ""})
    markers.sort(key=lambda m: m["time"])
    p, b, tr, fq, ast = result.performance, result.benchmark, result.trading, result.forecasting, result.astra
    kpis = [
        ("Strategy return", _f(p.get("total_return"), 1, True, True)),
        ("Buy and hold", _f(b.get("total_return"), 1, True, True)),
        ("Max drawdown", _f(p.get("max_drawdown"), 1, True)),
        ("Sharpe", _f(p.get("sharpe"), 2)),
        ("Trades", str(tr.get("trades", 0))),
        ("Win rate", _f(tr.get("win_rate"), 1, True)),
        ("Average R", _f(tr.get("avg_r"), 2, sign=True)),
        ("Profit factor", _f(tr.get("profit_factor"), 2)),
    ]
    trading_rows = [(k, _f(v, 3) if isinstance(v, float) else html.escape(str(v)))
                    for k, v in tr.items() if k != "exits"]
    trading_rows.append(("exits (target / stop / time)", " / ".join(str(v) for v in tr.get("exits", {}).values())))
    fc_rows = [
        ("Forecasts scored", str(fq.get("forecasts", 0))),
        ("Direction hit rate (median path)", _f(fq.get("direction_hit_rate"), 1, True)),
        ("RankIC (median vs realized)", _f(fq.get("rank_ic"), 3)),
        ("Brier score P(up)", _f(fq.get("brier"), 4)),
        ("Brier skill vs base rate", _f(fq.get("brier_skill"), 3, sign=True)),
        ("Realized inside 80% interval", _f(fq.get("coverage_80"), 1, True)),
        ("Mean CRPS (return %)", _f(fq.get("mean_crps_pct"), 3)),
    ]
    cal_rows = [(c["p_up_bin"], f"predicted {c['mean_p_up']:.0%} &middot; realized {c['realized_up_rate']:.0%} &middot; n={c['count']}")
                for c in fq.get("calibration", [])]
    astra_rows = [("Enabled", str(ast.get("enabled"))), ("Calls", str(ast.get("calls"))),
                  ("Approved", str(ast.get("approved"))), ("API cost", f"${ast.get('cost_usd', 0):.2f}")]
    cfg = result.config
    cfg_rows = [(k, html.escape(str(cfg.get(k)))) for k in ("lookback", "horizon", "step", "n_paths", "risk_pct", "fee_bps",
                                                            "slippage_bps", "stop_atr", "target_r", "blind", "engine_signature")]
    title = f"{result.symbol} {result.interval} backtest: {result.engine}{' + GPT-6.3 Astra' if result.use_astra else ''}"
    data = {"equity": equity, "bench": bench, "price": price, "markers": markers}
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style><script src="{LWC}"></script></head><body>
<header><h1>{html.escape(title)}</h1><div class="legend">{html.escape(result.start)} to {html.escape(result.end)} UTC &middot; fees and slippage included</div></header>
<div class="grid">{''.join(f'<div class="kpi"><span class="muted">{k}</span><b>{v}</b></div>' for k, v in kpis)}</div>
<div class="section"><h2>Equity (blue) vs buy and hold (grey)</h2><div class="pane" id="eq"></div>
<h2>Price and trades</h2><div class="pane" id="px"></div>
<div class="grid" style="padding:0"><div class="card"><h2>Trading</h2>{_rows(trading_rows)}</div>
<div class="card"><h2>Forecast quality</h2>{_rows(fc_rows)}<h2 style="margin-top:14px">Calibration of P(up)</h2>{_rows(cal_rows)}</div>
<div class="card"><h2>GPT-6.3 Astra</h2>{_rows(astra_rows)}<h2 style="margin-top:14px">Configuration</h2>{_rows(cfg_rows)}</div></div>
<p class="muted">Simulated results on historical data. Past performance does not predict future results. Not financial advice.</p></div>
<script>
const D={json.dumps(data)};
const opt={{autoSize:true,layout:{{background:{{color:'#0b0e14'}},textColor:'#9aa4bf'}},grid:{{vertLines:{{color:'#141824'}},horzLines:{{color:'#141824'}}}},timeScale:{{timeVisible:true}}}};
const a=LightweightCharts.createChart(document.getElementById('eq'),opt);
a.addLineSeries({{color:'#5d6478',lineWidth:1}}).setData(D.bench);
a.addLineSeries({{color:'#2962ff',lineWidth:2}}).setData(D.equity);a.timeScale().fitContent();
const b=LightweightCharts.createChart(document.getElementById('px'),opt);
const s=b.addLineSeries({{color:'#d1d4dc',lineWidth:1}});s.setData(D.price);s.setMarkers(D.markers);b.timeScale().fitContent();
</script></body></html>"""
