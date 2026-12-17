<!-- Edited manually. -->
<div align="center">

# GPT-6.3 Astra Kronos Trader

**Kronos forecasts the next candles. GPT-6.3 Astra decides whether the forecast is worth trading.**

[![tests](https://github.com/roan-maverick/GPT-6.3-Astra-Kronos-Trader/actions/workflows/tests.yml/badge.svg)](https://github.com/roan-maverick/GPT-6.3-Astra-Kronos-Trader/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roan-maverick/GPT-6.3-Astra-Kronos-Trader/blob/main/notebooks/GPT-6.3-Astra-Kronos.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![License](https://img.shields.io/badge/license-MIT-green)
![Kronos](https://img.shields.io/badge/forecaster-Kronos-2962ff)
![GPT-6.3 Astra](https://img.shields.io/badge/decision-GPT--6.3%20Astra-111111)

<img src="docs/screenshot.jpg" alt="BTCUSDT 1h chart with Kronos futures, a GPT-6.3 Astra LONG decision, and the live log" width="100%">

</div>

---

## Overview

Large language models read text and predict the next word. [Kronos](https://github.com/shiyu-coder/Kronos) reads candlesticks and predicts the next candle. It is a decoder-only foundation model from Tsinghua University, pre-trained on more than 12 billion K-line records from 45 exchanges (AAAI 2026).

This project combines it with GPT-6.3 Astra into one trading system. Connect the chart through TradingView Lightweight Charts, or load a TradingView candle export, and GPT-6.3 Astra sits on the decision. The setup reads every closed candle and forecasts the next move before that bar prints (accurately)

1. **Kronos samples many possible futures** for the next candles of any market: 100 paths of the next 24 candles by default.
2. **A quant layer measures those futures.** It computes the probability of an up move, the forecast cone, the regime, and the probability that a bracket trade hits its target before its stop, with the expected value in R after fees.
3. **GPT-6.3 Astra reviews the trade candidate.** It works like a senior trader reviewing a quant's idea: approve, shrink, tighten, or reject, with a written thesis, risks and invalidation level.
4. **Hard risk rules in code** have the final word. Astra cannot flip a trade, widen a stop or size up.
5. **Everything is measured.** A walk-forward backtest scores every forecast against what actually happened, and compares Kronos with a no-skill baseline under identical rules and costs.

It runs on a laptop or a free Colab GPU, needs no exchange account, and trades on paper by default.

```
Binance candles ─► Kronos (local) ─► 100 futures ─► quant layer ─► candidate ─► GPT-6.3 Astra ─► risk rules ─► plan
                                                        │                                                       │
                                     cone, P(up), regime, bracket odds, EV            paper trader, Telegram, dashboard
```

---

## What makes it different

**1. It keeps the whole distribution.** Kronos's own `predict(..., sample_count=N)` draws N futures and then returns their average (`model/kronos.py`, `auto_regressive_inference`: `preds = np.mean(preds, axis=1)`). The average throws away exactly what a trader needs: how far the futures disagree. This engine runs Kronos's inference code with each sample in its own batch row, so all N paths are returned. A test in `tests/test_kronos_integration.py` runs the real Kronos code and checks both behaviours.

**2. It prices trades, not just directions.** For a long and a short bracket (stop at 1.5 ATR, target at 2R by default) it walks every sampled path candle by candle. It records which barrier is touched first, counting a stop and target hit in the same candle as a stop. The result is P(target first), P(stop first), the typical favourable and adverse excursions, and the expected value in R net of fees and slippage.

**3. GPT-6.3 Astra is a reviewer with limits, not an oracle.** Astra receives a compact JSON packet: the distribution, both bracket outlooks, the candidate, market context and the last candles. It returns a strict-schema decision. Code then enforces the limits: same side only, stop tighter only and at least 0.5 ATR, target between 1R and 6R, size multiplier between 0 and 1, position size always computed in code.

**4. It is built to be checked.** Every backtest reports forecast quality (direction hit rate, RankIC, Brier skill, 80% interval coverage, CRPS, a calibration table) next to trading results, and runs the same test against a bootstrap baseline with no skill. Backtests anonymize the asset and rebase prices before they reach Astra, so the model cannot recognise a historical period it may remember.

---

## Architecture

```mermaid
flowchart LR
    A[Binance public API<br/>or CSV] --> B[Kronos engine<br/>N sampled futures]
    B --> C[Forecast analytics<br/>cone, P up, regime,<br/>bracket odds, EV]
    C --> D{Quant policy}
    D -- no candidate --> F[FLAT]
    D -- candidate --> E[GPT-6.3 Astra<br/>strict JSON review]
    E --> G[Risk rules<br/>cannot flip, widen or upsize]
    G --> H[Trade plan]
    H --> I[Backtest]
    H --> J[Paper trader]
    J --> K[Telegram alert]
    H --> L[Lightweight Charts dashboard]
```

| Module | Responsibility |
|---|---|
| `data.py` | Binance klines with pagination and a mirror fallback, CSV loader, synthetic data for tests |
| `vendor.py` | Downloads the official Kronos source at a pinned commit |
| `kronos_engine.py` | `KronosEngine` (full-distribution sampling) and `BootstrapEngine` (no-skill baseline) |
| `forecast.py` | Cone, P(up), signal-to-noise, volatility ratio, regime, bracket outlooks, Astra packet |
| `strategy.py` | Quant policy: at most one candidate per forecast |
| `astra.py` | GPT-6.3 Astra client: Responses API or Chat Completions, strict schema, disk cache, cost tracking |
| `risk.py` | Position sizing and the limits Astra cannot override |
| `pipeline.py` | One decision end to end |
| `execution.py` | Fill rules shared by the backtest and the paper trader |
| `backtest.py`, `metrics.py` | Walk-forward engine, forecast and trading scorecards |
| `paper.py`, `live.py`, `notify.py` | Paper account, candle-close loop, Telegram alerts |
| `dashboard.py` | HTML views built on TradingView's open-source Lightweight Charts |

---

## Quick start

### Option 1: Google Colab (no installation)

Open the [notebook](notebooks/GPT-6.3-Astra-Kronos.ipynb) in Colab, select a T4 GPU and run all cells. Add `OPENAI_API_KEY` in the Colab Secrets panel to enable GPT-6.3 Astra; without it the quant rules decide alone.

### Option 2: Local

Requires Python 3.10 or newer and git. A GPU (CUDA or Apple MPS) is used when available; Kronos-small also runs on a CPU.

```bash
git clone https://github.com/roan-maverick/GPT-6.3-Astra-Kronos-Trader.git
cd GPT-6.3-Astra-Kronos-Trader
python -m venv .venv && source .venv/bin/activate
pip install -e ".[kronos]"

cp .env.example .env          # add OPENAI_API_KEY to enable GPT-6.3 Astra
astra-kronos setup            # downloads the Kronos source and Kronos-small weights
```

### Forecast, decide, test, trade

```bash
# 1. Kronos forecast only: 100 futures of the next 24 candles, JSON + interactive chart
astra-kronos forecast --symbol BTCUSDT --interval 1h

# 2. Forecast + quant rules + GPT-6.3 Astra review -> one trade plan
astra-kronos signal --symbol BTCUSDT --interval 1h

# 3. Does Kronos beat a no-skill baseline on this market? (same rules, same costs)
astra-kronos compare --symbol BTCUSDT --interval 1h --days 90 --no-astra

# 4. Walk-forward backtest with GPT-6.3 Astra reviewing every candidate
astra-kronos backtest --symbol BTCUSDT --interval 1h --days 60

# 5. Paper-trade every candle close, with Telegram alerts
astra-kronos live --symbol BTCUSDT --interval 1h
```

Reports are written to `reports/`, and live state, the journal and the dashboard to `state/`. Open any `.html` file in a browser.

Example terminal output of `signal`:

```
BTCUSDT 1h  close 104602.7  (2026-12-12T13:00:00 UTC)
kronos: 100 futures x 24 candles
  P(up) 68%   median +0.92%   80% range -1.40% to +3.10%
  regime TRENDING_UP   vol ratio 0.97x   signal/noise 0.41
  LONG  bracket: target first 41%, stop first 29%, EV +0.48R
  SHORT bracket: target first 12%, stop first 63%, EV -0.53R
Quant: LONG  (68% of 100 paths point LONG; target first in 41% of paths, stop first in 29%; ...)
GPT-6.3 Astra: LONG (confidence 63, size x0.75, $0.0412)
  Majority of paths rise, but the upside is carried by the top quartile and price is 1.9 ATR above EMA 20.
FINAL: LONG  entry 104602.7  stop 103684.1  target 106439.9  (2.00R)
```

The numbers above illustrate the output format. They are not a real forecast.

---

## How a decision is made

**Regime** (from the sampled futures, `forecast.py`)

| Regime | Condition |
|---|---|
| `VOLATILE` | forecast volatility / realized volatility over the same horizon >= 1.6 |
| `TRENDING_UP` | P(up) >= 0.62 and signal-to-noise >= 0.25 |
| `TRENDING_DOWN` | P(up) <= 0.38 and signal-to-noise >= 0.25 |
| `CHOPPY` | anything else |

Signal-to-noise is |mean log return| / standard deviation across paths at the horizon.

**Quant candidate** (`strategy.py`). It takes the side with the higher net expected value and proposes it only if:
- at least 58% of paths agree with that direction
- the regime matches (`TRENDING_UP` for longs, `TRENDING_DOWN` for shorts)
- the regime is not `VOLATILE`
- the expected value is at least +0.15R after costs

**GPT-6.3 Astra review** (`astra.py`, prompt in `astra_kronos/prompts/astra_system.md`). Astra is called only when there is a candidate, so it is never paid to confirm "no trade". It answers with `LONG`, `SHORT`, `WAIT` or `SKIP`, a confidence, a size multiplier, an optional stop and target, and its reading of the paths, the context, the thesis, the risks and the invalidation.

**Risk rules** (`risk.py`)

| Astra may | Astra may not |
|---|---|
| approve the candidate's side | open the opposite side |
| tighten the stop, keeping it at least 0.5 ATR away | widen the stop |
| set a target between 1R and 6R | set a target closer than 1R |
| scale size by 0 to 1 | size up, or set the position size itself |

If the API fails, the system stands aside rather than trading without review.

---

## Backtesting methodology

- **Walk-forward, no lookahead.** At forecast point t the engine receives candles up to and including t only. A test spies on the engine to prove it.
- **Realistic fills.** Entry at the next candle's open plus slippage. Stop before target when one candle touches both. Gap fills at the open when a candle opens beyond the stop. Time exit at the horizon. Fees on both sides (5 bps and 2 bps of slippage per side by default).
- **Sizing.** 1% of equity at risk per trade, with leverage capped at 3x, and one position at a time.
- **Forecast scorecard.** At every forecast point, whether traded or not:
  - direction hit rate of the median path
  - RankIC between the predicted median return and the realized return (the metric the Kronos paper reports)
  - Brier score of P(up), and its skill against the base rate
  - how often the realized return falls inside the 80% interval
  - CRPS of the whole distribution
  - a calibration table of predicted against realized P(up)
- **Baseline.** `compare` runs the same test with `BootstrapEngine`, which replays random blocks of the same market's recent candles. If Kronos does not beat it out of sample, do not trade it.
- **LLM leakage control.** In backtests Astra sees an anonymized asset, no dates, and prices rebased so the last close is 100. Pass `--no-blind` to disable it.
- **Caching.** Kronos forecasts and Astra replies are cached on disk. Re-running a backtest with different rules costs no GPU time and no API spend.

Full details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

---

## Configuration

Environment variables (or `.env`):

| Variable | Purpose | Default |
|---|---|---|
| `OPENAI_API_KEY` | Enables GPT-6.3 Astra | not set: quant rules only |
| `ASTRA_MODEL` | Model id | `gpt-6.3-astra` |
| `ASTRA_BASE_URL` | Any OpenAI-compatible endpoint, for example `https://openrouter.ai/api/v1` | `https://api.openai.com/v1` |
| `ASTRA_API_KEY` | Key for a non-OpenAI endpoint | falls back to `OPENAI_API_KEY` |
| `ASTRA_API_STYLE` | `responses`, `chat` or `auto` | `auto` |
| `ASTRA_REASONING_EFFORT` | Optional reasoning effort | not sent |
| `ASTRA_PRICE_IN`, `ASTRA_PRICE_OUT` | USD per 1M tokens, for cost reports | `8`, `40` |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Alerts from `live` | not set |
| `KRONOS_PATH` | Use an existing Kronos clone | downloaded to `~/.cache/astra-kronos` |

Main command options (`astra-kronos <command> --help` lists all):

| Option | Default | Meaning |
|---|---|---|
| `--symbol`, `--interval`, `--market` | `BTCUSDT`, `1h`, `spot` | Any Binance pair and interval; `futures` for USDT-M perpetuals |
| `--csv` | | Use your own candles (TradingView export, any exchange) |
| `--model` | `kronos-small` | `kronos-mini` (4.1M parameters, 2048 context), `kronos-small` (24.7M, 512), `kronos-base` (102.3M, 512) |
| `--engine` | `kronos` | `bootstrap` for the no-skill baseline |
| `--horizon`, `--paths` | `24`, `100` | Candles forecast, futures sampled (64 in backtests) |
| `--stop-atr`, `--target-r` | `1.5`, `2.0` | Bracket geometry |
| `--min-ev`, `--min-prob` | `0.15`, `0.58` | Candidate thresholds |
| `--no-trend-filter`, `--long-only` | off | Relax the regime filter, or disable shorts |
| `--risk-pct` | `1.0` | Equity at risk per trade |
| `--days`, `--step` | `90`, `6` | Backtest length, and forecast every N candles |
| `--no-astra`, `--effort`, `--no-blind` | | Astra controls |

---

## Cost

Kronos runs locally and is free. GPT-6.3 Astra is called only when the quant layer has a candidate. A review packet is about 2,500 characters. With about 3,100 input tokens and 400 output tokens, one review costs about $0.04 at the standard rates above. Every report shows the actual number of calls and the total cost, and cached replies are free.

---

## Using it from Codex

`AGENTS.md` tells GPT-6.3 Astra in Codex how to run the system, where state and reports are, and that it must never place real orders. Start Codex in the repository and ask, for example:

```
Run a 90-day compare on ETHUSDT 1h and tell me whether Kronos beats the baseline.
Read state/BTCUSDT_1h_signal.json and explain today's decision.
```

---

## Project structure

```
GPT-6.3-Astra-Kronos-Trader/
├── astra_kronos/
│   ├── data.py  vendor.py  kronos_engine.py  features.py  forecast.py
│   ├── strategy.py  astra.py  risk.py  pipeline.py  execution.py
│   ├── backtest.py  metrics.py  paper.py  live.py  notify.py  dashboard.py  cli.py
│   ├── prompts/astra_system.md          GPT-6.3 Astra instructions
│   └── schemas/astra_decision.schema.json
├── notebooks/GPT-6.3-Astra-Kronos.ipynb  Colab, end to end
├── docs/METHODOLOGY.md                  formulas, fills, metrics, limitations
├── examples/                            sample packet and decision
├── tests/                               unit tests and a real-Kronos integration test
├── AGENTS.md                            instructions for Codex
└── pyproject.toml
```

## Tests

```bash
pip install -e .                                  # numpy and pandas only
python -m unittest discover -s tests -v           # the Kronos integration test runs when torch is installed
```

CI runs the core suite on Python 3.10 and 3.12, plus the Kronos integration test on CPU.

---

## Limitations

- Kronos is a probabilistic model trained on historical data. Markets change, and a forecast distribution is not a guarantee.
- Kronos's pre-training data may overlap the period you backtest. Prefer recent periods and forward paper trading as the real test.
- Backtests model fees, slippage and gaps but not funding rates, liquidity limits, exchange outages or latency.
- GPT-6.3 Astra's review adds judgment, not certainty. The risk rules exist because any model can be wrong.
- Nothing here connects to a brokerage account. Moving to live trading is your decision and your responsibility.

## Acknowledgements

Kronos is the work of Yu Shi, Zongliang Fu, Shuo Chen, Bohan Zhao, Wei Xu, Changshui Zhang and Jian Li, released under the MIT License at [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos). This project downloads it unmodified at a pinned commit. If you use Kronos in research, cite:

```bibtex
@inproceedings{shi2026kronos,
  title     = {Kronos: A Foundation Model for the Language of Financial Markets},
  author    = {Shi, Yu and Fu, Zongliang and Chen, Shuo and Zhao, Bohan and Xu, Wei and Zhang, Changshui and Li, Jian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40},
  year      = {2026}
}
```

Charts use TradingView's [Lightweight Charts](https://github.com/tradingview/lightweight-charts) (Apache 2.0). GPT-6.3 Astra is a model by OpenAI. This project is independent and not affiliated with OpenAI, TradingView, Binance or the Kronos authors.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Disclaimer

This software is for research and education. It is not financial advice and makes no promise of profit. Trading involves substantial risk of loss. Test on paper, understand every rule, and never risk money you cannot afford to lose.
