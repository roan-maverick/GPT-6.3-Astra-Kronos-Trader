<!-- Edited manually. -->
# Methodology

This document defines every number the system produces, so a reader can verify it from the code.

## 1. Sampling futures from Kronos

Kronos encodes each candle (open, high, low, close, volume, amount) into two discrete tokens with a learned tokenizer. Its transformer predicts the next pair of tokens, which decode into the next candle. Sampling uses temperature `T = 1.0` and nucleus `top_p = 0.9` by default.

Inputs are normalised exactly as in Kronos's `KronosPredictor.predict`: a z-score per feature over the context window, clipped at plus or minus 5, with time features (minute, hour, weekday, day, month) from `calc_time_stamps`.

Stock Kronos repeats the input `sample_count` times, samples, and returns the mean of the samples. `KronosEngine.sample_paths` instead repeats the input along the batch axis and calls `KronosPredictor.generate` with `sample_count = 1`. Each batch row is an independent draw, and all rows are returned, de-normalised. Samples are produced in batches of 50 to bound memory.

Each sampled candle is then made valid: high is at least max(open, close), low at most min(open, close), and volumes are not negative.

## 2. Distribution statistics

Let `C0` be the last close, `H` the horizon, and `c_i` the close of path `i` at step `H`, for N paths.

| Statistic | Definition |
|---|---|
| terminal return | `r_i = c_i / C0 - 1` |
| P(up) | share of paths with `r_i > 0` |
| agreement | `|2 P(up) - 1|` |
| signal-to-noise | `|mean(log(c_i / C0))| / std(log(c_i / C0))` |
| forecast volatility | `std(log(c_i / C0))` |
| realized volatility | std of the last 500 one-candle log returns x sqrt(H) |
| volatility ratio | forecast volatility / realized volatility |
| cone | 10th, 25th, 50th, 75th and 90th percentiles of the close at every step |

## 3. Regime

Checked in order:

1. `VOLATILE` if the volatility ratio is at least 1.6
2. `TRENDING_UP` if P(up) >= 0.62 and signal-to-noise >= 0.25
3. `TRENDING_DOWN` if P(up) <= 0.38 and signal-to-noise >= 0.25
4. `CHOPPY` otherwise

## 4. Bracket outlook

ATR is Wilder's 14-candle average true range at `C0`.

- Long: entry `C0`, stop `C0 - 1.5 ATR`, target `C0 + 2 x 1.5 ATR`. Short is the mirror image.

For every path, candle by candle, the first touch is recorded:

- the stop is touched when the candle's low (high for a short) reaches it
- the target is touched when the candle's high (low for a short) reaches it
- if both are touched in the same candle, it counts as the stop

Outcome per path, in R (1R is the stop distance):

- stop first: -1
- target first: +target R (2 by default)
- neither within H candles: `(c_i - entry) x direction / risk`

Reported values:

- P(target first), P(stop first), P(neither) and P(+1R before stop)
- the gross expected value: the mean R over all paths
- the cost in R: `2 x (fee + slippage) x entry / risk`
- the net expected value: gross minus cost
- the median favourable and adverse excursion, in ATR
- the median number of candles to the target

## 5. Quant candidate

1. Compute the net expected value for long and short, and take the higher.
2. Reject the trade if the direction probability (P(up) for a long, 1 - P(up) for a short) is below 0.58.
3. Reject it if the regime does not match the side, or is `VOLATILE`.
4. Reject it if the net expected value is below +0.15R.
5. Otherwise propose it. Confidence = 100 x (0.5 x direction probability + 0.5 x P(target) / (P(target) + P(stop))).

## 6. GPT-6.3 Astra review

The packet (`schema: astra-kronos/forecast-v1`) contains:

- the distribution summary and three points of the cone
- both bracket outlooks and the quant candidate
- market context: EMA 20/50/200 and their stack, distance from EMA 20 in ATR, RSI 14, the 24-candle change, relative volume and the 100-candle range
- the last 12 candles, with volume relative to the 50-candle average
- the owner's rules

The reply is constrained by a strict JSON schema (`schemas/astra_decision.schema.json`). The instructions are in `prompts/astra_system.md`. They tell Astra to:

- check whether the edge is broad or carried by a few extreme paths
- place stops where the recent candles make them logical
- anchor its confidence on the bracket odds, moving it by no more than 15 points

**Blind mode** (on by default in backtests) multiplies every price by `100 / C0`, replaces the symbol with `ASSET (anonymized)` and the time with `T0`. Astra's stop and target are converted back before use.

## 7. Risk rules

- The decision must equal the candidate's side. Otherwise there is no trade.
- A new stop must be on the correct side, closer to entry than the quant stop, and at least 0.5 ATR away. Otherwise it is ignored.
- A new target must be between 1R and 6R from entry, measured with the final stop. Otherwise it is ignored.
- The size multiplier is clamped to [0, 1]. Zero means no trade.
- Quantity = equity x risk % x multiplier / |entry - stop|, capped at 3x equity notional.

## 8. Backtest

- **Forecast points.** Every `step` candles, from candle `lookback - 1` onward. The engine receives candles `t - lookback + 1 ... t` only.
- **Entry.** At `open[t+1]`, adjusted by slippage. The trade is skipped if that open is already beyond the stop or the target.
- **Exit.** The first of:
  - a gap through the stop (fill at the open)
  - a stop touch (fill at the stop, minus slippage)
  - a target touch (fill at the target)
  - the time limit at candle `t + H` (fill at the close, minus slippage)
- **Fees.** `fee_bps` on both the entry and the exit notional.
- **Positions.** One at a time. Forecasts continue while a position is open and are scored, but Astra is only called when flat.
- **Equity.** Marked to market every candle. The benchmark is buy-and-hold over the same window.

**Forecast scorecard**, over every forecast point with a known outcome at `t + H`:

| Metric | Definition | Reference value for no skill |
|---|---|---|
| direction hit rate | sign(median path return) = sign(realized return) | about 0.5 |
| RankIC | Spearman correlation between the median path return and the realized return | 0 |
| Brier score | mean (P(up) - 1[up])^2 | |
| Brier skill | 1 - Brier / Brier of always predicting the base rate | 0 or below |
| coverage 80 | share of realized returns inside [q10, q90] | 0.80 when calibrated |
| CRPS | E|X - y| - 0.5 E|X - X'| over the samples, in return units | lower is better |
| calibration | predicted against realized up-rate in five P(up) bins | on the diagonal |

**Trading scorecard:** trades, win rate, average and median R, profit factor, exits by type, average holding time, and the predicted against realized expected value. On equity: total return, CAGR, maximum drawdown, Sharpe, Sortino and Calmar, with buy-and-hold alongside.

## 9. Baseline

`BootstrapEngine` builds each future by chaining random blocks of 6 consecutive candles from the last 512, each expressed as ratios to its previous close. It matches the market's volatility and candle shapes but carries no information about the next move. Kronos adds value on a market only if it beats this baseline on the forecast scorecard and on net trading results over the same out-of-sample period.

## 10. Limitations

- **Pre-training overlap.** Kronos's pre-training corpus may include the period being tested. Recent data and forward paper trading are the cleaner test.
- **Language model memory.** GPT-6.3 Astra may recall well-known historical price action. Blind mode reduces this but cannot prove its absence.
- **What is not modelled.** Funding, borrow costs, partial fills, liquidity and latency.
- **Sample size.** Small samples produce noisy metrics. Treat fewer than about 100 trades or 300 scored forecasts as inconclusive.
