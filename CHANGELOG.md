<!-- Edited manually. -->
# Changelog

## 1.0.0 · 2026-12-16

First release.

- Kronos engine that returns every sampled future instead of their average, plus a no-skill bootstrap baseline
- Forecast analytics: cone, P(up), signal-to-noise, volatility ratio, regime, bracket odds and expected value in R after costs
- Quant policy, GPT-6.3 Astra review with strict structured output, and risk rules the model cannot override
- Walk-forward backtest with realistic fills, forecast scorecard (hit rate, RankIC, Brier skill, coverage, CRPS, calibration) and baseline comparison
- Blind mode against language-model memory, and disk caches for forecasts and replies
- Paper trading loop, Telegram alerts, Lightweight Charts dashboard and reports
- Colab notebook, documentation and tests, including an integration test against the real Kronos code
