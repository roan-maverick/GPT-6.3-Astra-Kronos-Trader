<!-- Edited manually. -->
# Contributing

Contributions are welcome: new data sources, better calibration, new evaluation metrics, execution models, and documentation.

## Principles

1. **No lookahead.** Any change to the backtest must keep the rule that a forecast at time t sees candles up to t only.
2. **Measure, then claim.** A change that is meant to improve results should come with a `compare` run against the bootstrap baseline, over the same period, before and after.
3. **Models advise, code decides.** Keep `risk.py` authoritative over any model output.
4. **Paper first.** Pull requests that place real orders will not be merged.

## Development

```bash
pip install -e ".[kronos]"
python -m unittest discover -s tests -v
```

The core tests need only numpy and pandas. `tests/test_kronos_integration.py` runs when torch is installed and downloads the pinned Kronos source on first run.

## Pull requests

- Describe the change and how you verified it.
- Update `docs/METHODOLOGY.md` when a formula, threshold or fill rule changes.
- Update the prompt, the schema and the tests together when the Astra packet changes.
