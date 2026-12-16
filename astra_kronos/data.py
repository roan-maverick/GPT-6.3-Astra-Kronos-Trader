# Edited manually.
"""Market data: Binance public klines (no account, no key) and CSV files.

Every loader returns a DataFrame with these columns, oldest row first:

    timestamps  open  high  low  close  volume  amount

`timestamps` is the candle open time in UTC (timezone-naive). `amount` is the quote
volume, which Kronos uses as its sixth input feature.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

COLUMNS = ["timestamps", "open", "high", "low", "close", "volume", "amount"]
PRICE_COLUMNS = ["open", "high", "low", "close"]

INTERVAL_SECONDS = {
    "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "8h": 28800, "12h": 43200,
    "1d": 86400, "3d": 259200, "1w": 604800,
}

# Several hosts serve the same public market data. The second spot host is Binance's
# market-data-only mirror, which works in some regions where api.binance.com does not.
ENDPOINTS = {
    "spot": [
        "https://api.binance.com/api/v3/klines",
        "https://data-api.binance.vision/api/v3/klines",
    ],
    "futures": [
        "https://fapi.binance.com/fapi/v1/klines",
    ],
}

MAX_LIMIT = 1000
USER_AGENT = "gpt-6.3-astra-kronos-trader/1.0"

Fetcher = Callable[[str], list]


def interval_seconds(interval: str) -> int:
    try:
        return INTERVAL_SECONDS[interval]
    except KeyError:
        raise ValueError(f"unsupported interval {interval!r}; use one of {', '.join(INTERVAL_SECONDS)}") from None


def bars_per_year(interval: str) -> float:
    return 365 * 86400 / interval_seconds(interval)


def _http_get_json(url: str, timeout: float = 20.0, retries: int = 3) -> list:
    last_error: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:
            last_error = err
            if err.code in (418, 429) or err.code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as err:
            last_error = err
            time.sleep(1.0 * (attempt + 1))
    raise ConnectionError(f"could not fetch {url}: {last_error}")


def parse_klines(rows: Sequence[Sequence], drop_unclosed: bool = True, now_ms: int | None = None) -> pd.DataFrame:
    """Turn raw Binance kline rows into the standard DataFrame."""
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    records = []
    for r in rows:
        close_time = int(r[6])
        if drop_unclosed and close_time >= now_ms:
            continue  # the candle that is still forming
        records.append((int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7])))
    df = pd.DataFrame(records, columns=["open_ms", *COLUMNS[1:]])
    df.insert(0, "timestamps", pd.to_datetime(df.pop("open_ms"), unit="ms"))
    return df.drop_duplicates("timestamps").sort_values("timestamps").reset_index(drop=True)


def fetch_klines(
    symbol: str,
    interval: str,
    bars: int = 1000,
    market: str = "spot",
    end_time: pd.Timestamp | None = None,
    fetch: Fetcher | None = None,
) -> pd.DataFrame:
    """Fetch the most recent `bars` closed candles (paginated, any length).

    `fetch` can replace the HTTP call (used by the tests).
    """
    interval_seconds(interval)
    if market not in ENDPOINTS:
        raise ValueError("market must be 'spot' or 'futures'")
    fetch = fetch or _http_get_json
    step_ms = interval_seconds(interval) * 1000
    end_ms = int(pd.Timestamp(end_time).value // 1_000_000) if end_time is not None else int(time.time() * 1000)
    start_ms = end_ms - (bars + 2) * step_ms

    errors = []
    for base in ENDPOINTS[market]:
        rows: list = []
        cursor = start_ms
        try:
            while cursor < end_ms:
                query = urllib.parse.urlencode({
                    "symbol": symbol.upper(), "interval": interval,
                    "startTime": cursor, "endTime": end_ms, "limit": MAX_LIMIT,
                })
                chunk = fetch(f"{base}?{query}")
                if not chunk:
                    break
                rows.extend(chunk)
                last_open = int(chunk[-1][0])
                if len(chunk) < MAX_LIMIT:
                    break
                cursor = last_open + step_ms
        except Exception as err:  # try the next host
            errors.append(f"{base}: {err}")
            continue
        df = parse_klines(rows)
        if end_time is not None:
            df = df[df["timestamps"] <= pd.Timestamp(end_time)]
        return df.tail(bars).reset_index(drop=True)
    raise ConnectionError("all Binance endpoints failed:\n  " + "\n  ".join(errors))


_ALIASES = {
    "timestamps": ("timestamps", "timestamp", "time", "date", "datetime", "open_time"),
    "open": ("open", "o"), "high": ("high", "h"), "low": ("low", "l"), "close": ("close", "c"),
    "volume": ("volume", "vol", "v"), "amount": ("amount", "quote_volume", "turnover"),
}


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load candles from a CSV file (TradingView export, exchange export or your own).

    Column names are matched case-insensitively. Unix seconds or milliseconds are accepted.
    Missing volume becomes 0; missing amount becomes volume x average price.
    """
    raw = pd.read_csv(path)
    lower = {c.lower().strip(): c for c in raw.columns}
    out = {}
    for target, names in _ALIASES.items():
        for n in names:
            if n in lower:
                out[target] = raw[lower[n]]
                break
    missing = [c for c in ["timestamps", *PRICE_COLUMNS] if c not in out]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = pd.DataFrame(out)
    ts = df["timestamps"]
    if pd.api.types.is_numeric_dtype(ts):
        unit = "ms" if ts.max() > 1e11 else "s"
        df["timestamps"] = pd.to_datetime(ts, unit=unit)
    else:
        df["timestamps"] = pd.to_datetime(ts, utc=True).dt.tz_localize(None)
    return normalize(df)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy with the standard columns, sorted and de-duplicated."""
    df = df.copy()
    if "volume" not in df:
        df["volume"] = 0.0
    if "amount" not in df:
        df["amount"] = df["volume"] * df[PRICE_COLUMNS].mean(axis=1)
    df = df[COLUMNS].dropna(subset=PRICE_COLUMNS)
    df[COLUMNS[1:]] = df[COLUMNS[1:]].astype(float)
    df["volume"] = df["volume"].fillna(0.0)
    df["amount"] = df["amount"].fillna(0.0)
    return df.drop_duplicates("timestamps").sort_values("timestamps").reset_index(drop=True)


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def future_timestamps(last: pd.Timestamp, interval: str, n: int) -> pd.Series:
    step = pd.Timedelta(seconds=interval_seconds(interval))
    return pd.Series([pd.Timestamp(last) + step * (i + 1) for i in range(n)], name="timestamps")


def infer_interval(df: pd.DataFrame) -> str:
    """Best-effort interval from the median spacing of the timestamps."""
    if len(df) < 3:
        raise ValueError("need at least 3 candles to infer the interval")
    seconds = float(pd.Series(df["timestamps"]).diff().dt.total_seconds().median())
    best = min(INTERVAL_SECONDS, key=lambda k: abs(INTERVAL_SECONDS[k] - seconds))
    return best


def synthetic_candles(
    n: int = 1500,
    interval: str = "1h",
    start: str = "2025-01-01",
    drift: float = 0.0,
    vol: float = 0.01,
    seed: int = 7,
    regimes: Iterable[tuple[int, float]] | None = None,
) -> pd.DataFrame:
    """Random candles for tests and offline demos. Not market data."""
    rng = np.random.default_rng(seed)
    mu = np.full(n, drift)
    for start_bar, regime_drift in regimes or []:
        mu[start_bar:] = regime_drift
    rets = rng.normal(mu, vol)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]]) * np.exp(rng.normal(0, vol * 0.1, n))
    spread = np.abs(rng.normal(0, vol * 0.6, (2, n)))
    high = np.maximum(open_, close) * np.exp(spread[0])
    low = np.minimum(open_, close) * np.exp(-spread[1])
    volume = rng.lognormal(3.0, 0.4, n)
    ts = pd.date_range(start, periods=n, freq=pd.Timedelta(seconds=interval_seconds(interval)))
    df = pd.DataFrame({"timestamps": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume})
    return normalize(df)
