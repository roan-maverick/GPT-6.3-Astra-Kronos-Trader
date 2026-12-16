# Edited manually.
"""Forecast engines: draw many possible futures for the next candles.

`KronosEngine` wraps the official Kronos model. Kronos's own `predict(..., sample_count=N)`
draws N paths and then returns their average, which throws the spread away. Here each
path is kept: the history is repeated N times along the batch axis and passed to
Kronos's `KronosPredictor.generate` with `sample_count=1`, so every row is one
independent sample from the model.

`BootstrapEngine` is the baseline: it replays blocks of the asset's own recent candles
in random order. It has no forecasting skill, so any edge Kronos shows over it is real.

Both return an array of shape (n_paths, horizon, 6) with the columns
open, high, low, close, volume, amount.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from .data import COLUMNS, future_timestamps, infer_interval
from .vendor import DEFAULT_MODEL, DEFAULT_TOKENIZER, MODELS, ensure_kronos

FEATURES = COLUMNS[1:]  # open, high, low, close, volume, amount


class Engine(Protocol):
    name: str
    max_context: int

    def sample_paths(self, history: pd.DataFrame, horizon: int, n_paths: int, interval: str | None = None,
                     seed: int | None = None) -> np.ndarray: ...


def sanitize_paths(paths: np.ndarray) -> np.ndarray:
    """Make every sampled candle a valid candle: high >= open, close and low <= open, close."""
    p = np.array(paths, dtype=np.float64, copy=True)
    o, h, l, c = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    p[..., 1] = np.maximum.reduce([h, o, c])
    p[..., 2] = np.minimum.reduce([l, o, c])
    p[..., 4:] = np.maximum(p[..., 4:], 0.0)
    return p


@dataclass
class KronosEngine:
    """Kronos foundation model. Loads weights from the Hugging Face Hub on first use."""

    model_id: str = DEFAULT_MODEL
    tokenizer_id: str = DEFAULT_TOKENIZER
    device: str | None = None
    max_context: int = 512
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 0
    batch_size: int = 50
    kronos_path: str | None = None
    name: str = "kronos"

    def __post_init__(self) -> None:
        self._predictor = None

    @classmethod
    def preset(cls, size: str = "kronos-small", **kwargs) -> "KronosEngine":
        model_id, tokenizer_id, ctx = MODELS[size]
        return cls(model_id=model_id, tokenizer_id=tokenizer_id, max_context=ctx, **kwargs)

    @classmethod
    def from_modules(cls, model, tokenizer, **kwargs) -> "KronosEngine":
        """Wrap already-built Kronos modules (used by the tests with a tiny random model)."""
        engine = cls(**kwargs)
        ensure_kronos(engine.kronos_path, quiet=True)
        from model import KronosPredictor  # type: ignore

        engine._predictor = KronosPredictor(model, tokenizer, device=engine.device or "cpu", max_context=engine.max_context)
        return engine

    def load(self) -> "KronosEngine":
        if self._predictor is not None:
            return self
        ensure_kronos(self.kronos_path)
        from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore

        tokenizer = KronosTokenizer.from_pretrained(self.tokenizer_id)
        model = Kronos.from_pretrained(self.model_id)
        tokenizer.eval()
        model.eval()
        self._predictor = KronosPredictor(model, tokenizer, device=self.device, max_context=self.max_context)
        self.device = self._predictor.device
        return self

    def sample_paths(self, history: pd.DataFrame, horizon: int, n_paths: int, interval: str | None = None,
                     seed: int | None = None) -> np.ndarray:
        import torch

        self.load()
        from model.kronos import calc_time_stamps  # type: ignore

        pred = self._predictor
        hist = history.tail(self.max_context).reset_index(drop=True)
        interval = interval or infer_interval(hist)
        x_ts = pd.Series(pd.to_datetime(hist["timestamps"])).reset_index(drop=True)
        y_ts = future_timestamps(x_ts.iloc[-1], interval, horizon)

        x = hist[FEATURES].to_numpy(dtype=np.float32)
        mean, std = x.mean(axis=0), x.std(axis=0)
        x_norm = np.clip((x - mean) / (std + 1e-5), -pred.clip, pred.clip)
        x_stamp = calc_time_stamps(x_ts).to_numpy(dtype=np.float32)
        y_stamp = calc_time_stamps(y_ts).to_numpy(dtype=np.float32)

        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        out = []
        remaining = n_paths
        while remaining > 0:
            b = min(self.batch_size, remaining)
            xb = np.repeat(x_norm[None], b, axis=0)
            xsb = np.repeat(x_stamp[None], b, axis=0)
            ysb = np.repeat(y_stamp[None], b, axis=0)
            # sample_count=1: one independent draw per batch row, nothing is averaged away
            preds = pred.generate(xb, xsb, ysb, horizon, self.temperature, self.top_k, self.top_p, 1, False)
            out.append(np.asarray(preds)[:, -horizon:, :] * (std + 1e-5) + mean)
            remaining -= b
        return sanitize_paths(np.concatenate(out, axis=0))


@dataclass
class BootstrapEngine:
    """Baseline with no forecasting skill: random replays of recent candle blocks."""

    window: int = 512
    block: int = 6
    name: str = "bootstrap"
    max_context: int = 512

    def sample_paths(self, history: pd.DataFrame, horizon: int, n_paths: int, interval: str | None = None,
                     seed: int | None = None) -> np.ndarray:
        hist = history.tail(self.window)
        o, h, l, c = (hist[k].to_numpy(dtype=np.float64) for k in ("open", "high", "low", "close"))
        v, a = hist["volume"].to_numpy(dtype=np.float64), hist["amount"].to_numpy(dtype=np.float64)
        prev = np.concatenate([[o[0]], c[:-1]])
        # each candle as ratios to the previous close, so blocks can be chained from any price
        rel = np.stack([o / prev, h / prev, l / prev, c / prev], axis=1)
        n = len(rel)
        if n < self.block + 1:
            raise ValueError("not enough history for the bootstrap engine")
        rng = np.random.default_rng(seed)
        paths = np.empty((n_paths, horizon, 6))
        last = float(c[-1])
        for i in range(n_paths):
            idx: list[int] = []
            while len(idx) < horizon:
                start = int(rng.integers(0, n - self.block))
                idx.extend(range(start, start + self.block))
            idx = idx[:horizon]
            price = last
            for j, k in enumerate(idx):
                ro, rh, rl, rc = rel[k]
                paths[i, j, :4] = (price * ro, price * rh, price * rl, price * rc)
                paths[i, j, 4] = v[k]
                paths[i, j, 5] = a[k] * price / prev[k]
                price = price * rc
        return sanitize_paths(paths)


def make_engine(name: str = "kronos", size: str = "kronos-small", **kwargs) -> Engine:
    if name == "kronos":
        return KronosEngine.preset(size, **kwargs)
    if name == "bootstrap":
        return BootstrapEngine()
    raise ValueError("engine must be 'kronos' or 'bootstrap'")
