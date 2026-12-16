# Edited manually.
"""Integration with the real Kronos code, using a tiny randomly initialised network.

It checks the plumbing that matters: KronosEngine draws N independent futures through
Kronos's own inference code, while the stock `predict(..., sample_count=N)` averages them
into one path. Runs when torch is installed; downloads the pinned Kronos source on first run.
"""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from astra_kronos.data import future_timestamps, synthetic_candles

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("einops") is not None


@unittest.skipUnless(HAS_TORCH, "torch and einops are not installed")
class TestKronosEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from astra_kronos.kronos_engine import KronosEngine
        from astra_kronos.vendor import ensure_kronos

        ensure_kronos(quiet=True)
        from model import Kronos, KronosTokenizer  # type: ignore

        torch.manual_seed(0)
        tok = KronosTokenizer(d_in=6, d_model=32, n_heads=2, ff_dim=64, n_enc_layers=2, n_dec_layers=2,
                              ffn_dropout_p=0, attn_dropout_p=0, resid_dropout_p=0, s1_bits=4, s2_bits=4,
                              beta=0.05, gamma0=1.0, gamma=1.1, zeta=0.05, group_size=4)
        model = Kronos(s1_bits=4, s2_bits=4, n_layers=2, d_model=32, n_heads=2, ff_dim=64, ffn_dropout_p=0,
                       attn_dropout_p=0, resid_dropout_p=0, token_dropout_p=0, learn_te=True)
        tok.eval()
        model.eval()
        cls.engine = KronosEngine.from_modules(model, tok, batch_size=16)
        cls.df = synthetic_candles(600, seed=2)

    def test_every_path_is_kept(self):
        paths = self.engine.sample_paths(self.df, horizon=8, n_paths=40, interval="1h", seed=1)
        self.assertEqual(paths.shape, (40, 8, 6))
        self.assertTrue(np.isfinite(paths).all())
        distinct = {tuple(np.round(p[:, 3], 6)) for p in paths}
        self.assertGreater(len(distinct), 30)
        self.assertTrue((paths[..., 1] >= paths[..., [0, 3]].max(axis=-1) - 1e-9).all())

    def test_seed_is_reproducible(self):
        a = self.engine.sample_paths(self.df, horizon=6, n_paths=10, interval="1h", seed=7)
        b = self.engine.sample_paths(self.df, horizon=6, n_paths=10, interval="1h", seed=7)
        np.testing.assert_allclose(a, b)

    def test_stock_predict_averages_samples(self):
        hist = self.df.tail(512).reset_index(drop=True)
        y = future_timestamps(hist["timestamps"].iloc[-1], "1h", 8)
        out = self.engine._predictor.predict(hist[["open", "high", "low", "close", "volume", "amount"]],
                                             hist["timestamps"], y, pred_len=8, sample_count=5, verbose=False)
        self.assertEqual(out.shape, (8, 6))  # one averaged path, the spread is gone


if __name__ == "__main__":
    unittest.main()
