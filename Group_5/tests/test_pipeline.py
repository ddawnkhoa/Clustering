import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src import benchmark, data
from src.metrics import evaluate
from src.model import DenMune


class TestPipeline(unittest.TestCase):
    def test_offline_cache_and_checksum(self):
        with TemporaryDirectory() as folder, patch.object(data, "_DATA", Path(folder)):
            with patch.object(data, "urlopen", side_effect=AssertionError):
                X, y = data.load_dataset("wine")
                with patch.object(data, "prepare_2d", return_value=X[:, :2]) as prepare:
                    data.load_prepared("wine")
                    np.testing.assert_array_equal(data.load_prepared("wine")[1], y)
                    self.assertEqual(prepare.call_count, 1)
                    data.load_prepared("wine", seed=43)
                    self.assertEqual(prepare.call_count, 2)
                (Path(folder)/"raw"/"wine.csv").write_bytes(b"broken")
                with self.assertRaises(ValueError):
                    data.load_dataset("wine")

    def test_paired_sweep(self):
        X = np.random.default_rng(42).normal(size=(54, 2))
        y = np.arange(54) % 3
        rows, pairs = benchmark.sweep("sample", X, y)
        self.assertEqual(len(rows), 50)
        for r, pair in zip(rows, pairs):
            self.assertEqual(r["nmi"], pair["old_nmi"])
            self.assertGreater(r["rss_after_mib"], 0)
            self.assertLessEqual(pair["noise_rate"], r["noise_rate"])
        pred = DenMune(1).fit_predict(X)
        self.assertEqual(rows[0]["ari"], evaluate(y, pred)["ari"])
