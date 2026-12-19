"""Offline tests for the experiment helpers."""
import unittest

import numpy as np

from src.baselines import run_baselines
from src.data import load_dataset, prepare_2d
from src.metrics import evaluate


class TestHelpers(unittest.TestCase):
    def test_permutation(self):
        self.assertEqual(evaluate([1, 1, 2], [8, 8, 7]),
                         dict(acc=1, nmi=1, ari=1, noise_rate=0))

    def test_noise(self):
        result = evaluate([1, 1, 2, 2], [-1, 7, 8, 8])
        self.assertEqual(result["acc"], 0.75)
        self.assertEqual(result["noise_rate"], 0.25)
        self.assertEqual(evaluate([1, 2], [-1, -1])["acc"], 0)

    def test_split_cluster(self):
        self.assertEqual(evaluate([0, 0, 1, 1], [2, 3, 4, 4])["acc"], 0.75)

    def test_invalid(self):
        for labels in ([], [1], [[1, 2]]):
            with self.assertRaises(ValueError):
                evaluate([1, 2], labels)
        with self.assertRaises(ValueError):
            load_dataset("unknown")

    def test_wine(self):
        X, y = load_dataset("Wine")
        self.assertEqual(X.shape, (178, 13))
        self.assertEqual(len(np.unique(y)), 3)
        np.testing.assert_array_equal(prepare_2d(X[:, :2]), X[:, :2])
        coords = prepare_2d(X, standardize=True)
        self.assertEqual(coords.shape, (178, 2))
        self.assertTrue(np.isfinite(coords).all())

    def test_baselines(self):
        X = np.arange(40).reshape(20, 2)
        outputs = run_baselines(X, 2)
        self.assertEqual(set(outputs), {"kmeans", "spectral"})
        for pred in outputs.values():
            self.assertEqual(len(pred), len(X))
            self.assertEqual(len(np.unique(pred)), 2)


if __name__ == "__main__":
    unittest.main()
