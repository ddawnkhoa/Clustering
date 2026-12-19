import unittest

from src.experiments import ablation, stability


class ExperimentTests(unittest.TestCase):
    X = [[0, 0], [1, 0], [3, 0], [4, 0], [6, 0], [11, 0]]
    y = [0, 0, 1, 1, 1, 1]

    def test_sweep_preserves_order(self):
        rows = stability(self.X, self.y, [3, 1, 2])
        self.assertEqual([row["k"] for row in rows], [3, 1, 2])
        self.assertEqual(rows[-1], ablation(self.X, self.y, 2)[0])

    def test_seed_only_retains_clusters(self):
        full, seeds = ablation(self.X, self.y, 2)
        self.assertEqual(full["clusters"], seeds["clusters"])
        self.assertLess(full["noise_rate"], seeds["noise_rate"])
