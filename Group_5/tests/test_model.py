"""Small hand-checkable DenMune cases."""

import unittest

import numpy as np
from numpy.testing import assert_array_equal

from src.model import DenMune


class TestDenMune(unittest.TestCase):
    def test_two_pairs_and_isolated_point(self):
        model = DenMune(1).fit([[0], [1], [9], [10], [100]])
        assert_array_equal(model.labels_, [1, 1, 0, 0, -1])
        assert_array_equal(model.noise1_mask_, [0, 0, 0, 0, 1])
        self.assertEqual(model.n_clusters_, 2)

    def test_weak_assignment_and_noise(self):
        x = np.array([0, 1, 4, 6, 10, 11, 18, 19])[:, None]
        model = DenMune(2).fit(x)
        assert_array_equal(model.labels_, [0, 0, 0, 0, 0, 0, -1, -1])
        assert_array_equal(model.noise2_mask_, [0, 0, 0, 0, 0, 0, 1, 1])
        skeleton = DenMune(2, assign_weak=False).fit_predict(x)
        assert_array_equal(skeleton, [-1, 0, 0, 0, 0, 0, -1, -1])

    def test_tied_neighbors_and_transitive_merge(self):
        model = DenMune(1).fit([[0], [1], [2], [3]])
        assert_array_equal(model.votes_, [1, 2, 2, 1])
        assert_array_equal(model.labels_, [0, 0, 0, 0])

    def test_duplicates_exclude_only_self(self):
        model = DenMune(1).fit(np.zeros((3, 2)))
        assert_array_equal(model.votes_, [2, 2, 2])

    def test_optional_recovery_preserves_noise1_and_seed_votes(self):
        x = np.array([4, 10, 13, 16, 18, 21, 30, 34, 37, 47])[:, None]
        original = DenMune(2).fit(x)
        improved = DenMune(2, recover_noise=True).fit(x)
        self.assertTrue(original.noise2_mask_[0])
        assert_array_equal(np.flatnonzero(improved.recovered_mask_), [0])
        self.assertEqual(improved.labels_[0], improved.labels_[1])
        self.assertFalse(improved.noise2_mask_[0])
        self.assertTrue(improved.noise1_mask_[-1])
        assert_array_equal(improved.labels_[1:], original.labels_[1:])
        assert_array_equal(DenMune(2, assign_weak=False, recover_noise=True).fit_predict(x),
                           DenMune(2, assign_weak=False).fit_predict(x))

    def test_invalid_inputs(self):
        for k in (0, -1, 2, True, 1.5):
            with self.assertRaises(ValueError):
                DenMune(k).fit([[0], [1]])
        for x in ([1, 2], [[0], [np.nan]], [[], []]):
            with self.assertRaises(ValueError):
                DenMune(1).fit(x)
