import unittest

import numpy as np
import pandas as pd

from space_temp import night_contrast as c


def sample():
    rng = np.random.default_rng(6)
    vals = pd.DataFrame(
        rng.standard_normal((20, 4)),
        columns=["two", "persistence", "depth_mean", "gap_change"],
    )
    vals["movie"] = ["a"] * 5 + ["b"] * 9 + ["c"] * 6
    return vals.iloc[:14].assign(future=rng.normal(size=14)), vals.iloc[14:]


class Contrast(unittest.TestCase):
    def test_invariant_to_training_offsets(self):
        source, test = sample()
        shifted = source.assign(
            future=source.future + np.where(source.movie == "a", -4, 11)
        )
        left, right = c.estimate(source, test), c.estimate(shifted, test)
        for key in ["contrast", "shuffled"]:
            np.testing.assert_allclose(left[key], right[key], atol=1e-12)
            self.assertAlmostEqual(left[key].mean(), test.two.mean())
        self.assertFalse(np.allclose(left["curved"], right["curved"]))

    def test_risk_set_is_all_eligible_tracks(self):
        source, test = sample()
        with self.assertRaises(ValueError):
            c.estimate(source, test.assign(future=0))
        with self.assertRaises(ValueError):
            c.estimate(source, test.assign(movie=["a", "c"] * 3))
        pred = c.estimate(source, test)
        for key in ["contrast", "center_test"]:
            self.assertAlmostEqual(pred[key].mean(), test.two.mean())

    def test_residual_distances(self):
        e = c.difference_error
        p = [4, 6, 7, 9]
        y = [1, 4, np.nan, 5]
        self.assertAlmostEqual(e(p, y), 4 / 3)
        self.assertAlmostEqual(e(np.array(p) + 5, y), e(p, y))
        self.assertTrue(np.isnan(e([2, 3], [np.nan, 3])))
        with self.assertRaises(ValueError):
            e([1, np.nan], [2, 3])
