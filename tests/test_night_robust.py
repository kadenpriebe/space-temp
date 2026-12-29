import unittest

import numpy as np
import pandas as pd

from space_temp import night_robust as r


class RobustTests(unittest.TestCase):
    def test_weighted_median_and_floor(self):
        errors = np.array([-0.8, 0.3, 0.1])
        self.assertEqual(r.transition(errors, np.array([0.6, 0.2, 0.2])), 0.8)
        self.assertEqual(r.transition(errors, np.array([0.2, 0.3, 0.5])), 0.1)
        self.assertEqual(r.transition(errors * 0, np.ones(3) / 3), 1e-6)
        with self.assertRaises(ValueError):
            r.transition(errors, np.zeros(3))

    def test_first_order_condition_and_outlier(self):
        errors = np.array([0.1, 0.1, 8.0])
        w = np.ones(3) / 3
        k = np.ones((3, 3))
        a, total = r.fit(k, errors, w, 0.2)
        e = errors - k @ a
        np.testing.assert_allclose(a, 2 * w * e / np.hypot(1.0, e / 0.2), atol=1e-11)
        self.assertLess(np.sum(a), np.sum(r.solve(k, errors, w * total)))
        self.assertGreater(total, 0)
        self.assertLess(total, 1)

    def test_squared_error_limit(self):
        x = np.array([[1, 2], [3, 2], [1, 1], [1, 0]])
        w = np.ones(4) / 4
        y = np.arange(4.0)
        a, total = r.fit(x @ x.T, y, w, 1e10)
        np.testing.assert_allclose(a, r.solve(x @ x.T, y, w))
        self.assertAlmostEqual(total, 1.0)

    def test_inputs_and_no_correction_if_anchor_is_exact(self):
        f = pd.DataFrame(
            {
                "movie": ["a", "b", "b"],
                "depth_mean": [1.0, 1.0, 1.0],
                "gap_change": [0.0, 1.0, 2.0],
                "two": [0.0, 1.0, 2.0],
                "future": [0.0, 1.0, 2.0],
                "persistence": [0.0, 1.0, 2.0],
            }
        )
        test = f.drop(columns="future")
        with self.assertRaises(ValueError):
            r.estimates(f, test)
        with self.assertRaises(ValueError):
            r.estimates(f, f.assign(movie="c"))
        out = r.estimates(f, test.assign(movie="c"))
        np.testing.assert_allclose(out[r.PRIMARY], test.two)
