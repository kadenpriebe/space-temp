import unittest

import numpy as np
import pandas as pd

from space_temp import night_consensus as c


class ConsensusTests(unittest.TestCase):
    def test_weight_has_fixed_average_and_operates_by_marker(self):
        x = np.arange(8.0)[:, None]
        maps = np.stack([x * (v + 1.0) for v in range(5)])
        forecasts, r = c.mix(-x, maps)
        expected = (x + 0.5) / 8
        np.testing.assert_allclose(r, expected)
        np.testing.assert_allclose(forecasts["equal"], 0)
        np.testing.assert_allclose(forecasts["consensus"], -forecasts["reverse"])
        np.testing.assert_allclose(
            forecasts["consensus"], c.ranks(x) * (0.5 - expected)
        )
        self.assertAlmostEqual(np.mean(0.75 - 0.5 * r), 0.5)

    def test_identical_members_reduce_to_equal_blend(self):
        x = np.linspace(1.0, 8.0, 8)[:, None]
        result, r = c.mix(-x, [x] * 5)
        np.testing.assert_array_equal(r, 0.5)
        np.testing.assert_array_equal(result["consensus"], result["equal"])

    def test_missing_predictions_rejected(self):
        x = np.ones((4, 3))
        with self.assertRaises(ValueError):
            c.mix(x, [x] * 4)
        with self.assertRaises(ValueError):
            c.mix(x, [x] * 4 + [x * np.nan])

    def test_donor_safeguard_and_shuffled_control(self):
        names = [c.PRIMARY, "equal", "shuffled"]
        tables = {
            "summary": pd.DataFrame({"method": names, "rho": [0.73, 0.72, 0.72]}),
            "medians": pd.DataFrame(
                {
                    "held": ["D"] * 3 + ["A+B"] * 3,
                    "method": names * 2,
                    "rho": [0.75, 0.74, 0.74, 0.68, 0.67, 0.69],
                }
            ),
        }
        _, d = c.summarize(tables)
        self.assertFalse(d.goal.item())
        self.assertFalse(d.weighting.item())
        tables["medians"].loc[3, "rho"] = 0.71
        _, d = c.summarize(tables)
        self.assertTrue(d.goal.item())
        self.assertTrue(d.weighting.item())

    def test_true_percentile_ties_survive_averaging(self):
        for n in (3218, 2665):
            x = c.ranks(np.arange(n)[:, None])
            methods, percentile = c.mix(-x, [x] * 5)
            np.testing.assert_array_equal(percentile, 0.5)
            np.testing.assert_array_equal(methods["equal"], 0.0)
            np.testing.assert_array_equal(methods["consensus"], 0.0)

    def test_off_grid_votes_rejected(self):
        x = np.ones((5, 1))
        with self.assertRaises(ValueError):
            c.mix(x, [x * 0.019] * 5)
