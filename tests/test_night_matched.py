"""Pair eligibility, missing outcomes and changing the averaging unit."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_matched as m


class TestMatch(unittest.TestCase):
    def setUp(self):
        self.x = np.array(
            [
                [0.0, 0.2, 0.5, 0.7, 1.0],
                [2.0, 1.7, 1.5, 1.3, 1.02],
                [0.3, 0.6, 0.7, 0.8, 1.09],
            ]
        )

    def test_history_and_continuation_predict_in_opposite_directions(self):
        a = {
            d["match"]: d
            for d in m.count(m.observe(self.x[:2], 4), np.array([0.8, 1.4]))
        }
        primary = a["primary"]
        self.assertEqual(primary["pairs"], 1)
        self.assertEqual(primary["mean"], 1)
        self.assertEqual(primary["trend"], 0)
        self.assertEqual(a["opposite"]["scored"], 1)

    def test_pair_graph_fixed_before_followup(self):
        q = m.observe(self.x, 4)
        self.assertEqual(len(q["primary"][0]), 3)
        self.assertEqual(len(q["opposite"][0]), 2)
        self.assertEqual(len(q["tight"][0]), 1)
        self.assertEqual(len(q["disjoint"][0]), 1)
        a = {r["match"]: r for r in m.count(q, np.array([0.2, np.nan, 0.9]))}
        self.assertEqual(a["disjoint"]["lost"], 1)
        self.assertEqual(a["primary"]["scored"], 1)

    def test_missing_bounds_and_ties(self):
        x = self.x[:2].copy()
        x[1, -1] = x[0, -1]
        q = m.observe(x, 4)
        for y, check in [([1, 1], "ties"), ([1, np.nan], "lost")]:
            a = m.count(q, np.array(y))[0]
            self.assertEqual(a[check], 1)
            self.assertEqual(a["scored"], 0)
        self.assertAlmostEqual(a["lower"], -0.5)
        self.assertAlmostEqual(a["upper"], 0.5)
        self.assertEqual(m.count(q, np.array([1, 5]))[0]["current"], 0.5)

    def test_equal_groups_and_pooled_difference(self):
        q = m.observe(self.x[:2], 4)
        rows = []
        for tag, grp, y in [("a", "x", [1, 2]), ("b", "x", [1, 2]), ("c", "y", [2, 1])]:
            score = m.count(q, np.array(y))[0]
            rows.append(
                {"study": "test", "lead": 4, "movie": tag, "group": grp, **score}
            )
        stats = m.summarize(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(stats["mean"], 0.5)
        self.assertAlmostEqual(stats.pooled_mean, 2 / 3)
        self.assertEqual(stats.decision, "inconclusive")


if __name__ == "__main__":
    unittest.main()
