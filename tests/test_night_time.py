"""Verify frozen forecasting rules on synthetic movie prefixes."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_time as task
from space_temp import sweep_time


class RobustTimeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(135)
        n = 20
        h = rng.uniform(0.5, 1.5, size=(n, 21))
        self.h = h
        self.rows = pd.DataFrame(
            {
                "movie": ["a"] * 7 + ["b"] * 8 + ["c"] * 5,
                "date": [1] * 7 + [2] * 13,
                "anchor": h[:, [0, 20]].mean(axis=1),
                "dense_mean": h.mean(axis=1),
                "depth_pair": rng.normal(size=n),
                "depth_mean": rng.normal(size=n),
                "change": h[:, 20] - h[:, 0],
                "gap_change": rng.normal(size=n),
                "future": rng.uniform(0.6, 1.4, n),
            }
        )
        self.train = self.rows.iloc[:15]
        self.test = self.rows.iloc[15:].drop(columns="future")

    def test_preserves_ordinary_ridge_and_interior_formula(self):
        base = dict(
            sweep_time.residual_bank(
                self.train, self.test, sweep_time.FEATURES["geometry"]
            )
        )
        result = task.components(self.train, self.test, ordinary=True)
        np.testing.assert_allclose(result["geometry"], base["add_0.5"])
        g, expanded = task.design(self.rows)
        np.testing.assert_array_equal(g, expanded[:, :2])
        np.testing.assert_allclose(
            expanded[:, -1], self.h[:, 1:-1].mean(axis=1) - self.rows.anchor
        )

    def test_frozen_forecast_excludes_labels_and_is_query_local(self):
        with self.assertRaisesRegex(ValueError, "labels"):
            task.forecast(self.train, self.rows.iloc[15:])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            task.forecast(self.train, self.test.assign(movie="a"))
        pred = task.forecast(self.train, self.test)
        singleton = task.forecast(self.train, self.test.iloc[:1])
        np.testing.assert_allclose(pred[0], singleton[0])
        comps = task.components(self.train, self.test)
        np.testing.assert_allclose(pred, (comps["geometry"] + comps["expanded"]) / 2)

    def test_two_readings_do_not_consult_intermediate_frames(self):
        before = task.components(self.train, self.test, sparse=True)
        drop = ["dense_mean", "depth_mean"]
        after = task.components(
            self.train.drop(columns=drop), self.test.drop(columns=drop), sparse=True
        )
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])

    def test_robust_fit_limits_isolated_extreme_outcome(self):
        x = np.zeros((9, 1))
        errors = np.array([0.0] * 8 + [1000.0])
        group = np.array(["a"] * 4 + ["b"] * 5)
        robust = task.adjust(x, x[:1], errors, group, 0.5)
        original = task.adjust(x, x[:1], errors, group, None)
        self.assertAlmostEqual(original[0], 100 / 1.5)
        self.assertLess(abs(robust[0]), 0.001)
        np.testing.assert_array_equal(
            task.adjust(x, x[:1], errors * 0, group, 1.35), [0.0]
        )

    def test_movie_and_date_holdouts_are_strict(self):
        seen = []

        def spy(train, observed):
            self.assertNotIn("future", observed)
            self.assertFalse(set(train.movie) & set(observed.movie))
            seen.append((observed.movie.iloc[0], set(train.movie)))
            return {task.PRIMARY: task.forecast(train, observed)}

        with patch.object(task, "predictions", side_effect=spy):
            summary, folds = task.evaluate(self.rows)
        self.assertEqual(
            seen,
            [
                ("a", {"b", "c"}),
                ("b", {"a", "c"}),
                ("c", {"a", "b"}),
                ("a", {"b", "c"}),
                ("b", {"a"}),
                ("c", {"a"}),
            ],
        )
        self.assertEqual(len(summary), 2)
        for holdout, r in summary.set_index("holdout").iterrows():
            self.assertAlmostEqual(r.mae, folds[folds.holdout == holdout].mae.mean())


if __name__ == "__main__":
    unittest.main()
