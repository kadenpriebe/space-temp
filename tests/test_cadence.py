"""Matched-cadence forecast checks using synthetic, pre-cutoff inputs."""

import unittest

import numpy as np
import pandas as pd

from space_temp.cadence import SCHEDULES, evaluate, inputs


class CadenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(29)
        self.history = rng.uniform(1, 4, (9, 21, 3))
        self.df = pd.DataFrame(
            {
                "movie": list("aabbbcccc"),
                "date": [1, 1, 2, 2, 2, 2, 2, 2, 2],
                "future": rng.uniform(1, 4, 9),
            }
        )

    def test_unavailable_measurements_do_not_change_any_features(self):
        for schedule in SCHEDULES:
            altered = self.history.copy()
            hidden = [t for t in range(21) if t not in schedule]
            altered[:, hidden] = np.nan
            before = inputs(self.history, schedule)
            after = inputs(altered, schedule)
            pd.testing.assert_frame_equal(before, after)
            altered[0, 0] = np.nan
            with self.assertRaises(ValueError):
                inputs(altered, schedule)

    def test_only_visible_frames_enter_the_summary(self):
        toy = np.zeros((1, 21, 3))
        toy[0, 0] = [1, 2, 3]
        toy[0, 10] = [10, 7, 6]
        toy[0, 20] = [4, 3, 6]
        pair, three, dense = [inputs(toy, s).iloc[0] for s in SCHEDULES]
        for row in [pair, three, dense]:
            self.assertEqual(row.anchor, 2.5)
            self.assertEqual(row.change_gap, 1)
            self.assertEqual(row.endpoint_depth, 4.5)
        self.assertEqual(pair.extra_brightness, 0)
        self.assertEqual(three.extra_brightness, 7.5)
        self.assertEqual(three.mean_brightness, 5)
        self.assertAlmostEqual(dense.mean_brightness, 15 / 21)
        with self.assertRaises(ValueError):
            inputs(toy, (0, 20, 40))

    def test_paired_folds_and_corrections(self):
        summary, folds = evaluate(self.df, self.history)
        self.assertEqual(len(summary), 18)
        self.assertTrue(
            (folds.query("holdout=='date' and movie=='b'").train_n == 2).all()
        )
        test = folds.groupby(["holdout", "movie"]).test_n.nunique()
        self.assertTrue((test == 1).all())
        pair = folds[folds.frames == 2].pivot(
            index=["holdout", "movie"], columns="model", values="mae"
        )
        np.testing.assert_allclose(pair.geometry, pair.incremental)
        for _, row in summary.iterrows():
            subset = folds[
                (folds.frames == row.frames)
                & (folds.holdout == row.holdout)
                & (folds.model == row.model)
            ]
            self.assertAlmostEqual(row.mae, subset.mae.mean())
