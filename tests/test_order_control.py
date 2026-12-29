"""Synthetic data checks for chronology controls."""

import unittest

import numpy as np
import pandas as pd

from space_temp.order_control import evaluate, features, fit, scramble, signals


class OrderControlTests(unittest.TestCase):
    def setUp(self):
        self.h = np.arange(6 * 21 * 2, dtype=float).reshape(6, 21, 2)
        self.df = pd.DataFrame(
            {
                "movie": list("aabbcc"),
                "date": [1, 1, 2, 2, 2, 2],
                "depth_mean": np.arange(6),
                "future": np.arange(6) + 10,
            }
        )

    def test_shuffles_preserve_the_joint_movie_and_all_blind_features(self):
        for keep in (True, False):
            mixed = scramble(
                self.h, self.df.movie.values, np.random.default_rng(42), keep
            )
            np.testing.assert_equal(mixed[:, -1], self.h[:, -1])
            if keep:
                np.testing.assert_equal(mixed[:, 0], self.h[:, 0])
            np.testing.assert_equal(np.sort(mixed, axis=1), self.h)
            # Every frame is permuted jointly for channels and two tracks in the same movie.
            np.testing.assert_equal(mixed[1::2] - mixed[::2], np.full((3, 21, 2), 42))
            np.testing.assert_equal(mixed[:, :, 1] - mixed[:, :, 0], np.ones((6, 21)))
            expected = features(self.h, self.df.depth_mean, keep)
            actual = features(mixed, self.df.depth_mean, keep)
            for i in (0, 1):
                np.testing.assert_allclose(expected[i], actual[i])
            self.assertFalse(np.allclose(expected[3], actual[3]))

    def test_observation_cutoff_and_distance(self):
        doc = {
            "image_resolution": {"x_um": 2, "y_um": 1, "z_um": 3},
            "positions": [
                {
                    "time_point": t,
                    "coords_xyz_px": [[0, 0, 0], [t + 1, 0, 0]],
                    "position_meta": {"intensity": [8, 12], "intensity_volume": [4, 2]},
                }
                for t in range(21)
            ],
            "tracks": [{"coords_xyz_px": [[0, 0, 0]] * 21}],
        }
        h = signals(doc, [{"track": 0}])
        np.testing.assert_allclose(h[0, :, 0], 0.5)
        np.testing.assert_allclose(h[0, :, 1], 2 * np.arange(1, 22))
        doc["positions"].append({"time_point": 21})
        np.testing.assert_equal(h, signals(doc, [{"track": 0}]))

    def test_regression_ignores_held_out_residuals(self):
        movie = self.df.movie.to_numpy()
        mask = movie == "a"
        residual = np.arange(len(movie), dtype=float)
        x = self.h[:, -1]
        y = fit(x, residual, movie, ~mask, mask)
        residual[mask] = np.nan
        np.testing.assert_allclose(fit(x, residual, movie, ~mask, mask), y)

    def test_paired_scores_and_date_split(self):
        summary, folds = evaluate(self.df, self.h, repeats=3)
        self.assertEqual(len(summary), 12)
        self.assertEqual(len(folds), 36)
        self.assertTrue((summary.shuffled_at_or_better <= 3).all())
        self.assertTrue((folds.query("holdout == 'movie'").train_n == 4).all())
        self.assertTrue(
            (folds.query("holdout == 'date' and movie == 'b'").train_n == 2).all()
        )
        paired = folds.groupby(
            ["holdout", "fixed_frames", "order_terms"]
        ).ordered_mae.mean()
        agg = summary.set_index(
            ["holdout", "fixed_frames", "order_terms"]
        ).ordered_mae.sort_index()
        np.testing.assert_allclose(agg.to_numpy(), paired.to_numpy())
