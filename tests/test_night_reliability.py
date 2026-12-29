"""Artificial trajectories and group checks for the locked reliability test."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_reliability as task


def recording():
    points = [[0, 0, 1], [2, 0, 1], [8, 0, 1], [9, 0, 1]]
    positions = []
    for t in range(41):
        xyz = [*points, [10, 0, 1]] if t == 20 else points
        positions.append(
            {
                "time_point": t,
                "coords_xyz_px": xyz,
                "position_meta": {
                    "intensity": [1, 2, 3, 4, 10][: len(xyz)],
                    "intensity_volume": [1] * len(xyz),
                },
            }
        )
    return {
        "version": "v2",
        "positions": positions,
        "image_resolution": {"x_um": 2, "y_um": 1, "z_um": 3, "t_m": 12},
        "tracks": [{"time_point_start": 0, "coords_xyz_px": [p] * 41} for p in points],
    }


class ReliabilityTests(unittest.TestCase):
    def test_volume_quality_is_relative_to_frame_and_track(self):
        volumes = np.array([[3, 1, 3], [3, 2, 3], [3, 4, 3]], dtype=float)
        quality = task.confidence(volumes)
        np.testing.assert_allclose(quality[:, 1], [0.5, 1, 0.5])
        np.testing.assert_allclose(task.confidence(volumes * [9, 2, 1]), quality)
        with self.assertRaises(ValueError):
            task.confidence(np.zeros((3, 21)))

    def test_common_shift_removes_shared_artifact(self):
        x = np.repeat(np.array([[2.0], [3.0], [5.0]]), 21, axis=1)
        x[:, 1] += 3
        x[:, 19] += 2
        y = task.estimate(x, np.ones_like(x), *task.ARMS["reliable"])
        simple = task.estimate(x, np.ones_like(x), *task.ARMS["near"])
        np.testing.assert_allclose(y, x[:, 0])
        np.testing.assert_allclose(simple - y, 5 / 6)

    def test_volume_and_timing_controls(self):
        signal = np.zeros((3, 21))
        signal[0, 1] = 5
        quality = np.ones_like(signal)
        quality[0, 1] = 0.5
        y = task.estimate(signal, quality, *task.ARMS["reliable"])
        np.testing.assert_allclose(y, [0.5, 0, 0])
        np.testing.assert_array_equal(
            task.estimate(signal, quality, *task.ARMS["middle"]), 0
        )

    def test_observed_only_and_all_cutoff_positions(self):
        doc = recording()
        x, last, median = task.observed(doc)
        self.assertEqual(len(x), 4)
        self.assertEqual(median, 3)
        np.testing.assert_allclose(x.depth_mean, 3)
        np.testing.assert_allclose(x.reliable, np.arange(1, 5) / 3)
        for track in doc["tracks"]:
            track["coords_xyz_px"] = track["coords_xyz_px"][:21]
        doc["positions"] = doc["positions"][:21]
        other, end, _ = task.observed(doc)
        pd.testing.assert_frame_equal(x, other)
        self.assertEqual(last, end)
        doc["positions"][9]["position_meta"]["intensity"][1] = None
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            task.observed(doc)

    def test_test_outcomes_and_movies_are_excluded(self):
        x, _, _ = task.observed(recording())
        a = x.assign(
            movie="A", future=x.two, date="1", prefix="A", condition="original"
        )
        b = a.assign(movie="B", prefix="B", date="2")
        c = b.assign(movie="C", prefix="C", future=b.two + 1)
        with self.assertRaises(ValueError):
            task.predictions(a, b)
        with self.assertRaises(ValueError):
            task.predictions(a, a.drop(columns="future"))
        out = task.folds(pd.concat([a, b, c]))
        test = out[(out.movie == "B") & (out.model == task.PRIMARY)].set_index("split")
        self.assertEqual(test.loc["movie", "train_n"], 8)
        self.assertEqual(test.loc["date", "train_n"], 4)
        self.assertAlmostEqual(test.loc["date", "mae"], 0.0)
        self.assertGreater(test.loc["movie", "mae"], 0.0)

    def test_transfer_uses_original_only_and_keeps_all_forecasts(self):
        x, _, _ = task.observed(recording())
        train = x.assign(
            movie="A", future=x.two, date="1", prefix="A", condition="original"
        )
        other = train.assign(movie="B", prefix="B", date="2")
        extra = train.assign(movie="E", prefix="E", date="3", condition="ablation")
        extra.loc[0, "future"] = np.nan
        second = extra.assign(movie="F", future=555.0)
        forecasts = task.folds(pd.concat([train, other, extra, second]))
        held = forecasts[forecasts.movie == "E"]
        self.assertTrue(held.train_n.eq(8).all())
        self.assertTrue(held.forecasts.eq(4).all())
        self.assertTrue(held.retained.eq(3).all())
        np.testing.assert_allclose(held.mae, 0, atol=1e-10)
