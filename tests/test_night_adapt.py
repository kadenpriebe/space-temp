"""Practice must never require a reading from after the real cutoff."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_adapt as task


def movie():
    positions = []
    pts = [[0, 0, 1], [1, 0, 1], [5, 0, 1], [11, 0, 1]]
    for t in range(41):
        positions.append(
            {
                "time_point": t,
                "coords_xyz_px": pts,
                "position_meta": {
                    "intensity": [1 + t, 2 + t, 3 + t, 4 + t],
                    "intensity_volume": [1] * 4,
                },
            }
        )
    return {
        "version": "v2",
        "positions": positions,
        "image_resolution": {"x_um": 2, "y_um": 1, "z_um": 3, "t_m": 12},
        "tracks": [{"time_point_start": 0, "coords_xyz_px": [p] * 41} for p in pts],
    }


class TestPractice(unittest.TestCase):
    def test_visible_windows_only(self):
        d = movie()
        q, b = task.windows(d)
        self.assertEqual([len(b[k]) for k in task.SEPARATIONS], [52, 28, 4])
        self.assertEqual(b[10].target_frame.max(), 20)
        self.assertAlmostEqual(b[10].future.iloc[0], 21 / 12.5)
        self.assertAlmostEqual(b[10].two.iloc[0], 6 / 12.5)
        self.assertAlmostEqual(q.two.iloc[0], 11 / 22.5)
        d["positions"] = d["positions"][:21]
        for t in d["tracks"]:
            t["coords_xyz_px"] = t["coords_xyz_px"][:21]
        other, prior = task.windows(d)
        pd.testing.assert_frame_equal(q, other)
        for gap in b:
            pd.testing.assert_frame_equal(prior[gap], b[gap])

    def test_reject_outcome_and_invalid_calibration_time(self):
        q, b = task.windows(movie())
        with self.assertRaises(ValueError):
            task.calibrate(q.assign(future=9), b)
        b[4].loc[0, "target_frame"] = 21
        with self.assertRaises(ValueError):
            task.calibrate(q, b)

    def test_drop_own_track(self):
        q, b = task.windows(movie())
        initial = task.calibrate(q, b)
        for training in b.values():
            training.loc[training.track == 0, "future"] += 100
        changed = task.calibrate(q, b)
        self.assertAlmostEqual(initial["local_peers"][0], changed["local_peers"][0])
        self.assertNotAlmostEqual(initial["local"][0], changed["local"][0])

    def test_mix_in_and_beyond_domain(self):
        train = pd.DataFrame(
            {"movie": ["a", "a", "b"], "depth_mean": [1, 1, 3], "gap_change": [2, 2, 2]}
        )
        query = pd.DataFrame({"depth_mean": [1, 2, 3, 4, 50], "gap_change": [2] * 5})
        weight = task.mixing(train, query)
        np.testing.assert_allclose(weight[:3], 0.25)
        self.assertAlmostEqual(weight[3], 1 - 0.75 * np.exp(-0.5))
        self.assertAlmostEqual(weight[4], 1.0)


if __name__ == "__main__":
    unittest.main()
