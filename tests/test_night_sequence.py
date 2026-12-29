"""Synthetic checks for time cutoffs, group weighting and neighborhood equivalence."""

import unittest

import numpy as np
import torch

from space_temp import movie_windows as mw
from space_temp import night_sequence as seq


def recording(end=44, change_after=None):
    """Small frame stack with no missing links or divisions."""
    doc = {
        "version": "v2",
        "positions": [],
        "tracks": [],
        "image_resolution": {"t_m": 12, "x_um": 1, "y_um": 1, "z_um": 2},
    }
    loc = np.random.default_rng(2).normal(size=(8, 3)).tolist()
    for t in range(end + 1):
        total = 1000 if change_after is not None and t > change_after else 10 + t
        doc["positions"].append(
            {
                "time_point": t,
                "coords_xyz_px": loc,
                "position_meta": {
                    "intensity": [total] * 8,
                    "intensity_volume": [1] * 8,
                },
            }
        )
    for point in loc:
        doc["tracks"].append(
            {"time_point_start": 0, "coords_xyz_px": [point] * (end + 1)}
        )
    return doc


class WindowTests(unittest.TestCase):
    def test_future_changes_only_target(self):
        a, b = [
            next(mw.build("rnd423xy01", recording(change_after=t))) for t in (None, 20)
        ]
        self.assertEqual(a.session, "rnd423")
        np.testing.assert_array_equal(a.x, b.x)
        self.assertFalse(np.array_equal(a.y, b.y))
        np.testing.assert_allclose(a.y, 50 / 30)
        np.testing.assert_allclose(a.x[:, 0, 0], 10 / 30)
        np.testing.assert_allclose(a.x[:, -1, 0], 1)

    def test_earliest_prefix_retains_later_losses(self):
        doc = recording()
        doc["tracks"][0]["coords_xyz_px"] = doc["tracks"][0]["coords_xyz_px"][:21]
        w = next(mw.build("rnd432xy03", doc))
        self.assertEqual(w.session, "rnd423")
        self.assertEqual(w.seen, 8)
        self.assertEqual(len(w.y), 7)

    def test_real_layer_matches_cached_neighbor_operator(self):
        torch.manual_seed(122)
        model = seq.SpatialHistory()
        xyz = torch.randn(17, 3)
        center = torch.randn(17, 3)
        expected = model.niche(center, xyz)
        pred = model.encode(center, mw.surroundings(center, xyz))
        torch.testing.assert_close(pred, expected, atol=1e-6, rtol=1e-5)

    def test_control_inputs(self):
        x = np.random.default_rng(92).normal(size=(10, 21, 9))
        f = lambda mode: seq.visible(x, mode, np.random.default_rng(5))
        spatial = f("sequence")
        np.testing.assert_array_equal(f("two_frames"), spatial[:, [0, -1]])
        np.testing.assert_array_equal(f("cell")[:, :, 3:], x[:, :, :3])
        np.testing.assert_array_equal(f("shuffled")[:, :, 3:], x[:, :, 6:])
        shuffled = f("scrambled")
        np.testing.assert_array_equal(shuffled[:, [0, -1]], spatial[:, [0, -1]])
        np.testing.assert_array_equal(
            np.sort(shuffled, axis=1), np.sort(spatial, axis=1)
        )
        self.assertFalse(np.array_equal(shuffled, spatial))

    def test_split_and_training_weights(self):
        movies = [
            "t20201111xy07",
            "t20201203xy30",
            "t20201203xy37",
            "rnd432xy03",
            "rnd423xy01",
            "WKS220_xy06",
        ]
        windows = [w for name in movies for w in mw.build(name, recording())]
        for tag, held, train, test in seq.splits(windows):
            self.assertTrue(all(w.begin == 0 for w in test))
            if tag != "expanded":
                self.assertTrue(all(w.series == "original" for w in train + test))
            if tag != "movie":
                self.assertTrue(all(w.session != held for w in train))
            p = seq.weights(train)
            ss = np.array([w.session for w in train for _ in w.y])
            sessions = set(ss)
            for code in sessions:
                self.assertAlmostEqual(p[ss == code].sum(), 1 / len(sessions))

    def test_small_fit_is_deterministic(self):
        torch.set_num_threads(1)
        gen = np.random.default_rng(43)
        x = gen.normal(size=(20, 21, 6))
        y = gen.normal(size=20)
        p = np.ones(20) / 20
        a, b = (seq.fit_predict(x, y, p, x[:3], 17, steps=3, batch=4) for _ in range(2))
        np.testing.assert_array_equal(a, b)
