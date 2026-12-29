"""Offline checks for the four-hour forecasting search."""

import unittest

import numpy as np
import pandas as pd

from space_temp.sweep_time import (
    FEATURES,
    SELECT,
    predict,
    prefix,
    rank_candidates,
    residual_bank,
    sweep,
)


def synthetic():
    features = {name for names in FEATURES.values() for name in names}
    rows = []
    for m, (movie, date) in enumerate([("a", 1), ("b", 2), ("c", 2)]):
        for i in range(m + 2):
            row = {name: 1.0 for name in features}
            row.update(
                movie=movie,
                date=date,
                start=1,
                mid=2,
                now=3,
                anchor=2,
                dense_mean=2,
                dense_median=2,
                dense_trim=2,
                depth_mean=i,
                recent1=3,
                recent2=3,
                future=2 + m + i / 5,
            )
            rows.append(row)
    return pd.DataFrame(rows)


class TimeSearchTests(unittest.TestCase):
    def test_new_features_ignore_post_cutoff_frames_and_use_physical_distance(self):
        doc = {
            "image_resolution": {"x_um": 2, "y_um": 1, "z_um": 3},
            "tracks": [{"coords_xyz_px": [[0, 0, 2]] * 41}],
            "positions": [
                {
                    "time_point": i,
                    "coords_xyz_px": [[0, 0, 2], [1 + i / 20, 0, 2]],
                    "position_meta": {"intensity": [2, 6], "intensity_volume": [2, 2]},
                }
                for i in range(41)
            ],
        }
        row = {"track": 0, "start": 0.5, "mid": 0.5, "now": 0.5}
        (before,) = prefix(doc, [row.copy()])
        self.assertEqual(before["depth_mean"], 6)
        self.assertEqual(before["gap_change"], 2)
        for frame in doc["positions"][21:]:
            frame["position_meta"]["intensity"] = [999, 0]
        doc["tracks"][0]["coords_xyz_px"][21:] = [[1, 2, 3]] * 20
        self.assertEqual(prefix(doc, [row.copy()]), [before])
        doc["positions"][2]["coords_xyz_px"][0] = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, "Missing prefix observation"):
            prefix(doc, [row.copy()])

    def test_exclude_labels_and_overlapping_movies(self):
        df = synthetic()
        a = df[df.movie == "a"]
        b = df[df.movie == "b"]
        with self.assertRaises(ValueError):
            predict(a, b)
        with self.assertRaises(ValueError):
            predict(a, a.drop(columns="future"))
        self.assertEqual(rank_candidates(a), ["anchor"])
        self.assertCountEqual(rank_candidates(pd.concat([a, b])), SELECT)

    def test_reverse_gap_is_an_inference_control_only(self):
        df = synthetic()
        df["gap_change"] = np.arange(len(df)) + 0.5
        train = df[df.movie != "c"]
        test = df[df.movie == "c"].drop(columns="future")
        real = predict(train, test)
        reversed_test = test.assign(gap_change=-test.gap_change)
        reversed_result = predict(train, reversed_test, individual=False)
        np.testing.assert_allclose(
            real["geometry_reverse_gap"], reversed_result["geometry"]
        )
        self.assertNotIn("geometry_reverse_gap", SELECT)

    def test_replication_cannot_increase_one_movies_weight(self):
        df = synthetic()
        train = df[df.movie != "c"]
        duplicated = pd.concat([train, train[train.movie == "a"]])
        test = df[df.movie == "c"].drop(columns="future")
        a = dict(residual_bank(train, test, FEATURES["geometry"]))
        b = dict(residual_bank(duplicated, test, FEATURES["geometry"]))
        for key, val in a.items():
            np.testing.assert_allclose(val, b[key])

    def test_train_only_selection_and_date_holdout(self):
        df = synthetic()
        folds, summary = sweep(df)
        mean = summary.query("model == 'persistence' and holdout == 'movie'").mae.item()
        expected = np.mean([0.9, 0.2, 1.3])
        self.assertAlmostEqual(mean, expected)
        held = folds.query(
            "movie == 'c' and holdout == 'date' and model == 'nested_top4'"
        )
        self.assertEqual(held.train_n.item(), 2)
        self.assertEqual(held.selected.item(), "anchor")
        df.loc[df.movie == "c", "future"] = 200
        changed, _ = sweep(df)
        q = "movie == 'c' and holdout == 'movie' and model == 'nested_top4'"
        picks = folds.query(q).selected.item()
        self.assertEqual(len(picks.split("|")), 4)
        self.assertEqual(picks, changed.query(q).selected.item())
        self.assertNotEqual(folds.query(q).mae.item(), changed.query(q).mae.item())
