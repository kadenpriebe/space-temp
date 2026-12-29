"""Offline checks with synthetic reporter profiles."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from space_temp.temporal.forecast import FRAMES, evaluate, extract
from space_temp.temporal.get_tracks import FILES


class TemporalTests(unittest.TestCase):
    def test_date_holdout_excludes_other_movies_on_same_date(self):
        rows = []
        for movie, date, target in [("a", 1, 2), ("b", 2, 50), ("c", 2, 1)]:
            for now in (0.5, 1.5):
                rows.append(
                    {
                        "movie": movie,
                        "date": date,
                        "now": now,
                        "future": target,
                        "start": 1,
                        "mid": 1,
                        "recent1": 1,
                        "recent2": 1,
                        "neighbor": 1,
                        "distance": 1,
                        "depth": 1,
                    }
                )
        df = pd.DataFrame(rows)
        scores = evaluate(df, "date").query("movie == 'c'").set_index("model")
        self.assertEqual(scores.loc["history", "train_n"], 2)
        self.assertEqual(scores.loc["history", "mae"], 1.0)
        self.assertEqual(scores.loc["persistence", "mae"], 0.5)
        self.assertEqual(scores.loc["median", "balanced_accuracy"], 1.0)
        self.assertTrue(pd.isna(scores.loc["persistence", "balanced_accuracy"]))
        self.assertTrue((evaluate(df, "movie").train_n == 4).all())

    def test_cutoff_scaling_and_neighbors_ignore_future_values(self):
        doc = {
            "image_resolution": {"t_m": 12, "x_um": 1, "y_um": 1, "z_um": 2},
            "positions": [
                {
                    "time_point": t,
                    "coords_xyz_px": [[i, 0, 1] for i in range(7)],
                    "position_meta": {
                        "intensity": [2, 4, 6, 8, 10, 12, 14],
                        "intensity_volume": [2] * 7,
                    },
                }
                for t in FRAMES
            ],
            "tracks": [{"time_point_start": 0, "coords_xyz_px": [[0, 0, 1]] * 41}],
        }
        doc["positions"][-1]["position_meta"]["intensity"] = [80] * 7
        data = json.dumps(doc).encode()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "t20210101xy00.aut"
            path.write_bytes(data)
            with patch.dict(
                FILES, {path.name: (0, 0, hashlib.sha256(data).hexdigest())}
            ):
                (row,) = extract(path)
                self.assertEqual(row["now"], 0.25)
                self.assertEqual(row["neighbor"], 1.0)
                self.assertEqual(row["future"], 10.0)
                self.assertEqual(row["distance"], 3.0)
                self.assertEqual(row["depth"], 2.0)
                path.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "Checksum"):
                    extract(path)
