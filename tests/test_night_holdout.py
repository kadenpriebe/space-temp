import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_holdout as task


class NewRecordingTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame(
            {
                "movie": "a",
                "acquisition": "a",
                "condition": "ablation",
                "track": [0, 1, 2],
                "start": [1.0, 0.5, 0.1],
                "persistence": [0.3, 1.0, 0.9],
            }
        )
        self.x["two"] = (self.x.start + self.x.persistence) / 2
        for name in task.lock.MODELS:
            if name not in self.x:
                self.x[name] = 1.0
        self.y = pd.DataFrame(
            {
                "movie": "a",
                "track": [0, 1, 2],
                "future": [0.7, 0.85, np.nan],
                "status": ["ok", "ok", "ended_or_missing_link"],
            }
        )
        self.f = task.align(self.x, self.y)

    def test_wrong_predictions_stop_before_outcomes(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(task.movies, "resolve_outcomes") as read,
        ):
            fp = Path(folder) / "locked.csv"
            task.lock.fingerprint(self.x).to_csv(fp, index=False)
            with self.assertRaisesRegex(ValueError, "lock"):
                task.open_after_check(self.x.assign(two=0), Path(folder), fp)
            read.assert_not_called()

    def test_shuffle_uses_every_pre_cutoff_track(self):
        result = task.one_movie(self.f)
        vals = [
            np.mean(
                np.abs(
                    self.y.future.to_numpy()[:2]
                    - (self.x.persistence.to_numpy()[:2] + np.array(p[:2])) / 2
                )
            )
            for p in itertools.permutations(self.x.start)
        ]
        self.assertAlmostEqual(np.mean(vals), result["shuffled_start"])

    def test_bounds_cover_any_missing_value(self):
        r = task.one_movie(self.f)
        for y in (-5, 0.1, 0.7, 3):
            f = self.f.copy()
            f.loc[2, ["status", "future"]] = ["ok", y]
            gain = ((f.future - f.persistence).abs() - (f.future - f.two).abs()).mean()
            self.assertGreaterEqual(gain, r["lower"] - 1e-12)
            self.assertLessEqual(gain, r["upper"] + 1e-12)

    def test_missing_key_is_not_silently_removed(self):
        with self.assertRaises(ValueError):
            task.align(self.x, self.y.iloc[1:])

    def test_equality_counts_both_conditions(self):
        s = pd.DataFrame(
            {
                "group": ["primary", *task.PRIMARY],
                "groups": [2, 1, 1],
                "persistence": [1, 1, 1],
                "two": [0.95, 0.96, 0.94],
                "gain": [0.05, 0.04, 0.06],
            }
        )
        self.assertEqual(task.decision(s), "pass")
        s.loc[1, "gain"] = 0
        self.assertEqual(task.decision(s), "miss")

    def test_primary_averages_prefixes_and_tracks_attrition(self):
        g = pd.concat(
            [
                self.f.assign(movie=v, acquisition=u, future=self.f.future.mul(m))
                for v, u, m in [
                    ("a", "rnd423", 1),
                    ("b", "rnd423", 2),
                    ("c", "rnd432", 3),
                ]
            ]
        )
        by, summary = task.tables(g)
        primary = summary.set_index("group").loc["primary"]
        self.assertEqual(primary.forecasts, 9)
        self.assertEqual(primary.retained, 6)
        self.assertAlmostEqual(primary.two, np.average(by.two, weights=[1, 1, 2]))
        self.assertAlmostEqual(
            summary.set_index("group").loc["by_session", "two"], by.two.mean()
        )
