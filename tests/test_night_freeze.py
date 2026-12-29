import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_freeze as task


class ForecastLockTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(
            {
                "movie": ["a", "b", "a"],
                "acquisition": ["a", "b", "a"],
                "condition": "test",
                "track": [0, 0, 1],
                "start": [1.1, 1.2, 0.7],
                "mid": [0.6, 0.1, 0.5],
                "now": [0.9, 1.0, 0.5],
                "recent1": 0.7,
                "recent2": 0.8,
            }
        )
        self.rows["anchor"] = (self.rows.start + self.rows.now) / 2
        self.train = pd.DataFrame()
        self.stub = {
            k: np.ones(3)
            for k in [
                "ordinary_geometry",
                "robust_blend",
                "sparse_robust_blend",
                "nested_top4",
            ]
        }

    def test_outcomes_and_duplicate_forecasts_are_rejected(self):
        for key in ("status", "future"):
            with self.assertRaises(ValueError):
                task.predict(self.train, self.rows.assign(**{key: 1}))
        with self.assertRaises(ValueError):
            task.predict(self.train, self.rows.assign(track=0))

    def test_primary_forecasts_do_not_need_middle_frames(self):
        with patch.object(task.night_time, "predictions", return_value=self.stub):
            a = task.predict(self.train, self.rows)
            b = task.predict(self.train, self.rows.assign(mid=10, recent1=4, recent2=7))
        for k in ("two", "persistence", "shrink"):
            np.testing.assert_equal(a[k].to_numpy(), b[k].to_numpy())
        np.testing.assert_allclose(a.two, [1, 0.6, 1.1])
        self.assertFalse(np.array_equal(a.three, b.three))

    def test_digest_tracks_alignment_and_each_forecast(self):
        with patch.object(task.night_time, "predictions", return_value=self.stub):
            a = task.predict(self.train, self.rows)
        fp = task.fingerprint(a)
        pd.testing.assert_frame_equal(fp, task.fingerprint(a.iloc[::-1]))
        for col in ["start", "track", *task.MODELS]:
            changed = a.copy()
            changed.loc[0, col] += 1
            self.assertNotEqual(
                task.fingerprint(changed).sha256.iloc[0], fp.sha256.iloc[0]
            )
