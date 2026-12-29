import unittest
from unittest.mock import patch

import pandas as pd

from space_temp import night_return as study
from space_temp import night_return_score as check


def fixture():
    return pd.DataFrame(
        [
            {
                "condition": cond,
                "date": f"{cond}-{d}",
                "movie": f"{cond}{d}",
                "forecasts": 12,
                "retained": n,
                **{m: 1.0 for m in study.MODELS},
                "own": 0.9,
            }
            for cond in check.GROUPS
            for d, n in enumerate([5, 10])
        ]
    )


class TestReturnScorer(unittest.TestCase):
    def test_thresholds_and_date_minimum(self):
        scores = check.summarize(fixture())
        self.assertTrue(check.decisions(scores)["passed"])
        for key in ["current", "two", "other"]:
            bad = fixture()
            bad[key] = 0.91
            self.assertFalse(check.decisions(check.summarize(bad))["passed"])
        missing = fixture()
        missing.loc[0, "retained"] = 0
        measures = check.summarize(missing)
        self.assertFalse(check.decisions(measures)["passed"])
        self.assertEqual(measures.iloc[0].forecasts, 72)
        self.assertEqual(measures.iloc[0].movies, 5)

    def test_track_reversal_is_a_failure(self):
        sample = fixture()
        sample["own"] = [0.3, 1.5] * 3
        results = check.summarize(sample)
        self.assertAlmostEqual(results.iloc[0].own, 0.9)
        self.assertAlmostEqual(results.iloc[2].own, 1.1)
        self.assertFalse(check.decisions(results)["passed"])

    def test_verify_every_forecast_before_followup(self):
        query = pd.DataFrame([{"point": (0, 0, 1), **{m: 1 for m in study.MODELS}}])
        key = study.fingerprint(query, 1)
        locks = pd.DataFrame({"movie": ["x", "y"], "sha256": [key, key]})
        with patch.object(study, "outcomes") as label, self.assertRaises(ValueError):
            check.measure({}, locks, {"x": (query, 1), "y": (query, 2)})
        label.assert_not_called()
