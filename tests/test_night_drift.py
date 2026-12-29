"""Synthetic falsifiers for per-movie shifts and follow-up selection."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_drift as audit


class DriftTests(unittest.TestCase):
    def setUp(self):
        self.current = np.array([1.0, 2.0, 3.0, 4.0])
        self.frame = pd.DataFrame(
            {
                "persistence": self.current,
                "two": self.current + 0.5,
                "future": self.current + 0.5,
                "status": "ok",
            }
        )

    def test_pure_shift_cannot_improve_contrasts(self):
        result = audit.movie_scores(self.frame)
        self.assertAlmostEqual(result["gain"], 0.5)
        self.assertAlmostEqual(result["shift_only"], 0)
        self.assertAlmostEqual(result["centered"], 0.5)
        self.assertEqual(result["pairs"], 6)
        self.assertAlmostEqual(result["contrast_current"], result["contrast_two"])
        self.assertEqual(result["inversion_two"], 0)

    def test_scale_only_change_cannot_improve_order(self):
        new = self.current * 1.5
        result = audit.movie_scores(self.frame.assign(two=new, future=new))
        self.assertAlmostEqual(result["scale_only"], 0)
        self.assertGreater(result["contrast_current"], result["contrast_two"])
        self.assertEqual(result["inversion_current"], result["inversion_two"])

    def test_cell_specific_change_can_improve_order(self):
        changed = np.array([1.0, 3.0, 2.0, 4.0])
        result = audit.movie_scores(self.frame.assign(two=changed, future=changed))
        self.assertAlmostEqual(result["inversion_current"], 1 / 6)
        self.assertAlmostEqual(result["inversion_two"], 0)
        self.assertAlmostEqual(result["centered"], 0)
        self.assertGreater(result["shift_only"], 0)
        self.assertGreater(result["contrast_current"], result["contrast_two"])

    def test_ties_and_offsets(self):
        y = np.array([1.0, 1.0, 3.0])
        pred = np.array([1.0, 3.0, 3.0])
        mae, rate = audit.contrasts(pred, y)
        self.assertAlmostEqual(rate, 0.25)
        self.assertEqual((mae, rate), audit.contrasts(pred + 9, y - 2))
        with self.assertRaises(ValueError):
            audit.contrasts(pred, np.ones(3))

    def test_future_loss_does_not_redefine_shared_correction(self):
        g = self.frame.assign(two=self.current + np.arange(4))
        all_tracks = audit.movie_scores(g)
        g.loc[3, ["status", "future"]] = ["merged", np.nan]
        retained = audit.movie_scores(g)
        self.assertEqual(retained["retained"], 3)
        self.assertEqual(retained["forecasts"], 4)
        self.assertEqual(retained["pairs"], 3)
        self.assertEqual(retained["offset"], 1.5)
        self.assertEqual(retained["factor"], all_tracks["factor"])

    def test_separate_forecast_and_retained_weights(self):
        g = self.frame.assign(future=self.current)
        g.loc[2:, "status"] = "merged"
        movies = pd.DataFrame([audit.movie_scores(self.frame), audit.movie_scores(g)])
        enrolled = audit.aggregate(movies, "all", "forecasts")
        retained = audit.aggregate(movies, "all", "retained")
        self.assertAlmostEqual(enrolled["reduction_pct"], 0)
        self.assertAlmostEqual(retained["reduction_pct"], 50)

    def test_reference_mismatch_fails(self):
        g = self.frame.assign(movie="x", acquisition="q", condition="ablation")
        wrong = (
            g[["movie", "acquisition", "condition"]]
            .iloc[:1]
            .assign(
                forecasts=4,
                ok=4,
                persistence=1.0,
                two=1.0,
            )
        )
        with self.assertRaisesRegex(ValueError, "reproduce"):
            audit.tables(g, wrong)
