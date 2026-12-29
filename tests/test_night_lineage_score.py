"""Synthetic outcomes and checks that no evaluation can bypass the forecast lock."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_lineage_score as s


def example():
    rows, ys = [], []
    for i in range(6):
        for j in range(12):
            rows.append(
                {
                    "movie": f"M{i}",
                    "well": i // 3 + 1,
                    "cell": j,
                    "founder": j // 2,
                    "ancestor": j,
                    "representative": j % 2 == 0,
                }
            )
            ys.append([j, j**2, 12 - j])
    scores = pd.DataFrame(ys, columns=s.t.MARKERS).assign(status="ok")
    cohort = s.lock.Cohort((), pd.DataFrame(rows), pd.DataFrame())
    pred = {k: np.asarray(ys, dtype=float) for k in s.lock.METHODS}
    return cohort, pred, scores


class LineageScoreTests(unittest.TestCase):
    def test_bad_fingerprint_stops_before_loading_any_labels(self):
        with (
            patch.object(
                s.lock, "fingerprint", return_value=pd.DataFrame({"changed": [1]})
            ),
            patch.object(s.lock, "labels") as labels,
            self.assertRaisesRegex(ValueError, "fingerprint"),
        ):
            s.open_after_check(".", None, None)
        labels.assert_not_called()

    def test_founder_means_follow_ranking_not_raw_brightness(self):
        raw = np.array([[0.1, 40.0], [100.0, 30.0], [0.2, 2.0], [0.3, 100.0]])
        agg = s.founder_ranks(raw, np.array([4, 4, 2, 1]))
        np.testing.assert_allclose(agg, [[3.0, 4.0], [2.0, 1.0], [2.5, 2.5]])

    def test_representative_loss_does_not_promote_the_sibling(self):
        cohort, pred, scores = example()
        scores.loc[[0, 2], "status"] = "interrupted"
        scores.loc[[0, 2], list(s.t.MARKERS)] = np.nan
        out = s.evaluate(cohort, pred, scores, scores)
        reps = out["fields"].query("mode=='representatives' and movie=='M0'")
        self.assertEqual(reps.units.unique().tolist(), [4])
        self.assertTrue(reps.day.isna().all())
        families = out["fields"].query("mode=='founders' and movie=='M0'")
        self.assertEqual(families.units.unique().tolist(), [6])
        self.assertFalse(families.day.isna().any())
        self.assertTrue(
            out["summary"].query("mode=='representatives'")["mean"].isna().all()
        )

    def test_each_field_and_marker_has_equal_weight(self):
        cohort, pred, scores = example()
        pred["day"][:12, 0] *= -1.0
        summary = s.evaluate(cohort, pred, scores, scores)["summary"]
        row = summary.query("mode=='registered' and method=='day'").iloc[0]
        self.assertAlmostEqual(row["mean"], 1 - 2 / 18)
        self.assertAlmostEqual(row["ISL1"], 1 - 2 / 6)
        self.assertAlmostEqual(row["well1"], 1 - 2 / 9)
        self.assertAlmostEqual(row["well2"], 1.0)

    def test_joint_references_well_and_marker_thresholds(self):
        cohort, pred, scores = example()
        summary = s.evaluate(cohort, pred, scores, scores)["summary"]
        cols = ["mean", "well1", "well2", *s.t.MARKERS]
        summary[cols] = 0.2
        summary.loc[summary.method == "day", cols] = 0.24
        summary.loc[summary.method == "recent", "SOX2"] = 0.25

        def verdict():
            return s.decision(summary).set_index("comparison").loc["primary", "outcome"]

        self.assertEqual(verdict(), "pass")
        summary.loc[summary.method == "tracked", "NANOG"] = 0.25
        self.assertEqual(verdict(), "miss")
        summary.loc[summary.method == "tracked", "NANOG"] = 0.22
        summary.loc[summary.method == "recent", "well1"] = 0.25
        self.assertEqual(verdict(), "miss")
        summary.loc[summary.method == "recent", "well1"] = np.nan
        self.assertEqual(verdict(), "inconclusive")


if __name__ == "__main__":
    unittest.main()
