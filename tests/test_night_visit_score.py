"""Synthetic checks for the visit comparison and the order of endpoint access."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_lineage as model
from space_temp import night_teague as t
from space_temp import night_visit as visits
from space_temp import night_visit_score as score


def comparison():
    result = pd.DataFrame(
        {
            "scope": score.SCOPES,
            "hour": 24,
            "mode": "current_cells",
            "tracking": 0.21,
            "current": 0.25,
            "ordered": 0.35,
        }
    )
    for k in visits.BUDGETS:
        result[f"selected{k}"] = 0.34
        result[f"even{k}"] = 0.30
    return result


class VisitScoreTests(unittest.TestCase):
    def test_lock_mismatch_stops_before_held_outcomes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "predictions.csv").write_text("mismatch")
            output = {"predictions": pd.DataFrame({"cell": [0]})}
            with (
                patch.object(visits, "freeze", return_value=(output, None, None, None)),
                patch.object(score.h, "endpoints") as held,
                self.assertRaisesRegex(ValueError, "lock mismatch"),
            ):
                score.score(None, path)
            held.assert_not_called()

    def test_recovery_and_optimization_are_separate(self):
        table = comparison()
        table["even5"] = 0.335
        outcome = score.decision(table, 5)
        self.assertEqual(outcome["recovery"], "pass")
        self.assertEqual(outcome["timing"], "miss")
        self.assertAlmostEqual(outcome["fraction"], 0.9)
        table["even5"] = 0.28
        table["selected5"] = 0.31
        outcome = score.decision(table, 5)
        self.assertEqual(outcome["recovery"], "miss")
        self.assertEqual(outcome["timing"], "pass")

    def test_both_wells_and_two_markers_are_required(self):
        data = comparison()
        data.loc[data.scope == "well2", "selected5"] = 0.24
        self.assertEqual(score.decision(data, 5)["recovery"], "miss")
        data = comparison()
        data.loc[data.scope.isin(["ISL1", "SOX2"]), "tracking"] = 0.37
        self.assertEqual(score.decision(data, 5)["recovery"], "miss")

    def test_a_weak_dense_advantage_is_inconclusive(self):
        data = comparison()
        data["ordered"] = 0.26
        result = score.decision(data, 5)
        self.assertEqual(result["recovery"], "inconclusive")
        self.assertTrue(np.isnan(result["fraction"]))
        self.assertEqual(result["timing"], "pass")

    def test_robustness_requires_the_promised_grid_and_alternative_roster(self):
        data = comparison()
        series = pd.concat([data, data.assign(mode="fixed_families")])
        grid = pd.DataFrame(model.GRID, columns=["kernel", "penalty"])
        grid = grid.assign(scope="all", selected5=0.31, current=0.25)
        grid.loc[:3, "selected5"] = 0.20

        def assess():
            return score.decisions(series, grid, data)[1].iloc[0]

        self.assertEqual(assess().robust, "pass")
        grid.loc[4, "selected5"] = 0.2
        self.assertEqual(assess().robust, "miss")
        grid.loc[4, "selected5"] = 0.31
        data["current"] = 0.35
        self.assertEqual(assess().robust, "miss")

    def test_equal_weights_and_inconclusive_propagation(self):
        fields = pd.DataFrame(
            [
                {
                    "hour": 24,
                    "mode": "current_cells",
                    "well": j // 3 + 1,
                    "movie": str(j),
                    "marker": marker,
                    "units": j + 5,
                    "current": 0.1 * j,
                }
                for j in range(6)
                for marker in t.MARKERS
            ]
        )
        out = score.summarize(fields).set_index("scope")
        self.assertAlmostEqual(out.loc["all", "current"], 0.25)
        self.assertEqual(out.loc["all", "units"], 45)
        fields.loc[0, "current"] = np.nan
        out = score.summarize(fields).set_index("scope")
        self.assertTrue(np.isnan(out.loc["all", "current"]))
        self.assertFalse(np.isnan(out.loc["well2", "current"]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            score.summarize(fields.iloc[1:])

    def test_matched_roster_and_consecutive_outcomes_are_distinct(self):
        from types import SimpleNamespace

        meta = pd.DataFrame({"movie": "A", "cell": np.arange(1, 7), "well": 1})
        ids = np.array([1, 2, 3, 4, 5, 6, 1])
        terminal = pd.DataFrame(
            {
                "movie": "A",
                "at_24": ids,
                "registered": True,
                "continuous_24": [True, True, True, True, True, False, False],
                **{key: [1, 2, 3, 4, 5, 6, 7] for key in t.MARKERS},
            }
        )
        run = SimpleNamespace(view=SimpleNamespace(meta=meta))
        p = {"score": np.repeat(np.arange(6)[:, None], 3, axis=1)}
        result = score.evaluate(
            24,
            run,
            terminal,
            {"A": None},
            p,
            ["current_cells", "same_cells", "consecutive"],
        )
        truth = result.groupby("mode")[["units", "score"]].mean()
        self.assertEqual(truth.loc["current_cells", "units"], 6)
        self.assertEqual(truth.loc["same_cells", "units"], 5)
        self.assertEqual(truth.loc["consecutive", "units"], 5)
        self.assertAlmostEqual(truth.loc["consecutive", "score"], 1)
        self.assertLess(truth.loc["same_cells", "score"], 1)
        summary = score.follow_up(run, terminal).iloc[0]
        self.assertEqual(summary.lost, 1)
        self.assertEqual(summary.fewer_descendants, 1)
        self.assertEqual(summary.same_cells_descendants, 6)
        self.assertEqual(summary.continuous_descendants, 5)

    def test_field_omissions_preserve_equal_well_weights(self):
        data = pd.DataFrame(
            [
                {
                    "hour": 24,
                    "mode": "current_cells",
                    "well": i // 3 + 1,
                    "movie": i,
                    "marker": marker,
                    "units": 20,
                    "tracking": 0,
                    "current": 0,
                    "ordered": 0.2,
                    "reassigned": 0,
                    "even5": 0,
                    "selected5": bool(i >= 3),
                }
                for i in range(6)
                for marker in t.MARKERS
            ]
        )
        out = score.omissions(data)
        np.testing.assert_allclose(out.vs_even, 0.5)
        np.testing.assert_array_equal(out.units, 100)
