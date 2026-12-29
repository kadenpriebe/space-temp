"""Unit and consistency checks for the frozen two-direction schedule comparison."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_agreement as task


def toy_meta():
    return pd.DataFrame(
        {
            "movie": "A",
            "well": 1,
            "cell": [1, 2, 3, 4, 5, 6],
            "root": [1, 1, 2, 3, 4, 5],
        }
    )


def toy_grid():
    rows = []
    for date in task.t.DATES:
        for i in range(7):
            rows.append(
                {
                    "method": str(i),
                    "test": date,
                    "mode": "current_cells",
                    "min_hit_gain": [-1, 0, 1, 2, 3, 3, 3][i],
                    "choice_pass": i >= 4,
                    "markers_pass": i < 6 if date == task.t.TRAIN else i != 5,
                    "isl1_pass": i < 5,
                    "family_pass": True if date == task.t.TRAIN else pd.NA,
                    "zero_pass": i % 2 == 0,
                    "binary_pass": True,
                }
            )
    return pd.DataFrame(rows)


class AgreementTests(unittest.TestCase):
    def test_rank_criteria_preserve_ties_and_invalid_targets(self):
        truth = np.arange(5.0)
        estimates = np.column_stack([truth, -truth, np.ones(5)])
        np.testing.assert_allclose(task.correlations(truth, estimates), [1, -1, 0])
        self.assertTrue(np.isnan(task.correlations(truth[:4], estimates[:4])).all())
        self.assertTrue(np.isnan(task.correlations(np.ones(5), estimates)).all())
        with self.assertRaisesRegex(ValueError, "field inputs"):
            task.correlations(truth, estimates[:, :1] * np.nan)

    def test_all_cutoff_members_contribute_to_forecasts(self):
        meta = toy_meta()
        family = meta[task.slots.KEY].drop_duplicates().reset_index(drop=True)
        predictions = {"test": np.column_stack([[2, 10, 4, 3, 2, 1], np.zeros((6, 2))])}
        family["pick_test"] = [1, 2, 3, 4, 5]
        values, choices = task.forecast_means(meta, predictions, family)
        np.testing.assert_array_equal(values[:, 0], [6, 4, 3, 2, 1])
        np.testing.assert_array_equal(choices[:, 0], [True, True, True, False, False])
        family["pick_test"] = [2, 1, 3, 4, 5]
        with self.assertRaisesRegex(ValueError, "disagree"):
            task.forecast_means(meta, predictions, family)

    def test_exact_family_ties_after_averaging_and_partial_followup(self):
        meta = toy_meta()
        cells = meta[["movie", "cell"]].assign(
            matches=[1, 1, 2, 1, 1, 0],
            ISL1=[0.2, 0.4, 0.3, 0.8, 0.6, np.nan],
        )
        family = meta[task.slots.KEY].drop_duplicates()
        truth = task.family_targets(meta, cells, family, {"A": 10})
        self.assertNotEqual((0.2 + 0.4) / 2, 0.3)
        self.assertEqual(truth[0], truth[1])
        np.testing.assert_array_equal(truth, [0.3, 0.3, 0.8, 0.6, np.nan])
        cells.loc[0, ["matches", "ISL1"]] = [0, np.nan]
        self.assertEqual(task.family_targets(meta, cells, family, {"A": 10})[0], 0.4)
        cells.loc[1, "ISL1"] = 0.403
        with self.assertRaisesRegex(ValueError, "stain rank"):
            task.family_targets(meta, cells, family, {"A": 10})

    def test_missing_family_affects_utility_but_not_observed_rank(self):
        truth = np.array([0.75, 0.95, 0.74, 0.5, 0.1, np.nan])
        estimates = np.column_stack([[5, 4, 3, 2, 1, 6], [5, 4, 3, 2, 1, 0]])
        table = task.family_scores(
            truth, estimates, estimates.argsort(0).argsort(0) >= 3
        )
        self.assertEqual(table["family"][0], table["family"][1])
        self.assertLess(table["zero"][0], table["zero"][1])
        self.assertLess(table["binary"][0], table["binary"][1])
        np.testing.assert_array_equal(table["hits"], [2, 2])
        np.testing.assert_array_equal(table["lost"], [1, 0])
        with self.assertRaisesRegex(ValueError, "three fixed"):
            task.family_scores(truth, estimates, estimates >= 2)

    def test_same_rules_for_rank_and_zero_credit_for_lost_slots(self):
        columns = []
        for name, rank, hits in [
            ("current", [0.1] * 4, [0, 1, 0, 1]),
            ("burst_direct", [0.2] * 4, [0, 1, 0, 1]),
            ("A", [0.4, 0.4, 0.1, 0.1], [1, 2, 1, 0]),
            ("B", [0.4, 0.4, 0.4, 0.1], [1, 2, 0, 1]),
        ]:
            columns.append(
                pd.DataFrame(
                    {
                        "movie": list("abcd"),
                        "method": name,
                        **{role: rank for role in task.RANKINGS},
                        "hits": hits,
                        "lost": 0,
                    }
                )
            )
        frame = pd.concat(columns, ignore_index=True)
        outcome = task.comparisons(frame, 4).set_index("method")
        self.assertFalse(outcome.loc["A", "choice_pass"])  # One field lost.
        self.assertTrue(outcome.loc["B", "choice_pass"])
        for role in task.RANKINGS:
            self.assertFalse(outcome.loc["A", role + "_pass"])  # Exactly half win.
            self.assertTrue(outcome.loc["B", role + "_pass"])
        frame.loc[frame.movie == "a", "family"] = np.nan
        self.assertTrue(task.comparisons(frame, 4).family_pass.isna().all())

    def test_joint_counts_follow_the_same_schedule_across_dates(self):
        grid = toy_grid()
        totals, overlap = task.counts(grid, set(grid.method))
        both = totals[totals.test.eq("both")].set_index("ranking")
        self.assertEqual(both.loc["markers", "rank"], 5)
        self.assertEqual(both.loc["markers", "joint"], 1)
        self.assertEqual(both.loc["family", "status"], "inconclusive")
        self.assertTrue(pd.isna(both.loc["family", "rank"]))
        for key in ["loss_somewhere", "tie_minimum", "one_short", "lost_field"]:
            self.assertEqual(both.loc["markers", key], 1)
        row = overlap[
            overlap.test.eq("both")
            & overlap.left.eq("markers")
            & overlap.right.eq("choice")
        ].iloc[0]
        self.assertEqual(
            (row.left_only, row.right_only, row.both, row.neither), (4, 2, 1, 0)
        )
        with self.assertRaisesRegex(ValueError, "schedule or transfer"):
            task.counts(grid.iloc[1:], set(grid.method))

    def test_roundoff_win_is_only_removed_in_the_sensitivity_check(self):
        fields = pd.DataFrame(
            {
                "test": "A",
                "mode": "current_cells",
                "movie": list("abcd") * 3,
                "method": np.repeat(["current", "burst_direct", "candidate"], 4),
                **{role: [0.0] * 8 + [0.2, 0.2, 1e-16, 0.0] for role in task.RANKINGS},
                "hits": 1,
                "lost": 0,
            }
        )
        grid = task.comparisons(fields, 4).assign(test="A", mode="current_cells")
        strict = task.tolerance_check(fields, grid)
        self.assertTrue(grid.loc[grid.method == "candidate", "markers_pass"].item())
        self.assertFalse(
            strict.loc[strict.method == "candidate", "markers_pass"].item()
        )

    def test_lock_mismatch_blocks_additional_scoring(self):
        with (
            patch.object(
                task.reverse, "checked", side_effect=ValueError("Changed lock")
            ),
            patch.object(task.h, "endpoints") as labels,
            self.assertRaisesRegex(ValueError, "Changed lock"),
        ):
            task.run(None)
        labels.assert_not_called()


if __name__ == "__main__":
    unittest.main()
