"""Checks for family coverage, alternative rank summaries and fixed selections."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_members as task


def example():
    meta = pd.DataFrame(
        {
            "movie": "A",
            "well": 1,
            "cell": range(1, 9),
            "root": [1, 1, 1, 2, 3, 4, 5, 6],
        }
    )
    families = meta.groupby(["movie", "well", "root"]).size().reset_index(name="size")
    for i, method in enumerate(task.MODELS):
        families["pick_" + method] = np.roll(np.arange(1, 7), i)

    # Cell 1 has one descendant ranked 9. Cell 2 has three averaging 6.
    # Cell 3 has none. Other registered cells supply the field denominator.
    terminal = pd.DataFrame(
        {
            "movie": "A",
            "registered": [True] * 10 + [False],
            "at_24": [99, 99, 99, 2, 5, 2, 6, 2, 1, 4, 8],
            "continuous_24": [True] * 8 + [False, True, True],
        }
    )
    for marker in task.t.MARKERS:
        terminal[marker] = [*range(1, 11), np.nan]
    return meta, families, terminal


class MemberTests(unittest.TestCase):
    def test_equal_cell_and_pooled_ranks_can_disagree(self):
        frame = task.members(*example(), False)
        first = frame.iloc[0]
        self.assertEqual((first.eligible, first.observed, first.descendants), (3, 2, 4))
        self.assertEqual(first["mean"], 0.75)
        self.assertTrue(first.hits and first.partial_hits)
        self.assertFalse(first.pooled_hits or first.n_plus_one_hits)
        self.assertFalse(first.min_hits or first.complete_hits)
        self.assertTrue(first.max_hits)
        self.assertEqual(
            frame.hits.sum(), frame.complete_hits.sum() + frame.partial_hits.sum()
        )

    def test_no_descendants_and_unregistered_descendants_both_spend_a_slot(self):
        frame = task.members(*example(), False)
        missing = frame.iloc[-2:]
        self.assertTrue(missing.lost.all())
        for key in (
            "hits",
            "complete",
            "partial",
            "min_hits",
            "max_hits",
            "pooled_hits",
        ):
            self.assertFalse(missing[key].any())
        self.assertEqual(task.counts(missing)["families"], 2)

    def test_strict_paths_keep_the_original_field_reference(self):
        original = task.members(*example(), False)
        strict = task.members(*example(), True)
        self.assertEqual(strict.iloc[0]["mean"], 0.6)
        self.assertEqual(strict.iloc[0].observed, 1)
        self.assertTrue(strict.iloc[1].complete_hits)
        self.assertFalse(strict.iloc[0].hits)
        for model in task.MODELS:
            key = "pick_" + model
            np.testing.assert_array_equal(original[key], strict[key])

    def test_shared_incomplete_family_cancels_from_bounds(self):
        frame = task.members(*example(), False)
        chosen = np.array([True, True, False, False, True, False])
        other = np.array([True, False, True, False, True, False])
        result = task.comparison(frame, chosen, other)
        self.assertEqual(result["shared"], 2)
        self.assertEqual(result["gain"], 1)
        self.assertEqual((result["min_gain"], result["max_gain"]), (1, 1))
        other = np.array([False, True, True, False, True, False])
        result = task.comparison(frame, chosen, other)
        self.assertEqual((result["min_gain"], result["max_gain"]), (0, 1))

    def test_different_roster_or_duplicate_selection_fails(self):
        meta, families, terminal = example()
        families.loc[0, "size"] = 4
        with self.assertRaisesRegex(ValueError, "membership"):
            task.members(meta, families, terminal, False)
        frame = task.members(*example(), False)
        frame.loc[0, "pick_direct5"] = 2
        with self.assertRaisesRegex(ValueError, "selection"):
            task.analyze({"current_cells": frame})

    def test_well_sums_and_prior_field_checks(self):
        modes = {}
        for mode in ("current_cells", "consecutive"):
            frame = task.members(*example(), mode == "consecutive")
            modes[mode] = pd.concat(
                [frame.assign(movie=f"F{j}", well=j // 3 + 1) for j in range(6)],
                ignore_index=True,
            )
        tables = task.analyze(modes)
        summary = tables["summary"]
        self.assertTrue((summary[summary.scope == "all"].families == 18).all())
        self.assertTrue((summary[summary.scope != "all"].families == 9).all())
        fields = tables["fields"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fields.csv"
            fields.to_csv(path, index=False)
            task.validate(fields, path)
            fields.loc[0, "lost"] += 1
            with self.assertRaisesRegex(ValueError, "Burst outcomes"):
                task.validate(fields, path)

    def test_changed_choice_fingerprint_blocks_test_endpoint_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "choices.csv").write_text("changed")
            tables = {"choices": pd.DataFrame({"hash": ["fixed"]})}
            with (
                patch.object(task.burst, "freeze", return_value=(tables, None, None)),
                patch.object(task.burst, "LOCK", path),
                patch.object(task.h, "endpoints") as labels,
                self.assertRaisesRegex(ValueError, "choices"),
            ):
                task.run(None)
            labels.assert_not_called()


if __name__ == "__main__":
    unittest.main()
