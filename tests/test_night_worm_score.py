"""Test scoring after prediction checks using artificial embryo trajectories."""

import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_worm as lock
from space_temp import night_worm_score as score


def sample():
    return pd.DataFrame(
        {
            "movie": "20000101_1",
            "date": "20000101",
            "cutoff": 10,
            "cell": ["A", "B", "C"],
            "history_s": 360,
            "lead_s": 360,
            "iqr": 2.0,
            "older": [-2.0, 3.0, 40.0],
            "persistence": [2.0, 5.0, 8.0],
            "two": [0.0, 4.0, 24.0],
            "shrink": [3.5, 5.0, 6.5],
            "neighbors": [3.0, 5.0, 6.0],
            "status": ["ok", "ok", "not_continuous"],
            "future": [0.0, 4.0, np.nan],
        }
    )


class ScoringTests(unittest.TestCase):
    def test_check_precedes_any_target_read(self):
        frame = sample()[lock.FIELDS]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prediction.csv"
            lock.fingerprint(frame).to_csv(path, index=False)
            bad = frame.assign(iqr=4.0)
            with (
                patch.object(lock, "rows") as reader,
                self.assertRaisesRegex(ValueError, "fingerprint"),
            ):
                score.open_after_check(bad, Path(d), path)
            reader.assert_not_called()

    def test_gaps_branches_and_nonfinite_labels(self):
        before = sample()[lock.FIELDS]
        followup = pd.DataFrame(
            [
                (cell, t, 3.0 if cell != "B" else np.nan)
                for cell in ("A", "B", "C", "Ca", "Cp")
                for t in range(11, 15)
                if not (cell == "C" and t == 12)
            ],
            columns=["cell", "frame", "blot"],
        )
        frame = score.resolve(before, followup)
        self.assertEqual(
            frame.status.tolist(), ["ok", "nonfinite_target", "not_continuous"]
        )
        self.assertEqual(frame.future.notna().tolist(), [True, False, False])
        with self.assertRaises(ValueError):
            score.resolve(before, pd.concat([followup, followup.iloc[[0]]]))

    def test_shuffled_control_includes_lost_cells(self):
        frame = sample()
        obtained = score.embryo(frame)
        errors = []
        for perm in itertools.permutations(frame.older):
            predicted = (frame.persistence + np.array(perm)) / 2
            errors.append((frame.future - predicted).abs().mean())
        self.assertAlmostEqual(obtained["shuffled"], np.mean(errors) / 2)
        self.assertEqual(obtained["retained"], 2)

    def test_bounds_reached_for_extreme_missing_signal(self):
        frame = sample()
        result = score.embryo(frame)
        gains = []
        for value in (-1000.0, 1000.0):
            y = frame.future.fillna(value)
            gains.append(
                ((y - frame.persistence).abs() - (y - frame.two).abs()).mean() / 2
            )
        self.assertEqual(min(gains), result["persistence_lower"])
        self.assertEqual(max(gains), result["persistence_upper"])

    def test_date_weighting_and_undefined_scale(self):
        groups = []
        for i in range(9):
            name = f"recording{i}"
            frame = sample().assign(date=str(i // 2), movie=name)
            if i == 8:
                frame["persistence"] += 20
            groups.append(frame)
        full = pd.concat(groups, ignore_index=True)
        result = score.tables(full)
        summary = result["summary"].iloc[0]
        self.assertEqual(summary.retained, 18)
        self.assertAlmostEqual(summary.persistence, 0.75 + 10 / 5)
        self.assertEqual(summary.decision, "pass")
        full.loc[full.movie == "recording8", "iqr"] = 0.0
        self.assertEqual(score.tables(full)["summary"].decision.item(), "inconclusive")

    def test_can_miss_even_with_a_large_overall_lead(self):
        groups = []
        for i in range(9):
            frame = sample().assign(date=str(i // 2), movie=str(i))
            if i < 4:
                frame["persistence"] = frame.two
            groups.append(frame)
        decision = score.tables(pd.concat(groups, ignore_index=True))["summary"].iloc[0]
        self.assertEqual(decision.dates_beating_both, 3)
        self.assertEqual(decision.decision, "miss")


if __name__ == "__main__":
    unittest.main()
