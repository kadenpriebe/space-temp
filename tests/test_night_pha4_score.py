"""Synthetic audits of scoring, track censoring and the frozen transfer threshold."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_pha4_score as s


def series():
    return pd.DataFrame(
        {
            "movie": ["m"] * 3,
            "date": ["d"] * 3,
            "cell": ["a", "b", "c"],
            "cutoff": [5] * 3,
            "center": [12.0] * 3,
            "iqr": [4.0] * 3,
            **{k: [2.0, 1.0, 3.0] for k in s.lock.METHODS},
            s.PRIMARY: [1.0, 2.0, 3.0],
        }
    )


def design():
    rows, roster = [], []
    for j in range(12):
        date = str(min(j, 10))
        movie = f"m{j}"
        strain = "RW10062" if j < 8 else "RW10425"
        family = "promoter" if j < 8 else "protein"
        entries = series().assign(
            date=date,
            movie=movie,
            status="ok",
            future=12.0,
            **{k: 1.0 for k in s.lock.METHODS},
        )
        entries[s.PRIMARY] = 0.8
        rows.append(entries)
        roster.append(
            {
                "date": date,
                "movie": movie,
                "fusion": family,
                "strain": strain,
                "forecast_n": len(entries),
            }
        )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(roster)


class Pha4ScoreTests(unittest.TestCase):
    def test_prediction_and_roster_faults_precede_outcomes(self):
        frame = series()
        audit = pd.DataFrame({"movie": ["m"]})
        with (
            patch.object(s.lock, "window") as read,
            patch.object(s.lock.archive, "verify") as verify,
        ):
            with self.assertRaises(ValueError):
                s.open_after_check(frame, audit, Path("missing"))
            digest = s.hashlib.sha256(audit.to_csv(index=False).encode()).hexdigest()
            with patch.object(s, "PREFIX", digest), self.assertRaises(ValueError):
                s.open_after_check(frame, audit, Path("missing"))
            read.assert_not_called()
            verify.assert_not_called()

    def test_one_mask_and_hypothetical_completion_bound(self):
        follow = pd.DataFrame(
            [
                (cell, t, np.nan if cell == "c" else 16.0)
                for t in range(6, 10)
                for cell in ("a", "b", "c")
                if cell != "b" or t != 8
            ],
            columns=["cell", "frame", "blot"],
        )
        resolved = s.lock.scoring.resolve(series(), follow)
        result = s.errors(resolved)
        self.assertEqual([result[k] for k in s.COUNTS], [3, 1, 1, 1])
        self.assertEqual(result[s.PRIMARY], 0.0)
        self.assertEqual(result["swapped"], 1.0)
        for c in s.CONTROLS:
            self.assertEqual(result[c], 1.0)
            self.assertEqual(result[c + "_lower"], 0.0)
            self.assertAlmostEqual(result[c + "_upper"], 2 / 3)

    def test_incomplete_date_is_inconclusive_even_in_two_movie_group(self):
        scored, roster = design()
        scored.loc[scored.movie == "m11", "future"] = np.nan
        scored.loc[scored.movie == "m11", "status"] = "nonfinite_target"
        out = s.tables(scored, roster)
        self.assertEqual(out["decision"].outcome.item(), "inconclusive")
        self.assertTrue(np.isnan(out["summary"].unordered.iloc[0]))

    def test_equal_dates_regardless_of_movie_and_track_counts(self):
        scored, roster = design()
        scored.loc[scored.movie == "m11", s.PRIMARY] = 3.0
        out = s.tables(scored, roster)
        all_dates = out["summary"].iloc[0]
        self.assertEqual(all_dates.retained, 36)
        self.assertEqual(all_dates.joint_wins, 10)
        self.assertAlmostEqual(all_dates.unordered, (10 * 0.8 + 1.9) / 11)
        omitted = out["omissions"].set_index("omitted")
        self.assertAlmostEqual(omitted.loc["10", s.PRIMARY], 0.8)
        self.assertEqual(len(omitted), 11)

    def test_gate_honors_both_constructs_and_joint_wins_and_effect_size(self):
        dates = s.tables(*design())["dates"]
        self.assertEqual(s.decision(dates)["outcome"], "pass")
        self.assertEqual(s.decision(dates.assign(unordered=0.96))["outcome"], "miss")
        dates.loc[dates.fusion == "protein", s.PRIMARY] = [0.5, 0.5, 2.2]
        result = s.decision(dates)
        self.assertEqual(result["outcome"], "miss")
        self.assertFalse(result["both_fusions"])
        self.assertTrue(result["nine_joint_wins"])
        self.assertTrue(result["all_controls_5pct"])
        dates[s.PRIMARY] = 0.5
        for i, c in enumerate(s.CONTROLS):
            dates.loc[i, c] = 0.5
        result = s.decision(dates)
        self.assertTrue(result["both_fusions"])
        self.assertFalse(result["nine_joint_wins"])
        self.assertEqual(result["outcome"], "miss")


if __name__ == "__main__":
    unittest.main()
