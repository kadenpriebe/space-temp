"""Check post hoc weighting using only aggregate scores and synthetic movies."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from space_temp import night_weighting as audit


class WeightingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "movie": list("abcde"),
                "condition": [audit.CONDITIONS[0]] * 3 + [audit.CONDITIONS[1], "CHIR"],
                "acquisition": ["A", "A", "B", "C", "WKS220"],
                "session": ["AB", "AB", "AB", "C", "WKS220"],
                "ok": [1, 3, 2, 4, 8],
                "persistence": [2, 2, 2, 2, 8],
                "two": [1, 3, 1, 4, 9],
            }
        )

    def test_weighting_and_omissions(self):
        rows = audit.summarize(self.frame)
        intact = rows.query(
            "condition == 'all' and omitted_prefix == 'none'"
        ).set_index("unit")
        self.assertAlmostEqual(intact.loc["prefix", "two"], (2 + 1 + 4) / 3)
        self.assertAlmostEqual(intact.loc["date", "two"], (5 / 3 + 4) / 2)
        self.assertAlmostEqual(intact.loc["movie", "two"], 9 / 4)
        self.assertAlmostEqual(intact.loc["track", "two"], 28 / 10)
        self.assertAlmostEqual(intact.loc["track", "reduction_pct"], -40)
        self.assertTrue((intact.retained == 10).all())
        omitted = rows[rows.omitted_prefix != "none"].set_index("omitted_prefix")
        self.assertEqual(set(omitted.index), {"A", "B", "C"})
        self.assertAlmostEqual(omitted.loc["A", "two"], 2.5)
        self.assertEqual(omitted.loc["A", "retained"], 6)

    def test_duplicate_and_missing_errors_fail(self):
        for frame in [
            pd.concat([self.frame, self.frame.iloc[:1]]),
            self.frame.assign(two=np.nan),
            self.frame.iloc[:3],
        ]:
            with self.assertRaises(ValueError):
                audit.summarize(frame)

    def test_published_reproduction_and_sign_change(self):
        folder = Path("results/night/holdout")
        rows = audit.summarize(pd.read_csv(folder / "movies.csv"))
        report = pd.read_csv(folder / "summary.csv")
        audit.verify(rows, report)
        intact = rows[rows.omitted_prefix == "none"].set_index(["condition", "unit"])
        self.assertAlmostEqual(
            intact.loc[("all", "prefix"), "reduction_pct"], 5.18968, places=4
        )
        self.assertAlmostEqual(
            intact.loc[("all", "track"), "reduction_pct"], -8.04993, places=4
        )
        self.assertLess(intact.loc[("ablation", "date"), "gain"], 0)
        drops = rows[rows.omitted_prefix != "none"]
        self.assertEqual(len(drops), 8)
        self.assertEqual(
            drops.loc[drops.gain < 0, "omitted_prefix"].tolist(), ["rnd384"]
        )
        report.loc[report.group == "primary", "two"] += 0.01
        with self.assertRaisesRegex(ValueError, "primary"):
            audit.verify(rows, report)
