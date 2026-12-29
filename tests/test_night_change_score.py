"""Check independent movie pairing and the two planned tests for changes."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_change_score as s


class ChangeScoring(unittest.TestCase):
    def test_spearman_constant_ties_and_rank_shift(self):
        y = np.arange(12)
        self.assertEqual(s.rho(y, np.zeros(len(y))), 0)
        self.assertAlmostEqual(s.rho(y // 2, -(y // 2)), -1)
        row = s.evaluate(pd.DataFrame({"raw": y}), np.column_stack((y, y * 3 + 4)))[0]
        self.assertAlmostEqual(row["change"], 1)
        self.assertEqual(row["change_in_rank"], 0)

    def test_equal_rank_changes_stay_tied(self):
        early = np.arange(40)
        late = np.roll(early, -1)
        target = np.column_stack((early, late))
        row = s.evaluate(pd.DataFrame({"signal": early}), target)[0]
        self.assertAlmostEqual(row["change_in_rank"], s.rho(early, late - early))
        self.assertAlmostEqual(row["change_in_rank"], row["change"])

    def test_pairing_by_id_does_not_use_source_followup(self):
        idx = np.arange(14)
        movies = {
            "first": SimpleNamespace(gene="g", ids=idx),
            "second": SimpleNamespace(gene="g", ids=idx[::-1]),
        }
        scores = {
            key: pd.DataFrame({"ordered": m.ids}, index=m.ids)
            for key, m in movies.items()
        }
        roster = pd.DataFrame(
            {"movie": ["first", "second"], "date": ["a", "b"], "strain": ["s", "s"]}
        )
        data = SimpleNamespace(movies=movies, roster=roster)
        outcomes = {
            "first": np.full((14, 2), np.nan),
            "second": np.column_stack((idx * 0, idx[::-1])),
        }
        coverage, within, pairs = s.records(data, scores, outcomes)
        self.assertEqual(coverage.n.tolist(), [0, 14])
        self.assertEqual(len(within), 1)
        self.assertAlmostEqual(pairs[pairs.from_movie.eq("first")].change.item(), 1)
        self.assertTrue(pairs.disjoint_dates.all())
        self.assertEqual(pairs[pairs.to_movie.eq("first")].n.item(), 0)

    def test_decisions_require_all_genes_and_controls(self):
        rows = []
        for i in range(30):
            for mode in ["ordered", "current", *s.CONTROLS]:
                rows.append(
                    {
                        "method": mode,
                        "gene": str(i),
                        "late_level": 0.2,
                        "change": 0.12 if mode == "ordered" else 0.07,
                        "change_in_rank": 0.03 if mode == "ordered" else 0.02,
                    }
                )
        table = pd.DataFrame(rows)
        _, full = s.summarize(table)
        self.assertTrue(s.decisions(full).chronology.item())
        full.loc[full.method.eq("sorted"), "change_in_rank"] = 0.03
        self.assertFalse(s.decisions(full).chronology.item())
        self.assertTrue(s.decisions(full).primary.item())
        _, subset = s.summarize(table[table.gene != "0"])
        self.assertFalse(s.decisions(subset).primary.item())

    def test_failed_replay_stops_before_outcome_read(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "predictions.csv").write_bytes(b"bad\n")
            with (
                patch.object(
                    s.change,
                    "freeze",
                    return_value=(None, None, {"predictions": pd.DataFrame()}),
                ),
                patch.object(s.change, "future") as hidden,
            ):
                with self.assertRaisesRegex(ValueError, "Do not resolve"):
                    s.run(folder / "nothing.zip", folder)
                hidden.assert_not_called()


if __name__ == "__main__":
    unittest.main()
