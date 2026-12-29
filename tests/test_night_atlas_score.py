"""Synthetic tests for the order of operations and the three decisions."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_atlas_score as sc


def simulated():
    rows = []
    for i in range(10):
        row = {
            "gene": f"g{i}",
            "date": f"200703{i + 1:02}",
            "movie": f"r{i}",
            "iqr": 1.0 + 0.2 * i,
            "fusion": "promoter",
        }
        pred = pd.DataFrame({c: [1.0, 1.0, 1.0] for c in sc.PRED})
        pred["spatial"] = [0.8, 0.8, 0.8] if i < 6 else [1.02, 1.02, 1.02]
        pred["two"] = 1.4
        pred["cell"] = 0.7
        rows.append({**row, **sc.errors(pred, np.array([0.0, 0.0, np.nan]))})
    return pd.DataFrame(rows)


class ForecastScoreTests(unittest.TestCase):
    def test_lock_precedes_outcome(self):
        with (
            patch.object(sc, "checked", side_effect=ValueError("lock")),
            patch.object(sc, "observations") as reader,
        ):
            with self.assertRaisesRegex(ValueError, "lock"):
                sc.resolve("unused", None)
            reader.assert_not_called()

    def test_missing_bound(self):
        pred = pd.DataFrame({k: [2.0, 2.0] for k in sc.PRED})
        pred["spatial"] = [1.0, 4.0]
        scores = sc.errors(pred, np.array([0.0, np.nan]))
        self.assertEqual(scores["snapshot_low"], -0.5)
        self.assertEqual(scores["snapshot_high"], 1.5)
        self.assertEqual(scores["scored"], 1)
        self.assertEqual(scores["spatial"], 1.0)

    def test_independent_decisions(self):
        d = simulated()
        out = sc.tables(d)
        s = out["decision"].iloc[0]
        self.assertEqual((s.history, s.spatial, s.frequency), ("pass", "miss", "pass"))
        self.assertEqual(out["comparison"].iloc[0].wins, 6)
        # Fewer than 60% positive, despite a large average effect.
        d.loc[5, "spatial"] = 1.0
        self.assertEqual(sc.tables(d)["decision"].iloc[0].history, "miss")

    def test_components_and_gene_average(self):
        d = simulated()
        d.loc[0, "movie"] = "20070302_a"
        d.loc[1, "movie"] = "20070303_b"
        groups = sc.connected(d)
        self.assertEqual(len(set(groups.values())), 8)
        d2 = pd.concat([d, d.iloc[:1]], ignore_index=True)
        self.assertAlmostEqual(sc.by_gene(d2).spatial.mean(), d.spatial.mean())

    def test_unscored_gene(self):
        d = simulated()
        d.loc[0, "scored"] = 0
        d.loc[0, sc.PRED] = np.nan
        self.assertEqual(sc.tables(d)["decision"].iloc[0].history, "inconclusive")
