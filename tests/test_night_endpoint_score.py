"""Tests for the second-date endpoint scorer and matched cell roster."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_endpoint_score as sc


def fake():
    rows = []
    for well in (1, 2):
        for field in range(3):
            for mode in sc.ep.MODES:
                for marker in sc.t.MARKERS:
                    rho = 0.5 if mode == "history" else 0.35
                    rows.append(
                        [
                            "history",
                            "history",
                            2,
                            2,
                            f"W{well}F{field}",
                            well,
                            mode,
                            marker,
                            5 if well == 1 else 100,
                            True,
                            rho,
                        ]
                    )
    return pd.DataFrame(
        rows, columns=[*sc.KEYS, "movie", "well", "mode", "marker", "n", "valid", "rho"]
    )


class FixedEndTest(unittest.TestCase):
    def test_lock_failure_stops_before_resolution(self):
        with (
            patch.object(sc, "check", side_effect=ValueError("digest")),
            patch.object(sc.t, "resolve") as reader,
        ):
            with self.assertRaisesRegex(ValueError, "digest"):
                sc.score("unused")
            reader.assert_not_called()

    def test_both_wells(self):
        x = fake()
        self.assertEqual(sc.summarize(x)["decision"].iloc[0].decision, "pass")
        x.loc[x.well.eq(1) & x["mode"].eq("history"), "rho"] = 0.3
        decision = sc.summarize(x)["decision"].iloc[0]
        self.assertAlmostEqual(decision.rho, 0.4)
        self.assertEqual(decision.decision, "miss")
        x.loc[0, "valid"] = False
        self.assertEqual(sc.summarize(x)["decision"].iloc[0].decision, "inconclusive")

    def test_longer_roster_subset(self):
        w = SimpleNamespace(movie="m", well=2, ids=np.array([6, 4, 3, 2, 1]))
        target = SimpleNamespace(
            status=np.array(["ok"] * 5), y=np.tile(w.ids[:, None], (1, 3))
        )
        forecasts = pd.DataFrame({"movie": "m", "hours": 2, "cell": range(1, 8)})
        for m in sc.ep.MODES:
            for marker in sc.t.MARKERS:
                forecasts[f"history_{m}_{marker}"] = forecasts.cell
        values = sc.field_scores(w, target, forecasts, "history", "history", 2, 4)
        self.assertTrue(all(np.isclose(row[-1], 1) for row in values))
        self.assertTrue(all(row[2:4] == [2, 4] and row[-3] == 5 for row in values))

    def test_constant_feature(self):
        y = np.arange(15).reshape(-1, 3)
        np.testing.assert_array_equal(
            sc.ep.correlation(y, np.ones_like(y)), np.zeros(3)
        )
