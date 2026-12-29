import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_family as f


class FamilyTests(unittest.TestCase):
    def test_ties_and_reversals(self):
        scores, ties = f.agree(np.array([[1, 1, 1, 2], [2, 2, 1, 1], [2, 2, 1, 1]]))
        self.assertEqual(ties, 1)
        np.testing.assert_array_equal(scores, [[1, 0.5, 0], [1, 0.5, 0]])

    def test_no_pair_when_one_cell_lost_and_no_cross_field_link(self):
        meta = pd.DataFrame(
            {
                "movie": ["m", "m", "n", "n"],
                "cell": [1, 2, 1, 2],
                "well": [1, 1, 2, 2],
                "root": [7] * 4,
            }
        )
        labels = meta.assign(
            matches=[0, 1, 1, 1], ISL1=[np.nan, 0.4, 0.2, 0.3], SOX2=0.5, NANOG=0.5
        )
        forecast = {m: np.ones((4, 3)) for m in f.METHODS}
        units, census = f.pair_units(meta, labels, forecast, "demo")
        self.assertEqual(census.possible.sum(), 2)
        self.assertEqual(census.scored.sum(), 1)
        self.assertEqual(units.pairs.sum(), 1)
        with self.assertRaises(ValueError):
            f.pair_units(meta, labels.iloc[::-1], forecast, "demo")

    def test_each_family_gets_one_vote(self):
        rows = []
        for well in [1, 2]:
            for marker in f.t.MARKERS:
                for pairs, tot in [(1, 1), (6, 0)]:
                    rows.append(
                        {
                            "movie": f"{well}-{pairs}",
                            "well": well,
                            "marker": marker,
                            "pairs": pairs,
                            **{m: tot for m in f.METHODS},
                        }
                    )
        units = pd.DataFrame(rows)
        report = f.rollup(units)
        values = report.set_index("scope").current
        self.assertAlmostEqual(values["all"], 0.5)
        self.assertAlmostEqual(values["pooled"], 1 / 7)
        self.assertEqual(f.decide(report, units, "ordered")["status"], "inconclusive")

    def test_verify_before_endpoint(self):
        with TemporaryDirectory() as d:
            lock = Path(d)
            (lock / "assignments.csv").write_text("changed")
            with (
                patch.object(
                    f.swap,
                    "freeze",
                    return_value=({"assignments": pd.DataFrame()}, None, None),
                ),
                self.assertRaises(ValueError),
            ):
                f.checked(None, lock)
