import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_driftcheck as testbed


class DriftCheck(unittest.TestCase):
    def test_compare_fields_in_same_condition_only(self):
        rows = pd.DataFrame(
            [
                {"movie": m, "condition": group, "stop": t, "current": v, "two": 0}
                for m, group, v in [
                    ("a", "g", 2),
                    ("b", "g", 8),
                    ("c", "g", np.nan),
                    ("x", "h", 100),
                ]
                for t in [20, 30, 39]
            ]
        )
        rows.loc[(rows.movie == "a") & rows.stop.eq(39), "current"] = 20
        shift = testbed.offsets(rows)
        self.assertEqual(shift.loc["b", "other"], 8)
        self.assertEqual(shift.loc["a", "early"], 2)
        self.assertEqual(shift.loc["c", "current"], 0)
        self.assertEqual(shift.loc["x", "other"], 0)

    def test_missing_and_weighted_fields(self):
        rows = pd.DataFrame(
            [
                {
                    "movie": f"{c}{i}",
                    "condition": c,
                    "retained": i,
                    **{m: 1 for m in testbed.METHODS},
                    "primary": 0.91,
                }
                for c in "abc"
                for i in range(3)
            ]
        )
        result = testbed.evaluate(rows)
        self.assertTrue(result["decision"].passed.item())
        rows.loc[2, "primary"] = 1.2
        self.assertFalse(testbed.evaluate(rows)["decision"].passed.item())
        rows.loc[2, "retained"] = 0
        self.assertFalse(testbed.evaluate(rows)["decision"].fields.item())

    def test_no_scoring_when_lock_changes(self):
        blank = pd.DataFrame({"movie": ["demo"]})
        with TemporaryDirectory() as directory:
            lock = Path(directory)
            blank.to_csv(lock / "history.csv", index=False)
            blank.to_csv(lock / "predictions.csv", index=False)
            with (
                patch.object(
                    testbed,
                    "freeze",
                    return_value=(blank, blank.assign(movie="changed"), {}),
                ),
                patch.object(testbed, "measure") as measure,
                self.assertRaises(ValueError),
            ):
                testbed.run({}, True, lock)
            measure.assert_not_called()
