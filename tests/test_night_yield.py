import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_yield as y


def roster(date):
    return pd.DataFrame(
        [
            {
                "movie": f"{date}_F{j}",
                "well": 1 + j // 3,
                "cell": i,
                "root": min(i, 4),
                "date": date,
            }
            for j in range(y.t.FIELDS[date])
            for i in range(6)
        ]
    )


class FamilyTraining(unittest.TestCase):
    def test_preserve_family_means_and_ties(self):
        meta = roster(y.t.TEST)
        u = y.families(meta, y.t.TEST)
        x = u.aggregate(meta[["cell"]].to_numpy())
        self.assertEqual(x.shape, (30, 2))
        np.testing.assert_allclose(x[:5, 0], [0, 1, 2, 3, 4.5])
        np.testing.assert_allclose(x[:5, 1], [2.5 / 6] * 4 + [5 / 6])
        # Compare equal predictions with the original seeded choice machinery.
        f, _ = y.slots.priorities(meta, {"null": np.ones((len(meta), 3))}, ["null"])
        result = u.priorities(np.ones((30, 3)))
        for j in range(3):
            np.testing.assert_array_equal(result[:, j], f.pick_null)

    def test_omit_whole_wells_in_the_six_field_source(self):
        for date, n in [(y.t.TEST, 2), (y.t.TRAIN, 4)]:
            u = y.families(roster(date), date)
            folds = list(y.splits(u, date))
            self.assertEqual(len(folds), n)
            np.testing.assert_array_equal(
                sum(v.astype(int) for _, v in folds), np.ones(len(u.keys))
            )
            if date == y.t.TEST:
                for left, right in folds:
                    self.assertFalse(set(u.keys.well[left]) & set(u.keys.well[right]))

    def test_missing_members_and_zero_labels(self):
        meta = roster(y.t.TRAIN)
        u = y.families(meta, y.t.TRAIN)
        a = pd.DataFrame({"ISL1": np.tile([np.nan, 0.74, 0.75, 0.1, 0.8, np.nan], 4)})
        with (
            patch.object(y.h, "descendants", return_value=None),
            patch.object(y.h, "attach", return_value=a),
        ):
            base = y.targets(u, meta)
            all_members = y.targets(u, meta, require_all=True)
            with self.assertRaises(ValueError):
                y.targets(u, roster(y.t.TEST))
        np.testing.assert_allclose(base[:5, 0], [0, 0, 1, 0, 1])
        np.testing.assert_allclose(base[:5, 1], [0, 1, 1, 1, 1])
        np.testing.assert_allclose(all_members[4], [0, 0, 0])

    def test_only_source_errors_break_a_tie(self):
        with patch.object(y.r, "GRID", {"early": 0, "late": 1, "third": 2}):
            g = pd.DataFrame(
                {
                    "method": ["late", "early", "third"],
                    "hits": [6, 6, 5],
                    "squared_error": [3.0, 3.0, 0.1],
                }
            )
            self.assertEqual(y.select(g), "early")
            g.loc[0, "squared_error"] = 2.0
            self.assertEqual(y.select(g), "late")
            with self.assertRaises(ValueError):
                y.select(g.iloc[:2])
