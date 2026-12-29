import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_yield_score as q


class YieldChecks(unittest.TestCase):
    def test_spending_only_three_and_retaining_lost_slots(self):
        a = np.arange(1, 6)[:, None, None] * np.ones((1, len(q.RULES), 3))
        with patch.object(q.r, "GRID", {"a": 0}):
            t = np.array([[1, 1], [0, 0], [0, 1], [1, 1], [1, 1]])
            totals = q.field_counts(a, t, [np.arange(5)])
            np.testing.assert_array_equal(totals, 1)
            a[3, 1, 1] = 2
            with self.assertRaises(ValueError):
                q.field_counts(a, t, [np.arange(5)])

    def test_cannot_offset_field_loss_with_extra_hits(self):
        delta = np.array([[2, 1, 1], [-1, 1, 0], [1, 0, 0]])
        np.testing.assert_array_equal(q.compare(delta), [False, True, False])

    def test_direct_controls_and_cell_regression_are_different_questions(self):
        data = np.zeros((4, 2, 4, 3), int)
        data[:2, 0, 0, 2] = 1
        data[0, 0, 3, 2] = 1
        g, _ = q.outcomes(
            q.t.TRAIN, "current_cells", [*q.r.BASE, "a"], "a", data, list("ABCD")
        )
        chosen = g[g.selected].iloc[0]
        self.assertTrue(chosen.timing)
        self.assertFalse(chosen.learning)
        self.assertEqual(chosen.gain_cell, 1)

    def test_transfer_counts_require_the_same_schedule(self):
        g = pd.DataFrame(
            [
                {
                    "test": date,
                    "mode": mode,
                    "schedule": k,
                    "timing": True,
                    "learning": k == date,
                }
                for mode in q.MODES
                for k in q.t.FIELDS
                for date in q.t.FIELDS
            ]
        )
        with patch.object(q.r, "GRID", dict(q.t.FIELDS)):
            both = q.counts(g).query("date=='both'")
            self.assertTrue(both.timing.eq(2).all())
            self.assertTrue(both.joint.eq(0).all())
            with self.assertRaises(ValueError):
                q.counts(g.iloc[1:])
