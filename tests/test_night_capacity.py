import unittest

import numpy as np
import pandas as pd

from space_temp import night_capacity as capacity


class CapacityTest(unittest.TestCase):
    def test_extra_slot_cannot_replace_a_lost_slot(self):
        ranks = np.array([[1, 4], [2, 3], [3, 2], [4, 1]])
        values = np.array([np.nan, 0.75, 0.749, 0.81])
        complete = np.array([False, False, True, True])
        narrow = capacity.count(ranks, values, complete, 3)
        self.assertEqual(narrow["hits"].tolist(), [1, 2])
        self.assertEqual(narrow["complete_hits"].tolist(), [0, 1])
        self.assertEqual(narrow["lost"].tolist(), [1, 0])
        self.assertEqual(narrow["incomplete"].tolist(), [2, 1])
        wider = capacity.count(ranks, values, complete, 4)
        self.assertEqual(wider["hits"].tolist(), [2, 2])
        self.assertEqual(wider["lost"].tolist(), [1, 1])

    def test_bad_ranks_and_missing_members(self):
        order = np.arange(1, 5)[:, None]
        y = np.array([1.0, 0.83, 0.55, 0.74])
        found = np.ones(4, bool)
        with self.assertRaises(ValueError):
            capacity.count(order, y, found, 5)
        with self.assertRaises(ValueError):
            capacity.count(order // 2, y, found, 3)
        y[2] = np.nan
        with self.assertRaises(ValueError):
            capacity.count(order, y, found, 3)

    def test_check_both_controls_field_by_field(self):
        choices = pd.DataFrame({"ok": [2, 1, 1], "lose": [0, 3, 3], "small": [1, 1, 1]})
        a = pd.Series([1, 1, 0])
        b = pd.Series([0, 1, 1])
        result = capacity.passes(choices, a, b)
        self.assertEqual(result.tolist(), [True, False, False])
        self.assertFalse(capacity.passes(choices, a + [0, 0, 1], b).any())
        with self.assertRaises(ValueError):
            capacity.passes(choices, a[::-1], b)

    def test_locked_named_schedules(self):
        self.assertEqual(capacity.SPACED, "02_14_16_20")
        self.assertEqual(capacity.rev.EVEN, "00_06_12_18")
        self.assertEqual(len(capacity.rev.GRID), 495)

    def test_same_schedule_must_win_both_dates(self):
        from unittest.mock import patch

        rows = []
        for date, fields in capacity.t.FIELDS.items():
            for movie in range(fields):
                for name in ["first", "second", "both", "burst_direct", "current"]:
                    for slots in capacity.BUDGETS if name == "current" else (3,):
                        strong = "first" if date == capacity.t.TRAIN else "second"
                        hits = int(name in {strong, "both"} or slots >= 4)
                        rows.append((date, movie, name, slots, hits))
        data = pd.DataFrame(rows, columns=["test", "movie", "method", "slots", "hits"])
        with patch.dict(
            capacity.rev.GRID, {"first": 1, "second": 2, "both": 3}, clear=True
        ):
            grid = capacity.sensitivity(data.assign(mode="regular", complete_hits=0))
        all_dates = grid[grid.test.eq("both") & grid.metric.eq("hits")]
        self.assertEqual(all_dates.passed.tolist(), [1, 0, 0, 0])
        self.assertEqual(all_dates.more_hits.tolist(), [1, 0, 0, 0])
        self.assertEqual(grid.loc[grid.metric.eq("complete_hits"), "passed"].sum(), 0)
