"""Synthetic checks on the schedule search, missing visits, and forecast lock."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_horizon as h
from space_temp import night_lineage as model
from space_temp import night_teague as t
from space_temp import night_visit as task


def example():
    movie = np.repeat(["A", "B"], 5)
    meta = pd.DataFrame(
        {"movie": movie, "well": 1, "cell": np.tile(np.arange(5) + 1, 2), "root": 1}
    )
    code = pd.DataFrame(0.1, index=meta.index, columns=h.CURRENT)
    return task.Panel(h.View(meta, code), np.arange(1440, dtype=float).reshape(10, 144))


class VisitTests(unittest.TestCase):
    def test_budgets_and_nominal_clock(self):
        self.assertEqual(
            [len(task.candidates(k)) for k in task.BUDGETS], [12, 66, 220, 495]
        )
        self.assertEqual(task.times(24, task.even(5)), "0 6 12 18 24")
        self.assertEqual(task.times(18, task.even(5)), "0 4.5 9 13.5 18")
        self.assertEqual(task.times(12, task.even(5), -3), "0 2.5 5.5 8.5 12")
        self.assertEqual(len(set(task.random_schedules().values())), 32)
        for bad in [(), (12,), (-1,), (1, 2, 1), (1, 1), tuple(range(5))]:
            with self.assertRaisesRegex(ValueError, "visits"):
                task.ticks(24, bad)

    def test_interpolation_clamps_and_excludes_current_value(self):
        weights = task.interpolation([1, 4], 8)
        trace = np.array([2, 2, 3, 4, 5, 5, 5, 5])
        expected = np.r_[trace.mean(), trace.reshape(4, 2).mean(1)]
        np.testing.assert_allclose(weights @ np.array([2, 5]), expected)
        np.testing.assert_allclose(weights.sum(1), 1)
        np.testing.assert_allclose(task.interpolation([31], 144), 1)
        with self.assertRaisesRegex(ValueError, "time grid"):
            task.interpolation([0, 8], 8)

    def test_field_local_fill_and_absent_visits(self):
        raw = np.array(
            [[np.nan, np.nan, 9], [3, np.nan, 5], [7, np.nan, np.nan]], float
        )
        filled = task.fill_by_time(raw)
        np.testing.assert_array_equal(filled, [[5, 0, 9], [3, 0, 5], [7, 0, 7]])
        self.assertTrue(np.isnan(raw[0, 0]))
        batch = example()
        batch.prior[0, 0] = np.nan
        x = task.sparse(batch, [0], direct=True)
        self.assertAlmostEqual(x[0, -1], 0.5)
        batch.prior[5:, 0] = 1e6
        np.testing.assert_array_equal(task.sparse(batch, [0], direct=True)[:5], x[:5])

    def test_unselected_signal_cannot_change_sparse_features(self):
        batch = example()
        slots = task.ticks(24, (1, 5, 10))
        before = task.sparse(batch, slots)
        keep = np.zeros(144, bool)
        keep[slots] = True
        batch.prior[:, ~keep] = np.nan
        np.testing.assert_array_equal(task.sparse(batch, slots), before)
        np.testing.assert_array_equal(before[:, : len(h.CURRENT)], batch.current)
        batch.prior[:, slots] = batch.prior[::-1, slots]
        self.assertFalse(np.array_equal(task.sparse(batch, slots), before))

    def test_shared_solve_matches_the_original_full_grid(self):
        rng = np.random.default_rng(457)
        groups = np.repeat([0, 1, 2], [40, 21, 15])
        x, y, z = (
            rng.random((len(groups), 31)),
            rng.random((len(groups), 3)),
            rng.random((17, 31)),
        )
        x[:, -3:] = 0.5
        result = task.shared(x, y, groups, z)
        expected = model.grid(x, y, groups, z)[:, task.SHARED]
        np.testing.assert_allclose(result, expected, atol=1e-11, rtol=0)

    def test_nested_selection_does_not_use_excluded_labels(self):
        rng = np.random.default_rng(581)
        x = rng.random((48, 31))
        y = rng.random((48, 3))
        field = np.repeat([f"{t.TRAIN}_F{j}" for j in range(4)], 12)

        def scores():
            return task.validate(x, task.Examples(np.arange(48), y, field))

        a, b = scores()
        y[:12] = 1 - y[:12]
        c, d = scores()
        self.assertEqual(b[0], d[0])
        self.assertFalse(np.array_equal(a[0], c[0]))
        field[:12] = t.TEST + "_F1"
        with self.assertRaisesRegex(ValueError, "training fields"):
            scores()

    def test_lock_covers_roster_and_predictions(self):
        batch = example()
        forecasts = {"selected5": np.zeros((10, 3))}
        run = task.Replay(batch.view, forecasts, {}, {}, np.ones(10, dtype=bool))

        def lock():
            return next(task.fingerprints(run, 24, "original"))["sha256"]

        a = lock()
        forecasts["selected5"][0, 1] = 1
        b = lock()
        self.assertNotEqual(a, b)
        batch.view.meta.loc[0, "cell"] = 9
        self.assertNotEqual(b, lock())
        batch.view.meta.loc[0, "cell"] = 2
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            lock()

    def test_complete_mask_uses_one_union_across_budgets(self):
        plans = {k: task.even(k) for k in task.BUDGETS}
        plans[2] = (1,)
        batch = example()
        batch.prior[2, 12] = np.nan
        batch.prior[3, 0] = np.nan
        batch.prior[4, 11] = np.nan
        keep = task.complete(batch, plans, 24)
        np.testing.assert_array_equal(np.flatnonzero(~keep), [2, 3])
