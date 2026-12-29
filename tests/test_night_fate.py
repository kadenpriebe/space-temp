"""Synthetic checks for endpoint contrast scores and matched tracking controls."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_endpoint as ep
from space_temp import night_fate as task


class FateTests(unittest.TestCase):
    def test_common_multiplicative_brightness_cancels_from_log_ratios(self):
        rng = np.random.default_rng(57)
        y = np.exp(rng.normal(size=(30, 3)))
        p = rng.normal(size=(30, 3))
        scale = np.exp(4 * rng.normal(size=(30, 1)))
        first, second = task.basic(y, p), task.basic(y * scale, p)
        for key in ("ratio", "isl1_sox2", "isl1_both"):
            self.assertAlmostEqual(first[key], second[key])
        self.assertNotAlmostEqual(first["raw"], second["raw"])
        self.assertNotAlmostEqual(first["common"], second["common"])
        with self.assertRaisesRegex(ValueError, "positive"):
            task.basic(-y, p)

    def test_rank_geometry_with_common_and_opposing_signals(self):
        q = np.arange(1, 21)
        y = np.stack([q, q, q], axis=1)
        np.testing.assert_allclose(task.decompose(y, y), [1, 0, 0], atol=1e-12)
        y = np.stack([q, -q, -q], axis=1)
        np.testing.assert_allclose(task.decompose(y, y), [1 / 9, 8 / 9, 0], atol=1e-12)
        rng = np.random.default_rng(1)
        p = rng.integers(1, 6, size=y.shape)
        p[:, 1] = 0
        self.assertAlmostEqual(task.decompose(y, p).sum(), ep.correlation(y, p).mean())

    def test_remove_rank_control_only_at_scoring(self):
        q = np.arange(100.0)[:, None]
        r = np.random.default_rng(11).normal(size=q.shape)
        y = np.hstack([q, r])
        result = task.partial(y, y, q)
        np.testing.assert_allclose(result, [0, 1], atol=1e-10)
        with self.assertRaisesRegex(ValueError, "degrees"):
            task.partial(y[:3], y[:3], q[:3])

    def test_tracking_subsets_retain_the_snapshot(self):
        x = np.arange(102.0).reshape(3, 34) + 1
        now = x[:, np.r_[0:9, 32:34]]
        encoded = {"reference": x, "single": now}
        empty = task.mask_tracking(encoded, (0, 0, 0, 0))
        np.testing.assert_array_equal(empty[:, 9:32], 0)
        np.testing.assert_array_equal(empty[:, np.r_[0:9, 32:34]], now)
        h2b = task.mask_tracking(encoded, (0, 1, 0, 0))
        np.testing.assert_array_equal(h2b[:, 11:14], x[:, 11:14])
        np.testing.assert_array_equal(h2b[:, 14:32], 0)
        np.testing.assert_array_equal(task.mask_tracking(encoded, (1, 1, 1, 1)), x)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            task.mask_tracking({**encoded, "single": -now}, (1, 1, 1, 1))

    def test_attribution_shares_interactions_equally(self):
        subsets = {
            key: 1 + 0.4 * key[0] + 0.6 * key[1] * key[3] for key in task.SUBSETS
        }
        terms = task.attribution(subsets)
        for name, value in zip(task.BLOCKS, [0.4, 0.3, 0, 0.3], strict=True):
            self.assertAlmostEqual(terms[name], value)
        self.assertEqual(terms["snapshot_ref_settings"], 1)
        self.assertEqual(terms["reference"], 2)
        subsets.pop((1, 1, 1, 1))
        with self.assertRaisesRegex(ValueError, "all feature subsets"):
            task.attribution(subsets)

    def test_unequal_field_counts_do_not_change_well_weight(self):
        data = pd.DataFrame(
            {
                "source": ["a", "a", "a"],
                "well": [1, 1, 2],
                "movie": ["A", "B", "C"],
                "n": [100, 50, 7],
                "rho": [0.2, 0.6, 1.0],
            }
        )
        wells, summary = task.pool(data, ["source"])
        self.assertEqual(summary.n.iloc[0], 157)
        self.assertAlmostEqual(wells.rho.iloc[0], 0.4)
        self.assertAlmostEqual(summary.rho.iloc[0], 0.7)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            task.pool(pd.concat([data, data]), ["source"])

    def test_coverage_is_a_rank_auc(self):
        y = np.array([False, True, False, True])
        self.assertEqual(task.auc(y, y.astype(float)), 1)
        self.assertEqual(task.auc(y, np.zeros(4)), 0.5)
        self.assertEqual(task.auc(y, np.array([1, 1, 0, 2])), 0.875)
        with self.assertRaisesRegex(ValueError, "both outcomes"):
            task.auc(y[:1], np.zeros(1))

    def test_lock_failure_stops_before_held_scoring(self):
        with (
            patch.object(task.es, "check", side_effect=ValueError("Lock failure")),
            patch.object(task, "outcome") as resolver,
            patch.object(task, "refit") as refit,
            self.assertRaisesRegex(ValueError, "Lock failure"),
        ):
            task.evaluate(None)
        resolver.assert_not_called()
        refit.assert_not_called()

    def test_predictions_follow_the_predeclared_roster(self):
        rows = pd.DataFrame({"movie": ["A"] * 3, "hours": [2] * 3, "cell": [2, 3, 1]})
        for marker in task.t.MARKERS:
            rows[f"history_single_{marker}"] = rows.cell * 10
        w = SimpleNamespace(movie="A", ids=[3, 2, 1])
        result = task.prediction(rows, w, "history", "single")
        np.testing.assert_array_equal(result[:, 0], [30, 20, 10])
        with self.assertRaisesRegex(ValueError, "roster"):
            task.prediction(rows.iloc[:-1], w, "history", "single")

    def test_scoring_controls_leave_locked_scores_unchanged(self):
        rng = np.random.default_rng(91)
        p = rng.normal(size=(80, 3))
        y = np.exp(p * 0.4 + rng.normal(size=p.shape))
        control = rng.normal(size=(80, 2))
        keep = np.arange(80) % 3 > 0
        y[~keep] = np.nan
        control[~keep] = np.nan
        before = p.copy()
        a = task.measurements(y, p, {"fixed": control}, keep)
        b = task.measurements(y, p, {"fixed": rng.normal(size=control.shape)}, keep)
        for key in ("raw", "ratio", "ratio_reranked", "part_common"):
            self.assertEqual(a[key], b[key])
        self.assertNotEqual(a["ratio_adj_fixed"], b["ratio_adj_fixed"])
        np.testing.assert_array_equal(p, before)
        pools = [
            {"source": "test", "well": i, "movie": i, "n": keep.sum(), **d}
            for i, d in enumerate([a, b])
        ]
        _, summary = task.pool(pd.DataFrame(pools), ["source"])
        self.assertEqual(summary.ratio.iloc[0], a["ratio"])

    def test_pair_concordance_uses_both_tolerances_and_founders(self):
        k = np.arange(1, 11)
        y = np.column_stack([k, np.ones((10, 2))])
        fixed = np.column_stack([k, k])
        root = k.copy()
        root[0] = root[1]
        result = {r["pairing"]: r for r in task.pairs(y, y, fixed, root)}
        self.assertEqual(result["matched"]["n"], 8)
        self.assertEqual(result["different"]["n"], 44)
        self.assertEqual(result["related"]["n"], 1)
        self.assertEqual(result["matched"]["accuracy"], 1)
        fixed[:, 1] = np.roll(fixed[:, 1], 3)
        values = list(task.pairs(y, np.zeros_like(y), fixed, root))
        self.assertEqual(values[1]["n"], 7)
        self.assertAlmostEqual(values[1]["accuracy"], 0.5)

    def test_no_measured_ordering_gives_no_accuracy(self):
        y = np.ones((5, 3))
        p = np.arange(15).reshape(5, 3)
        results = list(task.pairs(y, p, y[:, :2], np.arange(5)))
        for row in results:
            self.assertEqual(row["n"], 0)
            self.assertTrue(np.isnan(row["accuracy"]))

    def test_reciprocal_links_check_both_directions_and_hidden_neighbors(self):
        def accepted(x0, x1):
            cells = []
            for x in [x0, x1]:
                frame = np.zeros((len(x), 4))
                frame[:, 2] = x
                cells.append(frame)
            w = SimpleNamespace(
                all_cells=cells,
                ids=[1],
                cell_ids=np.ones((1, 2), int),
                xy=np.array([[c[0, 2:4] for c in cells]]),
            )
            return task.reciprocal(w)[0]

        self.assertTrue(accepted([0, 10], [1, 9]))
        self.assertFalse(accepted([0, 10], [6, 9]))
        self.assertFalse(accepted([0, 10], [6, 1]))
        self.assertFalse(accepted([0, 10], [5, 9]))
