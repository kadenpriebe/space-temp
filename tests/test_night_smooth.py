"""Synthetic checks for the separation of smoothing, pairing and timing."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_smooth as s


def directional(date):
    """Only earlier order carries signal. All four lag values as a set are identical."""
    sign = np.tile([-1.0, 1.0], 6)
    frame = pd.DataFrame(
        {
            "cell": [f"ABa{i}" for i in range(len(sign))],
            "movie": f"{date}_series",
            "date": str(date),
            "cutoff": 10,
            "center": 0.0,
            "iqr": 1.0,
            "persistence": 0.0,
            "rank": 0.5,
            "older": -2 * sign,
            "two": -sign,
            "shrink": 0.0,
            "neighbors": 0.0,
        }
    )
    for name in (
        "sx",
        "sy",
        "sz",
        "radius",
        "gap4",
        "gap12",
        "near4",
        "near12",
        "spread4",
        "spread12",
    ):
        frame[name] = 0.0
    frame[s.history.PAST] = sign[:, None] * np.array([-2.0, -1.0, 1.0, 2.0])
    return frame.assign(future=sign, status="ok")


class SmoothingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = pd.concat([directional(d) for d in [1, 2, 3]], ignore_index=True)
        cls.query = directional(4).drop(columns=s.history.LABELS)
        cls.pred, cls.report = s.forecast(cls.train, cls.query)

    def test_equally_weighted_stationary_measurements_favor_the_mean(self):
        rng = np.random.default_rng(75)
        noise = rng.normal(size=(50000, 6))
        x = noise[:, 4]
        avg = noise[:, :4].mean(axis=1)
        y = noise[:, 5]
        alpha = s.convex_weight(x, avg, y, np.ones(len(x)))
        self.assertAlmostEqual(alpha, 0.8, delta=0.025)
        self.assertEqual(s.convex_weight(x, x, y, np.ones(len(x))), 0)
        self.assertEqual(s.convex_weight(x, avg, x + 2 * (avg - x), np.ones(len(x))), 1)

    def test_dual_intercept_reproduces_original_weighted_ridge(self):
        rng = np.random.default_rng(76)
        f = rng.normal(size=(33, 4))
        w = np.arange(1.0, 20.0)
        w /= w.sum()
        y = rng.normal(size=len(w))
        g = s.history.kernel(f, w, True)
        beta, offset = s.fit(g[: len(w)], w, y)
        ours = np.clip(g[len(w) :] @ beta + offset, y.min(), y.max())
        original = s.history.ridge(g, w, np.column_stack([y, y]), s.GRID)
        np.testing.assert_allclose(ours, original[:, :, 0], atol=1e-9)

    def test_order_detected_when_no_permutation_invariant_view_can_win(self):
        truth = directional(4).future.to_numpy()
        for budget in s.BUDGETS:
            pred = self.pred["brightness", budget]
            for key in ["snapshot", "pooled", "sorted", "convex"]:
                np.testing.assert_allclose(pred[key], 0.0, atol=1e-10)
            self.assertLess(np.abs(pred["ordered"] - truth).mean(), 0.1)
            self.assertEqual(pred["permuted"].shape, (23, len(truth)))
            self.assertGreater(np.abs(pred["permuted"] - truth).mean(), 0.8)
            self.assertGreater(np.abs(pred["permuted"][-1] - truth).mean(), 1.8)
        self.assertEqual(len(self.report), len(s.CONTEXTS) * len(s.VIEWS))
        self.assertEqual(len(self.report.filter(like="loss_").columns), len(s.GRID))

    def test_changed_order_has_no_effect_on_the_pooled_or_sorted_inputs(self):
        query = self.query.copy()
        query[s.history.PAST] = query[s.history.PAST[::-1]].to_numpy()
        _, _, _, _, old = s.context(self.train, self.query)
        _, _, _, _, new = s.context(self.train, query)
        for k in ("c", "m", "b", "i", "s"):
            np.testing.assert_allclose(old[k], new[k])
        self.assertFalse(np.allclose(old["t"], new["t"]))

    def test_fixed_snapshot_reproduces_published_arms(self):
        original = s.history.grid(
            self.train, self.query, penalties=[s.transfer.PENALTY]
        )
        for name, arm in (
            ("brightness", "current"),
            ("identity", "identity"),
            ("field", "combined"),
        ):
            expected = original[arm, "mixed", "signal", s.transfer.PENALTY]
            np.testing.assert_allclose(
                self.pred[name, "fixed"]["snapshot"], expected, atol=1e-10
            )

    def test_matched_filters_are_convex_and_can_select_both_endpoints(self):
        rng = np.random.default_rng(91)
        signals = rng.normal(size=(35, 5))
        expected = np.array([0.15, 0.0, 0.15, 0.2, 0.5])
        for weights in (expected, np.eye(5)[0], np.eye(5)[4]):
            fit = s.simplex(signals, signals @ weights, np.ones(len(signals)))
            np.testing.assert_allclose(fit, weights)

    def test_restricted_output_must_lie_between_current_and_historical_mean(self):
        fixed = dict(self.pred["brightness", "fixed"])
        fixed["pooled"] = np.ones(len(self.query))
        shuffled = s.exchanged(self.train.drop(columns=s.history.LABELS))
        controls, coef = s.checks(self.train, self.query, shuffled, fixed)
        np.testing.assert_allclose(controls["restricted"], 0.0)
        np.testing.assert_allclose(controls["copy_current"], 0.0, atol=1e-10)
        self.assertEqual(len(coef), 2)

    def test_labels_and_shared_dates_never_enter_query(self):
        with self.assertRaises(ValueError):
            s.context(self.train, self.query.assign(status="ok"))
        with self.assertRaises(ValueError):
            s.context(self.train, self.query.assign(date="1"))

    def test_compare_errors_after_permuting_and_include_attrition_bounds(self):
        preds = {k: np.array([0.0, 0.0]) for k in s.LOSSES}
        preds["permuted"] = np.array([[3.0, 1.0], [-3.0, 1.0]])
        preds["snapshot"] = np.array([2.0, 5.0])
        row = s.errors(preds, np.array([0.0, np.nan]), np.arange(2))
        self.assertEqual(row["permuted"], 3.0)
        self.assertEqual(row["smoothing_lower"], -1.5)
        self.assertEqual(row["smoothing_upper"], 3.5)
        self.assertEqual(row["retained"], 1)

    def test_endpoints_resolve_independently_on_continuous_names(self):
        frame = self.query.iloc[:3]
        rows = pd.DataFrame(
            [
                (cell, t, np.nan if cell == "ABa2" and t == 14 else 2.0)
                for t in range(11, 19)
                for cell in frame.cell
                if cell != "ABa1" or t != 13
            ],
            columns=["cell", "frame", "blot"],
        )
        result = s.outcomes(frame, lambda *args: rows)
        np.testing.assert_equal(result.notna().sum().tolist(), [3, 1, 2])
        with self.assertRaises(ValueError):
            s.outcomes(frame, lambda *args: pd.concat([rows, rows.iloc[:1]]))


if __name__ == "__main__":
    unittest.main()
