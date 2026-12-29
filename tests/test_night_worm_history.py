"""Synthetic histories for whole-date model selection and timing challenges."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_worm_history as h


def observations():
    rng = np.random.default_rng(936)
    rows = []
    for date in range(5):
        for movie in range(2 if date == 0 else 1):
            for i in range(6 + movie):
                cell = ("ABa" if i < 4 else "MS") + str(i)
                now = i * 0.2 + rng.normal(0, 0.03)
                past = rng.normal(now, 0.5, 4)
                row = {
                    "date": str(date),
                    "movie": str(date) + "_" + str(movie),
                    "cell": cell,
                    "center": 0.0,
                    "iqr": 1.0,
                    "persistence": now,
                    "older": past[0],
                    "two": (now + past[0]) / 2,
                    "shrink": now / 2,
                    "neighbors": now / 2 + 0.1,
                    "rank": i / 7,
                }
                row.update(dict(zip(h.PAST, past, strict=True)))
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
                    row[name] = rng.normal()
                rows.append(row)
    return pd.DataFrame(rows)


class WormHistoryTests(unittest.TestCase):
    def setUp(self):
        self.obs = observations()
        self.query = self.obs[self.obs.date == "0"]
        train = self.obs[self.obs.date != "0"]
        self.train = train.assign(
            status="ok", future=train.persistence * 0.7 + train.prior * 0.3
        )

    def test_all_dates_and_all_embryos_within_each_date_have_equal_weight(self):
        weighted = self.obs.assign(w=h.weights(self.obs))
        np.testing.assert_allclose(weighted.groupby("date").w.sum(), 0.2)
        np.testing.assert_allclose(
            weighted.query("date=='0'").groupby("movie").w.sum(), 0.1
        )

    def test_lineage_kernel_recognizes_the_same_name_and_partial_prefix(self):
        names = pd.Series(["ABala", "ABalp", "MS", "ABala", "MSa"])
        gram = h.lineage(names, 3)
        np.testing.assert_allclose(gram[:3].diagonal(), 1)
        self.assertEqual(gram[0, 1], 0.4)
        self.assertEqual(gram[0, 2], 0)
        np.testing.assert_array_equal(gram[0], gram[3])
        self.assertAlmostEqual(gram[4, 2], 1 / np.sqrt(6))

    def test_kernel_ridge_agrees_with_direct_weighted_linear_fit(self):
        rng = np.random.default_rng(62)
        x = rng.normal(size=(13, 3))
        y = rng.normal(size=(8, 2))
        w = np.arange(1.0, 9.0) / 36
        gram = x @ x[:8].T
        result = h.ridge(gram, w, y, [0.03, 0.4])
        design = x - w @ x[:8]
        for j, penalty in enumerate([0.03, 0.4]):
            coeff = np.linalg.solve(
                design[:8].T @ (w[:, None] * design[:8]) + penalty * np.eye(3),
                design[:8].T @ (w[:, None] * (y - w @ y)),
            )
            expected = np.clip(w @ y + design[8:] @ coeff, y.min(axis=0), y.max(axis=0))
            np.testing.assert_allclose(result[:, j], expected, atol=1e-10)

    def test_perturbed_views_swap_only_past_and_keep_endpoints_for_order_test(self):
        variants = h.challenges(self.query)
        groups = np.array_split(np.arange(len(variants)), 7)
        orig = self.query.reset_index(drop=True)
        for j, idx in enumerate(groups):
            view = variants.iloc[idx].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                orig.drop(columns=h.PAST + ["two", "older"]),
                view.drop(columns=h.PAST + ["two", "older"]),
            )
            np.testing.assert_array_equal(view.older, view.prior)
            np.testing.assert_allclose(view.two, (view.persistence + view.prior) / 2)
            if j == 1:
                self.assertFalse(np.array_equal(view.two, orig.two))
            if j >= 2:
                np.testing.assert_array_equal(orig.prior, view.prior)
                np.testing.assert_allclose(
                    np.sort(orig[h.PAST[1:]], axis=1), np.sort(view[h.PAST[1:]], axis=1)
                )
        swap = variants.iloc[groups[1]].reset_index(drop=True)
        self.assertEqual(swap.prior.iloc[0], orig.prior.iloc[1])
        self.assertEqual(swap.prior.iloc[6], orig.prior.iloc[7])
        self.assertEqual(swap.prior.iloc[-1], orig.prior.iloc[-1])

    def test_order_free_models_are_invariant_after_permuting_the_middle(self):
        estimates = h.grid(self.train, h.challenges(self.query), penalties=[0.04])
        for (arm, _, _, _), values in estimates.items():
            views = values.reshape(7, -1)
            if arm not in h.TEMPORAL:
                np.testing.assert_allclose(views[0], views[1], atol=1e-10)
            if arm != "ordered":
                for pred in views[2:]:
                    np.testing.assert_allclose(views[0], pred, atol=1e-10)

    def test_queries_cannot_carry_future_labels_or_share_dates(self):
        for bad in (
            self.query.assign(future=100),
            self.query.assign(status="ok"),
            self.query.assign(date="1"),
        ):
            with self.assertRaises(ValueError):
                h.grid(self.train, bad)

    def test_held_out_labels_cannot_affect_inner_selection(self):
        original = self.obs.assign(
            status="ok", future=0.5 * self.obs.prior + 0.5 * self.obs.persistence
        )
        perturbed = original.copy()
        perturbed.loc[perturbed.date == "0", "future"] += 100
        before = h.evaluate(self.obs, original, penalties=[0.1])
        after = h.evaluate(self.obs, perturbed, penalties=[0.1])
        pd.testing.assert_frame_equal(
            before["selections"].query("date=='0'"),
            after["selections"].query("date=='0'"),
        )
        self.assertFalse(
            before["dates"].query("date=='0'").equals(after["dates"].query("date=='0'"))
        )

    def test_unseen_cells_stay_in_attrition_bounds(self):
        group = pd.DataFrame(
            {"status": ["ok", "not_continuous"], "rank": [0.9, 0.2], "iqr": 2.0}
        )
        result = h.sensitivity(
            group, np.array([0.0, 4.0]), np.array([1.0, 0.0]), np.array([0.0, np.nan])
        )
        self.assertEqual(result["gain"], 1)
        self.assertEqual(result["all_lower"], -1.5)
        self.assertEqual(result["all_upper"], 2.5)
        self.assertEqual(result["brighter"], 1)
        self.assertTrue(np.isnan(result["other"]))

    def test_primary_requires_wins_against_both_on_the_same_dates(self):
        tab = pd.DataFrame(
            [
                {"date": date, "method": arm, "mae": v}
                for date in range(5)
                for arm, v in [
                    ("persistence", 1),
                    ("snapshot", 0.7),
                    ("history", 0.001 if date < 3 else 0.8),
                ]
            ]
        )
        self.assertEqual(h.decision(tab), ("miss", 3))
        tab.loc[tab.method == "history", "mae"] = 0.5
        self.assertEqual(h.decision(tab), ("pass", 5))


if __name__ == "__main__":
    unittest.main()
