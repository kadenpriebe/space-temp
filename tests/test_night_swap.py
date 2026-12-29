"""Synthetic tests of what can enter a swap and which predictions are fixed."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from space_temp import night_horizon as h
from space_temp import night_swap as s
from space_temp import night_teague as t
from space_temp import night_visit as v


def example(date=t.TEST):
    rng = np.random.default_rng(504)
    cell = np.tile(np.arange(1, 8), 2)
    movie = np.repeat([f"{date}_F01", f"{date}_F02"], 7)
    meta = pd.DataFrame(
        {
            "date": date,
            "movie": movie,
            "cell": cell,
            "well": 1,
            "root": (cell + 1) // 2,
            "donor": np.r_[np.roll(np.arange(7), 3), np.roll(np.arange(7, 14), 3)],
        }
    )
    frame = pd.DataFrame(rng.random((len(meta), len(h.ORDERED))), columns=h.ORDERED)
    xy = rng.random((len(meta), 2)) / np.sqrt(2)
    return h.View(meta, frame), xy


class SwapTests(unittest.TestCase):
    def test_assignment_is_a_permutation_per_field_and_not_same_family(self):
        view, xy = example()
        pairs = s.assign(view, xy)
        self.assertEqual(pairs.donors.shape, (14, 101))
        for donor in pairs.donors.T:
            np.testing.assert_array_equal(np.sort(donor), np.arange(len(view.x)))
            np.testing.assert_array_equal(view.meta.movie.iloc[donor], view.meta.movie)
            self.assertTrue(
                (view.meta.root.to_numpy()[donor] != view.meta.root.to_numpy()).all()
            )
        np.testing.assert_array_equal(pairs.donors[:, 1], view.meta.donor)
        cost = s.penalty(pairs.gaps)
        self.assertTrue((cost.sum(0) + 1e-10 >= cost[:, 0].sum()).all())
        for field in view.meta.groupby("movie").groups.values():
            self.assertEqual(pairs.closer[field].sum(), 4)
            expected = np.sort(cost[field, 0])[:4]
            np.testing.assert_array_equal(
                expected, np.sort(cost[field[pairs.closer[field]], 0])
            )

    def test_earlier_signal_and_labels_cannot_choose_donors(self):
        view, xy = example()
        before = s.assign(view, xy)
        view.x[h.ORDERED[-5:]] = np.nan
        view.x["fixed_protein"] = -1e6
        view.meta["future_matches"] = np.arange(len(xy))
        after = s.assign(view, xy)
        np.testing.assert_array_equal(before.donors, after.donors)
        np.testing.assert_array_equal(before.closer, after.closer)
        for key in before.gaps:
            np.testing.assert_array_equal(before.gaps[key], after.gaps[key])

    def test_bad_field_family_or_reuse_is_rejected(self):
        view, xy = example()
        bad = s.assign(view, xy).donors
        for i in [0, 1]:
            row = bad.copy()
            row[i, 0] = row[3, 0]
            with self.assertRaisesRegex(ValueError, "exactly once"):
                s.check_donors(view.meta, row)
        for donor in [np.arange(14), np.roll(np.arange(14), 7)]:
            with self.assertRaisesRegex(ValueError, "family"):
                s.check_donors(view.meta, donor[:, None])
        view.meta.loc[0, "donor"] = 8
        with self.assertRaisesRegex(ValueError, "outside"):
            s.assign(view, xy)

    def test_position_cost_and_id_tie_break(self):
        view, xy = example()
        view.x[:] = 0.5
        xy[:] = 0.1
        pairs = s.assign(view, xy)
        np.testing.assert_array_equal(pairs.closer, view.meta.cell <= 4)
        xy[1, 0] += 0.35
        self.assertAlmostEqual(s.distances(view.x, xy)["position"][0, 1], 0.35)
        self.assertEqual(len(s.TRACKING), 20)

    def test_current_image_and_all_tracking_columns_are_unchanged(self):
        view, xy = example()
        query = view.x[h.ORDERED].to_numpy()
        original = query.copy()
        for donor in s.assign(view, xy).donors.T:
            changed = s.swap(query, donor)
            np.testing.assert_array_equal(changed[:, :-5], original[:, :-5])
            np.testing.assert_array_equal(changed[:, -5:], original[donor, -5:])
        np.testing.assert_array_equal(query, original)
        with self.assertRaisesRegex(ValueError, "five"):
            s.swap(query[:, :-1], np.arange(len(query)))

    def test_balance_and_fingerprints_follow_recipients(self):
        view, xy = example()
        pairs = s.assign(view, xy)
        table = s.balance(view.meta, pairs, {"test": pairs.closer})
        all_cells = table[table.movie == "all"].set_index("method")
        self.assertEqual(all_cells.loc["local", "cells"], 8)
        for key, dist in pairs.gaps.items():
            self.assertAlmostEqual(
                all_cells.loc["random_pool", key], dist[pairs.closer, 2:].mean()
            )
        a = s.assignments(view.meta, pairs)
        pairs.closer[0] = ~pairs.closer[0]
        b = s.assignments(view.meta, pairs)
        self.assertFalse((a.sha256 == b.sha256).any())

    def test_reference_fingerprints_are_required_for_all_five_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            table = pd.DataFrame(
                {
                    "hour": s.HOUR,
                    "method": s.PRIOR,
                    "block": "main",
                    "cohort": "original",
                    "sha256": "x",
                }
            )
            table.to_csv(path, index=False)
            replay = table.replace({"method": {"reassigned": "selected5_original"}})
            s.verify_prior(replay, path)
            with self.assertRaisesRegex(ValueError, "forecasts changed"):
                s.verify_prior(replay.iloc[1:], path)
            replay.loc[0, "sha256"] = "bad"
            with self.assertRaisesRegex(ValueError, "forecasts changed"):
                s.verify_prior(replay, path)

    def test_forecast_uses_same_training_data_for_own_and_local(self):
        rng = np.random.default_rng(736)
        view, xy = example()
        train_view, _ = example(t.TRAIN)
        train = v.Panel(train_view, rng.random((14, 144)))
        target = v.Panel(view, rng.random((14, 144)))
        labels = v.Examples(np.arange(14), rng.random((14, 3)), train.fields)
        matches = s.assign(view, xy)
        run = s.forecast(train, target, labels, matches)
        self.assertEqual(len(run.forecasts), 206)
        expected = v.shared(
            train_view.x[h.ORDERED].to_numpy(),
            labels.truth,
            train.fields,
            s.swap(view.x[h.ORDERED].to_numpy(), matches.donors[:, 0]),
        )
        np.testing.assert_allclose(run.forecasts["ordered_local"], expected)
        train.view.meta["date"] = t.TEST
        with self.assertRaisesRegex(ValueError, "training date"):
            s.forecast(train, target, labels, matches)


if __name__ == "__main__":
    unittest.main()
