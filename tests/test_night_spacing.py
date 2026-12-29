import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_atlas as atlas
from space_temp import night_atlas_fit as fit
from space_temp import night_spacing as task


def frame_data():
    return pd.DataFrame(
        [
            (f"{t}_{i}", f"ABa{i}", t, float(i - t), i, i + t, i % 3, i % 4 + 2)
            for t in range(4, 29)
            for i in range(24)
        ],
        columns=["cellTime", "cell", "time", *atlas.COLUMNS],
    )


def assemble(df, name="x", gene="one"):
    m = atlas.observe(df[df.time.between(16, 20)], name, gene, 20)
    return task.extend(m, df[df.time.between(4, 20)])[0]


def roster():
    return pd.DataFrame(
        [
            ("x", "one", "development", "a", "01"),
            ("y", "two", "held", "b", "02"),
        ],
        columns=["movie", "symbol", "status", "strain", "date"],
    )


def raw(frame):
    return frame.to_csv(index=False).encode()


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.df = frame_data()
        self.m = assemble(self.df)
        self.train = task.outcomes(self.m, raw(self.df))

    def test_same_names_for_every_schedule_even_with_missing_unsampled_frame(self):
        # Frame 11 is absent from all five-reading grids.
        df = self.df[~(self.df.time.eq(11) & self.df.cell.eq("ABa0"))]
        m = assemble(df)
        self.assertNotIn("ABa0", m.ids)
        for key, lags in task.SCHEDULES.items():
            x = task.visible(m, key)
            self.assertEqual(x.shape[:2], (23, len(lags)))
            np.testing.assert_array_equal(x[:, -1, -1], m.signal[:, -1])
            np.testing.assert_array_equal(
                x[:, :, -1], m.signal[:, 16 - np.array(lags[::-1])]
            )
        with self.assertRaises(ValueError):
            task.extend(m, df)

    def test_unselected_values_cannot_change_selected_features(self):
        for schedule in ("snapshot", "wide", "close", "pair16"):
            df = self.df.copy()
            mask = ~df.time.isin([20 - t for t in task.SCHEDULES[schedule]])
            df.loc[mask, ["blot", "x", "size"]] += 500
            np.testing.assert_array_equal(
                task.visible(self.m, schedule), task.visible(assemble(df), schedule)
            )
        original = atlas.observe(self.df[self.df.time.between(16, 20)], "x", "one", 20)
        np.testing.assert_array_equal(
            task.visible(self.m, "close"), fit.visible(original, "spatial")
        )

    def test_scramble_permutations_hold_current_fixed(self):
        for name in task.FIVE:
            normal = task.visible(self.m, name)
            shuffled = task.visible(self.m, name, True)
            np.testing.assert_array_equal(normal[:, -1], shuffled[:, -1])
            self.assertFalse(np.array_equal(normal, shuffled))
            np.testing.assert_array_equal(shuffled, task.visible(self.m, name, True))
            np.testing.assert_array_equal(
                np.sort(shuffled, axis=1), np.sort(normal, axis=1)
            )
            np.testing.assert_allclose(shuffled.mean(1), normal.mean(1), atol=1e-12)
        with self.assertRaises(ValueError):
            task.visible(self.m, "pair4", True)

    def test_followup_stops_at_gaps_and_rejects_nonfinite_endpoints(self):
        df = self.df[~(self.df.time.eq(26) & self.df.cell.eq("ABa0"))].copy()
        df.loc[df.time.eq(24) & df.cell.eq("ABa1"), "blot"] = np.inf
        y = task.outcomes(self.m, raw(df))
        self.assertTrue(y[4].continuous.all())
        self.assertTrue(np.isfinite(y[4].y[0]))
        self.assertTrue(np.isnan(y[4].y[1]))
        self.assertFalse(y[8].continuous[0])
        self.assertTrue(np.isnan(y[8].y[0]))
        self.assertTrue(np.isfinite(y[8].y[1]))
        np.testing.assert_allclose(y[4].y, fit.target(self.m, raw(df)), equal_nan=True)
        with self.assertRaises(ValueError):
            task.outcomes(self.m, raw(pd.concat([df, df.tail(1)])))

    def test_prepare_never_parses_reserved_followup(self):
        tab = roster()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.zip"
            csv = Path(directory) / "roster.csv"
            tab.to_csv(csv, index=False)
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("CDx.csv", raw(self.df))
                # Duplicated later trajectories would fail the outcome parser.
                z.writestr("CDy.csv", raw(pd.concat([self.df, self.df.tail(2)])))
            movies = {
                name: atlas.observe(self.df[self.df.time.between(16, 20)], name, g, 20)
                for name, g in [("x", "one"), ("y", "two")]
            }
            with (
                patch.object(atlas, "load", return_value=(tab, movies)),
                patch.object(fit, "ROSTER", csv),
                patch.object(task, "outcomes", wraps=task.outcomes) as spy,
            ):
                data = task.prepare(path)
                self.assertEqual(set(data.labels), {"x"})
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(spy.call_args.args[0].name, "x")
                self.assertEqual(sum(data.history.history17), 48)

    def test_training_weights_and_masked_query(self):
        entries = {
            "x": self.m,
            "y": replace(self.m, name="y", gene="two"),
            "z": replace(self.m, name="z", gene="two"),
        }
        labels = {k: task.outcomes(m, raw(self.df)) for k, m in entries.items()}
        labels["y"][4].y[:8] = np.nan
        for name in task.SCHEDULES:
            tr = task.pack(entries, list(entries), name, False, 4, labels)
            q = task.pack(entries, list(entries), name, False, 4)
            self.assertEqual(tr.counts, [24, 16, 24])
            self.assertIsNone(q.y)
            self.assertEqual(len(q.x), 72)
            self.assertAlmostEqual(tr.weight[:24].sum(), 0.5)
            self.assertAlmostEqual(tr.weight[24:40].sum(), 0.25)
            self.assertAlmostEqual(tr.weight[40:].sum(), 0.25)
        with self.assertRaises(ValueError):
            task.estimate(tr, tr, "ordered")

    def test_both_locks_cover_every_cell_and_every_schedule(self):
        data = task.Prepared(
            roster(),
            {"x": self.m, "y": replace(self.m, name="y", gene="two")},
            {"x": self.train},
            pd.DataFrame(),
        )

        def estimate(train, query, family):
            self.assertIsNone(query.y)
            self.assertIn(family, ("moments", "ordered"))
            self.assertEqual(len(train.y), 24)
            return query.x[:, -1, -1] + np.mean(train.y)

        with (
            patch.object(task, "estimate", side_effect=estimate) as predictor,
            patch("builtins.print"),
        ):
            pred = {i: task.forecast(data, i) for i in task.LEADS}
            self.assertEqual(predictor.call_count, 42)
        locks = task.locks(data, pred)
        self.assertEqual(len(task.METHODS), 32)
        self.assertEqual(locks["lead4"].forecast_n.sum(), 24)
        self.assertFalse(locks["lead4"].equals(locks["lead8"]))
        np.testing.assert_allclose(
            pred[8].mean_all, self.m.signal.mean(axis=1), atol=1e-15
        )
        with self.assertRaises(ValueError):
            task.locks(data, {4: pred[4]})
        with self.assertRaises(ValueError):
            task.locks(data, {4: pred[4], 8: pred[8].iloc[:-1]})
        with self.assertRaises(ValueError):
            task.forecast(replace(data, labels={"x": self.train, "y": self.train}), 4)

    def test_fixed_training_budget(self):
        train = task.pack({"x": self.m}, ["x"], "wide", False, 8, {"x": self.train})
        query = task.pack({"x": self.m}, ["x"], "wide", False, 8)
        with patch.object(
            fit, "train_seed", return_value={1600: np.arange(24)}
        ) as mocked:
            forecast = task.estimate(train, query, "moments")
            np.testing.assert_array_equal(forecast, np.arange(24))
            self.assertEqual(
                [x.args[2:] for x in mocked.call_args_list],
                [(("moments", 64, 0.1), seed, (1600,)) for seed in fit.SEEDS],
            )


if __name__ == "__main__":
    unittest.main()
