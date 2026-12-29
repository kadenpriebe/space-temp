import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_anchor as task
from space_temp import night_anchor_stage as screen
from space_temp import night_atlas as atlas
from space_temp import night_atlas_fit as fit
from space_temp import night_spacing as spacing


def raw(future=True, flat=False):
    rows = ["cellTime,cell,time,blot,x,y,z,size"]
    for i in range(105):
        for t in range(1, 29 if future else 21):
            if i < (90 if t < 20 else 105):
                y = 1 if flat and t == 20 else i + t
                rows.append(
                    f"{t}_{i},ABa{i:03d},{t},{y},{i},{t + i},{i % 7},{i % 3 + 1}"
                )
    return ("\n".join(rows) + "\n").encode()


def sample():
    x = np.random.default_rng(3329).normal(size=(36, 17, 6))
    return fit.Pack(x, None, np.ones(36) / 36, [36], ["gene"])


def prepared():
    m, n, n5 = task.prefix(raw(), "h", "held")
    roster = []
    movies = {}
    labels = {}
    history = []
    for i in range(5):
        name = f"m{i}"
        gene = f"g{i}"
        status = "development" if i < 4 else "held"
        roster.append((name, gene, status, i if i < 4 else -1, f"a{i}", f"d{i}"))
        movies[name] = replace(m, name=name, gene=gene)
        history.append((name, gene, status, 20, n, n5, len(m.ids)))
        if i < 4:
            labels[name] = spacing.outcomes(movies[name], raw())
    return spacing.Prepared(
        pd.DataFrame(
            roster, columns=["movie", "symbol", "status", "fold", "strain", "date"]
        ),
        movies,
        labels,
        pd.DataFrame(
            history,
            columns=[
                "movie",
                "gene",
                "status",
                "cutoff",
                "cutoff_n",
                "history5",
                "history17",
            ],
        ),
    )


class AnchorTests(unittest.TestCase):
    def test_stage_selection_excludes_every_held_movie(self):
        table = prepared().roster
        # Test files are deliberately absent. Development has one valid threshold.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.zip"
            with zipfile.ZipFile(path, "w") as z:
                for i in range(4):
                    z.writestr(f"CDm{i}.csv", raw())
            with (
                patch.object(task, "roster", return_value=table),
                patch.object(task.night_epic, "fetch", return_value=path),
                patch.object(screen, "STAGES", list(range(40, 101, 10))),
            ):
                out = screen.screen(path)
            self.assertEqual(out.loc[out.stage.eq(100), "lead4"].item(), 360)
            self.assertEqual(out.loc[out.stage.eq(100), "genes8"].item(), 4)
            self.assertEqual(out.loc[out.stage.lt(100), "history"].sum(), 0)

    def test_stage_selection_uses_continuous_names(self):
        records = raw().decode().splitlines()
        records = [line for line in records if not line.startswith("23_10,")]
        screen100 = list(
            screen.counts(("\n".join(records) + "\n").encode(), [100, 106])
        )
        self.assertEqual(
            screen100, [{"stage": 100, "history": 90, "lead4": 89, "lead8": 89}]
        )

    def test_unscheduled_fluorescence_cannot_change_selected_features(self):
        movie, _, _ = task.prefix(raw(), "one", "g")
        lines = raw().decode().splitlines()
        # Four of the 17 frames are recent. The fifth measurement is at t=4.
        for i in range(1, len(lines)):
            row = lines[i].split(",")
            if 4 < int(row[2]) < 17:
                row[3] = str(20000 - float(row[3]))
                lines[i] = ",".join(row)
        perturbed, _, _ = task.prefix(("\n".join(lines) + "\n").encode(), "one", "g")

        def design(m, k):
            pack = spacing.pack({"one": m}, ["one"], "all", False, 4)
            return task.select(pack, k).x

        for key in ("anchor", "interpolated", "compact", "snapshot", "recent4"):
            np.testing.assert_array_equal(design(movie, key), design(perturbed, key))
        self.assertFalse(
            np.array_equal(design(movie, "dense"), design(perturbed, "dense"))
        )

    def test_first_crossing_survives_future_deletion(self):
        m, n, n5 = task.prefix(raw(), "one", "g")
        censored, _, _ = task.prefix(raw(False), "one", "g")
        self.assertEqual((n, n5, m.cut, len(m.ids)), (105, 90, 20, 90))
        np.testing.assert_array_equal(m.x, censored.x)
        np.testing.assert_array_equal(m.signal, censored.signal)
        changed = raw(False) + b"t,bad,21,broken,?,0,0,0\n" * 100
        self.assertEqual(task.first_stage(changed), 20)
        with self.assertRaises(ValueError):
            task.first_stage(changed, 106)
        # Never choose a later frame to obtain a usable scale.
        with self.assertRaises(TypeError):
            task.prefix(raw(flat=True), "one", "g")
        self.assertNotIn("cutoff", task.roster())
        self.assertNotIn("forecast_n", task.roster())

    def test_only_development_followup_enters_training(self):
        table = prepared().roster
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "movies.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for i in range(5):
                    content = raw()
                    if i == 4:
                        # Ambiguous future names would fail the outcome parser.
                        content += b"aa,ABa000,23,0,0,0,0,0\n"
                    archive.writestr(f"CDm{i}.csv", content)
            with (
                patch.object(task, "roster", return_value=table),
                patch.object(task.night_epic, "fetch", return_value=path),
                patch.object(spacing, "outcomes", wraps=spacing.outcomes) as reader,
            ):
                data = task.prepare(path)
                self.assertEqual(
                    [r.args[0].name for r in reader.call_args_list],
                    ["m0", "m1", "m2", "m3"],
                )
                self.assertNotIn("m4", data.labels)
                self.assertEqual(len(data.movies["m4"].ids), 90)

    def test_selected_slots_do_not_depend_on_unscheduled_readings(self):
        base = sample()
        for method in task.NETWORKS:
            idx = task.slots(method)
            hidden = np.setdiff1d(np.arange(17), idx)
            redacted = base.x.copy()
            redacted[:, hidden] = np.nan
            perm = base.x[:, [13, 14, 15, 0, 16]]
            x = task.select(base, method, perm)
            other = task.select(replace(base, x=redacted), method, perm)
            np.testing.assert_array_equal(x.x, other.x)
            self.assertTrue(np.isfinite(x.x).all())
            np.testing.assert_array_equal(x.x[:, -1], base.x[:, -1])
            if method not in ("compact", "interpolated"):
                self.assertEqual(x.x.shape, base.x.shape)
                np.testing.assert_array_equal(x.x[:, hidden], 0)
        np.testing.assert_array_equal(task.slots("anchor"), [0, 13, 14, 15, 16])
        np.testing.assert_array_equal(task.slots("wide"), [0, 4, 8, 12, 16])
        np.testing.assert_array_equal(task.slots("recent4"), [13, 14, 15, 16])
        np.testing.assert_array_equal(task.slots("snapshot"), [16])
        with self.assertRaises(ValueError):
            task.select(base, "scrambled", base.x[:, [0, 13, 14, 16, 15]])

    def test_linear_fill_and_current_preservation(self):
        base = sample()
        x = task.select(base, "interpolated").x
        for t in range(17):
            if 0 < t < 13:
                expected = ((13 - t) * base.x[:, 0] + t * base.x[:, 13]) / 13
                np.testing.assert_allclose(x[:, t], expected, atol=1e-14)
            else:
                np.testing.assert_array_equal(x[:, t], base.x[:, t])

    def test_calibration_is_weighted_and_applies_to_the_change(self):
        carry = np.array([1.0, 8.0, 4.0, 1.0, -2.0])
        pred = carry + np.array([2.0, 3.0, -1.0, 4.0, 0.0])
        y = np.array([7.0, -1.0, 3.0, 10.0, -4.0])
        w = np.array([1.0, 1.0, 1.0, 20.0, 1.0])
        rule = task.calibrate(y, carry, pred, w)
        design = np.column_stack([np.ones(5), pred - carry])
        beta = np.linalg.lstsq(
            np.sqrt(w[:, None]) * design, np.sqrt(w) * (y - carry), rcond=None
        )[0]
        np.testing.assert_allclose([rule["intercept"], rule["slope"]], beta)
        np.testing.assert_allclose(
            task.adjustment(carry, pred, rule), carry + design @ beta
        )
        self.assertEqual(rule["radius80"], abs(y[3] - pred[3]))
        constant = task.calibrate(y, carry, carry, w)
        self.assertEqual(constant["slope"], 0)
        self.assertAlmostEqual(constant["intercept"], np.average(y - carry, weights=w))

    def test_only_source_in_calibration_and_all_test_cells_in_each_lock(self):
        data = prepared()
        calls = []

        def estimate(train, query, family):
            self.assertIsNone(query.y)
            self.assertEqual(family, "ordered")
            self.assertFalse(set(train.genes) & set(query.genes))
            self.assertNotIn("g4", train.genes)
            calls.append((train.genes, query.genes))
            return query.x[:, -1, -1]

        with (
            patch.object(spacing, "estimate", side_effect=estimate),
            patch("builtins.print"),
        ):
            predictions, tables = task.run(data)
        self.assertEqual(len(calls), 42)
        for lead in spacing.LEADS:
            self.assertEqual(len(predictions[lead]), 90)
            self.assertEqual(tables[f"lead{lead}"].forecast_n.sum(), 90)
            self.assertEqual(tables["folds"].query("lead==@lead").valid_n.sum(), 360)
            self.assertEqual(
                tables["calibration"].query("lead==@lead").method.tolist(),
                list(task.PRIMARY),
            )
        self.assertNotEqual(tables["lead4"].sha256[0], tables["lead8"].sha256[0])
        with self.assertRaises(ValueError):
            task.run(replace(data, labels={**data.labels, "m4": data.labels["m0"]}))
        with self.assertRaises(ValueError):
            task.locks(
                data, {4: predictions[4]}, tables["calibration"], tables["folds"]
            )

    def test_historical_roster_remains_exposure_disjoint(self):
        table = task.roster()
        for fold in (None, 0, 1, 2, 3):
            dev, test = atlas.split(table, fold)
            self.assertFalse(set(dev) & set(test))
            if fold is None:
                self.assertEqual((len(dev), len(test)), (153, 45))


if __name__ == "__main__":
    unittest.main()
