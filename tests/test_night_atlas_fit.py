"""Synthetic safeguards for the EPIC model search and forecast lock."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from space_temp import night_atlas as atlas
from space_temp import night_atlas_fit as fit


def mock_movie(name, gene, size=10):
    rng = np.random.default_rng(379 + size)
    x = rng.standard_normal((size, 5, atlas.SELF + 8))
    return atlas.Movie(
        name,
        gene,
        7,
        0.0,
        1.0,
        np.array([f"C{i}" for i in range(size)]),
        x,
        np.sinh(x[:, :, 0]),
    )


def example():
    t = pd.DataFrame(
        [
            (
                f"m{i}",
                f"g{i}",
                f"d{i}",
                f"s{i}",
                i if i < 4 else -1,
                "development" if i < 4 else "held",
            )
            for i in range(5)
        ],
        columns=["movie", "symbol", "date", "strain", "fold", "status"],
    )
    movies = {
        r.movie: mock_movie(r.movie, r.symbol, 8 + i)
        for i, r in enumerate(t.itertuples())
    }
    labels = {n: m.signal[:, -1] - 0.25 for n, m in movies.items() if n != "m4"}
    return t, movies, labels


class AtlasFitTests(unittest.TestCase):
    def test_development_reads_only_training(self):
        t, movies, _ = example()

        class Fake:
            def read(self, name):
                if name == "CDm4.csv":
                    raise AssertionError("held-out outcome read")
                return name

        with patch.object(fit, "target", lambda m, raw: m.signal[:, 0]):
            self.assertEqual(
                set(fit.development(Fake(), t, movies)), set(movies) - {"m4"}
            )

    def test_missing_frame_and_fate(self):
        m = mock_movie("s", "g", 3)
        raw = b"cellTime,cell,time,blot,x,y,z,size\n"
        for i in range(3):
            for j in range(8, 12):
                if i == 1 and j == 10:
                    continue
                name = "daughter" if i == 2 and j == 11 else f"C{i}"
                raw += f"{name}:{j},{name},{j},7,0,0,0,0\n".encode()
        np.testing.assert_allclose(fit.target(m, raw), [7, np.nan, np.nan])

    def test_arm_boundaries(self):
        m = mock_movie("r", "a")
        x = fit.visible(m, "spatial")
        np.testing.assert_array_equal(fit.visible(m, "snapshot"), x[:, [-1]])
        np.testing.assert_array_equal(fit.visible(m, "two"), x[:, [0, -1]])
        self.assertEqual(fit.visible(m, "cell").shape[2], atlas.SELF + 1)
        a = fit.visible(m, "scrambled")
        np.testing.assert_array_equal(a[:, [0, -1]], x[:, [0, -1]])
        np.testing.assert_array_equal(np.sort(a, axis=1), np.sort(x, axis=1))
        self.assertFalse(np.array_equal(x, a))

    def test_gene_weighting(self):
        movies = {
            k: mock_movie(k, g, n)
            for k, g, n in [("a", "g", 1), ("b", "g", 2), ("c", "h", 5)]
        }
        labels = {
            "a": np.array([0.0]),
            "b": np.zeros(2),
            "c": np.array([1.0, 1.0, np.nan, 1.0, 1.0]),
        }
        tr = fit.pack(movies, list(movies), "spatial", labels)
        self.assertAlmostEqual(tr.evaluate(np.zeros(7)), 0.5)
        self.assertEqual(tr.counts, [1, 2, 4])
        self.assertAlmostEqual(tr.weight[0], 0.25)

    def test_baseline_record_and_lock(self):
        data = example()
        fit.init(data)
        rows = fit.evaluate((0, "snapshot", None))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["movies"], 1)
        self.assertAlmostEqual(rows[0]["mae"], 0.25)
        self.assertAlmostEqual(rows[-1]["mae"], 0.0)
        selection = pd.DataFrame(
            [{**rows[0], "mode": m, "variant": "selected"} for m in fit.MODES]
        )
        pred = fit.final(data, selection)
        hashes = fit.fingerprints(pred)
        self.assertEqual(len(pred), 12)
        self.assertTrue(hashes.equals(fit.fingerprints(pred.iloc[::-1])))
        self.assertEqual(pred.loc[0, "nucleus"], "C0")
        self.assertTrue(np.isfinite(pred["cell"]).all())
        pred.loc[0, "nucleus"] = "new"
        self.assertFalse(hashes.equals(fit.fingerprints(pred)))

    def test_models_train_and_visible_arms(self):
        fit.init(example())
        _, movies, labels = example()
        for family in fit.NETS:
            tr = fit.pack(movies, list(labels), "snapshot", labels)
            q = fit.pack(movies, ["m4"], "snapshot")
            pred = fit.train_seed(tr, q, (family, 16, 0.1), 28, steps=(2,))
            self.assertEqual(pred[2].shape, (12,))
            self.assertTrue(np.isfinite(pred[2]).all())
        m = movies["m4"]
        for name in ("moments", "filter"):
            x = torch.Tensor(fit.visible(m, "spatial"))
            y = torch.Tensor(fit.visible(m, "scrambled"))
            net = fit.Forecast(name, x.shape[1:], 16).eval()
            torch.nn.init.uniform_(net.head[-1].weight)
            torch.testing.assert_close(net(x), net(y))

    def test_selection_and_inference_smoke(self):
        data = example()
        fit.init(data)

        def fast(tr, q, conf, seed, steps=(2,)):
            return {step: q.x[:, -1, -1] - 0.25 for step in steps}

        results = []
        with (
            patch.object(fit, "CONFIGS", (("gru", 16, 0.1),)),
            patch.object(fit, "STEPS", (2,)),
            patch.object(fit, "train_seed", fast),
        ):
            for fold in range(4):
                for mode in fit.MODES:
                    for config in (None, *fit.CONFIGS):
                        results.extend(fit.evaluate((fold, mode, config)))
            ranks, choices = fit.choices(pd.DataFrame(results), data)
            self.assertEqual(len(choices), 15)
            self.assertEqual(len(ranks), 34)
            self.assertEqual(len(fit.fingerprints(fit.final(data, choices))), 1)
            with self.assertRaises(ValueError):
                fit.choices(pd.DataFrame(results[1:]), data)

            df = pd.DataFrame(results)
            for column, value in [("genes", 513), ("steps", 1601), ("mae", np.nan)]:
                broken = df.copy()
                broken.loc[0, column] = value
                with self.assertRaises(ValueError):
                    fit.choices(broken, data)
            _, reverse = fit.choices(df.iloc[::-1].assign(mae=1.0), data)
            self.assertEqual(
                set(reverse[reverse.variant.eq("selected")].family), {"carry"}
            )
