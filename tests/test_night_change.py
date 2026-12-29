"""Check that future changes use two windows strictly beyond every predictor."""

import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from space_temp import night_atlas as atlas
from space_temp import night_change as c


def synthetic(n=12):
    x = np.random.default_rng(23).normal(size=(n, 17, atlas.SELF + 8))
    return atlas.Movie(
        "test", "symbol", 20, 5, 2, np.array([f"A{i}" for i in range(n)]), x, x[:, :, 0]
    )


def raw():
    rows = ["cellTime,cell,time,blot,x,y,z,size"]
    for i in range(4):
        for t in range(20, 29):
            if t == 24 and i == 2:
                continue
            value = 1e8 if t in [20, 24, 25] else t * i
            if (i, t) in [(1, 24), (3, 28)]:
                value = "missing"
            rows.append(f"A{i}:{t},A{i},{t},{value},1,2,3,4")
    return ("\n".join(rows) + "\n").encode()


class TestChange(unittest.TestCase):
    def test_disjoint_windows_and_naming(self):
        a = c.future(synthetic(4), raw())
        np.testing.assert_allclose(a[:2], np.array([[-5, -5], [17, 22]]) / 2)
        self.assertTrue(np.isnan(a[2:]).all())
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            c.future(synthetic(4), raw() + b"A0:28,A0,28,3,1,2,3,4\n")

    def test_no_signal_has_no_signal_summaries(self):
        m = synthetic()
        x = m.x.copy()
        x[:, :, :2] = 1e6
        x[:, :, atlas.SELF :] = 2e6
        z = replace(m, x=x)
        np.testing.assert_array_equal(
            c.features(m, "no_signal"), c.features(z, "no_signal")
        )
        self.assertFalse(np.array_equal(c.features(m, "focal"), c.features(z, "focal")))

    def test_invariance_and_current_boundary(self):
        m = synthetic()
        z = replace(m, x=m.x[:, [*range(15, -1, -1), 16]])
        for mode in ["current", "summary", "sorted"]:
            np.testing.assert_allclose(c.features(m, mode), c.features(z, mode))
        np.testing.assert_allclose(c.features(m, "ordered"), c.features(z, "reversed"))
        self.assertFalse(
            np.array_equal(c.features(m, "ordered"), c.features(z, "ordered"))
        )
        other = replace(m, x=m.x[:, :16])
        with self.assertRaises(ValueError):
            c.features(other, "scrambled")

    def test_movie_and_gene_weights(self):
        movies = {
            "a": synthetic(),
            "b": synthetic(16),
            "c": replace(synthetic(), gene="other"),
            "d": synthetic(9),
        }
        y = {k: np.zeros((len(m.ids), 2)) for k, m in movies.items()}
        _, target, w = c.source(movies, list(movies), y, "current")
        np.testing.assert_allclose(target, 0)
        self.assertEqual(len(w), 40)
        np.testing.assert_allclose(
            [w[:12].sum(), w[12:28].sum(), w[28:].sum()], [0.25, 0.25, 0.5]
        )

    def test_lock_has_ids_values_and_order(self):
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]}, index=["a", "b"])

        def lock(x):
            return c.fingerprints({"movie": x}).sha256.item()

        for other in [
            df + 1,
            df.rename(index={"a": "c"}),
            df[["b", "a"]],
            df.iloc[::-1],
        ]:
            self.assertNotEqual(lock(df), lock(other))


if __name__ == "__main__":
    unittest.main()
