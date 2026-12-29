"""Guard the split, time boundary, staging rule and geometry for the EPIC atlas."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_atlas as a


def synthetic():
    return pd.DataFrame(
        [
            (f"ABa{i}", t, i * t, i % 5, i // 5, i % 3, 12 + i % 4)
            for t in range(1, 6)
            for i in range(14 + t)
        ],
        columns=["cell", "time", *a.COLUMNS],
    )


class AtlasTests(unittest.TestCase):
    def test_stage_and_late_corruption(self):
        raw = (
            b"cellTime,cell,time,blot,x,y,z,size\n"
            b"A:3,A,3,broken,!,!,!,!\nA:2,A,2,4,1,1,2,2\n"
            b"A:1,A,1,1,0,1,4,2\nB:2,B,2,7,0,0,2,2\nB:3,B,3,broken,!,!,!,!\n"
        )
        self.assertEqual(a.cutoff(raw, 2), 2)
        self.assertIsNone(a.cutoff(raw, 3))
        self.assertEqual(list(a.window(raw, 2, 2).blot), [4, 7])

    def test_feature_boundaries(self):
        p = synthetic()
        obs = a.observe(p, "film", "g", 5)
        self.assertEqual(obs.x.shape, (15, 5, a.SELF + 8))
        self.assertEqual(obs.center, 45)
        self.assertEqual(obs.scale, 45)
        self.assertEqual(obs.signal[0, -1], -1)
        np.testing.assert_allclose(obs.x[:, :, 0], np.arcsinh(obs.signal))
        q = p[p.cell.ne("ABa18")]
        self.assertEqual(len(a.observe(q, "film", "g", 5).ids), 15)
        self.assertNotEqual(obs.center, a.observe(q, "film", "g", 5).center)
        with self.assertRaisesRegex(ValueError, "frame"):
            a.observe(p, "film", "g", 4)

    def test_no_self_in_community(self):
        p = synthetic().query("time==5").set_index("cell")
        p.blot = 0
        p.loc["ABa0", "blot"] = 99
        x, _ = a.frame_features(p, 0, 1)
        self.assertEqual(x[0, a.SELF], 0)
        self.assertEqual(x[0, a.SELF + 4], 0)
        self.assertGreater(x[:, a.SELF + 4].max(), 0)

    def test_invalid_input(self):
        p = synthetic()
        self.assertEqual(
            a.observe(pd.concat([p, p.iloc[:1]]), "m", "g", 5), "invalid_names"
        )
        self.assertEqual(a.observe(p.assign(blot=0), "m", "g", 5), "invalid_scale")
        self.assertEqual(
            a.observe(p.assign(z=np.nan), "m", "g", 5), "invalid_measurement"
        )

    def test_dates_prefix_and_strain(self):
        d = pd.DataFrame(
            [
                ("20081130_a", "20081201", "RW2"),
                ("20081201_c", "20081202", "RW4"),
                ("20081202_b", "20081130", "RW5"),
                ("20091201_y", "20091201", "RW2"),
                ("20091120_e", "20091130", "RW8"),
            ],
            columns=["movie", "date", "strain"],
        )
        self.assertEqual(list(a.disjoint(d[1:], d[:1]).index), [4])

    def test_aliases(self):
        self.assertEqual(a.key("EGL-27.b"), a.key("egl-27.c"))
        self.assertEqual(a.key("F47H4.1"), a.key("lsy-27"))
        self.assertNotEqual(a.key("ABC.1"), a.key("ABC.2"))
        m = pd.read_csv(a.CATALOG, keep_default_na=False)
        m["symbol"] = m.gene.apply(a.key)
        m["tid"] = m.transcript.str.lower().str.extract(r"^(\w+\.\d+)")
        for column in ["tid", "strain"]:
            self.assertEqual(m.groupby(column).symbol.nunique().max(), 1)

    def test_outer_and_inner_folds(self):
        table = pd.read_csv(a.CATALOG.parent / "roster.csv", dtype={"date": str})
        train, held = a.split(table)
        self.assertEqual((len(train), len(held)), (153, 45))
        seen = []
        for fold in range(4):
            left, right = a.split(table, fold)
            self.assertTrue(set(left + right).issubset(train))
            seen.extend(right)
        self.assertCountEqual(train, seen)
        self.assertEqual(set(train) & set(held), set())
