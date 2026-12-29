"""The RNA forecast panel and calibration must use only allowed observations."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from space_temp import night_transcript as t


class TranscriptTest(unittest.TestCase):
    def test_affine_and_future_invariance(self):
        x = np.arange(64, dtype=float).reshape(2, 32)
        x[1, :17] = 1
        recalibrated = (x - 4) * np.array([[7.2], [1.3]]) + 0.1
        recalibrated[:, 17:] = np.nan
        np.testing.assert_array_equal(t.visible(x), t.visible(recalibrated))
        self.assertTrue((t.visible(x)[1] == 0).all())
        with self.assertRaises(ValueError):
            t.visible(x[:, :16])
        recalibrated[0, 4] = np.nan
        with self.assertRaises(ValueError):
            t.visible(recalibrated)

    def test_misaligned_keys_and_bad_trace(self):
        meta = pd.DataFrame({"Time point": [75, 0, 0]}, index=["1-21", "2-12", "3-7"])
        trace = pd.DataFrame(
            [[0] + [np.nan] * 16, list(range(17))], index=["2-12", "1-21"]
        )
        names = ["1-21", "2-12"]
        self.assertEqual(list(t.matched(meta, trace, names).prefix), [1, 2])
        for bad in [names + names, ["missing", "2-12"]]:
            with self.assertRaises(ValueError):
                t.matched(meta, trace, bad)
        trace.iloc[1, 8] = np.nan
        with self.assertRaises(ValueError):
            t.matched(meta, trace, names)

    def test_read_only_development_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.csv"
            path.write_text(",2-1,3-1,1-1\nNA,2,bad,1\nb,3,bad,4\n")
            data = t.expression(path, ["1-1", "2-1"])
            self.assertEqual(data.loc["1-1", "NA"], 1)
            self.assertEqual(data.loc["2-1", "b"], 3)
            with self.assertRaises(ValueError):
                t.expression(path, ["3-1"])

    def test_panel_eligibility_tie_break_and_rank_by_group(self):
        ids = pd.Series([1] * 5 + [2] * 6)
        values = [0, 0, 0, 1, 2, 0, 0, 0, 0, 10, 20]
        y = pd.DataFrame(
            {
                "b": values,
                "a": values,
                "rare": [1] + [0] * 9 + [1],
                "constant": [0] * 5 + [0] * 3 + [1] * 3,
            }
        )
        x = t.visible(np.random.default_rng(7).normal(size=(len(y), 17)))
        stats, target = t.select(y, ids, x, n=1)
        self.assertEqual(list(stats.index), ["a", "b"])
        self.assertTrue(stats.loc["a", "selected"] and stats.loc["a", "frequent"])
        for g in (1, 2):
            np.testing.assert_allclose(target[ids == g].mean(axis=0), 0, atol=1e-12)
            np.testing.assert_allclose(t.balanced(ids)[ids == g].sum(), 0.5)

    def test_constant_and_tied_scores(self):
        x = np.array([[1, 0], [1, 1], [1, 1], [1, 3]])
        np.testing.assert_allclose(t.spearman(x, -x), [0, -1])
        np.testing.assert_allclose(t.spearman(x, np.zeros_like(x)), 0)

    def test_timing_and_permutation(self):
        for count in [2, 3, 6, 9]:
            x = np.arange(count * 17).reshape(count, 17)
            moved = t.swap(x)
            np.testing.assert_array_equal(moved[:, -1], x[:, -1])
            self.assertTrue(np.all(moved[:, 0] != x[:, 0]))
            np.testing.assert_array_equal(np.sort(moved[:, :-1], axis=0), x[:, :-1])
            np.testing.assert_array_equal(
                t.design(x, "sparse"), x[:, [0, 4, 8, 12, 16]]
            )
            np.testing.assert_array_equal(t.design(x, "current"), x[:, [-1]])
            rev = np.column_stack((x[:, -2::-1], x[:, -1]))
            np.testing.assert_array_equal(
                t.design(x, "sorted"), t.design(rev, "sorted")
            )
            self.assertFalse(
                np.array_equal(t.design(x, "ordered"), t.design(rev, "ordered"))
            )

    def test_training_scaling_is_independent_of_other_queries(self):
        x = np.random.default_rng(21).random((18, 17))
        group = np.repeat([1, 2], [7, 9])
        y = t.responses(x[:16, :2], group)
        before = t.predict(x[:16], y, group, x[16:], "ordered")
        x[17] = 1e6
        after = t.predict(x[:16], y, group, x[16:], "ordered")
        np.testing.assert_allclose(before[0], after[0])


if __name__ == "__main__":
    unittest.main()
