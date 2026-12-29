"""Feature, donor separation and source-only selection checks for RNA contrasts."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from space_temp import night_balance as b


def field(name, donor, seed, n=86):
    rng = np.random.default_rng(seed)
    x = rng.gamma(2, size=(n, 22))
    x[rng.uniform(size=x.shape) < 0.20] = 0
    xy = rng.normal(size=(n, 2))
    return b.base.Field(name, donor, xy, x, rng.normal(size=(n, 8)))


class BalanceTests(unittest.TestCase):
    def test_scaled_units_and_zero_expression(self):
        x = np.array(
            [[1.0, 0.0, 8.0], [2.0, 0.0, 6.0], [0.0, 0.0, 5.0], [700.0, 0.0, 4.0]]
        )
        u = b.scale(x)
        np.testing.assert_allclose(u.mean(0), [1, 0, 1])
        np.testing.assert_allclose(b.scale(x * np.array([4, 3, 0.25])), u)
        self.assertEqual(u[2, 0], 0)
        self.assertLess(u[-1, 0] / u[0, 0], 700)
        with self.assertRaises(ValueError):
            b.scale(x - 1)
        z = b.unit(x)
        np.testing.assert_allclose(z.mean(0), 0, atol=1e-12)
        self.assertAlmostEqual((z * z).sum(1).mean(), 1.0)

    def test_pair_formula_and_feature_sizes(self):
        f = field("a", "X", 89)
        d = b.design(f.xy, f.x, "short")
        pair = b.extra(d.pools, "pair", 0.25)
        single = b.extra(d.pools, "single_gene", 0.25)
        self.assertEqual(d.basic.shape, (len(f.x), 242))
        self.assertEqual(pair.shape, (len(f.x), 4 * 231))
        self.assertEqual(single.shape, (len(f.x), 4 * 242))
        for j, x in enumerate(d.pools):
            a, bval = x[:, 0], x[:, 1]
            q = (a - bval) / (a + bval + 0.25)
            expected = (q - q.mean()) / q.std()
            got = pair[:, j * 231]
            np.testing.assert_allclose(got / got.std(), expected, atol=1e-12)
            fixed = (a - 1) / (a + 1 + 0.25)
            got = single[:, j * 242 + 5]
            np.testing.assert_allclose(
                got / got.std(), (fixed - fixed.mean()) / fixed.std(), atol=1e-12
            )

    def test_each_neighborhood_stays_in_its_field(self):
        f = field("a", "X", 79)
        x = b.design(f.xy, f.x, "long")
        y = b.design(f.xy[:, ::-1] * np.array([-2.0, 2.0]) + 23, f.x, "long")
        np.testing.assert_allclose(x.basic, y.basic, atol=1e-12)
        for a, c in zip(x.pools, y.pools, strict=True):
            np.testing.assert_allclose(a, c, atol=1e-12)
        bad = f.xy.copy()
        bad[0] = bad[1]
        with self.assertRaises(ValueError):
            b.design(bad, f.x, "short")
        d = np.array([[0.0, 1.0], [0.0, 1.0]])
        idx = np.array([[0, 1], [1, 0]])
        for center in [False, True]:
            A = b.operator(idx, d, 1.0, center).toarray()
            np.testing.assert_allclose(A.sum(axis=1), 1)
            self.assertEqual(bool(A[0, 0] > 0), center)

    def test_quadrants_split_before_rank_and_spatial_transforms(self):
        source = field("D1", "D", 332)
        spec = b.SPECS[0]
        observed = {}
        original = b.design

        def record(xy, x, span):
            observed.setdefault(len(x), []).append(xy.copy())
            return original(xy, x[:, :2], span)

        with patch.object(b, "design", side_effect=record):
            scores = b.validate([source], [spec])
        self.assertEqual(scores.shape, (1, 8))
        expected = b.base.inner_fields([source])
        self.assertEqual(sum(map(len, observed.values())), 4)
        for g in expected:
            self.assertTrue(any(np.array_equal(g.xy, u) for u in observed[len(g.x)]))

    def test_ridge_path_equals_direct_equal_image_weight_solve(self):
        rng = np.random.default_rng(8)
        xs = [b.unit(rng.random((n, 11))) for n in (40, 13)]
        ys = [b.training_labels(rng.random((n, 8))) for n in (40, 13)]
        query = b.unit(rng.random((19, 11)))
        specs = [
            b.SPECS[0],
            replace(b.SPECS[0], weight=2, target="normal", penalty=0.1),
        ]
        got = dict(b.path(b.moments(xs, ys), 6, [query], specs))
        for s in specs:
            w = np.repeat([0.5 / 40, 0.5 / 13], [40, 13])
            d = np.r_[np.ones(6), np.repeat(np.sqrt(s.weight), 5)]
            x = np.vstack(xs) * d
            j = 0 if s.target == "rank" else 8
            y = np.vstack(ys)[:, j : j + 8]
            beta = np.linalg.solve(
                x.T @ (w[:, None] * x) + s.penalty * np.eye(11), x.T @ (w[:, None] * y)
            )
            np.testing.assert_allclose(got[s][0], (query * d) @ beta, atol=1e-10)

    def test_selection_keeps_one_penalty_per_configuration(self):
        self.assertEqual(len(b.SPECS), 416)
        score = np.zeros((len(b.SPECS), 8))
        score[:8] = 0.3
        score[0] = 0.31
        score[10, 0] = 0.92
        picks = b.select(score)
        for (method, marker), group in picks.items():
            self.assertEqual(len(group), 4 if method == "basic" else 5)
            self.assertEqual(len(group), len({s.config for s in group}))
            if method == "shared" or (method == "pair" and marker != "CD3"):
                self.assertEqual(group[0], b.SPECS[0])
        self.assertEqual(picks["pair", "CD3"][0], b.SPECS[10])
        with self.assertRaises(ValueError):
            b.select(score[:-1])

    def test_test_proteins_cannot_affect_any_issued_maps(self):
        source = [field("A1", "A+B", 644, 39), field("B1", "A+B", 929, 41)]
        test = field("D1", "D", 111, 47)
        # Reduce the dense solves in this test. Keep real input and label plumbing,
        # every source fold, original comparator, all selections and every prediction.
        original = b.design

        def small(xy, x, span):
            return original(xy, x[:, :2], span)

        with patch.object(b, "design", side_effect=small):
            first, selected, expected = b.forecast(source + [test], "D")
            test.y[:] = np.nan
            second, again, actual = b.forecast(source + [test], "D")
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(selected, again)
        self.assertEqual(set(actual["D1"]), set(b.METHODS) | {"original", "blend"})
        for method, estimate in expected["D1"].items():
            np.testing.assert_array_equal(estimate, actual["D1"][method])
            self.assertEqual(
                b.fingerprint(estimate), b.fingerprint(rankdata(estimate, axis=0))
            )
        with self.assertRaises(ValueError):
            b.predict(source, [test])
        with self.assertRaises(ValueError):
            b.predict(source, [b.Query("A1", test.xy, test.x)])
        with self.assertRaises(ValueError):
            b.predict(source, [b.Query("D1", test.xy, test.x[:, :21])])

    def test_donor_weight_and_benchmark_guards(self):
        rows = []
        for method, gain in [
            ("original", 0),
            ("basic", 0.01),
            ("pair", 0.02),
            ("single_gene", 0.018),
        ]:
            for donor, image, rho in [
                ("A+B", "A1", 0.61),
                ("A+B", "B1", 0.65),
                ("D", "D1", 0.80),
            ]:
                for marker in b.panel:
                    rows.append(
                        (method, donor, image, marker, rho + gain, rho + gain - 0.01)
                    )
        table = pd.DataFrame(
            rows, columns=["method", "held", "field", "marker", "rho", "within_tile"]
        )
        with self.assertRaises(ValueError):
            b.summarize(table)
        with patch.object(b, "REFERENCE", {"overall": 0.715, "A+B": 0.63, "D": 0.80}):
            result = b.summarize(table)
        summary = result["summary"].set_index("method")
        self.assertAlmostEqual(summary.loc["pair", "overall"], 0.735)
        self.assertAlmostEqual(summary.loc["pair", "within_tile"], 0.725)
        self.assertEqual(result["decisions"].passed.tolist(), [True, True, False])


if __name__ == "__main__":
    unittest.main()
