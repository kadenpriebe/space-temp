"""Scale projections, matched controls and held-protein separation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from space_temp import night_align as a


def field(name, donor, seed, n=145):
    rng = np.random.default_rng(seed)
    xy = rng.normal(size=(n, 2))
    x = rng.gamma(3, size=(n, 22))
    y = x[:, :8] + rng.normal(size=(n, 8))
    return a.base.Field(name, donor, xy, x, y)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.f = field("A1", "A+B", 123)

    def test_orthogonal_modes_sorted_by_graph_roughness(self):
        xy = self.f.xy
        L, degree = a.laplacian(xy)
        shifted = a.laplacian(2 * xy[:, ::-1] - 4)[0]
        np.testing.assert_allclose(shifted, L, atol=1e-12)
        np.testing.assert_allclose(L, L.T)
        np.testing.assert_allclose(np.diag(L), degree)
        g = a.geometry(xy, self.cache)
        v = g.modes
        np.testing.assert_allclose(v.T @ v, np.eye(len(xy) - 1), atol=1e-11)
        np.testing.assert_allclose(v.sum(axis=0), 0, atol=1e-11)
        transformed = v.T @ L @ v
        np.testing.assert_allclose(
            transformed, np.diag(np.diag(transformed)), atol=1e-11
        )
        self.assertGreater(np.diff(np.diag(transformed)).min(), -1e-10)
        with patch.object(a, "laplacian", side_effect=AssertionError):
            np.testing.assert_array_equal(v, a.geometry(xy, self.cache).modes)

    def test_shuffling_preserves_rank_and_exact_reconstruction(self):
        q = a.geometry(self.f.xy, self.cache).modes
        x = a.ranks(self.f.x)
        for name in a.CUTS:
            ids = a.split(q.shape[1], name)
            other = a.split(q.shape[1], name, 71)
            self.assertEqual(list(map(len, ids)), list(map(len, other)))
            self.assertEqual(len(np.unique(np.concatenate(other))), q.shape[1])
            for group in [ids, other]:
                np.testing.assert_allclose(
                    sum(a.projection(q[:, j], x) for j in group), x, atol=1e-12
                )
        with self.assertRaises(ValueError):
            a.split(121, "128_32_8_2")

    def test_adjustment_preserves_directions_and_control_preserves_eigenvalues(self):
        x = self.f.x[:10]
        # Fewer spatial modes than genes. The regularized transform is still invertible.
        for alpha in a.ALPHAS:
            W = a.whitening(x, alpha)
            R = a.whitening(x, alpha, a.SEEDS[0])
            np.testing.assert_allclose(
                np.linalg.eigvalsh(W), np.linalg.eigvalsh(R), atol=1e-12
            )
            self.assertFalse(np.allclose(W, R))
            G = x.T @ x
            T = alpha * G / np.diag(G).mean() + (1 - alpha) * np.eye(22)
            np.testing.assert_allclose(W @ T @ W, np.eye(22), atol=1e-12)
        np.testing.assert_allclose(a.whitening(x, 0), np.eye(22))
        with self.assertRaises(ValueError):
            a.whitening(x, 1.0)

    def test_one_band_preserves_exact_ties_in_inputs(self):
        x = self.f.x.copy()
        x[[7, 12]] = x[0]
        m = a.inputs(self.f.xy, x, self.cache)
        y = m.modes.T @ a.ranks(self.f.y)
        for code in a.CODE:
            design = a.bands(m, a.Spec("all", code, 0.5))
            weights = a.regress([design], [y], [0.1, 1.0])
            pred = a.reconstruct(m, design, weights)
            self.assertEqual(pred.shape, (len(x), 2, 8))
            np.testing.assert_array_equal(pred[0], pred[7])
            np.testing.assert_array_equal(pred[0], pred[12])
            self.assertFalse(np.array_equal(pred[0], pred[1]))

    def test_same_total_scale_after_every_adjustment(self):
        m = a.inputs(self.f.xy, self.f.x, self.cache)
        for code in a.CODE:
            for alpha in [0.0, 0.85]:
                s = a.Spec("128_32_8_2", code, alpha)
                for _, v in a.bands(m, s):
                    self.assertAlmostEqual(
                        (v * v).sum() / v.shape[1] / len(m.modes), 1.0
                    )
        with self.assertRaises(ValueError):
            a.inputs(self.f.xy, self.f.x[:, :20], self.cache)

    def test_regression_is_equal_image_weight_ridge(self):
        rng = np.random.default_rng(937)
        sizes = [42, 63]
        data = [[(np.arange(n - 1), rng.normal(size=(n - 1, 5)))] for n in sizes]
        truth = [rng.normal(size=(n - 1, 8)) for n in sizes]
        penalties = [0.01, 1.0]
        estimated = a.regress(data, truth, penalties)[0]
        weights = np.hstack([np.repeat(1 / (2 * n), n - 1) for n in sizes])
        x = np.vstack([part[0][1] for part in data])
        y = np.vstack(truth)
        for j, p in enumerate(penalties):
            root = weights[:, None] ** 0.5
            expected = np.linalg.lstsq(
                np.vstack([x * root, np.eye(5) * np.sqrt(p)]),
                np.vstack([y * root, np.zeros((5, 8))]),
                rcond=None,
            )[0]
            np.testing.assert_allclose(
                estimated[:, 8 * j : 8 * j + 8], expected, atol=1e-12
            )

    def test_quadrants_are_transformed_separately(self):
        f = field("D1", "D", 74, 390)
        with patch.object(a, "inputs", wraps=a.inputs) as observed:
            scores = a.validate([f], self.cache, [a.Spec("32_4", "rank", 0.5)])
        self.assertEqual(scores.shape, (1, len(a.PENALTIES), 8))
        self.assertEqual(len(observed.call_args_list), 4)
        for call, g in zip(
            observed.call_args_list, a.base.inner_fields([f]), strict=True
        ):
            np.testing.assert_array_equal(call.args[0], g.xy)
            np.testing.assert_array_equal(call.args[1], g.x)

    def test_pick_one_penalty_per_configuration(self):
        grid = np.zeros((len(a.SPECS), len(a.PENALTIES), len(a.panel)))
        grid[0, 4] = 0.7
        grid[0, 1] = 0.8
        picks = a.choices(grid)
        self.assertEqual(picks["aligned"][0], (0, 1))
        for family, group in picks.items():
            self.assertEqual(len({i for i, j in group}), 5)
            self.assertTrue(all(a.SPECS[i].family == family for i, j in group))
        with self.assertRaises(ValueError):
            a.choices(grid[:, :-1])

    def test_held_outcome_changes_cannot_reach_any_new_forecast(self):
        source = [self.f, field("B1", "A+B", 163)]
        test = field("D1", "D", 79)

        def prior(train, queries):
            self.assertEqual([f.name for f in train], ["A1", "B1"])
            self.assertIsInstance(queries[0], a.old.Query)
            return {"original": [queries[0].x[:, :8]]}

        # Skip the separately tested, expensive previous experiment.
        with patch.object(a, "prior", side_effect=prior):
            first, picks, ref = a.forecast(source + [test], "D", self.cache)
            test.y[:] = np.nan
            second, again, out = a.forecast(source + [test], "D", self.cache)
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(picks, again)
        self.assertEqual(set(ref["D1"]), set(out["D1"]))
        for method, p in ref["D1"].items():
            np.testing.assert_array_equal(p, out["D1"][method])
            self.assertTrue(np.isfinite(p).all())

    def test_share_is_a_ratio_after_balancing_donors_and_markers(self):
        fields = pd.DataFrame(
            [
                ("A+B", "A1", "CD3", 0.2, 0.1),
                ("A+B", "B1", "CD3", 0.4, 0.3),
                ("D", "D1", "CD3", 0.5, 0.2),
                ("A+B", "A1", "CD4", 0.8, 0.6),
                ("A+B", "B1", "CD4", 0.8, 0.6),
                ("D", "D1", "CD4", 0.8, 0.6),
            ],
            columns=["held", "field", "marker", "rho", "smooth_term"],
        )
        fields["method"] = "original"
        fields["random_term"] = 0
        fields["detail_term"] = fields.rho - fields.smooth_term
        terms, per_marker = a.contributions(fields)
        self.assertAlmostEqual(per_marker.loc[("original", "CD3"), "smooth_share"], 0.5)
        self.assertAlmostEqual(
            per_marker.loc[("original", "CD4"), "smooth_share"], 0.75
        )
        self.assertAlmostEqual(terms.loc["original", "smooth_share"], 0.4 / 0.6)
        self.assertAlmostEqual(terms.loc["original", "detail_term"], 0.2)

    def test_rank_variance_partitions_explain_full_score(self):
        f = self.f
        pred = f.x[:, :8]
        rows, facts = a.diagnose(f, {"aligned": pred}, self.cache)
        q = a.geometry(f.xy, self.cache).modes
        low = q[:, : q.shape[1] // 32]
        r = a.ranks(pred)
        energy = (low.T @ r) ** 2
        share = energy.sum(axis=0) / (r * r).sum(axis=0)
        for j, (score, stat) in enumerate(zip(rows, facts, strict=True)):
            whole = spearmanr(pred[:, j], f.y[:, j]).statistic
            self.assertAlmostEqual(whole, score["rho"])
            combined = score["smooth"] * np.sqrt(share[j] * stat["energy"]) + score[
                "detail"
            ] * np.sqrt((1 - share[j]) * (1 - stat["energy"]))
            self.assertAlmostEqual(combined, whole)
            self.assertAlmostEqual(score["smooth_term"] + score["detail_term"], whole)
            self.assertAlmostEqual(
                score["smooth_term"],
                np.sqrt(share[j] * stat["energy"]) * score["smooth"],
            )
            self.assertEqual(stat["modes"], 4)


if __name__ == "__main__":
    unittest.main()
