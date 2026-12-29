import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_split as audit


class PairCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(24)
        self.tables = self.rng.poisson(1.5, (17, 32, 32))
        self.ids = [4, 7, 2, 25, 29, 30, 31, 0]
        self.pairs = audit.compress(self.tables, self.ids)

    def test_grouping_preserves_every_endpoint_and_denominator(self):
        expected = audit.probes.abundance(self.tables, self.ids)
        np.testing.assert_array_equal(
            self.pairs.sum(axis=(1, 2)), self.tables.sum(axis=(1, 2))
        )
        total, first, second = audit.fractions(self.pairs)
        np.testing.assert_array_equal(total, expected)
        np.testing.assert_allclose(first + second, total)
        np.testing.assert_array_equal(
            self.pairs[:, :8, :8], self.tables[:, self.ids, :][:, :, self.ids]
        )
        with self.assertRaises(ValueError):
            audit.compress(self.tables, self.ids[:-1] + self.ids[:1])

    def test_self_pair_contributes_twice(self):
        table = np.zeros((1, 9, 9), dtype=int)
        table[0, 3, 3] = 4
        table[0, 8, 3] = 1
        total, first, second = audit.fractions(table)
        self.assertEqual(total[0, 3], 9 / 5)
        self.assertEqual(first[0, 3], 4 / 5)
        self.assertEqual(second[0, 3], 1)

    def test_split_conserves_every_directed_count(self):
        first, second = audit.split(self.pairs, self.rng)
        np.testing.assert_array_equal(first + second, self.pairs)
        self.assertTrue((first >= 0).all() and (second >= 0).all())
        with self.assertRaises(ValueError):
            audit.split(np.zeros_like(self.pairs), self.rng)

    def test_constant_composition_preserves_each_spots_draw_size(self):
        probability = np.zeros((9, 9))
        probability[1, 4] = 1.0
        half, _ = audit.split(self.pairs, self.rng)
        generated = audit.constant(half, probability, self.rng)
        np.testing.assert_array_equal(generated[:, 1, 4], half.sum(axis=(1, 2)))
        np.testing.assert_array_equal(generated.sum(axis=(1, 2)), half.sum(axis=(1, 2)))

    def test_deterministic_count_and_role_controls(self):
        prob = self.pairs.sum(axis=0) / self.pairs.sum()
        a = audit.maps(self.pairs, prob, np.random.default_rng(524))
        b = audit.maps(self.pairs, prob, np.random.default_rng(524))
        self.assertEqual(a.shape, (17, 8, 8))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a[:, :, 0], a[:, :, 1]))
        for j in range(8):
            np.testing.assert_allclose(a[:, :, j].mean(axis=0), 0, atol=1e-14)


class LocalAgreement(unittest.TestCase):
    def test_swaps_respect_depth_tiles_ties_and_singletons(self):
        block = np.array([0] * 4 + [1] * 5 + [2] + [3] * 3)
        depth = np.array([2, 1, 9, 3, 1, 3, 4, 8, 2, 100, 9, 9, 9])
        idx = audit.swap(block, depth)
        np.testing.assert_array_equal(np.sort(idx), np.arange(len(block)))
        np.testing.assert_array_equal(block[idx], block)
        np.testing.assert_array_equal(idx, [1, 0, 3, 2, 8, 7, 5, 6, 4, 9, 12, 10, 11])

    def test_identical_scale_transforms_for_every_column(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(240, 8, 8))
        basis = np.linalg.qr(rng.normal(size=(240, 13)))[0]
        tile = np.arange(240) % 4
        z = audit.spatial(x, basis, tile)
        np.testing.assert_allclose(z["broad"] + z["detail"], x, atol=1e-14)
        np.testing.assert_allclose(
            basis.T @ z["detail"].reshape(240, -1), 0, atol=1e-13
        )
        for k in range(4):
            np.testing.assert_allclose(z["tile"][tile == k].mean(axis=0), 0, atol=1e-14)

    def test_partial_correlations_match_direct_least_squares(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(180, 32))
        x[:, 9] = x[:, 8]
        values = rng.normal(size=(180, 8, 8)) + x[:, :8, None]
        adj = audit.designs(x)
        result = audit.residuals(values, adj["joint"])
        for j in range(8):
            design = np.column_stack([np.ones(len(x)), x[:, [j, 8, 9]]])
            target = values[:, j, :]
            exact = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
            np.testing.assert_allclose(
                result[:, j, :] - result[:, j, :].mean(0), exact, atol=1e-12
            )
        np.testing.assert_array_equal(audit.residuals(values, adj["none"]), values)
        full = audit.residuals(values, adj["rna"])
        for j in range(8):
            mat = np.column_stack([x[:, j], x[:, 8:]])
            np.testing.assert_allclose(
                (mat - mat.mean(0)).T @ full[:, j, :], 0, atol=1e-11
            )

    def test_independent_correlations_for_swapped_and_opposite_ends(self):
        rng = np.random.default_rng(857)
        values = rng.normal(size=(221, 8, 8))
        index = rng.permutation(len(values))
        scores = audit.metrics(values, index)
        for j, z in enumerate(values.transpose(1, 0, 2)):
            r = np.corrcoef(z.T)
            swapped = np.corrcoef(z[:, 0], z[index, 1])[0, 1]
            expected = [r[0, 1], swapped, r[2, 3], (r[4, 5] + r[6, 7]) / 2]
            np.testing.assert_allclose(scores[j], expected)


class Benchmark(unittest.TestCase):
    def test_reject_changed_original_before_computing_diagnostics(self):
        x = np.arange(8 * 80).reshape(80, 8)
        fields = [
            audit.base.Field(name, donor, x[:, :2], x, x)
            for name, donor in [("A1", "A+B"), ("D1", "D")]
        ]
        references = pd.DataFrame(
            [
                [f.donor, f.name, "original", audit.models.fingerprint(x)]
                for f in fields
            ],
            columns=["held", "field", "model", "sha256"],
        )

        def fake(training, queries):
            self.assertEqual(len(training), 1)
            self.assertNotEqual(training[0].name, queries[0].name)
            self.assertFalse(hasattr(queries[0], "y"))
            return [x]

        with patch.object(audit.models, "original", side_effect=fake):
            valid = audit.original(fields, references)
            self.assertEqual(set(valid), {"A1", "D1"})
            references.loc[0, "sha256"] = "wrong"
            with self.assertRaises(ValueError):
                audit.original(fields, references)

    def test_donors_weighted_equally_and_thresholds_apply_by_donor(self):
        rows = []
        for donor, section, x in [
            ("A+B", "A1", 0.45),
            ("A+B", "B1", 0.15),
            ("D", "D1", 0.1),
        ]:
            for marker in audit.panel:
                rows.append(
                    [donor, section, marker, "detail", "joint", 0, x, 0.03, 0.0, 0.08]
                )
        df = pd.DataFrame(
            rows,
            columns=[
                "held",
                "field",
                "marker",
                "scale",
                "adjustment",
                "draw",
                *audit.METRICS,
            ],
        )
        out = audit.summarize(df)
        self.assertAlmostEqual(out["summary"].iloc[0].matched, 0.2)
        self.assertTrue(out["decisions"].passed_opposite.all())
        for col, value in (
            ("nearby", 0.051),
            ("constant", -0.05),
            ("matched", 0.099),
            ("opposite", 0.04),
        ):
            modified = df.copy()
            modified.loc[modified.held == "D", col] = value
            result = audit.summarize(modified)["decisions"].set_index("held")
            self.assertFalse(result.loc["D", "passed_opposite"])
            self.assertEqual(result.loc["D", "passed"], col == "opposite")
            self.assertTrue(result.loc["A+B", "passed_opposite"])
