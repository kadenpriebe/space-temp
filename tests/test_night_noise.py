import contextlib
import io
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from space_temp import night_breadth as breadth
from space_temp import night_noise as noise
from space_temp.night_rna import Section
from space_temp.transfer import panel


class NoiseTests(unittest.TestCase):
    def sample(self, scheme):
        x = np.tile([2, 6, 3, 5], (50000, 1))
        cap = np.full(len(x), 4)
        with patch.object(noise, "WIDTHS", (2, 4)):
            small, wide, target = noise.pair(
                x, cap, 16, scheme, np.random.default_rng(117)
            )
        return x, small, wide, target

    def test_paired_poisson_totals_match_and_marginals_are_poisson(self):
        x, small, wide, target = self.sample("poisson")
        np.testing.assert_array_equal(small.sum(axis=1), wide.sum(axis=1))
        self.assertTrue(np.all(small >= wide[:, :2]))
        for counts in (small, wide):
            profile = x[0, : counts.shape[1]]
            expected = target[0] * profile / profile.sum()
            np.testing.assert_allclose(counts.mean(axis=0), expected, atol=0.035)
            np.testing.assert_allclose(np.cov(counts.T), np.diag(expected), atol=0.075)

    def test_paired_binomial_does_not_exceed_source_counts(self):
        x, small, wide, target = self.sample("binomial")
        self.assertTrue(np.all(small >= wide[:, :2]))
        for counts in (small, wide):
            original = x[:, : counts.shape[1]]
            self.assertTrue(np.all(counts <= original))
            var, mse, excess = noise.diagnostics(original, counts, target, "binomial")
            self.assertAlmostEqual(var, mse, delta=0.07)
            self.assertAlmostEqual(counts.sum(axis=1).mean(), target[0], delta=0.04)
            self.assertEqual(excess, 0)

    def test_fixed_total_changes_only_the_composition(self):
        x, small, wide, target = self.sample("fixed_total")
        for counts in (small, wide):
            np.testing.assert_array_equal(counts.sum(axis=1), target)
            profile = x[0, : counts.shape[1]]
            np.testing.assert_allclose(
                counts.mean(axis=0), target[0] * profile / profile.sum(), atol=0.035
            )

    def test_alternate_cap_uses_only_small_panel_availability(self):
        x, _, _, target = self.sample("poisson_alt_cap")
        np.testing.assert_array_equal(x[:, :2].sum(axis=1), target)

    def test_zero_counts_and_invalid_targets(self):
        rng = np.random.default_rng(42)
        x = np.zeros((5, 128), dtype=int)
        for scheme in noise.SCHEMES:
            a, b, t = noise.pair(x, np.zeros(len(x), dtype=int), 32, scheme, rng)
            self.assertTrue((a.sum() + b.sum() + t.sum()) == 0)
        with self.assertRaises(ValueError):
            noise.allocate(x, np.ones(len(x), dtype=int), rng)
        with self.assertRaises(ValueError):
            noise.pair(x, np.ones(len(x), dtype=int), 32, "poisson", rng)

    def test_query_outcomes_cannot_change_sampling_or_fitting(self):
        rng = np.random.default_rng(223)
        xy = np.indices((8, 8)).reshape(2, -1).T
        fields = [
            Section(
                name,
                name[0],
                xy,
                csr_matrix(rng.poisson(3, (64, 70))),
                rng.random((64, len(panel))),
            )
            for name in ("A1", "A2", "D1")
        ]
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(noise, "WIDTHS", (22, 36)),
            patch.object(breadth, "WIDTHS", (8, 22, 36)),
            patch.object(noise, "DRAWS", 1),
            patch.object(noise, "BUDGETS", (32,)),
        ):
            results = noise.run(fields)
            other = noise.run(fields[:-1] + [replace(fields[-1], y=-fields[-1].y)])
        for name in ("noise", "donors"):
            a = results[name].xs("D", level="held_out")
            b = other[name].xs("D", level="held_out")
            if name == "noise":
                pd.testing.assert_frame_equal(a, b)
            else:
                for metric in ("retained", "expected", "nonzero"):
                    np.testing.assert_allclose(a[metric], b[metric])
                for metric in ("median", "mean"):
                    np.testing.assert_allclose(a[metric], -b[metric], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
