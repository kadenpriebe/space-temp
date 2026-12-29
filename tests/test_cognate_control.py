import unittest

import numpy as np
from scipy.stats import spearmanr

from space_temp import cognate_control as cc


class CognateControls(unittest.TestCase):
    def setUp(self):
        self.xy = np.indices((10, 10)).reshape(2, -1).T
        self.rng = np.random.default_rng(77)
        self.counts = self.rng.poisson(3, size=(100, len(cc.genes)))
        self.other = self.rng.integers(2000, 6000, size=100)

    def test_multi_subunit_markers_and_common_panel(self):
        self.assertEqual(set(cc.DIRECT), set(cc.panel))
        self.assertEqual(
            set(np.array(cc.genes)[cc.masks("CD3")["only_own"]]), {"CD3D", "CD3E"}
        )
        for marker in cc.panel:
            m = cc.masks(marker)
            self.assertEqual(m["omit_all"].sum(), 13)
            np.testing.assert_array_equal(m["only_own"], ~m["omit_own"])
            self.assertFalse(np.any(m["only_own"] & m["omit_all"]))

    def test_no_hidden_rna_in_denominator_or_neighbor_features(self):
        def selected(raw, keep):
            total = raw.sum(axis=1) + self.other
            x = cc.scaled(raw, total, True)
            masked = cc.masked(cc.design(self.xy, x), keep)
            direct = cc.design(self.xy, x[:, keep])
            for model in cc.MODELS:
                np.testing.assert_allclose(masked[model], direct[model], atol=1e-13)
            return masked

        for arm in ("omit_own", "omit_all"):
            keep = cc.masks("CD3")[arm]
            changed = self.counts.copy()
            changed[:, ~keep] += self.rng.integers(
                0, 5000, size=(len(changed), (~keep).sum())
            )
            base, perturbed = selected(self.counts, keep), selected(changed, keep)
            for model in cc.MODELS:
                np.testing.assert_array_equal(base[model], perturbed[model])

    def test_held_out_target_flip_reverses_scores(self):
        y = self.rng.random((100, len(cc.panel)))
        total = self.counts.sum(axis=1) + self.other
        a = ("A+B", "A1", (self.xy, self.counts, total, y))

        def check(target):
            b = ("D", "D1", (self.xy, self.counts[::-1], total[::-1], target))
            return (
                cc.evaluate([a, b])
                .query("held_out=='D'")[["rho", "within_tile"]]
                .to_numpy()
            )

        np.testing.assert_allclose(check(y[::-1]), -check(-y[::-1]), atol=1e-12)

    def test_tile_score_ignores_between_tile_separation(self):
        block = np.repeat(np.arange(4), 8)
        pred = np.arange(32)
        y = pred.reshape(4, 8)[:, ::-1].ravel()
        self.assertAlmostEqual(cc.score(pred, y, None), spearmanr(pred, y).statistic)
        self.assertGreater(cc.score(pred, y, None), 0.8)
        self.assertAlmostEqual(cc.score(pred, y, block), -1.0)
