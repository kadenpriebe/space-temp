"""Offline checks for spatial marker search, with synthetic data only."""

import unittest

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from space_temp.sweep_transfer import (
    Field,
    choose,
    correlation,
    features,
    field_weights,
    fractions,
    mask_pairs,
    neighbors,
    select_grid,
    split_scores,
)
from space_temp.transfer import ranks


def field(lab, donor, seed):
    rng = np.random.default_rng(seed)
    xy = rng.normal(size=(46, 2))
    x = rng.uniform(size=(46, 7))
    return Field(
        lab,
        donor,
        str(seed),
        xy,
        [np.delete(x, j, axis=1) for j in range(7)],
        [ranks(v) for v in x.T],
    )


class TestTransferSweep(unittest.TestCase):
    def test_proxy_mask_before_share_transform(self):
        left, right = np.indices((7, 7)).reshape(2, -1)
        inc = (np.eye(7)[left] + np.eye(7)[right]).T
        rng = np.random.default_rng(55)
        counts = rng.poisson(5, size=(49, 44))
        original, y = mask_pairs(counts, inc, 2)
        counts[inc[2] > 0] = np.arange(44)
        modified, new_y = mask_pairs(counts, inc, 2)
        np.testing.assert_array_equal(original, modified)
        np.testing.assert_allclose(
            fractions(original), fractions(modified * np.arange(1, 45)[:, None])
        )
        np.testing.assert_equal(fractions(np.zeros((2, 6))), np.zeros((2, 6)))
        self.assertGreater(np.linalg.norm(y - new_y), 1)

    def test_weights_balance_donors_and_labs(self):
        fields = [
            field("Tay", "AB", 1),
            field("Tay", "AB", 2),
            field("Tay", "D", 3),
            field("Coskun", "E", 4),
        ]
        np.testing.assert_allclose(field_weights(fields), [0.125, 0.125, 0.25, 0.5])
        with self.assertRaises(ValueError):
            select_grid(fields + [field("SpatialGlue", "unknown", 8)], False)

    def test_features_leave_center_out_of_neighbor_summary(self):
        a = field("Tay", "AB", 5)
        idx = neighbors(a.xy)
        self.assertFalse((idx == np.arange(len(a.xy))[:, None]).any())
        designs = features(a.inputs[0], idx, "rank")
        np.testing.assert_allclose(
            designs["near"][:, 6:], designs["local"][idx[:, :6]].mean(1)
        )
        for d in designs.values():
            self.assertTrue(np.isfinite(d).all())

    def test_rank_metric_with_ties_and_reversed_target(self):
        a = np.array([1, 3, 3, 9, 4])
        y = np.array([5, 5, 6, 7, 7])
        score = correlation(np.column_stack([a, -a]), ranks(y))
        truth = spearmanr(a, y).statistic
        np.testing.assert_allclose(score, [truth, -truth])

    def test_heldout_targets_change_only_scoring(self):
        grid = pd.DataFrame(
            [
                ["local", "rank", 0.005, 0.3],
                ["wide", "gaussian", 0.005, 0.1],
                ["near", "gaussian", 0.5, 0.2],
            ],
            columns=["context", "transform", "penalty", "source_mean"],
        )
        self.assertEqual(choose(grid)["spatial"].context, "near")
        sources = [field("Tay", "A", 1), field("Coskun", "E", 4)]
        held = field("SpatialGlue", "unknown", 7)
        before = split_scores(sources, [held], grid, False)
        held.targets = [-v for v in held.targets]
        after = split_scores(sources, [held], grid, False)
        self.assertEqual(len(before), 49)
        np.testing.assert_allclose(before.rho, -after.rho, atol=1e-12)
