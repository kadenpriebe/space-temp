import unittest

import numpy as np

from space_temp import calibration, sampling
from space_temp.transfer import ranks


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(114)
        xy = gen.uniform(size=(60, 2))
        x = gen.normal(size=(60, 6))
        self.prior = ranks(x[:, :4])
        self.y = self.prior + gen.normal(size=self.prior.shape)
        self.pool, self.test = sampling.splits(xy, 19)
        self.mats = sampling.design(sampling.features(xy, x), self.pool, self.test)[
            "profiles"
        ]

    def replay(self, values, policy):
        indices = []

        def observe(i):
            j = self.pool[i]
            self.assertNotIn(j, self.test)
            self.assertNotIn(j, indices)
            indices.append(j)
            return values[j]

        scores = {
            (k, model): v
            for k, model, v in calibration.augment(
                self.mats, self.prior, self.pool, self.test, observe, policy
            )
        }
        self.assertEqual(len(indices), 15)
        return indices, scores

    def test_unknown_values_cannot_change_any_action(self):
        for policy in calibration.POLICIES:
            idx, orig = self.replay(self.y, policy)
            masked = np.full_like(self.y, np.nan)
            masked[idx] = self.y[idx]
            new, check = self.replay(masked, policy)
            self.assertEqual(idx, new)
            for key in orig:
                np.testing.assert_array_equal(orig[key], check[key])

    def test_zero_correction_for_matching_ranks(self):
        _, pred = self.replay(2.5 * self.prior + 1.2, "residual")
        for k in sampling.BUDGETS:
            np.testing.assert_allclose(
                pred[k, "full_update"], self.prior[self.test], atol=1e-12
            )

    def test_paired_measured_only_predictions_match_initial_replay(self):
        for policy in ("random", "coverage", "adaptive", "spaced", "representative"):
            _, pred = self.replay(self.y, policy)
            for k, only in sampling.trajectory(
                self.mats, lambda i: self.y[self.pool[i]], policy
            ):
                np.testing.assert_allclose(pred[k, "measured_only"], only)
                np.testing.assert_allclose(
                    pred[k, "quarter_update"],
                    0.75 * self.prior[self.test] + 0.25 * pred[k, "full_update"],
                )
