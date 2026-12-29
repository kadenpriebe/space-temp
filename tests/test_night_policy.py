import unittest

import numpy as np

from space_temp import calibration, sampling
from space_temp import night_policy as experiment
from space_temp.transfer import ranks


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(315)
        xy, x = rng.normal(size=(100, 2)), rng.normal(size=(100, 12))
        self.y = rng.normal(size=(100, 8))
        self.reference = ranks(self.y + rng.normal(size=(100, 8)))
        self.pool, self.test = sampling.splits(xy, 13001, True)
        maps = sampling.features(xy, x)
        self.mats = sampling.design(maps, self.pool, self.test)["profiles"]
        self.k, self.cross = experiment.kernels(
            maps, self.reference, self.pool, self.test
        )

    def run_policy(self, policy, y, budgets=(5, 6, 10, 15)):
        indices = []

        def observe(i):
            spot = self.pool[i]
            self.assertNotIn(spot, self.test)
            self.assertNotIn(spot, indices)
            indices.append(spot)
            return y[spot]

        result = {
            (n, model): pred
            for n, model, pred in experiment.predictions(
                self.k,
                self.cross,
                self.reference[self.pool],
                self.reference[self.test],
                observe,
                policy,
                budgets=budgets,
            )
        }
        self.assertEqual(len(indices), max(budgets))
        return result, indices

    def test_original_plan_and_updates(self):
        seen = []

        def observe(i):
            seen.append(self.pool[i])
            return self.y[self.pool[i]]

        orig = {
            (5 + n, m): out
            for n, m, out in calibration.augment(
                self.mats, self.reference, self.pool, self.test, observe, "coverage"
            )
        }
        paired, idx = self.run_policy("coverage", self.y)
        self.assertEqual(seen, idx)
        for n in (5, 6, 10, 15):
            np.testing.assert_allclose(
                orig[n, "quarter_update"], paired[n, "profiles"], atol=1e-13
            )

    def test_only_acquired_sites_can_matter(self):
        for policy in experiment.POLICIES:
            scores, idx = self.run_policy(policy, self.y)
            redacted = np.full_like(self.y, np.nan)
            redacted[idx] = self.y[idx]
            fresh, again = self.run_policy(policy, redacted)
            self.assertEqual(idx, again)
            for key in scores:
                self.assertTrue(np.isfinite(scores[key]).all())
                np.testing.assert_array_equal(scores[key], fresh[key])

    def test_equal_and_coverage_plans_ignore_readings(self):
        for policy in ("coverage", "equal"):
            _, idx = self.run_policy(policy, self.y)
            _, other = self.run_policy(policy, self.y[::-1])
            self.assertEqual(idx, other)

    def test_recursive_variance_matches_direct(self):
        updated = self.k.copy()
        idx = np.array([1, 6, 19, 42, 60])
        for i in idx:
            experiment.update_variance(updated, i)
        for start, end in zip(self.k, updated, strict=True):
            col = start[:, idx]
            gram = col[idx] + sampling.NOISE * np.eye(len(idx))
            np.testing.assert_allclose(
                end, start - col @ np.linalg.solve(gram, col.T), atol=1e-12
            )

    def test_no_update_for_matching_ranks(self):
        pred, _ = self.run_policy("feedback", self.reference)
        for v in pred.values():
            np.testing.assert_array_equal(v, self.reference[self.test])

    def test_change_after_measurement_only(self):
        _, idx = self.run_policy("feedback", self.y)
        altered = self.y.copy()
        altered[idx[6:]] = altered[idx[:9]]
        pred, other = self.run_policy("feedback", altered)
        orig, _ = self.run_policy("feedback", self.y)
        self.assertEqual(idx[:7], other[:7])
        np.testing.assert_array_equal(pred[6, "mixture"], orig[6, "mixture"])


if __name__ == "__main__":
    unittest.main()
