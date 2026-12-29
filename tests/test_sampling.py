"""No hidden assay values may affect acquisition or reconstruction."""

import unittest

import numpy as np
import pandas as pd

from space_temp import sampling as s


class SamplingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.xy = rng.normal(size=(80, 2))
        self.x = rng.normal(size=(80, 4))
        self.y = rng.normal(size=(80, 3))
        self.pool, self.scoring = s.splits(self.xy, 8)
        self.inputs = s.design(s.features(self.xy, self.x), self.pool, self.scoring)

    def run_path(self, y, policy):
        calls = []

        def acquire(i):
            j = self.pool[i]
            self.assertNotIn(j, self.scoring)
            self.assertNotIn(j, calls)
            calls.append(j)
            return y[j]

        preds = []
        for k, pred in s.trajectory(self.inputs["mixed"], acquire, policy):
            self.assertEqual(s.START + k, len(calls))
            preds.append(pred)
        self.assertEqual(15, len(calls))
        return calls, np.stack(preds)

    def test_only_queried_values_influence_predictions(self):
        for policy in s.POLICIES:
            calls, pred = self.run_path(self.y, policy)
            masked = np.full_like(self.y, np.nan)
            masked[calls] = self.y[calls]
            calls2, pred2 = self.run_path(masked, policy)
            self.assertEqual(calls, calls2)
            np.testing.assert_array_equal(pred, pred2)
            self.assertTrue(np.isfinite(pred).all())

    def test_shared_start_and_scoring_mask(self):
        for region in (True, False):
            pool, score = s.splits(self.xy, 8, region=region)
            self.assertEqual(len(score), 20)
            self.assertFalse(set(pool) & set(score))
        runs = [self.run_path(self.y, policy) for policy in s.POLICIES]
        for calls, preds in runs:
            self.assertEqual(calls[:5], runs[0][0][:5])
            np.testing.assert_array_equal(preds[0], runs[0][1][0])

    def test_ranks_and_constants(self):
        v = np.array([[1.0, 1.0], [3.0, 1.0], [4.0, 1.0]])
        np.testing.assert_allclose(s.rho(v, -v), [-1.0, 0.0])

    def test_spatial_control_has_no_molecular_input(self):
        xy = s.design(s.features(self.xy, self.x[::-1]), self.pool, self.scoring)["xy"]
        for orig, new in zip(self.inputs["xy"], xy, strict=True):
            np.testing.assert_array_equal(orig, new)

    def test_selection_cannot_see_held_donor(self):
        rows = []
        for donor in ("D0", "D1"):
            for i, p in enumerate(s.POLICIES):
                rows.append(["task", "region", "mixed", p, 10, donor, 0.1 * i])
        scores = pd.DataFrame(
            rows, columns=["task", "mask", "prior", "policy", "extra", "donor", "rho"]
        )
        before = s.crossfit(scores)
        scores.loc[scores.donor == "D0", "rho"] *= -1
        after = s.crossfit(scores)
        self.assertEqual(
            list(before[before.donor == "D0"].policy),
            list(after[after.donor == "D0"].policy),
        )
        self.assertNotEqual(
            list(before[before.donor == "D1"].policy),
            list(after[after.donor == "D1"].policy),
        )
