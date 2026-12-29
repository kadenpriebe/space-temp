import unittest

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

from space_temp import external, sampling
from space_temp import night_blend as blend
from space_temp import night_bridge as bridge
from space_temp.transfer import ranks


class BlendTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(243)
        self.xy = rng.normal(size=(180, 2))
        self.x = rng.normal(size=(180, 22))
        self.y = rng.normal(size=(180, 7))
        self.ref = ranks(self.x[:, :7] + rng.normal(size=(180, 7)))
        self.seed = blend.SEEDS["fresh"]
        self.pool, self.test = sampling.splits(self.xy, self.seed, region=True)
        self.design = sampling.design(
            sampling.features(self.xy, self.x), self.pool, self.test
        )["profiles"]

    def predict(self, read, budgets=bridge.BUDGETS):
        return blend.forecasts(
            self.design, self.ref, self.pool, self.test, read, self.seed, budgets
        )

    def test_partitions_cover_only_purchased_indices(self):
        for n in bridge.BUDGETS:
            held = []
            for train, val in blend.partitions(n, self.seed):
                self.assertFalse(set(train) & set(val))
                self.assertEqual(sorted([*train, *val]), list(range(n)))
                self.assertGreaterEqual(len(val), 2)
                held.extend(val)
            np.testing.assert_array_equal(np.bincount(held), np.full(n, 5))

    def test_training_fold_never_uses_validation_labels(self):
        train, val = next(blend.partitions(15, self.seed))
        k = self.design[1][:15, :15]
        with self.assertRaises(ValueError):
            blend.inner_predict(k, train, val, self.y[:15])
        with self.assertRaises(ValueError):
            blend.inner_predict(k, val, val, self.y[val])
        changed = self.y.copy()
        changed[val] = np.nan
        pred = blend.inner_predict(k, train, val, changed[train])
        manual = sampling.predict(k, k[val], {i: self.y[i] for i in train})
        np.testing.assert_allclose(pred, manual, atol=1e-13)

    def test_shrinkage_solution_matches_independent_minimization(self):
        n = 15
        ref, y = self.ref[:n], self.y[:n]
        k = self.design[1][:n, :n]
        weights, pooled = blend.weights(k, ref, y, self.seed)

        def z(a):
            r = rankdata(a, axis=0)
            return (r - r.mean(axis=0)) / r.std(axis=0)

        blocks = []
        for train, val in blend.partitions(n, self.seed):
            local = sampling.predict(k, k[val], {i: y[i] for i in train})
            blocks.append((z(ref[val]), z(local), z(y[val])))

        def loss(w, j):
            errors = (
                sum((((1 - w) * b + w * a - c) ** 2).sum(axis=0) for a, b, c in blocks)
                / 5
            )
            return (errors.mean() if j is None else errors[j]) + 8 * (w - 0.5) ** 2

        for j, actual in enumerate([*weights, pooled]):
            expected = minimize_scalar(
                loss,
                args=(j if j < len(weights) else None,),
                bounds=(0, 1),
                method="bounded",
            ).x
            self.assertAlmostEqual(expected, actual, delta=1e-5)

    def test_full_budget_cannot_change_prior_predictions(self):
        seen = []

        def read(idx):
            self.assertTrue(set(idx).isdisjoint(set(self.test) | set(seen)))
            seen.extend(idx)
            return self.y[idx]

        out, params = self.predict(read)
        self.assertEqual(len(seen), 120)
        only = self.y.copy()
        only[seen[15:]] = np.nan
        only[self.test] = np.nan
        early, first = self.predict(only.__getitem__, (5, 15))
        for key, values in early.items():
            np.testing.assert_array_equal(values, out[key])
        for n in first:
            np.testing.assert_array_equal(first[n][0], params[n][0])
            self.assertEqual(first[n][1], params[n][1])

    def test_reference_and_sites_only_match_original_replay(self):
        estimates, _ = self.predict(self.y.__getitem__, (5, 15))
        previous = bridge.forecasts(
            self.design,
            self.ref,
            self.pool,
            self.test,
            self.y.__getitem__,
            self.seed,
            (5, 15),
        )
        for (policy, n, name), pred in previous.items():
            if policy in ("coverage", "none") and name != "shuffled":
                np.testing.assert_array_equal(pred, estimates[n, name])
        np.testing.assert_array_equal(estimates[15, "budget"], estimates[15, "half"])
        self.assertEqual(len(estimates[15, "misassigned"]), 6)

    def test_constant_maps_and_bounds(self):
        n = 15
        constant = np.ones((n, 7))
        np.testing.assert_array_equal(blend.standard(constant), np.zeros_like(constant))
        marker, shared = blend.weights(np.eye(n), constant, constant, 7)
        np.testing.assert_allclose(marker, 0.5)
        self.assertEqual(shared, 0.5)
        np.testing.assert_array_equal(
            blend.shrink(np.array([-100, 100]), np.ones(2), n), [0, 1]
        )
        with self.assertRaises(ValueError):
            blend.weights(np.eye(n + 1), constant, constant, 7)

    def test_fresh_masks_and_rule_are_both_required(self):
        result, params = blend.section_replay(
            self.xy, self.x, self.ref, self.y.__getitem__, "region", self.seed, 1
        )
        self.assertEqual(set(params.columns), {"sites", "pooled", *external.markers})
        combined = pd.concat(
            [
                result.assign(section=s, tissue="tonsil", mask=m, phase=p)
                for s in ("A1_TNSL", "D1_TNSL")
                for m in bridge.MASKS
                for p in blend.SEEDS
            ]
        )
        sect = blend.summarize(combined)["sections"]
        sect["rho"] = 0.45
        model = (sect.sites == 15) & (sect.model == "calibrated")
        sect.loc[model, "rho"] = 0.48
        self.assertEqual(blend.decisions(sect), (True, True))
        sect.loc[(sect.phase == "fresh") & (sect.model == "pooled"), "rho"] = 0.5
        self.assertEqual(blend.decisions(sect), (True, False))
        sect.loc[
            model & (sect["mask"] == "region") & (sect.phase == "fresh"), "rho"
        ] = 0.465
        self.assertEqual(blend.decisions(sect), (False, False))
        with self.assertRaises(ValueError):
            blend.decisions(sect[sect.phase == "fresh"])


if __name__ == "__main__":
    unittest.main()
