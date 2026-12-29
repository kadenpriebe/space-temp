"""Validate targeted variance reduction, prefix budgets and donor balancing."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_budget as b


def inputs():
    rng = np.random.default_rng(3321)
    xy = rng.normal(size=(64, 2))
    features = b.sampling.features(xy, rng.normal(size=(64, 8)))
    pool, test = np.arange(32), np.arange(32, 64)
    return features, pool, test, rng.normal(size=(64, 5)), rng.normal(size=(64, 5))


class BudgetTests(unittest.TestCase):
    def test_greedy_reduction_against_full_rebuild(self):
        features, pool, test, *_ = inputs()
        _, k, c = b.sampling.design(features, pool, test)["profiles"]
        for target in [None, c]:
            indices = b.path(k, target, 20)
            self.assertEqual(len(set(indices)), 20)
            np.testing.assert_array_equal(indices[:5], np.arange(5))
            for n in range(5, len(indices)):
                measured = indices[:n]
                coeff = np.linalg.solve(
                    k[np.ix_(measured, measured)] + 0.25 * np.eye(n), k[measured]
                )
                posterior = k - k[:, measured] @ coeff
                query = k if target is None else target
                remaining = query - query[:, measured] @ coeff
                score = (remaining**2).sum(axis=0) / (0.25 + posterior.diagonal())
                score[measured] = -np.inf
                self.assertEqual(indices[n], score.argmax())

    def test_measurement_order_and_hidden_site_guard(self):
        features, pool, test, reference, y = inputs()
        calls = []

        def read(i):
            calls.append(i)
            return y[i]

        vals = b.replay(
            "tonsil", features, reference, pool, test, read, 1.0, (5, 15, 30)
        )
        self.assertEqual(len(vals), 7)
        self.assertEqual(len(calls), 7)
        np.testing.assert_array_equal(calls[-1], test)
        for group in [calls[:3], calls[3:6]]:
            self.assertEqual([len(q) for q in group], [5, 10, 15])
            self.assertTrue(set(np.concatenate(group)) <= set(pool))
            self.assertEqual(len(set(np.concatenate(group))), 30)
        other = []
        b.replay(
            "tonsil",
            features,
            reference,
            pool,
            test,
            lambda ids: other.append(ids) or -y[ids],
            1.0,
            (5, 15, 30),
        )
        for a, c in zip(calls, other, strict=True):
            np.testing.assert_array_equal(a, c)
        with self.assertRaises(ValueError):
            b.replay("tonsil", features, reference, pool, pool, read, 1.0, (5, 15))

    def test_original_assay_matches_half_correction(self):
        features, pool, test, reference, y = inputs()
        _, k, c = b.sampling.design(features, pool, test)["profiles"]
        ids = np.arange(15)
        actual = b.predict("sprox", k, c, ids, y[ids], reference[pool], reference[test])
        other = dict(
            b.night_bridge.update(k, c, ids, y[ids], reference[pool], reference[test])
        )
        np.testing.assert_allclose(actual, (other["full"] + reference[test]) / 2)

    def test_external_plan_and_tied_ranks_match_original_interpolation(self):
        features, pool, test, reference, y = inputs()
        _, k, c = b.sampling.design(features, pool, test)["profiles"]
        ids = b.path(k, total=15)
        frozen = b.night_bridge.plans(k, (5, 15))["coverage"]
        np.testing.assert_array_equal(ids, frozen)
        try_y = np.round(y[ids])
        actual = b.predict("tonsil", k, c, ids, try_y, reference[pool], reference[test])
        measured = dict(
            b.night_bridge.update(k, c, frozen, try_y, reference[pool], reference[test])
        )["measured"]
        expected = b.night_blend.mix(reference[test], measured, np.zeros(5), 0.5, 15)[
            "half"
        ][0]
        np.testing.assert_array_equal(actual, expected)

    def test_two_sections_do_not_outvote_one_donor(self):
        rows = []
        for section, donor in [("a", 1), ("b", 1), ("d", 2)]:
            for policy, n, s in [
                ("reference", 0, 0.5),
                ("general", 15, 0.51),
                ("general", 30, 0.52),
                ("targeted", 15, 0.53 if donor == 1 else 0.514),
            ]:
                rows.append(
                    ["sprox", section, donor, "fresh", "region", 0, policy, n, s, 2.0]
                )
        table = pd.DataFrame(
            rows,
            columns=[
                "study",
                "section",
                "donor",
                "phase",
                "mask",
                "repeat",
                "policy",
                "sites",
                "rho",
                "mean_distance",
            ],
        )
        result = b.summarize(table)["comparisons"].iloc[0]
        self.assertAlmostEqual(result.gain_15_vs_30, 0.002)
        self.assertFalse(result.passed)


if __name__ == "__main__":
    unittest.main()
