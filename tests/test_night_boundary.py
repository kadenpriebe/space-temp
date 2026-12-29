"""Validate target ranking, shared baselines and information available at selection."""

import unittest

import numpy as np

from space_temp import night_boundary as b


def experiment():
    rng = np.random.default_rng(55)
    loc = rng.normal(size=(50, 3))
    gene = rng.normal(size=(50, 5))
    reference = b.ranks(gene[:, :2])
    return b.base.build(
        b.sampling.features(loc, gene), reference, np.arange(25), np.arange(25, 50)
    )


class TestBoundary(unittest.TestCase):
    def test_explicit_conditional_variance_reduction(self):
        task = experiment()
        idx = [0, 1, 3, 8]
        k = task.kernel[2]
        c = task.cross[1]
        h = b.groups(task.query)
        den = b.sampling.NOISE

        def shrink(rows):
            cov = c[:, rows] @ np.linalg.solve(
                k[np.ix_(rows, rows)] + den * np.eye(len(rows)), c[:, rows].T
            )
            return np.trace(cov) - np.trace(h @ cov @ h.T) / task.query.shape[1]

        scores = b.variance(k, c, idx, task.query)
        for i in range(25):
            if i in idx:
                self.assertTrue(np.isneginf(scores[i]))
            else:
                self.assertAlmostEqual(
                    scores[i], shrink(idx + [i]) - shrink(idx), places=10
                )

    def test_uniform_shift_only_has_no_value_for_resolving_ties(self):
        task = experiment()
        k = task.kernel[2]
        cross = np.ones_like(task.cross[1]) * 0.01
        score = b.variance(k, cross, [0, 1, 2], task.query)
        np.testing.assert_allclose(score[3:], 0, atol=1e-11)
        self.assertTrue((b.variance(k, cross, [0, 1, 2])[3:] > 0).all())

    def test_exact_budget_and_common_prefix(self):
        task = experiment()
        y = np.random.default_rng(74).normal(size=(25, 2))
        first = None
        for policy in b.POLICIES:
            seen = []

            def read(i, seen=seen):
                self.assertNotIn(i, seen)
                seen.append(i)
                return y[i]

            pred, locations = b.plan(task, policy, read, 35)
            self.assertEqual(tuple(seen), locations)
            self.assertEqual(len(seen), 15)
            self.assertEqual(seen[:5], list(range(5)))
            if first is None:
                first = pred[0][3]
            np.testing.assert_allclose(first, pred[0][3])
            self.assertEqual(pred[-1][2], 15)

    def test_blind_policies_never_use_values_for_selection(self):
        task = experiment()
        y = np.random.default_rng(101).normal(size=(25, 2))
        for policy in ["coverage", "fixed", "target", "mixed", "random"]:
            _, a = b.plan(task, policy, lambda i: y[i], 65)
            _, z = b.plan(task, policy, lambda i: y[24 - i], 65)
            self.assertEqual(a, z)

    def test_shared_predictor_and_coverage(self):
        task = experiment()
        y = np.random.default_rng(101).normal(size=(25, 2))
        pred, ids = b.plan(task, "coverage", lambda i: y[i], 42)
        base = list(b.base.acquire(task, None, "coverage", lambda i: y[i], 42))
        for (policy, m, n, est), (count, name, old) in zip(pred, base, strict=True):
            self.assertEqual((policy, m, n), ("coverage", name, count))
            np.testing.assert_allclose(est, old)
        self.assertEqual(len(ids), 15)


if __name__ == "__main__":
    unittest.main()
