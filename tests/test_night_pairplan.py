import unittest

import numpy as np
from scipy.spatial.distance import cdist

from space_temp import night_pairplan as p


def fixture():
    rng = np.random.default_rng(2028)
    maps = p.sampling.features(rng.normal(size=(70, 2)), rng.normal(size=(70, 22)))
    pool, test = np.arange(35), np.arange(35, 70)
    reference = rng.uniform(-0.5, 0.5, size=(70, 8))
    replay = p.base.build(maps, reference, pool, test)
    scheme = p.prepare(maps, pool, test, 113)
    return maps, pool, test, replay, scheme


class PairChoice(unittest.TestCase):
    def test_decisions_equal_full_covariance_update(self):
        maps, _, test, replay, choice = fixture()
        k = np.zeros((70, 70))
        for data, w, part in zip(
            maps, (0.22, 1.0, 1.0), (0.5, 0.25, 0.25), strict=True
        ):
            d = cdist(data, data, "sqeuclidean")
            k += part * np.exp(-d / (w * np.median(d[:35, :35])))
        np.testing.assert_allclose(replay.kernel[2], k[:35, :35])
        a, b = test[choice.a], test[choice.b]
        self.assertTrue((a != b).all())
        np.testing.assert_allclose(choice.diagonal, 2.5 - 2 * k[a, b])
        idx = np.arange(5)
        gap = replay.query[choice.a] - replay.query[choice.b]
        scores = p.utility(
            k[:35, :35], k[a, :35] - k[b, :35], choice.diagonal, gap, idx
        )

        def conditioned(ids):
            return k - k[:, ids] @ np.linalg.solve(
                k[np.ix_(ids, ids)] + np.eye(len(ids)) * 0.25, k[ids]
            )

        def variance(mat):
            return mat[a, a] + mat[b, b] - 2 * mat[a, b] + 0.5

        var = variance(conditioned(idx))
        sensitivity = (
            np.mean(np.exp(-(gap**2) / (p.SCALE**2 * var[:, None])), axis=1) / var
        )
        for j in range(5, 35):
            reduced = variance(conditioned(np.append(idx, j)))
            self.assertAlmostEqual(scores[j], sensitivity @ (var - reduced), places=10)

    def test_read_only_the_purchased_sites(self):
        _, _, _, replay, choice = fixture()
        labels = np.random.default_rng(42).random((35, 8))

        def run(policy, targets):
            calls = []

            def read(i):
                calls.append(i)
                return targets[i]

            predictions, sites = p.old.plan(replay, policy, read, 7, choice)
            self.assertEqual(len(set(sites)), 15)
            self.assertEqual(tuple(calls), sites)
            self.assertEqual(tuple(range(5)), sites[:5])
            return sites, predictions[-1][-1]

        self.assertEqual(run("fixed", labels)[0], run("fixed", -labels)[0])
        sites, forecast = run("feedback", labels)
        changed = labels.copy()
        changed[np.setdiff1d(np.arange(35), sites)] = np.nan
        rerun, check = run("feedback", changed)
        self.assertEqual(sites, rerun)
        np.testing.assert_array_equal(forecast, check)

    def test_reject_overlap(self):
        maps, pool, _, _, _ = fixture()
        with self.assertRaises(ValueError):
            p.prepare(maps, pool, pool, 77)
