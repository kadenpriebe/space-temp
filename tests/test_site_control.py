import unittest

import numpy as np

from space_temp import calibration, sampling, site_control
from space_temp.transfer import ranks


class SiteControlTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(911)
        xy, x = rng.normal(size=(64, 2)), rng.normal(size=(64, 5))
        self.pool, self.test = sampling.splits(xy, 17)
        self.design = sampling.design(sampling.features(xy, x), self.pool, self.test)[
            "profiles"
        ]
        self.prior = ranks(x[:, :3])
        self.y = rng.normal(size=(64, 3))
        self.idx = site_control.select(self.design)
        self.sites = self.pool[self.idx]

    def predict(self, order):
        return dict(
            site_control.predictions(
                self.design,
                self.idx,
                self.y[self.sites],
                self.prior[self.sites],
                self.prior[self.test],
                [order],
            )
        )

    def test_plan_and_scores_match_the_existing_replay(self):
        seen = []

        def observe(i):
            seen.append(i)
            return self.y[self.pool[i]]

        scores = {
            (n, rule): pred
            for n, rule, pred in calibration.augment(
                self.design, self.prior, self.pool, self.test, observe, "coverage"
            )
        }
        np.testing.assert_array_equal(seen, self.idx)
        self.assertEqual(len(set(self.sites)), 15)
        self.assertTrue(set(self.sites).isdisjoint(self.test))
        pred = self.predict(np.arange(15))
        np.testing.assert_array_equal(pred["no_sites"], self.prior[self.test])
        for arm in ("paired", "shuffle_panels", "shuffle_residuals"):
            np.testing.assert_allclose(
                pred[arm], scores[10, "quarter_update"], atol=1e-12
            )

    def test_same_permutation_moves_the_whole_panel(self):
        order = np.arange(14, -1, -1)
        pred = self.predict(order)
        self.y[self.sites] = self.y[self.sites[order]]
        np.testing.assert_allclose(
            pred["shuffle_panels"], self.predict(np.arange(15))["paired"]
        )

    def test_zero_errors_stay_zero_under_residual_shuffle(self):
        self.y = 1.6 * self.prior + 10
        pred = self.predict(np.arange(14, -1, -1))
        np.testing.assert_allclose(pred["shuffle_residuals"], pred["no_sites"])
        self.assertFalse(np.allclose(pred["shuffle_panels"], pred["no_sites"]))


if __name__ == "__main__":
    unittest.main()
