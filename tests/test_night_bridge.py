import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from space_temp import calibration, external, sampling
from space_temp import night_bridge as bridge
from space_temp.transfer import ranks


class SiteAccessTests(unittest.TestCase):
    def test_authorized_subset_and_alignment(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            h5py.File(Path(folder) / "mock.h5ad", "w") as h,
        ):
            xy = np.arange(16).reshape(8, 2)
            ids = pd.Index([f"id{i}" for i in range(8)])
            h["obs/_index"] = np.array(ids[::-1], dtype="S")
            h["var/_index"] = np.array([*external.names[::-1], "extra"], dtype="S")
            h["obsm/spatial"] = xy[::-1]
            # Only two purchased rows and seven relevant markers are finite.
            values = np.full((8, 8), np.nan)
            idx = np.array([5, 2])
            values[idx, :7] = np.arange(14).reshape(2, 7)
            h["X"] = values[::-1]
            read = bridge.panel_reader(h, ids, xy)
            np.testing.assert_array_equal(read(idx), values[idx, :7][:, ::-1])
            for forbidden in (
                np.array([2, 2]),
                np.array([8]),
                np.array([-1]),
                np.array([1]),
            ):
                with self.assertRaises(ValueError):
                    read(forbidden)
            with self.assertRaisesRegex(ValueError, "Coordinates"):
                bridge.panel_reader(h, ids, xy[::-1])
            with self.assertRaisesRegex(ValueError, "barcode"):
                bridge.panel_reader(h, ids[:-1], xy[:-1])


class BridgeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(179)
        self.xy = rng.normal(size=(200, 2))
        self.x = rng.normal(size=(200, 22))
        self.y = rng.normal(size=(200, 7))
        self.prior = ranks(self.x[:, :7])
        self.pool, self.test = sampling.splits(self.xy, bridge.SEED, region=True)
        self.design = sampling.design(
            sampling.features(self.xy, self.x), self.pool, self.test
        )["profiles"]

    def predict(self, read, budgets=bridge.BUDGETS):
        return bridge.forecasts(
            self.design, self.prior, self.pool, self.test, read, bridge.SEED, budgets
        )

    def test_nesting_no_repeats_and_original_coverage(self):
        dxy, k, _ = self.design
        for name, order in bridge.plans(k).items():
            np.testing.assert_array_equal(order[:5], np.arange(5))
            self.assertEqual(len(np.unique(order)), 120)
            for n in range(5, 20):
                expected = sampling.choose(k, dxy, dict.fromkeys(order[:n]), name)
                self.assertEqual(order[n], expected)
        for invalid in ((15, 5), (5, 5), (4,), (151,)):
            with self.assertRaises(ValueError):
                bridge.plans(k, invalid)

    def test_hidden_and_unpurchased_cannot_affect_selection_or_predictions(self):
        obtained = []
        allowed = set()
        for plan in bridge.plans(self.design[1]).values():
            allowed.update(self.pool[plan])

        def reader(indices):
            self.assertTrue(set(indices).issubset(allowed))
            self.assertTrue(set(indices).isdisjoint(self.test))
            obtained.extend(indices)
            return self.y[indices]

        pred = self.predict(reader)
        self.assertEqual(len(obtained), 3 * 120)
        redacted = np.full_like(self.y, np.nan)
        redacted[obtained] = self.y[obtained]
        check = self.predict(redacted.__getitem__)
        for key, val in pred.items():
            self.assertTrue(np.isfinite(val).all())
            np.testing.assert_array_equal(val, check[key])

    def test_only_completed_prefix_for_each_policy_and_budget(self):
        pred = self.predict(lambda indices: self.y[indices])
        short = self.predict(lambda indices: self.y[indices], (5, 15))
        for key, val in short.items():
            np.testing.assert_array_equal(val, pred[key])
        for policy, order in bridge.plans(self.design[1]).items():
            idx = self.pool[order[:15]]
            redacted = np.full_like(self.y, 27)
            redacted[idx] = self.y[idx]
            again = self.predict(redacted.__getitem__, (5, 15))
            for key in [k for k in short if k[0] == policy]:
                np.testing.assert_array_equal(again[key], short[key])

    def test_same_endpoints_as_previous_measurement_study(self):
        pred = self.predict(lambda indices: self.y[indices], (5, 15))
        for policy in bridge.POLICIES:
            previous = calibration.augment(
                self.design,
                self.prior,
                self.pool,
                self.test,
                lambda i: self.y[self.pool[i]],
                policy,
            )
            for extra, model, values in previous:
                if extra in (0, 10):
                    short = {
                        "measured_only": "measured",
                        "quarter_update": "quarter",
                        "full_update": "full",
                    }[model]
                    np.testing.assert_allclose(
                        pred[policy, 5 + extra, short][0], values, atol=1e-12
                    )

    def test_exact_reference_and_shuffle_control(self):
        pred = self.predict(lambda indices: self.prior[indices], (5, 15))
        ref = pred[bridge.BASE][0]
        for (policy, n, method), values in pred.items():
            if method in ("full", "quarter"):
                np.testing.assert_array_equal(values[0], ref)
        shuffles = pred["coverage", 15, "shuffled"]
        self.assertEqual(len(shuffles), 16)
        self.assertFalse(np.allclose(shuffles[0], ref))
        truth = self.y[self.test]
        expected = np.mean([sampling.rho(truth, p) for p in shuffles], axis=0)
        np.testing.assert_allclose(
            bridge.score(pred, truth)["coverage", 15, "shuffled"], expected
        )

    def test_paired_summary_and_primary_gate(self):
        per = bridge.section_replay(
            self.xy, self.x, self.prior, lambda i: self.y[i], "scattered", 2
        )
        repeated = pd.concat(
            [
                per.assign(section=s, tissue=t, mask=m)
                for s, (t, _, _) in bridge.night_paired.SECTIONS.items()
                for m in bridge.MASKS
            ]
        )
        table = bridge.summarize(repeated)
        self.assertEqual(len(table["paired"]), 2 * 2 * len(bridge.CONTROLS))
        zero = per[per.sites == 0][external.markers].to_numpy().mean()
        np.testing.assert_allclose(table["curve"].zero, zero)
        sections = table["sections"]
        sections["rho"] = 0.5
        primary = (
            (sections.policy == "coverage")
            & (sections.model == "full")
            & (sections.sites == 15)
        )
        sections.loc[primary, "rho"] = 0.53
        self.assertTrue(bridge.decision(sections))
        sections.loc[primary & (sections.section == "A1_TNSL"), "rho"] = 0.49
        sections.loc[primary & (sections.section == "D1_TNSL"), "rho"] = 0.59
        self.assertFalse(bridge.decision(sections))


if __name__ == "__main__":
    unittest.main()
