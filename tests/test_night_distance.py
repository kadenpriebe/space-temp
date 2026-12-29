import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_distance as d


class Plans(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(531)
        self.distance = rng.integers(1, 11, size=320).astype(float)
        self.profile = rng.random(320)

    def test_groups_are_disjoint_and_exclude_shared_starts(self):
        bins = d.bins(self.distance, self.profile)
        expected = np.arange(5, 320)
        order = expected[np.argsort(self.distance[5:], kind="stable")]
        for name, groups in bins.items():
            self.assertEqual(groups.shape, (105, 3) if name == "narrow" else (35, 9))
            np.testing.assert_array_equal(np.sort(groups.ravel()), expected)
        np.testing.assert_array_equal(bins["distance"].ravel(), order)
        np.testing.assert_array_equal(bins["narrow"].ravel(), order)
        self.assertTrue((np.diff(self.profile[bins["rna"].ravel()]) >= 0).all())
        for rows, nearest in zip(
            bins["joint"].reshape(7, 45), order.reshape(7, 45), strict=True
        ):
            np.testing.assert_array_equal(np.sort(rows), np.sort(nearest))
            self.assertTrue((np.diff(self.profile[rows]) >= 0).all())
        with self.assertRaises(ValueError):
            d.bins(self.distance[:-1], self.profile[:-1])

    def test_draws_keep_membership_and_are_reproducible(self):
        groups = d.bins(self.distance, self.profile)

        def draws(seed):
            return list(d.replacements(self.distance, self.profile, seed))

        first = draws(32)
        self.assertEqual(len(first), 16)
        for (name, mapping), (_, again) in zip(first, draws(32), strict=True):
            np.testing.assert_array_equal(mapping, again)
            np.testing.assert_array_equal(mapping[:5], np.arange(5))
            np.testing.assert_array_equal(np.sort(mapping), np.arange(320))
            np.testing.assert_array_equal(
                np.sort(mapping[groups[name]], axis=1), np.sort(groups[name], axis=1)
            )
        self.assertFalse(np.array_equal(first[0][1], draws(123)[0][1]))

    def test_every_policy_gets_the_same_reassignments(self):
        rng = np.random.default_rng(36)
        xy = rng.normal(size=(400, 2))
        maps = d.sampling.features(xy, rng.normal(size=(400, 22)))
        kernels = d.kernels(maps, np.arange(320), np.arange(320, 400))
        for i in range(2):
            np.testing.assert_allclose(
                kernels["mixed"][i],
                0.5 * kernels["rna"][i] + 0.5 * kernels["position"][i],
            )
        keys, paths, stats = d.plan(kernels, self.distance, 87)
        self.assertEqual(paths.shape, (102, 15))
        self.assertEqual(len(set(keys)), 30)
        profile = (kernels["rna"][1] ** 2).mean(axis=0)
        draws = list(d.replacements(self.distance, profile, 87))
        for i in range(0, 102, 17):
            self.assertEqual(keys[i][2], "chosen")
            np.testing.assert_array_equal(stats[i, 2:], [10, 0, 0])
            self.assertEqual(stats[i, 0], np.mean(self.distance[paths[i]]))
            for offset, (name, p) in enumerate(draws, 1):
                self.assertEqual(keys[i + offset][2], name)
                np.testing.assert_array_equal(paths[i + offset], p[paths[i]])


class Access(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(48)
        self.xy = rng.normal(size=(500, 2))
        self.maps = d.sampling.features(self.xy, rng.normal(size=(500, 22)))
        self.pool, self.test = d.sampling.splits(self.xy, 12345, region=True)
        self.observed = rng.normal(size=(500, 8))
        self.reference = d.ranks(rng.normal(size=(500, 8)))
        self.model = d.kernels(self.maps, self.pool, self.test)["mixed"]
        self.paths = np.stack([np.arange(15), np.r_[0:5, 10:20], np.r_[0:5, 20:30]])

    def test_only_each_plans_15_readings_enter_its_predictions(self):
        calls = []
        forecasts = []
        original = d.budget.predict

        def read(indices):
            if set(indices) & set(self.test):
                self.assertEqual(len(forecasts), len(self.paths))
                np.testing.assert_array_equal(indices, self.test)
            calls.append(indices)
            return self.observed[indices]

        def restricted(study, k, c, ids, y, prior, query):
            np.testing.assert_array_equal(y, self.observed[self.pool[ids]])
            self.assertEqual(y.shape, (15, 8))
            result = original(study, k, c, ids, y, prior, query)
            forecasts.append(result)
            return result

        with patch.object(d.budget, "predict", side_effect=restricted):
            scores = d.evaluate(
                "sprox",
                self.model,
                self.paths,
                self.pool,
                self.test,
                self.reference,
                read,
            )
        expected = np.stack(
            [d.sampling.rho(self.observed[self.test], p) for p in forecasts]
        )
        np.testing.assert_allclose(scores, expected)
        self.assertEqual(len(calls), 2)
        self.assertEqual(set(calls[0]), set(self.pool[self.paths].ravel()))

    def test_reject_invalid_paths_before_any_read(self):
        invalid = self.paths.copy()
        invalid[1, -1] = 1
        for paths, pool in [
            (invalid, self.pool),
            (self.paths[:, 1:], self.pool),
            (self.paths, self.test),
            (self.paths, self.pool * 0),
        ]:
            with self.assertRaises(ValueError):
                d.evaluate(
                    "sprox",
                    self.model,
                    paths,
                    pool,
                    self.test,
                    self.reference,
                    lambda _: self.fail("Early read"),
                )

    def test_same_assay_predictor_for_all_selection_kernels(self):
        for kind, primary in [
            ("sprox", "mixed"),
            ("tonsil", "rna"),
            ("lymph_node", "rna"),
        ]:
            image = d.Image(kind, "A", "A", self.xy, None, self.reference, None)
            expected = d.kernels(self.maps, self.pool, self.test)[primary]
            with patch.object(d, "evaluate", return_value=np.zeros((102, 8))) as fn:
                d.trial(image, self.maps, 1.0, 12345)
            k, c = fn.call_args.args[1]
            np.testing.assert_array_equal(k, expected[0])
            np.testing.assert_array_equal(c, expected[1])


class Comparisons(unittest.TestCase):
    def rows(self):
        rows = []
        for donor in ("A+B", "D"):
            for i in range(2):
                for policy, pred, replaced in (
                    ("targeted", 0.80, 0.79),
                    ("general", 0.78, 0.775),
                ):
                    for ctrl in ("chosen", *d.GROUPS):
                        rows.append(
                            (
                                "sprox",
                                "mixed",
                                donor,
                                i,
                                policy,
                                ctrl,
                                pred if ctrl == "chosen" else replaced,
                            )
                        )
        return pd.DataFrame(
            rows,
            columns=["study", "kernel", "donor", "repeat", "policy", "control", "rho"],
        )

    def test_excess_removes_general_replacement_damage(self):
        pairs = d.paired(self.rows())
        expected = {
            "gain": 0.02,
            "matched_gain": 0.015,
            "target_premium": 0.01,
            "general_premium": 0.005,
            "excess": 0.005,
        }
        result = d.decisions(pairs)["decisions"]
        self.assertEqual(len(result), 1)
        self.assertTrue(result.passed.all())
        for col, value in expected.items():
            self.assertAlmostEqual(result[col].iloc[0], value)
        self.assertEqual(result.gain_wins.iloc[0], 2)

    def test_positive_average_does_not_excuse_a_losing_donor(self):
        frame = self.rows()
        condition = (
            (frame.donor == "D")
            & (frame.control == "distance")
            & (frame.policy == "general")
        )
        frame.loc[condition, "rho"] = 0.7695
        result = d.decisions(d.paired(frame))["decisions"].iloc[0]
        self.assertGreater(result.excess, 0.002)
        self.assertFalse(result.passed)
        self.assertTrue(result.gain_pass and result.target_premium_pass)
        self.assertFalse(result.excess_pass)

    def test_missing_donor_or_control_rejected(self):
        frame = self.rows()
        with self.assertRaises(ValueError):
            d.decisions(d.paired(frame[frame.donor == "D"]))
        with self.assertRaises(ValueError):
            d.paired(frame.iloc[1:])

    def test_archive_checks_policies_and_donor_averages(self):
        rows = []
        for tissue in d.PRIMARY:
            for donor in ("A", "D"):
                for policy in ("targeted", "general"):
                    for i in range(2):
                        rows.append((tissue, donor, donor, policy, i, 0.6, 8.0))
                        if tissue == "sprox" and donor == "A":
                            rows.append((tissue, "B", donor, policy, i, 0.7, 9.0))
        df = pd.DataFrame(
            rows,
            columns=[
                "study",
                "section",
                "donor",
                "policy",
                "repeat",
                "rho",
                "mean_distance",
            ],
        )
        ref = (
            df.groupby(["study", "donor", "policy"])[["rho", "mean_distance"]]
            .mean()
            .reset_index()
        )
        ref = ref.assign(phase="fresh", mask="region", sites=15)
        with patch.object(d.budget, "FRESH", (19, 2)):
            observed = d.archived_scores(df, ref)
            np.testing.assert_allclose(observed.rho, ref.rho)
            ref.loc[0, "rho"] += 1e-5
            with self.assertRaises(ValueError):
                d.archived_scores(df, ref)
