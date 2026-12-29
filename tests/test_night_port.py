import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_port as p


class Purchases(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(913)
        self.xy = rng.normal(size=(504, 2))
        self.maps = p.sampling.features(self.xy, rng.normal(size=(504, 22)))
        self.pool, self.test = p.sampling.splits(self.xy, 722, True)
        self.y = rng.normal(size=(504, 7))
        self.r = p.ranks(rng.normal(size=(504, 7)))
        _, k, c = p.sampling.design(self.maps, self.pool, self.test)["profiles"]
        self.task = p.Region("tonsil", k, c, self.r[self.pool], self.r[self.test])

    def test_policies_share_first_five_and_exact_reconstruction(self):
        for policy in p.POLICIES:
            ids = []

            def read(index, ids=ids):
                ids.extend(index.tolist())
                self.assertLessEqual(len(ids), 15)
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(set(index) <= set(self.pool))
                return self.y[index]

            used, forecast = p.acquire(self.task, policy, self.pool, read, 44)
            np.testing.assert_array_equal(ids[:5], self.pool[:5])
            self.assertEqual(len(ids), 15)
            self.assertEqual(len(used), 10)
            local = np.array([np.where(self.pool == i)[0][0] for i in ids])
            expected = p.budget.predict(
                "tonsil",
                self.task.kernel,
                self.task.cross,
                local,
                self.y[ids],
                self.r[self.pool],
                self.r[self.test],
            )
            np.testing.assert_array_equal(forecast, expected)

    def test_complete_all_plans_before_target_access(self):
        finished = []
        captures = {}
        original = p.acquire

        def track(problem, policy, pool, read, seed):
            result = original(problem, policy, pool, read, seed)
            captures[policy] = result[1]
            finished.append(policy)
            return result

        def run(measurements):
            finished.clear()

            def read(ids):
                if np.intersect1d(ids, self.test).size:
                    self.assertEqual(finished, list(p.POLICIES))
                    np.testing.assert_array_equal(ids, self.test)
                return measurements[ids]

            with patch.object(p, "acquire", side_effect=track):
                rows = list(
                    p.trial(
                        "lymph_node", self.maps, self.r, self.pool, self.test, read, 32
                    )
                )
            self.assertEqual(len(rows), 8)
            return {key: value.copy() for key, value in captures.items()}

        before = run(self.y)
        altered = self.y.copy()
        altered[self.test] *= -1
        after = run(altered)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])

    def test_feedback_updates_only_from_acquired_rows(self):
        for policy in ("feedback", "fixed", "frozen", "shuffled"):
            ids = []
            calls = []

            def buy(rows, ids=ids):
                ids.extend(rows.tolist())
                return self.y[self.pool[rows]]

            def select(k, c, idx, score, ids=ids, calls=calls):
                np.testing.assert_array_equal(idx, ids)
                calls.append((idx.copy(), score.copy()))
                return np.where(np.isin(np.arange(320), idx), -np.inf, np.arange(320))

            with patch.object(p.boundary, "variance", side_effect=select):
                chosen, pred = p.plan(self.task, policy, buy, 345)
            self.assertEqual([len(i) for i, _ in calls], list(range(5, 15)))
            rng = np.random.default_rng([345, 91441])
            for i, x in calls:
                if policy == "fixed":
                    expected = self.task.query
                else:
                    measured = i[:5] if policy == "frozen" else i
                    arr = self.y[self.pool[measured]]
                    if policy == "shuffled":
                        arr = arr[rng.permutation(len(measured))]
                    expected = self.task.predict(measured, arr)
                np.testing.assert_array_equal(x, expected)
            np.testing.assert_array_equal(
                pred, self.task.predict(chosen, self.y[self.pool[chosen]])
            )

    def test_bad_purchases_or_overlap_raise_before_read(self):
        def die(_):
            self.fail("Unexpected purchase")

        bad = [
            np.arange(16),
            np.array([0, 1, 1, 3, 4]),
            np.arange(1, 6),
            np.r_[0:5, 320],
        ]
        for batch in bad:
            with (
                patch.object(
                    p,
                    "plan",
                    side_effect=lambda region, policy, read, seed, batch=batch: read(
                        batch
                    ),
                ),
                self.assertRaises(ValueError),
            ):
                p.acquire(self.task, "feedback", self.pool, die, 0)
        with self.assertRaises(ValueError):
            list(p.trial("tonsil", self.maps, self.r, self.pool, self.pool[:6], die, 0))

    def test_indices_cannot_alias_hidden_sites(self):
        def die(_):
            self.fail("Invalid mask reached a purchase")

        for bad in (-1, len(self.xy)):
            pool = self.pool.copy()
            pool[7] = bad
            with self.assertRaises(ValueError):
                list(p.trial("tonsil", self.maps, self.r, pool, self.test, die, 0))

    def test_rank_utility_matches_within_group_residuals(self):
        k, c = self.task.kernel, self.task.cross
        i = np.arange(9)
        # Include ties, testing the stable ordering within each protein.
        pred = np.round(self.task.query, 1)
        sub = k[np.ix_(i, i)] + 0.25 * np.eye(len(i))
        post = c - c[:, i] @ np.linalg.solve(sub, k[i])
        residual = np.zeros(len(k))
        for values in pred.T:
            for g in np.array_split(np.argsort(values, kind="stable"), 10):
                residual += ((post[g] - post[g].mean(axis=0)) ** 2).sum(axis=0)
        denom = np.diag(k - k[:, i] @ np.linalg.solve(sub, k[i])) + 0.25
        raw = residual / (len(pred.T) * denom)
        raw[i] = -np.inf
        np.testing.assert_allclose(p.boundary.variance(k, c, i, pred), raw, atol=1e-12)


class Scores(unittest.TestCase):
    def frame(self):
        rows = []
        for name, (study, _, _) in p.night_paired.SECTIONS.items():
            for mask in ("scattered", "region"):
                for j in range(2):
                    for policy in (*p.POLICIES, "reference"):
                        score = 0.55 + 0.025 * j
                        if policy == "feedback":
                            score += 0.01 if mask == "region" else -0.01
                        shared = 10 if policy == "feedback" else 5
                        rows.append(
                            (
                                study,
                                name,
                                mask,
                                j,
                                policy,
                                score,
                                shared,
                                *([score] * 7),
                            )
                        )
        return pd.DataFrame(
            rows, columns=[*p.COLUMNS, "rho", "shared", *p.external.markers]
        )

    def test_primary_limits_scattered_results_and_mask_count(self):
        frame = self.frame()
        with patch.object(p, "NEW", (1, 2)):
            scores = p.summarize(frame)
        self.assertTrue(scores["decisions"].passed.all())
        self.assertTrue(scores["decisions"].checks.eq(4).all())
        np.testing.assert_allclose(scores["decisions"].smallest_gain, 0.01)
        rows = scores["contrasts"].query("policy=='feedback'")
        self.assertTrue(rows.loc[rows["mask"] == "region", "wins"].eq(2).all())
        self.assertTrue(rows.loc[rows["mask"] == "scattered", "wins"].eq(0).all())
        self.assertEqual(len(scores["masks"]), 16)

    def test_both_sections_must_gain_against_each_planned_control(self):
        for policy in p.CONTROLS:
            frame = self.frame()
            where = (frame.policy == policy) & (frame.section == "A1_LN")
            frame.loc[where, ["rho", *p.external.markers]] += 0.012
            with patch.object(p, "NEW", (1, 2)):
                result = p.summarize(frame)["decisions"].set_index("study")
            self.assertGreater(result.loc["lymph_node", "smallest_gain"], 0.002)
            self.assertLess(result.loc["lymph_node", "smallest_section_gain"], 0)
            self.assertFalse(result.loc["lymph_node", "passed"])
            self.assertTrue(result.loc["tonsil", "passed"])

    def test_mean_threshold_distinct_from_positive_direction(self):
        frame = self.frame()
        frame.loc[frame.policy == "frozen", ["rho", *p.external.markers]] += 0.009
        with patch.object(p, "NEW", (1, 2)):
            result = p.summarize(frame)["decisions"]
        self.assertTrue((result.smallest_section_gain > 0).all())
        self.assertFalse(result.passed.any())

    def test_incomplete_plans_and_bad_panels_rejected(self):
        frame = self.frame()
        with patch.object(p, "NEW", (1, 2)):
            with self.assertRaises(ValueError):
                p.summarize(frame.iloc[1:])
            with self.assertRaises(ValueError):
                p.summarize(pd.concat([frame, frame.iloc[:1]]))
            frame.loc[0, p.external.markers[-1]] += 0.01
            with self.assertRaises(ValueError):
                p.summarize(frame)

    def test_archive_verifies_all_24_site_and_reference_scores(self):
        frame = self.frame()
        frame = frame[frame.policy.isin([*p.ARCHIVE, "reference"])]
        old = (
            frame.groupby(["study", "section", "mask", "policy"])
            .rho.mean()
            .reset_index()
            .rename(columns={"section": "donor"})
        )
        old = old.assign(
            phase="fresh", sites=np.where(old.policy == "reference", 0, 15)
        )
        with patch.object(p.budget, "FRESH", (230, 2)):
            self.assertEqual(len(p.archived_scores(frame, old)), 24)
            old.loc[0, "rho"] += 0.01
            with self.assertRaises(ValueError):
                p.archived_scores(frame, old)
