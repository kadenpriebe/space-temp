import unittest
from unittest.mock import patch

import numpy as np

from space_temp import calibration, sampling, sweep_links
from space_temp import night_learn as task
from space_temp.transfer import ranks


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(479)
        self.xy = self.rng.normal(size=(96, 2))
        self.x = self.rng.normal(size=(96, 5))
        self.y = self.rng.normal(size=(96, 4)).round(1)
        self.prior = ranks(self.x[:, :4])
        self.pool, self.test = sampling.splits(self.xy, 150, True)
        self.maps = sampling.features(self.xy, self.x)
        self.replay = task.build(self.maps, self.prior, self.pool, self.test)
        _, blind, features, _ = task.decision_features(
            self.replay.kernel, self.replay.prior, np.arange(5), np.zeros((5, 4))
        )
        self.rules = task.Rules(
            self.rng.normal(size=blind.shape[1]),
            self.rng.normal(size=features.shape[1]),
        )

    def test_one_step_values_equal_brute_force_with_ties(self):
        for n in (5, 9, 14):
            chosen = self.rng.choice(len(self.pool), n + 10, replace=False)
            sites, extra = chosen[:n], chosen[n:]
            y = self.y[self.pool]
            gains = task.marginal(
                self.replay, sites, y[sites], extra, y[extra], self.y[self.test]
            )

            def score(idx, y=y):
                pred = dict(task.corrections(self.replay, idx, y[idx]))["mixed"]
                return sampling.rho(self.y[self.test], pred).mean()

            before = score(sites)
            brute = [score(np.append(sites, i)) - before for i in extra]
            np.testing.assert_allclose(gains, brute, atol=1e-12)
        with self.assertRaises(ValueError):
            task.marginal(
                self.replay, sites, y[sites], sites, y[sites], self.y[self.test]
            )

    def test_moments_recover_centered_standardized_ridge(self):
        x = self.rng.normal(size=(28, 16))
        x[:, 7] = 0
        x -= x.mean(axis=0)
        rules = task.fit_rules(x.T @ x, len(x), 6)
        for d, beta in ((6, rules.blind), (15, rules.adaptive)):
            sd = x[:, :d].std(axis=0)
            sd[sd < 1e-8] = 1
            z = x[:, :d] / sd
            explicit = (
                np.linalg.solve(z.T @ z + len(z) * 0.01 * np.eye(d), z.T @ x[:, -1])
                / sd
            )
            np.testing.assert_allclose(beta, explicit, atol=1e-11)

    def replay_with(self, policy, values):
        visited = []

        def read(i):
            idx = self.pool[i]
            self.assertNotIn(idx, self.test)
            self.assertNotIn(idx, visited)
            visited.append(idx)
            return values[idx]

        scores = {
            (n, m): pred
            for n, m, pred in task.acquire(self.replay, self.rules, policy, read, 141)
        }
        self.assertEqual(len(visited), 15)
        return visited, scores

    def test_only_purchased_values_affect_policy_and_predictions(self):
        for policy in task.POLICIES:
            seen, scores = self.replay_with(policy, self.y)
            limited = np.full_like(self.y, np.nan)
            limited[seen] = self.y[seen]
            idx, again = self.replay_with(policy, limited)
            self.assertEqual(seen, idx)
            for key in scores:
                self.assertTrue(np.isfinite(scores[key]).all())
                np.testing.assert_array_equal(scores[key], again[key])

    def test_feedback_changes_choices_while_static_controls_do_not(self):
        avail, blind, full, gains = task.decision_features(
            self.replay.kernel,
            self.replay.prior,
            np.arange(5),
            self.rng.normal(size=(5, 4)),
        )
        np.testing.assert_array_equal(blind, full[:, : blind.shape[1]])
        same, fixed, _, _ = task.decision_features(
            self.replay.kernel, self.replay.prior, np.arange(5)
        )
        np.testing.assert_array_equal(avail, same)
        np.testing.assert_array_equal(fixed, blind)
        for j, kernel in enumerate(self.replay.kernel):
            first = sampling.choose(kernel, None, dict.fromkeys(range(5)), "coverage")
            self.assertEqual(avail[gains[:, j].argmax()], first)
        for policy in task.POLICIES:
            seen, _ = self.replay_with(policy, self.y)
            changed, _ = self.replay_with(policy, self.y[::-1])
            self.assertEqual(seen[:5], changed[:5])
            self.assertEqual(seen != changed, policy in ("learned", "shuffled"))

    def test_original_coverage_reproduces_quarter_update(self):
        mats = sampling.design(self.maps, self.pool, self.test)["profiles"]
        bought = []

        def observe(i):
            bought.append(self.pool[i])
            return self.y[self.pool[i]]

        earlier = calibration.augment(
            mats, self.prior, self.pool, self.test, observe, "coverage"
        )
        expected = {n + 5: p for n, m, p in earlier if m == "quarter_update"}
        idx, check = self.replay_with("coverage", self.y)
        self.assertEqual(idx, bought)
        for n in (5, 10, 15):
            np.testing.assert_allclose(expected[n], check[n, "original"], atol=1e-12)

    def test_source_reference_excludes_practice_block_and_outer_donor(self):
        def field(name, donor):
            return sweep_links.Field(
                name, donor, self.xy.copy(), self.x.copy(), self.y.copy()
            )

        a, b, d = field("A", "u"), field("B", "u"), field("D", "v")
        with self.assertRaises(ValueError):
            list(task.practice_blocks([a, d]))
        with self.assertRaises(ValueError):
            list(task.evaluation_jobs([a, b], [b], self.rules))

        def fake(train, queries):
            for f in train:
                for q in queries:
                    self.assertIsNot(f.xy, q[0])
                self.assertNotEqual(f.donor, "v")
            return [self.prior]

        with patch.object(calibration, "prior_for_donor", side_effect=fake) as estimate:
            blocks = list(task.practice_blocks([a, b]))
            self.assertEqual(len(blocks), 2)
            self.assertEqual(estimate.call_count, 2)
            self.assertEqual(estimate.call_args_list[0].args[0][0].name, "B")
            self.assertEqual(estimate.call_args_list[1].args[0][0].name, "A")

    def test_source_episode_centers_evaluations_inside_decisions(self):
        f = sweep_links.Field("field", "u", self.xy, self.x, self.y)
        block = task.Block(f, self.maps, self.prior)
        with patch.object(task, "PROBES", 20):
            features, dimension, diagnostics = task.episode(
                block, "scattered", 971, "learned", self.rules
            )
        self.assertEqual(len(features), 320)
        self.assertEqual(dimension, len(self.rules.blind))
        self.assertEqual(len(diagnostics), 10)
        np.testing.assert_allclose(
            features.reshape(10, 32, -1).mean(axis=1), 0, atol=1e-12
        )

    def test_decisions_weight_donors_equally(self):
        rows = []
        for phase in task.TESTS:
            for mask in task.MASKS:
                for donor, field, advantage in [
                    ("u", "a", 0.0),
                    ("u", "b", 0.0),
                    ("v", "c", 0.024),
                ]:
                    for policy in task.POLICIES:
                        for model in ["mixed", "original"]:
                            score = 0.4 + (advantage if policy == "learned" else 0)
                            rows.append(
                                (phase, mask, 0, donor, field, policy, model, 15, score)
                            )
        paired = task.summarize(rows)["paired"]
        np.testing.assert_allclose(paired.gain, 0.012)
        self.assertEqual(task.decisions(paired), (True, True))
        paired.loc[
            (paired.against_policy == "coverage") & (paired.phase == "fresh"), "gain"
        ] = 0
        self.assertEqual(task.decisions(paired), (False, True))
        paired.loc[paired.against_policy == "shuffled", "gain"] = -0.001
        self.assertEqual(task.decisions(paired), (False, False))


if __name__ == "__main__":
    unittest.main()
