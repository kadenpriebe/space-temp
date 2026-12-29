import contextlib
import io
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from space_temp import night_roles as roles


def sample(name, donor, seed):
    rng = np.random.default_rng(seed)
    xy = np.indices((10, 10)).reshape(2, -1).T + rng.normal(0, 0.01, (100, 2))
    x = rng.poisson(1.5, (len(xy), len(roles.genes))) / 10000
    pairs = rng.poisson(2, (len(x), 9, 9))
    y = roles.probes.fractions(pairs)[0]
    f = roles.base.Field(name, donor, xy, x, y)
    return roles.Labeled(f, pairs)


class RoleLabels(unittest.TestCase):
    def setUp(self):
        self.source = sample("A1", "A+B", 34)

    def test_orientation_preserves_both_margins_and_changes_roles(self):
        t = self.source.pairs
        scrambled = roles.randomized(t, 521)
        np.testing.assert_array_equal(scrambled, roles.randomized(t, 521))
        self.assertFalse(np.array_equal(scrambled, roles.randomized(t, 621)))
        self.assertTrue(np.all(scrambled >= 0))
        np.testing.assert_array_equal(scrambled.sum(0), t.sum(0))
        np.testing.assert_array_equal(
            scrambled + scrambled.swapaxes(1, 2), t + t.swapaxes(1, 2)
        )
        np.testing.assert_array_equal(
            np.diagonal(scrambled, axis1=1, axis2=2), np.diagonal(t, axis1=1, axis2=2)
        )
        self.assertFalse(np.array_equal(scrambled.sum(axis=1), t.sum(axis=1)))
        result = roles.probes.fractions(scrambled)[0]
        np.testing.assert_array_equal(result, self.source.field.y)

    def test_orientation_check_compares_the_training_labels(self):
        audit = roles.audit([self.source])
        labels = audit["role_perturbation"]
        self.assertEqual(len(labels), len(roles.SEEDS) * len(roles.panel))
        seed = roles.SEEDS[0]
        changed = roles.randomized(self.source.pairs, [seed, 0])
        _, x, y = roles.probes.fractions(self.source.pairs)
        _, a, b = roles.probes.fractions(changed)
        d = rankdata(x[:, 0]) - rankdata(y[:, 0])
        e = rankdata(a[:, 0]) - rankdata(b[:, 0])
        row = labels.iloc[0]
        self.assertAlmostEqual(row.difference, np.corrcoef(d, e)[0, 1])
        self.assertEqual(row.training, self.source.field.name)
        self.assertEqual(row.seed, seed)

    def test_three_target_roles_and_thresholds(self):
        z = roles.targets(self.source, "roles", 15).numpy()
        t = self.source.pairs
        first = t.sum(axis=2)[:, :8]
        second = t.sum(axis=1)[:, :8]
        for j, total in enumerate([first + second, first, second]):
            probability = total / t.sum(axis=(1, 2))[:, None]
            percentile = (rankdata(probability, axis=0) - 0.5) / len(t)
            np.testing.assert_allclose(
                z[:, j, :, 0], (percentile - 0.5) * np.sqrt(12), atol=1e-7
            )
            for k in range(1, 8):
                np.testing.assert_array_equal(z[:, j, :, k], percentile > k / 8)
        for mode in ("random", "copy", "rank_only"):
            other = roles.targets(self.source, mode, 15).numpy()
            np.testing.assert_array_equal(other[:, 0], z[:, 0])
            if mode == "copy":
                np.testing.assert_array_equal(other[:, 1], other[:, 0])
                np.testing.assert_array_equal(other[:, 2], other[:, 0])
            if mode == "rank_only":
                np.testing.assert_array_equal(other, z)

    def test_wrong_protein_values_rejected(self):
        wrong = replace(
            self.source, field=replace(self.source.field, y=self.source.field.y + 1)
        )
        with self.assertRaises(ValueError):
            roles.targets(wrong, "random", 12)

    def test_loss_weights_match_protocol(self):
        truth = torch.zeros((24, 3, 8, 8))
        pred = truth.clone()
        pred[..., 0] = torch.tensor([1.0, 2.0, 4.0])[None, :, None]
        rank_loss = 0.5 * 1 + 0.25 * 4 + 0.25 * 16
        self.assertAlmostEqual(roles.loss(pred, truth, False).item(), rank_loss)
        self.assertAlmostEqual(
            roles.loss(pred, truth, True).item(), (rank_loss + np.log(2)) / 2, places=5
        )


class Blocks(unittest.TestCase):
    def setUp(self):
        self.a = sample("A1", "A+B", 1)
        self.b = sample("B1", "A+B", 2)
        self.d = sample("D1", "D", 3)

    def test_quadrants_keep_roles_attached_to_spots(self):
        self.assertEqual(roles.blocks([self.a, self.b]), [self.a, self.b])
        groups = roles.blocks([self.d])
        self.assertEqual(len(groups), 4)
        rows = []
        lookup = {tuple(xy): i for i, xy in enumerate(self.d.field.xy)}
        for block in groups:
            ix = [lookup[tuple(xy)] for xy in block.field.xy]
            rows.extend(ix)
            np.testing.assert_array_equal(block.field.x, self.d.field.x[ix])
            np.testing.assert_array_equal(block.field.y, self.d.field.y[ix])
            np.testing.assert_array_equal(block.pairs, self.d.pairs[ix])
        self.assertEqual(sorted(rows), list(range(len(self.d.field.x))))

    def test_neighbors_use_distances_with_no_self_vote(self):
        q = roles.query(self.d.field)
        expected = roles.features(q, ("compact", True)).numpy()
        shifted = replace(q, xy=2 * q.xy[:, ::-1] + [37, 8])
        np.testing.assert_allclose(
            roles.features(shifted, ("compact", True)), expected, atol=1e-6
        )
        local = np.column_stack(
            [roles.ranks(q.x), np.log1p(q.x / q.x.mean(axis=0)), q.x > 0]
        )
        distances = np.linalg.norm(q.xy[:, None] - q.xy[None, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        distances /= np.median(distances.min(axis=1))
        for j, w in enumerate((0.7, 1.5, 3.0), 1):
            weights = np.exp(-0.5 * (distances / w) ** 2)
            pool = (weights / weights.sum(axis=1, keepdims=True)) @ local
            result = (pool - pool.mean(axis=0)) / pool.std(axis=0)
            np.testing.assert_allclose(
                expected[:, j * 66 : (j + 1) * 66], result, atol=1e-6
            )

    def test_minibatch_gives_each_block_equal_probability(self):
        ids = roles.minibatches([20, 980], 500, 12).numpy()
        self.assertEqual(ids.shape, (500, 192))
        self.assertTrue(ids.min() >= 0 and ids.max() < 1000)
        self.assertAlmostEqual(np.mean(ids < 20), 0.5, delta=0.01)
        np.testing.assert_array_equal(
            ids, roles.minibatches([20, 980], 500, 12).numpy()
        )

    def test_requires_one_donor_and_unlabeled_queries(self):
        q = roles.query(self.b.field)
        cases = [([self.a, self.d], [q]), ([self.a], [self.b.field]), ([self.b], [q])]
        for fit, queries in cases:
            with self.assertRaises(ValueError):
                roles.learn(fit, queries, roles.CONFIGS[0], checks=(1,), seeds=(9,))
        with self.assertRaises(ValueError):
            roles.features(self.a.field, roles.CONFIGS[0])

    def test_small_fit_is_reproducible_and_averages_seed_votes(self):
        def fit(seeds):
            return roles.learn(
                [self.a],
                [roles.query(self.d.field)],
                roles.CONFIGS[0],
                checks=(2,),
                seeds=seeds,
            )[2][0]

        first = fit((7,))
        second = fit((34,))
        np.testing.assert_array_equal(fit((7, 34)), first + second)
        self.assertEqual(first.shape, (len(self.d.field.x), 3, len(roles.panel)))

    def test_test_proteins_and_probe_roles_unavailable_during_prediction(self):
        selected = pd.DataFrame({"config": [0, 1, 2], "step": [1, 1, 1]})

        def fake_fit(train, queries, spec, mode, checks):
            self.assertEqual([t.field.name for t in train], ["A1", "B1"])
            self.assertTrue(all(type(q) is roles.prior.Query for q in queries))
            self.assertEqual([q.name for q in queries], ["D1"])
            return {1: [np.repeat(queries[0].x[:, :8][:, None, :], 3, axis=1)]}

        def fake_original(train, queries):
            return [queries[0].x[:, :8]]

        hidden = roles.Labeled(replace(self.d.field, y=None), None)
        with (
            patch.object(roles, "validate", return_value=(None, None, selected)),
            patch.object(roles, "learn", side_effect=fake_fit),
            patch.object(roles.prior, "original", side_effect=fake_original),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            a = roles.forecast([self.a, self.b, self.d], "D")
            b = roles.forecast([self.a, self.b, hidden], "D")
        for k in (3, 4):
            for model in a[k]["D1"]:
                np.testing.assert_array_equal(a[k]["D1"][model], b[k]["D1"][model])


class Decisions(unittest.TestCase):
    def test_ties_broken_within_config_then_between_configs(self):
        frame = pd.DataFrame(
            {
                "config": [1, 1, 0, 2, 3],
                "step": [5, 2, 6, 1, 1],
                "inner": [0.9, 0.9, 0.9, 0.7, 0.1],
            }
        )
        picked = roles.choose(frame)
        self.assertEqual(list(picked.config), [0, 1, 2])
        self.assertEqual(list(picked.step), [6, 2, 1])

    def test_role_diagnostic_adjusts_measured_depth_and_abundance(self):
        rng = np.random.default_rng(33)
        y = rng.random((120, 8))
        d = rng.integers(50, 2000, 120)
        vals = rng.normal(size=(120, 8))
        x = vals + roles.ranks(y) * 6
        z = vals + roles.ranks(d)[:, None] * 9
        np.testing.assert_allclose(roles.adjust(x, z, y, d), 1, atol=1e-10)

    def test_role_gap_requires_both_size_and_advantage(self):
        rows = []
        for held, name, x, y in [
            ("A+B", "A1", 0.26, 0.05),
            ("A+B", "B1", 0.18, 0.04),
            ("D", "D1", 0.14, 0.12),
        ]:
            for method, value in [("roles", x), ("random", y)]:
                for marker in roles.panel:
                    rows.append((held, name, method, marker, value, value))
        result = roles.directions(rows)
        decisions = result["role_decisions"].set_index("held")
        self.assertTrue(decisions.loc["A+B", "passed"])
        self.assertFalse(decisions.loc["D", "passed"])
        self.assertAlmostEqual(
            result["role_summary"].set_index("method").loc["roles", "adjusted"], 0.18
        )

    def test_main_thresholds_cannot_be_replaced_by_other_wins(self):
        cols = ["overall", "A+B", "D", "detail", "detail_A+B", "detail_D"]
        frame = pd.DataFrame(0.70, columns=cols, index=["original", *roles.MODES])
        for key, v in roles.prior.REFERENCE.items():
            frame.loc["original", key] = v
        frame.loc["roles"] = [0.725, 0.71, 0.75, 0.712, 0.705, 0.709]
        self.assertTrue(roles.decisions(frame).passed.all())
        frame.loc["roles", "overall"] = 0.720
        frame.loc["roles", "detail_D"] = 0.69
        frame.loc["random", "overall"] = 0.719
        self.assertEqual(
            list(roles.decisions(frame).passed), [False, True, False, True, False]
        )
        frame.loc["original", "overall"] += 0.01
        with self.assertRaises(ValueError):
            roles.decisions(frame)
