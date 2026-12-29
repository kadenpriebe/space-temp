"""Offline checks on synthetic spatial fields, without downloads or fitted weights."""

import unittest

import numpy as np
import torch

from space_temp.concert_niche import NicheDescriptor
from space_temp.concert_test import aggregate, forward, pack, run
from space_temp.transfer import examples, ranks


def field(lab, name, xy, values):
    """Make seven leave-one-marker-out tasks from a single image."""
    x = ranks(values)
    tasks = [(np.delete(x, j, axis=1), x[:, j]) for j in range(x.shape[1])]
    return lab, name, xy, tasks


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        # Irregular positions avoid ambiguous ties at the fourth neighbor.
        rng = np.random.default_rng(517)
        self.xy = rng.uniform(-5, 5, (13, 2))
        self.values = rng.uniform(0, 1, (13, 7))
        torch.manual_seed(41)

    def test_ranks_are_centered_per_marker_with_average_ties(self):
        values = np.array([[10, 5], [10, 5], [40, 5], [20, 5]])
        expected = [[-0.25, 0], [-0.25, 0], [0.375, 0], [0.125, 0]]
        np.testing.assert_allclose(ranks(values), expected)

    def test_pla_mask_excludes_both_orientations_and_self_pairs(self):
        # Every ordered pair contributes to both incident proteins.
        left, right = np.indices((7, 7)).reshape(2, -1)
        incidence = (np.eye(7)[left] + np.eye(7)[right]).T
        counts = np.random.default_rng(18).poisson(3, (49, len(self.xy)))
        target = 3
        hidden = (left == target) | (right == target)
        counts[hidden] = np.arange(len(self.xy))
        before, y = examples((self.xy, counts, incidence), target)
        counts[hidden] = counts[hidden, ::-1]
        after, changed_y = examples((self.xy, counts, incidence), target)
        self.assertEqual(before.shape, (len(self.xy), 12))
        np.testing.assert_array_equal(before, after)
        np.testing.assert_allclose(changed_y, -y, atol=1e-12)
        self.assertGreater(np.ptp(y), 0)

    def test_direct_channel_mask_also_hides_neighbor_targets(self):
        changed = self.values.copy()
        changed[:, 2] = 1 - changed[:, 2]
        x, y = examples((self.xy, self.values), 2)
        x_new, y_new = examples((self.xy, changed), 2)
        np.testing.assert_array_equal(x, x_new)
        np.testing.assert_allclose(y_new, -y, atol=1e-12)

    def test_distances_exclude_self_and_use_four_nearest_neighbors(self):
        x = self.values[:, :6]
        distances = np.linalg.norm(self.xy[:, None] - self.xy[None, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        spacing = np.median(distances.min(axis=1))
        neighbors = distances.argsort(axis=1)[:, :4]
        d = np.take_along_axis(distances, neighbors, axis=1) / spacing
        weights = 1 / (1 + d**2)
        expected = (weights[..., None] * x[neighbors]).sum(1) / weights.sum(1)[:, None]
        cached = aggregate(self.xy, x)
        np.testing.assert_allclose(cached.numpy(), expected, atol=1e-6)

        model = NicheDescriptor(6, out_dim=1, hidden=9, k=4)
        coords = torch.tensor(
            (self.xy - self.xy.mean(0)) / spacing, dtype=torch.float32
        )
        inputs = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            direct = model(inputs, coords).flatten()
            torch.testing.assert_close(forward(model, inputs, cached), direct)

    def test_pooling_respects_rigid_motion_scale_and_row_order(self):
        order = np.random.default_rng(93).permutation(len(self.xy))
        moved = 3 * self.xy[:, ::-1] + [15, -4]
        pooled = aggregate(self.xy, self.values)
        transformed = aggregate(moved[order], self.values[order])
        torch.testing.assert_close(transformed, pooled[order])

    def test_pack_keeps_fields_and_target_slices_separate(self):
        # Overlapping coordinates must never connect two different images.
        a = field("Tay", "A1", self.xy, self.values)
        b = field("Tay", "D1", self.xy, 1 - self.values)
        for sample, (_, _, tasks) in zip((a, b), pack([a, b])):
            self.assertEqual(len(tasks), 7)
            for task, (visible, target) in zip(tasks, sample[3]):
                torch.testing.assert_close(task["spatial"], aggregate(self.xy, visible))
                np.testing.assert_allclose(task["local"].numpy(), visible, atol=1e-6)
                np.testing.assert_allclose(task["y"].numpy(), target, atol=1e-6)
                self.assertCountEqual(
                    task["shuffled"].tolist(), task["spatial"].tolist()
                )

    def test_predictions_do_not_use_held_out_labels(self):
        source = pack([field("Tay", "A1", self.xy, self.values)])
        test = pack([field("SpatialGlue", "held", self.xy, self.values[::-1])])
        for seed in (-1, 11):  # Ridge and neural predictors
            with self.subTest(seed=seed):
                predictions = run(source, test, seed, "spatial", 1)[0]
                self.assertEqual(predictions.shape, (len(self.xy),))
                self.assertTrue(np.isfinite(predictions).all())
                self.assertGreater(np.ptp(predictions), 0)
                test[0][2][1]["y"].neg_()
                repeat = run(source, test, seed, "spatial", 1)[0]
                np.testing.assert_allclose(repeat, predictions, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
