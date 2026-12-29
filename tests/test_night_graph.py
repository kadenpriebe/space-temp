import unittest

import numpy as np
import pandas as pd
import torch

from space_temp import night_graph as g
from space_temp.sweep_links import Field


def observations(n, seed):
    rng = np.random.default_rng(seed)
    x = np.abs(rng.normal(size=(n, 22)))
    return Field(str(seed), str(seed), rng.normal(size=(n, 2)), x, x[:, :8].copy())


class GraphTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.source = observations(71, 5)
        self.test = observations(81, 7)

    def test_no_absolute_position_or_test_outcomes(self):
        t = self.test
        q1 = (t.name, t.xy, t.x)
        q2 = (t.name, np.column_stack([t.xy[:, 1], -t.xy[:, 0]]) + 17, t.x)
        for i in [0, -1]:
            a, b = (
                g.learn([self.source], [q], g.CONFIGS[i], checks=(2,), seeds=[16])[2][0]
                for q in [q1, q2]
            )
            np.testing.assert_allclose(a, b, atol=1e-12)

    def test_mixing_identities_is_rejected(self):
        f = self.source
        with self.assertRaises(ValueError):
            g.learn([f], [(f.name, f.xy, f.x)], g.CONFIGS[0], checks=(1,), seeds=[2])

    def test_normalized_operators_and_shuffled_control(self):
        f = self.source
        x = [
            g.inputs(f.name, f.xy, f.x, "mixed", "long", mode)
            for mode in ("graph", "shuffled", "cell")
        ]
        for a, b, c in zip(*[z.edges for z in x], strict=True):
            np.testing.assert_allclose(a.to_dense().sum(1), 1, atol=1e-6)
            np.testing.assert_array_equal(a.to_dense().diag(), np.zeros(71))
            np.testing.assert_array_equal(
                a.to_dense().sort(dim=0).values, b.to_dense().sort(dim=0).values
            )
            self.assertIsNone(c)

    def test_checkpoint_does_not_duplicate_configuration(self):
        results = pd.DataFrame(
            {
                "config": [2, 1, 2, 3, 3],
                "step": [20, 20, 10, 10, 20],
                "inner": [0.82, 0.75, 0.82, 0.6, 0.7],
            }
        )
        chosen = g.choose(results, 2)
        self.assertEqual(list(chosen.config), [2, 1])
        self.assertEqual(list(chosen.step), [10, 20])

    def test_each_donor_gets_equal_weight(self):
        rows = [
            ("D", "D1", "m", "c", 0.7, 0.36),
            ("A+B", "A1", "m", "c", 0.1, 0.10),
            ("A+B", "B1", "m", "c", 0.3, 0.16),
        ]
        r = g.tables(rows)["summary"].iloc[0]
        self.assertAlmostEqual(r.rho, 0.45)
        self.assertAlmostEqual(r.within_tile, 0.245)

    def test_no_validation_outcome_in_outer_fit(self):
        field = self.test
        keys = [(0, 2), (len(g.CONFIGS) - 1, 2)]

        def result():
            return np.stack(
                [
                    x[0]
                    for x in g.refit([self.source, field], field.donor, keys, "graph")
                ]
            )

        before = result()
        field.y[:] = np.nan
        np.testing.assert_array_equal(before, result())
