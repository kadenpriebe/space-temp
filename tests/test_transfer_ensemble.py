"""Guard the direction of cross-lab training and rank averaging."""

import unittest

import numpy as np

from space_temp.sweep_transfer import Field, neighbors, ranks
from space_temp.transfer_ensemble import (
    CANDIDATES,
    evaluate,
    members,
    select,
    source_predictions,
)


def toy(lab, seed):
    rng = np.random.default_rng(seed)
    xy = rng.normal(size=(39, 2))
    values = rng.uniform(size=(39, 7))
    return Field(
        lab,
        str(seed),
        str(seed),
        xy,
        [np.delete(values, j, axis=1) for j in range(7)],
        [ranks(x) for x in values.T],
    )


class TransferEnsembleTests(unittest.TestCase):
    def test_global_and_specific_models(self):
        scores = np.array([[0, 1, 0.75], [1, 0, 0.75]])
        np.testing.assert_equal(members(scores, 0, 1), [[2], [2]])
        np.testing.assert_equal(members(scores, 1, 2), [[1, 2], [0, 2]])

    def test_held_source_cannot_supply_its_own_labels(self):
        fields = [toy("Coskun", 3), toy("Tay", 4)]
        nn = [neighbors(f.xy) for f in fields]
        before = source_predictions(fields, nn, 0, True)
        fields[0].targets[0] *= -1
        after = source_predictions(fields, nn, 0, True)
        self.assertEqual(len(CANDIDATES), 72)
        np.testing.assert_equal(before[0], after[0])
        np.testing.assert_allclose(before[1], -after[1], atol=1e-12)

    def test_test_labels_cannot_influence_member_selection(self):
        labs = [toy("Tay", 5), toy("Coskun", 6)]
        test = toy("SpatialGlue", 7)
        with self.assertRaises(ValueError):
            select([*labs, test], False)
        selected = np.tile([0, 18], (7, 1))
        before = evaluate(labs, [test], False, selected)
        test.targets = [-v for v in test.targets]
        after = evaluate(labs, [test], False, selected)
        np.testing.assert_allclose(before.rho, -after.rho)
