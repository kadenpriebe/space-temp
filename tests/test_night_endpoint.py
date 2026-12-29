"""Synthetic tests for a strictly cross-date, live-to-fixed forecast."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_endpoint as ep


def make(n=15):
    rng = np.random.default_rng(4703)
    x = rng.normal(size=(n, 13, 14))
    frames = tuple(x[:, j, :].copy() for j in range(13))
    return SimpleNamespace(
        x=x,
        xy=x[:, :, 2:4],
        smad4=x[:, :, 0],
        all_cells=frames,
        cell_ids=np.tile(np.arange(1, n + 1)[:, None], (1, 13)),
    )


class EndpointTest(unittest.TestCase):
    def test_information_boundaries(self):
        w = make()
        before = ep.encode(w)
        rng = np.random.default_rng(1004)
        w.smad4[:, :-1] = rng.normal(size=w.smad4[:, :-1].shape)
        for raw in w.all_cells[:-1]:
            raw[:, 0] = rng.normal(size=len(raw))
        after = ep.encode(w)
        for mode in ["reference", "appearance", "single"]:
            np.testing.assert_array_equal(before[mode], after[mode])
        self.assertFalse(np.array_equal(before["history"], after["history"]))

    def test_no_self(self):
        w = make()
        raw = w.all_cells[0].copy()
        raw[:, 0] = 0
        raw[0, 0] = 9
        gap, near = ep.features_at_frame(raw, np.arange(len(raw)))
        self.assertEqual(near[0], 0)
        self.assertGreater(near.max(), 0)
        self.assertTrue((gap > 0).all())

    def test_swap_and_order(self):
        for n in [14, 15]:
            idx = ep.pairing(np.ones(n))
            self.assertEqual(len(set(idx)), n)
            self.assertTrue(np.all(idx != np.arange(n)))
        x = make().smad4
        rev = x[:, ::-1]
        np.testing.assert_allclose(ep.history(x)[:, :4], ep.history(rev)[:, :4])
        np.testing.assert_allclose(ep.history(x)[:, 5:], -ep.history(rev)[:, 5:])

    def test_fast_linear_matches_weighted_kernel(self):
        rng = np.random.default_rng(731)
        samples = [
            (rng.normal(size=(n, 8)), rng.normal(size=(n, 3))) for n in [10, 20, 15]
        ]
        q = rng.normal(size=(9, 8))
        w = np.concatenate([np.full(len(x), 1 / (len(x) * 3)) for x, _ in samples])
        x = np.vstack([s[0] for s in samples])
        y = np.vstack([ep.rank(s[1]) for s in samples])
        options = [(0.0, 0.1), (1.5, 0.01)]
        predictions = ep.learn(samples, q, options)
        for width, l2 in options:
            matrix = ep.kernel(x, x, width) + np.diag(l2 / w)
            truth = ep.kernel(q, x, width) @ np.linalg.solve(matrix, y)
            np.testing.assert_allclose(truth, predictions[width, l2], atol=1e-9)

    def test_date_boundary(self):
        with patch.object(ep.t, "resolve") as f:
            with self.assertRaisesRegex(ValueError, "Training date"):
                ep.source(None, [SimpleNamespace(date=ep.t.TEST)], "history")
            f.assert_not_called()

    def test_prediction_lock(self):
        rows = pd.DataFrame(
            {
                "hours": [2, 2],
                "cell": [1, 2],
                "movie": ["m", "m"],
                "prediction": [-1.0, 1.0],
            }
        )
        lock = ep.digest(rows)
        self.assertTrue(ep.digest(rows.iloc[::-1]).equals(lock))
        self.assertFalse(ep.digest(rows.assign(prediction=0.0)).equals(lock))
        with self.assertRaises(ValueError):
            ep.digest(rows.assign(cell=1))
