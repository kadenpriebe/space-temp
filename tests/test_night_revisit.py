"""Checks for a decision policy that cannot see the revisit or follow-up."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from space_temp import night_revisit as r


def example():
    frame = pd.DataFrame(
        [(f"n{j}", 12, j - 6, j % 4, j // 4, j % 3, 5 + j % 4) for j in range(20)],
        columns=["cell", "time", "blot", "x", "y", "z", "size"],
    )
    return r.snapshot(frame, "sample", "gene", 12)


class RevisitTests(unittest.TestCase):
    def test_orders(self):
        m = example()
        choices = r.priorities(m, -m.start)
        self.assertEqual(choices["learned"][0], m.start.argmin())
        self.assertEqual(choices["bright"][0], m.start.argmax())
        for selected in choices.values():
            self.assertEqual(set(selected), set(range(len(m.ids))))
        shuffled = m.x.copy()
        shuffled[:, 2:5] = 0
        m.x = shuffled
        self.assertEqual(len(set(r.priorities(m, m.start)["coverage"])), len(m.start))

    def test_continuous_and_time_boundary(self):
        m = example()
        raw = b"cellTime,cell,time,blot,x,y,z,size\n"
        for j in range(13, 17):
            for name in ["n0", "n1"]:
                if name == "n1" and j == 13:
                    continue
                raw += f"{name}:{j},{name},{j},{j},0,0,0,0\n".encode()
        result = r.reading(m, raw, 2)
        self.assertEqual(result[0], (14 - m.center) / m.scale)
        self.assertEqual(np.isfinite(result).sum(), 1)
        self.assertEqual(r.reading(m, raw, 4)[0], (16 - m.center) / m.scale)

    def test_benefits_per_initial_track(self):
        y = np.array([0.0, 1.0, np.nan, np.nan])
        b = np.array([1.0, 0.0, 1.0, 2.0])
        gain = r.reward(b, np.array([0.0, 0.0, 4.0, 8.0]), y)
        np.testing.assert_array_equal(gain, [2.0, 0.0, 0.0, 0.0])
        self.assertEqual(gain.mean(), 0.5)
        self.assertTrue(np.isnan(r.reward(b, b, y * np.nan)).all())
        np.testing.assert_allclose(
            r.weights(["x", "x", "y"], [1, 2, 1]), [0.25, 0.125, 0.125, 0.5]
        )

    def test_repeat_locality_and_fallback(self):
        m = example()
        read = m.start.copy()
        read[0] = np.nan
        other = read.copy()
        other[1] += 19
        models = [torch.nn.Linear(m.x.shape[1] + 2, 1)]
        a = r.update(models, m.start, m.x, read)
        b = r.update(models, m.start, m.x, other)
        self.assertEqual(a[0], m.start[0])
        np.testing.assert_array_equal(a[2:], b[2:])

    def test_binds_rankings_and_model(self):
        m = example()
        order = r.priorities(m, m.start)
        models = [torch.nn.Linear(m.x.shape[1] + 2, 1)]
        a = r.fingerprint(m, m.start, order, models)
        models[0].bias.data.add_(1)
        b = r.fingerprint(m, m.start, order, models)
        order["learned"] = order["learned"][::-1]
        self.assertNotEqual(a, b)
        self.assertNotEqual(b, r.fingerprint(m, m.start, order, models))
        order["learned"][0] = order["learned"][1]
        with self.assertRaisesRegex(ValueError, "order"):
            r.fingerprint(m, m.start, order, models)

    def test_development_boundary(self):
        with (
            patch.object(r.atlas, "split", return_value=(["a"], ["b"])),
            self.assertRaisesRegex(ValueError, "boundary"),
        ):
            r.benefits((None, {}, {"a": 0, "b": 0}, {"a": 1}))
