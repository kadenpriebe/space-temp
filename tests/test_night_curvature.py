"""Exercise the nonlinear correction, its anchor and training boundaries."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_curvature as c


def train():
    return pd.DataFrame(
        {
            "movie": ["a", "a", "b", "b", "b"],
            "future": [1.1, 1.8, 1.7, 2.5, 1.3],
            "two": [1.0, 2.0, 1.0, 2.0, 1.0],
            "depth_mean": [1.0, 2.0, 3.0, 4.0, 5.0],
            "gap_change": [1.0, -3.0, 1.0, -2.0, 1.0],
            "persistence": [3.0, 1.0, 2.0, 1.0, 1.0],
        }
    )


class CurvedTest(unittest.TestCase):
    def test_weights_and_ensemble(self):
        x = train()
        q = x.drop(columns="future").assign(movie="q")
        pred = c.estimates(x, q)
        linear = c.night_time.adjust(
            x[c.cohort.GEOMETRY].to_numpy(),
            q[c.cohort.GEOMETRY].to_numpy(),
            (x.future - x.two).to_numpy(),
            x.movie.to_numpy(),
            None,
        )
        np.testing.assert_allclose(pred["two_geometry"], linear + q.two)
        members = [v for k, v in pred.items() if k.startswith("width_")]
        self.assertEqual(len(members), 9)
        np.testing.assert_allclose(pred[c.PRIMARY], np.mean(members, axis=0))

    def test_no_correction(self):
        x = train()
        x["future"] = x.two
        q = x.drop(columns="future").assign(movie="q")
        for k, p in c.estimates(x, q).items():
            if k != "persistence":
                np.testing.assert_allclose(p, q.two)

    def test_forbidden_queries(self):
        x = train()
        with self.assertRaises(ValueError):
            c.estimates(x, x.assign(movie="q"))
        with self.assertRaises(ValueError):
            c.estimates(x, x.drop(columns="future"))
