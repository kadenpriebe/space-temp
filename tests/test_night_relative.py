"""The relative geometry model must see the entire roster before follow-up."""

import unittest

import numpy as np
import pandas as pd
from scipy.special import ndtri

from space_temp import night_relative as r


def sample():
    return pd.DataFrame(
        {
            "movie": ["a"] * 4 + ["b"] * 3,
            "depth_mean": [2, 4, 6, 4, 11, 12, 20],
            "gap_change": [0, 0, 0, 0, 3, 1, 2],
            "two": [0.5, 1, 2, 3, 4, 1, 2],
            "persistence": [2, 1, 2, 3, 4, 1, 2],
            "future": [3, np.nan, 1, 2, 3, 4, np.nan],
        }
    )


class TestRelative(unittest.TestCase):
    def test_ties_and_lost_tracks(self):
        x = sample()
        a = r.prepare(x)
        np.testing.assert_allclose(
            a.rank_depth_mean[:4], ndtri([0.125, 0.5, 0.875, 0.5])
        )
        np.testing.assert_allclose(a.rank_gap_change[:4], 0)
        np.testing.assert_allclose(a.z_gap_change[:4], 0)
        with self.assertRaises(ValueError):
            r.local(x)
        self.assertTrue(
            a.drop(columns="future").equals(
                r.prepare(x.fillna(1)).drop(columns="future")
            )
        )

    def test_rank_forecasts_invariant_to_monotone_rescaling(self):
        x = sample()

        def predict(frame):
            data = r.prepare(frame)
            return r.estimates(
                data[data.movie.eq("a")].dropna(),
                data[data.movie.eq("b")].drop(columns="future"),
            )

        before = predict(x)
        x.loc[x.movie.eq("b"), "depth_mean"] **= 2
        x.loc[x.movie.eq("b"), "gap_change"] *= 12
        after = predict(x)
        np.testing.assert_allclose(before["relative"], after["relative"])
        self.assertFalse(np.allclose(before["curved"], after["curved"]))

    def test_future_and_group_exclusion(self):
        train = r.prepare(sample()).iloc[:4].dropna()
        for query in [train, train.drop(columns="future")]:
            with self.assertRaises(ValueError):
                r.estimates(train, query)

    def test_transfer_requires_every_weight(self):
        data = pd.DataFrame(
            {
                "evaluation": ["movie", "date"] + ["ablation_all"] * 3,
                "weight": ["movie", "movie", "date", "prefix", "retained"],
                "relative": [0.14] * 5,
                "two": [0.18] * 4 + [0.12],
                "curved": [0.17] * 5,
                "persistence": [0.15] * 5,
            }
        )
        long = data.melt(
            id_vars=["evaluation", "weight"], var_name="model", value_name="mae"
        )
        result = r.decisions(long)
        self.assertTrue(result["original"])
        self.assertFalse(result["transfer"])
        self.assertTrue(result["also_beats_current"])
        with self.assertRaises(ValueError):
            r.decisions(long[long.weight != "retained"])


if __name__ == "__main__":
    unittest.main()
