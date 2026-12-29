import unittest

import numpy as np
import pandas as pd

from space_temp import night_support as support


def tracks(movie, depths):
    return pd.DataFrame(
        {
            "movie": movie,
            "two": 1.0,
            "persistence": 1.2,
            "depth_mean": depths,
            "gap_change": 0.0,
        }
    )


class SupportTest(unittest.TestCase):
    def setUp(self):
        self.train = tracks("A", [0.0, 1.0, 2.0, 3.0]).assign(future=1.5)
        self.query = tracks("B", [0.0, 1.0, 3.0, 10.0])

    def test_excludes_self_in_training_and_uses_third_neighbor(self):
        # For four samples the farthest other distance is 3, 2, 2, 3.
        # The query at 10 has training neighbors at distances 7,8,9,10.
        np.testing.assert_allclose(
            support.distance_ratio(self.train, self.query), [2 / 3, 1 / 3, 2 / 3, 3.0]
        )
        values, w = support.estimates(self.train, self.query)
        np.testing.assert_allclose(w, [1.0, 1.0, 1.0, 1 / 9])
        self.assertAlmostEqual(values["hard_cutoff"][-1], 1.0)
        np.testing.assert_allclose(
            values[support.PRIMARY] - 1, w * (values["curved"] - 1)
        )
        np.testing.assert_allclose(
            values["movie_weight"] - 1, w.mean() * (values["curved"] - 1)
        )
        np.testing.assert_allclose(
            values["rotated"] - 1, np.roll(w, 1) * (values["curved"] - 1)
        )

    def test_radius_does_not_use_other_queries_or_training_outcomes(self):
        one = support.distance_ratio(
            self.train.iloc[::-1].assign(future=np.nan), self.query.tail(1)
        )
        self.assertAlmostEqual(one.item(), 3.0)
        w = support.estimates(self.train, self.query.tail(1))[1]
        self.assertAlmostEqual(w.item(), 1 / 9)

    def test_duplicates_and_unseen_geometry(self):
        a = self.train.assign(depth_mean=0)
        weights = support.estimates(a, self.query)[1]
        self.assertTrue(np.isfinite(weights).all())
        self.assertEqual(weights[0], 1.0)
        self.assertLess(weights[-1], 1e-12)

    def test_no_query_labels_or_overlapping_movies(self):
        for q in (
            self.query.assign(future=np.nan),
            self.query.assign(movie="A"),
            self.query.assign(depth_mean=np.inf),
        ):
            with self.assertRaises(ValueError):
                support.estimates(self.train, q)
        with self.assertRaises(ValueError):
            support.estimates(self.train.head(3), self.query)

    def test_weights_derived_before_lost_cases_are_removed(self):
        sets = []
        for i, label in enumerate("ABC"):
            movie = tracks(label, [0.0, 1.0, 2.0, 3.0, 20.0]).assign(
                condition="original",
                prefix=label,
                date=str(i),
                future=[1.5, 1.5, 1.5, 1.5, np.nan],
            )
            sets.append(movie)
        frame = pd.concat(sets, ignore_index=True)
        folds, info = support.fit(frame)
        self.assertTrue((info.forecasts == 5).all())
        self.assertTrue((info.retained == 4).all())
        self.assertTrue((info.reduced == 1).all())
        self.assertTrue((info.reduced_retained == 0).all())
        self.assertTrue((info.mean_weight < info.retained_mean_weight).all())
        self.assertEqual(len(folds), 6 * 8)
