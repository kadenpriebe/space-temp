"""Check the proportional correction and the frozen evaluation rules."""

import unittest

import numpy as np
import pandas as pd

from space_temp import night_scale as s


def observations():
    return pd.DataFrame(
        {
            "movie": ["a", "a", "b"],
            "condition": "original",
            "depth_mean": [1.0, 1.0, 1.0],
            "gap_change": [0.0, 0.0, 0.0],
            "two": [0.0, 0.8, 2.0],
            "future": [0.2, 1.6, 1.6],
            "persistence": [0.0, 0.9, 2.1],
        }
    )


class ProportionalTests(unittest.TestCase):
    def test_constant_geometry_has_analytic_solution(self):
        train = observations()
        query = train.drop(columns="future").assign(movie="q")
        pred = s.estimates(train, query)
        # Constant inputs give one common kernel value 1 + amplitude.
        shrink = np.mean([(1 + a) / (1.5 + a) for a in (0.25, 1, 4)])
        weights = np.array([0.25, 0.25, 0.5])
        anchor = query.two.to_numpy()
        res = np.array([0.2, 0.8, -0.4])
        scale = np.array([0.1, 0.8, 2.0])
        for method, source, target in [
            ("proportional", scale, scale),
            ("train_only", scale, 1.0),
            ("predict_only", 1.0, scale),
            ("square_root", np.sqrt(scale), np.sqrt(scale)),
            ("curved", 1.0, 1.0),
        ]:
            expected = anchor + target * shrink * (weights @ (res / source))
            np.testing.assert_allclose(pred[method], expected)

    def test_dependent_geometry_and_shuffle(self):
        train = observations().assign(movie="a", depth_mean=[0.0, 1.0, 2.0])
        query = train.drop(columns="future").assign(movie="q")
        actual = s.estimates(train, query)
        # Solve the equivalent weighted system directly for both target vectors.
        w = np.full(3, 1 / 3)
        z = (np.arange(3) - 1) / np.sqrt(2 / 3)
        scale = np.array([0.1, 0.8, 2.0])
        y = np.array([2.0, 1.0, -0.2])
        perm = np.random.default_rng(5677).permutation(3)
        target = np.c_[y, y[perm]]
        self.assertFalse(np.allclose(actual["proportional"], actual["shuffled"]))
        fitted = []
        for width in (0.75, 1.5, 3.0):
            for a in (0.25, 1.0, 4.0):
                radial = np.exp(-0.5 * ((z[:, None] - z) / width) ** 2)
                k = 1 + np.outer(z, z) + a * radial
                fitted.append(
                    np.linalg.solve(0.5 * np.eye(3) + k * w, (k * w) @ target)
                )
        for name, correction in zip(
            ["proportional", "shuffled"], np.mean(fitted, axis=0).T, strict=True
        ):
            np.testing.assert_allclose(actual[name], query.two + scale * correction)

    def test_floor_counts_include_losses_once(self):
        data = observations().assign(future=[np.nan, 1.6, 1.6])
        counts = s.floor_counts(data).set_index("movie")
        self.assertEqual(counts.forecasts.sum(), 3)
        self.assertEqual(counts.retained.sum(), 2)
        self.assertEqual(counts.floored.sum(), 1)
        self.assertEqual(counts.retained_floored.sum(), 0)
        np.testing.assert_array_equal(s.scale([-1, 0, 0.1, 1]), [0.1, 0.1, 0.1, 1])
        with self.assertRaises(ValueError):
            s.scale([np.nan])

    def test_disallow_evaluation_labels_and_overlapping_movies(self):
        x = observations()
        with self.assertRaises(ValueError):
            s.estimates(x, x.assign(movie="q"))
        with self.assertRaises(ValueError):
            s.estimates(x, x.drop(columns="future"))

    def test_movie_and_track_weights_are_distinct(self):
        frame = pd.DataFrame(
            {
                "split": ["transfer"] * 4,
                "prefix": ["WKS220", "WKS220", "x", "y"],
                "movie": ["a", "b", "c", "d"],
                "condition": ["other", "other", "ablation", "ablation"],
                "date": ["u", "u", "v", "w"],
                "model": [s.PRIMARY] * 4,
                "forecasts": [2, 5, 4, 2],
                "retained": [1, 3, 3, 1],
                "lost": [1, 2, 1, 1],
                "mae": [1.0, 3.0, 1.0, 3.0],
            }
        )
        values = s.summarize(frame).set_index(["evaluation", "weight"]).mae
        self.assertEqual(values["WKS220", "prefix"], 2)
        self.assertEqual(values["WKS220", "movie"], 2)
        self.assertEqual(values["WKS220", "retained"], 2.5)
        self.assertEqual(values["ablation_all", "retained"], 1.5)

    def test_transfer_requires_strict_improvement(self):
        rows = []
        for name, weight, mae in [
            ("movie", "movie", 0.14148),
            ("date", "movie", 0.15136),
            ("ablation_all", "prefix", 0.15),
            ("WKS220", "prefix", 0.14),
        ]:
            for model, value in [
                ("curved", 0.16),
                ("persistence", 0.15),
                ("two", 0.17),
                (s.PRIMARY, mae),
            ]:
                rows.append((name, weight, model, value))
        scores = pd.DataFrame(rows, columns=["evaluation", "weight", "model", "mae"])
        self.assertEqual(s.decision(scores).passed.tolist(), [True, False, False, True])
