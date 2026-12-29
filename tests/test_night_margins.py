"""Synthetic checks for the fixed-margin control and the directed-pair scores."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from space_temp import night_margins as task
from space_temp.transfer import ranks


class MarginTests(unittest.TestCase):
    def test_different_partner_assignments_identical_abundance(self):
        first = np.array([[[4, 2], [1, 3]]])
        second = np.array([[[2, 4], [3, 1]]])
        for table in (first, second):
            np.testing.assert_allclose(task.abundance(table, [0, 1]), [[1.1, 0.9]])
        self.assertFalse(np.array_equal(first, second))
        with self.assertRaisesRegex(ValueError, "empty"):
            task.abundance(first * 0, [0])

    def test_directed_layout_and_aliases(self):
        labels = [
            "CD29_B:CD40_B",
            "VCAM1_B:CD279_B",
            "CD40_A:CD40_B",
            "CD279_A:CD279_B",
            "HLADPRQ_A:CD279_B",
            "CD40_B:CD40_A",
        ]
        markers, order = task.layout(labels)
        self.assertEqual(markers, ["CD40", "PD1"])
        self.assertEqual(order, [2, 1, 0, 3])
        for broken in (labels[1:], labels + [labels[0]]):
            with self.assertRaisesRegex(ValueError, "directed"):
                task.layout(broken)

    def test_randomization_preserves_each_margin_and_all_targets(self):
        rng = np.random.default_rng(483)
        data = rng.integers(0, 12, size=(12, 8, 8))
        data[:, 3] = 0
        alt = task.randomize(data, np.random.default_rng(17))
        again = task.randomize(data, np.random.default_rng(17))
        self.assertFalse(np.array_equal(data, alt))
        np.testing.assert_array_equal(alt, again)
        for axis in (1, 2):
            np.testing.assert_array_equal(data.sum(axis), alt.sum(axis))
        np.testing.assert_array_equal(
            task.abundance(data, range(8)), task.abundance(alt, range(8))
        )

    def test_56_distinct_pairs_and_matched_bins(self):
        data = np.arange(1, 129).reshape(2, 8, 8)
        alt = task.randomize(data, np.random.default_rng(11))
        outputs, strata = task.pair_targets(data, alt, range(8))
        self.assertEqual(len(set(task.PAIRS)), 56)
        self.assertTrue(all(i != j for i, j in task.PAIRS))
        self.assertEqual(strata.shape, (2, 56))
        self.assertTrue(np.all((strata >= 0) & (strata < 100)))
        for source, table in (("observed", data), ("randomized", alt)):
            expected = table[:, 0, 1] / data.sum(axis=(1, 2))
            np.testing.assert_allclose(outputs[source]["frequency"][:, 0], expected)
            reverse = task.PAIRS.index(task.PAIRS[0][::-1])
            expected = table[:, 1, 0] / data.sum(axis=(1, 2))
            np.testing.assert_allclose(
                outputs[source]["frequency"][:, reverse], expected
            )

    def test_discrete_probability_interval(self):
        k = np.arange(5)
        left, mass = task.percentile(k, 10, 4, 6)
        self.assertAlmostEqual(mass.sum(), 1)
        np.testing.assert_allclose(left + mass, hypergeom.cdf(k, 10, 4, 6))
        self.assertEqual(left[0], 0)
        self.assertAlmostEqual(left[-1] + mass[-1], 1)

    def test_strata_do_not_cross_pair_columns(self):
        v = np.array([[1, 2], [5, 4], [2, 6]], float)
        g = np.array([[1, 2], [1, 3], [4, 2]])
        np.testing.assert_allclose(task.demean(v, g), [[-2, -2], [2, 0], [0, 2]])
        with self.assertRaisesRegex(ValueError, "groups"):
            task.demean(v, g + 100)
        with self.assertRaisesRegex(ValueError, "Constant"):
            task.correlate(v, v * 0)

    def test_prediction_does_not_use_held_out_donor(self):
        rng = np.random.default_rng(2022)
        donors = {"A1": "A+B", "B1": "A+B", "D1": "D"}
        maps = {
            s: task.features(rng.normal(size=(70, 2)), rng.normal(size=(70, 22)))
            for s in donors
        }
        truth = {s: ranks(rng.normal(size=(70, 8))) for s in donors}

        def predict(y):
            return {
                (model, name): pred
                for model, name, pred in task.forecasts(maps, donors, y)
            }

        first = predict(truth)
        replaced = predict({**truth, "A1": -truth["A1"], "B1": -truth["B1"]})
        for model in task.MODELS:
            for name in ["A1", "B1"]:
                np.testing.assert_array_equal(first[model, name], replaced[model, name])
            self.assertFalse(np.array_equal(first[model, "D1"], replaced[model, "D1"]))

    def test_donor_and_tie_averaging(self):
        rows = []
        for donor, section, base in [
            ("A+B", "A1", 0.0),
            ("A+B", "B1", 0.2),
            ("D", "D1", 0.7),
        ]:
            for metric in ("abundance", "percentile"):
                for draw in range(1 if metric == "abundance" else 2):
                    rows.append(
                        {
                            "donor": donor,
                            "section": section,
                            "draw": draw,
                            "metric": metric,
                            "target": "toy",
                            "source": "observed",
                            "model": "local",
                            "rho": base + 0.2 * draw,
                            "within": base - 0.2 * draw,
                        }
                    )
        tables = task.summarize(pd.DataFrame(rows))
        self.assertAlmostEqual(tables["abundance"].rho.iloc[0], 0.4)
        self.assertAlmostEqual(tables["summary"].rho.iloc[0], 0.5)
        self.assertAlmostEqual(tables["summary"].within.iloc[0], 0.3)

    def test_nonmatching_target_fails_before_reporting(self):
        rng = np.random.default_rng(928)
        table = rng.integers(1, 5, size=(5, 8, 8))
        field = type("Example", (), {"name": "test", "y": np.zeros((5, 8))})
        with (
            patch.object(task, "counts", return_value=(table, range(8))),
            self.assertRaisesRegex(ValueError, "abundance"),
        ):
            task.prepare(None, field, rng)
