"""Test that no outcome, availability or unpurchased signal affects a decision."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from space_temp import night_revisit_score as sc


def fake():
    m = SimpleNamespace(movie="m", gene="g", ids=np.arange(20), x=np.zeros((20, 3)))
    net = torch.nn.Linear(5, 1)
    torch.nn.init.zeros_(net.weight)
    torch.nn.init.zeros_(net.bias)
    order = {s: np.arange(20) for s in sc.r.CANDIDATES}
    return m, np.zeros(20), order, [net]


class RevisitScoreTests(unittest.TestCase):
    def test_lock_blocks_open(self):
        with (
            patch.object(sc, "check", side_effect=ValueError("no lock")),
            patch.object(sc.zipfile, "ZipFile") as f,
        ):
            with self.assertRaisesRegex(ValueError, "no lock"):
                sc.resolve("data", None)
            f.assert_not_called()

    def test_lost_attempt_and_no_unbought_input(self):
        data = fake()
        new = np.arange(20, dtype=float)
        new[1] = np.nan
        first = sc.observed(*data, new)[2]
        self.assertEqual(first["learned_available"], 4)
        self.assertEqual(first["attempts"], 5)
        new[5:] += 999
        second = sc.observed(*data, new)[2]
        np.testing.assert_array_equal(first["learned"], second["learned"])
        self.assertEqual(first["learned"][1], 0.0)
        self.assertEqual(first["learned"][5], 0.0)
        self.assertEqual(first["misassigned"][1], 0.0)
        np.testing.assert_array_equal(
            np.sort(first["misassigned"]), np.sort(first["learned"])
        )

    def test_random_expectation(self):
        data = fake()
        new = np.arange(20, dtype=float) - 4
        rows = sc.observed(*data, new)
        y = np.sin(new)
        y[0] = np.nan
        result = sc.losses(data[0], [rows[1]], y)[0]
        errors = []
        for selected in itertools.combinations(range(20), 2):
            p = np.zeros(20)
            p[list(selected)] = new[list(selected)]
            errors.append(np.nanmean(np.abs(p - y)))
        self.assertAlmostEqual(result["random"], np.mean(errors))

    def test_thresholds(self):
        data = fake()
        readings = np.zeros(20)
        readings[:5] = 1
        rows = sc.observed(*data, readings)
        y = np.ones(20)
        frame = pd.DataFrame(sc.losses(data[0], rows, y))
        frame[["coverage", "contrast", "bright"]] = 0.95
        output = sc.summarize(frame)["summary"]
        self.assertEqual(output.loc[output.budget.eq(25), "primary"].item(), "pass")
        self.assertEqual(
            output.loc[output.budget.eq(25), "fraction_captured"].item(), 1.0
        )
        frame["coverage"] = frame["learned"]
        output = sc.summarize(frame)["summary"]
        self.assertEqual(output.loc[output.budget.eq(25), "primary"].item(), "miss")
