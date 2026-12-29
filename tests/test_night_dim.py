"""Check the timing, selection, missing tracks and decision logic of the EPIC replay."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_dim as d


def example():
    field = SimpleNamespace(
        movie="test",
        gene="gene",
        ids=np.array(list("abcdefghij")),
        start=np.arange(10, 0, -1, dtype=float),
        x=np.zeros((10, 2)),
    )
    order = {name: np.arange(10) for name in d.r.CANDIDATES}
    order["contrast"] = np.array([1, 3, 0, 8, 4, 2, 6, 7, 9, 5])
    return field, order


class DimTests(unittest.TestCase):
    def test_cutoff_tie_uses_names_and_finite_pool(self):
        ids = np.array(list("bigacdfeh"))
        signal = np.array([8, 10, 8, 8, np.nan, 1, 2, 3, 4])
        high, tie = d.top_quarter(signal, ids)
        self.assertTrue(tie)
        self.assertEqual(set(ids[high]), {"a", "i"})
        signal[7] = np.nan
        high, tie = d.top_quarter(signal, ids)
        self.assertFalse(tie)
        self.assertEqual(set(ids[high]), {"i"})
        high, tie = d.top_quarter(np.full(len(ids), np.nan), ids)
        self.assertFalse(high.any())
        self.assertFalse(tie)

    def test_fixed_budget_before_availability(self):
        field, order = example()
        picks = d.plans(field, order)
        self.assertEqual(np.flatnonzero(picks[d.NEW]).tolist(), [3, 8])
        self.assertFalse((picks["bright"] & picks[d.NEW]).any())
        repeat = np.arange(1.0, 11.0)
        repeat[8] = np.nan
        with patch.object(d.r, "predict", side_effect=lambda _, x: np.zeros(len(x))):
            pred = d.forecasts(field, np.zeros(10), picks, None, repeat)
            altered = repeat.copy()
            altered[~picks[d.NEW]] += 100
            other = d.forecasts(field, np.zeros(10), picks, None, altered)
        np.testing.assert_array_equal(other[d.NEW], pred[d.NEW])
        self.assertEqual(np.flatnonzero(pred[d.NEW]).tolist(), [3])
        truth = np.array([1, 4, 2, 7, 5, 6, 3, np.nan, np.nan, np.nan])
        coverage, attempts, rows = d.score_movie(field, picks, pred, repeat, truth)
        self.assertEqual(coverage["scored"], 7)
        self.assertEqual(coverage["lower_scored"], 5)
        self.assertEqual(coverage["start_high"], 2)
        self.assertEqual(coverage["final_high"], 1)
        self.assertEqual(coverage["entrants"], 1)
        tried = pd.DataFrame(attempts).set_index("method").loc[d.NEW]
        self.assertEqual(tried.attempted, 2)
        self.assertEqual(tried.available, 1)
        result = pd.DataFrame(rows).set_index(["group", "method"])
        self.assertEqual(result.loc[("entrants", d.NEW), "mae"], 3)
        self.assertEqual(result.loc[("entrants", "bright"), "share"], 0)
        self.assertEqual(result.loc[("entrants", "bright"), "mae"], 7)

    def test_invalid_orders_rejected(self):
        field, order = example()
        with self.assertRaises(ValueError):
            d.plans(field, {**order, "contrast": np.zeros(10, dtype=int)})
        with self.assertRaises(ValueError):
            d.plans(field, {**order, "bright": np.arange(10)[::-1]})
        with self.assertRaises(ValueError):
            d.plans(field, {})

    def test_verification_is_required_before_follow_up(self):
        with (
            patch.object(d.r, "prepare", return_value=None),
            patch.object(d.prior, "check", side_effect=ValueError("stale decisions")),
            patch.object(d, "resolve") as resolve,
        ):
            with self.assertRaisesRegex(ValueError, "stale decisions"):
                d.run("archive")
            resolve.assert_not_called()

    def test_original_movie_error_or_count_change_stops_run(self):
        field, order = example()
        picks = d.plans(field, order)
        pred = {method: np.zeros(10) for method in picks}
        coverage, attempts, rows = d.score_movie(
            field, picks, pred, np.zeros(10), np.ones(10)
        )
        tables = (pd.DataFrame([coverage]), pd.DataFrame(attempts), pd.DataFrame(rows))
        reference = pd.DataFrame(
            [
                dict(
                    movie="test",
                    gene="gene",
                    budget=25,
                    start_n=10,
                    scored=10,
                    attempted=2,
                    selected_scored=2,
                    available=2,
                    **dict.fromkeys(d.ORIGINAL, 1.0),
                )
            ]
        )
        with patch.object(d.pd, "read_csv", return_value=reference):
            d.verify(*tables)
            for column in ("contrast", "selected_scored"):
                reference.loc[0, column] += 1
                with self.assertRaisesRegex(ValueError, "scores or counts"):
                    d.verify(*tables)
                reference.loc[0, column] -= 1

    def test_exact_uniform_expectation_averages_errors(self):
        field, order = example()
        picks = d.plans(field, order)
        truth = np.arange(10, dtype=float)
        truth[7] = np.nan
        repeat = np.arange(10, dtype=float) + 4
        base = np.arange(10, dtype=float) - 1
        pred = {key: np.where(use, repeat, base) for key, use in picks.items()}
        _, _, rows = d.score_movie(field, picks, pred, repeat, truth)
        result = pd.DataFrame(rows).set_index(["group", "method"])
        indices = np.array([8, 9])
        for method, pool in (("random", range(10)), (d.MATCHED, range(2, 10))):
            scores = []
            overall = []
            for choice in itertools.combinations(pool, 2):
                selected = np.isin(indices, choice)
                p = np.where(selected, repeat[indices], base[indices])
                scores.append(abs(p - truth[indices]).mean())
                all_pred = np.where(np.isin(np.arange(10), choice), repeat, base)
                overall.append(np.nanmean(abs(all_pred - truth)))
            self.assertAlmostEqual(
                result.loc[("entrants", method), "mae"], np.mean(scores)
            )
            self.assertAlmostEqual(result.loc[("all", method), "mae"], np.mean(overall))
            self.assertAlmostEqual(
                result.loc[("entrants", method), "share"], 2 / len(pool)
            )

    def test_posthoc_drops_a_reporter_and_ignores_empty_groups(self):
        rows = []
        for gene, score in zip("abc", [5.0, 7.0, np.nan], strict=True):
            for method, value in zip(
                ["none", d.NEW, "random", d.MATCHED],
                [10.0, score, 8.0, 6.0],
                strict=True,
            ):
                rows.append(
                    {
                        "gene": gene,
                        "group": "entrants",
                        "method": method,
                        "mae": value if gene != "c" else np.nan,
                    }
                )
        result = d.sensitivity(pd.DataFrame(rows)).set_index("omitted")
        self.assertEqual(set(result.index), {"(none)", "a", "b"})
        self.assertEqual(result.loc["(none)", "wins_random"], 2)
        self.assertEqual(result.loc["(none)", "wins_lower_random"], 1)
        self.assertAlmostEqual(result.loc["(none)", "gain_over_random"], 0.2)
        self.assertAlmostEqual(result.loc["a", "gain_over_lower_random"], -0.1)
        self.assertAlmostEqual(result.loc["b", "gain_over_lower_random"], 0.1)

    def test_equal_movie_then_reporter_weights_and_empty_groups(self):
        frame = pd.DataFrame(
            {
                "gene": ["a", "a", "a", "b", "c"],
                "movie": list("ABCDE"),
                "group": "entrants",
                "method": "random",
                "mae": [1.0, 3.0, np.nan, 8.0, np.nan],
                "share": [0.0, 1.0, np.nan, 1.0, np.nan],
                "scored": [20, 1, 0, 2, 0],
                "selected": [0, 1, 0, 2, 0],
                "obtained": [0, 1, 0, 2, 0],
            }
        )
        genes, summary = d.summarize(frame)
        self.assertTrue(genes.loc[genes.gene.eq("c"), "mae"].isna().all())
        row = summary.iloc[0]
        self.assertEqual(row.scored, 23)
        self.assertEqual(row.movies_empty, 2)
        self.assertEqual(row.genes_empty, 1)
        self.assertEqual(row.genes_scored, 2)
        self.assertEqual(row.mae, 5)
        self.assertEqual(row.share, 0.75)
        with self.assertRaises(ValueError):
            d.summarize(pd.concat([frame, frame.iloc[:1]]))

    def test_entrant_and_overall_decisions_are_separate(self):
        frame = pd.DataFrame(
            {
                "group": ["entrants"] * 4 + ["all"] * 2,
                "method": ["none", "bright", "random", d.NEW, "bright", d.NEW],
                "genes_scored": 4,
                "wins_random": 3,
                "mae": [100.0, 100.0, 91.0, 90.0, 1.0, 1.02],
            }
        )
        first = d.decision(frame).iloc[0]
        self.assertEqual((first.entrant_test, first.close_overall), ("pass", "miss"))
        frame.loc[3, "wins_random"] = 2
        frame.loc[5, "mae"] = 1.01
        second = d.decision(frame).iloc[0]
        self.assertEqual((second.entrant_test, second.close_overall), ("miss", "pass"))
        frame.loc[3, "wins_random"] = 3
        frame.loc[2, "mae"] = 90.99
        self.assertEqual(d.decision(frame).entrant_test.item(), "miss")
        frame["genes_scored"] = 0
        self.assertEqual(d.decision(frame).entrant_test.item(), "inconclusive")
