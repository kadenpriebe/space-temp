import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_atlas as atlas
from space_temp import night_spacing as spacing
from space_temp import night_spacing_score as score


def mock_data():
    roster = pd.DataFrame(
        [
            ("x", "one", "development", "a", "01", "promoter"),
            ("y", "two", "held", "b", "02", "promoter"),
        ],
        columns=["movie", "symbol", "status", "strain", "date", "fusion"],
    )
    movie = atlas.Movie(
        "y",
        "two",
        20,
        0,
        1,
        np.array(["A", "B"]),
        np.zeros((2, 17, 3)),
        np.zeros((2, 17)),
    )
    history = pd.DataFrame(
        [{"movie": "y", "cutoff_n": 5, "history5": 4, "history17": 2}]
    )
    data = spacing.Prepared(roster, {"y": movie}, {}, history)
    predictions = {
        lead: pd.DataFrame(
            [
                (
                    "y",
                    cell,
                    "two",
                    20,
                    0,
                    1,
                    lead,
                    *([float(lead)] * len(score.METHODS)),
                )
                for cell in movie.ids
            ],
            columns=[*spacing.IDENTITY, *score.METHODS],
        )
        for lead in spacing.LEADS
    }
    return data, predictions


def archive_and_lock(path, data, pred):
    rows = [
        f"{t}_{name},{name},{t + 20},{t + i},0,0,0,0"
        for t in range(1, 9)
        for i, name in enumerate(("A", "B"))
        if (t, name) != (6, "B")
    ]
    with zipfile.ZipFile(path / "archive.zip", "w") as archive:
        archive.writestr(
            "CDy.csv", "cellTime,cell,time,blot,x,y,z,size\n" + "\n".join(rows)
        )
    for key, frame in spacing.locks(data, pred).items():
        frame.to_csv(path / f"{key}.csv", index=False)


class ScoreTests(unittest.TestCase):
    def test_broken_either_lock_prevents_reading_either_lead(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for lead in spacing.LEADS:
                data, pred = mock_data()
                archive_and_lock(root, data, pred)
                pred[lead].loc[0, "moments_wide"] += 0.001
                with (
                    patch.object(
                        spacing,
                        "outcomes",
                        side_effect=AssertionError("read held values"),
                    ),
                    self.assertRaisesRegex(ValueError, "lock mismatch"),
                ):
                    score.resolve(root / "archive.zip", data, pred, root)

    def test_longer_lead_and_common_survivors(self):
        data, pred = mock_data()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_and_lock(root, data, pred)
            df = score.resolve(root / "archive.zip", data, pred, root)
        x = df.set_index("case")
        self.assertEqual(x.loc["four", "scored"], 2)
        self.assertEqual(x.loc["eight", "scored"], 1)
        self.assertEqual(x.loc["four_common", "excluded_other_lead"], 1)
        self.assertEqual(x.loc["four", "moments_close"], 0.5)
        self.assertEqual(x.loc["eight", "moments_close"], 0.0)
        self.assertEqual(x.loc["four_common", "moments_close"], 0.0)
        self.assertEqual(x.loc["transfer", "moments_close"], 4.0)
        tables = score.tables(df)
        self.assertTrue(tables["decision"].both.eq("inconclusive").all())
        self.assertEqual(len(tables["summary"]), 5 * len(score.METHODS))
        with self.assertRaises(ValueError):
            score.tables(df.iloc[1:])

    def test_missing_track_bounds_hold_for_arbitrary_signed_outcomes(self):
        pred = pd.DataFrame({m: np.zeros(5) for m in score.METHODS})
        pred[score.CLOSE] = [1, 2, 3, 4, 5]
        pred[score.WIDE] = [4, 3, 2, 1, 0]
        out = spacing.Outcome(
            np.array([1.5, 0, np.nan, np.nan, np.nan]),
            np.array([True, True, True, False, False]),
        )
        row = score.errors(pred, out)
        self.assertEqual(row["scored"], 2)
        self.assertEqual(row["continuous"], 3)
        self.assertEqual(row["nonfinite"], 1)
        self.assertAlmostEqual(row[score.CLOSE], 1.25)
        for value in (-1000, -1, 1, 5, 1000):
            y = np.nan_to_num(out.y, nan=value)
            gain = np.mean(np.abs(pred[score.WIDE] - y) - np.abs(pred[score.CLOSE] - y))
            self.assertLessEqual(row["gain_low"], gain)
            self.assertGreaterEqual(row["gain_high"], gain)
        absent = score.errors(
            pred, spacing.Outcome(np.full(5, np.nan), np.zeros(5, dtype=bool))
        )
        self.assertTrue(np.isnan(absent[score.CLOSE]))
        self.assertLess(absent["gain_low"], 0)
        self.assertGreater(absent["gain_high"], 0)

    def test_equal_movie_weight_and_lost_movie(self):
        rows = []
        for gene, n, mae in [
            ("u", 1, 0.2),
            ("u", 10, 0.8),
            ("u", 0, np.nan),
            ("v", 20, 0.3),
        ]:
            rows.append(
                {
                    "gene": gene,
                    "gain_low": -1.0,
                    "gain_high": 1.0,
                    **{key: max(1, n) for key in score.COUNTS},
                    "scored": n,
                    **{m: mae for m in score.METHODS},
                }
            )
        genes = score.by_gene(pd.DataFrame(rows))
        self.assertAlmostEqual(genes.loc["u", score.CLOSE], 0.5)
        self.assertEqual(genes.loc["u", "movies_scored"], 2)
        self.assertEqual(genes.loc["u", "forecast_n"], 12)
        self.assertEqual(genes.loc["u", "scored"], 11)
        self.assertAlmostEqual(genes[score.WIDE].mean(), 0.4)

    def test_gate_requires_threshold_and_wins_and_all_genes(self):
        frame = pd.DataFrame(
            {
                "scored": np.ones(30),
                score.WIDE: np.ones(30),
                score.CLOSE: [0.9] * 18 + [1.0] * 12,
            }
        )
        groups = {i: i // 2 for i in range(30)}

        def check():
            return score.comparison(frame, groups, score.CLOSE, score.WIDE, True)

        self.assertEqual(check()["result"], "pass")
        self.assertEqual(check()["wins"], 18)
        self.assertEqual(check()["date_blocks"], 15)
        frame.loc[0, score.CLOSE] = 1.0
        self.assertEqual(check()["result"], "miss")
        frame[score.CLOSE] = 0.995
        self.assertEqual(check()["result"], "miss")
        frame[score.CLOSE] = 0.95
        frame.loc[0, "scored"] = 0
        self.assertEqual(check()["result"], "inconclusive")
        frame["scored"] = 0
        self.assertEqual(check()["result"], "inconclusive")

    def test_order_needs_both_controls_at_both_leads(self):
        records = pd.DataFrame(
            [(k, m, "pass") for k in score.CASES for m in score.PRIMARY],
            columns=["case", "contrast", "result"],
        )
        records.loc[
            (records.case == "eight") & (records.contrast == "order_scrambled"),
            "result",
        ] = "miss"
        records.loc[
            (records.case == "four_common") & (records.contrast == "close"), "result"
        ] = "miss"
        result = score.decisions(records).set_index("claim")
        self.assertEqual(result.loc["order", "four"], "pass")
        self.assertEqual(result.loc["order", "both"], "miss")
        self.assertEqual(result.loc["close", "both"], "pass")


if __name__ == "__main__":
    unittest.main()
