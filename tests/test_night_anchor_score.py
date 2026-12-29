import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_anchor as anchor
from space_temp import night_anchor_score as score
from space_temp import night_atlas as atlas
from space_temp import night_atlas_fit as fit
from space_temp import night_spacing as spacing


def fixture(path):
    tab = pd.DataFrame(
        [
            ("source", "a", "development", "1", "A", "promoter"),
            ("test", "b", "held", "2", "B", "protein"),
        ],
        columns=["movie", "symbol", "status", "date", "strain", "fusion"],
    )
    movie = atlas.Movie(
        "test",
        "b",
        50,
        0,
        1,
        np.array(["A", "B"]),
        np.zeros((2, 17, 3)),
        np.zeros((2, 17)),
    )
    history = pd.DataFrame(
        [["test", "b", "held", 50, 100, 80, 2]],
        columns=[
            "movie",
            "gene",
            "status",
            "cutoff",
            "cutoff_n",
            "history5",
            "history17",
        ],
    )
    data = spacing.Prepared(tab, {"test": movie}, {}, history)
    preds = {
        lead: pd.DataFrame(
            [
                ("test", i, "b", 50, 0, 1, lead, *([float(lead)] * len(score.METHODS)))
                for i in movie.ids
            ],
            columns=[*spacing.IDENTITY, *score.METHODS],
        )
        for lead in spacing.LEADS
    }
    cal = pd.DataFrame(
        [(h, m, 0.75) for h in spacing.LEADS for m in anchor.PRIMARY],
        columns=["lead", "method", "radius80"],
    )
    tables = anchor.locks(data, preds, cal, pd.DataFrame({"fold": [1]}))
    for key, df in tables.items():
        df.to_csv(path / f"{key}.csv", index=False, float_format=anchor.FORMAT)
    rows = [
        f"{t}_{name},{name},{t + 50},{t + i},0,0,0,0"
        for t in range(1, 9)
        for i, name in enumerate(("A", "B"))
        if (t, name) != (6, "B")
    ]
    with zipfile.ZipFile(path / "sample.zip", "w") as z:
        z.writestr(
            "CDtest.csv", "cellTime,cell,time,blot,x,y,z,size\n" + "\n".join(rows)
        )
    (path / "roster.csv").write_text("movie,cutoff\ntest,77\n")
    return data, preds, tables


class ScoreTests(unittest.TestCase):
    def test_verify_both_leads_and_calibration_before_resolving(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for key in ("lead4", "lead8", "calibration", "folds"):
                data, preds, tables = fixture(path)
                if key.startswith("lead"):
                    preds[int(key[-1])].loc[0, "anchor"] += 0.1
                else:
                    (path / f"{key}.csv").write_text("")
                with (
                    patch.object(
                        spacing, "outcomes", side_effect=AssertionError("outcome read")
                    ),
                    self.assertRaisesRegex(ValueError, "mismatch"),
                ):
                    score.resolve(path / "sample.zip", data, preds, tables, path)

    def test_attrition_coverage_and_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            data, preds, tables = fixture(path)
            with patch.object(fit, "ROSTER", path / "roster.csv"):
                records, windows = score.resolve(
                    path / "sample.zip", data, preds, tables, path
                )
            self.assertEqual(windows.gap_frames[0], 2)
            stats = score.summarize(records, windows, tables["calibration"])
            r = stats["retention"].set_index("case")
            self.assertEqual(r.loc["four", "scored"], 2)
            self.assertEqual(r.loc["eight", "scored"], 1)
            self.assertEqual(r.loc["four_common", "excluded_other_lead"], 1)
            c = stats["coverage"].set_index(["case", "method"])
            self.assertEqual(c.loc[("four", "anchor"), "bias"], -0.5)
            self.assertEqual(c.loc[("four", "anchor"), "coverage"], 0.5)
            self.assertEqual(c.loc[("eight", "anchor"), "coverage"], 1.0)
            self.assertTrue(stats["decision"].decision.eq("inconclusive").all())
            with self.assertRaises(ValueError):
                score.summarize(records.iloc[1:], windows, tables["calibration"])

    def test_window_overlap_is_inclusive(self):
        frame = pd.DataFrame(
            {
                "status": "held",
                "movie": list("abcd"),
                "gene": list("abcd"),
                "cutoff": [50] * 4,
            }
        )
        old = pd.DataFrame({"movie": list("abcd"), "cutoff": [70, 74, 75, 82]})
        x = score.overlap(frame, old)
        self.assertEqual(x.overlap_frames.tolist(), [5, 1, 0, 0])
        self.assertEqual(x.gap_frames.tolist(), [0, 0, 0, 7])

    def test_recovery_and_robustness_need_fraction_ratio_and_coverage(self):
        n = 30
        df = pd.DataFrame(
            {
                "snapshot": np.ones(n),
                "anchor": 0.91,
                "dense": 0.9,
                "wide": 1.0,
                "close": 1.0,
                "recent4": 1.0,
                "cal_anchor": 0.91,
                "cal_snapshot": 1.0,
                "cal_dense": 0.9,
            }
        )
        groups = {i: i // 2 for i in df.index}
        raw = score.decisions(df, groups)
        self.assertEqual(raw["decision"], "pass")
        self.assertEqual(raw["robust"], "pass")
        self.assertEqual(raw["date_blocks"], 15)
        self.assertEqual(raw["timing"], "pass")
        self.assertAlmostEqual(raw["ratio_upper95"], 0.91 / 0.9)
        self.assertAlmostEqual(raw["recovery"], 0.9)
        df["cal_anchor"] = 0.99
        self.assertEqual(score.decisions(df, groups)["robust"], "miss")
        df["anchor"] = 0.919
        self.assertEqual(score.decisions(df, groups)["decision"], "miss")
        df["dense"] = 0.94
        df["anchor"] = 0.955
        self.assertEqual(score.decisions(df, groups)["decision"], "miss")
        df["dense"] = 0.96
        self.assertEqual(score.decisions(df, groups)["decision"], "inconclusive")
        self.assertEqual(
            score.decisions(df.iloc[:-1], groups)["timing"], "inconclusive"
        )
        df["dense"] = 0.9
        df["anchor"] = [0.7] * 17 + [1.01] * 13
        self.assertEqual(score.decisions(df, groups)["decision"], "miss")
        self.assertEqual(score.timing(df), "miss")

    def test_bounds_and_unobserved_names(self):
        frame = pd.DataFrame({k: np.arange(3, dtype=float) for k in score.METHODS})
        frame["anchor"] = [1.0, 3.0, 4.0]
        frame["snapshot"] = [4.0, 5.0, 6.0]
        frame["dense"] = [3.0, 5.0, 1.0]
        out = spacing.Outcome(
            np.array([1.0, np.nan, np.nan]), np.array([True, True, False])
        )
        radii = {k: 0.1 for k in anchor.PRIMARY}
        row = score.errors(frame, out, radii)
        self.assertEqual(row["continuous"], 2)
        self.assertEqual(row["nonfinite"], 1)
        self.assertEqual(row["scored"], 1)
        for values in ([1, 50, -40], [1, -100, 300], [1, 1, 1]):
            for name in ["dense", "snapshot"]:
                hypothetical = (
                    abs(frame[name] - values) - abs(frame.anchor - values)
                ).mean()
                self.assertLessEqual(row[name + "_low"], hypothetical)
                self.assertGreaterEqual(row[name + "_high"], hypothetical)
        missing = spacing.Outcome(np.full(3, np.nan), np.zeros(3, dtype=bool))
        absent = score.errors(frame, missing, radii)
        self.assertTrue(np.isnan(absent["dense"]))
        self.assertLess(absent["snapshot_low"], 0)
        self.assertGreater(absent["snapshot_high"], 0)


if __name__ == "__main__":
    unittest.main()
