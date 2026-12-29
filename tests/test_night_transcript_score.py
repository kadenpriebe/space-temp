"""Require all frozen predictions and all test groups before scoring RNA."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from space_temp import night_transcript_score as s


class TestTranscriptScore(unittest.TestCase):
    def grid(self):
        return pd.DataFrame(
            {
                "ordered": [0.14] * 4,
                "current": [0.16, 0.08, 0.08, 0.08],
                "reassigned": [0.10] * 4,
                "sorted": [0.09] * 4,
                "summary": [0.11] * 4,
            },
            index=pd.Index([5, 6, 8, 10], name="prefix"),
        )

    def decide(self, table):
        detail = table.reset_index().melt(
            id_vars="prefix", var_name="method", value_name="rho"
        )
        return s.decisions(table.mean(), detail).iloc[0]

    def test_require_both_contrasts_and_every_swap(self):
        df = self.grid()
        self.assertTrue(self.decide(df).timing)
        for col in ("sorted", "summary", "reassigned"):
            revised = df.copy()
            revised[col] = 0.14
            r = self.decide(revised)
            self.assertTrue(r.primary)
            self.assertFalse(r.timing)
        with self.assertRaises(ValueError):
            self.decide(df.iloc[1:])

    def test_require_absolute_level_gain_and_consistency(self):
        for col, values in [
            ("current", [0.12] * 4),
            ("current", [0.14, 0.14, 0, 0]),
            ("ordered", [0.09] * 4),
        ]:
            df = self.grid()
            df[col] = values
            self.assertFalse(self.decide(df).primary)

    def test_corrupt_lock_stops_before_reading_reserved_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            df = self.grid().reset_index()
            df.to_csv(path / "forecasts.csv", index=False, float_format="%.9f")
            s.check(path, {"forecasts": df})
            df.iloc[0, 1] += 0.001
            with (
                patch.object(
                    s.model,
                    "freeze",
                    return_value=(None, None, None, None, {"forecasts": df}),
                ),
                patch.object(s.model, "expression") as read,
            ):
                with self.assertRaisesRegex(ValueError, "Do not score"):
                    s.score(path, path)
                read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
