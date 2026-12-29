import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_burst_score as b


class ScoreBurst(unittest.TestCase):
    def test_missing_occupies_a_slot(self):
        table = pd.DataFrame(
            {
                "movie": ["f"] * 4,
                "well": [1] * 4,
                "pick_A": [1, 2, 3, 4],
                "value": [np.nan, 0.75, 0.85, 1],
            }
        )
        out = b.fields(table, ["A"]).iloc[0]
        self.assertEqual((out.hits, out.lost, out.strict_hits), (2, 1, 1))

    def test_gains_cannot_hide_a_well_reversal(self):
        scores = pd.DataFrame(
            [
                {
                    "mode": "full",
                    "movie": i,
                    "well": 1 + i // 3,
                    "method": name,
                    "hits": hits,
                }
                for i in range(6)
                for name, hits in [
                    ("direct5", 3 if i < 3 else 0),
                    ("burst_direct", 1),
                    ("current", 0),
                ]
            ]
        )
        ranks = pd.DataFrame(
            {
                "mode": ["full"] * 3,
                "scope": ["all", "well1", "well2"],
                "current": [0] * 3,
                "burst_direct": [0.3, 0.19, 0.41],
                "direct5": [0.4] * 3,
            }
        )
        decision = b.decide(scores, ranks).set_index("against")
        for gate in ["hit_gate", "rank_gate"]:
            self.assertTrue(decision.loc["current", gate])
            self.assertFalse(decision.loc["burst_direct", gate])

    def test_mismatch_blocks_endpoint_loading(self):
        with TemporaryDirectory() as path:
            lock = Path(path)
            (lock / "choices.csv").write_text("changed")
            tables = {"choices": pd.DataFrame({"sample": [1]})}
            with (
                patch.object(b.burst, "freeze", return_value=(tables, None, None)),
                patch.object(b.burst, "LOCK", lock),
                patch.object(b.h, "endpoints") as labels,
                self.assertRaises(ValueError),
            ):
                b.score(None)
            labels.assert_not_called()
