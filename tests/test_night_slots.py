import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_slots as s


def inputs():
    meta = pd.DataFrame(
        [
            {
                "date": s.t.TEST,
                "movie": f"f{m}",
                "well": 1 + m // 3,
                "cell": i,
                "root": min(i, 5),
            }
            for m in range(6)
            for i in range(7)
        ]
    )
    x = np.tile(np.arange(7), 6)
    preds = {name: np.tile(x[:, None], (1, 3)) for name in s.RULES if name != "size"}
    return meta, preds


class SlotTests(unittest.TestCase):
    def test_family_gets_at_most_one_slot(self):
        fam, digests = s.priorities(*inputs())
        self.assertEqual(len(fam), 36)
        self.assertEqual(len(digests), 36)
        self.assertTrue((fam.loc[fam.pick_selected5.eq(1), "root"] == 5).all())
        self.assertTrue((fam.loc[fam.root == 5, "selected5"] == 5.5).all())

    def test_a_lost_slot_stays_in_the_denominator(self):
        fam, _ = s.priorities(*inputs())
        fam["value"] = np.select(
            [fam.root == 5, fam.root == 4], [np.nan, 0.75], default=0
        )
        scores = s.evaluate({"original": fam})
        point = (
            scores["summary"]
            .query('sites==3 and threshold==.75 and method=="ordered"')
            .iloc[0]
        )
        self.assertEqual(point.hits, 6)
        self.assertEqual(point.lost, 6)
        self.assertEqual(point.slots, 18)
        self.assertAlmostEqual(point.random, 3)
        self.assertFalse(scores["decision"].passed.any())

    def test_check_before_scoring(self):
        meta, preds = inputs()
        replay = SimpleNamespace(view=SimpleNamespace(meta=meta), forecasts=preds)
        with TemporaryDirectory() as d:
            lock = Path(d) / "predictions.csv"
            lock.write_text("changed")
            with (
                patch.object(s.night_family, "checked", return_value=replay),
                patch.object(s.h, "endpoints") as labels,
                self.assertRaises(ValueError),
            ):
                s.run(None, True, lock)
            labels.assert_not_called()
        with self.assertRaises(ValueError):
            s.priorities(meta.assign(visible_later=True), preds)
