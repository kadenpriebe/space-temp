import copy
import unittest

import pandas as pd

from space_temp import night_return as revisit


def sample():
    return {
        "version": "v2",
        "tracks": [
            {"time_point_start": 0, "coords_xyz_px": [[0, 0, t] for t in range(80)]},
            {
                "time_point_start": 39,
                "coords_xyz_px": [[1, 0, t] for t in range(39, 80)],
            },
        ],
        "positions": [
            {
                "time_point": t,
                "coords_xyz_px": [[i, 0, t] for i in range(1 + int(t >= 39))],
                "position_meta": {
                    "intensity": [t + 1, 12][: 1 + int(t >= 39)],
                    "intensity_volume": [1, 1][: 1 + int(t >= 39)],
                },
            }
            for t in range(80)
        ],
    }


class TestReturn(unittest.TestCase):
    def test_late_cells_can_enter(self):
        doc = sample()
        rows, scale = revisit.roster(doc, 59)
        self.assertEqual(len(rows), 2)
        self.assertEqual(scale, 36)
        self.assertAlmostEqual(rows.two.iloc[0], 50 / 36)
        self.assertEqual(revisit.practice(doc, 20)["retained"], 1)

    def test_hidden_links_and_signal_cannot_move_all_forecasts(self):
        doc = sample()
        changed = copy.deepcopy(doc)
        for row in changed["positions"][60:]:
            row["position_meta"]["intensity"] = [50000, 1]
        changed["tracks"][0]["coords_xyz_px"] = changed["tracks"][0]["coords_xyz_px"][
            :60
        ]

        def locks(raw):
            return revisit.freeze({"demo": ("original", "d", raw)})[:2]

        for left, right in zip(locks(doc), locks(changed), strict=True):
            pd.testing.assert_frame_equal(left, right)

    def test_empty_starts_and_early_exit(self):
        doc = sample()
        doc["positions"][39]["position_meta"] = {}
        _, locked, _ = revisit.freeze({"empty": ("original", "d", doc)})
        self.assertEqual(locked.forecasts.item(), 0)
        with self.assertRaises(ValueError):
            revisit.practice(doc, 59)

    def test_other_dates_get_one_vote_each_within_condition(self):
        table = pd.DataFrame(
            [
                (m, c, d, t, v, v)
                for m, c, d, v in [
                    ("a", "g", "1", 10),
                    ("b", "g", "1", 30),
                    ("c", "g", "2", 1),
                    ("d", "g", "2", 3),
                    ("e", "g", "3", 6),
                    ("f", "q", "4", 100),
                ]
                for t in revisit.PRACTICE
            ],
            columns=["movie", "condition", "date", "stop", "two", "current"],
        )
        shifts = revisit.adjustment(table)
        self.assertEqual(shifts.loc["a", "other"], 4)
        self.assertEqual(shifts.loc["b", "other"], 4)
        self.assertEqual(shifts.loc["f", "other"], 0)
        rows, norm = revisit.roster(sample(), 59)
        forecast = revisit.predict(rows, shifts.loc["a"])
        self.assertAlmostEqual(forecast.own.iloc[0] - forecast.two.iloc[0], 5)
        self.assertNotEqual(
            revisit.fingerprint(forecast, norm), revisit.fingerprint(forecast, norm + 1)
        )
        with self.assertRaises(ValueError):
            revisit.predict(rows.assign(status="ok"), shifts.loc["a"])
