"""Check the embryo forecast boundary using invented signals and lineages."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_worm as worm


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.clock = 100, 9000, 360, 360
        self.movie = "20240101_test"
        self.prefix = pd.DataFrame(
            [
                (chr(65 + i), t, float(i * 10 + t - 100), i, 0, 0)
                for t in range(96, 101)
                for i in range(6)
            ],
            columns=["cell", "frame", "blot", "x", "y", "z"],
        )

    def predict(self, frame):
        return worm.predict(frame, self.movie, self.clock, 5.0)

    def test_signed_signal_controls_and_nearest_four(self):
        result, audit = self.predict(self.prefix)
        self.assertEqual(audit["forecast_n"], 6)
        row = result.set_index("cell").loc["A"]
        self.assertEqual(row.older, -4)
        self.assertEqual(row.persistence, 0)
        self.assertEqual(row.two, -2)
        self.assertEqual(row.shrink, 12.5)
        self.assertEqual(row.neighbors, 12.5)
        self.assertEqual(row.iqr, 25.0)

    def test_incomplete_histories_can_supply_context(self):
        broken = self.prefix.loc[
            ~((self.prefix.cell == "B") & (self.prefix.frame == 99))
        ]
        result, audit = self.predict(broken)
        self.assertEqual(audit["forecast_n"], 5)
        self.assertNotIn("B", set(result.cell))
        self.assertEqual(result.loc[result.cell == "A", "neighbors"].item(), 12.5)
        self.assertEqual(result.loc[result.cell == "A", "shrink"].item(), 12.5)

    def test_reject_later_frames_and_duplicate_keys(self):
        for extra in [self.prefix.iloc[:1], self.prefix.iloc[:1].assign(frame=101)]:
            with self.assertRaises(ValueError):
                self.predict(pd.concat([self.prefix, extra], ignore_index=True))

    def test_only_requested_rows_are_converted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.csv"
            text = "cell,time,blot,x,y,z\nA,100,-2,0,1,2\nA,101,{},1,2,3\n"
            path.write_text(text.format("800000"))
            a = worm.rows(path, 96, 100)
            path.write_text(text.format("unavailable"))
            b = worm.rows(path, 96, 100)
            pd.testing.assert_frame_equal(a, b)
            self.assertEqual(a.blot.item(), -2)
            path.write_text(text.format("10") + "A,100,-2,0,1,2\n")
            with self.assertRaises(ValueError):
                worm.rows(path, 96, 100)

    def test_digest_uses_keys_scale_and_old_values_but_not_input_order(self):
        reference, _ = self.predict(self.prefix)
        shuffled, _ = self.predict(self.prefix.sample(frac=1, random_state=31))
        digest = worm.fingerprint(reference)
        pd.testing.assert_frame_equal(digest, worm.fingerprint(shuffled))
        for name in ["cell", "iqr", "older", *worm.METHODS]:
            other = reference.copy()
            other.loc[0, name] = "new" if name == "cell" else 478
            self.assertFalse(digest.equals(worm.fingerprint(other)), name)

    def test_time_mapping_and_tie_break(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "times.csv"
            path.write_text(
                "".join(
                    f"movie\t{i}\t{8955 + 90 * (i - 100)}\t90\n" for i in range(95, 107)
                )
            )
            self.assertEqual(worm.timing(path, "movie"), (100, 8955, 360, 360))
            with self.assertRaises(ValueError):
                worm.timing(path, "other")

    def test_bad_local_file_prevents_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "table.csv"
            path.write_text("other release")
            with (
                patch.object(worm, "manifest", return_value=[(path.name, "0" * 64)]),
                self.assertRaises(ValueError),
            ):
                worm.fetch(Path(tmp))
            self.assertEqual(path.read_text(), "other release")

    def test_constant_cutoff_and_invalid_old_measurements(self):
        prefix = self.prefix.copy()
        prefix.loc[prefix.frame == 100, "blot"] = 0.0
        prefix.loc[(prefix.frame == 96) & (prefix.cell == "A"), "blot"] = np.nan
        result, stats = self.predict(prefix)
        self.assertFalse(stats["iqr_positive"])
        self.assertEqual(set(result.cell), set("BCDEF"))
        self.assertTrue((result.iqr == 0).all())


if __name__ == "__main__":
    unittest.main()
