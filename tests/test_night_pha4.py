"""Synthetic tests for pre-outcome transfer to the EPIC series."""

import io
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from space_temp import night_pha4 as p

MOVIE = "20060818_pha4_b2"
HEADER = "cellTime,cell,time,none,global,local,blot,cross,z,x,y,size,gweight\n"


def fixture(rows):
    payload = HEADER + "".join(
        f"{cell}:{t},{cell},{t},0,0,0,{blot},0,1,2,3,0,0\n" for cell, t, blot in rows
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(p.member(MOVIE), payload)
    return zipfile.ZipFile(archive)


def prefix():
    rng = np.random.default_rng(727)
    rows = [
        (f"ABa{i}", t, *rng.normal(size=4))
        for i in range(20)
        for t in range(11, 16)
        if i or t == 15
    ]
    return pd.DataFrame(rows, columns=["cell", "frame", "blot", "x", "y", "z"])


class Pha4Tests(unittest.TestCase):
    def test_only_curated_reporters(self):
        self.assertEqual(len(p.SERIES), 15)
        for movie in ("20080117_pha-4_3e3_9", "AF16_pha-4", "arbitrary"):
            with self.assertRaises(ValueError):
                p.member(movie)

    def test_staging_ignores_signal_and_stops_at_first_eligible_frame(self):
        past = [(f"E{i}", 4, -3) for i in range(199)]
        with fixture(past) as z:
            self.assertIsNone(p.stage(z, MOVIE))
        at = [(f"E{i}", 5, i) for i in range(200)]
        future = [(f"E{i}", 6, "unread") for i in range(201)]
        with fixture(future + past + at) as z:
            self.assertEqual(p.stage(z, MOVIE), 5)
            now = p.window(z, MOVIE, 5, 5)
            self.assertEqual(len(now), 200)
            self.assertEqual(now.blot.min(), 0)
            self.assertEqual(now.blot.max(), 199)

    def test_duplicates_fail_instead_of_inflating_stage(self):
        with fixture([("AB", 3, 4), ("AB", 3, 5)]) as z, self.assertRaises(ValueError):
            p.stage(z, MOVIE)

    def test_same_features_as_source_study(self):
        obs = prefix()
        frame, _ = p.features(obs, MOVIE, 15)
        self.assertEqual(frame.date.unique().tolist(), ["20060819"])
        self.assertEqual(len(frame), 19)
        self.assertNotIn("ABa0", frame.cell.values)
        base, _ = p.worm.predict(obs, MOVIE, (15, 10, 4, 4), p.ZSCALE)
        with (
            TemporaryDirectory() as td,
            patch.object(p.worm, "forecasts", return_value=(base, None)),
            patch.object(p.worm, "rows", return_value=obs),
        ):
            metadata = Path(td) / f"{MOVIE}AuxInfo.csv"
            metadata.write_text(f"zpixres\n{p.ZSCALE}\n")
            original = p.history.visible(Path(td))
        cols = [c for c in frame if c != "date"]
        pd.testing.assert_frame_equal(frame[cols], original[cols])

    def test_incomplete_history_skipped_and_future_input_refused(self):
        obs = prefix()
        obs.loc[(obs.frame == 12) & (obs.cell == "ABa1"), "blot"] = np.nan
        frame, _ = p.features(obs, MOVIE, 15)
        self.assertNotIn("ABa1", frame.cell.values)
        with self.assertRaises(ValueError):
            p.features(obs, MOVIE, 14)
        with self.assertRaises(ValueError):
            p.features(obs.assign(blot=0), MOVIE, 15)

    def test_history_swap_matches_training_routine_and_lock_binds_all_forecasts(self):
        obs, _ = p.features(prefix(), MOVIE, 15)
        train = obs.assign(
            movie="source", date="20240101", future=obs.prior + obs.persistence
        )
        frame = p.predict(train, obs)
        self.assertFalse(np.allclose(frame.unordered, frame.swapped))
        np.testing.assert_allclose(
            frame.persistence, (obs.persistence - obs.center) / obs.iqr
        )
        check = p.fingerprint(frame)
        pd.testing.assert_frame_equal(check, p.fingerprint(frame.iloc[::-1]))
        for column in [*p.METHODS, "center", "iqr", "cutoff"]:
            altered = frame.copy()
            altered.loc[0, column] += 1
            self.assertFalse(check.equals(p.fingerprint(altered)), column)
        with self.assertRaises(ValueError):
            p.predict(train, obs.assign(future=1))
        with self.assertRaises(ValueError):
            p.predict(train, obs.assign(date="20240101"))


if __name__ == "__main__":
    unittest.main()
