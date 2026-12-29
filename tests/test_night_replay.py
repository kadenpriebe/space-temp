import tempfile
import unittest
from pathlib import Path

from space_temp import night_replay as replay


class ReplayTest(unittest.TestCase):
    def test_mismatch_or_missing_cannot_pass(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "ref", Path(d) / "replay"
            a.mkdir()
            b.mkdir()
            with self.assertRaises(ValueError):
                replay.compare(a, b)
            for folder in [a, b]:
                (folder / "one.csv").write_bytes(b"x\n")
            self.assertEqual(replay.compare(a, b), 1)
            (b / "one.csv").write_bytes(b"x\r\n")
            with self.assertRaises(ValueError):
                replay.compare(a, b)
            (b / "one.csv").unlink()
            with self.assertRaises(ValueError):
                replay.compare(a, b)

    def test_replay_uses_new_fields_and_separate_outputs(self):
        root = Path("temporary")
        for stage in replay.STAGES:
            args = replay.command(stage, Path("data"), root)
            self.assertEqual(args[args.index("--out") + 1], str(root / stage))
            self.assertEqual("--score" in args, stage == "slots-score")
            if stage == "slot-random":
                self.assertIn(str(root / "slots-score/fields.csv"), args)
            else:
                self.assertIn("data", args)
