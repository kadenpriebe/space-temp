import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from space_temp import night_benchmarks as b


class BenchmarkRunner(unittest.TestCase):
    def test_complete_manifest_and_command_paths(self):
        a = b.manifest()
        self.assertEqual(len(a), 22)
        self.assertEqual(sum(t == "forecast" for t in a.values()), 10)
        for name, group in a.items():
            argv = b.command(name, group, Path("data"), Path("generated") / name, 2)
            self.assertEqual("--jobs" in argv, name in b.PARALLEL)
            self.assertEqual(
                "--training" in argv, group == "forecast" and name != "time"
            )
            source = argv[argv.index("--data") + 1]
            self.assertEqual(
                source,
                {"time": "data/tracks"}.get(
                    name, "data/perturbations" if group == "forecast" else "data"
                ),
            )
            self.assertTrue(
                (Path(b.__file__).parent / ("night_" + name + ".py")).is_file()
            )

    def test_do_not_overwrite_or_silently_skip(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d)
            a = here / "reference"
            other = here / "output"
            self.assertFalse(b.existing(a, other, True))
            for p in (a, other):
                p.mkdir()
                (p / "scores.csv").write_text("x\n")
            with self.assertRaises(FileExistsError):
                b.existing(a, other, False)
            self.assertTrue(b.existing(a, other, True))
            (other / "scores.csv").write_text("changed\n")
            with self.assertRaises(ValueError):
                b.existing(a, other, True)
            self.assertEqual((other / "scores.csv").read_text(), "changed\n")

    def test_block_benchmark_writes_to_references(self):
        with patch.object(b.subprocess, "run") as launch:
            for output in [Path("results"), Path("results/night/new")]:
                with self.assertRaises(ValueError):
                    b.run({"range": "protein"}, None, Path("data"), output, 1, False)
            launch.assert_not_called()
