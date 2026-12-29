"""Checks that use neither downloads nor real participant records."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from space_temp.download import fetch, manifest
from space_temp.external import visible_fraction


class InputTests(unittest.TestCase):
    def test_manifest(self):
        records = manifest()
        self.assertEqual(len(records), 14)
        for key, value in records.items():
            self.assertEqual(Path(key).name, key)
            self.assertEqual(len(bytes.fromhex(value)), 32)

    def test_never_replace_a_mismatching_file(self):
        with TemporaryDirectory() as d:
            dest = Path(d) / "stonsil.tar"
            dest.write_bytes(b"keep")
            with self.assertRaises(ValueError):
                fetch(dest, hashlib.sha256(b"wrong").hexdigest())
            self.assertEqual(dest.read_bytes(), b"keep")

    def test_visible_channels_ignore_hidden_signal_and_scale(self):
        x = np.array([[1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [1.0, 4.0, 1.0]])
        expected = visible_fraction(x, 0)
        x[:, 0] = [999.0, 22.0, 1.0]
        np.testing.assert_allclose(visible_fraction(x * [[5], [1], [4]], 0), expected)
        np.testing.assert_allclose(expected[1], np.zeros(2))
        np.testing.assert_allclose(expected[0], [0.4, 0.6])
