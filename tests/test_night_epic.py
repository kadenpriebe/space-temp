import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from space_temp import night_epic as archive


class ReleaseTests(unittest.TestCase):
    def test_bad_download_not_saved(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                archive.urllib.request, "urlopen", return_value=io.BytesIO(b"bad")
            ),
        ):
            p = Path(tmp) / "file.zip"
            with self.assertRaises(ValueError):
                archive.fetch(p)
            self.assertFalse(p.exists())

    def test_keep_existing_data(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(archive.urllib.request, "urlopen") as fetch,
        ):
            p = Path(tmp) / "file.zip"
            p.write_bytes(b"private")
            with self.assertRaises(ValueError):
                archive.fetch(p)
            fetch.assert_not_called()
            self.assertEqual(p.read_bytes(), b"private")

    def test_cache_verified(self):
        raw = b"verified"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                archive.urllib.request, "urlopen", return_value=io.BytesIO(raw)
            ) as read,
            patch.object(archive, "SHA256", hashlib.sha256(raw).hexdigest()),
        ):
            p = Path(tmp) / "data" / "file.zip"
            self.assertEqual(archive.fetch(p), p)
            self.assertEqual(archive.fetch(p), p)
            read.assert_called_once()
            self.assertEqual(p.read_bytes(), raw)
