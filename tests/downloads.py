"""The model manager must never replace bad local files or leave partial downloads."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import weights
from tests import ROOT
from tools import models


class Response(io.BytesIO):
    def geturl(self):
        return "https://example.org/model"


class TestDownload(unittest.TestCase):
    def test_recovery_and_integrity(self):
        entry = dict(weights.MODELS["mdx"], size=3, sha256=hashlib.sha256(b"abc").hexdigest())
        with (
            tempfile.TemporaryDirectory(dir=ROOT / "runtime/tmp") as tmp,
            patch.object(weights, "DIRECTORY", Path(tmp)),
            patch.object(models, "DIRECTORY", Path(tmp)),
            patch.dict(weights.MODELS, {"test": entry}),
            patch.object(models, "urlopen") as get,
            patch.object(models.time, "sleep"),
        ):
            for bad in (b"x", b"xxx", b"abcd"):
                get.return_value = Response(bad)
                with self.assertRaises(ValueError):
                    models.fetch("test")
                self.assertFalse(list(Path(tmp).iterdir()))
            get.side_effect = [TimeoutError(), Response(b"abc")]
            target = models.fetch("test")
            self.assertEqual(get.call_args.args[0].full_url, entry["fallback_url"])
            self.assertEqual(target.read_bytes(), b"abc")
            get.reset_mock()
            target.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                models.fetch("test")
            self.assertEqual(target.read_bytes(), b"bad")
            get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
