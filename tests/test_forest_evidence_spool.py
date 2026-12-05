from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.serve_forest_evidence import Spool


class EvidenceSpoolTests(TestCase):
    def test_archive_is_durable_idempotent_and_never_overwritten(self):
        with TemporaryDirectory() as directory:
            spool = Spool(directory, 1024)
            self.assertTrue(spool.store("group-00.tar.gz", b"immutable"))
            self.assertFalse(spool.store("group-00.tar.gz", b"immutable"))
            with self.assertRaises(FileExistsError):
                spool.store("group-00.tar.gz", b"different")
            self.assertEqual((Path(directory) / "group-00.tar.gz").read_bytes(), b"immutable")
            self.assertEqual(len(list(Path(directory).iterdir())), 1)

    def test_paths_symlinks_and_quota_cannot_escape_owned_spool(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            spool = Spool(root / "spool", 4)
            for name in ("../escape.tar.gz", "/absolute.tar.gz", "not-an-archive"):
                with self.assertRaises(ValueError):
                    spool.store(name, b"x")
            outside = root / "outside"
            outside.write_bytes(b"preserve")
            (spool.root / "link.tar.gz").symlink_to(outside)
            with self.assertRaises(ValueError):
                spool.store("link.tar.gz", b"x")
            with self.assertRaises(ValueError):
                spool.store("large.tar.gz", b"12345")
            self.assertEqual(outside.read_bytes(), b"preserve")
