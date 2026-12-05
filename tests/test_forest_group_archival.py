"""Backup failure must never create a successful archival receipt."""
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.archive_forest_groups import archive_bytes, canonical, scan, sha
from scripts.publish_forest_groups import validate_archive


def seal(path, packet):
    value = dict(packet, payload_sha256=sha(json.dumps(
        packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()))
    raw = json.dumps(value).encode()
    path.write_bytes(gzip.compress(raw) if path.suffix == ".gz" else raw)


class Storage:
    def __init__(self, corrupt=False):
        self.values, self.puts, self.corrupt = {}, 0, corrupt

    def open(self, request, timeout):
        if isinstance(request, str):
            return io.BytesIO(b"corrupted" if self.corrupt else self.values[request])
        self.puts += 1
        self.values[request.full_url] = request.data
        return io.BytesIO()


class ArchiveTests(unittest.TestCase):
    def fixture(self, root):
        out = root / "repo/results/test"
        slot = out / "slot-00"
        slot.mkdir(parents=True)
        (root / "repo/results/candidate-plan.json.gz").write_bytes(b"frozen")
        (root / "closure.json").write_text("{}")
        (root / "status.json").write_text('{"stage":"actual_inference"}')
        launch = dict(code_commit="source", frozen_plan_sha256="frozen",
                      backup_prefix="http://storage/",
                      jobs=[dict(key="independent-b64", batch=64, output=str(out))])
        (root / "launch.json").write_text(json.dumps(launch))
        binding = dict(cell="binding")
        seal(out / "binding.json", binding)
        seal(slot / "complete.json.gz", dict(binding_sha256=sha(canonical(binding)), row={}))
        seal(slot / "ar.json.gz", dict(sequences=[[1, 2]]))
        seal(slot / "ar.attempt-000.json", dict(status="complete"))
        return slot

    def test_sealed_success_is_idempotent_and_includes_raw_attempts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, storage = Path(temporary), Storage()
            self.fixture(root)
            receipt, = scan(root, storage)["groups"]
            raw = (root / "archive-per-group" / receipt["archive"]).read_bytes()
            manifest = validate_archive(raw, receipt)
            self.assertTrue(any(f["path"].endswith("ar.attempt-000.json") for f in manifest["files"]))
            self.assertEqual(scan(root, storage)["groups"], [receipt])
            self.assertEqual(storage.puts, 1)

    def test_failed_readback_has_no_success_receipt_and_can_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, storage = Path(temporary), Storage(corrupt=True)
            self.fixture(root)
            failed = scan(root, storage)
            self.assertEqual(failed["groups"], [])
            self.assertEqual(len(failed["errors"]), 1)
            storage.corrupt = False
            self.assertEqual(len(scan(root, storage)["groups"]), 1)

    def test_relay_transport_is_verified_without_publishing_its_private_endpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, storage = Path(temporary), Storage()
            self.fixture(root)
            private = "http://localhost:1234/private-relay/archives/"
            with patch.dict("os.environ", LOOPSPEC_ARCHIVE_TRANSPORT_PREFIX=private):
                receipt, = scan(root, storage)["groups"]
            self.assertTrue(next(iter(storage.values)).startswith(private))
            self.assertNotIn("private-relay", json.dumps(receipt))
            self.assertTrue(receipt["readback_verified"])

    def test_unsealed_or_misbound_group_is_not_archived(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, storage = Path(temporary), Storage()
            slot = self.fixture(root)
            seal(slot / "complete.json.gz", dict(binding_sha256="other", row={}))
            self.assertEqual(scan(root, storage)["groups"], [])
            self.assertEqual(storage.puts, 0)
            (slot / "complete.json.gz").unlink()
            self.assertEqual(scan(root, storage)["errors"], [])

    def test_corrupt_copy_or_manifest_member_is_rejected(self):
        identity = dict(run="run")
        raw = archive_bytes([("raw.json", b"evidence")], identity)
        receipt = dict(identity=identity, sha256=sha(raw), bytes=len(raw))
        validate_archive(raw, receipt)
        with self.assertRaises(ValueError):
            validate_archive(raw + b"bad", receipt)
        unsafe = archive_bytes([("../escape", b"evidence")], identity)
        with self.assertRaises(ValueError):
            validate_archive(unsafe, dict(receipt, sha256=sha(unsafe), bytes=len(unsafe)))

    def test_changed_local_archive_is_not_acknowledged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, storage = Path(temporary), Storage()
            self.fixture(root)
            receipt, = scan(root, storage)["groups"]
            (root / "archive-per-group" / receipt["archive"]).write_bytes(b"changed")
            result = scan(root, storage)
            self.assertEqual(result["groups"], [])
            self.assertEqual(len(result["errors"]), 1)


if __name__ == "__main__":
    unittest.main()
