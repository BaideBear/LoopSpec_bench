from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from bench.recurrent.fixed_main_protocol import (
    RUNNER, protocol_signature, source_bytes, verify_measurement_protocol,
)


OLD = "d66f961788e6bc8fbd4abf027673b961387116b0"
NEW = "982dacbb61e1ae0389c578b2b26a305f6b594e9f"


class FixedMainProtocolTests(TestCase):
    def binding(self, commit):
        return dict(code_commit=commit, sources={
            RUNNER: sha256(source_bytes(commit, RUNNER)).hexdigest()})

    def test_real_recovery_sources_preserve_loader_warmup_and_timing_protocol(self):
        self.assertEqual(verify_measurement_protocol(self.binding(OLD), self.binding(NEW)),
                         protocol_signature(OLD))

    def test_measurement_flag_or_warmup_or_loader_change_is_rejected(self):
        raw = source_bytes(NEW, RUNNER)
        for before, after in (
            (b"formal=True", b"formal=False"),
            (b"records[k][0], 4)", b"records[k][0], 5)"),
            (b"mem_fraction_static=.94", b"mem_fraction_static=.90"),
        ):
            self.assertIn(before, raw)
            changed = raw.replace(before, after)
            def altered(commit, path):
                return changed if commit == NEW and path == RUNNER else source_bytes(commit, path)
            self.assertNotEqual(protocol_signature(OLD), protocol_signature(NEW, altered))
            new = self.binding(NEW)
            new["sources"][RUNNER] = sha256(changed).hexdigest()
            with patch("bench.recurrent.fixed_main_protocol.source_bytes", side_effect=altered):
                with self.assertRaisesRegex(ValueError, "timing protocol"):
                    verify_measurement_protocol(self.binding(OLD), new)

    def test_missing_or_changed_runner_fingerprint_is_rejected(self):
        old, new = self.binding(OLD), self.binding(NEW)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            verify_measurement_protocol(old, dict(new, sources={}))
        with self.assertRaisesRegex(ValueError, "committed source"):
            verify_measurement_protocol(old, dict(new, sources={RUNNER: "changed"}))
