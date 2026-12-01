from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, read_json, write_json
from bench.recurrent.matrix import CONFIG, planned_cells, sha256_file
from scripts.refresh_a800_timing_seals import refresh


class RefreshA800TimingSealsTests(TestCase):
    def run_refresh(self, root, *, fault=None):
        config = read_json(CONFIG)
        rows = [dict(cell, status="missing") for cell in planned_cells(config)]
        strict = next(row for row in rows if row["model"] == "ouro-1.4b" and row["workload"] == "historical")
        drift = next(row for row in rows if row["model"] == "huginn-3.5b" and row["workload"] == "historical")
        paths = [(root / (name + ".json.gz")).resolve() for name in ("strict", "drift", "new-strict", "new-drift")]
        for path, setup, count in zip(paths, (strict, drift, strict, drift), (2, 2, 4, 4), strict=True):
            write_json(path, dict(setup=setup, count=count))

        def descriptor(path):
            return dict(path=str(path), sha256=sha256_file(path))

        proof = root / "proof.json"
        write_json(proof, {})
        strict.update(status="incomplete", timing=descriptor(paths[0]), correctness=descriptor(proof),
                      observed_pairs=2, expected_pairs=6)
        drift.update(status="drift_pending", drift_timing=descriptor(paths[1]), replay_sources=[],
                     observed_pairs=2, expected_pairs=6)
        previous = dict(kind="shared_a800_matrix_coverage", schema_version=3, matrix_sha256=sha256_file(CONFIG),
                        attention_profile="native-packloop", cells=rows)
        sources = paths[2:]
        if fault == "changed_artifact":
            write_json(proof, dict(changed=True))
        if fault == "duplicate_unchanged":
            sources = [paths[0], paths[0]]
        if fault == "accepted":
            strict["status"] = "ok"
        out = root / "sealed"
        with patch("scripts.refresh_a800_timing_seals.audit",
                   return_value=dict(previous, performance_rows=[])) as audit:
            if fault:
                error = "artifact digest" if fault == "changed_artifact" else "registered live timing"
                with self.assertRaisesRegex(ValueError, error):
                    refresh(config, root, previous, sources, out, {})
                self.assertFalse((out / "overall.csv").exists())
                self.assertFalse((out / "coverage.json").exists())
                audit.assert_not_called()
                return
            refreshed = refresh(config, root, previous, sources, out, {})
            kwargs = audit.call_args.kwargs
            [(strict_seal, strict_prior)] = kwargs["strict_prefixes"].items()
            [(drift_seal, drift_prior)] = kwargs["drift_prefixes"].items()
            self.assertEqual((strict_prior, drift_prior), tuple(paths[:2]))
            self.assertEqual((strict_seal.parent, drift_seal.parent), (out, out))
            self.assertEqual(strict_seal.read_bytes(), paths[2].read_bytes())
            self.assertEqual(drift_seal.read_bytes(), paths[3].read_bytes())
            self.assertEqual(audit.call_args.args[2], [(proof, strict_seal)])
            self.assertEqual(kwargs["drift_cells"], [(drift_seal, [])])
            self.assertEqual(refreshed["overall_export"]["rows"], 0)
            self.assertEqual(read_json(out / "coverage.json"), refreshed)

    def test_passes_active_replacements_and_pinned_prefixes_to_matrix_audit(self):
        with TemporaryDirectory(dir=ROOT) as root:
            self.run_refresh(Path(root))

    def test_rejects_modified_prior_proof_duplicate_source_or_completed_cell(self):
        for fault in ("changed_artifact", "duplicate_unchanged", "accepted"):
            with TemporaryDirectory(dir=ROOT) as root, self.subTest(fault=fault):
                self.run_refresh(Path(root), fault=fault)
