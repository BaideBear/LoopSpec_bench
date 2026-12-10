from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from bench.common import read_json
from bench.recurrent.matrix import CONFIG, matrix_sha_matches, sha256_file
from scripts.plot_shared_a800_batch_speedup import load_batch


LEGACY_MATRIX = "d2e2efbe03d9ef3c8134688134db2186f781ca4d26b31a07cbdce8e34c18d0e8"


class A800MatrixRevisionTests(TestCase):
    def test_only_unchanged_cells_can_use_the_known_previous_revision(self):
        self.assertTrue(matrix_sha_matches(LEGACY_MATRIX, "ouro-1.4b", 1))
        self.assertTrue(matrix_sha_matches(LEGACY_MATRIX, "ouro-2.6b", 2))
        self.assertTrue(matrix_sha_matches(LEGACY_MATRIX, "huginn-3.5b", 8))
        self.assertFalse(matrix_sha_matches(LEGACY_MATRIX, "huginn-3.5b", 4))
        self.assertFalse(matrix_sha_matches(LEGACY_MATRIX, "huginn-3.5b", 16))
        self.assertFalse(matrix_sha_matches("a" * 64, "ouro-1.4b", 1))
        with patch("bench.recurrent.matrix.sha256_file", return_value="b" * 64):
            self.assertFalse(matrix_sha_matches(LEGACY_MATRIX, "ouro-1.4b", 1))
        self.assertTrue(matrix_sha_matches(sha256_file(CONFIG), "huginn-3.5b", 4))

    def test_existing_audited_ouro_plot_inputs_keep_their_execution_fingerprints(self):
        config = read_json(CONFIG)
        history = Path(CONFIG.parent.parent, "docs/benchmarks/shared_sglang_20261129")
        self.assertEqual(load_batch(1, config, history)["execution_source"],
                         "ec8e0c759243fe5aec7a962610db3470069fc516033511ef622c61636d57d404")
        self.assertEqual(load_batch(64, config, history)["execution_source"],
                         "c4117232b8b8a2efb2c362e540e7745da62d52cfc6c41ef12d8ce9bd7072d9a8")
