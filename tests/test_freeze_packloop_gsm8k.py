from copy import deepcopy
from unittest import TestCase

from bench.common import digest
from scripts.freeze_packloop_gsm8k import (
    CONTEXTS, FILLER_ROWS, MODEL_KEYS, OUTPUT_TOKENS, SET_SIZE, freeze, materialize, verify,
)


class PackLoopGSM8KInputTests(TestCase):
    def setUp(self):
        self.first = 3
        self.start = self.first + FILLER_ROWS
        self.ids = range(self.start + 4 * SET_SIZE + 4)
        self.questions = [str(i) for i in self.ids]
        self.manifests = {key: {"manifest_sha256": key} for key in MODEL_KEYS}
        self.source = {"sha256": "source"}

        def encode(text):
            if not text.startswith("\n\nSolve"):
                return list(range(1, max(CONTEXTS) + 1))
            row = int(text.split("Question: ")[1].splitlines()[0])
            return [0] * min(CONTEXTS) if row == self.start + 1 else [row, 0]

        self.encode = dict.fromkeys(MODEL_KEYS, encode)

    def freeze(self, questions=None, encode=None):
        return freeze(self.questions if questions is None else questions, self.encode if encode is None else encode,
                      self.manifests, first_excluded=self.first, sample_sets=4, source=self.source, versions={})

    def verify(self, panel):
        verify(panel, self.manifests, source=self.source, first_excluded=self.first)

    def test_freezes_disjoint_row_sets_and_exact_contexts(self):
        self.questions[self.start] = self.questions[0]
        panel = self.freeze()
        self.verify(panel)
        used = set()
        for i in range(4):
            rows = materialize(panel, MODEL_KEYS[0], CONTEXTS[0], i)
            names = [row.request_id for row in rows]
            self.assertEqual(len(rows), SET_SIZE)
            self.assertFalse(used.intersection(names))
            used.update(names)
            for context in CONTEXTS:
                batch = materialize(panel, MODEL_KEYS[0], context, i)
                self.assertEqual([row.request_id for row in batch], names)
                self.assertTrue(all(len(r.prompt) == context and r.max_new_tokens == OUTPUT_TOKENS for r in batch))
                self.assertEqual(panel["grid_input_sha256"][MODEL_KEYS[0]][str(context)][i],
                                 digest([(r.request_id, r.prompt) for r in batch]))
        self.assertNotIn(f"gsm8k:{self.start}", used)
        self.assertNotIn(f"gsm8k:{self.start + 1}", used)
        self.assertEqual(len(used), 4 * SET_SIZE)

    def test_rejects_tampered_cohort_or_uncovered_context(self):
        panel = self.freeze()
        modified = deepcopy(panel)
        modified["records"][0]["suffix_ids"][MODEL_KEYS[0]] = [9, 8, 7]
        with self.assertRaisesRegex(ValueError, "grid digest differs"):
            self.verify(modified)
        modified = deepcopy(panel)
        modified["records"][0]["index"] = 0
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.verify(modified)
        with self.assertRaisesRegex(ValueError, "longest context without repetition"):
            self.freeze(encode=dict.fromkeys(MODEL_KEYS, lambda _: [0] * (max(CONTEXTS) - 1)))
