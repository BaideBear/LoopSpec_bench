from dataclasses import asdict
import ast
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch
from torch import nn

from bench.common import digest
from bench.huginn_state import state_bank
from bench.recurrent.mfh_native import (
    UPSTREAM, bind_common_initializer, common_initializer, generation_options,
    huginn_profile, profile_record, source_identity,
)


class FakeNativePre(nn.Module):
    def __init__(self, embed_tokens, blocks, *, embed_scale=1, init_std=.1,
                 initial_state_seed=None, initial_state_max_positions=16):
        super().__init__()
        self.embed_tokens, self.blocks = embed_tokens, blocks
        self.init_std, self.embed_scale = init_std, embed_scale
        self.initial_state_seed = initial_state_seed
        bank = None
        if initial_state_seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(initial_state_seed)
            bank = torch.empty((initial_state_max_positions, embed_tokens.embedding_dim),
                               dtype=embed_tokens.weight.dtype)
            nn.init.trunc_normal_(bank, std=init_std, a=-3*init_std, b=3*init_std,
                                 generator=generator)
            bank.mul_(embed_scale)
        self.register_buffer("initial_hidden_by_position", bank, persistent=False)


class NativeMFHQualificationTests(TestCase):
    def test_common_initializer_matches_existing_target_draw_and_context_order(self):
        embedding = nn.Embedding(10, 32, dtype=torch.bfloat16)
        expected = state_bank(16, 32, .1, 1.75, 20261125, "cpu", torch.bfloat16)[0]
        original = FakeNativePre.__init__
        receipts = []
        with common_initializer(FakeNativePre, context=16, seed=20261125, receipts=receipts):
            pre = FakeNativePre(embedding, nn.ModuleList(), init_std=.1, embed_scale=1.75,
                                initial_state_seed=0, initial_state_max_positions=128)
            self.assertTrue(torch.equal(pre.initial_hidden_by_position, expected))
            positions = torch.tensor([7, 2, 7, 0])
            self.assertTrue(torch.equal(pre.initial_hidden_by_position[positions], expected[positions]))
            torch.rand(1000)
            other = FakeNativePre(embedding, nn.ModuleList(), init_std=.1, embed_scale=1.75)
            self.assertTrue(torch.equal(other.initial_hidden_by_position, expected))
            self.assertEqual(pre.initial_state_seed, 20261125)
        self.assertIs(FakeNativePre.__init__, original)
        self.assertEqual(len(receipts), 2)
        self.assertEqual(receipts[0]["shape"], [16, 32])
        self.assertTrue(receipts[0]["fp32_draw_then_scale_then_cast"])

    def test_upstream_embedding_dtype_draw_is_a_different_target_initializer(self):
        embedding = nn.Embedding(10, 32, dtype=torch.bfloat16)
        native = FakeNativePre(embedding, nn.ModuleList(), initial_state_seed=17)
        before = native.initial_hidden_by_position.clone()
        actual = bind_common_initializer(native, context=16, seed=17)
        self.assertFalse(torch.equal(before, actual))
        expected = state_bank(16, 32, .1, 1, 17, "cpu", torch.bfloat16)[0]
        self.assertTrue(torch.equal(expected, actual))

    @skipUnless((UPSTREAM / "loopahead/modeling/components.py").exists(),
                "Initialize the pinned MFH submodule")
    def test_actual_upstream_pre_class_uses_the_common_bank_before_model_capture(self):
        path = UPSTREAM / "loopahead/modeling/components.py"
        parsed = ast.parse(path.read_text())
        cls, = [node for node in parsed.body if isinstance(node, ast.ClassDef)
                and node.name == "PreExecutor"]
        # Run the exact upstream class with Torch only. Forward's SGLang type
        # annotations stay postponed; this test calls its real initializer and
        # position lookup, not a copied implementation.
        future = ast.ImportFrom(module="__future__",
                                names=[ast.alias(name="annotations")], level=0)
        code = ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[]))
        scope = {"torch": torch, "nn": nn}
        exec(compile(code, str(path), "exec"), scope)
        native_class = scope["PreExecutor"]
        embedding = nn.Embedding(10, 32, dtype=torch.bfloat16)
        options = dict(init_std=.1, embed_scale=1.75,
                       initial_state_seed=17, initial_state_max_positions=16)
        original = native_class(embedding, nn.ModuleList(), **options)
        expected = state_bank(16, 32, .1, 1.75, 17, "cpu", torch.bfloat16)[0]
        self.assertFalse(torch.equal(original.initial_hidden_by_position, expected))
        with common_initializer(native_class, context=16, seed=17):
            adapted = native_class(embedding, nn.ModuleList(), **options)
        positions = torch.tensor([8, 0, 3, 8])
        observed = adapted.make_initial_hidden(
            4, device="cpu", dtype=torch.bfloat16, positions=positions)
        self.assertTrue(torch.equal(observed, expected[positions]))
        self.assertEqual(adapted.initial_state_seed, 17)

    def test_hook_restored_after_constructor_failure(self):
        original = FakeNativePre.__init__
        with self.assertRaisesRegex(ValueError, "Common Huginn"):
            with common_initializer(FakeNativePre, context=0, seed=17):
                FakeNativePre(nn.Embedding(2, 4), nn.ModuleList())
        self.assertIs(FakeNativePre.__init__, original)

    @skipUnless((UPSTREAM / "loopahead/config.py").exists(), "Initialize the pinned MFH submodule")
    def test_native_and_paper_profiles_keep_original_policy_parameters(self):
        native, paper = huginn_profile(paper=False), huginn_profile(paper=True)
        self.assertEqual((native.recurrence, native.step_size, native.second_depth,
                          native.tree_nodes, native.tree_depth, native.reserve),
                         (32, 4, 12, 8, 6, 2))
        self.assertEqual((paper.recurrence, paper.step_size, paper.second_depth,
                          paper.tree_nodes, paper.tree_depth, paper.reserve),
                         (32, 4, 12, 12, 8, 4))
        for name in ("ngram", "breadth", "max_breadth", "yield_threshold",
                     "warmup_tokens", "mem_fraction_static"):
            self.assertEqual(getattr(native, name), getattr(paper, name))
        self.assertEqual(paper.warmup_tokens, 32)  # Algorithm setting, not benchmark warmup4.
        self.assertEqual(paper.environment["LOOPAHEAD_Q1_TREE_FINAL_WARMUP"], "2")
        self.assertEqual(paper.environment["LOOPAHEAD_Q1_TREE_FINAL_PROBE"], "16")
        self.assertEqual(paper.environment["LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX"], "committed")
        self.assertEqual(paper.environment["LOOPAHEAD_RAVEN_JOINT_Q1_TREE_WIDTHS"], "12")
        record = profile_record(paper, paper=True)
        self.assertEqual(record["profile"], asdict(paper))
        self.assertFalse(record["shared_batch_port"])
        self.assertEqual(record["external_request_batch"], 1)

    @skipUnless((UPSTREAM / "loopahead/config.py").exists(), "Initialize the pinned MFH submodule")
    def test_pinned_source_identity_covers_decision_and_physical_execution(self):
        record = source_identity()
        self.assertTrue(record["tracked_source_unmodified"])
        for name in ("engine/pipeline.py", "engine/executor.py", "engine/request.py",
                     "modeling/components.py", "engine/q1_final_prefix.py",
                     "engine/final_tree_admission.py"):
            self.assertEqual(len(record["files_sha256"]["loopahead/" + name]), 64)
        self.assertEqual(len(digest(record)), 64)

    def test_native_runner_settings_are_forwarded_without_warmup_reinterpretation(self):
        def generate(runner, prompt_ids, max_new_tokens, *, sampling=None, generator=None,
                     draft_ngram=None, draft_max_breadth=8, draft_q1_tree_nodes=0,
                     draft_q1_tree_depth=3, draft_q1_tree_warmup_tokens=0, should_stop):
            pass
        runner = SimpleNamespace(draft_ngram=4, draft_max_breadth=8, draft_q1_tree_nodes=12,
                                 draft_q1_tree_depth=8, draft_q1_tree_warmup_tokens=32)
        options = generation_options(runner, generate)
        self.assertEqual(options, vars(runner))
        self.assertNotIn("sampling", options)
        self.assertNotIn("should_stop", options)
        del runner.draft_ngram
        with self.assertRaisesRegex(ValueError, "missing"):
            generation_options(runner, generate)
