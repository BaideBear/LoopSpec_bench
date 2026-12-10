import ast
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.recurrent.mfh_native import (
    computed_q1_prerequisite, huginn_profile, pre_request_profile_probe,
    raven_joint_graph_prerequisite, raven_profile_runner_settings, UPSTREAM)


class MFHProfilePrerequisiteTests(TestCase):
    def test_published_paper_profile_is_rejected_before_gpu_load(self):
        profile = huginn_profile(paper=True)
        with self.assertRaisesRegex(ValueError, "without ordinary"):
            computed_q1_prerequisite(profile, dict(profile.environment))

    def test_explicit_repair_changes_exactly_one_prerequisite(self):
        profile = huginn_profile(paper=True)
        before = dict(profile.environment)
        environment = dict(before)
        receipt = computed_q1_prerequisite(profile, environment, repair=True)
        key = "LOOPAHEAD_LOOPAHEAD_ORDINARY_Q1_TOPK"
        self.assertEqual(environment, before | {key: "1"})
        self.assertEqual(environment["LOOPAHEAD_Q1_TREE_COMPUTED_LOGITS"], "available")
        self.assertEqual(receipt["changes"], {key: dict(before=None, after="1")})
        self.assertFalse(receipt["exact_author_configuration"])
        self.assertFalse(receipt["upstream_source_modified"])
        self.assertEqual(dict(profile.environment), before)

    def test_existing_q1_readouts_are_not_overwritten(self):
        environment = {"LOOPAHEAD_Q1_TREE_COMPUTED_LOGITS": "available",
                       "LOOPAHEAD_LOOPAHEAD_UPDATE_LEVELS": "q1,final"}
        receipt = computed_q1_prerequisite(SimpleNamespace(tree_nodes=12), environment)
        self.assertEqual(receipt["changes"], {})
        self.assertNotIn("LOOPAHEAD_LOOPAHEAD_ORDINARY_Q1_TOPK", environment)

    def test_repair_does_not_invent_a_disabled_tree(self):
        with self.assertRaisesRegex(ValueError, "without ordinary"):
            computed_q1_prerequisite(SimpleNamespace(tree_nodes=0),
                {"LOOPAHEAD_Q1_TREE_COMPUTED_LOGITS": "available"}, repair=True)

    def test_raven_causal_profile_requires_parallel_graph_family(self):
        profile = huginn_profile(paper=True)
        self.assertEqual(raven_profile_runner_settings(profile, profile.environment),
                         {"draft_raven_parallel_tree": True})
        self.assertEqual(raven_profile_runner_settings(profile, {}), {})
        with self.assertRaisesRegex(ValueError, "enabled Q1"):
            raven_profile_runner_settings(SimpleNamespace(tree_nodes=0), profile.environment)

    def test_cpu_constructor_probe_cannot_run_in_a_gpu_worker(self):
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}):
            with self.assertRaisesRegex(ValueError, "isolated CPU"):
                pre_request_profile_probe(None, None, pre_layers=2, post_layers=2)

    def test_joint_graph_profile_requires_and_records_its_attention_mode(self):
        environment = dict(huginn_profile(paper=True).environment)
        with self.assertRaisesRegex(ValueError, "per-node"):
            raven_joint_graph_prerequisite(environment)
        before = dict(environment)
        receipt = raven_joint_graph_prerequisite(environment, repair=True)
        self.assertEqual(environment, before | {"LOOPAHEAD_TREE_DECODE_ATTENTION": "1"})
        self.assertEqual(receipt["changes"],
                         {"LOOPAHEAD_TREE_DECODE_ATTENTION": dict(before=None, after="1")})

    def test_repair_satisfies_actual_upstream_joint_graph_guards_on_cpu(self):
        path = UPSTREAM/"loopahead/engine/joint_core.py"
        parsed = ast.parse(path.read_text())
        cls, = [n for n in parsed.body if isinstance(n, ast.ClassDef)
                and n.name == "RavenJointCoreGraphs"]
        init, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"]
        guards = []
        for statement in init.body:
            if isinstance(statement, ast.Assign) and any(
                    isinstance(target, ast.Attribute) and target.attr == "graph"
                    for target in statement.targets):
                break
            guards.append(statement)
        self.assertEqual(len(guards), 3)
        init.body = guards
        cls.body = [n for n in cls.body if isinstance(n, ast.Assign)] + [init]
        module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
        scope = {"os": os}
        exec(compile(module, str(path), "exec"), scope)
        native = scope["RavenJointCoreGraphs"]
        profile = huginn_profile(paper=True)
        environment = dict(profile.environment)
        graph = SimpleNamespace(tree_decode_attention=False,
            model_runner=SimpleNamespace(model=SimpleNamespace(spec=SimpleNamespace(family="raven")),
                tp_group=SimpleNamespace(world_size=1), server_args=SimpleNamespace(page_size=1)),
            attn_backend=SimpleNamespace(sliding_window_size=None))
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ValueError, "TP1/page1/per-node"):
                native(graph)
            raven_joint_graph_prerequisite(os.environ, repair=True)
            graph.tree_decode_attention = os.environ["LOOPAHEAD_TREE_DECODE_ATTENTION"] == "1"
            native(graph)
