from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import ROOT, read_json, write_json
from bench.recurrent.matrix import OURO_DEPTH
from bench.recurrent.packloop_controls import PAPER_WAVEFRONT_TAIL
from scripts.run_packloop_gsm8k_band import execute, plan_band


class PackLoopBandTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_json(self.root / "models/Ouro-2.6B/config.json",
                   dict(num_hidden_layers=48, num_key_value_heads=16, head_dim=128))

    def plan(self, context=4096, batch=64):
        return plan_band(self.root, self.root / "cohort.json", "frozen", "ouro-2.6b", context,
                         batch, 80 * 2**30, self.root)

    def test_plan_prechecks_long_context_and_keeps_requested_tiers(self):
        plan = self.plan()
        self.assertEqual([r["batch"] for r in plan["cells"]], [1, 2, 4, 8, 16, 32, 64])
        self.assertEqual([r["status"] for r in plan["cells"]],
                         ["planned"] * 4 + ["kv_capacity_precheck"] * 3)
        calibration, width = (row[2] for row in plan["tuning_steps"])
        self.assertEqual(calibration[-3:], ["4096", "4160", "4223"])
        self.assertEqual(width[width.index("--max-batch") + 1], "8")
        self.assertEqual(plan["cells"][4]["runtime_kv_bytes"], (4 * 16 * 4224 + 1) * 48 * 16 * 128 * 4)
        self.assertNotIn("steps", plan["cells"][-1])

    def test_backlogged_sizes_are_disjoint_and_have_refill_work(self):
        plan = self.plan(context=256)
        for row in plan["cells"]:
            self.assertGreater(row["requests"], 2 * row["batch"])
            options = row["steps"][0][2]
            actual = [int(options[i + 1]) for i, opt in enumerate(options) if opt == "--sample-set"]
            self.assertEqual(actual, row["sample_sets"])
            self.assertIn("--single-pass", options)
            self.assertNotIn("--reference", options)
        self.assertEqual(plan["cells"][-1]["sample_sets"], [0, 1, 2])

    def test_opt_in_paper_baselines_only_change_the_timed_pair_command(self):
        plain = self.plan()
        paper = plan_band(self.root, self.root / "cohort.json", "frozen", "ouro-2.6b", 4096,
                          64, 80 * 2**30, self.root, paper_baselines=True)
        self.assertIs(paper.pop("paper_baselines"), True)
        for cell in paper["cells"]:
            if cell["status"] == "planned":
                self.assertEqual(cell["steps"][0][2].pop(), "--paper-baselines")
        self.assertEqual(paper, plain)

    def test_memory_fraction_reaches_every_stage_without_changing_selected_inputs(self):
        altered = plan_band(self.root, self.root / "cohort.json", "frozen", "ouro-2.6b", 4096,
                            64, 80 * 2**30, self.root, memory_fraction=0.92)
        self.assertEqual(altered.pop("sglang_memory_fraction"), 0.92)
        pairs = [step for cell in altered["cells"] for step in cell.get("steps", [])]
        for _, _, options in [*altered["tuning_steps"], *pairs]:
            self.assertEqual(options[-2:], ["--sglang-memory-fraction", "0.92"])
            del options[-2:]
        self.assertEqual(altered, self.plan())

    def test_paper_wavefront_reserve_applies_to_shared_arena_and_keeps_selected_queue(self):
        def plan(tail):
            return plan_band(self.root, self.root / "cohort.json", "frozen", "ouro-2.6b", 4096,
                             64, 80 * 2**30, self.root, paper_baselines=True, wavefront_tail=tail)

        new = plan(PAPER_WAVEFRONT_TAIL)
        self.assertEqual(new["wavefront_tail_slots_per_request"], PAPER_WAVEFRONT_TAIL)
        for previous, fixed in zip(plan(0)["cells"], new["cells"], strict=True):
            self.assertEqual(fixed["runtime_kv_bytes"] - previous["runtime_kv_bytes"],
                             OURO_DEPTH * fixed["batch"] * PAPER_WAVEFRONT_TAIL * 48 * 16 * 128 * 4)
            self.assertEqual({k: v for k, v in fixed.items() if k != "runtime_kv_bytes"},
                             {k: v for k, v in previous.items() if k != "runtime_kv_bytes"})

    def test_tuning_is_shared_and_one_failed_cell_does_not_stop_the_band(self):
        events = []
        plan = self.plan(context=256, batch=4)

        def run(path, stage, command):
            events.append((path.name, stage))
            output = Path(command[command.index("--output") + 1])
            if path.name == "b2":
                (path / "pair.log").write_text("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB.\n")
                return 1
            write_json(output, {"status": "ok"})
            return 0

        self.assertEqual(execute(plan, self.root, {"inputs": {}}, run), 1)
        self.assertEqual(events, [("tuning", "calibration"), ("tuning", "width"),
                                  ("b1", "pair"), ("b2", "pair"), ("b4", "pair")])
        rows = read_json(self.root / "band.json")["cells"]
        self.assertEqual([row["status"] for row in rows], ["ok", "failed", "ok"])
        self.assertEqual(rows[1]["failure"]["kind"], "cuda_oom")
        self.assertEqual(rows[1]["failure_stage"], "pair")
        inputs = read_json(self.root / "b4/pipeline.json")["manifest"]["inputs"]
        self.assertEqual(set(inputs), {str(self.root / "tuning" / f"{name}.json")
                                       for name in ("calibration", "width")})

    def test_tuning_mismatch_does_not_start_a_timed_pair(self):
        plan = self.plan(context=256, batch=2)

        def run(path, stage, command):
            self.assertEqual(path.name, "tuning")
            write_json(Path(command[-1]), {"status": "mismatch" if stage == "width" else "ok"})
            return int(stage == "width")

        self.assertEqual(execute(plan, self.root, {"inputs": {}}, run), 1)
        self.assertEqual([(r["status"], r["failure_stage"]) for r in plan["cells"]],
                         [("tuning_failed", "width")] * 2)
        self.assertEqual(len({r["receipt_sha256"] for r in plan["cells"]}), 1)
