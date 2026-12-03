from copy import deepcopy
from unittest import TestCase

from bench.common import digest
from bench.recurrent.packloop_calibration import LAYOUTS
from bench.recurrent.packloop_ragged import (
    APPROXIMATE_COSTS, CostSurface, DRAFTS, RAGGED_AUDIT, WIDTHS, load_ragged_costs, ragged_cost_provenance,
)
from bench.recurrent.runtime import Request


class RaggedPackloopCostsTests(TestCase):
    def binding(self, panel):
        share = panel == "historical"
        if share:
            slots = [("short",) * 64, ("long",) * 64]
            records = {"short": ((1,) * 7, None), "long": ((2,) * 13, None)}
        else:
            slots = [tuple(f"sample-{i}" for i in range(64))]
            records = {key: ((1,) * (7 + i % 4), None) for i, key in enumerate(slots[0])}
        identity = dict(model="huginn-3.5b", kv_layout="huginn_role_compact", native_packloop_sha256="native",
                        gpu_uuid="card")
        args = dict(identity=identity, draft=8, workload=panel, slots=slots, records=records, tokens=5,
                    plan_sha="mixed64", shared_prompt_kv=share)
        prompts = [[len(records[key][0]) for key in batch] for batch in slots]
        domain = CostSurface(panel, prompts, args["tokens"] - 1)
        points = []
        for key, _ in domain.points():
            prefix, count, _, _ = key
            deltas = [dict(layout=layout, draft=draft, width=width,
                           overflow_seconds=prefix + count + width + draft + (layout == "split"), wide_seconds=2.)
                      for layout in LAYOUTS for draft in DRAFTS for width in WIDTHS]
            points.append(dict(key=list(key), cost_deltas=deltas))
        artifact = dict(kind=RAGGED_AUDIT, status="complete", missing_indices=[], identity=identity,
                        panel=panel, slots_sha256=digest(slots), mixed64_plan_sha256="mixed64", expected_points=len(points),
                        verified_points=len(points), points=points, holdout_errors=[{"active": 64}])
        return artifact, args

    def test_live_lookup_uses_the_original_shared_prefix_and_drains_to_one_request(self):
        for panel in ("historical", "independent"):
            with self.subTest(panel=panel):
                artifact, args = self.binding(panel)
                costs = load_ragged_costs(artifact, **args)
                for batch in args["slots"]:
                    requests = [Request(str(i), args["records"][key][0], 5) for i, key in enumerate(batch)]
                    prefix = len(requests[0].prompt) if panel == "historical" else 0
                    for layout, cost in costs.items():
                        lookup = cost.for_requests(requests)
                        for n in (64, 57, 32, 1):
                            contexts = tuple(len(request.prompt) + i % 4 for i, request in enumerate(requests[-n:]))
                            self.assertAlmostEqual(lookup(contexts, 3)[0], prefix + n + 3 + 8 + (layout == "split"))
                            self.assertAlmostEqual(lookup(contexts, 3)[1], 2.)
                        with self.assertRaises(ValueError):
                            lookup((3000,), 3)

    def test_rejects_partial_costs_wrong_gpu_and_a_mismatched_prompt_sharing_regime(self):
        artifact, args = self.binding("historical")
        for change in (dict(status="partial"), dict(holdout_errors=[]), dict(slots_sha256="unrelated"),
                       dict(missing_indices=[1]), dict(points=artifact["points"][:-1])):
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                load_ragged_costs(artifact | change, **args)
        with self.assertRaisesRegex(ValueError, "hardware"):
            load_ragged_costs(artifact, **dict(args, identity=args["identity"] | {"gpu_uuid": "other"}))
        with self.assertRaisesRegex(ValueError, "compact native Huginn B=64"):
            load_ragged_costs(artifact, **dict(args, shared_prompt_kv=False))
        changed = deepcopy(artifact)
        changed["points"][0]["cost_deltas"][0]["wide_seconds"] = 9
        with self.assertRaisesRegex(ValueError, "share the measured block"):
            load_ragged_costs(changed, **args)

    def test_opt_in_fills_historical_gaps_and_keeps_source_gpu(self):
        artifact, args = self.binding("historical")
        gpu = "NVIDIA A800-SXM4-80GB"
        artifact["identity"] = artifact["identity"] | {"gpu": gpu}
        args["identity"] = artifact["identity"] | {"gpu_uuid": "target"}
        missing = len(artifact["points"]) - 1
        artifact.update(status="partial", missing_indices=[missing], verified_points=missing,
                        points=artifact["points"][:-1])
        before = digest(artifact)
        costs = load_ragged_costs(artifact, **args, allow_approximation=True)
        requests = [Request(str(i), (2,) * 13, 5) for i in range(64)]
        for cost in costs.values():
            self.assertEqual(cost.for_requests(requests)((17,) * 64, 3)[1], 2.)
        self.assertEqual(digest(artifact), before)
        self.assertEqual(ragged_cost_provenance(artifact, args["identity"]), {
            "estimation": APPROXIMATE_COSTS, "measured_points": missing, "estimated_points": 1,
            "source_gpu_uuid": "card", "runtime_gpu_uuid": "target",
        })
        args["identity"]["native_packloop_sha256"] = "other-kernel"
        with self.assertRaisesRegex(ValueError, "hardware"):
            load_ragged_costs(artifact, **args, allow_approximation=True)
