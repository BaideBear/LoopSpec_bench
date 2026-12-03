from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from bench.recurrent.loopspec import LoopSpec
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Lane, Prefill, Request, Runtime
from test_recurrent_quiet import work
import test_recurrent_quiet_execution as quiet_tests
import test_recurrent_sglang_huginn as huginn_tests


class AtomicExecutionTests(TestCase):
    def test_probe_reserves_pinned_dual_frontier_bound(self):
        from scripts.probe_forest import probe_row_capacity, probe_depths
        for suffix in ('','_cycle_serial','_cycle_metadata'):
            arms=['ar','loopspec_dual'+suffix]
            self.assertEqual(probe_row_capacity(32,4,arms),54)
            self.assertEqual(probe_row_capacity(32,8,arms),49)
            self.assertEqual(probe_depths('huginn-3.5b',arms),(32,(4,8,16)))

    def executor(self):
        return huginn_tests.HuginnTimelineTests.executor(32,1024,(4,8,16,32),quiet_tests.PhysicalBridge(self))

    def test_single_dual_and_mixed_stride_preserve_every_core_coda_plan_and_commit(self):
        requests=quiet_tests.QuietExecutionTests.requests
        for stride in (4,8,'mixed'):
            for second in (None,2):
                runs=[];stages=[]
                for mode in (None,'serial','metadata'):
                    e=self.executor();e.use_quiet_execution(mode)
                    events=[]
                    class TracedLoopSpec(LoopSpec):
                        def step(self,lanes,readouts):
                            delta=super().step(lanes,readouts)
                            events.append((lanes,readouts.copy(),delta,tuple(self.output)))
                            return delta
                    def make(r):
                        s=4 if stride=='mixed' and r.request_id=='a' else 8 if stride=='mixed' else stride
                        return TracedLoopSpec(r,32,s,second)
                    result=Runtime(e,3,64,atomic_cycles=mode is not None).run(requests,make)
                    runs.append((work(result),e.bridge.core_trace,e.bridge.coda_decode,events))
                    stages.append(e.bridge.staged)
                    self.assertFalse(e.sequences or e.request_coda_groups)
                    self.assertEqual(sorted(e.free),list(range(1024)))
                    if mode is not None:
                        q=e.quiet_execution_snapshot()
                        self.assertGreater(q['windows'],0)
                        self.assertEqual(q['windows'],result.atomic_bulk_windows)
                        self.assertEqual(q['core_forwards'],result.atomic_bulk_forwards)
                        self.assertEqual(result.scheduler_steps+result.atomic_extra_forwards,result.forwards)
                        self.assertEqual(result.coalesced_forwards,0)
                        self.assertEqual(e.bridge.staged,result.forwards-q['mapping_shifts'])
                with self.subTest(stride=stride,second=second):
                    self.assertEqual(runs[0],runs[1]);self.assertEqual(runs[1],runs[2])
                    self.assertEqual(stages[0],stages[1]);self.assertLess(stages[2],stages[1])
                e=self.executor()
                ar=Runtime(e,3,3).run(requests,lambda r:GreedyPipeline(r,32))
                self.assertEqual({k:v.tokens for k,v in ar.requests.items()},
                                 {k:v.tokens for k,v in result.requests.items()})

    def test_horizon_respects_physical_checkpoint_even_without_requested_logits(self):
        e=self.executor();e.use_quiet_execution('metadata')
        e.prefill((Prefill(Request('a',(2,3),18),32,(4,8,16)),))
        lane=Lane(('a',0),None,2,4,0)
        self.assertEqual(e.atomic_quiet_horizon((lane,),8),3)
        self.assertEqual(e.atomic_quiet_horizon((replace(lane,loop=3),),8),1)
        for field in (dict(pack=True),dict(tree_pack=True),dict(readout='draft'),dict(iterations=4)):
            self.assertEqual(e.atomic_quiet_horizon((replace(lane,**field),),8),1)
        e.close('a')

    def test_unsupported_policies_bad_horizons_and_unexpected_results_clean_up(self):
        e=self.executor();e.use_quiet_execution('metadata')
        requests=quiet_tests.QuietExecutionTests.requests
        for option in (dict(atomic_cycles=1),dict(atomic_cycles=True,quiet_window=8)):
            with self.assertRaises(ValueError):Runtime(e,3,64,**option)
        with self.assertRaisesRegex(ValueError,'qualified'):
            Runtime(e,3,64,atomic_cycles=True).run(requests,lambda r:GreedyPipeline(r,32))
        for value in (0,9,True):
            with patch.object(e,'atomic_quiet_horizon',return_value=value):
                with self.assertRaisesRegex(ValueError,'horizon'):
                    Runtime(e,3,64,atomic_cycles=True).run(requests,lambda r:LoopSpec(r,32,8))
            self.assertFalse(e.sequences);self.assertEqual(sorted(e.free),list(range(1024)))
        with patch.object(e,'advance_quiet',return_value={'unexpected':None}):
            with self.assertRaisesRegex(ValueError,'wrong decode'):
                Runtime(e,3,64,atomic_cycles=True).run(requests,lambda r:LoopSpec(r,32,8))
        self.assertFalse(e.sequences);self.assertEqual(sorted(e.free),list(range(1024)))
