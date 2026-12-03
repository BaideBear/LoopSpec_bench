from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import Lane, Prefill, Request, Runtime
from bench.recurrent.sglang_compat import DecodeRow, SGLangRecurrentDecode
from bench.recurrent.wavefront import WaveFront
from test_recurrent_forest_shared_coda import DepthAwareCoda
from test_recurrent_quiet import work
from test_recurrent_runtime import OracleExecutor
import test_recurrent_sglang_huginn as huginn_tests


class PhysicalBridge(DepthAwareCoda):
    """Use the real metadata staging with a prefix/depth-sensitive model oracle."""
    def __init__(self, test, capacity=1024, depth=32):
        super().__init__(test,target=depth)
        self.native=object.__new__(SGLangRecurrentDecode)
        n=self.native
        n.mapping=torch.full((64,128),-1,dtype=torch.int32)
        n.row_ids=torch.arange(64,dtype=torch.int64)
        n.kv_capacity=capacity*depth
        n.batch_type=SimpleNamespace
        n.mode,n.capture_mode,n.spec_algorithm='decode','null','none'
        self.core_trace=[];self.staged=0
        stage=n._stage
        def counted(rows):
            self.staged+=1
            return stage(rows)
        n._stage=counted
        def core(batch,hidden,injected):
            rows=[DecodeRow(str(i),token,pos,tuple(n.mapping[row,:length].tolist()))
                  for i,(token,pos,length,row) in enumerate(zip(batch.input_ids.tolist(),
                    batch.positions.tolist(),batch.seq_lens.tolist(),batch.req_pool_indices.tolist(),strict=True))]
            self.core_trace.append(tuple((r.token,r.position,r.kv_path) for r in rows))
            self._decode('recurrent',rows)
            self.test.assertTrue(torch.equal(hidden%10,injected%10))
            self.test.assertEqual([r.kv_path[-1] for r in rows],batch.out_cache_loc.tolist())
            # Check that derived state from one forward does not leak into the
            # next reusable base ForwardBatch.
            self.test.assertFalse(hasattr(batch,'derived_from_previous_call'))
            batch.derived_from_previous_call=True
            return SimpleNamespace(hidden=hidden+10)
        n._core=core

    def core_lanes(self,lanes,rows,hidden,injected):
        return self.native.core(rows,hidden,injected)

    def core_quiet(self,*args,**kwargs):
        return self.native.core_quiet(*args,**kwargs)


class QuietExecutionTests(TestCase):
    requests=[Request('a',(2,3,1),18), Request('b',(2,3),14,eos_ids=frozenset((5,))),
              Request('c',(5,6),13)]

    def test_original_loopfill_keeps_suffix_proposals_pruning_emissions_and_physical_calls(self):
        from scripts.probe_forest import ARMS,BULK_QUIET_ARMS
        for nodes in (8,16):
            runs=[];stages=[]
            for window,mode in ((1,None),(8,None),(8,'serial'),(8,'metadata')):
                bridge=PhysicalBridge(self)
                e=huginn_tests.HuginnTimelineTests.executor(32,1024,(4,8,32),bridge)
                e.use_quiet_execution(mode);policies=[];retentions=[]
                retain=e.retain
                def record(delta):
                    retentions.append(delta);return retain(delta)
                e.retain=record
                def make(r):
                    p=LoopFill(r,32,(4,8),nodes=nodes,topk=2,suffix_budget=4,scale=.7,
                               indexed=True,requery=True,audit_emissions=True)
                    policies.append(p);return p
                result=Runtime(e,3,51,quiet_window=window).run(self.requests,make)
                runs.append((work(result),bridge.core_trace,bridge.coda_decode,
                             [d for d in retentions if d.verified or d.discarded],
                             [p.emissions for p in policies]))
                stages.append(bridge.staged)
                self.assertFalse(e.sequences or e.request_coda_groups)
                self.assertEqual(sorted(e.free),list(range(1024)))
                if mode:
                    q=e.quiet_execution_snapshot();self.assertGreater(q['windows'],0)
                    self.assertEqual(q['core_forwards'],result.coalesced_forwards+q['windows'])
                    self.assertEqual(bridge.staged,result.forwards-q['mapping_shifts'])
            for run in runs[1:]:self.assertEqual(runs[0],run)
            self.assertEqual(stages[0],stages[2]);self.assertLess(stages[3],stages[2])
            for mode in ('serial','metadata'):
                label=f'loopfill{nodes}_quiet_{mode}'
                self.assertEqual(ARMS[label],ARMS[f'loopfill{nodes}'])
                self.assertEqual(BULK_QUIET_ARMS[label],mode)
            bridge=PhysicalBridge(self)
            e=huginn_tests.HuginnTimelineTests.executor(32,1024,(4,8,32),bridge)
            ar=Runtime(e,3,3).run(self.requests,lambda r:GreedyPipeline(r,32))
            self.assertEqual({k:r.tokens for k,r in result.requests.items()},
                             {k:r.tokens for k,r in ar.requests.items()})

    def test_r24_feedback_executes_without_crossing_coda_or_changing_target_semantics(self):
        from scripts.probe_forest import ARMS,probe_depths
        references=[]
        for suffix in ('','local'):
            label=f'feedback3r81624raw{suffix}_shared_events_quiet_metadata'
            cfg=ARMS[label][2]
            old=ARMS[f'feedback3r816raw{suffix}_shared_events_quiet_metadata'][2]
            self.assertEqual({k for k in cfg if cfg[k]!=old[k]},{'readout_depths'})
            self.assertEqual(probe_depths('huginn-3.5b',['ar',label]),(32,(4,8,16,24)))
            with self.assertRaises(ValueError):probe_depths('ouro-1.4b',[label])
            runs=[]
            for mode in (None,'serial','metadata'):
                bridge=PhysicalBridge(self)
                e=huginn_tests.HuginnTimelineTests.executor(32,1024,(4,8,16,24,32),bridge)
                e.use_quiet_execution(mode)
                c=ForestController(32,(4,8),config=ForestConfig(**cfg),loopfill=ARMS[label][1])
                result=Runtime(e,3,12,quiet_window=8).run(self.requests,c.make_policy,batch_policy=c)
                runs.append((work(result),bridge.core_trace,bridge.coda_decode,c.diagnostics()['work']))
                self.assertTrue(all(24 in p.generation_counts for p in c.trees.values()))
                self.assertGreater(bridge.exact_reads,0)
                self.assertFalse(e.sequences or e.request_coda_groups)
                self.assertEqual(sorted(e.free),list(range(1024)))
                references.append({k:r.tokens for k,r in result.requests.items()})
            self.assertEqual(runs[0],runs[1]);self.assertEqual(runs[1],runs[2])
        bridge=PhysicalBridge(self)
        e=huginn_tests.HuginnTimelineTests.executor(32,1024,(4,8,16,24,32),bridge)
        ar=Runtime(e,3,3).run(self.requests,lambda r:GreedyPipeline(r,32))
        for output in references:self.assertEqual(output,{k:r.tokens for k,r in ar.requests.items()})

    def test_all_physical_calls_target_prefixes_and_rollback_match(self):
        for method in ('ar','wavefront','forest'):
            for suffix in ((0,2) if method=='forest' else (0,)):
                runs=[];counts=[]
                for mode in (None,'serial','metadata'):
                    bridge=PhysicalBridge(self)
                    e=huginn_tests.HuginnTimelineTests.executor(32,1024,(8,16,32),bridge)
                    e.use_quiet_execution(mode)
                    c=ForestController(32,(8,16),config=ForestConfig(4,prune_nodes=3,fast_prepare=True,
                        event_accounting=True,share_readout_cache=True),loopfill=dict(suffix_budget=suffix,indexed=True))
                    make={'ar':lambda r:GreedyPipeline(r,32),'wavefront':lambda r:WaveFront(r,32,8),
                          'forest':c.make_policy}[method]
                    result=Runtime(e,3,12,quiet_window=8).run(self.requests,make,
                              batch_policy=c if method=='forest' else None)
                    runs.append((work(result),bridge.core_trace,bridge.coda_decode,
                                 c.diagnostics()['work'] if method=='forest' else None))
                    q=e.quiet_execution_snapshot();counts.append(bridge.staged)
                    self.assertFalse(e.sequences or e.request_coda_groups)
                    self.assertEqual(sorted(e.free),list(range(1024)))
                    if mode is not None:
                        self.assertGreater(q['windows'],0)
                        self.assertEqual(q['core_forwards'],result.coalesced_forwards+q['windows'])
                        self.assertEqual(q['mapping_shifts'],result.coalesced_forwards if mode=='metadata' else 0)
                        self.assertEqual(bridge.staged,result.forwards-q['mapping_shifts'])
                with self.subTest(method=method,suffix=suffix):
                    self.assertEqual(runs[0],runs[1]);self.assertEqual(runs[1],runs[2])
                    self.assertEqual(counts[0],counts[1]);self.assertLess(counts[2],counts[1])

    def test_rejects_coda_endpoints_and_paused_ancestors_before_gpu_work(self):
        e=huginn_tests.HuginnTimelineTests.executor(32,1024,(8,16,32),PhysicalBridge(self))
        e.use_quiet_execution('metadata')
        request=Request('a',(2,3,1),18)
        e.prefill((Prefill(request,32,(8,16)),))
        a=Lane(('a',0),None,3,2,0)
        with self.assertRaisesRegex(ValueError,'checkpoint'):e.advance_quiet((a,),8)
        self.assertFalse(e.sequences['a'].nodes)
        e.advance_quiet((a,),2)
        b=Lane(('a',1),a.key,4,3,0)
        before=len(e.bridge.core_trace)
        with self.assertRaisesRegex(ValueError,'paused causal'):e.advance_quiet((b,),3)
        self.assertEqual(len(e.bridge.core_trace),before)
        e.close('a');self.assertEqual(sorted(e.free),list(range(1024)))

    def test_disabled_invalid_leases_modes_and_storage_are_rejected(self):
        e=huginn_tests.HuginnTimelineTests.executor(32,16,(8,16,32),PhysicalBridge(self,capacity=16))
        for mode in ('wrong',True):
            with self.assertRaises(ValueError):e.use_quiet_execution(mode)
        e._slot_ids[0],e._slot_ids[1]=e._slot_ids[1],e._slot_ids[0]
        with self.assertRaisesRegex(ValueError,'contiguous'):e.use_quiet_execution('metadata')
        e._slot_ids=list(range(1,513))
        for attr in ('tensor_state_bank_enabled','frontier_state_cache_enabled'):
            setattr(e,attr,True)
            with self.assertRaises(ValueError):e.use_quiet_execution('serial')
            setattr(e,attr,False)
        with self.assertRaises(ValueError):e.advance_quiet((Lane(('a',0),None,0,1,0),),2)

    def test_window_staging_keeps_padding_lease_rows_and_shifted_writes_exact(self):
        traces=[]
        for reuse in (False,True):
            b=PhysicalBridge(self,capacity=16,depth=4)
            # Stage-only spy; these inputs deliberately use different lengths,
            # branch paths and recurrent phases. No fake model KV prefill needed.
            calls=[]
            def core(batch,hidden,injected):
                calls.append((b.native.mapping[:3,:4].clone(),batch.out_cache_loc.clone(),batch.positions.clone()))
                return SimpleNamespace(hidden=hidden+1)
            b.native._core=core
            rows=(DecodeRow('a',2,1,(1,2)),DecodeRow('b',3,3,(17,18,19,20)),
                  DecodeRow('a',4,2,(1,2,5)))
            with patch.object(b.native,'_stage',wraps=b.native._stage) as staged:
                out=b.core_quiet(rows,torch.zeros((3,2)),torch.ones((3,2)),3,16,reuse_metadata=reuse)
                self.assertEqual(staged.call_count,1 if reuse else 3)
            self.assertTrue(torch.equal(out.hidden,torch.full((3,2),3)))
            self.assertTrue(torch.all(b.native.mapping[3:]==-1))
            traces.append(calls)
            for count in (0,1,True,4):
                with self.assertRaises(ValueError):b.core_quiet(rows,torch.zeros((3,2)),None,count,16,reuse_metadata=reuse)
        for one,two in zip(*traces,strict=True):
            for a,b in zip(one,two,strict=True):self.assertTrue(torch.equal(a,b))

    def test_runtime_bulk_contract_and_failure_cleanup(self):
        class BulkOracle(OracleExecutor):
            quiet_execution_mode='serial'
            bad=False
            def advance_quiet(self,lanes,iterations):
                for i in range(iterations):
                    self.advance(tuple(replace(lane,loop=lane.loop+i) for lane in lanes))
                return {'unexpected':None} if self.bad else {}
        normal=Runtime(OracleExecutor(),3,3,quiet_window=8).run(self.requests,lambda r:GreedyPipeline(r,32))
        e=BulkOracle()
        actual=Runtime(e,3,3,quiet_window=8).run(self.requests,lambda r:GreedyPipeline(r,32))
        self.assertEqual(work(normal),work(actual))
        e.bad=True
        with self.assertRaisesRegex(ValueError,'unexpected readouts'):
            Runtime(e,3,3,quiet_window=8).run(self.requests,lambda r:GreedyPipeline(r,32))
        self.assertFalse(e.prompts or e.nodes)
