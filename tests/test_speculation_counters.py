"""Exercise real native chain control flow, including zero-hit boundaries."""
import ast
from contextlib import redirect_stdout
from dataclasses import dataclass
import io
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from bench.common import ROOT, UPSTREAM
from scripts.prepare_speculation_audit import prepare


class ChainCounterTests(unittest.TestCase):
    def test_counters_preserve_native_tokens_and_distinguish_zero_hit_causes(self):
        original=UPSTREAM['copyloop']/'src/copyloop/_backends/ouro14'
        with tempfile.TemporaryDirectory(dir=ROOT/'local/tmp') as name:
            directory=Path(name)
            with redirect_stdout(io.StringIO()):
                prepare('copy_test',original,'copyloop',directory)
            native=original/'sglang_recurrent/loopspec/chain_pipeline.py'
            counted=directory/'copy_test/sglang_recurrent/loopspec/chain_pipeline.py'
            cases=[
                ([2,3],[2,3,4],4,[1,2,3,4],2,0,1),
                ([2],[9,0],2,[1,9],1,1,1),
                ([],[2],2,[1,2],0,0,0),
                ([2,3],[2,3,4],3,[1,2,3],2,0,1),
            ]
            for drafts,predictions,budget,expected,comparisons,failures,blocks in cases:
                with self.subTest(drafts=drafts,budget=budget):
                    tokens=[];metrics=[]
                    for index,path in enumerate((native,counted)):
                        module=ModuleType(f'counter_test.chain{index}')
                        module.__package__='counter_test'
                        package=ModuleType('counter_test');package.__path__=[]
                        buckets=ModuleType('counter_test.buckets')
                        buckets.admitted_width=lambda live,count:(count,False)
                        namespace=module.__dict__
                        namespace.update(dataclass=dataclass,os=os,__builtins__=__builtins__,
                            time=__import__('time'),PipelineLane=lambda **kwargs:SimpleNamespace(state=None,**kwargs),
                            draft_lookup_chain=lambda prefix,k:list(drafts))
                        tree=ast.parse(path.read_text())
                        selected=[node for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef))
                                  and node.name in ('Chain','continue_chains')]
                        with patch.dict(sys.modules,{'counter_test':package,'counter_test.buckets':buckets,module.__name__:module}), \
                             patch.dict(os.environ,{'LOOPSPEC_CHAIN_FLATTEN':'0','LOOPSPEC_CHAIN_TRUNCATE':''}):
                            exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),namespace)
                            executor=SimpleNamespace(
                                schedule=SimpleNamespace(chain_k=2,second_step=None,step_size=4,stages=4,
                                                         proposal_stage=0,second_stage=None,max_rows=64),
                                request=SimpleNamespace(prompt_ids=[]),metrics={},
                                forward=lambda lanes:[SimpleNamespace(state=0,prediction=predictions[i],proposed=False)
                                                      for i,lane in enumerate(lanes)],
                                should_stop=lambda ids:len(ids)>=budget,
                                retain_branches=lambda lanes:None)
                            tokens.append(namespace['continue_chains'](1,budget,executor))
                            metrics.append(executor.metrics)
                    self.assertEqual(tokens,[expected,expected])
                    for key in metrics[0]:
                        if key!='drafter_seconds':self.assertEqual(metrics[0][key],metrics[1][key],key)
                    self.assertEqual(metrics[1]['audit_chain_token_comparisons'],comparisons)
                    self.assertEqual(metrics[1]['audit_chain_token_mismatches'],failures)
                    self.assertEqual(metrics[1]['audit_chain_compared_blocks'],blocks)
                    self.assertEqual(metrics[1]['audit_chain_mismatched_blocks'],failures)
