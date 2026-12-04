"""Explicit scheduling estimates for missing Ouro-2.6B inputs, never timings.

Only the batch axis may exceed a measured FP16 surface. Contexts, model,
precision, draft depths, layouts and original held-out width remain checked.
This opt-in approximation does not restore missing calibration bytes.
"""
from collections import Counter

from .packloop_calibration import _segment


RULE = 'linear_batch_boundary_scaling_v1'


class BatchBoundaryCosts:
    def __init__(self, measured, maximum_batch):
        if (type(maximum_batch) is not int or maximum_batch not in (32,64)
                or measured.batches[0]!=1 or measured.batches[-1] not in (16,32)
                or maximum_batch<=measured.batches[-1]):
            raise ValueError('Batch estimates need a measured 1..16/32 surface and a larger explicit 32/64 bound')
        self.measured = measured
        self.measured_limit = measured.batches[-1]
        self.maximum_batch = maximum_batch
        self.measured_lookups = self.estimated_lookups = 0

    def require_coverage(self, batch, min_context, max_context, widths):
        if type(batch) is not int or not 1<=batch<=self.maximum_batch:
            raise ValueError('Batch estimate exceeds its declared live-count bound')
        self.measured.require_coverage(min(batch,self.measured_limit),min_context,max_context,widths)

    def __call__(self, contexts, width):
        n = len(contexts)
        if not 1<=n<=self.maximum_batch:
            raise ValueError('Batch estimate exceeds its declared live-count bound')
        if n<=self.measured_limit:
            result = self.measured(contexts,width)
            self.measured_lookups += 1
            return result
        if type(width) is not int or width not in self.measured.widths:
            raise ValueError('PackLoop shallow width was not calibrated')
        # At n>Bmax retain the original per-context mixture, evaluate exactly
        # at measured Bmax, then scale both component seconds by n/Bmax.
        # No fabricated grid point or modified source artifact is produced.
        narrow = wide = 0.0
        for context,count in Counter(contexts).items():
            lo,hi,weight = _segment(self.measured.contexts,context)
            for length,factor in ((lo,1-weight),(hi,weight)):
                if factor:
                    fn,fw = self.measured._grid[self.measured_limit,length,width]
                    narrow += fn*count*factor
                    wide += fw*count*factor
        self.estimated_lookups += 1
        return narrow/self.measured_limit,wide/self.measured_limit


def qualify_estimate(cell, source_cell, artifact):
    source_batch = 16 if cell.get('draft')==1 else 32
    if (cell.get('model')!='ouro-2.6b' or cell.get('target_depth')!=4
            or cell.get('draft') not in (1,2) or cell.get('batch') not in (32,64)
            or cell['batch']<=source_batch or cell.get('share_prompt_kv') is not False
            or cell.get('workload') not in ('historical','independent')
            or source_cell.get('batch')!=source_batch
            or source_cell.get('workload') not in ('historical','independent')
            or any(source_cell.get(k)!=cell.get(k) for k in ('model','draft','target_depth','share_prompt_kv'))
            or artifact.get('identity',{}).get('model')!='ouro-2.6b'
            or artifact['identity'].get('dtype')!='torch.float16'
            or artifact.get('draft_depth')!=cell['draft'] or artifact.get('depth')!=4
            or artifact.get('schema')!='packloop-sglang-layout-attention-v2'
            or artifact.get('block')!=8 or artifact.get('batches',[])[-1:]!=[source_batch]):
        raise ValueError('Batch estimates require the matching original FP16 Ouro-2.6B draft/layout surface')
    return dict(rule=RULE,source_batch=source_batch,requested_batch=cell['batch'],
        source_workload=source_cell['workload'],source_draft=cell['draft'],
        estimated_live_batches=list(range(source_batch+1,cell['batch']+1)),
        context_extrapolation=False,new_gpu_measurements=0,
        limitation='EOQ costs above the measured batch axis are linear estimates; actual throughput is measured separately. No same-card tuning guarantee.')


def comparison_estimated_inputs(archive, cell, source_cell):
    from .forest_costs import archived_inputs, _requested_width
    try:
        return archived_inputs(archive,cell)
    except ValueError as error:
        if not str(error).startswith('Missing original calibration bytes: '): raise
        missing = str(error).split(': ',1)[1]
    values,provenance = archived_inputs(archive,source_cell)
    estimate = qualify_estimate(cell,source_cell,values['calibration'])
    width,reference = _requested_width(archive,cell)
    return dict(values,width=width,batch_cost_source_cell=source_cell,batch_cost_estimation=estimate),dict(
        provenance,width=reference['width'],requested_original_receipt_sha256=reference['original_receipt_sha256'],
        unavailable_original_calibration_sha256=missing,
        reuse_reason='Missing original batch cost bytes; explicitly estimate the batch axis from the same-model FP16 original surface. No new calibration.')
