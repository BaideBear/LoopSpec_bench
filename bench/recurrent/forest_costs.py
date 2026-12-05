"""Bind archived PackLoop inputs without recalibration or altered measurements."""
from hashlib import sha256
import json
import tarfile

from bench.common import decode_json_bytes
from .packloop_calibration import layout_costs
from .packloop_width import verify_width_artifact

# These affect timing, so reuse is an explicitly approximate scheduling input.
# Model, arithmetic, software versions and attention implementation still match.
TRANSFER_FIELDS = frozenset(('gpu_uuid', 'native_packloop_sha256'))


def borrowed_ragged_geometry(cell, source, *, records=None, tokens=None):
    """Qualify a B32 lookup inside the original, unchanged B64 cost domain.

    Historical groups must keep identical prompts and ordering. Independent
    groups require every possible live subset/decode-progress envelope to fit;
    sampling a few context vectors is insufficient. This is explicit source
    reuse, never recovery of missing B32 measurement bytes.
    """
    panel = cell.get('workload')
    if (cell.get('model')!='huginn-3.5b' or cell.get('batch')!=32 or cell.get('target_depth')!=32
            or panel not in ('historical','independent') or cell.get('share_prompt_kv') is not (panel=='historical')
            or source.get('batch')!=64 or any(source.get(k)!=cell.get(k)
                for k in ('model','workload','draft','target_depth','share_prompt_kv'))
            or not cell.get('samples') or not source.get('samples')
            or any(len(group)!=32 for group in cell['samples'])
            or any(len(group)!=64 for group in source['samples'])):
        raise ValueError('Borrowed ragged costs require a matching Huginn B64 source for B32')
    from bench.common import digest
    base = dict(requested_batch=32,source_batch=64,source_slots_sha256=digest(source['samples']),
                requested_slots_sha256=digest(cell['samples']))
    if panel=='historical':
        if len(cell['samples'])!=len(source['samples']):
            raise ValueError('Borrowed ragged costs cannot change original group IDs, order or sharing')
        for requested,original in zip(cell['samples'],source['samples'],strict=True):
            if (len(set(requested))!=1 or len(set(original))!=1 or requested[0]!=original[0]):
                raise ValueError('Borrowed ragged costs cannot change original group IDs, order or sharing')
        return dict(base, coverage='Existing source surface includes every active count 1..32 and the same group prompts')
    if records is None or type(tokens) is not int or tokens<2:
        raise ValueError('Borrowed ragged independent costs need actual records and the decode budget')
    from .packloop_ragged import CostSurface
    try:
        original = [tuple(len(records[k][0]) for k in group) for group in source['samples']]
        requested = [tuple(sorted(len(records[k][0]) for k in group)) for group in cell['samples']]
    except (KeyError, TypeError):
        raise ValueError('Borrowed ragged independent costs need every original input record') from None
    domain = CostSurface('independent', original, tokens-1)
    witnesses = []
    for i, lengths in enumerate(requested):
        for n in range(1,33):
            e = domain.envelopes[n]
            bounds = (sum(lengths[:n]), sum(lengths[-n:])+n*(tokens-1),
                      lengths[n-1], lengths[-1]+tokens-1, lengths[0])
            covered = (e.low_total<=bounds[0] and e.high_total>=bounds[1]
                       and e.low_peak<=bounds[2] and e.high_peak>=bounds[3] and e.row_floor<=bounds[4])
            # Any real vector also obeys ceil(total/n) <= peak and
            # peak <= total-(n-1)*floor, covering the sloped peak boundary.
            if not covered:
                raise ValueError(f'Borrowed ragged independent group {i}, active {n} exceeds the B64 envelope')
            witnesses.append((i,n,bounds,(e.low_total,e.high_total,e.low_peak,e.high_peak,e.row_floor)))
    return dict(base, coverage='Every requested live subset and decode progress is inside the original independent B64 surface',
        containment=dict(rule='independent_envelope_containment_v1', tokens=tokens,
            requested_groups=len(requested), live_count_domains=len(witnesses),
            original_prompt_lengths_sha256=digest(original), requested_prompt_lengths_sha256=digest(requested),
            witness_sha256=digest(witnesses)))


def comparison_inputs(archive,cell,*,source_cell=None,records=None,tokens=None):
    """Opt in to an existing B64 surface only when the original B32 bytes are absent."""
    if source_cell is not None:
        borrowed_ragged_geometry(cell,source_cell,records=records,tokens=tokens)
    try:
        return archived_inputs(archive,cell)
    except ValueError as error:
        if source_cell is None or not str(error).startswith('Missing original calibration bytes: '):
            raise
        missing=str(error).split(': ',1)[1]
    values,provenance=archived_inputs(archive,source_cell)
    from .packloop_ragged import RAGGED_AUDIT
    if values['calibration'].get('kind')!=RAGGED_AUDIT:
        raise ValueError('Borrowed B64 source is not the original ragged attention surface')
    if cell['workload']=='independent':
        if values['calibration'].get('status')!='complete' or values['calibration'].get('missing_indices')!=[]:
            raise ValueError('Borrowed independent B64 costs require a complete measured surface')
        # Retain the requested cell's original held-out width artifact, even
        # though its missing attention table is replaced by a broader surface.
        width, reference = _requested_width(archive,cell)
        values = dict(values,width=width)
        provenance = dict(provenance,width=reference['width'],
                          requested_original_receipt_sha256=reference['original_receipt_sha256'])
    return dict(values,ragged_source_cell=source_cell),dict(provenance,
        unavailable_original_calibration_sha256=missing,
        reuse_reason='Original B32 bytes unavailable; explicitly reuse existing B64 active-count surface, without calibration')


def _requested_width(archive,cell):
    """Resolve the requested width by its original receipt; do not retune it."""
    with tarfile.open(archive) as tar:
        manifest = json.load(tar.extractfile('manifest.json'))
        matches = []
        for item in manifest['files']:
            if not item['path'].endswith('single-pass.json.gz'): continue
            raw = tar.extractfile(item['path']).read()
            if sha256(raw).hexdigest()!=item['sha256'] or len(raw)!=item['bytes']:
                raise ValueError('Archived PackLoop dependency checksum mismatch')
            packet = decode_json_bytes(item['path'],raw)
            if all(packet['setup'][k]==cell[k] for k in ('model','draft','workload','batch')):
                matches.append((item['sha256'],packet['setup']['packloop_adaptive']['width_sweep_sha256']))
        if len(matches)!=1: raise ValueError('Require one original receipt for this cell')
        receipt, width_sha = matches[0]
        entries = [r for r in manifest['files'] if r['sha256']==width_sha and 'frozen-or-tuning-input' in r['roles']]
        if not entries: raise ValueError(f'Missing original width bytes: {width_sha}')
        item = entries[-1]
        raw = tar.extractfile(item['path']).read()
        if sha256(raw).hexdigest()!=width_sha or len(raw)!=item['bytes']:
            raise ValueError('Archived PackLoop dependency checksum mismatch')
        return decode_json_bytes(item['path'],raw),dict(original_receipt_sha256=receipt,
            width=dict(sha256=width_sha,archive_member=item['path']))


def archived_inputs(archive, cell):
    """Resolve exactly the hashes named by this original cell's timing receipt."""
    contents, receipts = {}, []
    with tarfile.open(archive) as tar:
        manifest = json.load(tar.extractfile('manifest.json'))
        for item in manifest['files']:
            path = item['path']
            if 'frozen-or-tuning-input' not in item['roles'] and not path.endswith('single-pass.json.gz'):
                continue
            raw = tar.extractfile(path).read()
            checksum = sha256(raw).hexdigest()
            if checksum != item['sha256'] or len(raw) != item['bytes']:
                raise ValueError('Archived PackLoop dependency checksum mismatch')
            contents[checksum] = (path, raw)
            if path.endswith('single-pass.json.gz'):
                data = decode_json_bytes(path, raw)
                if all(data['setup'][k] == cell[k] for k in ('model', 'draft', 'workload', 'batch')):
                    receipts.append((checksum, data))
    if len(receipts) != 1:
        raise ValueError('Require one original receipt for this cell')
    checksum, receipt = receipts[0]
    setup = receipt['setup']['packloop_adaptive']
    values, provenance = {}, dict(original_receipt_sha256=checksum)
    for name, field in (('calibration', 'calibration_sha256'), ('width', 'width_sweep_sha256')):
        if setup[field] not in contents:
            raise ValueError(f'Missing original {name} bytes: {setup[field]}')
        path, raw = contents[setup[field]]
        values[name] = decode_json_bytes(path, raw)
        provenance[name] = dict(sha256=setup[field], archive_member=path)
    return values, provenance


def bind_costs(values, identity, cell, records, tokens, matrix, *, plan_sha=None,
               allow_h800_transfer=False):
    artifact, width = values['calibration'], values['width']
    source = artifact['identity']
    differences = {k: dict(source=source.get(k), actual=identity.get(k))
                   for k in source.keys() | identity.keys() if source.get(k) != identity.get(k)}
    allowed = TRANSFER_FIELDS
    if allow_h800_transfer:
        if (cell['model'] not in ('huginn-3.5b', 'ouro-1.4b')
                or source.get('gpu') != 'NVIDIA A800-SXM4-80GB'
                or identity.get('gpu') != 'NVIDIA H800 PCIe'
                or tuple(source.get('capability', ())) != (8, 0)
                or tuple(identity.get('capability', ())) != (9, 0)):
            raise ValueError('Explicit H800 cost transfer requires Huginn/Ouro-1.4B A800 SM80 -> H800 PCIe SM90')
        allowed = allowed | {'gpu', 'capability'}
    if set(differences) - allowed:
        raise ValueError(f'PackLoop reuse changes incompatible fields: {sorted(set(differences) - allowed)}')
    if cell['model'] != source['model']:
        raise ValueError('Cannot transfer a different model cost table')
    from .packloop_ragged import RAGGED_AUDIT, load_ragged_costs, ragged_cost_provenance
    ragged = artifact.get('kind') == RAGGED_AUDIT
    if ragged and values.get('batch_cost_estimation') is not None:
        raise ValueError('Batch extrapolation cannot be attached to a ragged attention surface')
    extra = {}
    borrowed=values.get('ragged_source_cell')
    if borrowed is not None:
        if not ragged:raise ValueError('Borrowed geometry needs a ragged cost source')
        extra['borrowed_ragged_geometry']=borrowed_ragged_geometry(cell,borrowed,records=records,tokens=tokens)
    cost_cell=borrowed if borrowed is not None else cell
    if ragged:
        if cost_cell['batch'] != 64:
            raise ValueError('Ragged source requires the original B64 input geometry')
        # As with homogeneous costs, validate the original bytes against their
        # source identity. Record all allowed transfer differences separately;
        # never rewrite that identity to make it appear measured on this card.
        costs = load_ragged_costs(artifact, identity=source, draft=cell['draft'],
            workload=cell['workload'], slots=cost_cell['samples'], records=records, tokens=tokens,
            plan_sha=plan_sha, shared_prompt_kv=cell['share_prompt_kv'], allow_approximation=True)
        extra['ragged_costs'] = ragged_cost_provenance(artifact, identity)
    else:
        costs = layout_costs(artifact, identity=source, depth=cell['target_depth'],
                             draft_depth=cell['draft'], block=8, require_measured_layouts=True)
        if values.get('batch_cost_estimation') is not None:
            from .forest_cost_extrapolation import BatchBoundaryCosts, qualify_estimate
            estimate = qualify_estimate(cell,values['batch_cost_source_cell'],artifact)
            if estimate != values['batch_cost_estimation']:
                raise ValueError('Batch estimate provenance differs from its actual source domain')
            costs = {name:BatchBoundaryCosts(cost,cell['batch']) for name,cost in costs.items()}
            extra['batch_cost_estimation'] = estimate
        lengths = [len(records[k][0]) for case in cell['samples'] for k in case]
        for cost in costs.values():
            cost.require_coverage(cell['batch'], min(lengths), max(lengths) + tokens - 1, (3, 8))
    narrow = verify_width_artifact(width, source, cell['batch'], matrix)
    return dict(costs=costs, narrow_at=narrow), dict(
        source_identity=source, actual_identity=identity, differing_fields=differences,
        explicit_h800_hardware_transfer=allow_h800_transfer,
        scheduling_costs_approximate=bool(differences) or bool(ragged and artifact['missing_indices']) or borrowed is not None or 'batch_cost_estimation' in extra,
        narrow_at=narrow, **extra,
        limitation='Existing measured scheduling costs reused; no new calibration. Actual arm timing is measured on the selected GPU.')
