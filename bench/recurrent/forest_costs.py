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


def borrowed_ragged_geometry(cell, source):
    """The historical B64 surface already covers active counts 1..32.

    Require identical original group IDs, order, prompts and decode budget;
    this is a new, disclosed scheduling-input source, not recovered B32 bytes.
    """
    if ((cell.get('model'),cell.get('workload'),cell.get('batch'),cell.get('target_depth'),cell.get('share_prompt_kv'))
            != ('huginn-3.5b','historical',32,32,True)
            or source.get('batch')!=64 or any(source.get(k)!=cell.get(k)
                for k in ('model','workload','draft','target_depth','share_prompt_kv'))
            or not cell.get('samples') or len(cell['samples'])!=len(source.get('samples',()))):
        raise ValueError('Borrowed ragged costs require the matching Huginn historical B64 source for B32')
    for requested,original in zip(cell['samples'],source['samples'],strict=True):
        if (len(requested)!=32 or len(original)!=64 or len(set(requested))!=1
                or len(set(original))!=1 or requested[0]!=original[0]):
            raise ValueError('Borrowed ragged costs cannot change original group IDs, order or sharing')
    from bench.common import digest
    return dict(requested_batch=32,source_batch=64,source_slots_sha256=digest(source['samples']),
                requested_slots_sha256=digest(cell['samples']),
                coverage='Existing source surface includes every active count 1..32 and the same group prompts')


def comparison_inputs(archive,cell,*,source_cell=None):
    """Opt in to an existing B64 surface only when the original B32 bytes are absent."""
    if source_cell is not None:
        borrowed_ragged_geometry(cell,source_cell)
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
    return dict(values,ragged_source_cell=source_cell),dict(provenance,
        unavailable_original_calibration_sha256=missing,
        reuse_reason='Original B32 bytes unavailable; explicitly reuse existing B64 active-count surface, without calibration')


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


def bind_costs(values, identity, cell, records, tokens, matrix, *, plan_sha=None):
    artifact, width = values['calibration'], values['width']
    source = artifact['identity']
    differences = {k: dict(source=source.get(k), actual=identity.get(k))
                   for k in source.keys() | identity.keys() if source.get(k) != identity.get(k)}
    if set(differences) - TRANSFER_FIELDS:
        raise ValueError(f'PackLoop reuse changes incompatible fields: {sorted(set(differences) - TRANSFER_FIELDS)}')
    if cell['model'] != source['model']:
        raise ValueError('Cannot transfer a different model cost table')
    from .packloop_ragged import RAGGED_AUDIT, load_ragged_costs, ragged_cost_provenance
    ragged = artifact.get('kind') == RAGGED_AUDIT
    extra = {}
    borrowed=values.get('ragged_source_cell')
    if borrowed is not None:
        if not ragged:raise ValueError('Borrowed geometry needs a ragged cost source')
        extra['borrowed_ragged_geometry']=borrowed_ragged_geometry(cell,borrowed)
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
        lengths = [len(records[k][0]) for case in cell['samples'] for k in case]
        for cost in costs.values():
            cost.require_coverage(cell['batch'], min(lengths), max(lengths) + tokens - 1, (3, 8))
    narrow = verify_width_artifact(width, source, cell['batch'], matrix)
    return dict(costs=costs, narrow_at=narrow), dict(
        source_identity=source, actual_identity=identity, differing_fields=differences,
        scheduling_costs_approximate=bool(differences) or bool(ragged and artifact['missing_indices']) or borrowed is not None,
        narrow_at=narrow, **extra,
        limitation='Existing measured scheduling costs reused; no new calibration. Actual arm timing is measured on the selected GPU.')
