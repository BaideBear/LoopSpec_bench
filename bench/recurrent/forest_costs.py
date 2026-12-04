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
    if ragged:
        if cell['batch'] != 64:
            raise ValueError('Ragged source requires the original B64 input geometry')
        # As with homogeneous costs, validate the original bytes against their
        # source identity. Record all allowed transfer differences separately;
        # never rewrite that identity to make it appear measured on this card.
        costs = load_ragged_costs(artifact, identity=source, draft=cell['draft'],
            workload=cell['workload'], slots=cell['samples'], records=records, tokens=tokens,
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
        scheduling_costs_approximate=bool(differences) or bool(ragged and artifact['missing_indices']),
        narrow_at=narrow, **extra,
        limitation='Existing measured scheduling costs reused; no new calibration. Actual arm timing is measured on the selected GPU.')
