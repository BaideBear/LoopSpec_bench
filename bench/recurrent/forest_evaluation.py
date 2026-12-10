"""Durable single-pass arms: preserve interrupted attempts and reuse completed arms."""
from pathlib import Path

from bench.common import digest, read_json, write_json
from . import paired64
from .benchmark import measure_shared_slot
from .cell_checkpoint import _payload_digest
from scripts.a800_failure import memory_failure


def seal(path, payload):
    write_json(path, dict(payload, payload_sha256=_payload_digest(payload)))


def unseal(path):
    data = read_json(path)
    expected = data.pop('payload_sha256', None)
    if expected != _payload_digest(data):
        raise ValueError('Forest checkpoint checksum differs')
    return data


def execute_cell(directory, header, slots, records, tokens, methods, measure, *, share_prompt_kv, resume=False):
    """Caller owns the directory lease. All writes happen outside arm timing.

    Completed arms are immutable. A failure or kill leaves a separate started/
    failed attempt file. Resuming retains that evidence and never repeats an
    arm that already has its successful durable receipt.
    """
    directory = Path(directory)
    binding = directory / 'binding.json'
    if binding.exists():
        if not resume or digest(unseal(binding)) != digest(header):
            raise ValueError('Resume needs the same input, code, device and configuration binding')
    else:
        if resume or directory.exists() and any(directory.iterdir()):
            raise ValueError('Choose a new cell directory')
        seal(binding, header)
    if (directory / 'result.json.gz').exists():
        raise ValueError('Cell is terminal; do not rerun it')
    binding_sha = digest(header)
    rows, attempts = [], []
    for slot, case in enumerate(slots):
        root = directory / f'slot-{slot:02d}'
        row_path = root / 'complete.json.gz'
        if row_path.exists():
            complete = unseal(row_path)
            if complete['binding_sha256'] != binding_sha:
                raise ValueError('Completed slot differs from this device/configuration binding')
            row = complete['row']
        else:
            def durable_measure(requests, arm):
                path = root / f'{arm}.json.gz'
                key = dict(binding_sha256=binding_sha, slot=slot, arm=arm,
                           request_ids=[r.request_id for r in requests],
                           input_sha256=[digest(r.prompt) for r in requests], tokens=tokens)
                if path.exists():
                    saved = unseal(path)
                    if saved['key'] != key:
                        raise ValueError('Completed arm differs from this frozen input or execution')
                else:
                    previous = sorted(root.glob(f'{arm}.attempt-*.json'))
                    attempt = root / f'{arm}.attempt-{len(previous):03d}.json'
                    seal(attempt, dict(key=key, status='started'))
                    write_json(directory / 'progress.json', dict(slot=slot, arm=arm, stage='measure'))
                    try:
                        timing, sequences = measure(requests, arm)
                        saved = dict(key=key, timing=timing, sequences=sequences)
                        validate_arm(saved, case, records, tokens, slot, share_prompt_kv)
                        seal(path, saved)
                    except BaseException as error:
                        line = f'{type(error).__name__}: {error}'
                        seal(attempt, dict(key=key, status='failed', exception=line,
                             failure=memory_failure(line) or dict(kind='runtime_error')))
                        raise
                    seal(attempt, dict(key=key, status='complete'))
                validate_arm(saved, case, records, tokens, slot, share_prompt_kv)
                return saved['timing'], saved['sequences']
            row = measure_shared_slot(case, slot, {m: m for m in methods},
                                      records, tokens, durable_measure)
            paired64.verify_slot(row, case, records, tokens, slot, methods,
                                 share_prompt_kv=share_prompt_kv, require_witnesses=True)
            seal(row_path, dict(binding_sha256=binding_sha, row=row))
        paired64.verify_slot(row, case, records, tokens, slot, methods,
                             share_prompt_kv=share_prompt_kv, require_witnesses=True)
        rows.append(row)
        for path in sorted(root.glob('*.attempt-*.json')):
            saved = unseal(path)
            if saved['status'] != 'complete': attempts.append(dict(path=str(path.relative_to(directory)), **saved))
        print(f'Forest mixed64 slot {slot+1}/{len(slots)} saved', flush=True)
    summary = paired64.summarize(rows, slots, records, tokens, methods, share_prompt_kv=share_prompt_kv,
                                 require_witnesses=True)
    exact = all(v['matched_cases'] == len(slots) for v in summary['methods'].values())
    result = dict(header, status='ok' if exact else 'mismatch', cases=rows, summary=summary,
                  interrupted_attempts=attempts, resumed=resume)
    seal(directory / 'result.json.gz', result)
    write_json(directory / 'progress.json', dict(stage='complete', status=result['status']))
    return result


def validate_arm(saved, case, records, tokens, slot, share_prompt_kv):
    hashes = paired64._arm_hashes(saved['timing'], case, records, tokens, slot, share_prompt_kv)
    sequences = saved['sequences']
    if (len(sequences) != len(case) or any(len(s) != tokens or any(type(t) is not int or t < 0 for t in s)
                                         for s in sequences) or [digest(s) for s in sequences] != hashes):
        raise ValueError('Durable arm tokens differ from their hashes or frozen budget')
