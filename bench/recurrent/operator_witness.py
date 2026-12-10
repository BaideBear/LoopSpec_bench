"""Untimed, controlled Huginn core comparisons; not a generation-equivalence gate."""
from hashlib import sha256


def capture_decode_core(executor, destination):
    """Capture one decode core whose nonempty prefix was written by finished prefill.

    core_prefill is a different entry point. Waiting for _prefill_batch to return
    also avoids reading a later prefill row's not-yet-written causal ancestors.
    The hook is removed before any speed measurement.
    """
    import torch

    bridge = executor.bridge
    original_core, original_prefill = bridge.core, executor._prefill_batch
    materialized, seen = set(), []

    def prefill(batch):
        result = original_prefill(batch)
        for item in batch:
            prefix = executor.sequences[item.request.request_id].prefix
            for stage in range(executor.depth):
                materialized.update(executor._slot_ids[stage * executor.capacity + slot]
                                    for slot in prefix)
        return result

    def core(rows, hidden, injected=None):
        writes = {int(row.kv_path[-1]) for row in rows}
        if not seen and injected is not None:
            for i, row in enumerate(rows):
                slots = tuple(int(slot) for slot in row.kv_path[:-1])
                if not slots or not set(slots) <= materialized or set(slots) & writes:
                    continue
                if row.position != len(slots):
                    raise ValueError("Witness position differs from materialized prefix")
                ids = torch.tensor(slots, device=hidden.device, dtype=torch.long)
                pool = bridge.runner.token_to_kv_pool
                caches = {layer.layer_id: dict(
                    key=pool.get_key_buffer(layer.layer_id).index_select(0, ids).cpu(),
                    value=pool.get_value_buffer(layer.layer_id).index_select(0, ids).cpu())
                    for layer in bridge.runner.model.attention_layers["recurrent"]}
                packet = dict(token=row.token, position=row.position, read_slots=slots,
                    hidden=hidden[i:i + 1].cpu(), injected=injected[i:i + 1].cpu(),
                    caches=caches, capture=dict(
                        entry_point="ordinary_decode_core_after_completed_prefill",
                        materialized_prefix=True, same_forward_ancestor_reads=False,
                        captured_row=i, original_width=len(rows)))
                _validate_input(packet)
                torch.save(packet, destination)
                seen.append(True)
                break
        return original_core(rows, hidden, injected)

    bridge.core, executor._prefill_batch = core, prefill

    def remove():
        bridge.core, executor._prefill_batch = original_core, original_prefill

    return remove, seen


def _validate_input(packet):
    import torch

    prefix = tuple(packet["read_slots"])
    capture = packet.get("capture", {})
    if (not prefix or len(set(prefix)) != len(prefix)
            or packet["position"] != len(prefix)
            or capture.get("materialized_prefix") is not True
            or capture.get("same_forward_ancestor_reads") is not False):
        raise ValueError("Witness requires a materialized nonempty independent prefix")
    if not packet["caches"]:
        raise ValueError("Witness requires recurrent KV layers")
    hidden, injected = packet["hidden"], packet["injected"]
    if hidden.ndim != 2 or hidden.shape[0] != 1 or injected.shape != hidden.shape:
        raise ValueError("Witness needs one hidden/injection row")
    tensors = [hidden, injected]
    for cache in packet["caches"].values():
        if set(cache) != {"key", "value"} or any(t.shape[0] != len(prefix) for t in cache.values()):
            raise ValueError("Witness prefix KV dimensions differ")
        tensors.extend(cache.values())
    if not all(bool(torch.isfinite(t).all()) for t in tensors):
        raise ValueError("Witness input contains nonfinite state")


def replay_core_witness(executor, input_path, output_path, batch):
    """Hold token, position, hidden, injection and read KV fixed across widths."""
    import torch
    from bench.recurrent.sglang_compat import DecodeRow

    if executor.sequences:
        raise ValueError("Operator replay must not overwrite live request state")
    packet = torch.load(input_path, map_location="cpu", weights_only=True)
    _validate_input(packet)
    bridge, pool = executor.bridge, executor.bridge.runner.token_to_kv_pool
    prefix = tuple(packet["read_slots"])
    available = [slot for slot in executor._slot_ids if slot not in set(prefix)]
    widths = sorted({1, batch, 4 * batch})
    if batch < 1 or max(widths) > bridge.row_ids.numel() or max(widths) > len(available):
        raise ValueError("Kernel witness exceeds the existing mapping lease")
    if len(set(available)) != len(available):
        raise ValueError("Witness destination slots are not unique")
    results = {}
    for width in widths:
        ids = torch.tensor(prefix, device=executor.device, dtype=torch.long)
        for layer, cache in packet["caches"].items():
            pool.get_key_buffer(layer)[ids] = cache["key"].to(executor.device)
            pool.get_value_buffer(layer)[ids] = cache["value"].to(executor.device)
        writes = tuple(available[:width])
        rows = [DecodeRow(f"operator-witness/{i}", packet["token"], packet["position"],
                          (*prefix, slot)) for i, slot in enumerate(writes)]
        hidden = packet["hidden"].to(executor.device).expand(width, -1).contiguous()
        injected = packet["injected"].to(executor.device).expand(width, -1).contiguous()
        result = bridge.core(rows, hidden, injected)
        for layer, cache in packet["caches"].items():
            for field, getter in (("key", pool.get_key_buffer), ("value", pool.get_value_buffer)):
                if not torch.equal(getter(layer).index_select(0, ids).cpu(), cache[field]):
                    raise ValueError("Witness core changed read-only prefix KV")
        destinations = torch.tensor(writes, device=executor.device, dtype=torch.long)
        results[width] = dict(hidden=result.hidden.cpu(), writes=writes,
            caches={layer: dict(key=pool.get_key_buffer(layer).index_select(0, destinations).cpu(),
                                value=pool.get_value_buffer(layer).index_select(0, destinations).cpu())
                    for layer in packet["caches"]})
    torch.save(dict(input_sha256=sha256(input_path.read_bytes()).hexdigest(),
        expected_widths=widths, read_slots=prefix, prefix_unchanged=True,
        widths=results), output_path)


def compare_witnesses(root):
    """Compare all replicated rows within modes and corresponding rows across modes."""
    import torch
    from .coda_audit import compare_tensor

    packets = {mode: torch.load(root / mode / "core-output.pt", map_location="cpu", weights_only=True)
               for mode in ("deterministic", "native")}
    left, right = packets.values()
    if left["input_sha256"] != right["input_sha256"]:
        raise ValueError("Kernel replay inputs differ")
    widths = left.get("expected_widths", [])
    if (not widths or widths != sorted(set(widths)) or widths[0] != 1
            or len(widths) < 2 or widths != right.get("expected_widths")
            or any(type(w) is not int or w < 1 for w in widths)):
        raise ValueError("Kernel replay needs declared nonempty multi-width evidence")
    prefix = left.get("read_slots", ())
    if not prefix or tuple(prefix) != tuple(right.get("read_slots", ())):
        raise ValueError("Kernel replay needs the same nonempty read prefix")

    def fields(row, width):
        if (len(row["writes"]) != width or len(set(row["writes"])) != width
                or set(row["writes"]) & set(prefix)):
            raise ValueError("Kernel replay has invalid physical writes")
        tensors = {"hidden": row["hidden"]}
        if not row["caches"]:
            raise ValueError("Kernel replay has no KV evidence")
        for layer, cache in row["caches"].items():
            if set(cache) != {"key", "value"}:
                raise ValueError("Kernel replay omitted a KV field")
            tensors.update({f"core/{layer}/{field}": value for field, value in cache.items()})
        if any(t.ndim < 1 or t.shape[0] != width for t in tensors.values()):
            raise ValueError("Kernel replay output width differs")
        return tensors

    all_fields = {}
    for mode, packet in packets.items():
        if set(packet["widths"]) != set(widths) or packet.get("prefix_unchanged") is not True:
            raise ValueError("Kernel replay missing width or immutable-prefix evidence")
        all_fields[mode] = {w: fields(packet["widths"][w], w) for w in widths}
    required = set(all_fields["deterministic"][1])
    if any(set(fs) != required for mode in all_fields.values() for fs in mode.values()):
        raise ValueError("Kernel replay fields differ")
    rows = []
    for mode in packets:
        base = all_fields[mode][1]
        for width in widths[1:]:
            for field in sorted(required):
                value = all_fields[mode][width][field]
                reference = base[field].expand(width, *base[field].shape[1:])
                rows.append(dict(comparison="within_mode_width", mode=mode, width=width,
                                 field=field, **compare_tensor(reference, value)))
    for width in widths:
        if left["widths"][width]["writes"] != right["widths"][width]["writes"]:
            raise ValueError("Kernel replay physical writes differ")
        for field in sorted(required):
            rows.append(dict(comparison="cross_mode", width=width, field=field,
                **compare_tensor(all_fields["deterministic"][width][field],
                                 all_fields["native"][width][field])))
    return dict(input_sha256=left["input_sha256"], comparisons=rows,
        finite_and_comparable=bool(rows) and all(
            r.get("finite", False) and r["comparable"] for r in rows),
        all_compared_tensors_exact=bool(rows) and all(r["exact"] for r in rows),
        scope="isolated ordinary core, materialized nonempty prefix, fixed hidden/injection/token/position",
        numerical_differences_are_observations_only=True,
        native_packloop_and_cyclic_modes_qualified=False,
        universal_generation_equivalence_claim=False)
