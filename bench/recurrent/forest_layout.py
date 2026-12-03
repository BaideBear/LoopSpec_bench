"""Partition an exact forest frontier into causal chains for native KV packing.

Different chains may read a common ancestor written in this same forward.
This is legal only with the native adapter, which publishes *all* projected
K/V before launching attention. Ordinary EXTEND is not a valid fallback.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ForestRow:
    tokens: tuple[int, ...]
    prefix: tuple[int, ...]
    writes: tuple[int, ...]


@dataclass(frozen=True)
class ForestLayout:
    rows: tuple[ForestRow, ...]
    order: tuple[int, ...]
    inverse: tuple[int, ...]
    shared_prefix_reads: int


def plan_forest_layout(lanes, rows):
    pairs = tuple(zip(lanes, rows, strict=True))
    if not pairs or len({lane.key for lane, _ in pairs}) != len(pairs):
        raise ValueError("Forest packing requires distinct nonempty lanes")
    by_key = {lane.key: i for i, (lane, _) in enumerate(pairs)}
    writes = {}
    for i, (lane, row) in enumerate(pairs):
        if (lane.pack or lane.iterations != 1 or lane.position < 0 or lane.loop < 0
                or row.request_id != lane.key[0] or row.token != lane.token
                or row.position != lane.position or len(row.kv_path) != lane.position + 1
                or len(set(row.kv_path)) != len(row.kv_path) or min(row.kv_path) < 1
                or (lane.parent is not None and lane.parent[0] != lane.key[0])):
            raise ValueError("Invalid Forest cell, position or KV lineage")
        if row.kv_path[-1] in writes:
            raise ValueError("Two Forest cells write the same physical KV slot")
        writes[row.kv_path[-1]] = i
    children = [[] for _ in pairs]
    shared = 0
    for i, (lane, row) in enumerate(pairs):
        for pos, slot in enumerate(row.kv_path[:-1]):
            if slot not in writes:
                continue
            producer, previous = pairs[writes[slot]]
            if (producer.key[0] != lane.key[0] or producer.loop != lane.loop
                    or previous.kv_path != row.kv_path[:pos + 1]):
                raise ValueError("Forest same-forward read crosses a request, loop or branch")
            shared += 1
        parent = by_key.get(lane.parent)
        if parent is not None and pairs[parent][0].loop == lane.loop:
            if pairs[parent][1].kv_path != row.kv_path[:-1]:
                raise ValueError("Forest parent does not match the physical causal prefix")
            children[parent].append(i)
    # Pick the longest available continuation, leaving other children as new
    # chains whose exact prefixes may include this forward's ancestor writes.
    tails, successor = {}, {}
    for i in sorted(range(len(pairs)), key=lambda i: pairs[i][0].position, reverse=True):
        if children[i]:
            child = min(children[i], key=lambda j: (-tails[j], j))
            successor[i] = child
            tails[i] = tails[child] + 1
        else:
            tails[i] = 1
    joined = set(successor.values())
    packed, order = [], []
    for start in range(len(pairs)):
        if start in joined:
            continue
        chain, node = [], start
        while True:
            chain.append(node)
            if node not in successor:
                break
            node = successor[node]
        order.extend(chain)
        packed.append(ForestRow(tuple(pairs[i][0].token for i in chain), pairs[start][1].kv_path[:-1],
                                tuple(pairs[i][1].kv_path[-1] for i in chain)))
    if sorted(order) != list(range(len(pairs))):
        raise ValueError("Forest chain partition lost or duplicated a cell")
    inverse = [0] * len(order)
    for index, original in enumerate(order):
        inverse[original] = index
    return ForestLayout(tuple(packed), tuple(order), tuple(inverse), shared)
