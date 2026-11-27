"""Read-only verified-prefix interventions for recurrent-channel diagnostics."""
import torch

POLICIES = ("aligned", "deep_v", "deep_k", "deep_kv")


class PrefixCache:
    """Keep current-token KV local; substitute only materialized past positions."""
    def __init__(self, target, prefix_length, policy, total_depth, core_layers, prelude_layers):
        self.target = target
        self.prefix_length = prefix_length
        self.policy = policy
        self.total_depth = total_depth
        self.core_layers = core_layers
        self.prelude_layers = prelude_layers
        self.reads = []

    def source_slots(self, slot):
        core_end = self.prelude_layers + self.total_depth * self.core_layers
        if self.prelude_layers <= slot < core_end:
            mature = self.prelude_layers + (self.total_depth - 1) * self.core_layers + (slot - self.prelude_layers) % self.core_layers
            return (mature if self.policy in ("deep_k", "deep_kv") else slot,
                    mature if self.policy in ("deep_v", "deep_kv") else slot)
        return slot, slot

    def update(self, keys, values, slot, *args, **kwargs):
        slot = int(slot)
        key_slot, value_slot = self.source_slots(slot)
        prefix_keys = self.target.key_cache[key_slot][:, :, :self.prefix_length]
        prefix_values = self.target.value_cache[value_slot][:, :, :self.prefix_length]
        self.reads.append((slot, key_slot, value_slot, self.prefix_length, keys.shape[-2]))
        # Target buffers are never written; current token always uses its own KV.
        return torch.cat((prefix_keys, keys), dim=-2), torch.cat((prefix_values, values), dim=-2)

    def get_seq_length(self, *args):
        return self.prefix_length


class DenseTargetCache:
    """Append-only target cache, equivalent to native full KV without per-token dicts."""
    def __init__(self):
        self.key_cache, self.value_cache = {}, {}
        self._seen_tokens = 0

    def update(self, keys, values, slot, *args, **kwargs):
        slot = int(slot)
        if slot == 0:
            self._seen_tokens += keys.shape[-2]
        if slot in self.key_cache:
            keys = torch.cat((self.key_cache[slot], keys), dim=-2)
            values = torch.cat((self.value_cache[slot], values), dim=-2)
        self.key_cache[slot], self.value_cache[slot] = keys, values
        return keys, values

    def get_seq_length(self, *args):
        return self._seen_tokens


def channel_cosines(channel_by_depth, depths, total_depth):
    """Cosine along each head's feature axis, then average tokens/heads/layers."""
    import torch.nn.functional as F
    result = {}
    for depth in depths:
        result[depth] = {}
        for channel in ("q", "k", "v"):
            items = []
            for layer in range(len(channel_by_depth[total_depth])):
                shallow = channel_by_depth[depth][layer][channel].float()
                final = channel_by_depth[total_depth][layer][channel].float()
                items.append(F.cosine_similarity(shallow, final, dim=-1).mean())
            result[depth][channel] = torch.stack(items).mean().item()
    return result
