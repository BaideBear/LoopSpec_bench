import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Run these tensor controls in the project wfd environment")
class DepthProbeTests(unittest.TestCase):
    def test_replacement_preserves_layer_and_current_token_without_future_reads(self):
        from bench.depth_probe import DenseTargetCache, PrefixCache
        target = DenseTargetCache()
        for slot in (-1, 0, 2, 3, 6, 7):
            target.key_cache[slot] = torch.tensor([[[[slot], [slot + 10], [999]]]], dtype=torch.float32)
            target.value_cache[slot] = target.key_cache[slot] + 100
        snapshots = {slot:t.clone() for slot,t in target.key_cache.items()}
        current_k = torch.tensor([[[[77.]]]])
        current_v = torch.tensor([[[[88.]]]])
        expected = {"aligned":(3,3), "deep_v":(3,7), "deep_k":(7,3), "deep_kv":(7,7)}
        for policy, slots in expected.items():
            cache = PrefixCache(target, 2, policy, total_depth=3, core_layers=2, prelude_layers=2)
            self.assertEqual(cache.source_slots(3), slots)
            keys,values = cache.update(current_k,current_v,3)
            self.assertEqual(keys.flatten().tolist(), [slots[0], slots[0]+10, 77])
            self.assertEqual(values.flatten().tolist(), [slots[1]+100, slots[1]+110, 88])
            self.assertEqual(cache.source_slots(-1), (-1,-1))
            self.assertEqual(cache.source_slots(0), (0,0))
            keys.fill_(-123)
        for slot,before in snapshots.items():
            self.assertTrue(torch.equal(before,target.key_cache[slot]))

    def test_target_appends_each_layer_once_without_changing_other_slots(self):
        from bench.depth_probe import DenseTargetCache
        cache = DenseTargetCache()
        initial = torch.ones(1,2,3,4)
        cache.update(initial,initial*2,0)
        cache.update(initial*3,initial*4,1)
        self.assertEqual(cache.get_seq_length(),3)
        old = cache.key_cache[1].clone()
        cache.update(torch.zeros(1,2,1,4),torch.zeros(1,2,1,4),0)
        self.assertEqual(cache.get_seq_length(),4)
        self.assertTrue(torch.equal(cache.key_cache[1],old))
        self.assertEqual(cache.key_cache[0].shape[-2],4)

    def test_channel_cosines_average_heads_and_core_layers(self):
        from bench.depth_probe import channel_cosines
        final = torch.tensor([[[[1.,0.],[0.,1.]]]])
        state = {1:{},2:{}}
        for layer in range(2):
            state[1][layer] = dict(q=final, k=-final, v=torch.flip(final,[-1]))
            state[2][layer] = dict(q=final, k=final, v=final)
        result = channel_cosines(state,[1,2],2)
        self.assertAlmostEqual(result[1]["q"],1.)
        self.assertAlmostEqual(result[1]["k"],-1.)
        self.assertAlmostEqual(result[1]["v"],0.)
        self.assertTrue(all(abs(v-1)<1e-6 for v in result[2].values()))
