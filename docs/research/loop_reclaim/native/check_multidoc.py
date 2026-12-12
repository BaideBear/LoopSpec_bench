"""GPU checks for real Huginn attention shapes. No trained weights needed."""
import json
from pathlib import Path
import sys
import torch
from document_attention import Attention, plan


@torch.inference_mode()
def main(output):
    torch.manual_seed(20261213)
    a = Attention(12, 32, 771, documents=3)
    owners = [i//4 for i in range(12)]
    lengths = [771,126,349]
    a.routes[:12].copy_(torch.tensor([[d,lengths[d]] for d in owners]))
    # Poison unread bytes. This catches stray loads from a different layer,
    # future token or private history when combining the attention halves.
    for x in a.prefix + a.private:
        x.fill_(float("nan"))
    rows = [(i, 9 + i, 0, 2) for i in range(12)]
    rows.extend((i, 10 + i, 0, 66 + 16 * (i // 3)) for i in range(12))
    for rid, _, _, layer in rows:
        d = owners[rid]
        for x in a.prefix:
            x[132*d + layer,:,:lengths[d]].normal_()
    for rid, length, _, layer in rows:
        start = layer * a.slots + rid * a.t
        for x in a.private:
            x[start:start + length - 1].normal_()
    q, k, v = torch.randn(3, len(rows), 55, 96, device="cuda", dtype=torch.bfloat16)
    packed = torch.tensor(plan(rows, 24, 12, 32, owners=owners)[0], device="cuda")
    solo = torch.tensor(plan(rows, 24, 12, 32, True)[0], device="cuda")
    y = a(packed, q, k, v)
    z = a(solo, q, k, v)
    torch.testing.assert_close(y, z, rtol=0, atol=0)
    refs = []
    for i, (rid, length, _, layer) in enumerate(rows):
        start = layer * a.slots + rid * a.t
        d = owners[rid]
        keys, values = [torch.cat((p[132*d+layer,:,:lengths[d]], t[start:start+length].transpose(0, 1)), 1).float()
                        for p, t in zip(a.prefix, a.private)]
        w = torch.softmax((keys * q[i, :, None].float()).sum(-1) / 96 ** .5, -1)
        refs.append((w[:, :, None] * values).sum(1))
    ref = torch.stack(refs)
    torch.testing.assert_close(y.float(), ref, rtol=0.01, atol=0.003)
    short = torch.tensor(plan(rows[:7], 24, 12, 32, owners=owners)[0], device="cuda")
    yp = a(short, q, k, v)
    torch.testing.assert_close(y[:7], yp[:7], rtol=0, atol=0)
    assert yp[7:].count_nonzero().item() == 0
    result = dict(device=torch.cuda.get_device_name(), seed=20261213, rows=len(rows),
                  heads=55, dim=96, prefix=lengths, joint_matches_solo=True,
                  padding_exact=True, max_error=(y.float()-ref).abs().max().item(),
                  mean_error=(y.float()-ref).abs().mean().item())
    print(result)
    Path(output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
