"""Run in a patched vLLM checkout with fla-core 0.6.0 on the Python path."""

import json
from itertools import accumulate

import numpy as np
import torch
from fla.ops.gdn2 import chunk_gdn2, fused_recurrent_gdn2

from tests.kernels.mamba.test_gdn2 import PREFIX, _inputs, _layer, _meta, _reference
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context


@torch.inference_mode()
def main():
    torch.manual_seed(77170)
    H, K, V = 4, 128, 128
    lengths = [1, 17, 65, 129]
    slots = [6, 3, 5, 2]
    warm = [True, False, True, False]
    steps = 8
    n = sum(lengths)
    cfg, layer, pages = _layer(H, K, V, 0, torch.bfloat16, normalize=False)
    pool = layer.kv_cache[0]
    initial = pool[slots].clone()
    initial[1::2].zero_()
    xs = list(_inputs(n + steps * len(slots), H, K, V, torch.bfloat16))
    for i in (0, 1):
        xs[i] = torch.nn.functional.normalize(xs[i].float(), dim=-1).bfloat16()
    xs[3] *= 0.04
    xs[3][::15] = -5.0
    xs[4] *= 2
    report = {}

    def compare(name, actual, ref, atol):
        delta = (actual.double() - ref.double()).abs()
        report[name] = {
            "max_abs": delta.max().item(),
            "rms": delta.square().mean().sqrt().item(),
            "atol": atol,
        }
        torch.testing.assert_close(actual.double(), ref.double(), atol=atol, rtol=0)

    offsets = list(accumulate(lengths, initial=0))
    cu = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    with (
        set_current_vllm_config(cfg),
        set_forward_context({PREFIX: _meta(lengths, slots, warm, 1)}, cfg),
    ):
        out = layer(*(x[:n] for x in xs))
    last = pool[slots].clone()
    parts = [
        _reference([x[a:b] for x in xs], initial[i], False)
        for i, (a, b) in enumerate(zip(offsets, offsets[1:]))
    ]
    ys = torch.cat([p[0] for p in parts])
    ss = torch.stack([p[1] for p in parts])
    compare("prefill_vs_fp64", out, ys, 0.001)
    compare("state_vs_fp64", last, ss, 1e-5)
    for op in (fused_recurrent_gdn2, chunk_gdn2):
        other, s = op(
            *(x[None, :n].contiguous() for x in xs),
            initial_state=initial,
            cu_seqlens=cu,
            output_final_state=True,
        )
        tol = 0.02 if op == chunk_gdn2 else 1e-5
        compare("prefill_vs_" + op.__name__, out, other[0], 0.002)
        compare("state_vs_" + op.__name__, last, s, tol)
    outputs, expected, orders = [], [], []
    for step in range(steps):
        order = [(i + step + 1) % len(slots) for i in range(len(slots))]
        orders.append(order)
        a = n + step * len(slots)
        batch = [x[a : a + len(slots)] for x in xs]
        meta = _meta([1] * len(slots), [slots[i] for i in order], decodes=len(slots))
        with set_current_vllm_config(cfg), set_forward_context({PREFIX: meta}, cfg):
            outputs.append(layer(*batch))
        for i, j in enumerate(order):
            y, s = _reference([x[i : i + 1] for x in batch], ss[j], False)
            expected.append(y)
            ss[j].copy_(s)
    compare("decode_vs_fp64", torch.cat(outputs), torch.cat(expected), 0.001)
    compare("final_vs_fp64", pool[slots], ss, 1e-5)
    payload = dict(zip(("q", "k", "v", "g", "b", "w"), xs))
    payload.update(
        initial=initial,
        prefill_out=out,
        prefill_state=last,
        decode_out=torch.cat(outputs),
        final_state=pool[slots],
    )
    np.savez_compressed(
        "gdn2_vectors.npz",
        lengths=lengths,
        orders=orders,
        **{k: x.float().cpu().numpy() for k, x in payload.items()},
    )
    print(json.dumps(report, indent=2))
    with open("crosscheck.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
