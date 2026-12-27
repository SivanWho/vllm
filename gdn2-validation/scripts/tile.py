"""Isolate tiling choices in the native GDN-2 scan."""

import json
import statistics

import torch
import triton

from tests.kernels.mamba.test_gdn2 import _inputs
from vllm.model_executor.layers.mamba.gdn.gdn2 import _gdn2_scan


@torch.inference_mode()
def main():
    torch.manual_seed(77170)
    results = {}
    for n, len_ in [(1, 512), (1, 1), (8, 128), (8, 1), (32, 1)]:
        vals = sweep(n, len_)
        results[f"{n}x{len_}"] = vals
        print(n, len_, vals, flush=True)
    with open("tile.json", "w") as f:
        json.dump(results, f, indent=2)


def sweep(n, len_):
    h = 16
    d = 128
    initial = torch.zeros((n + 1, h, d, d), device="cuda")
    q, k, v, g, b, w = _inputs(n * len_, h, d, d, torch.bfloat16)
    g.mul_(0.04)
    q, k, v = torch.cat((q, k, v), 1).chunk(3, dim=1)
    starts = torch.arange(n + 1, device="cuda", dtype=torch.int32) * len_
    slots = torch.arange(1, n + 1, device="cuda", dtype=torch.int32)
    warm = None if len_ == 1 else torch.zeros(n, device="cuda", dtype=torch.bool)
    out = torch.empty_like(w)

    def run(bv, nw):
        _gdn2_scan[(triton.cdiv(d, bv) * n * h,)](
            q,
            k,
            v,
            g,
            b,
            w,
            initial,
            starts,
            slots,
            warm,
            out,
            initial.stride(0),
            1,
            q.stride(0),
            k.stride(0),
            v.stride(0),
            h,
            d,
            d,
            d,
            bv,
            d**-0.5,
            True,
            0,
            num_warps=nw,
        )

    vals = {}
    for bv, nw in [
        (32, 4),
        (32, 2),
        (16, 2),
        (16, 1),
        (8, 1),
        (8, 2),
        (4, 1),
        (64, 4),
    ]:
        initial.zero_()
        run(bv, nw)
        if not vals:
            ref = out.clone()
        torch.testing.assert_close(out, ref, atol=0.0005, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(8):
                run(bv, nw)
        times = []
        for _ in range(7):
            graph.replay()
            e = torch.cuda.Event(enable_timing=True)
            t = torch.cuda.Event(enable_timing=True)
            e.record()
            for _ in range(5):
                graph.replay()
            t.record()
            t.synchronize()
            times.append(e.elapsed_time(t) * 1000 / 40)
        vals[f"{bv}/{nw}"] = round(statistics.median(times), 3)
    return vals


if __name__ == "__main__":
    main()
