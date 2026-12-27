"""Time the GDN-2 layer with prebuilt vLLM metadata and FP32 state."""

import json
import os
import statistics
import subprocess
from itertools import accumulate

import torch
import triton

from tests.kernels.mamba.test_gdn2 import PREFIX, _inputs, _meta
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.gdn.gdn2 import GatedDeltaNet2Attention
from vllm.utils.gpu_sync_debug import enable_gpu_sync_check, with_gpu_sync_check

H = 16
K = V = 128
DT = torch.bfloat16


def bench(cfg, layer, pages, init, lengths, decode):
    n = sum(lengths)
    b = len(lengths)
    m = _meta(
        lengths,
        list(range(b, 0, -1)),
        None if decode else [False] * b,
        b if decode else 0,
    )
    offsets = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
    if not decode:
        from vllm.third_party.flash_linear_attention.ops.index import (
            prepare_chunk_indices,
        )

        m.chunk_indices = prepare_chunk_indices(offsets, 64).cuda()
    xs = _inputs(n, H, K, V, DT)
    xs[3].mul_(0.04)
    xs[4].mul_(2)
    errors = {}
    layer.chunk_threshold = None
    with set_forward_context(
        {PREFIX: m}, cfg, num_tokens=n, query_start_loc_cpu=offsets
    ):

        def call():
            return layer(*xs)

        for _ in range(10):
            call()
        enable_gpu_sync_check()
        with_gpu_sync_check(call)()
        fns = {"eager": call}
        if not decode:

            def chunk():
                layer.chunk_threshold = 1
                try:
                    return call()
                finally:
                    layer.chunk_threshold = None

            pages.copy_(init)
            rec = call()
            last = layer.kv_cache[-1].clone()
            pages.copy_(init)
            fast = chunk()
            errors = {
                "output": (rec - fast).abs().max().item(),
                "state": (last - layer.kv_cache[-1]).abs().max().item(),
            }
            torch.testing.assert_close(rec, fast, atol=0.002, rtol=0)
            torch.testing.assert_close(last, layer.kv_cache[-1], atol=0.02, rtol=0)
            with_gpu_sync_check(chunk)()
            fns["chunk"] = chunk

            def adaptive():
                layer.chunk_threshold = 1024
                try:
                    return call()
                finally:
                    layer.chunk_threshold = None

            pages.copy_(init)
            selected = with_gpu_sync_check(adaptive)()
            assert torch.equal(selected, fast if max(lengths) >= 1024 else rec)
            fns["threshold1024"] = adaptive
        if decode:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = call()
            fns["graph"] = graph.replay
            pages.copy_(init)
            eager = call()
            state = pages.clone()
            pages.copy_(init)
            graph.replay()
            assert torch.equal(pages, state) and torch.equal(captured, eager)
        count = 200 if decode else (50 if n <= 512 else 15)
        timings = {key: [] for key in fns}
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for i in range(11):
            for mode in list(fns)[:: 1 if i % 2 == 0 else -1]:
                fn = fns[mode]
                pages.copy_(init)
                for _ in range(5):
                    fn()
                events[0].record()
                for _ in range(count):
                    fn()
                events[1].record()
                events[1].synchronize()
                timings[mode].append(
                    round(events[0].elapsed_time(events[1]) * 1000 / count, 4)
                )
        assert torch.isfinite(call()).all() and torch.isfinite(layer.kv_cache[-1]).all()
    medians = {k: round(statistics.median(v), 3) for k, v in timings.items()}
    row = {
        "op": "decode" if decode else "prefill",
        "lengths": lengths,
        "median_us": medians,
        "iterations": count,
        "chunk_vs_scan_max_abs": errors,
        "runs_us": timings,
    }
    print(row["op"], b, n, medians, flush=True)
    return row


@torch.inference_mode()
def main():
    torch.manual_seed(77170)
    assert os.getenv("VLLM_GPU_SYNC_CHECK") == "error"
    cfg = VllmConfig()
    cfg.additional_config = {"gdn_prefill_backend": "triton"}
    cfg.cache_config.mamba_block_size = 4096
    with set_current_vllm_config(cfg):
        with torch.device("cuda"):
            layer = GatedDeltaNet2Attention(
                num_heads=H,
                key_dim=K,
                value_dim=V,
                conv_kernel_size=4,
                normalize_qk=True,
                dtype=DT,
                vllm_config=cfg,
                prefix=PREFIX,
                chunk_threshold=1024,
            )
        size = layer.get_kv_cache_spec(cfg).page_size_bytes
        pages = torch.zeros((33, 1, 1, size), device="cuda", dtype=torch.int8)
        layer.bind_kv_cache(pages)
        for cache in layer.kv_cache:
            cache.normal_(std=0.1)
        init = pages.clone()
        info = {
            "device": torch.cuda.get_device_name(),
            "cc": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda": torch.version.cuda,
            "driver": subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    os.environ["CUDA_VISIBLE_DEVICES"],
                    "--query-gpu=driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip(),
            "H": H,
            "K": K,
            "V": V,
            "conv": 4,
            "dtype": str(DT),
            "state": "float32",
            "bytes_per_page": size,
            "sync_check": "error",
            "results": [],
        }
        for batch in [1, 8, 32]:
            info["results"].append(bench(cfg, layer, pages, init, [1] * batch, True))
        for lens in [
            [128],
            [512],
            [768],
            [1024],
            [1280],
            [2048],
            [4096],
            [512] * 2,
            [1024] * 2,
            [2048] * 2,
            [32, 64, 128, 256],
            [128] * 8,
            [32, 32, 32, 1952],
        ]:
            info["results"].append(bench(cfg, layer, pages, init, lens, False))
        with open("bench.json", "w") as f:
            json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
