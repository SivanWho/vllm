# SPDX-License-Identifier: Apache-2.0
"""Run from the checkout with PYTHONPATH=. python ../check_builder.py."""

import json
import os
import tempfile

import torch
from transformers import Qwen3Config

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.gdn.gdn2 import GatedDeltaNet2Attention
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

PREFIX = "model.layers.0.linear_attn"
DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
H, K, V = 4, 128, 128
# (total length, query length, cache slot), in scheduler order. The last
# request tests new single-token prompts on a previously occupied page.
ROWS = [(38, 1, 5), (22, 5, 1), (67, 67, 6), (1, 1, 3)]


@torch.inference_mode()
def check(cfg):
    torch.manual_seed(35)
    with torch.device(DEVICE):
        layer = GatedDeltaNet2Attention(
            num_heads=H,
            key_dim=K,
            value_dim=V,
            conv_kernel_size=4,
            normalize_qk=True,
            chunk_threshold=1 if os.getenv("USE_CHUNK") == "1" else None,
            dtype=DTYPE,
            vllm_config=cfg,
            prefix=PREFIX,
        ).eval()
    layer.conv1d.weight.normal_(std=0.2)
    assert cfg.compilation_config.static_forward_context[PREFIX] is layer
    spec = layer.get_kv_cache_spec(cfg)
    builder = GDNAttentionMetadataBuilder(spec, [PREFIX], cfg, DEVICE)
    # Exercise vLLM's own strided views, including an extra gap between pages.
    pages = torch.full(
        (8, 1, 1, spec.page_size_bytes + 128), 23, device=DEVICE, dtype=torch.int8
    )
    layer.bind_kv_cache(pages[..., : spec.page_size_bytes])
    conv, ssm = layer.kv_cache
    for state in (conv, ssm):
        state.normal_(std=0.1)
    initial = pages.clone()
    n = sum(size for _, size, _ in ROWS)

    def rand(dim):
        return torch.randn(n, H, dim, device=DEVICE, dtype=DTYPE)

    inputs = (
        rand(K),
        rand(K),
        rand(V),
        -torch.rand(n, H, K, device=DEVICE),
        rand(K).sigmoid(),
        rand(V).sigmoid(),
    )

    def run(rows, start=0):
        seq, query, slots = zip(*rows)
        batch = BatchSpec(seq_lens=list(seq), query_lens=list(query))
        common = create_common_attn_metadata(
            batch, spec.block_size, DEVICE, arange_block_indices=True
        ).replace(
            block_table_tensor=torch.tensor(slots, device=DEVICE, dtype=torch.int32)[
                :, None
            ],
            is_prefilling=torch.tensor([q > 1 or s == q for s, q, _ in rows]),
        )
        meta = builder.build(0, common)
        decodes = sum(q == 1 and s > 1 for s, q, _ in rows)
        assert (meta.num_decodes, meta.num_prefills) == (decodes, len(rows) - decodes)
        assert meta.spec_sequence_masks is None
        assert meta.non_spec_state_indices_tensor.tolist() == list(slots)
        if meta.num_prefills:
            assert meta.has_initial_state.tolist() == [s > q for s, q, _ in rows]
        nt = sum(query)
        with set_forward_context({PREFIX: meta}, cfg, num_tokens=nt):
            out = layer(*(x[start : start + nt].clone() for x in inputs))
        assert out.shape == (nt, H, V) and out.dtype == DTYPE
        assert torch.isfinite(out).all() and out.count_nonzero() > 0
        return out.clone()

    mixed = run(ROWS)
    mixed_states = [conv.clone(), ssm.clone()]
    live = {slot for _, _, slot in ROWS}
    assert torch.equal(pages[..., -128:], initial[..., -128:])
    for i in range(len(pages)):
        if i not in live:
            assert torch.equal(pages[i], initial[i]), f"Modified idle slot {i}"
    pages.copy_(initial)
    for state, result in zip((conv, ssm), mixed_states):
        assert torch.isfinite(result).all()
        assert all(not torch.equal(state[i], result[i]) for i in live)
    separate = []
    start = 0
    for row in ROWS:
        seq, query, slot = row
        # Fresh rows must give the same result on recycled and zeroed pages.
        if seq == query:
            conv[slot].zero_()
            ssm[slot].zero_()
        separate.append(run([row], start))
        start += query
    errors = {}
    for name, actual, expected in (
        ("output", mixed, torch.cat(separate)),
        ("conv", mixed_states[0], conv),
        ("ssm", mixed_states[1], ssm),
    ):
        errors[name] = (actual.float() - expected.float()).abs().max().item()
        if name == "conv":
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "rows": ROWS,
                "chunk_threshold": layer.chunk_threshold,
                "shape": list(mixed.shape),
                "max_abs": errors,
                "passed": True,
            }
        )
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as path:
        # Only local HF configuration is needed. No model weights or downloads.
        Qwen3Config(architectures=["Qwen3ForCausalLM"]).save_pretrained(path)
        config = create_vllm_config(model_name=path, dtype="bfloat16", max_num_seqs=8)
        config.cache_config.enable_prefix_caching = False
        config.cache_config.mamba_block_size = config.model_config.max_model_len
        config.cache_config.mamba_ssm_cache_dtype = "float32"
        config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        config.additional_config = {"gdn_prefill_backend": "triton"}
        with set_current_vllm_config(config):
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                backend="nccl",
                distributed_init_method=f"file://{path}/dist",
            )
            try:
                initialize_model_parallel(1, 1)
                check(config)
            finally:
                cleanup_dist_env_and_memory()
