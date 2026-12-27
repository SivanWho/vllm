# GDN-2 comparison fixture for vLLM #77170

Load `results/gdn2_vectors.npz` with NumPy and `allow_pickle=False`. Run
`python scripts/verify_vectors.py` to reproduce the CPU FP64 comparison.
This file contains synthetic inputs only. No model or checkpoint is needed.

Use four heads with K = V = 128. Q and K already include normalization.
Skip convolution, further normalization and gate activations. All arrays
are stored as FP32 except integer indices. Cast q, k, v, b, w back to BF16.
Keep g (natural log decay) and the recurrent state in FP32. The GPU produces
BF16 output and FP32 state in [head, key, value] order.

For each head, update the state before reading it out.

```python
A = exp(g)[:, None] * S
S = A + outer(k, w * v - (b * k) @ A)
y = q @ S / sqrt(128)
```

1. Start with `initial`, indexed by logical request. Use the first 212 rows
   of q, k, v, g, b, w for requests of lengths 1, 17, 65, 129. Compare the
   resulting packed output to `prefill_out` and the four states to
   `prefill_state`.
2. Continue from your own states for eight decode steps. At step t the four
   rows starting at 212 + 4t belong to requests `orders[t]` in that order.
   Compare the 32 output rows in input order to `decode_out`. Compare
   `final_state` in logical request order.
3. Report maximum absolute error and RMS error separately for each array,
   plus hardware and dtype settings. See `results/numpy.json` for the
   measured CPU reference errors. Cross-device bit equality is not assumed.

## Reproducing the GPU runs

The parent commit 6f69dcb0acf995f8d08e78aefe276616c0098d32 contains the layer and the tests.
This directory is only on the fork. The GPU runs used the corresponding
two source files on base 145e89dc1f975bc133fafb413bda1ffcea8caf44.
Their SHA-256 digests are the first two entries in `results/code.sha256`.
The last four entries refer to the files under `scripts/`.

Run from this checkout's root in a vLLM CUDA test environment with
`fla-core==0.6.0`. Set CUDA_VISIBLE_DEVICES to one available device.
The scripts write their outputs in the working directory.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_GPU_SYNC_CHECK=error
for layout in SD DS; do
  VLLM_SSM_CONV_STATE_LAYOUT=$layout python -m pytest -q tests/kernels/mamba/test_gdn2.py --tb=short --disable-warnings
done
USE_CHUNK=0 python gdn2-validation/scripts/check_builder.py
USE_CHUNK=1 python gdn2-validation/scripts/check_builder.py
python gdn2-validation/scripts/crosscheck.py
python gdn2-validation/scripts/bench.py
```

The GPU was an NVIDIA RTX PRO 5000 72GB Blackwell with driver 580.105.08,
PyTorch 2.14.0+cu130, CUDA 13.0 and Triton 3.8.0. The runs used prebuilt
native extensions from vLLM 0.35.0rc1.dev924+g2aed44e6b with temporary
import aliases for `_C` and `_moe_C`. Triton compiled the scan on the GPU.

`bench.json` reports synthetic layer timings using CUDA events over 11
rounds with 16 heads, K = V = 128 and convolution width 4. The 1024-token
threshold is an experiment on this GPU. Chunked prefill is opt-in.
`mean_rule.json` is an earlier run using the mean request length and
`tile.json` is an exploratory sweep. These runs do not measure model
serving latency. Check the original GPU files from this directory with
`(cd results && sha256sum -c results.sha256)`.
