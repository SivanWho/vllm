"""Check the exported GPU vectors on CPU using NumPy only.

Each entry in orders[step] identifies the logical request at that batch
position. All states in the file use logical request order.
"""

import json
from pathlib import Path

import numpy as np


def main():
    path = Path(__file__).resolve().parents[1] / "results" / "gdn2_vectors.npz"
    with np.load(path, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}

    q, k, v, g, b, w = (data[key].astype(np.float64) for key in "qkvgbw")
    state = data["initial"].astype(np.float64)
    scale = q.shape[-1] ** -0.5
    pos = 0
    results = {}

    def token(request):
        nonlocal pos
        i = pos
        pos += 1
        a = state[request] * np.exp(g[i, :, :, None])
        erased = np.einsum("hkv,hk->hv", a, b[i] * k[i])
        state[request] = a + k[i, :, :, None] * (w[i] * v[i] - erased)[:, None, :]
        return np.einsum("hkv,hk->hv", state[request], q[i]) * scale

    def check(name, value, atol):
        x = np.asarray(value)
        y = data[name]
        assert x.shape == y.shape and np.isfinite(y).all() and np.isfinite(x).all()
        results[name] = float(np.max(np.abs(x - y)))
        np.testing.assert_allclose(x, y, rtol=0, atol=atol)

    out = [token(i) for i, length in enumerate(data["lengths"]) for _ in range(length)]
    check("prefill_out", out, 1e-3)
    check("prefill_state", state, 1e-5)
    decode = [token(i) for batch in data["orders"] for i in batch]
    check("decode_out", decode, 1e-3)
    check("final_state", state, 1e-5)
    assert pos == len(q)
    print(json.dumps({"tokens": pos, "max_abs": results}, indent=2))


if __name__ == "__main__":
    main()
