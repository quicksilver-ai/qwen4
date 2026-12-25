#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reference logits for the small oQ4e pack of the GPU test, from oMLX on stock MLX.

The pack has the real pack's formats and matrix shapes with invented weights. Write it first:

    QWEN4_OQ4E_PACK_OUT=<pack> zig build gpu-test -Dfilter="oQ4e reference pack"

then run this with a Python that has stock MLX 0.33.0, mlx-vlm and oMLX's requirements:

    python -B gen_oq4e_model_reference.py <oMLX source tree> <pack> <out file>

Out file, little endian: 32 bytes SHA-256 of model.safetensors; then for each prompt length in LENS
three rows of 1024 f32 logits: after the prompt, after 1 and after 17 more tokens; then the stock
full-attention layer's own f32 loader tensors: rotary.inv_freq [32], q_norm._scale() [256], and
k_norm._scale() [256].
"""
import hashlib
import json
import struct
import sys

sys.path.insert(0, sys.argv[1])
import mlx.core as mx  # noqa: E402
from pathlib import Path  # noqa: E402
from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime  # noqa: E402

LENS = [1, 4, 16, 65, 131, 563, 2600]
MASK = (1 << 64) - 1


def mix(z):
    z = (z + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


pack = Path(sys.argv[2])
configure_qwen4_exp_runtime(pack, mode="resident", mtp_enabled=False)
from mlx_vlm.utils import load_model  # noqa: E402

model = load_model(pack, lazy=False)
lm = model.language_model
sha = hashlib.sha256((pack / "model.safetensors").read_bytes()).digest()


def step(ids, cache):
    out = lm(mx.array([ids]), cache=cache)
    mx.eval(out.logits)
    return out


blob = [sha]
for n in LENS:
    prompt = [mix(i) % 1024 for i in range(n)]
    cache = lm.make_cache()
    rows = [step(prompt, cache).logits[0, -1], step([77], cache).logits[0, -1]]
    for t in [78] + list(range(81, 96)):
        last = step([t], cache).logits[0, -1]
    rows.append(last)
    for r in rows:
        blob.append(memoryview(r.astype(mx.float32)).tobytes())
        print(n, "top", int(mx.argmax(r)), "sd", float(mx.std(r.astype(mx.float32))), "finite", bool(mx.all(mx.isfinite(r))))

full_layer = next(l for l in lm.model.layers if hasattr(l, "self_attn"))
rot_inv_freq = full_layer.self_attn.rotary_emb.inv_freq
q_scale = full_layer.self_attn.q_norm._scale()
k_scale = full_layer.self_attn.k_norm._scale()
mx.eval(rot_inv_freq, q_scale, k_scale)
assert rot_inv_freq.dtype == mx.float32 and rot_inv_freq.shape == (32,), (rot_inv_freq.dtype, rot_inv_freq.shape)
assert q_scale.dtype == mx.float32 and q_scale.shape == (256,), (q_scale.dtype, q_scale.shape)
assert k_scale.dtype == mx.float32 and k_scale.shape == (256,), (k_scale.dtype, k_scale.shape)
blob.append(memoryview(rot_inv_freq).tobytes())
blob.append(memoryview(q_scale).tobytes())
blob.append(memoryview(k_scale).tobytes())
raw = b"".join(blob)
hdr = json.dumps({"data": {"dtype": "U8", "shape": [len(raw)], "data_offsets": [0, len(raw)]}}, separators=(",", ":")).encode("utf-8")
hdr += b" " * ((-len(hdr)) % 8)
Path(sys.argv[3]).write_bytes(struct.pack("<Q", len(hdr)) + hdr + raw)
