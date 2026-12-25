#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reference values for the oQ4e decode kernels, from oMLX's Qwen4 on stock MLX 0.33.0.

    python -B gen_oq4e_decode_reference.py <oMLX source tree> tests/data

Writes oq4e_decode_hc.safetensors (hyper-connection step) and oq4e_decode_moe.safetensors (router, routed experts and
shared expert). Weights and inputs are invented; tests/oq4e_decode_fixture.zig builds the same ones.

16 rows. A row has the same reference at every row count from 1 to 16.
- Hyper-connection: oMLX's fused step, which stock serving runs for up to 16 rows. It keeps F32 longer
  than the unfused modules, so the two differ in the last bit; the script prints by how much.
- Experts: the unfused one-token step. oMLX's fused kernels give the same bits; the script checks it.
All values are little-endian bf16 bits, except the experts (uint16), in the order written below. The
last 8 bytes are a checksum of the inputs.
"""
import json
import os
import struct
import sys


def pack_safetensors(raw: bytes) -> bytes:
    hdr = json.dumps({"data": {"dtype": "U8", "shape": [len(raw)], "data_offsets": [0, len(raw)]}}, separators=(",", ":")).encode("utf-8")
    hdr += b" " * ((-len(hdr)) % 8)
    return struct.pack("<Q", len(hdr)) + hdr + raw

sys.path.insert(0, sys.argv[1])
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from pathlib import Path
from types import SimpleNamespace

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch  # noqa: E402

apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock  # noqa: E402
from mlx_vlm.models.qwen4_exp import hc_fused, language as L  # noqa: E402
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear  # noqa: E402
from omlx.patches import qwen35_moe_routed_decode as routed  # noqa: E402

ROWS, H, HC, LR, E, I, TOPK = 16, 2048, 4, 256, 16, 512, 8


def rand(seed, n):
    z = np.arange(seed << 32, (seed << 32) + n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def bf16(values, *shape):
    return mx.array(values.astype(np.float32)).astype(mx.bfloat16).reshape(*shape)


def signed(seed, span, unit, *shape):
    """Multiples of `unit` in [-span / 2, span / 2) * unit."""
    n = int(np.prod(shape))
    return bf16(((rand(seed, n) % np.uint64(span)).astype(np.int64) - span // 2) * unit, *shape)


def affine(seed, bits, group, unit, *shape):
    """Weight words, scales in [1, 2) * unit and biases that center the codes, for `shape` = [..., N, K]."""
    *lead, k = shape
    n = int(np.prod(lead))
    words = mx.array((rand(seed, n * k * bits // 32) & np.uint64(0xFFFFFFFF)).astype(np.uint32))
    groups = n * k // group
    scales = (1024 + (rand(seed + 1, groups) % np.uint64(1024)).astype(np.int64)) * (unit / 1024)
    r = (rand(seed + 2, groups) % np.uint64(64)).astype(np.int64)
    biases = -(160 + r) * unit if bits == 8 else -(148 + r) * (unit / 16)
    return words.reshape(*lead, k * bits // 32), bf16(scales, *lead, k // group), bf16(biases, *lead, k // group)


def linear(seed, bits, group, unit, n, k):
    m = nn.QuantizedLinear(k, n, bias=False, group_size=group, bits=bits)
    m.weight, m.scales, m.biases = affine(seed, bits, group, unit, n, k)
    return m


def raw(x):
    return np.array(x.astype(mx.bfloat16).view(mx.uint16))


def checksum(*arrays):
    """Sum of value times position over the inputs, for the fixture's own check."""
    total = np.uint64(0)
    for a in arrays:
        v = (np.array(a) if a.dtype == mx.uint32 else raw(a)).reshape(-1).astype(np.uint64)
        total += (v * np.arange(1, v.size + 1, dtype=np.uint64)).sum(dtype=np.uint64)
    return np.array([total], dtype="<u8").tobytes()


def parts_of(q):
    return q.weight, q.scales, q.biases


def same(a, b):
    return bool((raw(a) == raw(b)).all())


def by_row(f, *xs):
    """`f` on each row as its own [1, 1, ...] step."""
    outs = [f(*(x[r : r + 1][None] for x in xs)) for r in range(ROWS)]
    mx.eval(outs)
    return [mx.concatenate([o[i].reshape(1, -1) for o in outs]) for i in range(len(outs[0]))]


def hyper_connection(out):
    m = L.Qwen4ExpGatedResidual(SimpleNamespace(hc_count=HC, hidden_size=H, hc_lowrank=LR, rms_norm_eps=1e-6))
    m.hc_norm.weight = signed(1, 1024, 2.0**-12, HC * H)
    m.input_mix_weight_down = linear(10, 8, 64, 2.0**-10, LR, HC * H)
    m.input_mix_weight_up = linear(20, 8, 64, 2.0**-10, HC * H, LR)
    m.block_inject_weight = linear(30, 8, 64, 2.0**-10, HC, HC * H)
    m.eval()
    stream = signed(2, 4096, 2.0**-10, ROWS, HC * H)
    branch = signed(3, 4096, 2.0**-10, ROWS, H)
    gate = signed(4, 1024, 2.0**-10, ROWS, HC) + mx.array(1.0, mx.bfloat16)

    def step(h):
        mixed, _, inject = m(h)
        return mixed, inject

    def write_step(h, b, g):
        written = L._hc_write(h, b, g)
        return (written, *step(written))

    def fused(rows, write):
        ops = (branch[None, :rows], gate[None, :rows]) if write else None
        mixed, w, inject = hc_fused.fused_forward(m, stream[None, :rows], ops)
        return [g.reshape(rows, -1) for g in ((w, mixed, inject) if write else (mixed, inject))]

    def exact(h):
        """The step in float64 on the CPU, from the same bf16 inputs."""
        f = lambda v: np.array(v.astype(mx.float32)).astype(np.float64)
        dense = lambda q: f(mx.dequantize(q.weight, q.scales.astype(mx.float32), q.biases.astype(mx.float32), q.group_size, q.bits))
        sig = lambda v: 1 / (1 + np.exp(-v))
        x = f(h).reshape(-1, HC, H)
        n = x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6) * (1 + f(m.hc_norm.weight)).reshape(HC, H)
        flat = n.reshape(-1, HC * H)
        d = flat @ dense(m.input_mix_weight_down).T / HC
        up = sig((d * sig(d)) @ dense(m.input_mix_weight_up).T).reshape(-1, HC, H)
        return (up * n).mean(1), 2 * sig(flat @ dense(m.block_inject_weight).T / HC)

    err = lambda a, b: float(np.sqrt(((np.array(a.astype(mx.float32)) - b) ** 2).mean() / (b**2).mean()))
    hc_fused._DISABLED = True
    unfused, unfused_w = by_row(step, stream), by_row(write_step, stream, branch, gate)
    for rows in (2, 4, 8, 16):
        got = write_step(stream[None, :rows], branch[None, :rows], gate[None, :rows])
        print(f"hyper-connection, unfused, {rows:2d} rows in one step: equal to one row at a time:",
              [same(g.reshape(rows, -1), w[:rows]) for g, w in zip(got, unfused_w)], "(written, mixed, inject)")
    hc_fused._DISABLED = False
    assert hc_fused.compatible(m, stream[None])
    plain, written = fused(ROWS, False), fused(ROWS, True)
    for rows in range(1, ROWS):
        for got, ref in ((fused(rows, False), plain), (fused(rows, True), written)):
            assert all(same(g, r[:rows]) for g, r in zip(got, ref)), f"fused bits of a row depend on the row count ({rows})"
    print("hyper-connection, fused: a row has the same bits at every row count from 1 to 16")
    print("fused equal to unfused:", [same(a, b) for a, b in zip(written, unfused_w)], "(written, mixed, inject)")
    want = exact(stream)
    for i, name in enumerate(("mixed", "inject")):
        print(f"{name}: relative error to float64: fused {err(plain[i], want[i]):.2e}, unfused {err(unfused[i], want[i]):.2e};",
              f"values with equal bits {(raw(plain[i]) == raw(unfused[i])).mean():.0%}")
    (Path(out) / "oq4e_decode_hc.safetensors").write_bytes(
        pack_safetensors(
            b"".join(raw(x).tobytes() for x in (*plain, *written))
            + checksum(*parts_of(m.input_mix_weight_down), *parts_of(m.input_mix_weight_up), *parts_of(m.block_inject_weight),
                       m.hc_norm.weight, stream, branch, gate)))


def experts(out):
    args = SimpleNamespace(hidden_size=H, moe_intermediate_size=I, shared_expert_intermediate_size=I,
                           num_experts=E, num_experts_per_tok=TOPK, norm_topk_prob=True)
    m = Qwen3_5MoeSparseMoeBlock(args)
    gate_up = affine(40, 4, 64, 2.0**-8, E, 2 * I, H)
    down = affine(50, 4, 64, 2.0**-7, E, H, I)

    def switch(parts, n, k):
        s = QuantizedSwitchLinear(k, n, E, bias=False, group_size=64, bits=4)
        s.weight, s.scales, s.biases = (mx.contiguous(p) for p in parts)
        return s

    m.switch_mlp.gate_proj = switch([p[:, :I] for p in gate_up], I, H)
    m.switch_mlp.up_proj = switch([p[:, I:] for p in gate_up], I, H)
    m.switch_mlp.down_proj = switch(down, H, I)
    m.gate.weight = signed(60, 4096, 2.0**-16, E, H)
    m.shared_expert.gate_proj = linear(70, 8, 128, 2.0**-12, I, H)
    m.shared_expert.up_proj = linear(80, 8, 128, 2.0**-12, I, H)
    m.shared_expert.down_proj = linear(90, 8, 128, 2.0**-11, H, I)
    m.shared_expert_gate = linear(100, 8, 64, 2.0**-12, 1, H)
    m.eval()
    x = signed(5, 4096, 2.0**-10, ROWS, H)

    def step(x):
        gates = mx.softmax(m.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-TOPK, axis=-1)[..., -TOPK:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / scores.sum(axis=-1, keepdims=True)
        s, e = m.switch_mlp, m.shared_expert
        wide = mx.expand_dims(x, (-2, -3))
        act = s.activation(s.up_proj(wide, inds), s.gate_proj(wide, inds))
        shared = nn.silu(e.gate_proj(x)) * e.up_proj(x)
        y = m(x)
        # The parts must be the ones the block uses.
        whole = (s.down_proj(act, inds).squeeze(-2) * scores[..., None]).sum(axis=-2)
        whole = whole + mx.sigmoid(m.shared_expert_gate(x)) * e.down_proj(shared)
        assert x.shape[1] > 1 or same(whole, y), "the parts do not add up to the block"
        return inds.astype(mx.float32), scores, act, shared, m.shared_expert_gate(x), y

    ref = by_row(step, x)
    names = ("experts", "scores", "routed act", "shared act", "gate logit", "output")
    for rows in (2, 4, 8, 16):
        got = step(x[None, :rows])
        print(f"experts, stock {rows:2d} rows in one step: equal to one row at a time:",
              {n: bool(mx.array_equal(g.reshape(rows, -1), r[:rows])) for n, g, r in zip(names, got, ref)})
    m.switch_mlp.gate_up_proj = switch(gate_up, 2 * I, H)
    plan = routed._build_plan(m)
    assert plan is not None and plan.fold
    inds, scores = ref[0].astype(mx.uint32), ref[1]
    for rows in (1, 2, 3, 4, 8, 15, 16):
        if rows == 1:
            y = routed.routed_decode(plan, x[:1], inds[:1], scores[:1])
        else:
            y = routed.routed_window(plan, x[:rows], inds[:rows], scores[:rows])
        print(f"experts, oMLX fused {rows:2d} rows: equal to stock one row at a time:", same(y.reshape(rows, -1), ref[5][:rows]))
    parts = [np.array(ref[0]).astype("<u2")] + [raw(r) for r in ref[1:]]
    (Path(out) / "oq4e_decode_moe.safetensors").write_bytes(
        pack_safetensors(
            b"".join(p.tobytes() for p in parts)
            + checksum(*gate_up, *down, *parts_of(m.shared_expert.gate_proj), *parts_of(m.shared_expert.up_proj),
                       *parts_of(m.shared_expert.down_proj), *parts_of(m.shared_expert_gate), m.gate.weight, x)))
    print("spread of the output:", float(mx.std(ref[5].astype(mx.float32))), "experts used:", len(np.unique(parts[0])))


print("MLX", mx.__version__)
hyper_connection(sys.argv[2])
experts(sys.argv[2])
