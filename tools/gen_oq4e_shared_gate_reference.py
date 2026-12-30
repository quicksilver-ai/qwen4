#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the stock-MLX reference for the quantized shared-expert gate of an oQ4e pack.

Shape and format come from the pack headers: Q8-G64, N=1, K=2048, BF16 scales and biases.
The inputs are invented bit patterns from splitmix64 (no pack weights); the GPU test
`oq4e shared gate` rebuilds the same bits. Output rows are `case m logit-bits...` for short
steps and `case m fnv1a64=<hash>` for long ones.

Also prints how many logits change when the weight is first rounded to BF16 (load-time
dequantization), against the same x: once through MLX's BF16 matmul and once as an exact f64 sum.

    python3 -I gen_oq4e_shared_gate_reference.py <mlx site dir> <out file>
"""
import sys

sys.path.insert(0, sys.argv[1])
import mlx.core as mx  # noqa: E402

K, G = 2048, 64
MS = [1, 2, 4, 7, 8, 16, 31, 33, 131, 563, 1780, 17725]
MASK = (1 << 64) - 1


def mix(z):
    z = (z + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def bf(sign, exp, mant):
    return (sign << 15) | (exp << 7) | mant


def scale_bits(case, g):
    r = mix(0x5CA1E000 + g)
    if case == "edge":
        # zero, negative, subnormal, tiny, large and power-of-two scales
        return [0, bf(1, 118, r & 127), r & 127, bf(0, 1, r & 127),
                bf(0, 130, r & 127), bf(0, 119, 0), bf(0, 119, 127), 0x8000][g % 8]
    return bf(0, 116 + r % 4, (r >> 8) & 127)


def bias_bits(case, g):
    r = mix(0xB1A50000 + g)
    if case == "edge":
        s = scale_bits(case, g)
        if g % 3 == 0 and (s >> 7) & 255 > 8:
            return (s ^ 0x8000) + (7 << 7)  # exactly -128 * scale: codes near 128 cancel
        return [0, 0x8000, bf(1, 125, r & 127), r & 127][g % 4]
    return bf(1, 122 + r % 4, (r >> 8) & 127)


def x_bits(case, i):
    r = mix(0xAC710000 + i)
    if case == "edge" and i % 11 == 0:
        return [0, 0x8000, r & 127, bf(r & 1, 134, (r >> 8) & 127), bf(r & 1, 1, 0)][(i // 11) % 5]
    return bf(r & 1, 120 + (r >> 1) % 8, (r >> 8) & 127)


def bits_to_bf16(rows, cols, bits):
    return mx.array(bits, dtype=mx.uint16).reshape(rows, cols).view(mx.bfloat16)


def fnv(vals):
    h = 0xCBF29CE484222325
    for v in vals:
        for b in (v & 255, v >> 8):
            h = ((h ^ b) * 0x100000001B3) & MASK
    return h


out = [f"# mlx {mx.__version__} quantized_matmul, bits=8 group_size=64 N=1 K=2048, BF16"]
for case in ("typical", "edge"):
    w = mx.array([mix(0x3E160000 + i) & 0xFFFFFFFF for i in range(K // 4)], dtype=mx.uint32).reshape(1, -1)
    s = bits_to_bf16(1, K // G, [scale_bits(case, g) for g in range(K // G)])
    b = bits_to_bf16(1, K // G, [bias_bits(case, g) for g in range(K // G)])
    q = w.view(mx.uint8).reshape(-1, G).astype(mx.float32)
    deq = (q * s.astype(mx.float32).reshape(-1, 1) + b.astype(mx.float32).reshape(-1, 1)).reshape(1, K).astype(mx.bfloat16)
    xs = [x_bits(case, i) for i in range(563 * K)]
    base = bits_to_bf16(563, K, xs)
    for m in MS:
        # long steps repeat the 563 rows, so both sides stay cheap to build
        x = base[mx.arange(m) % 563]
        mx.eval(x)
        y = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=G, bits=8)
        d = x @ deq.T
        ref = y.view(mx.uint16).reshape(-1).tolist()
        dq = d.view(mx.uint16).reshape(-1).tolist()
        with mx.stream(mx.cpu):
            f = (x.astype(mx.float64) @ deq.T.astype(mx.float64)).astype(mx.bfloat16)
            fd = f.view(mx.uint16).reshape(-1).tolist()
        sg = mx.sigmoid(y).view(mx.uint16).reshape(-1).tolist()
        sd = mx.sigmoid(d).view(mx.uint16).reshape(-1).tolist()
        n1 = sum(a != c for a, c in zip(ref, dq))
        n2 = sum(a != c for a, c in zip(ref, fd))
        n3 = sum(a != c for a, c in zip(sg, sd))
        fin = bool(mx.all(mx.isfinite(y)))
        print(f"{case:8s} m={m:5d} finite={fin} logits changed by BF16 weights: mlx-bf16-matmul {n1}/{m}, exact-sum {n2}/{m}; after sigmoid {n3}/{m}")
        out.append(f"{case} {m} " + (" ".join(f"{v:04x}" for v in ref) if m <= 131 else f"fnv1a64={fnv(ref):016x}"))
with open(sys.argv[2], "w") as fh:
    fh.write("\n".join(out) + "\n")
