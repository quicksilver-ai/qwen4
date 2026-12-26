#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""References for the `oq4e routing` GPU test, from stock MLX 0.33.0.

    python -B gen_oq4e_routing_reference.py synthetic > tests/data/oq4e_routing_mlx_0_33_0.txt
    python -B gen_oq4e_routing_reference.py ties tests/data/oq4e_routing_ties.safetensors
    python -B gen_oq4e_routing_reference.py ties <out file> <*.npz ...>

`ties` writes router rows with stock's choice. Kept: at most 400 rows where ranking the logits, or taking
the lowest index of equal probabilities, chooses other experts than stock, and 100 other rows. Without
npz files the logits are random. An npz holds rows captured from a pack: `logits` (bf16 bits), and
stock's `inds` and `scores`. Do not commit captured rows: they are derived from prompts.
"""
import json
import struct
import sys

import mlx.core as mx
import numpy as np

E, K, TOPK = 256, 2048, 8
ROWS = [1, 2, 3, 4, 8, 15, 16, 17, 31, 32, 33, 64, 65, 131, 562, 2048, 4096]


def value(start, n):
    z = np.arange(start, start + n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return mx.array(((z % np.uint64(2048)).astype(np.float32) - 1024) / 1024).astype(mx.bfloat16)


def fnv(raw):
    h = 0xCBF29CE484222325
    for b in raw:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def route(logits):
    """`Qwen3_5MoeSparseMoeBlock.__call__` up to the experts."""
    gates = mx.softmax(logits, axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-TOPK, axis=-1)[..., -TOPK:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    return gates, inds, scores / scores.sum(axis=-1, keepdims=True)


def synthetic():
    print(f"# Stock MLX {mx.__version__}: rows, FNV-1a 64 of the logits (bf16), experts (u32) and scores (bf16)")
    w = value(0x40000000, E * K).reshape(E, K)
    for m in ROWS:
        logits = value(0x80000000, m * K).reshape(1, m, K) @ w.T
        _, inds, scores = route(logits)
        mx.eval(logits, inds, scores)
        parts = (np.array(logits.view(mx.uint16)), np.array(inds).astype(np.uint32), np.array(scores.view(mx.uint16)))
        print(m, *(f"{fnv(p.tobytes()):016x}" for p in parts))


def ties(out, files):
    if files:
        logits, inds, scores = (np.concatenate([np.load(f)[k] for f in files]) for k in ("logits", "inds", "scores"))
    else:
        rng = np.random.default_rng(5)
        raw = np.concatenate([rng.normal(size=(1500, E)) * scale for scale in (0.3, 1, 3)]).astype(np.float32)
        x = mx.array(raw).astype(mx.bfloat16)
        _, i, s = route(x[None])
        logits, inds, scores = (np.array(v).astype(np.uint16) for v in (x.view(mx.uint16), i[0], s[0].view(mx.uint16)))
    x = mx.array(logits).view(mx.bfloat16)
    p = np.array(route(x[None])[0][0].astype(mx.float32))
    b = np.array(x.astype(mx.float32))
    idx = np.broadcast_to(np.arange(E), p.shape)
    best = lambda *keys: np.sort(np.lexsort(keys, axis=1)[:, -TOPK:], axis=1)
    want = np.sort(inds.astype(int), axis=1)
    hard = (best(-idx, p) != want).any(1) | (best(idx, b) != want).any(1)
    assert (best(idx, p) == want).all(), "stock does not rank the probabilities with the highest index first"
    take = lambda at, n: at[np.linspace(0, len(at) - 1, min(n, len(at))).astype(int)]
    keep = np.concatenate([take(np.flatnonzero(hard), 400), take(np.flatnonzero(~hard), 100)])
    raw = np.concatenate([logits, inds, scores], axis=1)[keep].astype("<u2").tobytes()
    hdr = json.dumps({"data": {"dtype": "U8", "shape": [len(raw)], "data_offsets": [0, len(raw)]}}, separators=(",", ":")).encode("utf-8")
    hdr += b" " * ((-len(hdr)) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)) + hdr + raw)
    print(f"{len(keep)} rows of {len(p)}; {hard.sum()} rows need stock's exact rule", file=sys.stderr)


if sys.argv[1] == "synthetic":
    synthetic()
else:
    ties(sys.argv[2], sys.argv[3:])
