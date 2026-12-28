#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the stock-MLX reference for the rope angles of the full-attention layers.

The input is the vector (1 x 32, 0 x 32), so the output is the cosine and then the sine of each of the 32 angles.
One row per position: `position f32-bits...` (64 values). The GPU test `the rope angles of .mlx` compares them.

    python3 -I gen_rope_angles_reference.py <mlx site dir> <out file>
"""
import sys

sys.path.insert(0, sys.argv[1])
import mlx.core as mx  # noqa: E402

assert mx.__version__ == "0.33.0", mx.__version__
probe = mx.concatenate([mx.ones((1, 1, 1, 32)), mx.zeros((1, 1, 1, 32))], axis=-1)
out = [f"# mlx {mx.__version__} fast.rope, dims=64 traditional=False base=1e7 scale=1, f32"]
for pos in (0, 1, 17, 17724, 262143):
    y = mx.fast.rope(probe, 64, traditional=False, base=10_000_000.0, scale=1.0, offset=pos)
    out.append(f"{pos} " + " ".join(f"{v:08x}" for v in y.view(mx.uint32).reshape(-1).tolist()))
with open(sys.argv[2], "w") as fh:
    fh.write("\n".join(out) + "\n")
