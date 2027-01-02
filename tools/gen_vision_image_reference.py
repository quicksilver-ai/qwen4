#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the MLX-VLM reference for the preparation of an image: resized bytes, patches and positions.

The pixels come from a formula, so the host tests `vision image: ... of MLX-VLM` rebuild them. Output rows:
    image <width> <height> <min pixels> <max pixels> <resized width> <resized height> <resized RGB> <patches>
    positions <rows> <positions saved> <positions> <at> <rows y> <rows x> [<at> <rows y> <rows x> ...]
Resized RGB, patches (f32) and positions (u32, three per row) are SHA-256 hashes of the little-endian values.

    python3 -I gen_vision_image_reference.py <out file>

Needs mlx, numpy, pillow and a git checkout of mlx-vlm at COMMIT. Runs on the CPU, without a model.
"""
import hashlib
import pathlib
import subprocess
import sys
import types

import mlx.core as mx
import numpy as np
import PIL

mx.set_default_device(mx.cpu)

from mlx_vlm.models.qwen3_vl import processing_qwen3_vl as processing  # noqa: E402
from mlx_vlm.models.qwen3_vl.language import LanguageModel  # noqa: E402

COMMIT = "d2fb697a2ff008f7db83daf6f8dacbba8babcf42"
TEXT, START, END, IMAGE, VIDEO = range(5)
IMAGES = [
    (256, 256, 3136, 1003520),  # keeps its size
    (300, 200, 65536, 16777216),  # the limits of the published packs
    (1000, 667, 3136, 200704),  # over the limit
    (333, 1000, 3136, 1003520),  # a little smaller in both directions
    (10, 10, 3136, 1003520),  # below the limit
    (80, 112, 3136, 1003520),  # 2.5 and 3.5 units
    (1, 200, 3136, 1003520),
    (200, 1, 3136, 1003520),
]
# The rows of text before each image and after the last one, and the rows of each image along y and x.
PROMPTS = [
    ([2, 1], [(8, 8)]),
    ([5, 3, 1, 40], [(7, 10), (25, 1), (2, 31)]),
]


def sha(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values).astype(dtype).tobytes()).hexdigest()


def pixels(width, height):
    z = np.arange(width * height * 3, dtype=np.uint64) * 0x9E3779B1 & 0xFFFFFFFF
    z = (z ^ z >> np.uint64(15)) * 0x85EBCA77 & 0xFFFFFFFF
    return (z >> np.uint64(24)).astype(np.uint8).reshape(height, width, 3)


def image_row(width, height, least, most):
    processor = processing.Qwen3VLImageProcessor(size={"shortest_edge": least, "longest_edge": most})
    image = pixels(width, height).transpose(2, 0, 1)
    to_height, to_width = processor._resolved_size(height, width, factor=32)
    resized = processing._resize_video_frames(image[None], to_height, to_width)[0]
    patches, grid = processor._process_one(image)
    assert resized.dtype == np.uint8 and patches.dtype == np.float32
    assert grid == [1, to_height // 16, to_width // 16], grid
    if (to_width, to_height) == (width, height):
        assert all(len(np.unique(colour)) == 256 for colour in resized), "a byte value is missing"
    hashes = sha(resized.transpose(1, 2, 0), np.uint8), sha(patches, "<f4")
    return " ".join(map(str, ("image", width, height, least, most, to_width, to_height, *hashes)))


def positions_row(text, images):
    tokens, spans = [], []
    for before, (y, x) in zip(text, images):
        tokens += [TEXT] * (before - 1) + [START]
        spans += [len(tokens), y, x]
        tokens += [IMAGE] * (y * x)
    tokens += [TEXT] * text[-1]
    config = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=2),
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=START,
    )
    grid = mx.array([[1, 2 * y, 2 * x] for y, x in images])
    positions, delta = LanguageModel.get_rope_index(types.SimpleNamespace(config=config), mx.array([tokens]), grid)
    hashed = sha(np.array(positions)[:, 0].T, "<u4")
    return " ".join(map(str, ("positions", len(tokens), -delta.item(), hashed, *spans)))


source = pathlib.Path(processing.__file__).resolve().parents[3]
head = subprocess.run(["git", "-C", source, "rev-parse", "HEAD"], capture_output=True, check=True, text=True).stdout.strip()
assert head == COMMIT, head
rows = [f"# mlx-vlm {COMMIT}, pillow {PIL.__version__}, numpy {np.__version__}"]
rows += [image_row(*image) for image in IMAGES]
rows += [positions_row(*prompt) for prompt in PROMPTS]
pathlib.Path(sys.argv[1]).write_text("\n".join(rows) + "\n")
