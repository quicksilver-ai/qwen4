#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the header of a GGUF file without its tokenizer lists, for src/pack_lists (scripts/update-pack-manifests.sh).

  gguf-header.py START SIZE OUT

START is the beginning of the file, with the whole header. SIZE is the size of the whole file. Prints the size that the
file would have with the header in OUT: the bytes after the header keep their number.
"""

import struct
import sys

DROPPED = {b"tokenizer.ggml." + k for k in (b"tokens", b"token_type", b"merges", b"scores")}
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
UINT32, STRING, ARRAY = 4, 8, 9


class Reader:
    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def take(self, n: int) -> bytes:
        if n > len(self.data) - self.at:
            raise SystemExit("gguf-header: the header is longer than the bytes that were read")
        self.at += n
        return self.data[self.at - n : self.at]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def skip(self, kind: int) -> None:
        if kind == STRING:
            self.take(self.u64())
        elif kind == ARRAY:
            inner, count = self.u32(), self.u64()
            if inner in FIXED:
                self.take(FIXED[inner] * count)
            else:
                for _ in range(count):
                    self.skip(inner)
        elif kind in FIXED:
            self.take(FIXED[kind])
        else:
            raise SystemExit(f"gguf-header: unknown value type {kind}")


def main(start: str, size: int, out: str) -> None:
    with open(start, "rb") as f:
        r = Reader(f.read())
    if r.take(4) != b"GGUF":
        raise SystemExit("gguf-header: not a GGUF file")
    version = r.u32()
    if version not in (2, 3):
        raise SystemExit(f"gguf-header: unknown version {version}")
    tensors, entries = r.u64(), r.u64()
    kept, alignment = [], 32
    for _ in range(entries):
        begin = r.at
        key = r.take(r.u64())
        kind = r.u32()
        value = r.at
        r.skip(kind)
        if key == b"general.alignment":
            if kind != UINT32:
                raise SystemExit("gguf-header: general.alignment is not a uint32")
            alignment = struct.unpack("<I", r.data[value : r.at])[0]
        if key not in DROPPED:
            kept.append(r.data[begin : r.at])
    infos = r.at
    for _ in range(tensors):
        r.take(r.u64())
        r.take(8 * r.u32() + 4 + 8)
    head = b"GGUF" + struct.pack("<IQQ", version, tensors, len(kept)) + b"".join(kept) + r.data[infos : r.at]

    def aligned(n: int) -> int:
        return (n + alignment - 1) // alignment * alignment

    if size < aligned(r.at):
        raise SystemExit("gguf-header: the file ends in its header")
    with open(out, "wb") as f:
        f.write(head)
    print(aligned(len(head)) + size - aligned(r.at))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
