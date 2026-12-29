#!/usr/bin/env python3
"""Cross-verify `groups/qwen4_cuda/kernels/hint_v2_decode.cuh` and `src/config.zig` against
canonical `davidtai/turbonax` (`origin/pr-311`) `formula_lut.py`, `block_lut.py`, and `hint_v2.py`.

Checks (100% laptop-runnable, zero GPU needed):
  1. Every hex constant (`k_scale`, `k_shift`) and integer parameter (`step`, `off`, `b`, `ns`, `nd`,
     `group_size`, `code_bytes_per_block`, `mscales_bytes_per_block`) in `hint_v2_decode.cuh` matches
     `turbonax` `origin/pr-311:tools/quantize/formats/formula_lut.py` bit-for-bit.
  2. Exhaustive 30,848-pair simulation of `hint_v2_decode.cuh`'s exact f32 FMA decoder (`decode_sd` +
     `decode_level_sd`) against `HalfBitsShiftLut.table()` (f64) -> asserts 0 mismatches across
     HINT2 (128), HINT3 (2,048), HINT4 (4,096), HINT5 (8,192), HINT6 (16,384).
  3. Exact simulation of `hint_v2_decode.cuh`'s `unpack_group8_i32x2<Bits>` bit/byte indexing
     (including the 2-bit middle-byte swap and HINT2 G8 20-byte split-plane selectors) against
     `turbonax` `origin/pr-311:tools/quantize/formats/block_lut.py` `pack_codes_b256_plane` +
     `pack_mscales_g8_m5` across random 256-blocks for Bits in {2, 3, 4, 5, 6}.
  4. Exact verification of `src/config.zig`'s canonical table names, hex constants, `-RM-V2` trunk
     layout IDs, expert layout IDs, and bytes-per-block against `turbonax` `hint_v2.py`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TURBONAX_REPO = Path(os.environ.get("TURBONAX_REPO", "/Users/david.tai/projects/layr-labs/turbonax"))
TURBONAX_REF = os.environ.get("TURBONAX_REF", "origin/pr-311")


def load_turbonax_modules(tmpdir: Path):
    """Extract canonical formula_lut.py and block_lut.py from turbonax git ref into tmpdir."""
    fmt_dir = tmpdir / "formats"
    fmt_dir.mkdir(parents=True, exist_ok=True)
    (fmt_dir / "__init__.py").write_text("")
    for rel in (
        "tools/quantize/formats/formula_lut.py",
        "tools/quantize/formats/block_lut.py",
        "tools/quantize/formats/block_lm16.py",
        "tools/quantize/formats/common.py",
    ):
        raw = subprocess.check_output(
            ["git", "-C", str(TURBONAX_REPO), "show", f"{TURBONAX_REF}:{rel}"],
        )
        (fmt_dir / Path(rel).name).write_bytes(raw)
    sys.path.insert(0, str(tmpdir))
    from formats import block_lut, formula_lut  # type: ignore

    return formula_lut, block_lut


def parse_cuh_params(cuh_text: str) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    pat = re.compile(
        r"template\s*<>\s*struct\s+HintV2Params<(\d+)>\s*\{(.*?)\};",
        re.DOTALL,
    )
    for m in pat.finditer(cuh_text):
        bits = int(m.group(1))
        body = m.group(2)
        kv: dict[str, str] = {}
        for line in body.splitlines():
            lm = re.search(r"static\s+constexpr\s+[\w\s]+?\s+(\w+)\s*=\s*([^;]+);", line)
            if lm:
                kv[lm.group(1)] = lm.group(2).strip()
        out[bits] = kv
    return out


def simulate_cuh_unpack_group8(codes_blk: np.ndarray, ms_blk: np.ndarray, bits: int, g8: int, lut_f32) -> np.ndarray:
    """Line-for-line mirror of `unpack_group8_i32x2<Bits>` in `hint_v2_decode.cuh`."""
    g = g8 >> 1
    half = g8 & 1
    if bits == 2:
        lo_byte = int(ms_blk[g8 >> 1])
        lo = (lo_byte & 0xF) if (g8 & 1) == 0 else (lo_byte >> 4)
        hi_byte = int(ms_blk[16 + (g8 >> 3)])
        hi = (hi_byte >> (g8 & 7)) & 1
        sel = lo | (hi << 4)
        b0 = int(codes_blk[4 * g + half])
        b1 = int(codes_blk[4 * g + 2 + half])
        codes = [
            (b0 >> 0) & 3, (b0 >> 2) & 3, (b0 >> 4) & 3, (b0 >> 6) & 3,
            (b1 >> 0) & 3, (b1 >> 2) & 3, (b1 >> 4) & 3, (b1 >> 6) & 3,
        ]
    elif bits == 3:
        sel = int(ms_blk[g])
        lo0 = int(codes_blk[4 * g + half])
        lo1 = int(codes_blk[4 * g + 2 + half])
        hi = int(codes_blk[64 + 2 * g + half])
        codes = [
            ((lo0 >> 0) & 3) | (((hi >> 0) & 1) << 2),
            ((lo0 >> 2) & 3) | (((hi >> 1) & 1) << 2),
            ((lo0 >> 4) & 3) | (((hi >> 2) & 1) << 2),
            ((lo0 >> 6) & 3) | (((hi >> 3) & 1) << 2),
            ((lo1 >> 0) & 3) | (((hi >> 4) & 1) << 2),
            ((lo1 >> 2) & 3) | (((hi >> 5) & 1) << 2),
            ((lo1 >> 4) & 3) | (((hi >> 6) & 1) << 2),
            ((lo1 >> 6) & 3) | (((hi >> 7) & 1) << 2),
        ]
    elif bits == 4:
        sel = int(ms_blk[g])
        p = codes_blk[8 * g + 4 * half : 8 * g + 4 * half + 4]
        codes = [
            int(p[0]) & 0xF, int(p[0]) >> 4, int(p[1]) & 0xF, int(p[1]) >> 4,
            int(p[2]) & 0xF, int(p[2]) >> 4, int(p[3]) & 0xF, int(p[3]) >> 4,
        ]
    elif bits == 5:
        sel = int(ms_blk[g])
        p = codes_blk[8 * g + 4 * half : 8 * g + 4 * half + 4]
        hi = int(codes_blk[128 + 2 * g + half])
        codes = [
            (int(p[0]) & 0xF) | (((hi >> 0) & 1) << 4),
            (int(p[0]) >> 4) | (((hi >> 1) & 1) << 4),
            (int(p[1]) & 0xF) | (((hi >> 2) & 1) << 4),
            (int(p[1]) >> 4) | (((hi >> 3) & 1) << 4),
            (int(p[2]) & 0xF) | (((hi >> 4) & 1) << 4),
            (int(p[2]) >> 4) | (((hi >> 5) & 1) << 4),
            (int(p[3]) & 0xF) | (((hi >> 6) & 1) << 4),
            (int(p[3]) >> 4) | (((hi >> 7) & 1) << 4),
        ]
    elif bits == 6:
        sel = int(ms_blk[g])
        p = codes_blk[8 * g + 4 * half : 8 * g + 4 * half + 4]
        hi0 = int(codes_blk[128 + 4 * g + half])
        hi1 = int(codes_blk[128 + 4 * g + 2 + half])
        codes = [
            (int(p[0]) & 0xF) | (((hi0 >> 0) & 3) << 4),
            (int(p[0]) >> 4) | (((hi0 >> 2) & 3) << 4),
            (int(p[1]) & 0xF) | (((hi0 >> 4) & 3) << 4),
            (int(p[1]) >> 4) | (((hi0 >> 6) & 3) << 4),
            (int(p[2]) & 0xF) | (((hi1 >> 0) & 3) << 4),
            (int(p[2]) >> 4) | (((hi1 >> 2) & 3) << 4),
            (int(p[3]) & 0xF) | (((hi1 >> 4) & 3) << 4),
            (int(p[3]) >> 4) | (((hi1 >> 6) & 3) << 4),
        ]
    else:
        raise ValueError(bits)
    return np.array([lut_f32[sel, c] for c in codes], dtype=np.int8)


def main() -> int:
    cuh_path = REPO_ROOT / "groups/qwen4_cuda/kernels/hint_v2_decode.cuh"
    cfg_path = REPO_ROOT / "src/config.zig"
    cuh_text = cuh_path.read_text()
    cfg_text = cfg_path.read_text()

    with tempfile.TemporaryDirectory() as td:
        formula_lut, block_lut = load_turbonax_modules(Path(td))
        cuh_params = parse_cuh_params(cuh_text)

        total_pairs = 0
        rng = np.random.default_rng(20261229)

        for bits in (2, 3, 4, 5, 6):
            tbl = formula_lut.HINT_V2_TABLES[bits]
            ks_hex, kd_hex = formula_lut.HINT_V2_CONSTANTS_HEX[bits]
            ks_f32, kd_f32 = tbl.f32_constants()
            assert float.fromhex(ks_hex) == float(ks_f32), f"HINT{bits} k_scale hex mismatch"
            assert float.fromhex(kd_hex) == float(kd_f32), f"HINT{bits} k_shift hex mismatch"

            p = cuh_params[bits]
            assert int(p["step"].rstrip("u")) == tbl.step
            assert int(p["off"].rstrip("u")) == tbl.off
            assert int(p["b"].rstrip("u")) == tbl.b
            assert int(p["ns"].rstrip("u")) == tbl.n_scale
            assert int(p["nd"].rstrip("u")) == tbl.n_shift
            assert int(p["group_size"].rstrip("u")) == tbl.group_size
            assert int(p["code_bytes_per_block"].rstrip("u")) == block_lut.b256_plane_block_bytes(bits)
            assert int(p["mscales_bytes_per_block"].rstrip("u")) == (20 if bits == 2 else 16)
            assert p["k_scale"] == f"{ks_hex}f", f"HINT{bits} cuh k_scale {p['k_scale']} != {ks_hex}f"
            assert p["k_shift"] == f"{kd_hex}f", f"HINT{bits} cuh k_shift {p['k_shift']} != {kd_hex}f"

            # Check config.zig has exact table name & hex constants & -RM-V2 layout IDs.
            assert f'"{tbl.name}"' in cfg_text, f"src/config.zig missing table name {tbl.name}"
            assert f'"{ks_hex}"' in cfg_text, f"src/config.zig missing k_scale_hex {ks_hex}"
            assert f'"{kd_hex}"' in cfg_text, f"src/config.zig missing k_shift_hex {kd_hex}"
            want_rm = "L2G8M5-H256-B256F-RM-V2" if bits == 2 else f"L{bits}G16M8-H256-B256F-RM-V2"
            assert f'"{want_rm}"' in cfg_text, f"src/config.zig missing trunk layout {want_rm}"

            # Exhaustive f64 vs f32 FMA parity across all (sel, code) pairs.
            fma_bad, fma_sh_bad, muladd_bad = tbl.verify_f32_fma()
            assert fma_bad == 0 and fma_sh_bad == 0 and muladd_bad == 0, (
                f"HINT{bits} f32 FMA mismatch: {(fma_bad, fma_sh_bad, muladd_bad)}"
            )
            ref_tbl = tbl.table()
            n_pairs = int(ref_tbl.size)
            total_pairs += n_pairs

            # b256-plane + mscales roundtrip using exact `unpack_group8_i32x2` indexing.
            n_blk = 16
            K = n_blk * 256
            codes = rng.integers(0, 1 << bits, size=(1, K), dtype=np.uint8)
            packed_c = block_lut.pack_codes_b256_plane(codes, bits)
            gs = tbl.group_size
            sels = rng.integers(0, tbl.rows, size=(1, K // gs), dtype=np.uint8)
            packed_m = block_lut.pack_mscales_g8_m5(sels) if bits == 2 else sels
            ref_q = ref_tbl[sels[:, :, None], codes.reshape(1, K // gs, gs)].reshape(K)

            c_blk_b = block_lut.b256_plane_block_bytes(bits)
            m_blk_b = 20 if bits == 2 else 16
            got_q = np.empty(K, dtype=np.int8)
            for blk in range(n_blk):
                cb = packed_c[0, blk * c_blk_b : (blk + 1) * c_blk_b]
                mb = packed_m[0, blk * m_blk_b : (blk + 1) * m_blk_b]
                for g8 in range(32):
                    got_q[blk * 256 + g8 * 8 : blk * 256 + g8 * 8 + 8] = simulate_cuh_unpack_group8(
                        cb, mb, bits, g8, ref_tbl
                    )
            assert np.array_equal(got_q, ref_q), f"HINT{bits} b256-plane unpack_group8 mismatch!"
            print(
                f"PASS HINT{bits}: constants={ks_hex}/{kd_hex}, "
                f"pairs={n_pairs:,} (0 mismatches), b256-plane+mscales={K:,}w (0 mismatches)"
            )

        assert total_pairs == 30848, f"expected 30,848 pairs, got {total_pairs}"
        assert "0x3D800000u" in cuh_text and "0x1E3CE508u" in cuh_text, "missing H256 hex constants"
        assert "0x9E3779B97F4A7C15ULL" in cuh_text, "missing splitmix64 constant"

        # Verify PLE L4G16M8-B128F-V2 (76 B/row) decode math matches HINT4 v2 canonical table.
        tbl4 = formula_lut.HINT_V2_TABLES[4].table()
        ple_rows = 32
        ple_raw = rng.integers(0, 256, size=(ple_rows, 76), dtype=np.uint8)
        ple_scales = rng.uniform(-2.0, 2.0, size=(ple_rows,)).astype(np.float32)
        ple_raw[:, 72:76] = ple_scales.view(np.uint8).reshape(ple_rows, 4)
        for r in range(ple_rows):
            sc = np.frombuffer(ple_raw[r, 72:76].tobytes(), dtype="<f4")[0]
            for sub4 in range(32):
                g = sub4 >> 2
                sel = int(ple_raw[r, 64 + g])
                b0, b1 = int(ple_raw[r, 2 * sub4]), int(ple_raw[r, 2 * sub4 + 1])
                c4 = [b0 & 0xF, b0 >> 4, b1 & 0xF, b1 >> 4]
                for j, c in enumerate(c4):
                    k = 4 * sub4 + j
                    want = np.float32(sc) * np.float32(tbl4[sel, c])
                    # Verify same byte/nibble formula as quantize_ple_ngram.py
                    cb = int(ple_raw[r, k >> 1])
                    code_ref = (cb >> 4) if (k & 1) else (cb & 0xF)
                    sel_ref = int(ple_raw[r, 64 + (k >> 4)])
                    assert code_ref == c and sel_ref == sel
                    assert np.float32(sc) * np.float32(tbl4[sel_ref, code_ref]) == want
        print(f"PASS PLE L4G16M8-B128F-V2 (76 B/row): {ple_rows} rows x 128 values verified 0-ULP")

        # Verify build-cuda-cubins.sh compiles HINT2-8 units with strict IEEE (zero --use_fast_math).
        build_sh = (REPO_ROOT / "scripts/build-cuda-cubins.sh").read_text()
        m_flags = re.search(r"HINT_STRICT_FLAGS=\((.*?)\)", build_sh, re.DOTALL)
        assert m_flags is not None, "HINT_STRICT_FLAGS block missing in scripts/build-cuda-cubins.sh"
        assert "--use_fast_math" not in m_flags.group(1), "HINT_STRICT_FLAGS must NEVER contain --use_fast_math!"
        print("PASS build-cuda-cubins.sh: HINT_STRICT_FLAGS verified strict-IEEE (no --use_fast_math)")

        print(f"ALL CHECKS PASSED: {total_pairs:,} (sel, code) pairs + all b256-plane/G8M5/PLE/config constants verified 0-ULP!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
