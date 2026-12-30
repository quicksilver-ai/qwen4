// SPDX-License-Identifier: Apache-2.0
//! Single-owner RDNA HINT2–HINT8 regime & tile selector (`selectHintRegime`, `selectDenseWmma`,
//! `selectMoeWmma`) & scratch plan policy.
//!
//! Thresholds come directly from live `qs-rdna-hint-verify --bench --max-m 2048` hardware sweeps
//! on both Strix Halo (`gfx1151`) and R9700 (`gfx1201`), with every boundary pinned by unit tests.

const std = @import("std");
const rdna_plan = @import("plan.zig");

pub const HintOpKind = enum {
    dense,
    moe,
};

pub const HintMoeOp = enum {
    gate_up,
    down,
};

pub const HintRegime = enum {
    gemv_q8,
    wmma_inline_i8,
};

pub const HintDenseWmmaVariant = enum {
    tile_64x64, // *_i8              (bm=64,  bn=64,  tg_x=128)
    tile_128x128, // *_i8_t128       (bm=128, bn=128, tg_x=512)
    tile_128x64_k256, // *_b4_i8_m128_k256 (bm=128, bn=64, tg_x=256)
};

pub const HintDenseWmmaSpec = struct {
    variant: HintDenseWmmaVariant,
    kernel_name: [:0]const u8,
    bm: u32,
    bn: u32,
    tg_x: u32,
};

pub const HintMoeWmmaVariant = enum {
    tile_16_k256, // *_i8_k256         (bm=16, bn=64,  tg_x=128)
    tile_32_k256, // *_i8_t32_k256     (bm=32, bn=64,  tg_x=128)
    tile_64_n128_k128, // *_i8_t64_n128_k128 (bm=64, bn=128, tg_x=256)
};

pub const HintMoeWmmaSpec = struct {
    variant: HintMoeWmmaVariant,
    gu_kernel_name: [:0]const u8,
    dn_kernel_name: [:0]const u8,
    bm: u32,
    bn: u32,
    tg_x: u32,
};

/// Single-owner regime decision driving BOTH runtime dispatch and scratch sizing (`BufferPlan`).
/// Invariants:
///   - `M <= 8` ALWAYS uses `.gemv_q8` (guaranteeing 0-ULP `M=1 == M=2..8` verify row invariance;
///     every served GEMV row count `1..8` is 0-ULP value-tested in `qs-rdna-hint-verify`).
///   - `M >= 9` ALWAYS uses `.wmma_inline_i8` on both chips for all widths.
///   - `0 B` unpacked-weight scratch across all inline-LDS WMMA regimes (critical for R9700 32 GiB).
pub fn selectHintRegime(chip: rdna_plan.TargetChip, kind: HintOpKind, width: u8, m: u32) HintRegime {
    _ = chip;
    _ = kind;
    _ = width;
    if (m <= 8) return .gemv_q8;
    return .wmma_inline_i8;
}

/// Single-owner dense inline INT8 WMMA tile selector (`kernel_name`, `bm`, `bn`, `tg_x`).
/// Driven by live clock-warmed hardware sweeps (`bench_gfx1151_r3.log` & `bench_gfx1201_r3.log`):
///   - `gfx1151`:
///       * `width == 4`: `_b4_i8_m128_k256` (128x64, tg=256) for `M <= 128`, `_i8_t128` for `M > 128`
///       * `width == 5, 6`: `_i8_t128` (128x128, tg=512) across all `M >= 9`
///       * `width == 8`: `_i8_t128` for `M <= 256`, `_i8` (64x64, tg=128) for `M > 256`
///   - `gfx1201`:
///       * `width == 4, 5, 6, 8`: `_i8` (64x64, tg=128) for `M <= 64`, `_i8_t128` (128x128, tg=512) for `M > 64`
pub fn selectDenseWmma(chip: rdna_plan.TargetChip, width: u8, m: u32) error{UnsupportedHintWidth}!HintDenseWmmaSpec {
    const variant: HintDenseWmmaVariant = switch (chip) {
        .gfx1151 => switch (width) {
            4 => if (m <= 128) .tile_128x64_k256 else .tile_128x128,
            5, 6, 8 => .tile_128x128,
            else => return error.UnsupportedHintWidth,
        },
        .gfx1201 => switch (width) {
            4, 5, 6, 8 => if (m <= 64) .tile_64x64 else .tile_128x128,
            else => return error.UnsupportedHintWidth,
        },
    };
    return denseWmmaSpecForVariant(width, variant);
}

pub fn denseWmmaSpecForVariant(width: u8, variant: HintDenseWmmaVariant) error{UnsupportedHintWidth}!HintDenseWmmaSpec {
    return switch (variant) {
        .tile_64x64 => .{
            .variant = .tile_64x64,
            .kernel_name = try denseWmma64KernelName(width),
            .bm = 64,
            .bn = 64,
            .tg_x = 128,
        },
        .tile_128x128 => .{
            .variant = .tile_128x128,
            .kernel_name = try denseWmma128KernelName(width),
            .bm = 128,
            .bn = 128,
            .tg_x = 512,
        },
        .tile_128x64_k256 => if (width == 4) .{
            .variant = .tile_128x64_k256,
            .kernel_name = "qs_rdna_hint_gemm_wmma_b4_i8_m128_k256",
            .bm = 128,
            .bn = 64,
            .tg_x = 256,
        } else error.UnsupportedHintWidth,
    };
}

/// Single-owner grouped MoE inline INT8 WMMA tile selector parameterized by `(chip, op, width, n_slots, n_experts)`.
/// Every border comes directly from `bench_gfx1151_r3.log` and `bench_gfx1201_r3.log` (`8..64 rows/expert`
/// across all 6 widths `HINT2,3,4,5,6,8` and both `gate_up [256,1024,2048]` and `down [256,2048,512]`):
///   - `gfx1151 gate_up`:
///       * `HINT2,3,5`: `<= 16*E` -> `k256`, `> 16*E` -> `t64_n128_k128`
///       * `HINT4,6`:   `<= 16*E` -> `k256`, `<= 32*E` -> `t32_k256`, `> 32*E` -> `t64_n128_k128`
///       * `HINT8`:     `<= 32*E` -> `t32_k256`, `> 32*E` -> `t64_n128_k128`
///   - `gfx1151 down`:
///       * `HINT2,3,5,6`: `<= 16*E` -> `k256`, `> 16*E` -> `t64_n128_k128`
///       * `HINT4`:       `<= 8*E`  -> `k256`, `> 8*E`  -> `t64_n128_k128`
///       * `HINT8`:       `<= 16*E` -> `k256`, `<= 32*E` -> `t32_k256`, `> 32*E` -> `t64_n128_k128`
///   - `gfx1201 gate_up`:
///       * `HINT2`:     `<= 4*E`  -> `k256`, `> 4*E`  -> `t64_n128_k128`
///       * `HINT3,5,6`: `<= 16*E` -> `k256`, `> 16*E` -> `t64_n128_k128`
///       * `HINT4,8`:   `<= 16*E` -> `k256`, `<= 32*E` -> `t32_k256`, `> 32*E` -> `t64_n128_k128`
///   - `gfx1201 down`:
///       * `HINT2,3`:   `<= 1*E`  -> `k256`, `> 1*E`  -> `t64_n128_k128`
///       * `HINT4`:     all -> `t64_n128_k128` (wins at M=16..2048, 0.5..64 rows/exp)
///       * `HINT5`:     `<= 4*E`  -> `k256`, `> 4*E`  -> `t64_n128_k128`
///       * `HINT6`:     `<= 16*E` -> `k256`, `> 16*E` -> `t64_n128_k128`
///       * `HINT8`:     `<= 8*E`  -> `k256`, `> 8*E`  -> `t64_n128_k128`
pub fn selectMoeWmma(
    chip: rdna_plan.TargetChip,
    op: HintMoeOp,
    width: u8,
    n_slots: u32,
    n_experts: u32,
) error{UnsupportedHintWidth}!HintMoeWmmaSpec {
    const variant: HintMoeWmmaVariant = switch (chip) {
        .gfx1151 => switch (op) {
            .gate_up => switch (width) {
                2, 3, 5 => if (n_slots > 16 * n_experts) .tile_64_n128_k128 else .tile_16_k256,
                4, 6 => if (n_slots > 32 * n_experts)
                    .tile_64_n128_k128
                else if (n_slots > 16 * n_experts)
                    .tile_32_k256
                else
                    .tile_16_k256,
                8 => if (n_slots > 32 * n_experts) .tile_64_n128_k128 else .tile_32_k256,
                else => return error.UnsupportedHintWidth,
            },
            .down => switch (width) {
                2, 3, 5, 6 => if (n_slots > 16 * n_experts) .tile_64_n128_k128 else .tile_16_k256,
                4 => if (n_slots > 8 * n_experts) .tile_64_n128_k128 else .tile_16_k256,
                8 => if (n_slots > 32 * n_experts)
                    .tile_64_n128_k128
                else if (n_slots > 16 * n_experts)
                    .tile_32_k256
                else
                    .tile_16_k256,
                else => return error.UnsupportedHintWidth,
            },
        },
        .gfx1201 => switch (op) {
            .gate_up => switch (width) {
                2 => if (n_slots > 4 * n_experts) .tile_64_n128_k128 else .tile_16_k256,
                3, 5, 6 => if (n_slots > 16 * n_experts) .tile_64_n128_k128 else .tile_16_k256,
                4, 8 => if (n_slots > 32 * n_experts)
                    .tile_64_n128_k128
                else if (n_slots > 16 * n_experts)
                    .tile_32_k256
                else
                    .tile_16_k256,
                else => return error.UnsupportedHintWidth,
            },
            .down => switch (width) {
                2, 3 => if (n_slots > n_experts) .tile_64_n128_k128 else .tile_16_k256,
                4 => .tile_64_n128_k128,
                5 => if (n_slots > 4 * n_experts) .tile_64_n128_k128 else .tile_16_k256,
                6 => if (n_slots > 16 * n_experts) .tile_64_n128_k128 else .tile_16_k256,
                8 => if (n_slots > 8 * n_experts) .tile_64_n128_k128 else .tile_16_k256,
                else => return error.UnsupportedHintWidth,
            },
        },
    };
    return moeWmmaSpecForVariant(width, variant);
}

pub fn moeWmmaSpecForVariant(width: u8, variant: HintMoeWmmaVariant) error{UnsupportedHintWidth}!HintMoeWmmaSpec {
    return switch (variant) {
        .tile_16_k256 => .{
            .variant = .tile_16_k256,
            .gu_kernel_name = try moeWmmaGu16KernelName(width),
            .dn_kernel_name = try moeWmmaDn16KernelName(width),
            .bm = 16,
            .bn = 64,
            .tg_x = 128,
        },
        .tile_32_k256 => .{
            .variant = .tile_32_k256,
            .gu_kernel_name = try moeWmmaGu32KernelName(width),
            .dn_kernel_name = try moeWmmaDn32KernelName(width),
            .bm = 32,
            .bn = 64,
            .tg_x = 128,
        },
        .tile_64_n128_k128 => .{
            .variant = .tile_64_n128_k128,
            .gu_kernel_name = try moeWmmaGu64N128KernelName(width),
            .dn_kernel_name = try moeWmmaDn64N128KernelName(width),
            .bm = 64,
            .bn = 128,
            .tg_x = 256,
        },
    };
}

pub const HINT_PREFILL_CHUNKS_GFX1151 = [_]u32{ 512, 2048, 4096, 8192 };
pub const HINT_PREFILL_CHUNKS_GFX1201 = [_]u32{ 512, 2048 };

pub fn hintPrefillChunksForChip(chip: rdna_plan.TargetChip) []const u32 {
    return switch (chip) {
        .gfx1151 => &HINT_PREFILL_CHUNKS_GFX1151,
        .gfx1201 => &HINT_PREFILL_CHUNKS_GFX1201,
    };
}

/// Exact max prefill chunk for HINT2–8:
///   - `gfx1151` (Strix Halo, unified DRAM): `8192` (via `pf_moe_group` + `qs_rdna_hint_moe_tiles`,
///     ~256 MoE tokens/expert to halve BM=64 tile-padding waste and match GGUF `#331`'s chunk=8192)
///   - `gfx1201` (R9700, 32 GiB VRAM): `2048` (via `qs_rdna_hint_moe_group_any` + `t64_n128_k128`,
///     ~1.0 GiB scratch so E4 & E5 fit cleanly while quadrupling MoE tokens/expert to ~64)
pub fn maxHintPrefillChunk(chip: rdna_plan.TargetChip) u32 {
    return switch (chip) {
        .gfx1151 => 8192,
        .gfx1201 => 2048,
    };
}

pub fn denseGemvQ8M1KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_gemv_q8_b4_m1",
        5 => "qs_rdna_hint_gemv_q8_b5_m1",
        6 => "qs_rdna_hint_gemv_q8_b6_m1",
        8 => "qs_rdna_hint_gemv_q8_b8_m1",
        else => error.UnsupportedHintWidth,
    };
}

pub fn denseGemvQ8KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_gemv_q8_b4_f32",
        5 => "qs_rdna_hint_gemv_q8_b5_f32",
        6 => "qs_rdna_hint_gemv_q8_b6_f32",
        8 => "qs_rdna_hint_gemv_q8_b8_f32",
        else => error.UnsupportedHintWidth,
    };
}

pub fn denseGemvQ8K64KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_gemv_q8_b4_k64",
        5 => "qs_rdna_hint_gemv_q8_b5_k64",
        6 => "qs_rdna_hint_gemv_q8_b6_k64",
        8 => "qs_rdna_hint_gemv_q8_b8_k64",
        else => error.UnsupportedHintWidth,
    };
}

pub fn denseWmmaN256K128KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_gemm_wmma_b4_i8_n256_k128",
        5 => "qs_rdna_hint_gemm_wmma_b5_i8_n256_k128",
        6 => "qs_rdna_hint_gemm_wmma_b6_i8_n256_k128",
        8 => "qs_rdna_hint_gemm_wmma_b8_i8_n256_k128",
        else => error.UnsupportedHintWidth,
    };
}

pub fn hcUpMixRnWmmaKernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_hc_up_mix_rn_b4_i8",
        5 => "qs_rdna_hint_hc_up_mix_rn_b5_i8",
        6 => "qs_rdna_hint_hc_up_mix_rn_b6_i8",
        8 => "qs_rdna_hint_hc_up_mix_rn_b8_i8",
        else => error.UnsupportedHintWidth,
    };
}

pub fn denseGemvQ8R4KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_gemv_q8_b4_r4",
        5 => "qs_rdna_hint_gemv_q8_b5_r4",
        6 => "qs_rdna_hint_gemv_q8_b6_r4",
        8 => "qs_rdna_hint_gemv_q8_b8_r4",
        else => error.UnsupportedHintWidth,
    };
}

pub fn hcUpMixQ8M1KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_hc_up_mix_q8_b4_m1",
        5 => "qs_rdna_hint_hc_up_mix_q8_b5_m1",
        6 => "qs_rdna_hint_hc_up_mix_q8_b6_m1",
        8 => "qs_rdna_hint_hc_up_mix_q8_b8_m1",
        else => error.UnsupportedHintWidth,
    };
}

pub fn hcUpMixQ8M4KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_hc_up_mix_q8_b4_m4",
        5 => "qs_rdna_hint_hc_up_mix_q8_b5_m4",
        6 => "qs_rdna_hint_hc_up_mix_q8_b6_m4",
        8 => "qs_rdna_hint_hc_up_mix_q8_b8_m4",
        else => error.UnsupportedHintWidth,
    };
}

pub fn hcUpMixQ8KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_hc_up_mix_q8_b4_f32",
        5 => "qs_rdna_hint_hc_up_mix_q8_b5_f32",
        6 => "qs_rdna_hint_hc_up_mix_q8_b6_f32",
        8 => "qs_rdna_hint_hc_up_mix_q8_b8_f32",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeDecGuQ8K64KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_gu_q8_b2_k64",
        3 => "qs_rdna_hint_moe_gu_q8_b3_k64",
        4 => "qs_rdna_hint_moe_gu_q8_b4_k64",
        5 => "qs_rdna_hint_moe_gu_q8_b5_k64",
        6 => "qs_rdna_hint_moe_gu_q8_b6_k64",
        8 => "qs_rdna_hint_moe_gu_q8_b8_k64",
        else => error.UnsupportedHintWidth,
    };
}

pub fn lmheadArgmaxKernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_lmhead_argmax_b4",
        5 => "qs_rdna_hint_lmhead_argmax_b5",
        6 => "qs_rdna_hint_lmhead_argmax_b6",
        8 => "qs_rdna_hint_lmhead_argmax_b8",
        else => error.UnsupportedHintWidth,
    };
}

pub fn packLmhS4KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_pack_lmh_s4_b4",
        5 => "qs_rdna_hint_pack_lmh_s4_b5",
        6 => "qs_rdna_hint_pack_lmh_s4_b6",
        8 => "qs_rdna_hint_pack_lmh_s4",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeDecGuDedupQ8R4KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_gu_dedup_q8_b2_r4",
        3 => "qs_rdna_hint_moe_gu_dedup_q8_b3_r4",
        4 => "qs_rdna_hint_moe_gu_dedup_q8_b4_r4",
        5 => "qs_rdna_hint_moe_gu_dedup_q8_b5_r4",
        6 => "qs_rdna_hint_moe_gu_dedup_q8_b6_r4",
        8 => "qs_rdna_hint_moe_gu_dedup_q8_b8_r4",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeDecGuDedupQ8K32KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_gu_dedup_q8_b2_k32",
        3 => "qs_rdna_hint_moe_gu_dedup_q8_b3_k32",
        4 => "qs_rdna_hint_moe_gu_dedup_q8_b4_k32",
        5 => "qs_rdna_hint_moe_gu_dedup_q8_b5_k32",
        6 => "qs_rdna_hint_moe_gu_dedup_q8_b6_k32",
        8 => "qs_rdna_hint_moe_gu_dedup_q8_b8_k32",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeDecDnQ8W1KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_dn_q8_b2_w1",
        3 => "qs_rdna_hint_moe_dn_q8_b3_w1",
        4 => "qs_rdna_hint_moe_dn_q8_b4_w1",
        5 => "qs_rdna_hint_moe_dn_q8_b5_w1",
        6 => "qs_rdna_hint_moe_dn_q8_b6_w1",
        8 => "qs_rdna_hint_moe_dn_q8_b8_w1",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeDecDnDedupQ8K32KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_dn_dedup_q8_b2_k32",
        3 => "qs_rdna_hint_moe_dn_dedup_q8_b3_k32",
        4 => "qs_rdna_hint_moe_dn_dedup_q8_b4_k32",
        5 => "qs_rdna_hint_moe_dn_dedup_q8_b5_k32",
        6 => "qs_rdna_hint_moe_dn_dedup_q8_b6_k32",
        8 => "qs_rdna_hint_moe_dn_dedup_q8_b8_k32",
        else => error.UnsupportedHintWidth,
    };
}

pub fn hcUpMixWmmaKernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_hc_up_mix_b4_i8",
        5 => "qs_rdna_hint_hc_up_mix_b5_i8",
        6 => "qs_rdna_hint_hc_up_mix_b6_i8",
        8 => "qs_rdna_hint_hc_up_mix_b8_i8",
        else => error.UnsupportedHintWidth,
    };
}

pub fn denseWmma64KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_gemm_wmma_b4_i8",
        5 => "qs_rdna_hint_gemm_wmma_b5_i8",
        6 => "qs_rdna_hint_gemm_wmma_b6_i8",
        8 => "qs_rdna_hint_gemm_wmma_b8_i8",
        else => error.UnsupportedHintWidth,
    };
}

pub fn denseWmma128KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        4 => "qs_rdna_hint_gemm_wmma_b4_i8_t128",
        5 => "qs_rdna_hint_gemm_wmma_b5_i8_t128",
        6 => "qs_rdna_hint_gemm_wmma_b6_i8_t128",
        8 => "qs_rdna_hint_gemm_wmma_b8_i8_t128",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeWmmaGu16KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_gu_wmma_b2_i8_k256",
        3 => "qs_rdna_hint_moe_gu_wmma_b3_i8_k256",
        4 => "qs_rdna_hint_moe_gu_wmma_b4_i8_k256",
        5 => "qs_rdna_hint_moe_gu_wmma_b5_i8_k256",
        6 => "qs_rdna_hint_moe_gu_wmma_b6_i8_k256",
        8 => "qs_rdna_hint_moe_gu_wmma_b8_i8_k256",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeWmmaDn16KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_dn_wmma_b2_i8_k256",
        3 => "qs_rdna_hint_moe_dn_wmma_b3_i8_k256",
        4 => "qs_rdna_hint_moe_dn_wmma_b4_i8_k256",
        5 => "qs_rdna_hint_moe_dn_wmma_b5_i8_k256",
        6 => "qs_rdna_hint_moe_dn_wmma_b6_i8_k256",
        8 => "qs_rdna_hint_moe_dn_wmma_b8_i8_k256",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeWmmaGu32KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_gu_wmma_b2_i8_t32_k256",
        3 => "qs_rdna_hint_moe_gu_wmma_b3_i8_t32_k256",
        4 => "qs_rdna_hint_moe_gu_wmma_b4_i8_t32_k256",
        5 => "qs_rdna_hint_moe_gu_wmma_b5_i8_t32_k256",
        6 => "qs_rdna_hint_moe_gu_wmma_b6_i8_t32_k256",
        8 => "qs_rdna_hint_moe_gu_wmma_b8_i8_t32_k256",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeWmmaDn32KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_dn_wmma_b2_i8_t32_k256",
        3 => "qs_rdna_hint_moe_dn_wmma_b3_i8_t32_k256",
        4 => "qs_rdna_hint_moe_dn_wmma_b4_i8_t32_k256",
        5 => "qs_rdna_hint_moe_dn_wmma_b5_i8_t32_k256",
        6 => "qs_rdna_hint_moe_dn_wmma_b6_i8_t32_k256",
        8 => "qs_rdna_hint_moe_dn_wmma_b8_i8_t32_k256",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeWmmaGu64N128KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_gu_wmma_b2_i8_t64_n128_k128",
        3 => "qs_rdna_hint_moe_gu_wmma_b3_i8_t64_n128_k128",
        4 => "qs_rdna_hint_moe_gu_wmma_b4_i8_t64_n128_k128",
        5 => "qs_rdna_hint_moe_gu_wmma_b5_i8_t64_n128_k128",
        6 => "qs_rdna_hint_moe_gu_wmma_b6_i8_t64_n128_k128",
        8 => "qs_rdna_hint_moe_gu_wmma_b8_i8_t64_n128_k128",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeWmmaDn64N128KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_dn_wmma_b2_i8_t64_n128_k128",
        3 => "qs_rdna_hint_moe_dn_wmma_b3_i8_t64_n128_k128",
        4 => "qs_rdna_hint_moe_dn_wmma_b4_i8_t64_n128_k128",
        5 => "qs_rdna_hint_moe_dn_wmma_b5_i8_t64_n128_k128",
        6 => "qs_rdna_hint_moe_dn_wmma_b6_i8_t64_n128_k128",
        8 => "qs_rdna_hint_moe_dn_wmma_b8_i8_t64_n128_k128",
        else => error.UnsupportedHintWidth,
    };
}

pub fn moeWmmaDn64N128Y16KernelName(width: u8) error{UnsupportedHintWidth}![:0]const u8 {
    return switch (width) {
        2 => "qs_rdna_hint_moe_dn_wmma_b2_y16_t64_n128_k128",
        3 => "qs_rdna_hint_moe_dn_wmma_b3_y16_t64_n128_k128",
        4 => "qs_rdna_hint_moe_dn_wmma_b4_y16_t64_n128_k128",
        5 => "qs_rdna_hint_moe_dn_wmma_b5_y16_t64_n128_k128",
        6 => "qs_rdna_hint_moe_dn_wmma_b6_y16_t64_n128_k128",
        8 => "qs_rdna_hint_moe_dn_wmma_b8_y16_t64_n128_k128",
        else => error.UnsupportedHintWidth,
    };
}

test "hint_policy: single-owner regime, dense tile, MoE border & fail-closed widths" {
    const t = std.testing;
    // 1. Regime borders (M <= 8 ALWAYS gemv_q8 for 0-ULP verify row invariance; M >= 9 ALWAYS wmma_inline_i8).
    for ([_]rdna_plan.TargetChip{ .gfx1151, .gfx1201 }) |chip| {
        for ([_]HintOpKind{ .dense, .moe }) |kind| {
            for ([_]u8{ 2, 3, 4, 5, 6, 8 }) |w| {
                for ([_]u32{ 1, 2, 4, 8 }) |m| {
                    try t.expectEqual(HintRegime.gemv_q8, selectHintRegime(chip, kind, w, m));
                }
                try t.expectEqual(HintRegime.wmma_inline_i8, selectHintRegime(chip, kind, w, 9));
            }
        }
    }

    // 2. Halo (gfx1151) dense tile borders:
    //   HINT4 -> _b4_i8_m128_k256 (128x64, tg=256) for M<=128, _i8_t128 for M>128
    const h4 = try selectDenseWmma(.gfx1151, 4, 128);
    try t.expectEqual(HintDenseWmmaVariant.tile_128x64_k256, h4.variant);
    try t.expectEqual(@as(u32, 128), h4.bm);
    try t.expectEqual(@as(u32, 64), h4.bn);
    try t.expectEqual(@as(u32, 256), h4.tg_x);
    try t.expectEqual(HintDenseWmmaVariant.tile_128x128, (try selectDenseWmma(.gfx1151, 4, 129)).variant);
    try t.expectEqual(HintDenseWmmaVariant.tile_128x128, (try selectDenseWmma(.gfx1151, 4, 256)).variant);
    //   HINT5/6/8 -> _i8_t128 (17.4 KiB LDS + VGPR prefetch) across all M >= 9
    for ([_]u8{ 5, 6, 8 }) |w| {
        try t.expectEqual(HintDenseWmmaVariant.tile_128x128, (try selectDenseWmma(.gfx1151, w, 9)).variant);
        try t.expectEqual(HintDenseWmmaVariant.tile_128x128, (try selectDenseWmma(.gfx1151, w, 2048)).variant);
    }

    // 3. R9700 (gfx1201) dense tile borders: ALL widths HINT4,5,6,8 use 64x64 for M<=64, 128x128 for M>64.
    for ([_]u8{ 4, 5, 6, 8 }) |w| {
        try t.expectEqual(HintDenseWmmaVariant.tile_64x64, (try selectDenseWmma(.gfx1201, w, 9)).variant);
        try t.expectEqual(HintDenseWmmaVariant.tile_64x64, (try selectDenseWmma(.gfx1201, w, 64)).variant);
        try t.expectEqual(HintDenseWmmaVariant.tile_128x128, (try selectDenseWmma(.gfx1201, w, 65)).variant);
        try t.expectEqual(HintDenseWmmaVariant.tile_128x128, (try selectDenseWmma(.gfx1201, w, 1024)).variant);
    }

    // 4. MoE borders pinned per (chip, op, width) against bench_gfx1151_r3.log & bench_gfx1201_r3.log (E=256).
    const E: u32 = 256;
    // gfx1151 gate_up
    for ([_]u8{ 2, 3, 5 }) |w| {
        try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1151, .gate_up, w, 16 * E, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1151, .gate_up, w, 16 * E + 1, E)).variant);
    }
    for ([_]u8{ 4, 6 }) |w| {
        try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1151, .gate_up, w, 16 * E, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_32_k256, (try selectMoeWmma(.gfx1151, .gate_up, w, 16 * E + 1, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_32_k256, (try selectMoeWmma(.gfx1151, .gate_up, w, 32 * E, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1151, .gate_up, w, 32 * E + 1, E)).variant);
    }
    try t.expectEqual(HintMoeWmmaVariant.tile_32_k256, (try selectMoeWmma(.gfx1151, .gate_up, 8, 8 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_32_k256, (try selectMoeWmma(.gfx1151, .gate_up, 8, 32 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1151, .gate_up, 8, 32 * E + 1, E)).variant);

    // gfx1151 down
    for ([_]u8{ 2, 3, 5, 6 }) |w| {
        try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1151, .down, w, 16 * E, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1151, .down, w, 16 * E + 1, E)).variant);
    }
    try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1151, .down, 4, 8 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1151, .down, 4, 8 * E + 1, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1151, .down, 8, 16 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_32_k256, (try selectMoeWmma(.gfx1151, .down, 8, 16 * E + 1, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_32_k256, (try selectMoeWmma(.gfx1151, .down, 8, 32 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1151, .down, 8, 32 * E + 1, E)).variant);

    // gfx1201 gate_up
    try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1201, .gate_up, 2, 4 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1201, .gate_up, 2, 4 * E + 1, E)).variant);
    for ([_]u8{ 3, 5, 6 }) |w| {
        try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1201, .gate_up, w, 16 * E, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1201, .gate_up, w, 16 * E + 1, E)).variant);
    }
    for ([_]u8{ 4, 8 }) |w| {
        try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1201, .gate_up, w, 16 * E, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_32_k256, (try selectMoeWmma(.gfx1201, .gate_up, w, 16 * E + 1, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_32_k256, (try selectMoeWmma(.gfx1201, .gate_up, w, 32 * E, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1201, .gate_up, w, 32 * E + 1, E)).variant);
    }

    // gfx1201 down
    for ([_]u8{ 2, 3 }) |w| {
        try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1201, .down, w, E, E)).variant);
        try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1201, .down, w, E + 1, E)).variant);
    }
    try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1201, .down, 4, 128, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1201, .down, 4, 64 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1201, .down, 5, 4 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1201, .down, 5, 4 * E + 1, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1201, .down, 6, 16 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1201, .down, 6, 16 * E + 1, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_16_k256, (try selectMoeWmma(.gfx1201, .down, 8, 8 * E, E)).variant);
    try t.expectEqual(HintMoeWmmaVariant.tile_64_n128_k128, (try selectMoeWmma(.gfx1201, .down, 8, 8 * E + 1, E)).variant);

    // Geometry metadata check on tile_64_n128_k128
    const s64 = try selectMoeWmma(.gfx1201, .down, 4, 32 * E, E);
    try t.expectEqual(@as(u32, 64), s64.bm);
    try t.expectEqual(@as(u32, 128), s64.bn);
    try t.expectEqual(@as(u32, 256), s64.tg_x);

    // 5. Unsupported widths fail closed.
    try t.expectError(error.UnsupportedHintWidth, denseGemvQ8KernelName(2));
    try t.expectError(error.UnsupportedHintWidth, selectDenseWmma(.gfx1151, 3, 64));
    try t.expectError(error.UnsupportedHintWidth, denseWmmaSpecForVariant(5, .tile_128x64_k256));
    try t.expectError(error.UnsupportedHintWidth, moeDecGuQ8K64KernelName(7));
    try t.expectError(error.UnsupportedHintWidth, selectMoeWmma(.gfx1201, .gate_up, 1, 512, 256));
    try t.expectError(error.UnsupportedHintWidth, selectMoeWmma(.gfx1151, .down, 7, 512, 256));
}
