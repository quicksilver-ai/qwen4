// SPDX-License-Identifier: Apache-2.0
//! Native AMD RDNA Q8_0 DFlash-2 Block-Parallel Speculative Drafter (`quicksilver-ai/qwen4#9`).
//!
//! Direct ROCr HSA + AQL + AOT HSACO only (zero HIP, zero Vulkan, zero runtime JIT):
//!   - Loads standard HuggingFace `Qwen4-35B-A3B-Dflash2` (`config.json` + `model.safetensors`)
//!     strictly via `ENGINE_OPTIONS.draft_model` (`route.resolveDraftModelPath`).
//!   - Requantizes heavy 2D BF16 drafter projections to GGML `Q8_0` (`34 B / 32 elems`) at load
//!     time via Quicksilver's single-owner `quickformats.codecs.gguf_codecs.quantizeGgufQ8_0` and
//!     keeps all 1D norms & conv base kernels in F32 (~284 MiB GPU weight arena).
//!   - Absorbs target-trunk `ACT_CUR` taps from layers `[20, 24, 28, 32, 36]` (`target_layer_ids + shift`)
//!     through `fc -> hidden_norm -> 5x (k_proj, v_proj, k_norm, NeoX RoPE)` directly into each
//!     slot's 2048-entry circular K/V ring (`20 MiB / slot`).
//!   - Drafts 7 tokens in parallel (`B = 8` block `[anchor, MASK*7]`) inside ONE CommandBuffer
//!     using our verified `rdna_drafter` assembly kernels (`k_df_dyn_conv`, `k_df_gemv_q8_b8`,
//!     `k_df_causal_gqa`) + `qs_fusion_rmsnorm_q8_f32` + `qs_fusion_df_qk_norm_rope_f32` +
//!     `qs_fusion_swiglu_q8_f32` + target `output.weight` (`k_gemv_q8_b8_fast`) +
//!     `qs_fusion_gemv_bf16_f32` (`candidate_selector.hidden_projection`) + `k_qsa_samp_topk`.
//!   - The CPU then picks one candidate for each of the 7 positions with `shared/selector_chain.zig` (#447).

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const qf = @import("quickformats");

const ckpt = @import("shared/checkpoint_loader.zig");
const config_refusal = @import("shared/config_refusal.zig");
const drafter_dflash2 = @import("shared/drafter_dflash2.zig");
const gguf = @import("shared/gguf_weights.zig");
const model_weights = @import("shared/model_weights.zig");
const rdna_contracts = @import("rdna_contracts.zig");
const rdna_plan = @import("routes/rdna/plan.zig");
const route = @import("route.zig");
const selector_chain = @import("shared/selector_chain.zig");
const spec_decode = @import("shared/spec_decode.zig");

pub const DF_LAYERS: u32 = 5;
pub const DF_HIDDEN: u32 = rdna_plan.SUPPORTED_HIDDEN_SIZE;
pub const DF_TAPS: u32 = rdna_plan.DFLASH2_TAPS;
pub const DF_TAPS_DIM: u32 = DF_TAPS * DF_HIDDEN; // 10240
pub const DF_INTER: u32 = 6144;
pub const DF_Q_HEADS: u32 = rdna_plan.SUPPORTED_Q_HEADS;
pub const DF_KV_HEADS: u32 = rdna_plan.DFLASH2_KV_HEADS;
pub const DF_HEAD_DIM: u32 = rdna_plan.DFLASH2_HEAD_DIM;
pub const DF_KV_DIM: u32 = DF_KV_HEADS * DF_HEAD_DIM; // 256
pub const DF_CONV_DYN_DIM: u32 = 512; // 2 sides x 2 taps x 128 groups
pub const DF_CONV_BASE_ELEMS: u32 = 4 * DF_HIDDEN; // [2, 2, 2048]
pub const DF_WINDOW: u32 = rdna_plan.DFLASH2_WINDOW;
pub const DF_BLOCK_SIZE: u32 = rdna_plan.MAX_DECODE_BATCH;
pub const DF_DRAFT_TOKENS: u32 = rdna_plan.MAX_DFLASH2_DRAFT;
pub const DF_SPLITS: u32 = 8;
pub const DF_COMBINE_SENTINEL: u32 = 0xFFFF_FFFF;
pub const Q8_0_BLOCK_ELEMS: u32 = rdna_plan.Q8_0_BLOCK_ELEMS;
pub const Q8_0_BLOCK_BYTES: u32 = rdna_plan.Q8_0_BLOCK_BYTES;
pub const Q8_1_BLOCK_ELEMS: u32 = rdna_plan.Q8_1_BLOCK_ELEMS;
pub const Q8_1_BLOCK_BYTES: u32 = rdna_plan.Q8_1_BLOCK_BYTES;
pub const DF_MAX_PREFILL_CHUNK: u32 = rdna_plan.MAX_PREFILL_CHUNK;
pub const DF_SELECTOR_RANK: u32 = selector_chain.RANK;
const SELECTOR_PROJ_BYTES: u64 = @as(u64, DF_SELECTOR_RANK) * DF_HIDDEN * @sizeOf(u16);

/// What the CPU reads after each draft: the best tokens of each row, then the selector's projection of each row. The GPU writes it to
/// host memory, because the CPU reads the memory of a separate card at only a few MB/s.
pub const HOST_TOPK_OFF: u64 = 0;
pub const HOST_HIDDEN_OFF: u64 = @as(u64, DF_BLOCK_SIZE) * rdna_contracts.SAMP_TOPK_ROW_BYTES;
pub const HOST_BYTES: u64 = HOST_HIDDEN_OFF + @as(u64, DF_BLOCK_SIZE) * DF_SELECTOR_RANK * @sizeOf(f32);

/// The bytes from `off` to the end of its part of the host buffer.
pub fn hostRegionRemaining(off: u64) u64 {
    return if (off < HOST_HIDDEN_OFF) HOST_HIDDEN_OFF - off else HOST_BYTES -| off;
}

/// Per-slot DFlash-2 offsets inside `state_arena` starting at `sl.dflash2_base_offset`:
///   - `k_ring`: `[5, 2048, 2, 128]` F32 = 10 MiB (2 MiB / layer)
///   - `v_ring`: `[5, 2048, 2, 128]` F32 = 10 MiB (2 MiB / layer)
///   - `taps_verify`: `[8, 10240]` F32 = 320 KiB
pub const SLOT_RING_LAYER_BYTES: u64 = @as(u64, DF_WINDOW) * DF_KV_DIM * @sizeOf(f32); // 2,097,152 B
pub const SLOT_K_RING_OFF: u64 = 0;
pub const SLOT_V_RING_OFF: u64 = DF_LAYERS * SLOT_RING_LAYER_BYTES; // 10,485,760 B
pub const SLOT_TAPS_VERIFY_OFF: u64 = 2 * DF_LAYERS * SLOT_RING_LAYER_BYTES; // 20,971,520 B
pub const SLOT_TAPS_VERIFY_BYTES: u64 = @as(u64, DF_BLOCK_SIZE) * DF_TAPS_DIM * @sizeOf(f32); // 327,680 B

pub const RdnaDFlash2Error = qs.Error || drafter_dflash2.DFlash2Error || gguf.ParseError || error{
    MissingDFlash2Tensor,
    InvalidDFlash2TensorShape,
    InvalidDFlash2TensorDType,
    InvalidDrafterWindowValue,
    OutOfMemory,
};

/// The AMD kernels and buffers have one value for each of these sizes.
fn checkFixedSizes(cfg: *const drafter_dflash2.DFlash2Config, refusal: *model_weights.Refusal) error{ConfigRefused}!void {
    for ([_]struct { []const u8, u32, u32 }{
        .{ "num_hidden_layers", cfg.num_hidden_layers, DF_LAYERS },
        .{ "sliding_window", cfg.sliding_window, DF_WINDOW },
        .{ "block_size", cfg.block_size, DF_BLOCK_SIZE },
        .{ "conv_kernel_size", cfg.conv_kernel_size, 2 },
        .{ "conv_group_size", cfg.conv_group_size, 16 },
    }) |c| {
        const key, const value, const fixed = c;
        if (value != fixed) return config_refusal.refuse(refusal, cfg.placeOf(key), .{ .int = value }, "{d} on this GPU", .{fixed});
    }
    if (cfg.num_target_layers != DF_TAPS) return config_refusal.refuse(refusal, cfg.placeOf("target_layer_ids"), .{ .list = cfg.num_target_layers }, "a list of {d} layers on this GPU", .{DF_TAPS});
}

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

fn q8_0MatrixBytes(m: u64, k: u64) u64 {
    return m * (k / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
}

pub const LayerWeightOffsets = struct {
    input_norm: u64, // [2048] f32
    attn_conv_base: u64, // [2, 2, 2048] f32
    attn_conv_proj: u64, // [512, 2048] q8_0
    q_proj: u64, // [2048, 2048] q8_0
    k_proj: u64, // [256, 2048] q8_0
    v_proj: u64, // [256, 2048] q8_0
    q_norm: u64, // [128] f32
    k_norm: u64, // [128] f32
    o_proj: u64, // [2048, 2048] q8_0
    post_norm: u64, // [2048] f32
    mlp_conv_base: u64, // [2, 2, 2048] f32
    mlp_conv_proj: u64, // [512, 2048] q8_0
    gate_proj: u64, // [6144, 2048] q8_0
    up_proj: u64, // [6144, 2048] q8_0
    down_proj: u64, // [2048, 6144] q8_0
};

pub const WeightLayout = struct {
    fc: u64, // [2048, 10240] q8_0
    hidden_norm: u64, // [2048] f32
    final_norm: u64, // [2048] f32
    selector_proj: u64, // [256, 2048] bf16
    layers: [DF_LAYERS]LayerWeightOffsets,
    total_bytes: u64,

    /// Exact remaining byte length inside the single drafter weight tensor containing `off`,
    /// or 0 if `off` falls outside every tensor (padding / out-of-bounds). Ensures strict
    /// per-tensor view-region isolation for `rdna_contracts.validateDispatch` (#199).
    pub fn weightRegionRemaining(self: WeightLayout, off: u64) u64 {
        const check = struct {
            fn f(o: u64, start: u64, len: u64) ?u64 {
                if (o >= start and o < start + len) return (start + len) - o;
                return null;
            }
        }.f;
        if (check(off, self.fc, q8_0MatrixBytes(DF_HIDDEN, DF_TAPS_DIM))) |r| return r;
        if (check(off, self.hidden_norm, DF_HIDDEN * @sizeOf(f32))) |r| return r;
        if (check(off, self.final_norm, DF_HIDDEN * @sizeOf(f32))) |r| return r;
        if (check(off, self.selector_proj, SELECTOR_PROJ_BYTES)) |r| return r;
        for (self.layers) |lw| {
            if (check(off, lw.input_norm, DF_HIDDEN * @sizeOf(f32))) |r| return r;
            if (check(off, lw.attn_conv_base, DF_CONV_BASE_ELEMS * @sizeOf(f32))) |r| return r;
            if (check(off, lw.attn_conv_proj, q8_0MatrixBytes(DF_CONV_DYN_DIM, DF_HIDDEN))) |r| return r;
            if (check(off, lw.q_proj, q8_0MatrixBytes(DF_HIDDEN, DF_HIDDEN))) |r| return r;
            if (check(off, lw.k_proj, q8_0MatrixBytes(DF_KV_DIM, DF_HIDDEN))) |r| return r;
            if (check(off, lw.v_proj, q8_0MatrixBytes(DF_KV_DIM, DF_HIDDEN))) |r| return r;
            if (check(off, lw.q_norm, DF_HEAD_DIM * @sizeOf(f32))) |r| return r;
            if (check(off, lw.k_norm, DF_HEAD_DIM * @sizeOf(f32))) |r| return r;
            if (check(off, lw.o_proj, q8_0MatrixBytes(DF_HIDDEN, DF_HIDDEN))) |r| return r;
            if (check(off, lw.post_norm, DF_HIDDEN * @sizeOf(f32))) |r| return r;
            if (check(off, lw.mlp_conv_base, DF_CONV_BASE_ELEMS * @sizeOf(f32))) |r| return r;
            if (check(off, lw.mlp_conv_proj, q8_0MatrixBytes(DF_CONV_DYN_DIM, DF_HIDDEN))) |r| return r;
            if (check(off, lw.gate_proj, q8_0MatrixBytes(DF_INTER, DF_HIDDEN))) |r| return r;
            if (check(off, lw.up_proj, q8_0MatrixBytes(DF_INTER, DF_HIDDEN))) |r| return r;
            if (check(off, lw.down_proj, q8_0MatrixBytes(DF_HIDDEN, DF_INTER))) |r| return r;
        }
        return 0;
    }
};

pub fn computeWeightLayout() WeightLayout {
    var cur: u64 = 0;
    const alloc = struct {
        fn next(c: *u64, bytes: u64) u64 {
            const off = c.*;
            c.* = alignUp(c.* + bytes, 4096);
            return off;
        }
    }.next;

    var l: WeightLayout = undefined;
    l.fc = alloc(&cur, q8_0MatrixBytes(DF_HIDDEN, DF_TAPS_DIM));
    l.hidden_norm = alloc(&cur, DF_HIDDEN * @sizeOf(f32));
    l.final_norm = alloc(&cur, DF_HIDDEN * @sizeOf(f32));
    l.selector_proj = alloc(&cur, SELECTOR_PROJ_BYTES);

    for (0..DF_LAYERS) |i| {
        l.layers[i] = .{
            .input_norm = alloc(&cur, DF_HIDDEN * @sizeOf(f32)),
            .attn_conv_base = alloc(&cur, DF_CONV_BASE_ELEMS * @sizeOf(f32)),
            .attn_conv_proj = alloc(&cur, q8_0MatrixBytes(DF_CONV_DYN_DIM, DF_HIDDEN)),
            .q_proj = alloc(&cur, q8_0MatrixBytes(DF_HIDDEN, DF_HIDDEN)),
            .k_proj = alloc(&cur, q8_0MatrixBytes(DF_KV_DIM, DF_HIDDEN)),
            .v_proj = alloc(&cur, q8_0MatrixBytes(DF_KV_DIM, DF_HIDDEN)),
            .q_norm = alloc(&cur, DF_HEAD_DIM * @sizeOf(f32)),
            .k_norm = alloc(&cur, DF_HEAD_DIM * @sizeOf(f32)),
            .o_proj = alloc(&cur, q8_0MatrixBytes(DF_HIDDEN, DF_HIDDEN)),
            .post_norm = alloc(&cur, DF_HIDDEN * @sizeOf(f32)),
            .mlp_conv_base = alloc(&cur, DF_CONV_BASE_ELEMS * @sizeOf(f32)),
            .mlp_conv_proj = alloc(&cur, q8_0MatrixBytes(DF_CONV_DYN_DIM, DF_HIDDEN)),
            .gate_proj = alloc(&cur, q8_0MatrixBytes(DF_INTER, DF_HIDDEN)),
            .up_proj = alloc(&cur, q8_0MatrixBytes(DF_INTER, DF_HIDDEN)),
            .down_proj = alloc(&cur, q8_0MatrixBytes(DF_HIDDEN, DF_INTER)),
        };
    }
    l.total_bytes = alignUp(cur, 4096);
    return l;
}

pub const ScratchPlan = struct {
    taps_pf_off: u64, // [512, 10240] f32 (20 MiB)
    taps_q8_off: u64, // [8, 320 * 40] q8_1
    th_f32_off: u64, // [8, 2048] f32
    thn_f32_off: u64, // [8, 2048] f32
    thn_q8_off: u64, // [8, 64 * 40] q8_1
    k_ctx_off: u64, // [5, 8, 256] f32 (disjoint per layer for concurrent absorb)
    v_ctx_off: u64, // [5, 8, 256] f32
    h_off: u64, // [8, 2048] f32
    h2_off: u64, // [8, 2048] f32
    x_f32_off: u64, // [8, 2048] f32
    x_q8_off: u64, // [8, 64 * 40] q8_1
    xin_q8_off: u64, // [8, 64 * 40] q8_1
    dyn_off: u64, // [8, 512] f32
    q_off: u64, // [8, 16, 128] f32
    k_off: u64, // [8, 2, 128] f32
    v_off: u64, // [8, 2, 128] f32
    pacc_off: u64, // [8, 16, 8, 128] f32 (512 KiB)
    pml_off: u64, // [8, 16, 8, 2] f32 (8 KiB)
    att_q8_off: u64, // [8, 64 * 40] q8_1
    attn_out_off: u64, // [8, 2048] f32
    gate_off: u64, // [8, 6144] f32
    up_off: u64, // [8, 6144] f32
    act_q8_off: u64, // [8, 192 * 40] q8_1
    down_off: u64, // [8, 2048] f32
    argmax_idx_off: u64, // [8] u32
    argmax_val_off: u64, // [8] f32
    total_bytes: u64,

    /// Exact remaining byte length inside the single drafter scratch sub-region containing `off`,
    /// isolating `k_ctx`/`v_ctx` per-layer so concurrent layer dispatches cannot bleed across
    /// adjacent buffers (#199). Returns 0 if `off` lies in padding or out of bounds.
    pub fn scratchRegionRemaining(self: ScratchPlan, off: u64) u64 {
        const check = struct {
            fn f(o: u64, start: u64, len: u64) ?u64 {
                if (o >= start and o < start + len) return (start + len) - o;
                return null;
            }
        }.f;
        const k_ctx_layer_bytes: u64 = @as(u64, DF_BLOCK_SIZE) * DF_KV_DIM * @sizeOf(f32);
        const k_ctx_total: u64 = @as(u64, DF_LAYERS) * k_ctx_layer_bytes;
        if (off >= self.k_ctx_off and off < self.k_ctx_off + k_ctx_total) {
            return k_ctx_layer_bytes - ((off - self.k_ctx_off) % k_ctx_layer_bytes);
        }
        if (off >= self.v_ctx_off and off < self.v_ctx_off + k_ctx_total) {
            return k_ctx_layer_bytes - ((off - self.v_ctx_off) % k_ctx_layer_bytes);
        }
        const regions = [_]struct { u64, u64 }{
            .{ self.taps_pf_off, @as(u64, DF_MAX_PREFILL_CHUNK) * DF_TAPS_DIM * @sizeOf(f32) },
            .{ self.taps_q8_off, @as(u64, DF_BLOCK_SIZE) * (DF_TAPS_DIM / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES },
            .{ self.th_f32_off, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32) },
            .{ self.thn_f32_off, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32) },
            .{ self.thn_q8_off, @as(u64, DF_BLOCK_SIZE) * (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES },
            .{ self.h_off, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32) },
            .{ self.h2_off, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32) },
            .{ self.x_f32_off, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32) },
            .{ self.x_q8_off, @as(u64, DF_BLOCK_SIZE) * (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES },
            .{ self.xin_q8_off, @as(u64, DF_BLOCK_SIZE) * (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES },
            .{ self.dyn_off, @as(u64, DF_BLOCK_SIZE) * DF_CONV_DYN_DIM * @sizeOf(f32) },
            .{ self.q_off, @as(u64, DF_BLOCK_SIZE) * DF_Q_HEADS * DF_HEAD_DIM * @sizeOf(f32) },
            .{ self.k_off, @as(u64, DF_BLOCK_SIZE) * DF_KV_DIM * @sizeOf(f32) },
            .{ self.v_off, @as(u64, DF_BLOCK_SIZE) * DF_KV_DIM * @sizeOf(f32) },
            .{ self.pacc_off, @as(u64, DF_BLOCK_SIZE) * DF_Q_HEADS * DF_SPLITS * DF_HEAD_DIM * @sizeOf(f32) },
            .{ self.pml_off, @as(u64, DF_BLOCK_SIZE) * DF_Q_HEADS * DF_SPLITS * 2 * @sizeOf(f32) },
            .{ self.att_q8_off, @as(u64, DF_BLOCK_SIZE) * (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES },
            .{ self.attn_out_off, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32) },
            .{ self.gate_off, @as(u64, DF_BLOCK_SIZE) * DF_INTER * @sizeOf(f32) },
            .{ self.up_off, @as(u64, DF_BLOCK_SIZE) * DF_INTER * @sizeOf(f32) },
            .{ self.act_q8_off, @as(u64, DF_BLOCK_SIZE) * (DF_INTER / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES },
            .{ self.down_off, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32) },
            .{ self.argmax_idx_off, @as(u64, DF_BLOCK_SIZE) * @sizeOf(u32) },
            .{ self.argmax_val_off, @as(u64, DF_BLOCK_SIZE) * @sizeOf(f32) },
        };
        for (regions) |reg| {
            if (check(off, reg[0], reg[1])) |r| return r;
        }
        return 0;
    }
};

pub fn computeScratchPlan() ScratchPlan {
    var cur: u64 = 0;
    const alloc = struct {
        fn next(c: *u64, bytes: u64) u64 {
            const off = c.*;
            c.* = alignUp(c.* + bytes, 4096);
            return off;
        }
    }.next;

    const taps_pf = alloc(&cur, @as(u64, DF_MAX_PREFILL_CHUNK) * DF_TAPS_DIM * @sizeOf(f32));
    const taps_q8 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * (DF_TAPS_DIM / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES);
    const th_f32 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32));
    const thn_f32 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32));
    const thn_q8 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES);
    const k_ctx = alloc(&cur, @as(u64, DF_LAYERS) * DF_BLOCK_SIZE * DF_KV_DIM * @sizeOf(f32));
    const v_ctx = alloc(&cur, @as(u64, DF_LAYERS) * DF_BLOCK_SIZE * DF_KV_DIM * @sizeOf(f32));
    const h = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32));
    const h2 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32));
    const x_f32 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32));
    const x_q8 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES);
    const xin_q8 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES);
    const dyn = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_CONV_DYN_DIM * @sizeOf(f32));
    const q = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_Q_HEADS * DF_HEAD_DIM * @sizeOf(f32));
    const k = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_KV_DIM * @sizeOf(f32));
    const v = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_KV_DIM * @sizeOf(f32));
    const pacc = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_Q_HEADS * DF_SPLITS * DF_HEAD_DIM * @sizeOf(f32));
    const pml = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_Q_HEADS * DF_SPLITS * 2 * @sizeOf(f32));
    const att_q8 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES);
    const attn_out = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32));
    const gate = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_INTER * @sizeOf(f32));
    const up = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_INTER * @sizeOf(f32));
    const act_q8 = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * (DF_INTER / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES);
    const down = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * DF_HIDDEN * @sizeOf(f32));
    const argmax_idx = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * @sizeOf(u32));
    const argmax_val = alloc(&cur, @as(u64, DF_BLOCK_SIZE) * @sizeOf(f32));

    return .{
        .taps_pf_off = taps_pf,
        .taps_q8_off = taps_q8,
        .th_f32_off = th_f32,
        .thn_f32_off = thn_f32,
        .thn_q8_off = thn_q8,
        .k_ctx_off = k_ctx,
        .v_ctx_off = v_ctx,
        .h_off = h,
        .h2_off = h2,
        .x_f32_off = x_f32,
        .x_q8_off = x_q8,
        .xin_q8_off = xin_q8,
        .dyn_off = dyn,
        .q_off = q,
        .k_off = k,
        .v_off = v,
        .pacc_off = pacc,
        .pml_off = pml,
        .att_q8_off = att_q8,
        .attn_out_off = attn_out,
        .gate_off = gate,
        .up_off = up,
        .act_q8_off = act_q8,
        .down_off = down,
        .argmax_idx_off = argmax_idx,
        .argmax_val_off = argmax_val,
        .total_bytes = alignUp(cur, 4096),
    };
}

/// Converts a single IEEE-754 BF16 (`u16`) to F32.
inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Quantizes `k` BF16 values (`k % 32 == 0`) into GGML `Q8_0` blocks (`34 B / 32 elems`)
/// strictly via Quicksilver's single-owner `quickformats.codecs.gguf_codecs.quantizeGgufQ8_0` (#111 B1).
pub fn quantizeBf16RowToQ8_0(src_bf16_le: []const u8, dst_q8_0: []u8, k: usize) void {
    std.debug.assert((k % Q8_0_BLOCK_ELEMS) == 0);
    const n_blocks = k / Q8_0_BLOCK_ELEMS;
    std.debug.assert(src_bf16_le.len >= k * 2);
    std.debug.assert(dst_q8_0.len >= n_blocks * Q8_0_BLOCK_BYTES);

    var vals: [Q8_0_BLOCK_ELEMS]f32 = undefined;
    for (0..n_blocks) |b| {
        const s_off = b * Q8_0_BLOCK_ELEMS * 2;
        for (0..Q8_0_BLOCK_ELEMS) |j| {
            const raw = std.mem.readInt(u16, src_bf16_le[s_off + j * 2 ..][0..2], .little);
            vals[j] = bf16ToF32(raw);
        }
        const blk = qf.codecs.gguf_codecs.quantizeGgufQ8_0(&vals);
        const d_off = b * Q8_0_BLOCK_BYTES;
        std.mem.writeInt(u16, dst_q8_0[d_off..][0..2], blk.d_f16, .little);
        for (0..Q8_0_BLOCK_ELEMS) |j| {
            dst_q8_0[d_off + 2 + j] = @bitCast(blk.qs[j]);
        }
    }
}

pub const RdnaDFlash2State = struct {
    allocator: Allocator,
    config: drafter_dflash2.DFlash2Config,
    layer_shift: i32,
    tap_layers: [DF_TAPS]u32,
    weight_layout: WeightLayout,
    scratch_plan: ScratchPlan,
    weights_arena: qs.Arena,
    scratch_arena: qs.Arena,
    /// `HOST_BYTES` of host memory that the GPU writes.
    host_out: qs.Buffer,
    mask_emb_f32: [DF_HIDDEN]f32,
    emb_block_stage: [DF_BLOCK_SIZE * DF_HIDDEN]f32,
    max_draft_tokens: u32,
    /// `codebookValues` BF16 values: the predecessor codebook, then the successor codebook.
    codebook_values: []u16,

    pub fn codebooks(self: *const RdnaDFlash2State) selector_chain.Codebooks {
        const half = self.codebook_values.len / 2;
        return .{ .predecessor = self.codebook_values[0..half], .successor = self.codebook_values[half..] };
    }

    pub fn tapColForTrunkLayer(self: *const RdnaDFlash2State, trunk_layer: u32) ?u32 {
        for (self.tap_layers, 0..) |tl, col| {
            if (tl == trunk_layer) return @intCast(col);
        }
        return null;
    }

    pub fn deinit(self: *RdnaDFlash2State) void {
        self.allocator.free(self.codebook_values);
        self.host_out.deinit();
        self.scratch_arena.deinit();
        self.weights_arena.deinit();
    }

    /// Loads a checked HF `Qwen4-35B-A3B-Dflash2` (`config.json` + `model.safetensors`) onto GPU in lossless Q8_0.
    pub fn init(
        allocator: Allocator,
        ctx: *qs.Context,
        drafter: *const CheckedDrafter,
        gguf_index: *const gguf.GgufIndex,
    ) RdnaDFlash2Error!RdnaDFlash2State {
        const cfg = drafter.config;
        const layer_shift = drafter.layer_shift;
        var tap_layers: [DF_TAPS]u32 = undefined;
        for (cfg.targetLayers(), 0..) |tid, i| {
            tap_layers[i] = @intCast(@as(i64, @intCast(tid)) + @as(i64, @intCast(layer_shift)));
        }

        const w_layout = computeWeightLayout();
        const s_plan = computeScratchPlan();

        var weights_arena = try ctx.createArena(@intCast(w_layout.total_bytes));
        errdefer weights_arena.deinit();
        var scratch_arena = try ctx.createArena(@intCast(s_plan.total_bytes));
        errdefer scratch_arena.deinit();
        var host_out = try ctx.allocBufferDomain(HOST_BYTES, .host_pinned);
        errdefer host_out.deinit();

        // Stream and upload every tensor (Q8_0 for 2D projections, F32 for 1D/conv weights).
        const max_bf16_chunk_rows: usize = 512;
        const bf16_stage = allocator.alloc(u8, max_bf16_chunk_rows * DF_TAPS_DIM * 2) catch return error.OutOfMemory;
        defer allocator.free(bf16_stage);
        const q8_stage = allocator.alloc(u8, max_bf16_chunk_rows * (DF_TAPS_DIM / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES) catch return error.OutOfMemory;
        defer allocator.free(q8_stage);
        const f32_stage = allocator.alloc(f32, DF_CONV_BASE_ELEMS) catch return error.OutOfMemory;
        defer allocator.free(f32_stage);

        const codebook_values = allocator.alloc(u16, codebookValues(drafter.trunk_vocab)) catch return error.OutOfMemory;
        errdefer allocator.free(codebook_values);

        try visitTensors(&w_layout, Upload{
            .codebook_values = codebook_values,
            .ctx = ctx,
            .arena = &weights_arena,
            .idx = &drafter.index,
            .bf16_stage = bf16_stage,
            .q8_stage = q8_stage,
            .f32_stage = f32_stage,
        });

        var mask_emb: [DF_HIDDEN]f32 = undefined;
        const mask_tok = [_]u32{cfg.mask_token_id};
        try gguf.readTokenRowsF32(allocator, gguf_index, "token_embd.weight", &mask_tok, DF_HIDDEN, &mask_emb);

        var emb_stage: [DF_BLOCK_SIZE * DF_HIDDEN]f32 = undefined;
        for (1..DF_BLOCK_SIZE) |row| {
            @memcpy(emb_stage[row * DF_HIDDEN ..][0..DF_HIDDEN], &mask_emb);
        }

        const max_draft = drafter_dflash2.configuredMaxDraft(cfg.draftCount());
        return .{
            .allocator = allocator,
            .config = cfg,
            .layer_shift = layer_shift,
            .tap_layers = tap_layers,
            .weight_layout = w_layout,
            .scratch_plan = s_plan,
            .weights_arena = weights_arena,
            .scratch_arena = scratch_arena,
            .host_out = host_out,
            .mask_emb_f32 = mask_emb,
            .emb_block_stage = emb_stage,
            .max_draft_tokens = max_draft,
            .codebook_values = codebook_values,
        };
    }
};

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

/// A draft model that the AMD kernels can run. Only its headers are read; nothing is on a GPU.
pub const CheckedDrafter = struct {
    config: drafter_dflash2.DFlash2Config,
    layer_shift: i32,
    trunk_vocab: u32,
    index: ckpt.CheckpointIndex,

    pub fn deinit(self: *CheckedDrafter) void {
        self.index.deinit();
    }

    /// Every check of the draft model, for `load_bytes` and for `open` before it loads any weights (#418).
    pub fn fromDir(
        allocator: Allocator,
        dir_path: []const u8,
        trunk_layers: u32,
        trunk_vocab: u32,
        drafter_window: ?u32,
        refusal: *model_weights.Refusal,
    ) RdnaDFlash2Error!CheckedDrafter {
        const layer_shift = spec_decode.DFlash2TapMode.layerShiftFromEnv();
        var pack = try drafter_dflash2.openDrafterPack(allocator, dir_path, refusal);
        const cfg = blk: {
            errdefer pack.deinit();
            var cfg = try drafter_dflash2.readDrafterConfig(allocator, &pack, refusal);
            try drafter_dflash2.validateGeometry(cfg, refusal);
            try checkFixedSizes(&cfg, refusal);
            try cfg.validateVocab(trunk_vocab, refusal);
            // Physical RDNA HSACO ring stride is fixed at DF_WINDOW (2048); drafter_window caps
            // the live attention window read by `k_df_causal_gqa` via `ring_begin..ring_end`,
            // refusing positive values strictly smaller than `cfg.block_size`.
            cfg.sliding_window = try route.resolveDrafterWindowChecked(drafter_window, cfg.sliding_window, @max(cfg.block_size, 1));
            try cfg.validateTrunkLayers(trunk_layers, layer_shift, refusal);
            break :blk cfg;
        };
        var index = try drafter_dflash2.indexDrafterPack(allocator, pack, refusal);
        errdefer index.deinit();
        const layout = computeWeightLayout();
        try visitTensors(&layout, HeaderCheck{ .idx = &index, .refusal = refusal, .trunk_vocab = trunk_vocab });
        return .{ .config = cfg, .layer_shift = layer_shift, .trunk_vocab = trunk_vocab, .index = index };
    }
};

/// The number of values in both codebooks of the selector. They stay in host memory, because the CPU scores the pairs.
pub fn codebookValues(trunk_vocab: u32) usize {
    return 2 * @as(usize, trunk_vocab) * DF_SELECTOR_RANK;
}

const Codebook = enum { predecessor, successor };

/// Packs store a codebook with or without `.weight` at the end of its name. The result is null if there is none.
fn findCodebook(idx: *const ckpt.CheckpointIndex, book: Codebook) ?ckpt.IndexedTensor {
    return switch (book) {
        inline else => |b| idx.get(codebookName(b)) orelse idx.get("candidate_selector." ++ @tagName(b) ++ "_codebook"),
    };
}

fn codebookName(comptime book: Codebook) []const u8 {
    return "candidate_selector." ++ @tagName(book) ++ "_codebook.weight";
}

/// Calls `visitor` for every tensor of the draft model, with its size and its place in the weight arena.
fn visitTensors(layout: *const WeightLayout, visitor: anytype) RdnaDFlash2Error!void {
    try visitor.linear("fc.weight", DF_HIDDEN, DF_TAPS_DIM, layout.fc);
    try visitor.floats("hidden_norm.weight", DF_HIDDEN, layout.hidden_norm);
    try visitor.floats("norm.weight", DF_HIDDEN, layout.final_norm);
    try visitor.bf16("candidate_selector.hidden_projection.weight", DF_SELECTOR_RANK, DF_HIDDEN, layout.selector_proj);
    try visitor.codebook(.predecessor);
    try visitor.codebook(.successor);

    var nb: [128]u8 = undefined;
    for (layout.layers, 0..) |lw, li| {
        try visitor.floats(fmtName(&nb, "layers.{d}.input_layernorm.weight", .{li}), DF_HIDDEN, lw.input_norm);
        try visitor.floats(fmtName(&nb, "layers.{d}.attention_conv.base_kernel", .{li}), DF_CONV_BASE_ELEMS, lw.attn_conv_base);
        try visitor.linear(fmtName(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), DF_CONV_DYN_DIM, DF_HIDDEN, lw.attn_conv_proj);
        try visitor.linear(fmtName(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}), DF_HIDDEN, DF_HIDDEN, lw.q_proj);
        try visitor.linear(fmtName(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}), DF_KV_DIM, DF_HIDDEN, lw.k_proj);
        try visitor.linear(fmtName(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}), DF_KV_DIM, DF_HIDDEN, lw.v_proj);
        try visitor.floats(fmtName(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}), DF_HEAD_DIM, lw.q_norm);
        try visitor.floats(fmtName(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}), DF_HEAD_DIM, lw.k_norm);
        try visitor.linear(fmtName(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}), DF_HIDDEN, DF_HIDDEN, lw.o_proj);
        try visitor.floats(fmtName(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}), DF_HIDDEN, lw.post_norm);
        try visitor.floats(fmtName(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}), DF_CONV_BASE_ELEMS, lw.mlp_conv_base);
        try visitor.linear(fmtName(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), DF_CONV_DYN_DIM, DF_HIDDEN, lw.mlp_conv_proj);
        try visitor.linear(fmtName(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}), DF_INTER, DF_HIDDEN, lw.gate_proj);
        try visitor.linear(fmtName(&nb, "layers.{d}.mlp.up_proj.weight", .{li}), DF_INTER, DF_HIDDEN, lw.up_proj);
        try visitor.linear(fmtName(&nb, "layers.{d}.mlp.down_proj.weight", .{li}), DF_HIDDEN, DF_INTER, lw.down_proj);
    }
}

const HeaderCheck = struct {
    idx: *const ckpt.CheckpointIndex,
    refusal: *model_weights.Refusal,
    trunk_vocab: u32,

    fn bf16(self: HeaderCheck, name: []const u8, m: usize, k: usize, off: u64) RdnaDFlash2Error!void {
        return self.linear(name, m, k, off);
    }

    fn codebook(self: HeaderCheck, book: Codebook) RdnaDFlash2Error!void {
        const name = switch (book) {
            inline else => |b| codebookName(b),
        };
        const entry = (findCodebook(self.idx, book) orelse try self.find(name)).entry;
        if (!std.mem.eql(u8, entry.dtype, "BF16")) return self.wrongType(name, entry.dtype, "BF16");
        const shape = entry.shape[0..entry.ndim];
        if (shape.len == 2 and shape[0] >= self.trunk_vocab and shape[1] == DF_SELECTOR_RANK) return;
        self.refusal.setFmt("tensor '{s}' has shape {any}, it must be {any} or more rows", .{ name, shape, [_]u64{ self.trunk_vocab, DF_SELECTOR_RANK } });
        return error.InvalidDFlash2TensorShape;
    }

    fn linear(self: HeaderCheck, name: []const u8, m: usize, k: usize, _: u64) RdnaDFlash2Error!void {
        const entry = (try self.find(name)).entry;
        if (!std.mem.eql(u8, entry.dtype, "BF16")) return self.wrongType(name, entry.dtype, "BF16");
        const shape = entry.shape[0..entry.ndim];
        if (std.mem.eql(u64, shape, &.{ m, k })) return;
        self.refusal.setFmt("tensor '{s}' has shape {any}, it must be {any}", .{ name, shape, [_]u64{ m, k } });
        return error.InvalidDFlash2TensorShape;
    }

    fn floats(self: HeaderCheck, name: []const u8, elems: usize, _: u64) RdnaDFlash2Error!void {
        const entry = (try self.find(name)).entry;
        if (!std.mem.eql(u8, entry.dtype, "BF16") and !std.mem.eql(u8, entry.dtype, "F32")) return self.wrongType(name, entry.dtype, "BF16 or F32");
        const shape = entry.shape[0..entry.ndim];
        var total: u64 = 1;
        for (shape) |d| total *|= d;
        if (total == elems) return;
        self.refusal.setFmt("tensor '{s}' has shape {any}, it must have {d} values", .{ name, shape, elems });
        return error.InvalidDFlash2TensorShape;
    }

    fn find(self: HeaderCheck, name: []const u8) error{MissingDFlash2Tensor}!ckpt.IndexedTensor {
        return self.idx.get(name) orelse {
            self.refusal.setFmt("the weights have no tensor '{s}'", .{name});
            return error.MissingDFlash2Tensor;
        };
    }

    fn wrongType(self: HeaderCheck, name: []const u8, got: []const u8, want: []const u8) error{InvalidDFlash2TensorDType} {
        self.refusal.setFmt("tensor '{s}' has the type {s}, it must be {s}", .{ name, got, want });
        return error.InvalidDFlash2TensorDType;
    }
};

const Upload = struct {
    ctx: *qs.Context,
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    bf16_stage: []u8,
    q8_stage: []u8,
    f32_stage: []f32,
    codebook_values: []u16,

    fn bf16(self: Upload, name: []const u8, m: usize, k: usize, off: u64) RdnaDFlash2Error!void {
        const loc = self.idx.get(name) orelse return error.MissingDFlash2Tensor;
        const raw = self.bf16_stage[0 .. m * k * @sizeOf(u16)];
        try self.idx.readShard(loc.shard_index, loc.file_offset, raw);
        try self.arena.buf.copyFromHost(self.ctx.queue, @intCast(off), raw);
    }

    fn codebook(self: Upload, book: Codebook) RdnaDFlash2Error!void {
        const loc = findCodebook(self.idx, book) orelse return error.MissingDFlash2Tensor;
        const half = self.codebook_values.len / 2;
        const start = if (book == .predecessor) 0 else half;
        try self.idx.readShard(loc.shard_index, loc.file_offset, std.mem.sliceAsBytes(self.codebook_values[start..][0..half]));
    }

    fn linear(self: Upload, name: []const u8, m: usize, k: usize, off: u64) RdnaDFlash2Error!void {
        return uploadLinearQ8_0(self.ctx, self.arena, self.idx, name, m, k, off, self.bf16_stage, self.q8_stage);
    }

    fn floats(self: Upload, name: []const u8, elems: usize, off: u64) RdnaDFlash2Error!void {
        return uploadTensorF32(self.ctx, self.arena, self.idx, name, elems, off, self.bf16_stage, self.f32_stage);
    }
};

fn uploadLinearQ8_0(
    ctx: *qs.Context,
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
    m: usize,
    k: usize,
    dst_base_off: u64,
    bf16_stage: []u8,
    q8_stage: []u8,
) RdnaDFlash2Error!void {
    const loc = idx.get(name) orelse return error.MissingDFlash2Tensor;
    if (!std.mem.eql(u8, loc.entry.dtype, "BF16")) return error.InvalidDFlash2TensorDType;
    if (loc.entry.ndim != 2 or loc.entry.shape[0] != @as(u64, m) or loc.entry.shape[1] != @as(u64, k)) {
        return error.InvalidDFlash2TensorShape;
    }
    const row_bf16_bytes = k * 2;
    const row_q8_bytes = (k / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
    const max_rows_bf16 = bf16_stage.len / row_bf16_bytes;
    const max_rows_q8 = q8_stage.len / row_q8_bytes;
    const chunk_rows = @min(m, @min(max_rows_bf16, max_rows_q8));
    if (chunk_rows == 0) return error.OutOfMemory;

    var row: usize = 0;
    while (row < m) {
        const n_rows = @min(chunk_rows, m - row);
        const read_bytes = n_rows * row_bf16_bytes;
        try idx.readShard(
            loc.shard_index,
            loc.file_offset + @as(u64, row) * @as(u64, row_bf16_bytes),
            bf16_stage[0..read_bytes],
        );

        for (0..n_rows) |r| {
            quantizeBf16RowToQ8_0(
                bf16_stage[r * row_bf16_bytes ..][0..row_bf16_bytes],
                q8_stage[r * row_q8_bytes ..][0..row_q8_bytes],
                k,
            );
        }
        try arena.buf.copyFromHost(
            ctx.queue,
            @intCast(dst_base_off + @as(u64, row) * @as(u64, row_q8_bytes)),
            q8_stage[0 .. n_rows * row_q8_bytes],
        );
        row += n_rows;
    }
}

fn uploadTensorF32(
    ctx: *qs.Context,
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
    expected_elems: usize,
    dst_base_off: u64,
    raw_stage: []u8,
    f32_stage: []f32,
) RdnaDFlash2Error!void {
    const loc = idx.get(name) orelse return error.MissingDFlash2Tensor;
    var total: usize = 1;
    for (0..loc.entry.ndim) |d| total *= @intCast(loc.entry.shape[d]);
    if (total != expected_elems) return error.InvalidDFlash2TensorShape;
    if (total > f32_stage.len) return error.OutOfMemory;

    if (std.mem.eql(u8, loc.entry.dtype, "BF16")) {
        const need = total * 2;
        if (need > raw_stage.len) return error.OutOfMemory;
        try idx.readShard(loc.shard_index, loc.file_offset, raw_stage[0..need]);
        for (0..total) |i| {
            const raw = std.mem.readInt(u16, raw_stage[i * 2 ..][0..2], .little);
            f32_stage[i] = bf16ToF32(raw);
        }
    } else if (std.mem.eql(u8, loc.entry.dtype, "F32")) {
        const need = total * 4;
        try idx.readShard(loc.shard_index, loc.file_offset, std.mem.sliceAsBytes(f32_stage[0..total])[0..need]);
    } else {
        return error.InvalidDFlash2TensorDType;
    }
    try arena.buf.copyFromHost(
        ctx.queue,
        @intCast(dst_base_off),
        std.mem.sliceAsBytes(f32_stage[0..total]),
    );
}

// ── Single-owner generated ABI param structs from `quickgroup_fusion` & `quickgroup_llm` ─

const RmsNormQ8Params = fusion.rdna_qwen4_aux_ref.RmsNormQ8Params;
const SwigluQ8Params = fusion.rdna_qwen4_aux_ref.SwigluQ8Params;
const DfQkNormRopeParams = fusion.rdna_qwen4_aux_ref.DfQkNormRopeParams;
const GemvBf16Params = fusion.rdna_qwen4_aux_ref.GemvBf16Params;

pub const DfBufKind = enum {
    df_weights,
    df_scratch,
    df_host,
    target_state,
    target_scratch,
};

/// Encodes absorption of `n_rows` target-layer tap rows (`1..512`) from `src_buf` at `src_taps_off`
/// (`[n_rows, 10240]` F32) into the slot's 5-layer `[2048, 2, 128]` K/V ring starting at `pos0`.
/// Processes in chunks of up to 8 rows using `k_df_gemv_q8_b8` + `qs_fusion_rmsnorm_q8_f32` +
/// `qs_fusion_df_qk_norm_rope_f32` (mode=1), with all 5 layers launched concurrently.
pub fn encodeAbsorbTapsWith(
    sink: anytype,
    wl: WeightLayout,
    sp: ScratchPlan,
    slot_df_base_off: u64,
    src_buf: DfBufKind,
    src_taps_off: u64,
    n_rows: u32,
    pos0: u32,
    rope_theta: f32,
    eps: f32,
) !void {
    if (n_rows == 0) return;
    const tap_row_bytes: u64 = @as(u64, DF_TAPS_DIM) * @sizeOf(f32);
    const k_ctx_layer_bytes: u64 = @as(u64, DF_BLOCK_SIZE) * DF_KV_DIM * @sizeOf(f32);
    const x_taps_stride: u32 = (DF_TAPS_DIM / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES; // 12800 B
    const x_h_stride: u32 = (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES; // 2560 B
    const y_h_stride: u32 = DF_HIDDEN * @sizeOf(f32); // 8192 B
    const y_kv_stride: u32 = DF_KV_DIM * @sizeOf(f32); // 1024 B
    const zero_u64: u64 = 0;

    var off_rows: u32 = 0;
    while (off_rows < n_rows) {
        const b: u32 = @min(DF_BLOCK_SIZE, n_rows - off_rows);
        const cur_pos0 = pos0 + off_rows;
        const cur_src_off = src_taps_off + @as(u64, off_rows) * tap_row_bytes;

        // 1. Quantize [b, 10240] F32 taps -> Q8_1
        {
            var enc = try sink.begin();
            const q8_num_elems: u32 = b * DF_TAPS_DIM;
            try enc.setDfBuf(src_buf, @intCast(cur_src_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.taps_q8_off), 1);
            try enc.setVal(u32, &q8_num_elems, 2);
            try enc.launch("qs_fmt_quant_q8_1_f32", q8_num_elems / 32, 32);
        }

        // 2. fc: [b, 10240] Q8_1 x [2048, 10240] Q8_0 -> th [8, 2048] F32
        {
            var enc = try sink.begin();
            const m: u32 = DF_HIDDEN;
            const k: u32 = DF_TAPS_DIM;
            try enc.setDfBuf(.df_scratch, @intCast(sp.th_f32_off), 0);
            try enc.setDfBuf(.df_weights, @intCast(wl.fc), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.taps_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_h_stride, 5);
            try enc.setVal(u32, &x_taps_stride, 6);
            try enc.setVal(u64, &zero_u64, 7);
            try enc.launch("k_df_gemv_q8_b8", DF_HIDDEN, 32);
        }

        // 3. hidden_norm: RMSNorm + inline Q8_1 -> thn_q8 [b, 2048]
        {
            var enc = try sink.begin();
            const p_rn: RmsNormQ8Params = .{ .B = b, .dim = DF_HIDDEN, .write_q8 = 1, .eps = eps };
            try enc.setDfBuf(.df_scratch, @intCast(sp.thn_f32_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.th_f32_off), 1);
            try enc.setDfBuf(.df_weights, @intCast(wl.hidden_norm), 2);
            try enc.setDfBuf(.df_scratch, @intCast(sp.thn_q8_off), 3);
            try enc.setVal(RmsNormQ8Params, &p_rn, 4);
            try enc.launch("qs_fusion_rmsnorm_q8_f32", b, 256);
        }

        // 4. All 5 layers' k_proj & v_proj concurrently (10 independent GEMVs sharing read-only thn_q8)
        for (0..DF_LAYERS) |li| {
            const lw = wl.layers[li];
            const k_off = sp.k_ctx_off + @as(u64, li) * k_ctx_layer_bytes;
            const v_off = sp.v_ctx_off + @as(u64, li) * k_ctx_layer_bytes;
            const m_kv: u32 = DF_KV_DIM;
            const k_h: u32 = DF_HIDDEN;
            {
                var enc = if (li == 0) try sink.begin() else try sink.beginNoBarrier();
                try enc.setDfBuf(.df_scratch, @intCast(k_off), 0);
                try enc.setDfBuf(.df_weights, @intCast(lw.k_proj), 1);
                try enc.setDfBuf(.df_scratch, @intCast(sp.thn_q8_off), 2);
                try enc.setVal(u32, &m_kv, 3);
                try enc.setVal(u32, &k_h, 4);
                try enc.setVal(u32, &y_kv_stride, 5);
                try enc.setVal(u32, &x_h_stride, 6);
                try enc.setVal(u64, &zero_u64, 7);
                try enc.launch("k_df_gemv_q8_b8", DF_KV_DIM, 32);
            }
            {
                var enc = try sink.beginNoBarrier();
                try enc.setDfBuf(.df_scratch, @intCast(v_off), 0);
                try enc.setDfBuf(.df_weights, @intCast(lw.v_proj), 1);
                try enc.setDfBuf(.df_scratch, @intCast(sp.thn_q8_off), 2);
                try enc.setVal(u32, &m_kv, 3);
                try enc.setVal(u32, &k_h, 4);
                try enc.setVal(u32, &y_kv_stride, 5);
                try enc.setVal(u32, &x_h_stride, 6);
                try enc.setVal(u64, &zero_u64, 7);
                try enc.launch("k_df_gemv_q8_b8", DF_KV_DIM, 32);
            }
        }

        // 5. All 5 layers' K RMSNorm + NeoX RoPE + 2048-ring inject concurrently (mode = 1)
        const p_kr: DfQkNormRopeParams = .{ .B = b, .pos0 = cur_pos0, .mode = 1, .rope_theta = rope_theta, .eps = eps };
        for (0..DF_LAYERS) |li| {
            const lw = wl.layers[li];
            const k_off = sp.k_ctx_off + @as(u64, li) * k_ctx_layer_bytes;
            const v_off = sp.v_ctx_off + @as(u64, li) * k_ctx_layer_bytes;
            const kr_off = slot_df_base_off + SLOT_K_RING_OFF + @as(u64, li) * SLOT_RING_LAYER_BYTES;
            const vr_off = slot_df_base_off + SLOT_V_RING_OFF + @as(u64, li) * SLOT_RING_LAYER_BYTES;
            var enc = if (li == 0) try sink.begin() else try sink.beginNoBarrier();
            try enc.setDfBuf(.df_scratch, @intCast(sp.q_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(k_off), 1);
            try enc.setDfBuf(.df_scratch, @intCast(v_off), 2);
            try enc.setDfBuf(.target_state, @intCast(kr_off), 3);
            try enc.setDfBuf(.target_state, @intCast(vr_off), 4);
            try enc.setDfBuf(.df_weights, @intCast(lw.q_norm), 5);
            try enc.setDfBuf(.df_weights, @intCast(lw.k_norm), 6);
            try enc.setVal(DfQkNormRopeParams, &p_kr, 7);
            try enc.launch("qs_fusion_df_qk_norm_rope_f32", b * DF_KV_HEADS, 128);
        }

        off_rows += b;
    }
}

/// Encodes the complete 5-layer lossless Q8_0 DFlash-2 block forward (`B = 8`) +
/// final RMSNorm (7 draft rows) + target `output.weight` Q8_0 LM head (`k_gemv_q8_b8_fast`) +
/// what the candidate selector needs: `hidden_projection` of each row and the 512 best tokens of each row (`k_qsa_samp_topk`).
/// Caller uploads `emb_block[8, 2048]` into `df_scratch` at `sp.h_off` before submitting CB.
pub fn encodeDraftBlockWith(
    sink: anytype,
    wl: WeightLayout,
    sp: ScratchPlan,
    slot_df_base_off: u64,
    target_lmhead: rdna_contracts.TensorRegion,
    target_lmhead_scratch_off: u64,
    lm_head_kernel: [:0]const u8,
    vocab_size: u32,
    ring_begin: u32,
    ring_end: u32,
    rope_theta: f32,
    eps: f32,
) !void {
    const b: u32 = DF_BLOCK_SIZE;
    const x_h_stride: u32 = (DF_HIDDEN / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES; // 2560 B
    const x_inter_stride: u32 = (DF_INTER / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES; // 7680 B
    const y_h_stride: u32 = DF_HIDDEN * @sizeOf(f32); // 8192 B
    const y_dyn_stride: u32 = DF_CONV_DYN_DIM * @sizeOf(f32); // 2048 B
    const y_kv_stride: u32 = DF_KV_DIM * @sizeOf(f32); // 1024 B
    const y_inter_stride: u32 = DF_INTER * @sizeOf(f32); // 24576 B
    const zero_u64: u64 = 0;
    const zero_u32: u32 = 0;
    const side0: u32 = 0;
    const side1: u32 = 1;
    const combine_sentinel: u32 = DF_COMBINE_SENTINEL;

    for (0..DF_LAYERS) |li| {
        const lw = wl.layers[li];
        const kr_off = slot_df_base_off + SLOT_K_RING_OFF + @as(u64, li) * SLOT_RING_LAYER_BYTES;
        const vr_off = slot_df_base_off + SLOT_V_RING_OFF + @as(u64, li) * SLOT_RING_LAYER_BYTES;

        // 1. Pre-attn RMSNorm + Q8_1: h -> (x_f32, x_q8)
        {
            var enc = try sink.begin();
            const p_rn: RmsNormQ8Params = .{ .B = b, .dim = DF_HIDDEN, .write_q8 = 1, .eps = eps };
            try enc.setDfBuf(.df_scratch, @intCast(sp.x_f32_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.h_off), 1);
            try enc.setDfBuf(.df_weights, @intCast(lw.input_norm), 2);
            try enc.setDfBuf(.df_scratch, @intCast(sp.x_q8_off), 3);
            try enc.setVal(RmsNormQ8Params, &p_rn, 4);
            try enc.launch("qs_fusion_rmsnorm_q8_f32", b, 256);
        }

        // 2. attn_conv_proj: x_q8 -> dyn [8, 512]
        {
            var enc = try sink.begin();
            const m: u32 = DF_CONV_DYN_DIM;
            const k: u32 = DF_HIDDEN;
            try enc.setDfBuf(.df_scratch, @intCast(sp.dyn_off), 0);
            try enc.setDfBuf(.df_weights, @intCast(lw.attn_conv_proj), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.x_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_dyn_stride, 5);
            try enc.setVal(u32, &x_h_stride, 6);
            try enc.setVal(u64, &zero_u64, 7);
            try enc.launch("k_df_gemv_q8_b8", DF_CONV_DYN_DIM, 32);
        }

        // 3. attn pre-conv (side=0, res=0, out_f32=0, out_q8=xin_q8)
        {
            var enc = try sink.begin();
            try enc.setVal(u64, &zero_u64, 0); // out_f32 = NULL
            try enc.setDfBuf(.df_scratch, @intCast(sp.x_f32_off), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.dyn_off), 2);
            try enc.setDfBuf(.df_weights, @intCast(lw.attn_conv_base), 3);
            try enc.setVal(u64, &zero_u64, 4); // res = NULL
            try enc.setDfBuf(.df_scratch, @intCast(sp.xin_q8_off), 5);
            try enc.setVal(u32, &side0, 6);
            try enc.setVal(u32, &b, 7);
            try enc.launch("k_df_dyn_conv", b * 8, 256);
        }

        // 4. Q, K, V projections concurrently (all read xin_q8, write disjoint buffers)
        {
            const m_q: u32 = DF_HIDDEN;
            const m_kv: u32 = DF_KV_DIM;
            const k_h: u32 = DF_HIDDEN;
            {
                var enc = try sink.begin();
                try enc.setDfBuf(.df_scratch, @intCast(sp.q_off), 0);
                try enc.setDfBuf(.df_weights, @intCast(lw.q_proj), 1);
                try enc.setDfBuf(.df_scratch, @intCast(sp.xin_q8_off), 2);
                try enc.setVal(u32, &m_q, 3);
                try enc.setVal(u32, &k_h, 4);
                try enc.setVal(u32, &y_h_stride, 5);
                try enc.setVal(u32, &x_h_stride, 6);
                try enc.setVal(u64, &zero_u64, 7);
                try enc.launch("k_df_gemv_q8_b8", DF_HIDDEN, 32);
            }
            {
                var enc = try sink.beginNoBarrier();
                try enc.setDfBuf(.df_scratch, @intCast(sp.k_off), 0);
                try enc.setDfBuf(.df_weights, @intCast(lw.k_proj), 1);
                try enc.setDfBuf(.df_scratch, @intCast(sp.xin_q8_off), 2);
                try enc.setVal(u32, &m_kv, 3);
                try enc.setVal(u32, &k_h, 4);
                try enc.setVal(u32, &y_kv_stride, 5);
                try enc.setVal(u32, &x_h_stride, 6);
                try enc.setVal(u64, &zero_u64, 7);
                try enc.launch("k_df_gemv_q8_b8", DF_KV_DIM, 32);
            }
            {
                var enc = try sink.beginNoBarrier();
                try enc.setDfBuf(.df_scratch, @intCast(sp.v_off), 0);
                try enc.setDfBuf(.df_weights, @intCast(lw.v_proj), 1);
                try enc.setDfBuf(.df_scratch, @intCast(sp.xin_q8_off), 2);
                try enc.setVal(u32, &m_kv, 3);
                try enc.setVal(u32, &k_h, 4);
                try enc.setVal(u32, &y_kv_stride, 5);
                try enc.setVal(u32, &x_h_stride, 6);
                try enc.setVal(u64, &zero_u64, 7);
                try enc.launch("k_df_gemv_q8_b8", DF_KV_DIM, 32);
            }
        }

        // 5. Q & K in-place RMSNorm + NeoX RoPE (mode=0, pos0 = ring_end)
        {
            var enc = try sink.begin();
            const p_qr: DfQkNormRopeParams = .{ .B = b, .pos0 = ring_end, .mode = 0, .rope_theta = rope_theta, .eps = eps };
            try enc.setDfBuf(.df_scratch, @intCast(sp.q_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.k_off), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.v_off), 2);
            try enc.setDfBuf(.target_state, @intCast(kr_off), 3);
            try enc.setDfBuf(.target_state, @intCast(vr_off), 4);
            try enc.setDfBuf(.df_weights, @intCast(lw.q_norm), 5);
            try enc.setDfBuf(.df_weights, @intCast(lw.k_norm), 6);
            try enc.setVal(DfQkNormRopeParams, &p_qr, 7);
            try enc.launch("qs_fusion_df_qk_norm_rope_f32", b * (DF_Q_HEADS + DF_KV_HEADS), 128);
        }

        // 6a. Causal sliding-window GQA Pass 1 (Split-KV S=8)
        {
            var enc = try sink.begin();
            try enc.setDfBuf(.df_scratch, @intCast(sp.pacc_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.pml_off), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.q_off), 2);
            try enc.setDfBuf(.df_scratch, @intCast(sp.k_off), 3);
            try enc.setDfBuf(.df_scratch, @intCast(sp.v_off), 4);
            try enc.setDfBuf(.target_state, @intCast(kr_off), 5);
            try enc.setDfBuf(.target_state, @intCast(vr_off), 6);
            try enc.setVal(u32, &ring_begin, 7);
            try enc.setVal(u32, &ring_end, 8);
            try enc.launch("k_df_causal_gqa", b * DF_Q_HEADS * DF_SPLITS, 32);
        }

        // 6b. Causal GQA Pass 2 (Combine + inline Q8_1 -> att_q8)
        {
            var enc = try sink.begin();
            try enc.setVal(u64, &zero_u64, 0); // out_f32 = NULL
            try enc.setDfBuf(.df_scratch, @intCast(sp.att_q8_off), 1);
            try enc.setVal(u64, &zero_u64, 2); // q unused
            try enc.setVal(u64, &zero_u64, 3); // k_blk unused
            try enc.setVal(u64, &zero_u64, 4); // v_blk unused
            try enc.setDfBuf(.df_scratch, @intCast(sp.pacc_off), 5);
            try enc.setDfBuf(.df_scratch, @intCast(sp.pml_off), 6);
            try enc.setVal(u32, &zero_u32, 7);
            try enc.setVal(u32, &combine_sentinel, 8);
            try enc.launch("k_df_causal_gqa", b * DF_Q_HEADS, 32);
        }

        // 7. o_proj: att_q8 -> attn_out [8, 2048]
        {
            var enc = try sink.begin();
            const m: u32 = DF_HIDDEN;
            const k: u32 = DF_HIDDEN;
            try enc.setDfBuf(.df_scratch, @intCast(sp.attn_out_off), 0);
            try enc.setDfBuf(.df_weights, @intCast(lw.o_proj), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.att_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_h_stride, 5);
            try enc.setVal(u32, &x_h_stride, 6);
            try enc.setVal(u64, &zero_u64, 7);
            try enc.launch("k_df_gemv_q8_b8", DF_HIDDEN, 32);
        }

        // 8. attn post-conv + residual (side=1, res=h, out_f32=h2, out_q8=0)
        {
            var enc = try sink.begin();
            try enc.setDfBuf(.df_scratch, @intCast(sp.h2_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.attn_out_off), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.dyn_off), 2);
            try enc.setDfBuf(.df_weights, @intCast(lw.attn_conv_base), 3);
            try enc.setDfBuf(.df_scratch, @intCast(sp.h_off), 4);
            try enc.setVal(u64, &zero_u64, 5); // out_q8 = NULL
            try enc.setVal(u32, &side1, 6);
            try enc.setVal(u32, &b, 7);
            try enc.launch("k_df_dyn_conv", b * 8, 256);
        }

        // 9. Post-attn RMSNorm + Q8_1: h2 -> (x_f32, x_q8)
        {
            var enc = try sink.begin();
            const p_rn: RmsNormQ8Params = .{ .B = b, .dim = DF_HIDDEN, .write_q8 = 1, .eps = eps };
            try enc.setDfBuf(.df_scratch, @intCast(sp.x_f32_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.h2_off), 1);
            try enc.setDfBuf(.df_weights, @intCast(lw.post_norm), 2);
            try enc.setDfBuf(.df_scratch, @intCast(sp.x_q8_off), 3);
            try enc.setVal(RmsNormQ8Params, &p_rn, 4);
            try enc.launch("qs_fusion_rmsnorm_q8_f32", b, 256);
        }

        // 10. mlp_conv_proj: x_q8 -> dyn [8, 512]
        {
            var enc = try sink.begin();
            const m: u32 = DF_CONV_DYN_DIM;
            const k: u32 = DF_HIDDEN;
            try enc.setDfBuf(.df_scratch, @intCast(sp.dyn_off), 0);
            try enc.setDfBuf(.df_weights, @intCast(lw.mlp_conv_proj), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.x_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_dyn_stride, 5);
            try enc.setVal(u32, &x_h_stride, 6);
            try enc.setVal(u64, &zero_u64, 7);
            try enc.launch("k_df_gemv_q8_b8", DF_CONV_DYN_DIM, 32);
        }

        // 11. mlp pre-conv (side=0, res=0, out_f32=0, out_q8=xin_q8)
        {
            var enc = try sink.begin();
            try enc.setVal(u64, &zero_u64, 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.x_f32_off), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.dyn_off), 2);
            try enc.setDfBuf(.df_weights, @intCast(lw.mlp_conv_base), 3);
            try enc.setVal(u64, &zero_u64, 4);
            try enc.setDfBuf(.df_scratch, @intCast(sp.xin_q8_off), 5);
            try enc.setVal(u32, &side0, 6);
            try enc.setVal(u32, &b, 7);
            try enc.launch("k_df_dyn_conv", b * 8, 256);
        }

        // 12. gate_proj & up_proj concurrently: xin_q8 -> gate[8, 6144], up[8, 6144]
        {
            const m_i: u32 = DF_INTER;
            const k_h: u32 = DF_HIDDEN;
            {
                var enc = try sink.begin();
                try enc.setDfBuf(.df_scratch, @intCast(sp.gate_off), 0);
                try enc.setDfBuf(.df_weights, @intCast(lw.gate_proj), 1);
                try enc.setDfBuf(.df_scratch, @intCast(sp.xin_q8_off), 2);
                try enc.setVal(u32, &m_i, 3);
                try enc.setVal(u32, &k_h, 4);
                try enc.setVal(u32, &y_inter_stride, 5);
                try enc.setVal(u32, &x_h_stride, 6);
                try enc.setVal(u64, &zero_u64, 7);
                try enc.launch("k_df_gemv_q8_b8", DF_INTER, 32);
            }
            {
                var enc = try sink.beginNoBarrier();
                try enc.setDfBuf(.df_scratch, @intCast(sp.up_off), 0);
                try enc.setDfBuf(.df_weights, @intCast(lw.up_proj), 1);
                try enc.setDfBuf(.df_scratch, @intCast(sp.xin_q8_off), 2);
                try enc.setVal(u32, &m_i, 3);
                try enc.setVal(u32, &k_h, 4);
                try enc.setVal(u32, &y_inter_stride, 5);
                try enc.setVal(u32, &x_h_stride, 6);
                try enc.setVal(u64, &zero_u64, 7);
                try enc.launch("k_df_gemv_q8_b8", DF_INTER, 32);
            }
        }

        // 13. SwiGLU + inline Q8_1 -> act_q8 [8, 6144]
        {
            var enc = try sink.begin();
            const n_el: u32 = b * DF_INTER;
            const p_sw: SwigluQ8Params = .{ .n_elems = n_el, .write_q8 = 1 };
            try enc.setDfBuf(.df_scratch, @intCast(sp.gate_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.gate_off), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.up_off), 2);
            try enc.setDfBuf(.df_scratch, @intCast(sp.act_q8_off), 3);
            try enc.setVal(SwigluQ8Params, &p_sw, 4);
            try enc.launch("qs_fusion_swiglu_q8_f32", (n_el + 255) / 256, 256);
        }

        // 14. down_proj: act_q8 -> down [8, 2048]
        {
            var enc = try sink.begin();
            const m: u32 = DF_HIDDEN;
            const k: u32 = DF_INTER;
            try enc.setDfBuf(.df_scratch, @intCast(sp.down_off), 0);
            try enc.setDfBuf(.df_weights, @intCast(lw.down_proj), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.act_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_h_stride, 5);
            try enc.setVal(u32, &x_inter_stride, 6);
            try enc.setVal(u64, &zero_u64, 7);
            try enc.launch("k_df_gemv_q8_b8", DF_HIDDEN, 32);
        }

        // 15. mlp post-conv + residual (side=1, res=h2, out_f32=h, out_q8=0)
        {
            var enc = try sink.begin();
            try enc.setDfBuf(.df_scratch, @intCast(sp.h_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(sp.down_off), 1);
            try enc.setDfBuf(.df_scratch, @intCast(sp.dyn_off), 2);
            try enc.setDfBuf(.df_weights, @intCast(lw.mlp_conv_base), 3);
            try enc.setDfBuf(.df_scratch, @intCast(sp.h2_off), 4);
            try enc.setVal(u64, &zero_u64, 5);
            try enc.setVal(u32, &side1, 6);
            try enc.setVal(u32, &b, 7);
            try enc.launch("k_df_dyn_conv", b * 8, 256);
        }
    }

    // 16. Final RMSNorm + inline Q8_1 on the 7 draft rows h[1..8] -> x_q8[0..7]
    const row1_f32_bytes: u64 = @as(u64, DF_HIDDEN) * @sizeOf(f32);
    {
        var enc = try sink.begin();
        const p_fn: RmsNormQ8Params = .{ .B = DF_DRAFT_TOKENS, .dim = DF_HIDDEN, .write_q8 = 1, .eps = eps };
        try enc.setDfBuf(.df_scratch, @intCast(sp.x_f32_off), 0);
        try enc.setDfBuf(.df_scratch, @intCast(sp.h_off + row1_f32_bytes), 1);
        try enc.setDfBuf(.df_weights, @intCast(wl.final_norm), 2);
        try enc.setDfBuf(.df_scratch, @intCast(sp.x_q8_off), 3);
        try enc.setVal(RmsNormQ8Params, &p_fn, 4);
        try enc.launch("qs_fusion_rmsnorm_q8_f32", DF_DRAFT_TOKENS, 256);
    }

    // 17. Lossless Q8_0 target LM head on the 7 draft rows: [7, 2048] Q8_1 x [vocab, 2048] Q8_0 -> logits[7, vocab]
    {
        var enc = try sink.begin();
        const k_h: u32 = DF_HIDDEN;
        const y_v_stride: u32 = vocab_size * @sizeOf(f32);
        const lm_wg = rdna_contracts.kernelWgXByName(lm_head_kernel) orelse return error.InvalidShape;
        try enc.setDfBuf(.target_scratch, @intCast(target_lmhead_scratch_off), 0);
        try enc.setWeight(target_lmhead, 1);
        try enc.setDfBuf(.df_scratch, @intCast(sp.x_q8_off), 2);
        try enc.setVal(u32, &vocab_size, 3);
        try enc.setVal(u32, &k_h, 4);
        try enc.setVal(u32, &y_v_stride, 5);
        try enc.setVal(u32, &x_h_stride, 6);
        try enc.launch(lm_head_kernel, vocab_size, lm_wg);
    }

    // 18. Selector hidden_projection, beside the LM head: both only read the output of step 16. x_f32 [7, 2048] -> [7, 256]
    {
        var enc = try sink.beginNoBarrier();
        const p_hp: GemvBf16Params = .{ .B = DF_DRAFT_TOKENS, .M = DF_SELECTOR_RANK, .K = DF_HIDDEN, .y_stride_elems = DF_SELECTOR_RANK, .x_stride_elems = DF_HIDDEN };
        try enc.setDfBuf(.df_host, HOST_HIDDEN_OFF, 0);
        try enc.setDfBuf(.df_weights, @intCast(wl.selector_proj), 1);
        try enc.setDfBuf(.df_scratch, @intCast(sp.x_f32_off), 2);
        try enc.setVal(GemvBf16Params, &p_hp, 3);
        try enc.launch("qs_fusion_gemv_bf16_f32", DF_SELECTOR_RANK, 32);
    }

    // 19. The 512 best tokens of each draft row. The CPU takes the candidates from them.
    {
        var enc = try sink.begin();
        const rows: u32 = DF_DRAFT_TOKENS;
        try enc.setDfBuf(.target_scratch, @intCast(target_lmhead_scratch_off), 0);
        try enc.setDfBuf(.df_host, HOST_TOPK_OFF, 1);
        try enc.setVal(u32, &vocab_size, 2);
        try enc.setVal(u32, &rows, 3);
        try enc.setVal(u32, &zero_u32, 4);
        try enc.setVal(u32, &zero_u32, 5);
        try enc.launch("k_qsa_samp_topk", rows, 1024);
    }
}

// ── Unit Tests ──────────────────────────────────────────────────────────────

test "rdna_dflash2 (#411): a size that the AMD kernels do not have is refused with its key" {
    for ([_]struct { json: []const u8, why: ?[]const u8 }{
        .{ .json = "{}", .why = null },
        .{ .json = "{\"num_hidden_layers\":4}", .why = "num_hidden_layers is 4, it must be 5 on this GPU" },
        .{ .json = "{\"sliding_window\":4096}", .why = "sliding_window is 4096, it must be 2048 on this GPU" },
        .{ .json = "{\"dflash_config\":{\"block_size\":4}}", .why = "dflash_config.block_size is 4, it must be 8 on this GPU" },
        .{ .json = "{\"conv_kernel_size\":0}", .why = "conv_kernel_size is 0, it must be 2 on this GPU" },
        .{ .json = "{\"dflash_config\":{\"conv_group_size\":32}}", .why = "dflash_config.conv_group_size is 32, it must be 16 on this GPU" },
        .{ .json = "{\"target_layer_ids\":[1,2]}", .why = "target_layer_ids is a list of 2 entries, it must be a list of 5 layers on this GPU" },
    }) |c| {
        var refusal: model_weights.Refusal = .{};
        const cfg = try drafter_dflash2.DFlash2Config.parseFromJson(std.testing.allocator, c.json, &refusal);
        const result = checkFixedSizes(&cfg, &refusal);
        const why = c.why orelse {
            try result;
            continue;
        };
        try std.testing.expectError(error.ConfigRefused, result);
        try std.testing.expectEqualStrings(why, refusal.slice()["config.json: ".len..]);
    }
}

test "rdna_dflash2: weight layout and scratch plan are 4096-aligned and compact" {
    const wl = computeWeightLayout();
    const sp = computeScratchPlan();
    // ~285 MiB lossless Q8_0 weights, ~22.5 MiB scratch
    try std.testing.expect(wl.total_bytes > 270 * 1024 * 1024 and wl.total_bytes < 305 * 1024 * 1024);
    try std.testing.expect(sp.total_bytes > 21 * 1024 * 1024 and sp.total_bytes < 25 * 1024 * 1024);
    try std.testing.expectEqual(@as(u64, 0), wl.total_bytes & 4095);
    try std.testing.expectEqual(@as(u64, 0), sp.total_bytes & 4095);
    try std.testing.expect(sp.taps_pf_off < sp.taps_q8_off);
    try std.testing.expect(sp.argmax_idx_off < sp.argmax_val_off);
}

test "rdna_dflash2: quantizeBf16RowToQ8_0 roundtrip fidelity matches Q8_0 contract" {
    var prng = std.Random.DefaultPrng.init(0xDF2_0808);
    const rng = prng.random();
    const k: usize = 256;
    var src_f32: [k]f32 = undefined;
    var src_bf16: [k * 2]u8 = undefined;
    var dst_q8: [(k / 32) * 34]u8 = undefined;

    for (0..k) |i| {
        const v = (rng.float(f32) - 0.5) * 4.0;
        const bits: u32 = @bitCast(v);
        const bf: u16 = @intCast(bits >> 16);
        std.mem.writeInt(u16, src_bf16[i * 2 ..][0..2], bf, .little);
        src_f32[i] = bf16ToF32(bf);
    }
    quantizeBf16RowToQ8_0(&src_bf16, &dst_q8, k);

    var dot: f64 = 0.0;
    var n_a: f64 = 0.0;
    var n_b: f64 = 0.0;
    for (0..k / 32) |b| {
        const bo = b * 34;
        const d_bits = std.mem.readInt(u16, dst_q8[bo..][0..2], .little);
        const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
        for (0..32) |j| {
            const qi: i8 = @bitCast(dst_q8[bo + 2 + j]);
            const dq: f32 = @as(f32, @floatFromInt(qi)) * d;
            const orig = src_f32[b * 32 + j];
            try std.testing.expect(@abs(dq - orig) < 0.025);
            dot += @as(f64, dq) * @as(f64, orig);
            n_a += @as(f64, dq) * @as(f64, dq);
            n_b += @as(f64, orig) * @as(f64, orig);
        }
    }
    const cos = dot / (@sqrt(n_a) * @sqrt(n_b));
    try std.testing.expect(cos > 0.9999);
}

test "rdna_dflash2: absorb and 5-layer draft block dispatch sequence contracts" {
    const MockSink = struct {
        const Self = @This();
        launches: u32 = 0,
        no_barrier: u32 = 0,
        next_barrier: bool = true,
        rope_chunk_first_barriers: u32 = 0,
        rope_chunk_seen: u32 = 0,
        last_name: []const u8 = "",
        last_grid: u32 = 0,
        last_wg: u32 = 0,
        const Enc = struct {
            s: *Self,
            pub fn setWeight(_: *Enc, _: rdna_contracts.TensorRegion, _: u32) !void {}
            pub fn setDfBuf(_: *Enc, _: DfBufKind, _: usize, _: u32) !void {}
            pub fn setVal(_: *Enc, comptime T: type, _: *const T, _: u32) !void {}
            pub fn launch(self: *Enc, name: []const u8, grid_x: u32, wg_x: u32) !void {
                self.s.launches += 1;
                if (std.mem.eql(u8, name, "qs_fusion_df_qk_norm_rope_f32")) {
                    if ((self.s.rope_chunk_seen % DF_LAYERS) == 0 and self.s.next_barrier) {
                        self.s.rope_chunk_first_barriers += 1;
                    }
                    self.s.rope_chunk_seen += 1;
                }
                self.s.last_name = name;
                self.s.last_grid = grid_x;
                self.s.last_wg = wg_x;
            }
        };
        pub fn begin(self: *Self) !Enc {
            self.next_barrier = true;
            return .{ .s = self };
        }
        pub fn beginNoBarrier(self: *Self) !Enc {
            self.no_barrier += 1;
            self.next_barrier = false;
            return .{ .s = self };
        }
    };

    const wl = computeWeightLayout();
    const sp = computeScratchPlan();

    var abs_sink: MockSink = .{};
    try encodeAbsorbTapsWith(&abs_sink, wl, sp, 0, .df_scratch, sp.taps_pf_off, 10, 0, 10_000_000.0, 1e-6);
    // 2 chunks (8 + 2): each chunk = quant + fc + rmsnorm + 10 kv GEMVs + 5 rope = 18 launches => 36 total
    try std.testing.expectEqual(@as(u32, 36), abs_sink.launches);
    // Per chunk: 9 no-barrier kv GEMVs + 4 no-barrier ropes = 13 => 26 total
    try std.testing.expectEqual(@as(u32, 26), abs_sink.no_barrier);
    // Hazard-barrier pin (#111 review): layer 0 of each chunk's qs_fusion_df_qk_norm_rope_f32 MUST have barrier_before=true.
    try std.testing.expectEqual(@as(u32, 2), abs_sink.rope_chunk_first_barriers);
    try std.testing.expectEqualStrings("qs_fusion_df_qk_norm_rope_f32", abs_sink.last_name);

    var dr_sink: MockSink = .{};
    const fake_lmhead: rdna_contracts.TensorRegion = .{ .off = 0, .len = q8_0MatrixBytes(248320, DF_HIDDEN) };
    try encodeDraftBlockWith(&dr_sink, wl, sp, 0, fake_lmhead, 0, "k_gemv_q8_b8_exact", 248320, 0, 64, 10_000_000.0, 1e-6);
    // Per layer: 19 launches (3 concurrent QKV + 2 concurrent gate/up => 3 no-barrier/layer), 5 layers = 95.
    // Then final_norm + lmhead + hidden_projection (no barrier) + top-k = 99.
    try std.testing.expectEqual(@as(u32, 99), dr_sink.launches);
    try std.testing.expectEqual(@as(u32, 16), dr_sink.no_barrier);
    try std.testing.expectEqualStrings("k_qsa_samp_topk", dr_sink.last_name);
    try std.testing.expectEqual(@as(u32, 7), dr_sink.last_grid);
    try std.testing.expectEqual(@as(u32, 1024), dr_sink.last_wg);

    var dr_sink_fast: MockSink = .{};
    try encodeDraftBlockWith(&dr_sink_fast, wl, sp, 0, fake_lmhead, 0, "k_gemv_q8_b8_fast", 248320, 0, 64, 10_000_000.0, 1e-6);
    try std.testing.expectEqual(@as(u32, 99), dr_sink_fast.launches);
}
