// SPDX-License-Identifier: Apache-2.0
//! Native CUDA DFlash2 block-parallel speculative drafter for `CudaHintExecutor` (HINT2-8 packs).
//!
//! Loads standard HuggingFace `RadixArk/Qwen4-35B-A3B-Dflash2` (`config.json` + `model.safetensors`)
//! from `ENGINE_OPTIONS.draft_model` or the sibling `../Qwen4-35B-A3B-Dflash2` directory:
//!   - Quantizes all 36 heavy 2D BF16 projections (`fc`, 5x `q/k/v/o/gate/up/down`) on GPU once at
//!     load time into Q8_32 IMMA layout (~280 MiB VRAM).
//!   - Keeps the 242.5 MiB candidate-selector codebooks in zero-copy pinned mapped host memory
//!     (0 VRAM; only ~57 KiB read per draft round).
//!   - Scores the full 248,320 vocabulary on `D1 = 7` candidate rows via `CudaHintExecutor`'s
//!     1-bit sign-sketch screen + exact 0-ULP HINT B256F refine (`df2_cand_topk16`), overlapping
//!     `sel_h_proj` on Lane 1 with the draft `lm_head` on Lane 0.
//!   - Overlaps DFlash2 tap commit (`encodeCommitBodyRec`) on Lane 3 inside `CudaHintExecutor`'s
//!     verify graph (layers 36-39) on both `CondGraphRunner` and `qs.ReplayGraph`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const cuda = qs.backend.cuda;
const ckpt = @import("shared/checkpoint_loader.zig");
const drafter_dflash2 = @import("shared/drafter_dflash2.zig");
const pack_fs = @import("shared/pack_fs.zig");
const cuda_plan = @import("routes/cuda/plan.zig");
const ce_mod = @import("cuda_executor.zig");
const hint_mod = @import("cuda_hint_executor.zig");
const cond_graph = @import("cuda_cond_graph.zig");

const N_EMBD: usize = hint_mod.N_EMBD; // 2048
const N_VOCAB: usize = hint_mod.N_VOCAB; // 248320
const N_LAYERS: usize = 5;
pub const N_TAPS: usize = 5;
const BLOCK: usize = 8;
const D1: usize = BLOCK - 1; // 7
const H_Q: usize = 16;
const H_KV: usize = 2;
const HEAD_DIM: usize = 128;
const KV_DIM: usize = H_KV * HEAD_DIM; // 256
const FF_DIM: usize = 6144;
const CONV_GROUP: usize = 16;
const CONV_GROUPS: usize = N_EMBD / CONV_GROUP; // 128
const CONV_OUT: usize = 4 * CONV_GROUPS; // 512
const RANK: usize = 256;
const TOP_K: usize = 16;
const LP_STRIDE: usize = 2 + 2 * TOP_K; // 34
const ATTN_SPLITS: usize = 32;
const MAX_COMMIT_CHUNK: usize = 256;
pub const MAX_TAP_ROWS: usize = 2048;

// 1-bit screen + exact HINT refine candidate pool for DFlash2 draft lm_head (all 248,320 vocab).
pub const DRAFT_LM1B_KMAX: usize = 1024;
pub const DRAFT_LM1B_TMIN: i32 = 256;

const HintDf2Arg = enum(u8) { work };
const HintDf2Route = enum(u8) { cuda };
const HintDf2Scalars = struct { bytes: u64 };
const Df2Enc = ce_mod.CudaEnc(HintDf2Route);

const CUDA_HINT_DF2_KERNELS = [_][:0]const u8{
    "df2_quant_bf16_w_q8",
    "df2_embed_anchor_bf16",
    "df2_cand_topk16",
    "df2_copy_tap_rows",
    "df2_copy_tap_rows_bf16",
    "df2_copy_mask_x",
    "df2_rms_norm_pack",
    "df2_quant_f32_q8",
    "df2_bf16_gemm_small_m",
    "df2_dyn_conv2_q8",
    "df2_dyn_conv2_add",
    "df2_q8_imma_ks8",
    "df2_q8_imma_ks16",
    "df2_q8_imma_multi_ks8",
    "df2_q8_imma_batch",
    "df2_swiglu_q8",
    "df2_attn_qk_prepare",
    "df2_attn_qk_prepare_5L",
    "df2_gqa_window_attn_mma",
    "df2_gqa_window_attn_merge_q8",
    "df2_candidate_path",
};

fn validateHintDf2Dims(
    f: *const qs.op_contract.Facts(HintDf2Arg),
    s: HintDf2Scalars,
) qs.op_contract.Error!qs.op_contract.Need(HintDf2Arg, void) {
    const wf = f.get(.work) orelse return error.InvalidShape;
    if (wf.ndim != 1 or s.bytes == 0 or s.bytes > std.math.maxInt(i64)) return error.InvalidShape;
    if (@as(u64, @intCast(wf.shape[0])) < s.bytes) return error.InvalidShape;
    return .{ .dims = {}, .elems = .init(.{ .work = s.bytes }) };
}

const CUDA_HINT_DF2_CONTRACT: qs.op_contract.OpContract(HintDf2Arg, HintDf2Route, HintDf2Scalars, void) = .{
    .args = .init(.{
        .work = .{
            .role = .buffer_rw,
            .required = true,
            .rank = qs.op_contract.Rank.exact(1),
            .dtypes = qs.op_contract.DTypeSet.only(.uint8),
            .dtype_as = null,
            .layout = .init(.{ .cuda = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .index = .init(.{ .cuda = .{ .width = .i64, .counts = .elements } }),
    .kernels = .init(.{ .cuda = &CUDA_HINT_DF2_KERNELS }),
    .dims = validateHintDf2Dims,
};

fn validateHintDf2Contract(work_raw: *anyopaque, bytes: usize) qs.Error!qs.op_contract.Validated(HintDf2Route, void) {
    if (bytes == 0 or bytes > std.math.maxInt(i64)) return qs.Error.InvalidShape;
    const facts: qs.op_contract.Facts(HintDf2Arg) = .init(.{
        .work = .{
            .dtype = .uint8,
            .ndim = 1,
            .shape = .{ @intCast(bytes), 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .buffer_id = @intFromPtr(work_raw),
            .byte_offset = 0,
        },
    });
    return qs.op_contract.validate(&CUDA_HINT_DF2_CONTRACT, .cuda, &facts, .{ .bytes = @intCast(bytes) }) catch
        return qs.Error.InvalidShape;
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const Df2Q8MultiArgs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    w_codes: [10]u64 = @splat(0),
    w_scales: [10]u64 = @splat(0),
    y: [10]u64 = @splat(0),
    n_rows: [10]i32 = @splat(0),
    blk_end: [10]i32 = @splat(0),
    n_mats: i32 = 0,
    M: i32 = 0,
    K: i32 = 0,
    _pad: i32 = 0,
};

const Df2CommitKv5Args = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    k_norm: [5]u64 = @splat(0),
    k_ring: [5]u64 = @splat(0),
    v_ring: [5]u64 = @splat(0),
};

const Q8Mat = struct {
    codes: u64 = 0,
    scales: u64 = 0,
    rows: i32 = 0,
    cols: i32 = 0,
};

const LayerWeights = struct {
    input_ln: u64 = 0,
    post_ln: u64 = 0,
    q_norm: u64 = 0,
    k_norm: u64 = 0,
    conv_a_base: u64 = 0,
    conv_a_proj: u64 = 0,
    conv_f_base: u64 = 0,
    conv_f_proj: u64 = 0,
    q: Q8Mat = .{},
    k: Q8Mat = .{},
    v: Q8Mat = .{},
    o: Q8Mat = .{},
    gate: Q8Mat = .{},
    up: Q8Mat = .{},
    down: Q8Mat = .{},
};

const Kernels = struct {
    quant_bf16_w_q8: qs.Pipeline,
    embed_anchor_bf16: qs.Pipeline,
    cand_topk16: qs.Pipeline,
    copy_tap_rows: qs.Pipeline,
    copy_tap_rows_bf16: qs.Pipeline,
    copy_mask_x: qs.Pipeline,
    rms_norm_pack: qs.Pipeline,
    quant_f32_q8: qs.Pipeline,
    bf16_gemm_small_m: qs.Pipeline,
    dyn_conv2_q8: qs.Pipeline,
    dyn_conv2_add: qs.Pipeline,
    q8_imma_ks8: qs.Pipeline,
    q8_imma_ks16: qs.Pipeline,
    q8_imma_multi_ks8: qs.Pipeline,
    q8_imma_batch: qs.Pipeline,
    swiglu_q8: qs.Pipeline,
    attn_qk_prepare: qs.Pipeline,
    attn_qk_prepare_5L: qs.Pipeline,
    gqa_window_attn_mma: qs.Pipeline,
    gqa_window_attn_merge_q8: qs.Pipeline,
    candidate_path: qs.Pipeline,

    fn loadFromFile(
        dev: qs.Device,
        bytes: []const u8,
        list: *std.ArrayListUnmanaged(qs.Pipeline),
        gpa: Allocator,
        mod_key: []const u8,
        sym: [:0]const u8,
        attrs: cuda.LaunchAttrs,
        vr_opt: ?*cond_graph.CondGraphRunner,
    ) !qs.Pipeline {
        var p = try ce_mod.Kernels.loadFromBytes(dev, bytes, sym, attrs);
        errdefer p.deinit();
        if (vr_opt) |vr| {
            vr.registerKernel(p, mod_key, bytes, sym, attrs) catch {};
        }
        try list.append(gpa, p);
        return p;
    }

    fn init(dev: qs.Device, gpa: Allocator, cubin_dir: []const u8, vr_opt: ?*cond_graph.CondGraphRunner) !Kernels {
        var cache = try ce_mod.Kernels.CubinCache.init(dev, gpa, cubin_dir);
        defer cache.deinit();

        const df2_bytes = try cache.get("dflash2.cubin");

        var loaded: std.ArrayListUnmanaged(qs.Pipeline) = .empty;
        defer loaded.deinit(gpa);
        errdefer for (loaded.items) |*p| p.deinit();

        const pdl: cuda.LaunchAttrs = .{ .programmatic_dependent_launch = true };
        const plain: cuda.LaunchAttrs = .{};

        return .{
            .quant_bf16_w_q8 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_quant_bf16_w_q8", plain, vr_opt),
            .embed_anchor_bf16 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_embed_anchor_bf16", pdl, vr_opt),
            .cand_topk16 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_cand_topk16", plain, vr_opt),
            // `hint_hc_up_mix_fwht_a128` triggers PDL before writing `d_mixed`, so `copy_tap_rows` MUST run plain (no PDL).
            .copy_tap_rows = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_copy_tap_rows", plain, vr_opt),
            .copy_tap_rows_bf16 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_copy_tap_rows_bf16", plain, vr_opt),
            .copy_mask_x = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_copy_mask_x", pdl, vr_opt),
            .rms_norm_pack = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_rms_norm_pack", pdl, vr_opt),
            .quant_f32_q8 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_quant_f32_q8", pdl, vr_opt),
            .bf16_gemm_small_m = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_bf16_gemm_small_m", pdl, vr_opt),
            .dyn_conv2_q8 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_dyn_conv2_q8", pdl, vr_opt),
            .dyn_conv2_add = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_dyn_conv2_add", pdl, vr_opt),
            .q8_imma_ks8 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_q8_imma_ks8", pdl, vr_opt),
            .q8_imma_ks16 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_q8_imma_ks16", pdl, vr_opt),
            .q8_imma_multi_ks8 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_q8_imma_multi_ks8", pdl, vr_opt),
            .q8_imma_batch = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_q8_imma_batch", plain, vr_opt),
            .swiglu_q8 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_swiglu_q8", pdl, vr_opt),
            .attn_qk_prepare = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_attn_qk_prepare", pdl, vr_opt),
            .attn_qk_prepare_5L = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_attn_qk_prepare_5L", pdl, vr_opt),
            .gqa_window_attn_mma = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_gqa_window_attn_mma", pdl, vr_opt),
            .gqa_window_attn_merge_q8 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_gqa_window_attn_merge_q8", pdl, vr_opt),
            .candidate_path = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_candidate_path", pdl, vr_opt),
        };
    }

    fn deinit(self: *Kernels) void {
        self.quant_bf16_w_q8.deinit();
        self.embed_anchor_bf16.deinit();
        self.cand_topk16.deinit();
        self.copy_tap_rows.deinit();
        self.copy_tap_rows_bf16.deinit();
        self.copy_mask_x.deinit();
        self.rms_norm_pack.deinit();
        self.quant_f32_q8.deinit();
        self.bf16_gemm_small_m.deinit();
        self.dyn_conv2_q8.deinit();
        self.dyn_conv2_add.deinit();
        self.q8_imma_ks8.deinit();
        self.q8_imma_ks16.deinit();
        self.q8_imma_multi_ks8.deinit();
        self.q8_imma_batch.deinit();
        self.swiglu_q8.deinit();
        self.attn_qk_prepare.deinit();
        self.attn_qk_prepare_5L.deinit();
        self.gqa_window_attn_mma.deinit();
        self.gqa_window_attn_merge_q8.deinit();
        self.candidate_path.deinit();
    }
};

const WorkOffs = struct {
    x: usize, // [BLOCK, 2048] f32
    xn: usize, // [BLOCK, 2048] f32
    act_bf16: usize, // [BLOCK, 2048] bf16
    xq: usize, // [MAX_COMMIT_CHUNK, 10240] int8 (shared commit/draft)
    xs: usize, // [10240/32, MAX_COMMIT_CHUNK] f16
    dyn: usize, // [BLOCK, 512] f32
    q: usize, // [BLOCK, 2048] f32
    k: usize, // [MAX_COMMIT_CHUNK, 256] f32 (also [5 * BLOCK, 256] f32 for 5L commit)
    v: usize, // [MAX_COMMIT_CHUNK, 256] f32
    q_h: usize, // [BLOCK, 2048] f16
    tmp: usize, // [MAX_COMMIT_CHUNK, 2048] f32
    g: usize, // [BLOCK, 6144] f32
    u: usize, // [BLOCK, 6144] f32
    sel_h: usize, // [D1, 256] f32
    lp_rows: usize, // [D1, LP_STRIDE] f32
    attn_part_o: usize, // [ATTN_SPLITS, H_Q, BLOCK, HEAD_DIM] f32
    attn_part_ml: usize, // [ATTN_SPLITS, H_Q, BLOCK, 2] f32
    mask_x: usize, // [D1, 2048] f32
    fwht_xq: usize, // [D1, 2048] int8 (for HINT lm_head_1b)
    fwht_xs_bm: usize, // [2048/256, D1] f32
    lm1b_scratch: usize, // 1-bit screen + refine scratch (4.5 MiB)
    total: usize,

    fn compute() WorkOffs {
        var cur: usize = 0;
        const take = struct {
            fn f(c: *usize, bytes: usize) usize {
                const off = alignUp(c.*, 256);
                c.* = off + bytes;
                return off;
            }
        }.f;
        const x = take(&cur, BLOCK * N_EMBD * 4);
        const xn = take(&cur, BLOCK * N_EMBD * 4);
        const act_bf16 = take(&cur, BLOCK * N_EMBD * 2);
        const xq = take(&cur, MAX_COMMIT_CHUNK * N_TAPS * N_EMBD);
        const xs = take(&cur, (N_TAPS * N_EMBD / 32) * MAX_COMMIT_CHUNK * 2);
        const dyn = take(&cur, BLOCK * CONV_OUT * 4);
        const q = take(&cur, BLOCK * N_EMBD * 4);
        const kv_bytes = @max(MAX_COMMIT_CHUNK, N_LAYERS * BLOCK) * KV_DIM * 4;
        const k = take(&cur, kv_bytes);
        const v = take(&cur, kv_bytes);
        const q_h = take(&cur, BLOCK * N_EMBD * 2);
        const tmp = take(&cur, MAX_COMMIT_CHUNK * N_EMBD * 4);
        const g = take(&cur, BLOCK * FF_DIM * 4);
        const u = take(&cur, BLOCK * FF_DIM * 4);
        const sel_h = take(&cur, D1 * RANK * 4);
        const lp_rows = take(&cur, D1 * LP_STRIDE * 4);
        const attn_part_o = take(&cur, ATTN_SPLITS * H_Q * BLOCK * HEAD_DIM * 4);
        const attn_part_ml = take(&cur, ATTN_SPLITS * H_Q * BLOCK * 2 * 4);
        const mask_x = take(&cur, D1 * N_EMBD * 4);
        const fwht_xq = take(&cur, D1 * N_EMBD);
        const fwht_xs_bm = take(&cur, (N_EMBD / 256) * D1 * 4);
        // Matches `CudaHintExecutor.LMHEAD_1B_SCORES_OFF (256 KiB) + D1 * N_VOCAB * 2 (3.48 MiB) <= 4.5 MiB`
        const lm1b_scratch = take(&cur, 256 * 1024 + alignUp(D1 * N_VOCAB * 2, 4096));
        return .{
            .x = x,
            .xn = xn,
            .act_bf16 = act_bf16,
            .xq = xq,
            .xs = xs,
            .dyn = dyn,
            .q = q,
            .k = k,
            .v = v,
            .q_h = q_h,
            .tmp = tmp,
            .g = g,
            .u = u,
            .sel_h = sel_h,
            .lp_rows = lp_rows,
            .attn_part_o = attn_part_o,
            .attn_part_ml = attn_part_ml,
            .mask_x = mask_x,
            .fwht_xq = fwht_xq,
            .fwht_xs_bm = fwht_xs_bm,
            .lm1b_scratch = lm1b_scratch,
            .total = alignUp(cur, 4096),
        };
    }
};

fn findTensorRequired(idx: *const ckpt.CheckpointIndex, name: []const u8) !ckpt.IndexedTensor {
    return idx.get(name) orelse return error.MissingDFlash2Tensor;
}

fn requireBf16Shape(rec: ckpt.IndexedTensor, expected: []const u64) !void {
    if (!std.mem.eql(u8, rec.entry.dtype, "BF16")) return error.InvalidDFlash2TensorDType;
    if (rec.entry.ndim != expected.len) return error.InvalidDFlash2TensorShape;
    for (rec.entry.shape[0..rec.entry.ndim], expected) |g, e| {
        if (g != e) return error.InvalidDFlash2TensorShape;
    }
}

pub const HintDFlash2Drafter = struct {
    gpa: Allocator,
    exec: *hint_mod.CudaHintExecutor,
    kernels: Kernels,
    window: usize,
    cap: usize,
    mask_token: i32,
    eps: f32,
    log_theta: f32,
    target_layers: [N_TAPS]u32,

    bf16_buf: qs.Buffer,
    q8_codes_buf: qs.Buffer,
    q8_scales_buf: qs.Buffer,
    codebook_host_buf: qs.Buffer,
    work_buf: qs.Buffer,
    tap_buf: qs.Buffer,
    kv_buf: qs.Buffer,
    host_io_buf: qs.Buffer,

    work_base: u64,
    tap_base: u64,
    host_io_dev: u64,
    wo: WorkOffs,

    fc: Q8Mat,
    hidden_norm: u64,
    final_norm: u64,
    sel_h_proj: u64,
    pred_cb_dev: u64,
    succ_cb_dev: u64,
    layers: [N_LAYERS]LayerWeights,
    k_rings: [N_LAYERS]u64,
    v_rings: [N_LAYERS]u64,

    draft_graph: ?qs.ReplayGraph = null,
    commit_graphs: [BLOCK]?qs.ReplayGraph = @splat(null),
    draft_plain: cond_graph.CUgraphExec = null,
    commit_plain: [BLOCK]cond_graph.CUgraphExec = @splat(null),
    min_pos: i32 = std.math.maxInt(i32),
    inflight_active: bool = false,
    inflight_anchor: i32 = -1,
    inflight_pos: usize = 0,

    const HIO_TOTAL: usize = 4096;
    const HIO_META_OFF: usize = 0; // [0]=anchor, [1]=pos, [2]=min_pos
    const HIO_CPOS_OFF: usize = 64; // [0]=commit_pos
    const HIO_OUT_IDS_OFF: usize = 256;
    const HIO_OUT_CONF_OFF: usize = 512;

    pub fn isSupportedConfig(cfg: drafter_dflash2.DFlash2Config) bool {
        return cfg.num_hidden_layers == N_LAYERS and
            cfg.hidden_size == N_EMBD and
            cfg.intermediate_size == FF_DIM and
            cfg.num_attention_heads == H_Q and
            cfg.num_key_value_heads == H_KV and
            cfg.head_dim == HEAD_DIM and
            cfg.block_size == BLOCK and
            cfg.conv_kernel_size == 2 and
            cfg.conv_group_size == CONV_GROUP and
            cfg.selector_rank == RANK and
            cfg.selector_top_k == TOP_K and
            cfg.num_target_layers == N_TAPS and
            cfg.is_causal and
            cfg.sliding_window >= BLOCK and
            cfg.sliding_window <= MAX_TAP_ROWS;
    }

    /// Resolves `draft_model_opt` (or sibling `Qwen4-35B-A3B-Dflash2`) and loads the SafeTensors
    /// DFlash2 drafter if present. Returns `null` when no DFlash2 directory exists.
    pub fn initIfPresent(
        gpa: Allocator,
        exec: *hint_mod.CudaHintExecutor,
        model_dir: []const u8,
        cubin_dir: []const u8,
        draft_model_opt: ?[]const u8,
    ) !?*HintDFlash2Drafter {
        const disabled = blk_d: {
            const v = std.c.getenv("QWEN4_DISABLE_DFLASH2") orelse break :blk_d false;
            break :blk_d std.mem.eql(u8, std.mem.span(v), "1");
        };
        if (disabled) return null;

        const dir_opt: ?[]u8 = if (draft_model_opt) |dm|
            try pack_fs.resolveDraftModelDir(gpa, model_dir, dm)
        else
            try pack_fs.resolveDraftModelDir(gpa, model_dir, "Qwen4-35B-A3B-Dflash2");
        const draft_dir = dir_opt orelse return null;
        defer gpa.free(draft_dir);

        var pack = pack_fs.ModelPack.open(gpa, draft_dir) catch |err| switch (err) {
            error.NotFound => return null,
            else => return err,
        };
        var pack_owned = true;
        errdefer if (pack_owned) pack.deinit();

        var refusal: @import("shared/model_weights.zig").Refusal = .{};
        const cfg = drafter_dflash2.readDrafterConfig(gpa, &pack, &refusal) catch |err| {
            std.log.warn("qwen4 cuda-hint dflash2: skipping '{s}' ({s}: {s})", .{ draft_dir, @errorName(err), refusal.slice() });
            return null;
        };
        if (!isSupportedConfig(cfg)) {
            std.log.warn("qwen4 cuda-hint dflash2: unsupported geometry in '{s}' (layers={d}, block={d}, window={d})", .{ draft_dir, cfg.num_hidden_layers, cfg.block_size, cfg.sliding_window });
            return null;
        }
        if (cfg.vocab_size != N_VOCAB) {
            std.log.warn("qwen4 cuda-hint dflash2: vocab mismatch ({d} != {d})", .{ cfg.vocab_size, N_VOCAB });
            return null;
        }

        // Ensure 1-bit sign-sketch lm_head exists in VRAM for fast 248K draft scoring.
        try exec.ensureLmHead1b();

        var idx = try drafter_dflash2.indexDrafterPack(gpa, pack, &refusal);
        pack_owned = false; // ownership transferred into `idx`
        defer idx.deinit();

        const ptr = try gpa.create(HintDFlash2Drafter);
        errdefer gpa.destroy(ptr);
        ptr.* = try initFromIndex(gpa, exec, cubin_dir, cfg, &idx);
        return ptr;
    }

    fn initFromIndex(
        gpa: Allocator,
        exec: *hint_mod.CudaHintExecutor,
        cubin_dir: []const u8,
        cfg: drafter_dflash2.DFlash2Config,
        idx: *const ckpt.CheckpointIndex,
    ) !HintDFlash2Drafter {
        const vr_opt: ?*cond_graph.CondGraphRunner = if (exec.verify_runner) |*vr| vr else null;
        var kernels = try Kernels.init(exec.dev, gpa, cubin_dir, vr_opt);
        errdefer kernels.deinit();

        // Validate required top-level tensors
        const rec_fc = try findTensorRequired(idx, "fc.weight");
        try requireBf16Shape(rec_fc, &.{ N_EMBD, N_TAPS * N_EMBD });
        const rec_hnorm = try findTensorRequired(idx, "hidden_norm.weight");
        try requireBf16Shape(rec_hnorm, &.{N_EMBD});
        const rec_fnorm = try findTensorRequired(idx, "norm.weight");
        try requireBf16Shape(rec_fnorm, &.{N_EMBD});
        const rec_sel_h = try findTensorRequired(idx, "candidate_selector.hidden_projection.weight");
        try requireBf16Shape(rec_sel_h, &.{ RANK, N_EMBD });
        const rec_pred = try findTensorRequired(idx, "candidate_selector.predecessor_codebook");
        try requireBf16Shape(rec_pred, &.{ N_VOCAB, RANK });
        const rec_succ = try findTensorRequired(idx, "candidate_selector.successor_codebook");
        try requireBf16Shape(rec_succ, &.{ N_VOCAB, RANK });

        const LayerRecs = struct {
            input_ln: ckpt.IndexedTensor,
            post_ln: ckpt.IndexedTensor,
            q_norm: ckpt.IndexedTensor,
            k_norm: ckpt.IndexedTensor,
            conv_a_base: ckpt.IndexedTensor,
            conv_a_proj: ckpt.IndexedTensor,
            conv_f_base: ckpt.IndexedTensor,
            conv_f_proj: ckpt.IndexedTensor,
            q: ckpt.IndexedTensor,
            k: ckpt.IndexedTensor,
            v: ckpt.IndexedTensor,
            o: ckpt.IndexedTensor,
            gate: ckpt.IndexedTensor,
            up: ckpt.IndexedTensor,
            down: ckpt.IndexedTensor,
        };
        var lrecs: [N_LAYERS]LayerRecs = undefined;
        var name_buf: [128]u8 = undefined;
        for (0..N_LAYERS) |l| {
            const get = struct {
                fn f(ix: *const ckpt.CheckpointIndex, buf: *[128]u8, li: usize, suffix: []const u8) !ckpt.IndexedTensor {
                    const s = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return error.MissingDFlash2Tensor;
                    return findTensorRequired(ix, s);
                }
            }.f;
            lrecs[l] = .{
                .input_ln = try get(idx, &name_buf, l, "input_layernorm.weight"),
                .post_ln = try get(idx, &name_buf, l, "post_attention_layernorm.weight"),
                .q_norm = try get(idx, &name_buf, l, "self_attn.q_norm.weight"),
                .k_norm = try get(idx, &name_buf, l, "self_attn.k_norm.weight"),
                .conv_a_base = try get(idx, &name_buf, l, "attention_conv.base_kernel"),
                .conv_a_proj = try get(idx, &name_buf, l, "attention_conv.kernel_projection.weight"),
                .conv_f_base = try get(idx, &name_buf, l, "mlp_conv.base_kernel"),
                .conv_f_proj = try get(idx, &name_buf, l, "mlp_conv.kernel_projection.weight"),
                .q = try get(idx, &name_buf, l, "self_attn.q_proj.weight"),
                .k = try get(idx, &name_buf, l, "self_attn.k_proj.weight"),
                .v = try get(idx, &name_buf, l, "self_attn.v_proj.weight"),
                .o = try get(idx, &name_buf, l, "self_attn.o_proj.weight"),
                .gate = try get(idx, &name_buf, l, "mlp.gate_proj.weight"),
                .up = try get(idx, &name_buf, l, "mlp.up_proj.weight"),
                .down = try get(idx, &name_buf, l, "mlp.down_proj.weight"),
            };
            try requireBf16Shape(lrecs[l].input_ln, &.{N_EMBD});
            try requireBf16Shape(lrecs[l].post_ln, &.{N_EMBD});
            try requireBf16Shape(lrecs[l].q_norm, &.{HEAD_DIM});
            try requireBf16Shape(lrecs[l].k_norm, &.{HEAD_DIM});
            try requireBf16Shape(lrecs[l].conv_a_base, &.{ 2, 2, N_EMBD });
            try requireBf16Shape(lrecs[l].conv_a_proj, &.{ CONV_OUT, N_EMBD });
            try requireBf16Shape(lrecs[l].conv_f_base, &.{ 2, 2, N_EMBD });
            try requireBf16Shape(lrecs[l].conv_f_proj, &.{ CONV_OUT, N_EMBD });
            try requireBf16Shape(lrecs[l].q, &.{ N_EMBD, N_EMBD });
            try requireBf16Shape(lrecs[l].k, &.{ KV_DIM, N_EMBD });
            try requireBf16Shape(lrecs[l].v, &.{ KV_DIM, N_EMBD });
            try requireBf16Shape(lrecs[l].o, &.{ N_EMBD, N_EMBD });
            try requireBf16Shape(lrecs[l].gate, &.{ FF_DIM, N_EMBD });
            try requireBf16Shape(lrecs[l].up, &.{ FF_DIM, N_EMBD });
            try requireBf16Shape(lrecs[l].down, &.{ N_EMBD, FF_DIM });
        }

        // Size BF16 + Q8_32 weight buffers
        var bf16_total: usize = 0;
        var q8_codes_total: usize = 0;
        var q8_scales_total: usize = 0;
        var max_bf16_2d: usize = 0;

        const addBf16 = struct {
            fn f(tot: *usize, rec: ckpt.IndexedTensor) void {
                tot.* = alignUp(tot.*, 256) + @as(usize, @intCast(rec.entry.byteLen()));
            }
        }.f;
        const addQ8 = struct {
            fn f(codes: *usize, scales: *usize, max_raw: *usize, rec: ckpt.IndexedTensor) void {
                const n_el: usize = @intCast(rec.entry.shape[0] * rec.entry.shape[1]);
                codes.* = alignUp(codes.*, 256) + n_el;
                scales.* = alignUp(scales.*, 256) + (n_el / 32) * 2;
                max_raw.* = @max(max_raw.*, @as(usize, @intCast(rec.entry.byteLen())));
            }
        }.f;

        addQ8(&q8_codes_total, &q8_scales_total, &max_bf16_2d, rec_fc);
        addBf16(&bf16_total, rec_hnorm);
        addBf16(&bf16_total, rec_fnorm);
        addBf16(&bf16_total, rec_sel_h);
        for (lrecs) |lr| {
            addBf16(&bf16_total, lr.input_ln);
            addBf16(&bf16_total, lr.post_ln);
            addBf16(&bf16_total, lr.q_norm);
            addBf16(&bf16_total, lr.k_norm);
            addBf16(&bf16_total, lr.conv_a_base);
            addBf16(&bf16_total, lr.conv_a_proj);
            addBf16(&bf16_total, lr.conv_f_base);
            addBf16(&bf16_total, lr.conv_f_proj);
            addQ8(&q8_codes_total, &q8_scales_total, &max_bf16_2d, lr.q);
            addQ8(&q8_codes_total, &q8_scales_total, &max_bf16_2d, lr.k);
            addQ8(&q8_codes_total, &q8_scales_total, &max_bf16_2d, lr.v);
            addQ8(&q8_codes_total, &q8_scales_total, &max_bf16_2d, lr.o);
            addQ8(&q8_codes_total, &q8_scales_total, &max_bf16_2d, lr.gate);
            addQ8(&q8_codes_total, &q8_scales_total, &max_bf16_2d, lr.up);
            addQ8(&q8_codes_total, &q8_scales_total, &max_bf16_2d, lr.down);
        }
        bf16_total = alignUp(bf16_total, 4096);
        q8_codes_total = alignUp(q8_codes_total, 4096);
        q8_scales_total = alignUp(q8_scales_total, 4096);

        var bf16_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, bf16_total, .device_local, exec.hc);
        errdefer bf16_buf.deinit();
        var q8_codes_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, q8_codes_total, .device_local, exec.hc);
        errdefer q8_codes_buf.deinit();
        var q8_scales_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, q8_scales_total, .device_local, exec.hc);
        errdefer q8_scales_buf.deinit();

        // Zero-copy pinned mapped host codebooks (242.5 MiB host, 0 MiB VRAM)
        const pred_bytes: usize = @intCast(rec_pred.entry.byteLen());
        const succ_bytes: usize = @intCast(rec_succ.entry.byteLen());
        const pred_off: usize = 0;
        const succ_off: usize = alignUp(pred_bytes, 256);
        const cb_bytes = alignUp(succ_off + succ_bytes, 4096);
        var codebook_host_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, cb_bytes, .host_pinned, exec.hc);
        errdefer codebook_host_buf.deinit();
        const cb_slice = codebook_host_buf.sliceAs(u8, cb_bytes).?;
        try idx.readShard(rec_pred.shard_index, rec_pred.file_offset, cb_slice[pred_off .. pred_off + pred_bytes]);
        try idx.readShard(rec_succ.shard_index, rec_succ.file_offset, cb_slice[succ_off .. succ_off + succ_bytes]);
        const cb_dev_base = try cuda.bufferDeviceAddress(codebook_host_buf);

        const wo = WorkOffs.compute();
        var work_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, wo.total, .device_local, exec.hc);
        errdefer work_buf.deinit();
        const work_base = try cuda.bufferDeviceAddress(work_buf);
        const ticket = try validateHintDf2Contract(work_buf.raw, wo.total);

        const bf16_host = try gpa.alloc(u8, bf16_total);
        defer gpa.free(bf16_host);
        @memset(bf16_host, 0);

        const stage_host = try gpa.alloc(u8, max_bf16_2d);
        defer gpa.free(stage_host);
        var stage_dev = try qs.Buffer.allocDomainWithHoldContext(exec.dev, alignUp(max_bf16_2d, 4096), .device_local, exec.hc);
        defer stage_dev.deinit();
        const stage_ptr = try cuda.bufferDeviceAddress(stage_dev);

        const bf16_base = try cuda.bufferDeviceAddress(bf16_buf);
        const q8c_base = try cuda.bufferDeviceAddress(q8_codes_buf);
        const q8s_base = try cuda.bufferDeviceAddress(q8_scales_buf);

        var bf16_cur: usize = 0;
        var q8c_cur: usize = 0;
        var q8s_cur: usize = 0;

        const LoadCtx = struct {
            idx: *const ckpt.CheckpointIndex,
            exec: *hint_mod.CudaHintExecutor,
            quant_w: qs.Pipeline,
            ticket: qs.op_contract.Validated(HintDf2Route, void),
            bf16_host: []u8,
            bf16_base: u64,
            bf16_cur: *usize,
            stage_host: []u8,
            stage_dev: qs.Buffer,
            stage_ptr: u64,
            q8c_base: u64,
            q8s_base: u64,
            q8c_cur: *usize,
            q8s_cur: *usize,

            fn loadBf16(self: *@This(), rec: ckpt.IndexedTensor) !u64 {
                const blen: usize = @intCast(rec.entry.byteLen());
                const off = alignUp(self.bf16_cur.*, 256);
                try self.idx.readShard(rec.shard_index, rec.file_offset, self.bf16_host[off .. off + blen]);
                self.bf16_cur.* = off + blen;
                return self.bf16_base + off;
            }

            fn loadQ8FromBf16(self: *@This(), rec: ckpt.IndexedTensor) !Q8Mat {
                const rows: usize = @intCast(rec.entry.shape[0]);
                const cols: usize = @intCast(rec.entry.shape[1]);
                const blen: usize = @intCast(rec.entry.byteLen());
                const c_off = alignUp(self.q8c_cur.*, 256);
                const s_off = alignUp(self.q8s_cur.*, 256);
                const c_ptr = self.q8c_base + c_off;
                const s_ptr = self.q8s_base + s_off;

                try self.idx.readShard(rec.shard_index, rec.file_offset, self.stage_host[0..blen]);
                try self.stage_dev.copyFromHost(self.exec.stream, 0, self.stage_host[0..blen]);

                var cb = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
                defer cb.release();
                var enc = try cb.beginCompute();
                const ce = Df2Enc.init(&enc, self.ticket);
                var src = self.stage_ptr;
                var dc = c_ptr;
                var ds = s_ptr;
                var n_i32: i32 = @intCast(rows);
                var k_i32: i32 = @intCast(cols);
                try ce.bind(self.quant_w);
                try ce.setVal(&src, 0);
                try ce.setVal(&dc, 1);
                try ce.setVal(&ds, 2);
                try ce.setVal(&n_i32, 3);
                try ce.setVal(&k_i32, 4);
                try ce.launch(.{ @intCast(rows), @intCast(cols / 32), 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();

                self.q8c_cur.* = c_off + rows * cols;
                self.q8s_cur.* = s_off + (rows * cols / 32) * 2;
                return .{ .codes = c_ptr, .scales = s_ptr, .rows = n_i32, .cols = k_i32 };
            }
        };

        var lc: LoadCtx = .{
            .idx = idx,
            .exec = exec,
            .quant_w = kernels.quant_bf16_w_q8,
            .ticket = ticket,
            .bf16_host = bf16_host,
            .bf16_base = bf16_base,
            .bf16_cur = &bf16_cur,
            .stage_host = stage_host,
            .stage_dev = stage_dev,
            .stage_ptr = stage_ptr,
            .q8c_base = q8c_base,
            .q8s_base = q8s_base,
            .q8c_cur = &q8c_cur,
            .q8s_cur = &q8s_cur,
        };

        const fc_mat = try lc.loadQ8FromBf16(rec_fc);
        const hidden_norm = try lc.loadBf16(rec_hnorm);
        const final_norm = try lc.loadBf16(rec_fnorm);
        const sel_h_proj = try lc.loadBf16(rec_sel_h);

        var layers: [N_LAYERS]LayerWeights = undefined;
        for (0..N_LAYERS) |l| {
            const lr = lrecs[l];
            layers[l] = .{
                .input_ln = try lc.loadBf16(lr.input_ln),
                .post_ln = try lc.loadBf16(lr.post_ln),
                .q_norm = try lc.loadBf16(lr.q_norm),
                .k_norm = try lc.loadBf16(lr.k_norm),
                .conv_a_base = try lc.loadBf16(lr.conv_a_base),
                .conv_a_proj = try lc.loadBf16(lr.conv_a_proj),
                .conv_f_base = try lc.loadBf16(lr.conv_f_base),
                .conv_f_proj = try lc.loadBf16(lr.conv_f_proj),
                .q = try lc.loadQ8FromBf16(lr.q),
                .k = try lc.loadQ8FromBf16(lr.k),
                .v = try lc.loadQ8FromBf16(lr.v),
                .o = try lc.loadQ8FromBf16(lr.o),
                .gate = try lc.loadQ8FromBf16(lr.gate),
                .up = try lc.loadQ8FromBf16(lr.up),
                .down = try lc.loadQ8FromBf16(lr.down),
            };
        }
        try bf16_buf.copyFromHost(exec.stream, 0, bf16_host);
        try cuda.streamSynchronize(exec.stream);

        // Tap buffer (`[MAX_TAP_ROWS, 5 * 2048]` FP32 = 80 MiB) + KV ring (`5 * 2 * cap * 256 * 2 B` = ~10 MiB)
        const tap_bytes = alignUp(MAX_TAP_ROWS * N_TAPS * N_EMBD * 4, 4096);
        var tap_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, tap_bytes, .device_local, exec.hc);
        errdefer tap_buf.deinit();
        const tap_base = try cuda.bufferDeviceAddress(tap_buf);

        const window: usize = @intCast(cfg.sliding_window);
        const cap: usize = window + BLOCK;
        const ring_bytes = alignUp(cap * KV_DIM * 2, 256);
        const kv_total = alignUp(2 * N_LAYERS * ring_bytes, 4096);
        var kv_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, kv_total, .device_local, exec.hc);
        errdefer kv_buf.deinit();
        const kv_base = try cuda.bufferDeviceAddress(kv_buf);
        var k_rings: [N_LAYERS]u64 = undefined;
        var v_rings: [N_LAYERS]u64 = undefined;
        for (0..N_LAYERS) |l| {
            k_rings[l] = kv_base + (2 * l) * ring_bytes;
            v_rings[l] = kv_base + (2 * l + 1) * ring_bytes;
        }

        var host_io_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, HIO_TOTAL, .host_pinned, exec.hc);
        errdefer host_io_buf.deinit();
        @memset(host_io_buf.sliceAs(u8, HIO_TOTAL).?, 0);
        const host_io_dev = try cuda.bufferDeviceAddress(host_io_buf);

        var tlayers: [N_TAPS]u32 = undefined;
        for (0..N_TAPS) |k| tlayers[k] = cfg.target_layer_ids[k];

        var self: HintDFlash2Drafter = .{
            .gpa = gpa,
            .exec = exec,
            .kernels = kernels,
            .window = window,
            .cap = cap,
            .mask_token = @intCast(cfg.mask_token_id),
            .eps = cfg.rms_norm_eps,
            .log_theta = @floatCast(@log(@as(f64, @floatCast(cfg.rope_theta)))),
            .target_layers = tlayers,
            .bf16_buf = bf16_buf,
            .q8_codes_buf = q8_codes_buf,
            .q8_scales_buf = q8_scales_buf,
            .codebook_host_buf = codebook_host_buf,
            .work_buf = work_buf,
            .tap_buf = tap_buf,
            .kv_buf = kv_buf,
            .host_io_buf = host_io_buf,
            .work_base = work_base,
            .tap_base = tap_base,
            .host_io_dev = host_io_dev,
            .wo = wo,
            .fc = fc_mat,
            .hidden_norm = hidden_norm,
            .final_norm = final_norm,
            .sel_h_proj = sel_h_proj,
            .pred_cb_dev = cb_dev_base + pred_off,
            .succ_cb_dev = cb_dev_base + succ_off,
            .layers = layers,
            .k_rings = k_rings,
            .v_rings = v_rings,
        };
        errdefer self.deinit();

        try self.initMaskEmbeddings();
        try self.captureCommitGraphs();
        try self.captureDraftGraph();

        const vram_mib: f64 = @as(f64, @floatFromInt(bf16_total + q8_codes_total + q8_scales_total + wo.total + tap_bytes + kv_total)) / (1024.0 * 1024.0);
        std.log.info(
            "qwen4 cuda-hint dflash2: loaded 5-layer block drafter (block={d}, window={d}, full-vocab-1b-screen, vram={d:.1} MiB)",
            .{ BLOCK, window, vram_mib },
        );
        return self;
    }

    pub fn deinit(self: *HintDFlash2Drafter) void {
        if (self.exec.verify_runner) |*vr| {
            vr.syncIfBusy() catch {};
            for (&self.commit_plain) |*cp| {
                vr.destroyExec(cp.*);
                cp.* = null;
            }
            vr.destroyExec(self.draft_plain);
            self.draft_plain = null;
        }
        if (self.draft_graph) |*g| g.deinit();
        for (&self.commit_graphs) |*cg| {
            if (cg.*) |*g| g.deinit();
        }
        self.host_io_buf.deinit();
        self.kv_buf.deinit();
        self.tap_buf.deinit();
        self.work_buf.deinit();
        self.codebook_host_buf.deinit();
        self.q8_scales_buf.deinit();
        self.q8_codes_buf.deinit();
        self.bf16_buf.deinit();
        self.kernels.deinit();
    }

    fn wptr(self: *const HintDFlash2Drafter, off: usize) u64 {
        return self.work_base + off;
    }

    fn hioI32(self: *const HintDFlash2Drafter, off: usize, len: usize) []i32 {
        return self.host_io_buf.sliceAs(i32, HIO_TOTAL / 4).?[off / 4 .. off / 4 + len];
    }

    fn hioF32(self: *const HintDFlash2Drafter, off: usize, len: usize) []f32 {
        return self.host_io_buf.sliceAs(f32, HIO_TOTAL / 4).?[off / 4 .. off / 4 + len];
    }

    pub fn tapSlotForLayer(self: *const HintDFlash2Drafter, l: usize) ?u32 {
        for (self.target_layers, 0..) |tl, k| {
            if (tl + 1 == l) return @intCast(k);
        }
        return null;
    }

    pub fn resetSequence(self: *HintDFlash2Drafter) void {
        if (self.inflight_active) {
            const h_ids = self.hioI32(HIO_OUT_IDS_OFF, D1);
            while (@atomicLoad(i32, &h_ids[D1 - 1], .acquire) < 0) {
                std.atomic.spinLoopHint();
            }
            self.inflight_active = false;
        }
        self.min_pos = std.math.maxInt(i32);
    }

    fn initMaskEmbeddings(self: *HintDFlash2Drafter) !void {
        const mt: usize = @intCast(self.mask_token);
        if (mt >= N_VOCAB) return error.InvalidShape;
        const src_row = self.exec.embed_host_bf16[mt * N_EMBD ..][0..N_EMBD];
        const mask_f32 = try self.gpa.alloc(f32, D1 * N_EMBD);
        defer self.gpa.free(mask_f32);
        for (0..N_EMBD) |c| {
            mask_f32[c] = bf16ToF32(src_row[c]);
        }
        for (1..D1) |r| {
            @memcpy(mask_f32[r * N_EMBD ..][0..N_EMBD], mask_f32[0..N_EMBD]);
        }
        try self.work_buf.copyFromHost(self.exec.stream, self.wo.mask_x, std.mem.sliceAsBytes(mask_f32));
        try cuda.streamSynchronize(self.exec.stream);
    }

    pub fn encodeCaptureVerifyTap(
        self: *const HintDFlash2Drafter,
        enc: *qs.Encoder,
        raw_rec: ?*cond_graph.Recorder,
        mixed_ptr: u64,
        t: usize,
        tap_k: u32,
    ) qs.Error!void {
        const ticket = try validateHintDf2Contract(self.work_buf.raw, self.wo.total);
        const ce = if (raw_rec) |r| Df2Enc.initRecorder(enc, ticket, r) else Df2Enc.init(enc, ticket);
        var t_i32: i32 = @intCast(t);
        var n_i32: i32 = N_EMBD;
        var k_i32: i32 = @intCast(tap_k);
        var nt_i32: i32 = N_TAPS;
        var src = mixed_ptr;
        var dst = self.tap_base;
        try ce.bind(self.kernels.copy_tap_rows);
        try ce.setVal(&src, 0);
        try ce.setVal(&dst, 1);
        try ce.setVal(&t_i32, 2);
        try ce.setVal(&n_i32, 3);
        try ce.setVal(&k_i32, 4);
        try ce.setVal(&nt_i32, 5);
        try ce.launch(.{ @intCast((t * N_EMBD + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
    }

    pub fn encodeCommitBodyRec(
        self: *const HintDFlash2Drafter,
        enc: *qs.Encoder,
        raw_rec: ?*cond_graph.Recorder,
        tap_ptr: u64,
        cpos_dev: u64,
        cnt: usize,
    ) qs.Error!void {
        const ticket = try validateHintDf2Contract(self.work_buf.raw, self.wo.total);
        const ce = if (raw_rec) |r| Df2Enc.initRecorder(enc, ticket, r) else Df2Enc.init(enc, ticket);
        try self.encodeCommitBody(ce, tap_ptr, cpos_dev, cnt);
    }

    pub fn encodeCapturePrefillTapBf16(
        self: *const HintDFlash2Drafter,
        enc: *qs.Encoder,
        mixed_bf_ptr: u64,
        src_row0: usize,
        dst_row0: usize,
        n_rows: usize,
        tap_k: u32,
    ) qs.Error!void {
        if (n_rows == 0) return;
        const ticket = try validateHintDf2Contract(self.work_buf.raw, self.wo.total);
        const ce = Df2Enc.init(enc, ticket);
        var src = mixed_bf_ptr;
        var dst = self.tap_base;
        var sr0: i32 = @intCast(src_row0);
        var dr0: i32 = @intCast(dst_row0);
        var nr: i32 = @intCast(n_rows);
        var n_i32: i32 = N_EMBD;
        var k_i32: i32 = @intCast(tap_k);
        var nt_i32: i32 = N_TAPS;
        try ce.bind(self.kernels.copy_tap_rows_bf16);
        try ce.setVal(&src, 0);
        try ce.setVal(&dst, 1);
        try ce.setVal(&sr0, 2);
        try ce.setVal(&dr0, 3);
        try ce.setVal(&nr, 4);
        try ce.setVal(&n_i32, 5);
        try ce.setVal(&k_i32, 6);
        try ce.setVal(&nt_i32, 7);
        try ce.launch(.{ @intCast((n_rows * N_EMBD + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
    }

    pub fn encodeCapturePrefillTapF32(
        self: *const HintDFlash2Drafter,
        enc: *qs.Encoder,
        mixed_f32_ptr: u64,
        src_row0: usize,
        dst_row0: usize,
        n_rows: usize,
        tap_k: u32,
    ) qs.Error!void {
        if (n_rows == 0) return;
        const ticket = try validateHintDf2Contract(self.work_buf.raw, self.wo.total);
        const ce = Df2Enc.init(enc, ticket);
        var src = mixed_f32_ptr + src_row0 * N_EMBD * 4;
        var dst = self.tap_base + dst_row0 * N_TAPS * N_EMBD * 4;
        var nr: i32 = @intCast(n_rows);
        var n_i32: i32 = N_EMBD;
        var k_i32: i32 = @intCast(tap_k);
        var nt_i32: i32 = N_TAPS;
        try ce.bind(self.kernels.copy_tap_rows);
        try ce.setVal(&src, 0);
        try ce.setVal(&dst, 1);
        try ce.setVal(&nr, 2);
        try ce.setVal(&n_i32, 3);
        try ce.setVal(&k_i32, 4);
        try ce.setVal(&nt_i32, 5);
        try ce.launch(.{ @intCast((n_rows * N_EMBD + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeQ8Gemm(self: *const HintDFlash2Drafter, ce: Df2Enc, xq: u64, xs: u64, w: Q8Mat, y: u64, m: usize) qs.Error!void {
        var m_i32: i32 = @intCast(m);
        var xq_v = xq;
        var xs_v = xs;
        var wc = w.codes;
        var ws = w.scales;
        var y_v = y;
        var n_v = w.rows;
        var k_v = w.cols;
        if (m <= 8) {
            const use_ks16 = (w.cols >= 6144);
            try ce.bind(if (use_ks16) self.kernels.q8_imma_ks16 else self.kernels.q8_imma_ks8);
            try ce.setVal(&xq_v, 0);
            try ce.setVal(&xs_v, 1);
            try ce.setVal(&wc, 2);
            try ce.setVal(&ws, 3);
            try ce.setVal(&y_v, 4);
            try ce.setVal(&m_i32, 5);
            try ce.setVal(&n_v, 6);
            try ce.setVal(&k_v, 7);
            try ce.launch(.{ @intCast(@divTrunc(w.rows + 15, 16)), 1, 1 }, .{ if (use_ks16) @as(u32, 512) else @as(u32, 256), 1, 1 });
        } else {
            try ce.bind(self.kernels.q8_imma_batch);
            try ce.setVal(&xq_v, 0);
            try ce.setVal(&xs_v, 1);
            try ce.setVal(&wc, 2);
            try ce.setVal(&ws, 3);
            try ce.setVal(&y_v, 4);
            try ce.setVal(&m_i32, 5);
            try ce.setVal(&n_v, 6);
            try ce.setVal(&k_v, 7);
            try ce.launch(.{ @intCast(@divTrunc(w.rows + 15, 16)), @intCast((m + 7) / 8), 1 }, .{ 256, 1, 1 });
        }
    }

    fn encodeQ8Multi(self: *const HintDFlash2Drafter, ce: Df2Enc, xq: u64, xs: u64, mats: []const Q8Mat, ys: []const u64, m: usize) qs.Error!void {
        var args: Df2Q8MultiArgs = .{
            .n_mats = @intCast(mats.len),
            .M = @intCast(m),
            .K = mats[0].cols,
        };
        var acc: i32 = 0;
        for (mats, ys, 0..) |w, y, i| {
            args.w_codes[i] = w.codes;
            args.w_scales[i] = w.scales;
            args.y[i] = y;
            args.n_rows[i] = w.rows;
            acc += @divTrunc(w.rows + 15, 16);
            args.blk_end[i] = acc;
        }
        var xq_v = xq;
        var xs_v = xs;
        try ce.bind(self.kernels.q8_imma_multi_ks8);
        try ce.setVal(&xq_v, 0);
        try ce.setVal(&xs_v, 1);
        try ce.setVal(&args, 2);
        try ce.launch(.{ @intCast(acc), 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeCommitBody(self: *const HintDFlash2Drafter, ce: Df2Enc, tap_src_in: u64, cpos_dev_in: u64, cnt: usize) qs.Error!void {
        var cnt_i32: i32 = @intCast(cnt);
        var tap_src = tap_src_in;
        var cpos_dev = cpos_dev_in;
        var d_xq = self.wptr(self.wo.xq);
        var d_xs = self.wptr(self.wo.xs);
        var d_ctx = self.wptr(self.wo.tmp);
        var d_k = self.wptr(self.wo.k);
        var d_v = self.wptr(self.wo.v);

        {
            var k_in: i32 = N_TAPS * N_EMBD;
            try ce.bind(self.kernels.quant_f32_q8);
            try ce.setVal(&tap_src, 0);
            try ce.setVal(&d_xq, 1);
            try ce.setVal(&d_xs, 2);
            try ce.setVal(&cnt_i32, 3);
            try ce.setVal(&k_in, 4);
            try ce.launch(.{ @intCast(N_TAPS * N_EMBD / 32), @intCast(cnt), 1 }, .{ 32, 1, 1 });
        }
        try self.encodeQ8Gemm(ce, d_xq, d_xs, self.fc, d_ctx, cnt);
        {
            var null_p: u64 = 0;
            var h_i32: i32 = N_EMBD;
            try ce.bind(self.kernels.rms_norm_pack);
            try ce.setVal(&d_ctx, 0);
            try ce.setVal(&self.hidden_norm, 1);
            try ce.setVal(&null_p, 2);
            try ce.setVal(&null_p, 3);
            try ce.setVal(&d_xq, 4);
            try ce.setVal(&d_xs, 5);
            try ce.setVal(&cnt_i32, 6);
            try ce.setVal(&h_i32, 7);
            try ce.setVal(&self.eps, 8);
            try ce.launch(.{ @intCast(cnt), 1, 1 }, .{ 256, 1, 1 });
        }
        if (cnt <= BLOCK) {
            const layer_bytes: usize = cnt * KV_DIM * 4;
            var mats: [10]Q8Mat = undefined;
            var ys: [10]u64 = undefined;
            var kv5: Df2CommitKv5Args = .{};
            for (0..N_LAYERS) |l| {
                const lw = &self.layers[l];
                mats[2 * l] = lw.k;
                mats[2 * l + 1] = lw.v;
                ys[2 * l] = d_k + l * layer_bytes;
                ys[2 * l + 1] = d_v + l * layer_bytes;
                kv5.k_norm[l] = lw.k_norm;
                kv5.k_ring[l] = self.k_rings[l];
                kv5.v_ring[l] = self.v_rings[l];
            }
            try self.encodeQ8Multi(ce, d_xq, d_xs, &mats, &ys, cnt);

            var hkv_i32: i32 = H_KV;
            var cap_i32: i32 = @intCast(self.cap);
            try ce.bind(self.kernels.attn_qk_prepare_5L);
            try ce.setVal(&d_k, 0);
            try ce.setVal(&d_v, 1);
            try ce.setVal(&kv5, 2);
            try ce.setVal(&cpos_dev, 3);
            try ce.setVal(&cnt_i32, 4);
            try ce.setVal(&hkv_i32, 5);
            try ce.setVal(&cap_i32, 6);
            try ce.setVal(&self.eps, 7);
            try ce.setVal(&self.log_theta, 8);
            try ce.launch(.{ H_KV, @intCast(cnt), N_LAYERS }, .{ HEAD_DIM, 1, 1 });
        } else {
            for (0..N_LAYERS) |l| {
                const lw = &self.layers[l];
                try self.encodeQ8Gemm(ce, d_xq, d_xs, lw.k, d_k, cnt);
                try self.encodeQ8Gemm(ce, d_xq, d_xs, lw.v, d_v, cnt);
                var null_p: u64 = 0;
                var zero_i32: i32 = 0;
                var hkv_i32: i32 = H_KV;
                var cap_i32: i32 = @intCast(self.cap);
                try ce.bind(self.kernels.attn_qk_prepare);
                try ce.setVal(&null_p, 0);
                try ce.setVal(&d_k, 1);
                try ce.setVal(&d_v, 2);
                try ce.setVal(&null_p, 3);
                try ce.setVal(&lw.k_norm, 4);
                try ce.setVal(&null_p, 5);
                try ce.setVal(&self.k_rings[l], 6);
                try ce.setVal(&self.v_rings[l], 7);
                try ce.setVal(&cpos_dev, 8);
                try ce.setVal(&cnt_i32, 9);
                try ce.setVal(&zero_i32, 10);
                try ce.setVal(&hkv_i32, 11);
                try ce.setVal(&cap_i32, 12);
                try ce.setVal(&self.eps, 13);
                try ce.setVal(&self.log_theta, 14);
                try ce.launch(.{ H_KV, @intCast(cnt), 1 }, .{ HEAD_DIM, 1, 1 });
            }
        }
    }

    fn captureCommitGraphs(self: *HintDFlash2Drafter) !void {
        const ticket = try validateHintDf2Contract(self.work_buf.raw, self.wo.total);
        const cpos_dev = self.host_io_dev + HIO_CPOS_OFF;
        if (self.exec.verify_runner) |*vr| {
            var rec = cond_graph.Recorder.init(self.gpa);
            defer rec.deinit();
            var dummy_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
            const ce = Df2Enc.initRecorder(&dummy_enc, ticket, &rec);
            for (1..BLOCK + 1) |cnt| {
                rec.reset();
                try self.encodeCommitBody(ce, self.tap_base, cpos_dev, cnt);
                self.commit_plain[cnt - 1] = try vr.capturePlainGraph(&rec, &.{});
            }
            return;
        }
        for (1..BLOCK + 1) |cnt| {
            var g = qs.ReplayGraph.init(self.gpa);
            errdefer g.deinit();
            var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
            try rec_enc.attachRecorder(&g);
            const ce = Df2Enc.init(&rec_enc, ticket);
            try self.encodeCommitBody(ce, self.tap_base, cpos_dev, cnt);
            try g.bakeReplayBatch();
            try self.exec.preuploadStreamGraph(&g);
            self.commit_graphs[cnt - 1] = g;
        }
    }

    pub fn commitTaps(self: *HintDFlash2Drafter, tap_off: usize, n_rows: usize, pos0: usize) !void {
        if (n_rows == 0) return;
        const pos0_i32: i32 = @intCast(pos0);
        if (pos0_i32 < self.min_pos) self.min_pos = pos0_i32;

        if (tap_off == 0 and n_rows <= BLOCK) {
            if (self.exec.last_verify_committed_df2 and self.exec.last_verify_pos0 == pos0_i32 and n_rows <= self.exec.last_verify_t) {
                self.exec.last_verify_committed_df2 = false;
                return;
            }
            if (self.exec.verify_runner) |*vr| {
                if (self.commit_plain[n_rows - 1] != null) {
                    const h_cpos = self.hioI32(HIO_CPOS_OFF, 1);
                    @atomicStore(i32, &h_cpos[0], pos0_i32, .release);
                    try vr.launchAsync(self.commit_plain[n_rows - 1]);
                    return;
                }
            }
            if (self.commit_graphs[n_rows - 1]) |*cg| {
                const h_cpos = self.hioI32(HIO_CPOS_OFF, 1);
                @atomicStore(i32, &h_cpos[0], pos0_i32, .release);
                var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
                defer cmd.release();
                var enc = try cmd.beginCompute();
                try cg.replay(&enc, &.{});
                enc.end();
                try self.exec.commitAsyncChecked(&cmd);
                return;
            }
        }

        if (self.exec.verify_runner) |*vr| try vr.syncIfBusy();
        const ticket = try validateHintDf2Contract(self.work_buf.raw, self.wo.total);
        const cpos_dev = self.host_io_dev + HIO_CPOS_OFF;
        const h_cpos = self.hioI32(HIO_CPOS_OFF, 1);
        var done: usize = 0;
        while (done < n_rows) {
            const cnt = @min(MAX_COMMIT_CHUNK, n_rows - done);
            @atomicStore(i32, &h_cpos[0], @intCast(pos0 + done), .release);
            var cb = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cb.release();
            var enc = try cb.beginCompute();
            const ce = Df2Enc.init(&enc, ticket);
            const tap_src = self.tap_base + (tap_off + done) * N_TAPS * N_EMBD * 4;
            try self.encodeCommitBody(ce, tap_src, cpos_dev, cnt);
            enc.end();
            _ = try cb.commitAndWait();
            done += cnt;
        }
    }

    fn captureDraftGraph(self: *HintDFlash2Drafter) !void {
        const ticket = try validateHintDf2Contract(self.work_buf.raw, self.wo.total);
        var use_plain = false;
        var rec = cond_graph.Recorder.init(self.gpa);
        defer rec.deinit();
        var g = qs.ReplayGraph.init(self.gpa);
        errdefer g.deinit();
        var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
        const ce = if (self.exec.verify_runner != null) blk_p: {
            use_plain = true;
            break :blk_p Df2Enc.initRecorder(&rec_enc, ticket, &rec);
        } else blk_rg: {
            try rec_enc.attachRecorder(&g);
            break :blk_rg Df2Enc.init(&rec_enc, ticket);
        };

        var anchor_dev = self.host_io_dev + HIO_META_OFF;
        var pos_dev = self.host_io_dev + HIO_META_OFF + 4;
        var d_attn_po = self.wptr(self.wo.attn_part_o);
        var d_attn_pml = self.wptr(self.wo.attn_part_ml);
        var attn_sp_i32: i32 = ATTN_SPLITS;
        var d_mask_x = self.wptr(self.wo.mask_x);
        var d_x = self.wptr(self.wo.x);
        var d_xn = self.wptr(self.wo.xn);
        var d_act = self.wptr(self.wo.act_bf16);
        var d_xq = self.wptr(self.wo.xq);
        var d_xs = self.wptr(self.wo.xs);
        var d_dyn = self.wptr(self.wo.dyn);
        var d_q = self.wptr(self.wo.q);
        var d_k = self.wptr(self.wo.k);
        var d_v = self.wptr(self.wo.v);
        var d_qh = self.wptr(self.wo.q_h);
        var d_tmp = self.wptr(self.wo.tmp);
        var d_g = self.wptr(self.wo.g);
        var d_u = self.wptr(self.wo.u);
        var d_selh = self.wptr(self.wo.sel_h);
        var d_lp = self.wptr(self.wo.lp_rows);
        const d_fwht_xq = self.wptr(self.wo.fwht_xq);
        const d_fwht_xs_bm = self.wptr(self.wo.fwht_xs_bm);
        const d_lm_scratch = self.wptr(self.wo.lm1b_scratch);

        var b_i32: i32 = BLOCK;
        var d1_i32: i32 = D1;
        var h_i32: i32 = N_EMBD;
        var ff_i32: i32 = FF_DIM;
        var conv_n: i32 = CONV_OUT;
        var conv_grp: i32 = CONV_GROUP;
        var hq_i32: i32 = H_Q;
        var hkv_i32: i32 = H_KV;
        var win_i32: i32 = @intCast(self.window);
        var cap_i32: i32 = @intCast(self.cap);
        var null_p: u64 = 0;

        // 0. Embed anchor BF16 -> x[0] FP32, copy precomputed mask_x -> x[1..8]
        {
            var emb_host = self.exec.embed_host_dev;
            var emb_hot = self.exec.emb_hot_dev;
            var n_hot: i32 = @intCast(cuda_plan.EMB_HOT_ROWS);
            try ce.bind(self.kernels.embed_anchor_bf16);
            try ce.setVal(&emb_host, 0);
            try ce.setVal(&emb_hot, 1);
            try ce.setVal(&anchor_dev, 2);
            try ce.setVal(&d_x, 3);
            try ce.setVal(&h_i32, 4);
            try ce.setVal(&n_hot, 5);
            try ce.launch(.{ (N_EMBD + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            var dst_m = d_x + N_EMBD * 4;
            var n_el: i32 = D1 * N_EMBD;
            try ce.bind(self.kernels.copy_mask_x);
            try ce.setVal(&d_mask_x, 0);
            try ce.setVal(&dst_m, 1);
            try ce.setVal(&n_el, 2);
            try ce.launch(.{ (D1 * N_EMBD + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        }

        // 1..5. All 5 DFlash2 layers
        for (0..N_LAYERS) |l| {
            const lw = &self.layers[l];
            try ce.bind(self.kernels.rms_norm_pack);
            try ce.setVal(&d_x, 0);
            try ce.setVal(&lw.input_ln, 1);
            try ce.setVal(&d_xn, 2);
            try ce.setVal(&d_act, 3);
            try ce.setVal(&null_p, 4);
            try ce.setVal(&null_p, 5);
            try ce.setVal(&b_i32, 6);
            try ce.setVal(&h_i32, 7);
            try ce.setVal(&self.eps, 8);
            try ce.launch(.{ BLOCK, 1, 1 }, .{ 256, 1, 1 });

            try ce.bind(self.kernels.bf16_gemm_small_m);
            try ce.setVal(&d_act, 0);
            try ce.setVal(&lw.conv_a_proj, 1);
            try ce.setVal(&d_dyn, 2);
            try ce.setVal(&b_i32, 3);
            try ce.setVal(&conv_n, 4);
            try ce.setVal(&h_i32, 5);
            try ce.launch(.{ (CONV_OUT + 15) / 16, 1, 1 }, .{ 256, 1, 1 });

            try ce.bind(self.kernels.dyn_conv2_q8);
            try ce.setVal(&d_xn, 0);
            try ce.setVal(&d_dyn, 1);
            try ce.setVal(&conv_n, 2);
            try ce.setVal(&lw.conv_a_base, 3);
            try ce.setVal(&d_xq, 4);
            try ce.setVal(&d_xs, 5);
            try ce.setVal(&b_i32, 6);
            try ce.setVal(&h_i32, 7);
            try ce.setVal(&conv_grp, 8);
            try ce.launch(.{ N_EMBD / 32, BLOCK, 1 }, .{ 32, 1, 1 });

            try self.encodeQ8Multi(ce, d_xq, d_xs, &.{ lw.q, lw.k, lw.v }, &.{ d_q, d_k, d_v }, BLOCK);

            try ce.bind(self.kernels.attn_qk_prepare);
            try ce.setVal(&d_q, 0);
            try ce.setVal(&d_k, 1);
            try ce.setVal(&d_v, 2);
            try ce.setVal(&lw.q_norm, 3);
            try ce.setVal(&lw.k_norm, 4);
            try ce.setVal(&d_qh, 5);
            try ce.setVal(&self.k_rings[l], 6);
            try ce.setVal(&self.v_rings[l], 7);
            try ce.setVal(&pos_dev, 8);
            try ce.setVal(&b_i32, 9);
            try ce.setVal(&hq_i32, 10);
            try ce.setVal(&hkv_i32, 11);
            try ce.setVal(&cap_i32, 12);
            try ce.setVal(&self.eps, 13);
            try ce.setVal(&self.log_theta, 14);
            try ce.launch(.{ H_Q + H_KV, BLOCK, 1 }, .{ HEAD_DIM, 1, 1 });

            var attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
            try ce.bind(self.kernels.gqa_window_attn_mma);
            try ce.setVal(&d_qh, 0);
            try ce.setVal(&self.k_rings[l], 1);
            try ce.setVal(&self.v_rings[l], 2);
            try ce.setVal(&pos_dev, 3);
            try ce.setVal(&d_attn_po, 4);
            try ce.setVal(&d_attn_pml, 5);
            try ce.setVal(&b_i32, 6);
            try ce.setVal(&hq_i32, 7);
            try ce.setVal(&hkv_i32, 8);
            try ce.setVal(&cap_i32, 9);
            try ce.setVal(&win_i32, 10);
            try ce.setVal(&attn_scale, 11);
            try ce.setVal(&attn_sp_i32, 12);
            try ce.launch(.{ ATTN_SPLITS, H_KV, (BLOCK * (H_Q / H_KV) + 31) / 32 }, .{ 128, 1, 1 });

            try ce.bind(self.kernels.gqa_window_attn_merge_q8);
            try ce.setVal(&d_attn_po, 0);
            try ce.setVal(&d_attn_pml, 1);
            try ce.setVal(&d_xq, 2);
            try ce.setVal(&d_xs, 3);
            try ce.setVal(&b_i32, 4);
            try ce.setVal(&hq_i32, 5);
            try ce.setVal(&attn_sp_i32, 6);
            try ce.launch(.{ H_Q, BLOCK, 1 }, .{ 128, 1, 1 });

            try self.encodeQ8Gemm(ce, d_xq, d_xs, lw.o, d_tmp, BLOCK);
            {
                var dyn_hi = d_dyn + (2 * CONV_GROUPS) * 4;
                var base_hi = lw.conv_a_base + (2 * N_EMBD) * 2;
                try ce.bind(self.kernels.dyn_conv2_add);
                try ce.setVal(&d_tmp, 0);
                try ce.setVal(&dyn_hi, 1);
                try ce.setVal(&conv_n, 2);
                try ce.setVal(&base_hi, 3);
                try ce.setVal(&d_x, 4);
                try ce.setVal(&b_i32, 5);
                try ce.setVal(&h_i32, 6);
                try ce.setVal(&conv_grp, 7);
                try ce.launch(.{ (BLOCK * N_EMBD + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            }

            try ce.bind(self.kernels.rms_norm_pack);
            try ce.setVal(&d_x, 0);
            try ce.setVal(&lw.post_ln, 1);
            try ce.setVal(&d_xn, 2);
            try ce.setVal(&d_act, 3);
            try ce.setVal(&null_p, 4);
            try ce.setVal(&null_p, 5);
            try ce.setVal(&b_i32, 6);
            try ce.setVal(&h_i32, 7);
            try ce.setVal(&self.eps, 8);
            try ce.launch(.{ BLOCK, 1, 1 }, .{ 256, 1, 1 });

            try ce.bind(self.kernels.bf16_gemm_small_m);
            try ce.setVal(&d_act, 0);
            try ce.setVal(&lw.conv_f_proj, 1);
            try ce.setVal(&d_dyn, 2);
            try ce.setVal(&b_i32, 3);
            try ce.setVal(&conv_n, 4);
            try ce.setVal(&h_i32, 5);
            try ce.launch(.{ (CONV_OUT + 15) / 16, 1, 1 }, .{ 256, 1, 1 });

            try ce.bind(self.kernels.dyn_conv2_q8);
            try ce.setVal(&d_xn, 0);
            try ce.setVal(&d_dyn, 1);
            try ce.setVal(&conv_n, 2);
            try ce.setVal(&lw.conv_f_base, 3);
            try ce.setVal(&d_xq, 4);
            try ce.setVal(&d_xs, 5);
            try ce.setVal(&b_i32, 6);
            try ce.setVal(&h_i32, 7);
            try ce.setVal(&conv_grp, 8);
            try ce.launch(.{ N_EMBD / 32, BLOCK, 1 }, .{ 32, 1, 1 });

            try self.encodeQ8Multi(ce, d_xq, d_xs, &.{ lw.gate, lw.up }, &.{ d_g, d_u }, BLOCK);
            try ce.bind(self.kernels.swiglu_q8);
            try ce.setVal(&d_g, 0);
            try ce.setVal(&d_u, 1);
            try ce.setVal(&d_xq, 2);
            try ce.setVal(&d_xs, 3);
            try ce.setVal(&b_i32, 4);
            try ce.setVal(&ff_i32, 5);
            try ce.launch(.{ FF_DIM / 32, BLOCK, 1 }, .{ 32, 1, 1 });

            try self.encodeQ8Gemm(ce, d_xq, d_xs, lw.down, d_tmp, BLOCK);
            {
                var dyn_hi = d_dyn + (2 * CONV_GROUPS) * 4;
                var base_hi = lw.conv_f_base + (2 * N_EMBD) * 2;
                try ce.bind(self.kernels.dyn_conv2_add);
                try ce.setVal(&d_tmp, 0);
                try ce.setVal(&dyn_hi, 1);
                try ce.setVal(&conv_n, 2);
                try ce.setVal(&base_hi, 3);
                try ce.setVal(&d_x, 4);
                try ce.setVal(&b_i32, 5);
                try ce.setVal(&h_i32, 6);
                try ce.setVal(&conv_grp, 7);
                try ce.launch(.{ (BLOCK * N_EMBD + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            }
        }

        // 6. Final RMSNorm on candidate rows 1..7 (`x + N_EMBD`) -> `d_act [7, 2048]` BF16
        {
            var x_cands = d_x + N_EMBD * 4;
            try ce.bind(self.kernels.rms_norm_pack);
            try ce.setVal(&x_cands, 0);
            try ce.setVal(&self.final_norm, 1);
            try ce.setVal(&d_xn, 2);
            try ce.setVal(&d_act, 3);
            try ce.setVal(&null_p, 4);
            try ce.setVal(&null_p, 5);
            try ce.setVal(&d1_i32, 6);
            try ce.setVal(&h_i32, 7);
            try ce.setVal(&self.eps, 8);
            try ce.launch(.{ D1, 1, 1 }, .{ 256, 1, 1 });
        }

        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.gpa);

        // 7. Selector hidden projection on Lane 1: [7, 2048] x [256, 2048] -> sel_h[7, 256]
        // Runs concurrently with HINT 1-bit screened + exact refined `lm_head` on Lane 0!
        const sel_fork: u32 = if (use_plain) @intCast(rec.cmdCount()) else @intCast(g.cmdCount());
        const sel_start: u32 = sel_fork;
        {
            var rank_i32: i32 = RANK;
            try ce.bind(self.kernels.bf16_gemm_small_m);
            try ce.setVal(&d_act, 0);
            try ce.setVal(&self.sel_h_proj, 1);
            try ce.setVal(&d_selh, 2);
            try ce.setVal(&d1_i32, 3);
            try ce.setVal(&rank_i32, 4);
            try ce.setVal(&h_i32, 5);
            try ce.launch(.{ (RANK + 15) / 16, 1, 1 }, .{ 256, 1, 1 });
        }
        const sel_end: u32 = if (use_plain) @intCast(rec.cmdCount()) else @intCast(g.cmdCount());

        // 8. Full-vocab 1-bit screen + exact 0-ULP HINT B256F refine -> top-16 `(id, logit)` rows
        try self.exec.encodeLmHead1bDraftScreenRefine(
            &rec_enc,
            if (use_plain) &rec else null,
            d_act,
            d_fwht_xq,
            d_fwht_xs_bm,
            d_lm_scratch,
            D1,
            DRAFT_LM1B_KMAX,
            DRAFT_LM1B_TMIN,
        );
        {
            var d_cand_logits = d_lm_scratch + hint_mod.CudaHintExecutor.LMHEAD_1B_CAND_LOGITS_OFF;
            var d_cand_ids = d_lm_scratch + hint_mod.CudaHintExecutor.LMHEAD_1B_CAND_IDS_OFF;
            var d_ccnt = d_lm_scratch + hint_mod.CudaHintExecutor.LMHEAD_1B_CCNT_OFF;
            var k_max_i32: i32 = @intCast(DRAFT_LM1B_KMAX);
            var stride_i32: i32 = LP_STRIDE;
            try ce.bind(self.kernels.cand_topk16);
            try ce.setVal(&d_cand_logits, 0);
            try ce.setVal(&d_cand_ids, 1);
            try ce.setVal(&d_ccnt, 2);
            try ce.setVal(&k_max_i32, 3);
            try ce.setVal(&d_lp, 4);
            try ce.setVal(&d1_i32, 5);
            try ce.setVal(&stride_i32, 6);
            try ce.launch(.{ D1, 1, 1 }, .{ 256, 1, 1 });
        }
        const sel_join: u32 = if (use_plain) @intCast(rec.cmdCount()) else @intCast(g.cmdCount());
        try lanes.append(self.gpa, .{
            .fork_before_cmd = sel_fork,
            .start_cmd = sel_start,
            .end_cmd = sel_end,
            .join_before_cmd = sel_join,
            .lane = 1,
            .disable_pdl = false,
        });

        // 9. Candidate selector path walk -> writes 7 draft IDs + confs directly to mapped host!
        {
            var stride_i32: i32 = LP_STRIDE;
            var top_i32: i32 = TOP_K;
            var rank_i32: i32 = RANK;
            var out_ids_dev = self.host_io_dev + HIO_OUT_IDS_OFF;
            var out_conf_dev = self.host_io_dev + HIO_OUT_CONF_OFF;
            try ce.bind(self.kernels.candidate_path);
            try ce.setVal(&d_lp, 0);
            try ce.setVal(&stride_i32, 1);
            try ce.setVal(&top_i32, 2);
            try ce.setVal(&d_selh, 3);
            try ce.setVal(&self.pred_cb_dev, 4);
            try ce.setVal(&self.succ_cb_dev, 5);
            try ce.setVal(&null_p, 6);
            try ce.setVal(&null_p, 7);
            try ce.setVal(&null_p, 8);
            try ce.setVal(&rank_i32, 9);
            try ce.setVal(&anchor_dev, 10);
            try ce.setVal(&d1_i32, 11);
            try ce.setVal(&out_ids_dev, 12);
            try ce.setVal(&out_conf_dev, 13);
            try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
        }

        if (use_plain) {
            self.draft_plain = try self.exec.verify_runner.?.capturePlainGraph(&rec, lanes.items);
            g.deinit();
        } else {
            try g.bakeReplayBatch();
            const set_lanes = lanes.items.len > 0;
            if (set_lanes) try cuda.setNextReplayGraphLanes(self.exec.stream, lanes.items);
            errdefer if (set_lanes) cuda.setNextReplayGraphLanes(self.exec.stream, &.{}) catch {};
            try self.exec.preuploadStreamGraph(&g);
            self.draft_graph = g;
        }
    }

    pub fn prefetchDraftAsync(self: *HintDFlash2Drafter, anchor: i32, pos: usize) void {
        if (self.draft_plain == null and self.draft_graph == null) return;
        if (self.inflight_active) {
            const h_ids = self.hioI32(HIO_OUT_IDS_OFF, D1);
            while (@atomicLoad(i32, &h_ids[D1 - 1], .acquire) < 0) {
                std.atomic.spinLoopHint();
            }
            self.inflight_active = false;
        }
        const h_meta = self.hioI32(HIO_META_OFF, 4);
        const h_ids = self.hioI32(HIO_OUT_IDS_OFF, D1);
        @atomicStore(i32, &h_ids[D1 - 1], -1, .release);
        @atomicStore(i32, &h_meta[0], anchor, .release);
        @atomicStore(i32, &h_meta[1], @intCast(pos), .release);
        @atomicStore(i32, &h_meta[2], @min(self.min_pos, @as(i32, @intCast(pos))), .release);

        if (self.draft_plain != null) {
            self.exec.verify_runner.?.launchAsync(self.draft_plain) catch return;
        } else {
            var cmd = qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc) catch return;
            defer cmd.release();
            var enc = cmd.beginCompute() catch return;
            self.draft_graph.?.replay(&enc, &.{}) catch {
                enc.end();
                return;
            };
            enc.end();
            self.exec.commitAsyncChecked(&cmd) catch return;
        }
        self.inflight_active = true;
        self.inflight_anchor = anchor;
        self.inflight_pos = pos;
    }

    pub fn draft(
        self: *HintDFlash2Drafter,
        anchor: i32,
        pos: usize,
        out_ids: *[D1]i32,
        out_conf: *[D1]f32,
    ) !usize {
        const h_ids = self.hioI32(HIO_OUT_IDS_OFF, D1);
        const h_conf = self.hioF32(HIO_OUT_CONF_OFF, D1);
        const hit = self.inflight_active and self.inflight_anchor == anchor and self.inflight_pos == pos;
        if (hit) {
            self.inflight_active = false;
        } else {
            if (self.inflight_active) {
                while (@atomicLoad(i32, &h_ids[D1 - 1], .acquire) < 0) {
                    std.atomic.spinLoopHint();
                }
                self.inflight_active = false;
            }
            const h_meta = self.hioI32(HIO_META_OFF, 4);
            @atomicStore(i32, &h_ids[D1 - 1], -1, .release);
            @atomicStore(i32, &h_meta[0], anchor, .release);
            @atomicStore(i32, &h_meta[1], @intCast(pos), .release);
            @atomicStore(i32, &h_meta[2], @min(self.min_pos, @as(i32, @intCast(pos))), .release);
            if (self.draft_plain != null) {
                try self.exec.verify_runner.?.launchAsync(self.draft_plain);
            } else {
                var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
                defer cmd.release();
                var enc = try cmd.beginCompute();
                try self.draft_graph.?.replay(&enc, &.{});
                enc.end();
                try self.exec.commitAsyncChecked(&cmd);
            }
        }
        while (@atomicLoad(i32, &h_ids[D1 - 1], .acquire) < 0) {
            std.atomic.spinLoopHint();
        }
        for (0..D1) |i| {
            out_ids[i] = h_ids[i];
            out_conf[i] = h_conf[i];
        }
        return D1;
    }
};
