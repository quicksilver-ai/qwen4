// SPDX-License-Identifier: Apache-2.0
//! Native CUDA DFlash2 block-parallel speculative drafter for Qwen4 35B-A3B
//! (`.basalt` NVFP4 pack) on SM80+/SM120 (Blackwell).
//!
//! Reads the pack's embedded `dflash2` section (`meta.dflash2`) and `mtp/draft_vocab`
//! listed vocabulary, keeps the 242.5 MiB candidate selector codebooks in zero-copy pinned
//! mapped host memory (only ~60 KB read per draft!), repacks the 5-layer Q8_0 projections
//! once at load into contiguous IMMA layout, and executes the entire 5-layer draft +
//! 41K-row `i8p_rows_kernel<7>` head + top-16 logprobs + candidate path walk inside ONE
//! single captured CUDA Graph (`draft_graph`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const cuda = qs.backend.cuda;
const basalt_pack = @import("shared/basalt_pack.zig");
const pack_fs = @import("shared/pack_fs.zig");
const ce_mod = @import("cuda_executor.zig");
const cond_graph = @import("cuda_cond_graph.zig");

const N_EMBD: usize = ce_mod.N_EMBD; // 2048
const N_VOCAB: usize = ce_mod.N_VOCAB; // 248320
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
const LP_SPLITS: usize = 16;
const CTX_RING_ROWS: usize = 1024;
const MAX_COMMIT_CHUNK: usize = 256;
pub const MAX_TAP_ROWS: usize = 2048;

const K_EMBED_ROWS: [:0]const u8 =
    "_ZN6basalt7kernels46_GLOBAL__N__f6888d86_13_iq_kernels_cu_32b16f2c17embed_rows_kernelEiPKhS3_lmPKilPf";
const K_W8A8_QUANT: [:0]const u8 =
    "_ZN6basalt7kernels46_GLOBAL__N__d5bfaef0_13_dense_w8a8_cu_aa93e34520w8a8_quantize_kernelEPKfPaPfii";
const K_I8P_ROWS_7: [:0]const u8 =
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi7EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE";

const Df2Arg = enum(u8) { work };
const Df2Route = enum(u8) { cuda };
const Df2Scalars = struct { bytes: u64 };
const Df2Enc = ce_mod.CudaEnc(Df2Route);

const CUDA_DF2_KERNELS = [_][:0]const u8{
    "df2_repack_q8_0",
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
    "df2_gqa_window_attn_q8",
    "df2_gqa_window_attn_part",
    "df2_gqa_window_attn_mma",
    "df2_gqa_window_attn_merge_q8",
    "df2_head_topk16_i8p",
    "df2_head_topk16_merge",
    "df2_row_logprobs_topk16",
    "df2_logprobs_part",
    "df2_logprobs_merge",
    "df2_candidate_path",
    K_EMBED_ROWS,
    K_W8A8_QUANT,
    K_I8P_ROWS_7,
};

fn validateDf2Dims(
    f: *const qs.op_contract.Facts(Df2Arg),
    s: Df2Scalars,
) qs.op_contract.Error!qs.op_contract.Need(Df2Arg, void) {
    const wf = f.get(.work) orelse return error.InvalidShape;
    if (wf.ndim != 1 or s.bytes == 0 or s.bytes > std.math.maxInt(i64)) return error.InvalidShape;
    if (@as(u64, @intCast(wf.shape[0])) < s.bytes) return error.InvalidShape;
    return .{ .dims = {}, .elems = .init(.{ .work = s.bytes }) };
}

const CUDA_DF2_CONTRACT: qs.op_contract.OpContract(Df2Arg, Df2Route, Df2Scalars, void) = .{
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
    .kernels = .init(.{ .cuda = &CUDA_DF2_KERNELS }),
    .dims = validateDf2Dims,
};

fn validateDf2Contract(work_raw: *anyopaque, bytes: usize) qs.Error!qs.op_contract.Validated(Df2Route, void) {
    if (bytes == 0 or bytes > std.math.maxInt(i64)) return qs.Error.InvalidShape;
    const facts: qs.op_contract.Facts(Df2Arg) = .init(.{
        .work = .{
            .dtype = .uint8,
            .ndim = 1,
            .shape = .{ @intCast(bytes), 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .buffer_id = @intFromPtr(work_raw),
            .byte_offset = 0,
        },
    });
    return qs.op_contract.validate(&CUDA_DF2_CONTRACT, .cuda, &facts, .{ .bytes = @intCast(bytes) }) catch
        return qs.Error.InvalidShape;
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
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
    repack_q8_0: qs.Pipeline,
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
    gqa_window_attn_q8: qs.Pipeline,
    gqa_window_attn_part: qs.Pipeline,
    gqa_window_attn_mma: qs.Pipeline,
    gqa_window_attn_merge_q8: qs.Pipeline,
    head_topk16_i8p: qs.Pipeline,
    head_topk16_merge: qs.Pipeline,
    row_logprobs_topk16: qs.Pipeline,
    logprobs_part: qs.Pipeline,
    logprobs_merge: qs.Pipeline,
    candidate_path: qs.Pipeline,
    embed_rows: qs.Pipeline,
    w8a8_quant: qs.Pipeline,
    i8p_rows_7: qs.Pipeline,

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

        const iq_bytes = try cache.get("iq_kernels.cubin");
        const w8_bytes = try cache.get("dense_w8a8.cubin");
        const i8p_bytes = try cache.get("i8p_head.cubin");

        return .{
            .repack_q8_0 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_repack_q8_0", plain, vr_opt),
            .copy_tap_rows = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_copy_tap_rows", pdl, vr_opt),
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
            .gqa_window_attn_q8 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_gqa_window_attn_q8", pdl, vr_opt),
            .gqa_window_attn_part = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_gqa_window_attn_part", pdl, vr_opt),
            .gqa_window_attn_mma = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_gqa_window_attn_mma", pdl, vr_opt),
            .gqa_window_attn_merge_q8 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_gqa_window_attn_merge_q8", pdl, vr_opt),
            .head_topk16_i8p = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_head_topk16_i8p", pdl, vr_opt),
            .head_topk16_merge = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_head_topk16_merge", pdl, vr_opt),
            .row_logprobs_topk16 = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_row_logprobs_topk16", pdl, vr_opt),
            .logprobs_part = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_logprobs_part", pdl, vr_opt),
            .logprobs_merge = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_logprobs_merge", pdl, vr_opt),
            .candidate_path = try loadFromFile(dev, df2_bytes, &loaded, gpa, "dflash2.cubin", "df2_candidate_path", pdl, vr_opt),
            .embed_rows = try loadFromFile(dev, iq_bytes, &loaded, gpa, "iq_kernels.cubin", K_EMBED_ROWS, plain, vr_opt),
            .w8a8_quant = try loadFromFile(dev, w8_bytes, &loaded, gpa, "dense_w8a8.cubin", K_W8A8_QUANT, pdl, vr_opt),
            .i8p_rows_7 = try loadFromFile(dev, i8p_bytes, &loaded, gpa, "i8p_head.cubin", K_I8P_ROWS_7, pdl, vr_opt),
        };
    }

    fn deinit(self: *Kernels) void {
        self.repack_q8_0.deinit();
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
        self.gqa_window_attn_q8.deinit();
        self.gqa_window_attn_part.deinit();
        self.gqa_window_attn_mma.deinit();
        self.gqa_window_attn_merge_q8.deinit();
        self.head_topk16_i8p.deinit();
        self.head_topk16_merge.deinit();
        self.row_logprobs_topk16.deinit();
        self.logprobs_part.deinit();
        self.logprobs_merge.deinit();
        self.candidate_path.deinit();
        self.embed_rows.deinit();
        self.w8a8_quant.deinit();
        self.i8p_rows_7.deinit();
    }
};

const WorkOffs = struct {
    meta_dev: usize = 0, // [0]=anchor, [1]=pos, [2]=min_pos, [3]=commit_pos
    mask_x: usize = 0, // [D1, 2048] f32
    x: usize = 0, // [B, 2048] f32
    xn: usize = 0, // [B, 2048] f32
    act_bf16: usize = 0, // [B, 2048] u16
    xq: usize = 0, // max(MAX_COMMIT_CHUNK * 10240, B * FF_DIM) i8
    xs: usize = 0, // max(MAX_COMMIT_CHUNK * 320, B * 192) f16
    dyn: usize = 0, // [B, 512] f32
    q: usize = 0, // [B, 2048] f32
    k: usize = 0, // [MAX_COMMIT_CHUNK, 256] f32
    v: usize = 0, // [MAX_COMMIT_CHUNK, 256] f32
    q_h: usize = 0, // [B, 2048] f16
    tmp: usize = 0, // [MAX_COMMIT_CHUNK, 2048] f32
    g: usize = 0, // [B, 6144] f32
    u: usize = 0, // [B, 6144] f32
    sel_h: usize = 0, // [D1, 256] f32
    w8a8_x: usize = 0, // [D1, 2048] i8
    w8a8_s: usize = 0, // [D1] f32
    logits: usize = 0, // [D1, nv_padded] f32
    lp_rows: usize = 0, // [D1, LP_STRIDE] f32
    attn_part_o: usize = 0, // [B, Hq, ATTN_SPLITS, HEAD_DIM] f32
    attn_part_ml: usize = 0, // [B, Hq, ATTN_SPLITS, 2] f32
    lp_part_v: usize = 0, // [D1, LP_SPLITS, TOP_K] f32
    lp_part_id: usize = 0, // [D1, LP_SPLITS, TOP_K] i32
    lp_part_ms: usize = 0, // [D1, LP_SPLITS, 2] f32
    total: usize = 0,

    fn compute(nv_padded: usize) WorkOffs {
        var o: WorkOffs = .{};
        var cur: usize = 0;
        const take = struct {
            fn f(c: *usize, bytes: usize) usize {
                const base = alignUp(c.*, 256);
                c.* = base + bytes;
                return base;
            }
        }.f;
        o.meta_dev = take(&cur, 64);
        o.mask_x = take(&cur, D1 * N_EMBD * 4);
        o.x = take(&cur, BLOCK * N_EMBD * 4);
        o.xn = take(&cur, BLOCK * N_EMBD * 4);
        o.act_bf16 = take(&cur, BLOCK * N_EMBD * 2);
        const xq_n: usize = @max(MAX_COMMIT_CHUNK * N_TAPS * N_EMBD, BLOCK * FF_DIM);
        const xs_n: usize = @max(MAX_COMMIT_CHUNK * (N_TAPS * N_EMBD / 32), BLOCK * (FF_DIM / 32));
        o.xq = take(&cur, xq_n);
        o.xs = take(&cur, xs_n * 2);
        o.dyn = take(&cur, BLOCK * CONV_OUT * 4);
        o.q = take(&cur, BLOCK * N_EMBD * 4);
        o.k = take(&cur, MAX_COMMIT_CHUNK * KV_DIM * 4);
        o.v = take(&cur, MAX_COMMIT_CHUNK * KV_DIM * 4);
        o.q_h = take(&cur, BLOCK * N_EMBD * 2);
        o.tmp = take(&cur, MAX_COMMIT_CHUNK * N_EMBD * 4);
        o.g = take(&cur, BLOCK * FF_DIM * 4);
        o.u = take(&cur, BLOCK * FF_DIM * 4);
        o.sel_h = take(&cur, D1 * RANK * 4);
        o.w8a8_x = take(&cur, D1 * N_EMBD);
        o.w8a8_s = take(&cur, D1 * 4);
        o.logits = take(&cur, D1 * nv_padded * 4);
        o.lp_rows = take(&cur, D1 * LP_STRIDE * 4);
        o.attn_part_o = take(&cur, BLOCK * H_Q * ATTN_SPLITS * HEAD_DIM * 4);
        o.attn_part_ml = take(&cur, BLOCK * H_Q * ATTN_SPLITS * 2 * 4);
        o.lp_part_v = take(&cur, D1 * LP_SPLITS * TOP_K * 4);
        o.lp_part_id = take(&cur, D1 * LP_SPLITS * TOP_K * 4);
        o.lp_part_ms = take(&cur, D1 * LP_SPLITS * 2 * 4);
        o.total = alignUp(cur, 4096);
        return o;
    }
};

fn readExactAt(fd: c_int, off: u64, dst: []u8) !void {
    try pack_fs.readFdAt(fd, off, dst);
}

pub const DFlash2Drafter = struct {
    gpa: Allocator,
    exec: *ce_mod.CudaExecutor,
    kernels: Kernels,

    window: u32,
    cap: u32,
    mask_token_id: i32,
    eps: f32,
    log_theta: f32,
    target_layers: [N_TAPS]u32,

    bf16_buf: qs.Buffer,
    codebook_host_buf: qs.Buffer,
    codebook_short_buf: ?qs.Buffer = null,
    q8_codes_buf: qs.Buffer,
    q8_scales_buf: qs.Buffer,
    kv_ring_buf: qs.Buffer,
    tap_buf: qs.Buffer,
    work_buf: qs.Buffer,
    dvocab_buf: ?qs.Buffer = null,
    host_io_buf: qs.Buffer,

    fc: Q8Mat = .{},
    hidden_norm: u64 = 0,
    final_norm: u64 = 0,
    sel_h_proj: u64 = 0,
    pred_cb_dev: u64 = 0,
    succ_cb_dev: u64 = 0,
    col_of_dev: u64 = 0,
    pred_short_dev: u64 = 0,
    succ_short_dev: u64 = 0,
    layers: [N_LAYERS]LayerWeights = @splat(.{}),
    k_rings: [N_LAYERS]u64 = @splat(0),
    v_rings: [N_LAYERS]u64 = @splat(0),
    tap_base: u64 = 0,
    work_base: u64 = 0,
    dvocab_base: u64 = 0,
    wo: WorkOffs = .{},

    n_base_vocab: usize = 0,
    nv_scored: usize = N_VOCAB,
    scored_flags: []u8 = &.{},
    ctx_ring: [CTX_RING_ROWS]i32 = @splat(-1),
    ctx_at: usize = 0,
    ctx_sent: usize = 0,

    host_io_dev: u64 = 0,
    min_pos: i32 = std.math.maxInt(i32),
    draft_graph: ?qs.ReplayGraph = null,
    commit_graphs: [BLOCK]?qs.ReplayGraph = @splat(null),
    draft_plain: cond_graph.CUgraphExec = null,
    commit_plain: [BLOCK]cond_graph.CUgraphExec = @splat(null),
    inflight_active: bool = false,
    inflight_anchor: i32 = -1,
    inflight_pos: usize = 0,

    const HIO_TOTAL: usize = 4096;
    const HIO_META_OFF: usize = 0; // [0]=anchor, [1]=pos, [2]=min_pos
    const HIO_CPOS_OFF: usize = 64; // [0]=commit_pos
    const HIO_OUT_IDS_OFF: usize = 256;
    const HIO_OUT_CONF_OFF: usize = 512;

    pub fn isSupported(df: basalt_pack.ValidatedDFlash2Pack) bool {
        return df.layers == N_LAYERS and
            df.block == BLOCK and
            df.heads == H_Q and
            df.kv_heads == H_KV and
            df.head_dim == HEAD_DIM and
            df.ff == FF_DIM and
            df.conv_group == CONV_GROUP and
            df.rank == RANK and
            df.top_k == TOP_K and
            df.target_layers.len == N_TAPS;
    }

    pub fn init(gpa: Allocator, exec: *ce_mod.CudaExecutor, cubin_dir: []const u8) !DFlash2Drafter {
        const df = exec.pack.dflash2 orelse return error.UnsupportedPack;
        if (!isSupported(df)) return error.UnsupportedPack;

        const vr_opt: ?*cond_graph.CondGraphRunner = if (exec.verify_runner) |*vr| vr else null;
        var kernels = try Kernels.init(exec.dev, gpa, cubin_dir, vr_opt);
        errdefer kernels.deinit();

        // 1. Listed draft vocabulary (`mtp/draft_vocab` base ascending tier + 1024 context ring)
        var n_base: usize = 0;
        var nv_scored: usize = N_VOCAB;
        var dvocab_buf: ?qs.Buffer = null;
        errdefer if (dvocab_buf) |*b| b.deinit();
        var dvocab_base: u64 = 0;
        var scored_flags: []u8 = &.{};
        errdefer if (scored_flags.len > 0) gpa.free(scored_flags);
        var base_ids_owned: []i32 = &.{};
        defer if (base_ids_owned.len > 0) gpa.free(base_ids_owned);

        if (df.draft_vocab) |dv| {
            const raw_n = @as(usize, @intCast(dv.bytes)) / 4;
            const raw_ids = try gpa.alloc(i32, raw_n);
            defer gpa.free(raw_ids);
            try readExactAt(exec.model_fd, dv.offset, std.mem.sliceAsBytes(raw_ids));
            var base_n: usize = 0;
            while (base_n < raw_n) : (base_n += 1) {
                const t = raw_ids[base_n];
                if (t < 0 or t >= @as(i32, @intCast(N_VOCAB))) break;
                if (base_n > 0 and t <= raw_ids[base_n - 1]) break;
            }
            if (base_n >= TOP_K and base_n + CTX_RING_ROWS <= N_VOCAB) {
                n_base = base_n;
                nv_scored = alignUp(n_base + CTX_RING_ROWS, 128);
                scored_flags = try gpa.alloc(u8, N_VOCAB);
                @memset(scored_flags, 0);
                for (raw_ids[0..n_base]) |tid| scored_flags[@intCast(tid)] = 1;
                base_ids_owned = try gpa.dupe(i32, raw_ids[0..n_base]);

                const host_map = try gpa.alloc(i32, nv_scored);
                defer gpa.free(host_map);
                @memcpy(host_map[0..n_base], raw_ids[0..n_base]);
                @memset(host_map[n_base..], -1);

                var db = try qs.Buffer.allocDomainWithHoldContext(exec.dev, nv_scored * 4, .device_local, exec.hc);
                errdefer db.deinit();
                try db.copyFromHost(exec.stream, 0, std.mem.sliceAsBytes(host_map));
                dvocab_base = try cuda.bufferDeviceAddress(db);
                dvocab_buf = db;
            }
        }

        // 2. Partition tensors: small BF16 (VRAM), selector codebooks (pinned mapped host), Q8_0 (repacked VRAM)
        var bf16_total: usize = 0;
        var q8_codes_total: usize = 0;
        var q8_scales_total: usize = 0;
        var max_q8_raw: usize = 0;

        const pred_t = df.pred_codebook;
        const succ_t = df.succ_codebook;

        const addBf16 = struct {
            fn f(tot: *usize, t: basalt_pack.Tensor) void {
                tot.* = alignUp(tot.*, 256) + @as(usize, @intCast(t.data.bytes));
            }
        }.f;
        const addQ8 = struct {
            fn f(codes: *usize, scales: *usize, max_raw: *usize, t: basalt_pack.Tensor) void {
                const n_el: usize = @as(usize, @intCast(t.rows)) * @as(usize, @intCast(t.cols));
                codes.* = alignUp(codes.*, 256) + n_el;
                scales.* = alignUp(scales.*, 256) + (n_el / 32) * 2;
                max_raw.* = @max(max_raw.*, @as(usize, @intCast(t.data.bytes)));
            }
        }.f;

        addQ8(&q8_codes_total, &q8_scales_total, &max_q8_raw, df.fc);
        addBf16(&bf16_total, df.hidden_norm);
        addBf16(&bf16_total, df.final_norm);
        addBf16(&bf16_total, df.sel_h_proj);
        for (df.layer_weights) |lw| {
            addBf16(&bf16_total, lw.input_ln);
            addBf16(&bf16_total, lw.post_ln);
            addBf16(&bf16_total, lw.q_norm);
            addBf16(&bf16_total, lw.k_norm);
            addBf16(&bf16_total, lw.conv_a_base);
            addBf16(&bf16_total, lw.conv_a_proj);
            addBf16(&bf16_total, lw.conv_f_base);
            addBf16(&bf16_total, lw.conv_f_proj);
            addQ8(&q8_codes_total, &q8_scales_total, &max_q8_raw, lw.q);
            addQ8(&q8_codes_total, &q8_scales_total, &max_q8_raw, lw.k);
            addQ8(&q8_codes_total, &q8_scales_total, &max_q8_raw, lw.v);
            addQ8(&q8_codes_total, &q8_scales_total, &max_q8_raw, lw.o);
            addQ8(&q8_codes_total, &q8_scales_total, &max_q8_raw, lw.gate);
            addQ8(&q8_codes_total, &q8_scales_total, &max_q8_raw, lw.up);
            addQ8(&q8_codes_total, &q8_scales_total, &max_q8_raw, lw.down);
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

        const pred_bytes: usize = @intCast(pred_t.data.bytes);
        const succ_bytes: usize = @intCast(succ_t.data.bytes);
        const pred_off: usize = 0;
        const succ_off: usize = alignUp(pred_bytes, 256);
        const cb_bytes = alignUp(succ_off + succ_bytes, 4096);
        var codebook_host_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, cb_bytes, .host_pinned, exec.hc);
        errdefer codebook_host_buf.deinit();
        const cb_host_slice = codebook_host_buf.sliceAs(u8, cb_bytes).?;
        try readExactAt(exec.model_fd, pred_t.data.offset, cb_host_slice[pred_off .. pred_off + pred_bytes]);
        try readExactAt(exec.model_fd, succ_t.data.offset, cb_host_slice[succ_off .. succ_off + succ_bytes]);
        const cb_dev_base = try cuda.bufferDeviceAddress(codebook_host_buf);

        // Shortlist the listed draft_vocab codebook rows into VRAM (~40 MiB) so candidate_path reads VRAM (1.5 TB/s) instead of PCIe!
        var codebook_short_buf: ?qs.Buffer = null;
        errdefer if (codebook_short_buf) |*b| b.deinit();
        var col_of_dev: u64 = 0;
        var pred_short_dev: u64 = 0;
        var succ_short_dev: u64 = 0;
        var short_total: usize = 0;
        if (n_base > 0 and base_ids_owned.len == n_base) {
            const row_b: usize = RANK * 2;
            const col_of_bytes: usize = alignUp(N_VOCAB * 4, 256);
            const table_short_bytes: usize = alignUp(n_base * row_b, 256);
            short_total = alignUp(col_of_bytes + 2 * table_short_bytes, 4096);
            const stage = try gpa.alloc(u8, short_total);
            defer gpa.free(stage);
            @memset(stage, 0);
            const col_of_i32 = std.mem.bytesAsSlice(i32, stage[0 .. N_VOCAB * 4]);
            @memset(col_of_i32, -1);
            const pred_dst = stage[col_of_bytes .. col_of_bytes + n_base * row_b];
            const succ_dst = stage[col_of_bytes + table_short_bytes .. col_of_bytes + table_short_bytes + n_base * row_b];
            for (base_ids_owned, 0..) |tid, ci| {
                const tu: usize = @intCast(tid);
                col_of_i32[tu] = @intCast(ci);
                @memcpy(pred_dst[ci * row_b ..][0..row_b], cb_host_slice[pred_off + tu * row_b ..][0..row_b]);
                @memcpy(succ_dst[ci * row_b ..][0..row_b], cb_host_slice[succ_off + tu * row_b ..][0..row_b]);
            }
            var sb = try qs.Buffer.allocDomainWithHoldContext(exec.dev, short_total, .device_local, exec.hc);
            errdefer sb.deinit();
            try sb.copyFromHost(exec.stream, 0, stage);
            const sbase = try cuda.bufferDeviceAddress(sb);
            col_of_dev = sbase;
            pred_short_dev = sbase + col_of_bytes;
            succ_short_dev = sbase + col_of_bytes + table_short_bytes;
            codebook_short_buf = sb;
        }

        const wo = WorkOffs.compute(nv_scored);
        var work_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, wo.total, .device_local, exec.hc);
        errdefer work_buf.deinit();
        const work_base = try cuda.bufferDeviceAddress(work_buf);
        const ticket = try validateDf2Contract(work_buf.raw, wo.total);

        const bf16_host = try gpa.alloc(u8, bf16_total);
        defer gpa.free(bf16_host);
        @memset(bf16_host, 0);

        const q8_stage_host = try gpa.alloc(u8, max_q8_raw);
        defer gpa.free(q8_stage_host);
        var q8_stage_dev = try qs.Buffer.allocDomainWithHoldContext(exec.dev, alignUp(max_q8_raw, 4096), .device_local, exec.hc);
        defer q8_stage_dev.deinit();
        const q8_stage_ptr = try cuda.bufferDeviceAddress(q8_stage_dev);

        const bf16_base = try cuda.bufferDeviceAddress(bf16_buf);
        const q8c_base = try cuda.bufferDeviceAddress(q8_codes_buf);
        const q8s_base = try cuda.bufferDeviceAddress(q8_scales_buf);

        var bf16_cur: usize = 0;
        var q8c_cur: usize = 0;
        var q8s_cur: usize = 0;

        const LoadCtx = struct {
            fd: c_int,
            exec: *ce_mod.CudaExecutor,
            repack: qs.Pipeline,
            ticket: qs.op_contract.Validated(Df2Route, void),
            bf16_host: []u8,
            bf16_base: u64,
            bf16_cur: *usize,
            q8_stage_host: []u8,
            q8_stage_dev: qs.Buffer,
            q8_stage_ptr: u64,
            q8c_base: u64,
            q8c_cur: *usize,
            q8s_base: u64,
            q8s_cur: *usize,

            fn loadBf16(self: @This(), t: basalt_pack.Tensor) !u64 {
                if (t.form != .bf16) return error.InvalidPack;
                const off = alignUp(self.bf16_cur.*, 256);
                const len: usize = @intCast(t.data.bytes);
                try readExactAt(self.fd, t.data.offset, self.bf16_host[off .. off + len]);
                self.bf16_cur.* = off + len;
                return self.bf16_base + off;
            }

            fn loadQ8(self: @This(), t: basalt_pack.Tensor) !Q8Mat {
                if (t.form != .q8_0) return error.InvalidPack;
                const len: usize = @intCast(t.data.bytes);
                try readExactAt(self.fd, t.data.offset, self.q8_stage_host[0..len]);
                try self.q8_stage_dev.copyFromHost(self.exec.stream, 0, self.q8_stage_host[0..len]);
                const n_rows: usize = @intCast(t.rows);
                const n_cols: usize = @intCast(t.cols);
                const c_off = alignUp(self.q8c_cur.*, 256);
                const s_off = alignUp(self.q8s_cur.*, 256);
                const c_ptr = self.q8c_base + c_off;
                const s_ptr = self.q8s_base + s_off;
                self.q8c_cur.* = c_off + n_rows * n_cols;
                self.q8s_cur.* = s_off + (n_rows * n_cols / 32) * 2;

                var cb = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
                defer cb.release();
                var enc = try cb.beginCompute();
                const ce = Df2Enc.init(&enc, self.ticket);
                var n_i32: i32 = @intCast(n_rows);
                var k_i32: i32 = @intCast(n_cols);
                var src_p = self.q8_stage_ptr;
                var dst_c = c_ptr;
                var dst_s = s_ptr;
                try ce.bind(self.repack);
                try ce.setVal(&src_p, 0);
                try ce.setVal(&dst_c, 1);
                try ce.setVal(&dst_s, 2);
                try ce.setVal(&n_i32, 3);
                try ce.setVal(&k_i32, 4);
                try ce.launch(.{ @intCast(n_rows), @intCast(n_cols / 32), 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();

                return .{ .codes = c_ptr, .scales = s_ptr, .rows = n_i32, .cols = k_i32 };
            }
        };

        const lctx: LoadCtx = .{
            .fd = exec.model_fd,
            .exec = exec,
            .repack = kernels.repack_q8_0,
            .ticket = ticket,
            .bf16_host = bf16_host,
            .bf16_base = bf16_base,
            .bf16_cur = &bf16_cur,
            .q8_stage_host = q8_stage_host,
            .q8_stage_dev = q8_stage_dev,
            .q8_stage_ptr = q8_stage_ptr,
            .q8c_base = q8c_base,
            .q8c_cur = &q8c_cur,
            .q8s_base = q8s_base,
            .q8s_cur = &q8s_cur,
        };

        const fc = try lctx.loadQ8(df.fc);
        const hidden_norm = try lctx.loadBf16(df.hidden_norm);
        const final_norm = try lctx.loadBf16(df.final_norm);
        const sel_h_proj = try lctx.loadBf16(df.sel_h_proj);

        var layers: [N_LAYERS]LayerWeights = @splat(.{});
        for (0..N_LAYERS) |l| {
            const lw = df.layer_weights[l];
            layers[l] = .{
                .input_ln = try lctx.loadBf16(lw.input_ln),
                .post_ln = try lctx.loadBf16(lw.post_ln),
                .q_norm = try lctx.loadBf16(lw.q_norm),
                .k_norm = try lctx.loadBf16(lw.k_norm),
                .conv_a_base = try lctx.loadBf16(lw.conv_a_base),
                .conv_a_proj = try lctx.loadBf16(lw.conv_a_proj),
                .conv_f_base = try lctx.loadBf16(lw.conv_f_base),
                .conv_f_proj = try lctx.loadBf16(lw.conv_f_proj),
                .q = try lctx.loadQ8(lw.q),
                .k = try lctx.loadQ8(lw.k),
                .v = try lctx.loadQ8(lw.v),
                .o = try lctx.loadQ8(lw.o),
                .gate = try lctx.loadQ8(lw.gate),
                .up = try lctx.loadQ8(lw.up),
                .down = try lctx.loadQ8(lw.down),
            };
        }
        try bf16_buf.copyFromHost(exec.stream, 0, bf16_host);

        // 3. Allocate KV rings (`cap = window + 64`), taps buffer, and mapped host IO
        const cap: u32 = df.window + 64;
        const one_ring_bytes: usize = alignUp(@as(usize, cap) * KV_DIM * 2, 256);
        var kv_ring_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, N_LAYERS * 2 * one_ring_bytes, .device_local, exec.hc);
        errdefer kv_ring_buf.deinit();
        const kv_base = try cuda.bufferDeviceAddress(kv_ring_buf);
        var k_rings: [N_LAYERS]u64 = undefined;
        var v_rings: [N_LAYERS]u64 = undefined;
        for (0..N_LAYERS) |l| {
            k_rings[l] = kv_base + (2 * l) * one_ring_bytes;
            v_rings[l] = kv_base + (2 * l + 1) * one_ring_bytes;
        }

        const tap_bytes = MAX_TAP_ROWS * N_TAPS * N_EMBD * 4;
        var tap_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, tap_bytes, .device_local, exec.hc);
        errdefer tap_buf.deinit();
        const tap_base = try cuda.bufferDeviceAddress(tap_buf);

        var host_io_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, HIO_TOTAL, .host_pinned, exec.hc);
        errdefer host_io_buf.deinit();
        @memset(host_io_buf.sliceAs(u8, HIO_TOTAL).?, 0);
        const host_io_dev = try cuda.bufferDeviceAddress(host_io_buf);

        var t_layers: [N_TAPS]u32 = undefined;
        @memcpy(&t_layers, df.target_layers[0..N_TAPS]);

        var self: DFlash2Drafter = .{
            .gpa = gpa,
            .exec = exec,
            .kernels = kernels,
            .window = df.window,
            .cap = cap,
            .mask_token_id = df.mask_token_id,
            .eps = df.eps,
            .log_theta = @log(df.rope_theta),
            .target_layers = t_layers,
            .bf16_buf = bf16_buf,
            .codebook_host_buf = codebook_host_buf,
            .codebook_short_buf = codebook_short_buf,
            .q8_codes_buf = q8_codes_buf,
            .q8_scales_buf = q8_scales_buf,
            .kv_ring_buf = kv_ring_buf,
            .tap_buf = tap_buf,
            .work_buf = work_buf,
            .dvocab_buf = dvocab_buf,
            .host_io_buf = host_io_buf,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .final_norm = final_norm,
            .sel_h_proj = sel_h_proj,
            .pred_cb_dev = cb_dev_base + pred_off,
            .succ_cb_dev = cb_dev_base + succ_off,
            .col_of_dev = col_of_dev,
            .pred_short_dev = pred_short_dev,
            .succ_short_dev = succ_short_dev,
            .layers = layers,
            .k_rings = k_rings,
            .v_rings = v_rings,
            .tap_base = tap_base,
            .work_base = work_base,
            .dvocab_base = dvocab_base,
            .wo = wo,
            .n_base_vocab = n_base,
            .nv_scored = nv_scored,
            .scored_flags = scored_flags,
            .host_io_dev = host_io_dev,
        };

        try self.initMaskEmbeddings();
        try cuda.streamSynchronize(exec.stream);
        try self.captureDraftGraph();
        try self.captureCommitGraphs();

        std.log.info(
            "qwen4 cuda dflash2: loaded 5-layer block drafter (block={d}, window={d}, listed_vocab={d}, vram={d:.1} MiB, shortlist={d:.1} MiB)",
            .{
                BLOCK,
                df.window,
                n_base,
                @as(f64, @floatFromInt(bf16_total + q8_codes_total + q8_scales_total + short_total + N_LAYERS * 2 * one_ring_bytes + tap_bytes + wo.total)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(short_total)) / (1024.0 * 1024.0),
            },
        );
        return self;
    }

    pub fn deinit(self: *DFlash2Drafter) void {
        if (self.exec.verify_runner) |*vr| {
            vr.syncIfBusy() catch {};
            for (&self.commit_plain) |*cp| {
                vr.destroyExec(cp.*);
                cp.* = null;
            }
            vr.destroyExec(self.draft_plain);
            self.draft_plain = null;
        }
        for (&self.commit_graphs) |*cg| {
            if (cg.*) |*g| g.deinit();
        }
        if (self.draft_graph) |*g| g.deinit();
        if (self.scored_flags.len > 0) self.gpa.free(self.scored_flags);
        if (self.dvocab_buf) |*b| b.deinit();
        self.host_io_buf.deinit();
        self.work_buf.deinit();
        self.tap_buf.deinit();
        self.kv_ring_buf.deinit();
        self.q8_scales_buf.deinit();
        self.q8_codes_buf.deinit();
        if (self.codebook_short_buf) |*b| b.deinit();
        self.codebook_host_buf.deinit();
        self.bf16_buf.deinit();
        self.kernels.deinit();
    }

    fn wptr(self: *const DFlash2Drafter, off: usize) u64 {
        return self.work_base + off;
    }

    fn hioI32(self: *const DFlash2Drafter, off: usize, len: usize) []i32 {
        return self.host_io_buf.sliceAs(i32, HIO_TOTAL / 4).?[off / 4 ..][0..len];
    }

    fn hioF32(self: *const DFlash2Drafter, off: usize, len: usize) []f32 {
        return self.host_io_buf.sliceAs(f32, HIO_TOTAL / 4).?[off / 4 ..][0..len];
    }

    pub fn tapSlotForLayer(self: *const DFlash2Drafter, l: usize) ?u32 {
        for (self.target_layers, 0..) |tl, k| {
            if (tl + 1 == l) return @intCast(k);
        }
        return null;
    }

    pub fn resetSequence(self: *DFlash2Drafter) void {
        if (self.inflight_active) {
            const h_ids = self.hioI32(HIO_OUT_IDS_OFF, D1);
            while (@atomicLoad(i32, &h_ids[D1 - 1], .acquire) < 0) {
                std.atomic.spinLoopHint();
            }
            self.inflight_active = false;
        }
        self.min_pos = std.math.maxInt(i32);
    }

    pub fn notePrompt(self: *DFlash2Drafter, tokens: []const i32) void {
        if (self.scored_flags.len == 0 or tokens.len == 0) return;
        const nv: i32 = @intCast(self.scored_flags.len);
        // Walk backwards across the ENTIRE prompt collecting up to `CTX_RING_ROWS` distinct
        // tokens NOT already in `base_vocab` (matching Basalt `dflash2_vocab.hpp:note_prompt`),
        // then admit them in prompt order!
        var from: usize = 0;
        var distinct: usize = 0;
        var i: usize = tokens.len;
        while (i > 0) {
            i -= 1;
            const t = tokens[i];
            if (t < 0 or t >= nv) continue;
            const idx: usize = @intCast(t);
            if (self.scored_flags[idx] != 0) continue;
            if (distinct == CTX_RING_ROWS) {
                from = i + 1;
                break;
            }
            self.scored_flags[idx] = 3;
            distinct += 1;
        }
        for (tokens[from..]) |t| {
            if (t < 0 or t >= nv) continue;
            const idx: usize = @intCast(t);
            if (self.scored_flags[idx] != 3) continue;
            self.scored_flags[idx] = 0;
            self.noteToken(t);
        }
    }

    pub fn noteToken(self: *DFlash2Drafter, t: i32) void {
        if (self.scored_flags.len == 0) return;
        if (t < 0 or t >= @as(i32, @intCast(N_VOCAB))) return;
        const idx: usize = @intCast(t);
        if (self.scored_flags[idx] != 0) return;
        const slot = self.ctx_at % CTX_RING_ROWS;
        const old = self.ctx_ring[slot];
        if (old >= 0 and old < @as(i32, @intCast(N_VOCAB))) {
            if (self.scored_flags[@intCast(old)] == 2) self.scored_flags[@intCast(old)] = 0;
        }
        self.ctx_ring[slot] = t;
        self.scored_flags[idx] = 2;
        self.ctx_at += 1;
    }

    fn syncVocabRing(self: *DFlash2Drafter) !void {
        const db = self.dvocab_buf orelse return;
        if (self.ctx_sent == self.ctx_at) return;
        const n = @min(self.ctx_at - self.ctx_sent, CTX_RING_ROWS);
        const first = (self.ctx_at - n) % CTX_RING_ROWS;
        const n1 = @min(n, CTX_RING_ROWS - first);
        try db.copyFromHost(
            self.exec.stream,
            (self.n_base_vocab + first) * 4,
            std.mem.sliceAsBytes(self.ctx_ring[first .. first + n1]),
        );
        if (n > n1) {
            const n2 = n - n1;
            try db.copyFromHost(
                self.exec.stream,
                self.n_base_vocab * 4,
                std.mem.sliceAsBytes(self.ctx_ring[0..n2]),
            );
        }
        // Synchronize `self.exec.stream` before `verify_runner.run_stream` reads updated `dvocab_buf`.
        try cuda.streamSynchronize(self.exec.stream);
        self.ctx_sent = self.ctx_at;
    }

    fn initMaskEmbeddings(self: *DFlash2Drafter) !void {
        var mask_ids: [D1]i32 = @splat(self.mask_token_id);
        try self.work_buf.copyFromHost(self.exec.stream, self.wo.meta_dev, std.mem.sliceAsBytes(&mask_ids));
        const ticket = try validateDf2Contract(self.work_buf.raw, self.wo.total);
        var cb = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
        defer cb.release();
        var enc = try cb.beginCompute();
        const ce = Df2Enc.init(&enc, ticket);
        var n_type: i32 = ce_mod.NATIVE_TYPE_Q8_0;
        var emb_ptr: u64 = try cuda.bufferDeviceAddress(self.exec.emb_buf);
        var hot_ptr: u64 = try cuda.bufferDeviceAddress(self.exec.emb_hot_buf);
        var hot_rows: u64 = ce_mod.EMB_HOT_ROWS;
        var row_bytes: usize = ce_mod.Q8_0_ROW_BYTES_2048;
        var ids_ptr: u64 = self.wptr(self.wo.meta_dev);
        var n_embd: i64 = N_EMBD;
        var dst_ptr: u64 = self.wptr(self.wo.mask_x);
        try ce.bind(self.kernels.embed_rows);
        try ce.setVal(&n_type, 0);
        try ce.setVal(&emb_ptr, 1);
        try ce.setVal(&hot_ptr, 2);
        try ce.setVal(&hot_rows, 3);
        try ce.setVal(&row_bytes, 4);
        try ce.setVal(&ids_ptr, 5);
        try ce.setVal(&n_embd, 6);
        try ce.setVal(&dst_ptr, 7);
        try ce.launch(.{ D1, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    /// Encode target tap capture from FP32 `mixed[T, 2048]` during verify graph recording.
    pub fn encodeCaptureVerifyTap(self: *const DFlash2Drafter, enc: *qs.Encoder, raw_rec: ?*cond_graph.Recorder, mixed_ptr: u64, t: usize, tap_k: u32) qs.Error!void {
        const ticket = try validateDf2Contract(self.work_buf.raw, self.wo.total);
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

    /// Encode DFlash2 tap commit (`cnt` rows) directly into an active verify graph
    /// (`CondGraphRunner.Recorder` when `raw_rec != null`, or `qs.ReplayGraph` via `enc`)
    /// so it overlaps on Lane 3 with target layers 36-39 inside verify.
    pub fn encodeCommitBodyRec(self: *const DFlash2Drafter, enc: *qs.Encoder, raw_rec: ?*cond_graph.Recorder, tap_ptr: u64, cpos_dev: u64, cnt: usize) qs.Error!void {
        const ticket = try validateDf2Contract(self.work_buf.raw, self.wo.total);
        const ce = if (raw_rec) |r| Df2Enc.initRecorder(enc, ticket, r) else Df2Enc.init(enc, ticket);
        try self.encodeCommitBody(ce, tap_ptr, cpos_dev, cnt);
    }

    /// Encode target tap capture from BF16 `mixed_bf[chunk_T, 2048]` during prefill.
    pub fn encodeCapturePrefillTap(
        self: *const DFlash2Drafter,
        enc: *qs.Encoder,
        mixed_bf_ptr: u64,
        src_row0: usize,
        dst_row0: usize,
        n_rows: usize,
        tap_k: u32,
    ) qs.Error!void {
        if (n_rows == 0) return;
        const ticket = try validateDf2Contract(self.work_buf.raw, self.wo.total);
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

    fn encodeQ8Gemm(self: *const DFlash2Drafter, ce: Df2Enc, xq: u64, xs: u64, w: Q8Mat, y: u64, m: usize) qs.Error!void {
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

    fn encodeQ8Multi(self: *const DFlash2Drafter, ce: Df2Enc, xq: u64, xs: u64, mats: []const Q8Mat, ys: []const u64, m: usize) qs.Error!void {
        var args: Df2Q8MultiArgs = .{
            .n_mats = @intCast(mats.len),
            .M = @intCast(m),
            .K = mats[0].cols,
        };
        var acc_blk: i32 = 0;
        for (mats, 0..) |mat, i| {
            args.w_codes[i] = mat.codes;
            args.w_scales[i] = mat.scales;
            args.y[i] = ys[i];
            args.n_rows[i] = mat.rows;
            acc_blk += @divTrunc(mat.rows + 15, 16);
            args.blk_end[i] = acc_blk;
        }
        var xq_v = xq;
        var xs_v = xs;
        try ce.bind(self.kernels.q8_imma_multi_ks8);
        try ce.setVal(&xq_v, 0);
        try ce.setVal(&xs_v, 1);
        try ce.setVal(&args, 2);
        try ce.launch(.{ @intCast(acc_blk), 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeCommitBody(self: *const DFlash2Drafter, ce: Df2Enc, tap_src_in: u64, cpos_dev_in: u64, cnt: usize) qs.Error!void {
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
            // Fast 1-launch 10-matrix K/V projection (160 CTAs) + 1-launch 5-layer KV ring prepare!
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

    fn captureCommitGraphs(self: *DFlash2Drafter) !void {
        const ticket = try validateDf2Contract(self.work_buf.raw, self.wo.total);
        const cpos_dev = self.host_io_dev + HIO_CPOS_OFF;
        if (self.exec.verify_runner) |*vr| {
            var rec = cond_graph.Recorder.init(self.gpa);
            defer rec.deinit();
            var dummy_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
            for (1..BLOCK + 1) |cnt| {
                rec.reset();
                const ce = Df2Enc.initRecorder(&dummy_enc, ticket, &rec);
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
            try self.exec.preuploadGraph(&g);
            self.commit_graphs[cnt - 1] = g;
        }
    }

    /// Commit `n_rows` tap rows starting at `tap_row0` into the 5-layer FP16 KV rings at positions `pos0 .. pos0 + n_rows`.
    pub fn commitTaps(self: *DFlash2Drafter, tap_row0: usize, n_rows: usize, pos0: usize) !void {
        if (n_rows == 0) return;
        const pos0_i32: i32 = @intCast(pos0);
        if (pos0_i32 < self.min_pos) self.min_pos = pos0_i32;

        // Track A v6 fast path: `verify_plain[t-1]` ALREADY committed all `t` tap rows on Lane 3
        // overlapping with layers 36-39! Rejected rows (`pos0 + n_keep .. pos0 + t - 1`) land strictly
        // ahead of the next round and are overwritten before read (100% bit-exact, 0 us cost).
        if (tap_row0 == 0 and n_rows <= BLOCK) {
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

        // Prefill chunked path (sync per chunk so `cpos` in `meta_dev` is never raced across chunks!).
        if (self.exec.verify_runner) |*vr| try vr.syncIfBusy();
        const ticket = try validateDf2Contract(self.work_buf.raw, self.wo.total);
        const h_cpos = self.hioI32(HIO_CPOS_OFF, 1);
        const cpos_dev = self.host_io_dev + HIO_CPOS_OFF;
        var off: usize = 0;
        while (off < n_rows) {
            const cnt = @min(MAX_COMMIT_CHUNK, n_rows - off);
            @atomicStore(i32, &h_cpos[0], @intCast(pos0 + off), .release);
            var cb = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cb.release();
            var enc = try cb.beginCompute();
            const ce = Df2Enc.init(&enc, ticket);
            const tap_src = self.tap_base + (tap_row0 + off) * N_TAPS * N_EMBD * 4;
            try self.encodeCommitBody(ce, tap_src, cpos_dev, cnt);
            enc.end();
            _ = try cb.commitAndWait();
            off += cnt;
        }
    }

    fn captureDraftGraph(self: *DFlash2Drafter) !void {
        const ticket = try validateDf2Contract(self.work_buf.raw, self.wo.total);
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
        const d_logits = self.wptr(self.wo.logits);
        var d_lp = self.wptr(self.wo.lp_rows);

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

        // 0. Embed anchor -> x[0], copy precomputed mask_x -> x[1..8]
        {
            var n_type: i32 = ce_mod.NATIVE_TYPE_Q8_0;
            var emb_ptr: u64 = try cuda.bufferDeviceAddress(self.exec.emb_buf);
            var hot_ptr: u64 = try cuda.bufferDeviceAddress(self.exec.emb_hot_buf);
            var hot_rows: u64 = ce_mod.EMB_HOT_ROWS;
            var row_bytes: usize = ce_mod.Q8_0_ROW_BYTES_2048;
            var n_embd64: i64 = N_EMBD;
            try ce.bind(self.kernels.embed_rows);
            try ce.setVal(&n_type, 0);
            try ce.setVal(&emb_ptr, 1);
            try ce.setVal(&hot_ptr, 2);
            try ce.setVal(&hot_rows, 3);
            try ce.setVal(&row_bytes, 4);
            try ce.setVal(&anchor_dev, 5);
            try ce.setVal(&n_embd64, 6);
            try ce.setVal(&d_x, 7);
            try ce.launch(.{ 1, 1, 1 }, .{ 128, 1, 1 });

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

        // 6. Final RMSNorm on rows 1..7 (`x + N_EMBD`)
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
        // Runs 100% concurrently with `head_topk16_i8p` + `head_topk16_merge` on Lane 0!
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

        // 8-9. Track A v5: Fused BF16 Tensor Core i8p Head Top-16 (`df2_head_topk16_i8p` + `merge`),
        // replacing `w8a8_quant` + `i8p_rows_7` + `logprobs_part` + `logprobs_merge` (88.5 -> ~35 us)!
        {
            var nv_i32: i32 = @intCast(self.nv_scored);
            var ids_ptr: u64 = self.dvocab_base;
            const n_prods_u: usize = (self.nv_scored + 127) / 128;
            var n_prods_i32: i32 = @intCast(n_prods_u);
            var stride_i32: i32 = LP_STRIDE;
            const part_bytes: usize = alignUp(D1 * n_prods_u * TOP_K * 4, 256);
            var d_tk_v: u64 = d_logits;
            var d_tk_id: u64 = d_logits + part_bytes;

            try ce.bind(self.kernels.head_topk16_i8p);
            try ce.setVal(&d_act, 0);
            try ce.setVal(&self.exec.head_addrs.head_codes, 1);
            try ce.setVal(&self.exec.head_addrs.head_scales, 2);
            try ce.setVal(&ids_ptr, 3);
            try ce.setVal(&d_tk_v, 4);
            try ce.setVal(&d_tk_id, 5);
            try ce.setVal(&d1_i32, 6);
            try ce.setVal(&nv_i32, 7);
            try ce.setVal(&n_prods_i32, 8);
            try ce.launch(.{ @intCast(n_prods_u), 1, 1 }, .{ 256, 1, 1 });

            try ce.bind(self.kernels.head_topk16_merge);
            try ce.setVal(&d_tk_v, 0);
            try ce.setVal(&d_tk_id, 1);
            try ce.setVal(&d_lp, 2);
            try ce.setVal(&d1_i32, 3);
            try ce.setVal(&n_prods_i32, 4);
            try ce.setVal(&stride_i32, 5);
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

        // 10. Candidate selector path walk -> writes 7 draft IDs + confs directly to mapped host!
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
            try ce.setVal(&self.col_of_dev, 6);
            try ce.setVal(&self.pred_short_dev, 7);
            try ce.setVal(&self.succ_short_dev, 8);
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
            try self.exec.preuploadGraph(&g);
            self.draft_graph = g;
        }
    }

    /// Track A v5/v6: Queues `draft_plain` right inside `commitSpeculative`
    /// so DFlash2 runs on the GPU WHILE `qsrv` detokenizes and streams SSE chunks on the CPU!
    pub fn prefetchDraftAsync(self: *DFlash2Drafter, anchor: i32, pos: usize) void {
        if (self.draft_plain == null and self.draft_graph == null) return;
        if (self.inflight_active) {
            const h_ids = self.hioI32(HIO_OUT_IDS_OFF, D1);
            while (@atomicLoad(i32, &h_ids[D1 - 1], .acquire) < 0) {
                std.atomic.spinLoopHint();
            }
            self.inflight_active = false;
        }
        self.noteToken(anchor);
        self.syncVocabRing() catch return;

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
        self: *DFlash2Drafter,
        anchor: i32,
        pos: usize,
        out_ids: *[D1]i32,
        out_conf: *[D1]f32,
    ) !usize {
        const h_ids = self.hioI32(HIO_OUT_IDS_OFF, D1);
        const h_conf = self.hioF32(HIO_OUT_CONF_OFF, D1);

        const hit = self.inflight_active and self.inflight_anchor == anchor and self.inflight_pos == pos;
        if (self.inflight_active and !hit) {
            while (@atomicLoad(i32, &h_ids[D1 - 1], .acquire) < 0) {
                std.atomic.spinLoopHint();
            }
        }
        self.inflight_active = false;

        if (!hit) {
            self.noteToken(anchor);
            try self.syncVocabRing();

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
            out_ids[i] = @atomicLoad(i32, &h_ids[i], .acquire);
            out_conf[i] = @atomicLoad(f32, &h_conf[i], .acquire);
            self.exec.prefetchPleRow(out_ids[i]);
        }
        return D1;
    }
};
