// SPDX-License-Identifier: Apache-2.0
//! Native CUDA executor for Qwen4 35B-A3B (`.basalt` NVFP4 pack) on Blackwell (`sm_120`).
//!
//! Runs the 1-token verify window verbatim through Basalt v0.11.0 (MIT) cubin kernels over
//! `quicksilver`'s CUDA driver backend (`src/backend/cuda.zig`). Kept completely separate from
//! `rdna_executor.zig` and `metal_executor.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const qwen4_cuda = @import("qwen4_cuda");
const cuda = qs.backend.cuda;
const basalt_pack = @import("shared/basalt_pack.zig");
const cond_graph = @import("cuda_cond_graph.zig");
const basalt_cubin = @import("shared/basalt_cubin.zig");
const pack_fs = @import("shared/pack_fs.zig");
const cuda_prefill = @import("cuda_prefill.zig");
const cuda_plan = @import("routes/cuda/plan.zig");
const memory_plan = @import("memory_plan.zig");
const cuda_dflash2 = @import("cuda_dflash2.zig");
const model_weights = @import("shared/model_weights.zig");
const gpu_device = @import("shared/gpu_device.zig");
const ple_storage = @import("shared/ple_storage.zig");

// ============================================================================
// Qwen4 35B-A3B Geometry Constants
// ============================================================================
pub const MAX_VERIFY_T: usize = 8;
pub const MAX_CONCURRENT_SLOTS: usize = 16;
pub const MAX_BATCH_B: usize = 16;
pub const MAX_WORK_ROWS_BATCH: usize = cuda_plan.MAX_WORK_ROWS_BATCH;
pub const QSA_SEG_MAX_ROWS: usize = 256;
pub const N_LAYERS: usize = basalt_pack.QWEN4_NUM_LAYERS;
pub const N_GDN_LAYERS: usize = 30;
pub const N_QSA_LAYERS: usize = 10;
pub const N_EMBD: usize = basalt_pack.QWEN4_HIDDEN_SIZE;
pub const HC: usize = 4;
pub const HC_DIM: usize = basalt_pack.QWEN4_HC_DIM; // N_EMBD * HC
pub const HC_LR: usize = basalt_pack.QWEN4_HC_LR;
pub const N_EXPERT: usize = basalt_pack.QWEN4_NUM_EXPERTS;
pub const K_USED: usize = 8;
pub const FF_EXP: usize = 512;
pub const FF_SHARED: usize = 512;
pub const N_VOCAB: usize = basalt_pack.QWEN4_VOCAB_SIZE;
pub const RMS_EPS: f32 = 1e-6;

// GDN geometry
pub const GDN_HK: usize = 16;
pub const GDN_HV: usize = 32;
pub const GDN_S: usize = 128;
pub const GDN_C: usize = 2 * GDN_HK * GDN_S + GDN_HV * GDN_S; // 8192
pub const GDN_ZV: usize = GDN_HV * GDN_S; // 4096
pub const GDN_CONV_HIST: usize = 3;
pub const GDN_STATE_FLOATS: usize = GDN_S * GDN_ZV + GDN_C * GDN_CONV_HIST; // 548864
pub const GDN_STATE_BYTES: usize = GDN_STATE_FLOATS * @sizeOf(f32); // 2,195,456 (256-B aligned)

// QSA geometry
pub const QSA_NH: usize = 16;
pub const QSA_NKV: usize = 2;
pub const QSA_HD: usize = 256;
pub const QSA_N_ROT: usize = 64;
pub const QSA_IQ: usize = 4;
pub const QSA_ID: usize = 128;
pub const QSA_IDX_BLOCK: usize = 4;
pub const QSA_PAGE_SIZE: usize = 4;
pub const QSA_TOP_K: usize = 2048;
pub const QSA_CAP: usize = QSA_TOP_K + QSA_IDX_BLOCK - 1; // 2051
pub const QSA_STEP_COUNT: usize = 4;
pub const QSA_ATTN_SCALE: f32 = 0.0625; // 1 / sqrt(256)
pub const QSA_ATTN_CHUNK: usize = 64;
pub const QSA_ATTN_CHUNKS: usize = 17; // ceil(2051 / 128) for verify_attn<1,8,4,false>
pub const QSA_ATTN_SCRATCH_STRIDE: usize = 0x22480; // 140416 floats

// PLE geometry
pub const PLE_N_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = basalt_pack.QWEN4_PLE_HEAD_DIM;
pub const PLE_ROW_BYTES: usize = (PLE_HEAD_DIM / 32) * 18; // 72 bytes (IQ4_NL)
pub const PLE_HIST_LEN: usize = 9; // dilated conv1d (kernel=4, dilation=3 -> 9 history slots)

// Q8_1 block size: 32 int8 + 2 f16 (d, s) = 36 bytes
pub const Q8_1_BLOCK_BYTES: usize = 36;
pub const Q8_0_ROW_BYTES_2048: usize = (N_EMBD / 32) * 34; // 2176 bytes
pub const EMB_HOT_ROWS: usize = 8192; // Hot token embeddings resident in VRAM (~17 MiB); full table mapped pinned on host (~515 MiB saved in VRAM)

// Native type IDs matching Basalt
pub const NATIVE_TYPE_Q8_0: i32 = 8;
pub const NATIVE_TYPE_NVFP4: i32 = 40;
pub const NATIVE_TYPE_I8ROW: i32 = 1001;

// ============================================================================
// ABI-Pinned Basalt Kernel Parameter Structs (verified via g++ on sm_120)
// ============================================================================

pub const HcInputs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    R: u64 = 0,
    R_out: u64 = 0,
    bo: u64 = 0,
    c_parts: u64 = 0,
    c_w: u64 = 0,
    c_shared: u64 = 0,
    c_k: i32 = 0,
    _pad0: i32 = 0,
    inj_prev: u64 = 0,
    w_norm: u64 = 0,
    epsilon: f32 = RMS_EPS,
    columns: i32 = 1,
};

pub const UpOutput = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    z: u64 = 0,
    x: u64 = 0,
    columns: i32 = 1,
    _pad: i32 = 0,
};

pub const MidGeo = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    tq: i32 = NATIVE_TYPE_I8ROW,
    tz: i32 = NATIVE_TYPE_I8ROW,
    to: i32 = NATIVE_TYPE_I8ROW,
    tbq: i32 = 32768,
    tbz: i32 = 32768,
    ns: i32 = 2,
    slotb: i32 = 32768,
    orb: i32 = 4096,
    ors: i32 = 4112,
    ored: i32 = 65792,
    ox: i32 = 71936,
    orow: i32 = 4096,
};

pub const DecRecArgs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    state: u64 = 0,
    qkv: u64 = 0,
    conv_w: u64 = 0,
    x: u64 = 0,
    w_alpha: u64 = 0,
    w_beta: u64 = 0,
    dt: u64 = 0,
    ssm_a: u64 = 0,
    z: u64 = 0,
    gamma: u64 = 0,
    h: u64 = 0,
    gate: u64 = 0,
    beta: u64 = 0,
    y: u64 = 0,
    y16: u64 = 0,
    o: u64 = 0,
    yq: u64 = 0,
    C: i32 = GDN_C,
    n_embd: i32 = N_EMBD,
    h_k: i32 = GDN_HK,
    h_v: i32 = GDN_HV,
    eps: f32 = RMS_EPS,
    k0: i32 = 0,
    nk: i32 = 0,
    _pad0: i32 = 0,
    qkv_out: u64 = 0,
    state_out: u64 = 0,
    single_in_place: u8 = 0,
    _pad1: [7]u8 = @splat(0),
    stamps: u64 = 0,
    early_trigger: u8 = 1,
    _pad2: [3]u8 = @splat(0),
    gate_act: i32 = 0, // GdnGate::Sigmoid
    tree_parent: u64 = 0,
};

pub const MidChainMP = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    geo: MidGeo = .{},
    xq: u64 = 0,
    wq: u64 = 0,
    wz: u64 = 0,
    wo: u64 = 0,
    rec: DecRecArgs = .{},
    qkv: u64 = 0,
    z: u64 = 0,
    bo: u64 = 0,
    abv: u64 = 0,
    cnt: u64 = 0,
    par: u32 = 0,
    pair_only: i32 = 0,
    out: i32 = 1,
    _pad_tma: [36]u8 = @splat(0), // align stm to offset 384 (128-byte aligned)
    stm: cuda.TensorMap = .{},
    stamps: u64 = 0,
    lay: i32 = 0,
    in_place: i32 = 1,
    rflag: i32 = 0,
    _pad_end: [44]u8 = @splat(0), // total size 576 (align 128 -> wait: C++ alignof(MP)=64/128, sizeof=576)
};

pub const ResidentPlanArgs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    res: u64 = 0,
    n_expert: i32 = N_EXPERT,
    _pad0: i32 = 0,
    cache_base: u64 = 0,
    slot_off: u64 = 0,
    blob: i64 = 0,
    plan: u64 = 0,
    capx: i64 = K_USED,
    plan_err: u64 = 0,
    tally: u64 = 0,
};

pub const I8Mats = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    w: [3]u64 = @splat(0),
    s: [3]u64 = @splat(0),
    y: [3]u64 = @splat(0),
    n_out: [3]i32 = @splat(0),
    end: [3]i32 = @splat(0),
};

pub const XtPlan = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    ptr: u64 = 0,
    start: u64 = 0,
    n_groups: u64 = 0,
    dst: u64 = 0,
    tok: u64 = 0,
};

pub const NativeExpertLayout = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    gu_type: i32 = NATIVE_TYPE_NVFP4,
    d_type: i32 = NATIVE_TYPE_NVFP4,
    up_type: i32 = NATIVE_TYPE_NVFP4,
    _pad0: i32 = 0,
    n_embd: i64 = N_EMBD,
    n_ff: i64 = FF_EXP,
    gu_row: u64 = 1152,
    d_row: u64 = 288,
    up_row: u64 = 1152,
    up_off: u64 = 589824,
    down_off: u64 = 1179648,
    bytes: u64 = 1769488,
    swiglu_limit: f32 = 0.0,
    gate_softcap: f32 = 0.0,
    up_softcap: f32 = 0.0,
    gelu: u8 = 0,
    _pad1: [3]u8 = @splat(0),
    relu2_cap: f32 = 0.0,
    colmajor_down: u8 = 0,
    down_sectors: u8 = 0,
    _pad2: [2]u8 = @splat(0),
};

pub const PleWinRows = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    R: u64 = 0,
    bo: u64 = 0,
    inject: u64 = 0,
    key: u64 = 0,
    value: u64 = 0,
    norm_key: u64 = 0,
    norm_query: u64 = 0,
    norm_conv: u64 = 0,
    gated: u64 = 0,
    normalized: u64 = 0,
    n_cols: i32 = N_EMBD,
    epsilon: f32 = RMS_EPS,
    inv_hc: f32 = 0.25,
    gate_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(N_EMBD))),
};

pub const KvHostPools = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    k_pool: u64 = 0,
    v_pool: u64 = 0,
    k_q: u64 = 0,
    v_q: u64 = 0,
    k_scale: u64 = 0,
    v_scale: u64 = 0,
    k_q4: u64 = 0,
    v_q4: u64 = 0,
    k_q80: u64 = 0,
    v_q51: u64 = 0,
    ring_blocks: i64 = 0,
};

pub const QsaDecKvPost = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    kcur: u64 = 0,
    vcur: u64 = 0,
    pos_k: u64 = 0,
    pos_stride: i32 = 0,
    _pad0: i32 = 0,
    k_norm: u64 = 0,
    steps: u64 = 0,
    k_q: u64 = 0,
    v_q: u64 = 0,
    k_scale: u64 = 0,
    v_scale: u64 = 0,
    k_q4: u64 = 0,
    v_q4: u64 = 0,
    kv_fp4: u8 = 0,
    _pad1: [7]u8 = @splat(0),
    k_q80: u64 = 0,
    v_q51: u64 = 0,
    k_pool: u64 = 0,
    v_pool: u64 = 0,
    page_table: u64 = 0,
    host: KvHostPools = .{},
    idx_raw: u64 = 0,
    idx_k_norm: u64 = 0,
    tail: u64 = 0,
    dead: u64 = 0,
    pooled: u64 = 0,
    block_pos: u64 = 0,
    tail_snap: u64 = 0,
    max_cells: i32 = 0,
    pooled_stride: i32 = QSA_ID,
    eps: f32 = RMS_EPS,
    part: i32 = 0,
};

pub const QsaDecQPost = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    q_full: u64 = 0,
    qcur: u64 = 0,
    pos_q: u64 = 0,
    q_norm: u64 = 0,
    q_idx: u64 = 0,
    pos_i: u64 = 0,
    idx_q_norm: u64 = 0,
    eps: f32 = RMS_EPS,
    rot: u8 = 0,
    _pad0: [3]u8 = @splat(0),
    part: i32 = 0,
    _pad1: i32 = 0,
};

pub const RopeArgs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    theta_scale: f32 = 0.6042963902381328, // pow(1e7, -2/64) = 0x3f1ab32b
    freq_scale: f32 = 1.0,
    corr_low: f32 = 0.0,
    corr_high: f32 = 0.0,
    ext_factor: f32 = 0.0,
    mscale: f32 = 1.0,
    mtab: u64 = 0,
    rt_cos: u64 = 0,
    rt_sin: u64 = 0,
    rt_n_pos: i32 = 0,
    _pad0: i32 = 0,
};

pub const QsaAttnPools = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    k_pool: u64 = 0,
    v_pool: u64 = 0,
    k_q: u64 = 0,
    v_q: u64 = 0,
    k_scale: u64 = 0,
    v_scale: u64 = 0,
    k_q4: u64 = 0,
    v_q4: u64 = 0,
    k_q80: u64 = 0,
    v_q51: u64 = 0,
    page_table: u64 = 0,
    kv_fp4: u8 = 0,
    _pad0: [7]u8 = @splat(0),
};

pub const QsaSegTable = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    slots: u64 = 0,
    rows: u64 = 0,
    segs: u64 = 0,
    n_rows: i32 = 0,
    n_seg: i32 = 0,
};

pub const SegRow = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    gdn: u64 = 0,
    row0: i32 = 0,
    j: i32 = 0,
    n: i32 = 0,
    n_keep: i32 = 0,
    slot: i32 = -1,
    pos: i32 = 0,
    tree_parent: u64 = 0,
};

pub const KvStreamMap = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    ctl: u64 = 0,
    pages: u64 = 0,
    idx: u64 = 0,
    miss_k: u64 = 0,
    miss_v: u64 = 0,
    miss_ks: u64 = 0,
    miss_vs: u64 = 0,
    n_slots: i64 = 0,
    head_pages: i64 = 0,
};

pub const QsaSegSlot = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    k_pool: u64 = 0,
    v_pool: u64 = 0,
    k_q: u64 = 0,
    v_q: u64 = 0,
    k_scale: u64 = 0,
    v_scale: u64 = 0,
    k_q80: u64 = 0,
    v_q51: u64 = 0,
    page_table: u64 = 0,
    host: KvHostPools = .{},
    map: KvStreamMap = .{},
    tail: u64 = 0,
    dead: u64 = 0,
    pooled: u64 = 0,
    tail_snap: u64 = 0,
    block_pos: u64 = 0,
    max_cells: i32 = 0,
    pooled_stride: i32 = QSA_ID,
    k_q4: u64 = 0,
    v_q4: u64 = 0,
    kv_fp4: u8 = 0,
    _pad0: [7]u8 = @splat(0),
};

pub const QsaSeg = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    slot: i32 = 0,
    first: i32 = 0,
    len: i32 = 0,
    pad: i32 = 0,
};

pub const QsaSegCommitLayer = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    slots: u64 = 0,
    raw: u64 = 0,
    gamma: u64 = 0,
};

pub const QsaSegCommit = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    layer: [16]QsaSegCommitLayer = @splat(.{}),
    segs: u64 = 0,
    pos: u64 = 0,
    pos_stride: i32 = 0,
    _pad0: i32 = 0,
    rope_pos: u64 = 0,
    rope_stride: i32 = 0,
    epsilon: f32 = RMS_EPS,
    n_layers: i32 = 0,
    n_seg: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(QsaSegCommitLayer) == 24);
    std.debug.assert(@sizeOf(QsaSegCommit) == 432);
    std.debug.assert(@offsetOf(QsaSegCommit, "segs") == 384);
    std.debug.assert(@offsetOf(QsaSegCommit, "rope_pos") == 408);
    std.debug.assert(@offsetOf(QsaSegCommit, "n_seg") == 428);
}

pub const GdnCommitSeg = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    rows: u64 = 0,
    state_off: u64 = 0,
    state_stride: u64 = 0,
    h_stride: u64 = 0,
    gb_stride: u64 = 0,
    h: u64 = 0,
    qkv: u64 = 0,
    gate: u64 = 0,
    beta: u64 = 0,
    C: i32 = GDN_C,
    h_k: i32 = GDN_HK,
    h_v: i32 = GDN_HV,
    n_layers: i32 = N_GDN_LAYERS,
    n_rows: i32 = 0,
    single_in_place: i32 = 0,
};

pub const Fp8TmaDescriptors = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    activation: cuda.TensorMap = .{},
    weight: cuda.TensorMap = .{},
};

pub const Q8Planes = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    codes: u64 = 0,
    scales: u64 = 0,
    row_scales: u64 = 0,
};

pub const Q8PlanesSegs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    w: [3]Q8Planes = .{ .{}, .{}, .{} },
};

pub const SegArgs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    end: [3]i32 = @splat(0),
    row0: [3]i32 = @splat(0),
    n_out: [3]i32 = @splat(0),
    _pad0: i32 = 0,
    x: [3]u64 = @splat(0),
    y: [3]u64 = @splat(0),
};

pub const MtpStageSeg = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    dst: u64 = 0,
    src: u64 = 0,
    n: i32 = 0,
    _pad: i32 = 0,
};

pub const MtpStageArgs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    s: [6]MtpStageSeg = @splat(.{}),
    ns: i32 = 0,
    _pad: i32 = 0,
    fdst: u64 = 0,
    fsrc: u64 = 0,
    n4: i64 = 0,
};

pub const GdnCommitLayers = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    state: u64 = 0,
    h: u64 = 0,
    qkv: u64 = 0,
    gate: u64 = 0,
    beta: u64 = 0,
    state_stride: u64 = 0,
    h_stride: u64 = 0,
    gb_stride: u64 = 0,
    C: i32 = GDN_C,
    h_k: i32 = GDN_HK,
    h_v: i32 = GDN_HV,
    n_layers: i32 = N_GDN_LAYERS,
    n_keep: u64 = 0,
    conv_only: i32 = 0,
    _pad0: i32 = 0,
    in_place: u64 = 0,
};

pub const QsaCommitLayer = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    raw: u64 = 0,
    tail_snap: u64 = 0,
    gamma: u64 = 0,
    tail: u64 = 0,
    dead: u64 = 0,
    pooled: u64 = 0,
    block_pos: u64 = 0,
    max_cells: i32 = 0,
    pooled_stride: i32 = QSA_ID,
};

pub const QsaCommitLayers = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    layer: [16]QsaCommitLayer = @splat(.{}),
    pos: u64 = 0,
    rope_pos: u64 = 0,
    rope_stride: i32 = QSA_NKV,
    epsilon: f32 = RMS_EPS,
    n_layers: i32 = N_QSA_LAYERS,
    n_tok: i32 = MAX_VERIFY_T,
};

pub const RopeTab = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    cos: u64 = 0,
    sin: u64 = 0,
    n_pos: i32 = 0,
    _pad0: i32 = 0,
};

pub const SamplerParams = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    top_k: i32 = 20,
    top_p: f32 = 0.95,
    min_p: f32 = 0.0,
    temperature: f32 = 1.0,
    think_temperature: f32 = -1.0,
    think_close_id: i32 = -1,
    think_close_seq: [4]i32 = .{ -1, -1, -1, -1 },
    think_close_seq_n: i32 = 0,
    min_keep: i32 = 1,
    tfs_z: f32 = 0.0,
    typical_p: f32 = 0.0,
    top_a: f32 = 0.0,
    xtc_prob: f32 = 0.0,
    xtc_thresh: f32 = 0.1,
    dyna_low: f32 = 0.0,
    dyna_high: f32 = 0.0,
    dyna_exp: f32 = 1.0,
    smooth_factor: f32 = 0.0,
    smooth_curve: f32 = 1.0,
    penalty_last_n: i32 = 0,
    penalty_repeat: f32 = 1.0,
    penalty_freq: f32 = 0.0,
    penalty_present: f32 = 0.0,
    seed: u64 = 0,
    counter: u64 = 0,
    row_offsets: u64 = 0,
    row_seeds: u64 = 0,
    row_counters: u64 = 0,
    greedy: bool = false,
    _pad_greedy: [7]u8 = @splat(0),
    logit_bias: u64 = 0,
    allow_mask: u64 = 0,
    top_ids: u64 = 0,
    n_top: i32 = 0,
    draw_drafts: bool = false,
    _pad_draw: [3]u8 = @splat(0),
    drafts: u64 = 0,
    q_ids: u64 = 0,
    q_p: u64 = 0,
    q_n: i32 = 0,
    n_drawn: i32 = 0,
};

comptime {
    std.debug.assert(cuda_plan.SEG_ROW_BYTES == @sizeOf(SegRow));
    std.debug.assert(cuda_plan.QSA_SEG_BYTES == @sizeOf(QsaSeg));
    std.debug.assert(cuda_plan.QSA_SEG_SLOT_BYTES == @sizeOf(QsaSegSlot));
    std.debug.assert(cuda_plan.SAMPLER_PARAMS_BYTES == @sizeOf(SamplerParams));
}

pub inline fn sampledK(top_k: i32) i32 {
    return if (top_k > 0 and top_k < @as(i32, @intCast(N_VOCAB))) top_k else @as(i32, @intCast(N_VOCAB));
}

pub const AttnArgs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    q: u64 = 0,
    p: QsaAttnPools = .{},
    tab: QsaSegTable = .{},
    ids: u64 = 0,
    steps: u64 = 0,
    n_kv_heads: i32 = QSA_NKV,
    page_size: i32 = QSA_PAGE_SIZE,
    n_chunks: i32 = QSA_ATTN_CHUNKS,
    cap: i32 = QSA_CAP,
    chunk: i32 = QSA_ATTN_CHUNK,
    _pad0: i32 = 0,
    stride: i64 = QSA_ATTN_SCRATCH_STRIDE,
    scale: f32 = QSA_ATTN_SCALE,
    _pad1: i32 = 0,
    scratch: u64 = 0,
    attn: u64 = 0,
    q_full: u64 = 0,
    attn_gated: u64 = 0,
    xq: u64 = 0,
    n_rows: i32 = 1,
    rot: u8 = 0,
    _pad2: [3]u8 = @splat(0),
};

// Pin EVERY struct size and key field offset against g++ / Basalt v0.11.0 ABI.
comptime {
    std.debug.assert(@sizeOf(HcInputs) == 80);
    std.debug.assert(@offsetOf(HcInputs, "inj_prev") == 56);
    std.debug.assert(@offsetOf(HcInputs, "w_norm") == 64);
    std.debug.assert(@offsetOf(HcInputs, "epsilon") == 72);
    std.debug.assert(@sizeOf(UpOutput) == 24);
    std.debug.assert(@sizeOf(MidGeo) == 48);
    std.debug.assert(@sizeOf(DecRecArgs) == 216);
    std.debug.assert(@offsetOf(DecRecArgs, "yq") == 128);
    std.debug.assert(@offsetOf(DecRecArgs, "eps") == 152);
    std.debug.assert(@offsetOf(DecRecArgs, "gate_act") == 204);
    std.debug.assert(@offsetOf(MidChainMP, "xq") == 48);
    std.debug.assert(@offsetOf(MidChainMP, "rec") == 80);
    std.debug.assert(@offsetOf(MidChainMP, "qkv") == 296);
    std.debug.assert(@offsetOf(MidChainMP, "par") == 336);
    std.debug.assert(@offsetOf(MidChainMP, "stm") == 384);
    std.debug.assert(@offsetOf(MidChainMP, "stamps") == 512);
    std.debug.assert(@offsetOf(MidChainMP, "in_place") == 524);
    std.debug.assert(@sizeOf(MidChainMP) == 640 or @sizeOf(MidChainMP) == 576);
    std.debug.assert(@sizeOf(ResidentPlanArgs) == 72);
    std.debug.assert(@offsetOf(ResidentPlanArgs, "tally") == 64);
    std.debug.assert(@sizeOf(I8Mats) == 96);
    std.debug.assert(@sizeOf(XtPlan) == 40);
    std.debug.assert(@sizeOf(NativeExpertLayout) == 104);
    std.debug.assert(@offsetOf(NativeExpertLayout, "down_off") == 64);
    std.debug.assert(@sizeOf(PleWinRows) == 96);
    std.debug.assert(@sizeOf(KvHostPools) == 88);
    std.debug.assert(@sizeOf(QsaDecKvPost) == 304);
    std.debug.assert(@offsetOf(QsaDecKvPost, "host") == 144);
    std.debug.assert(@offsetOf(QsaDecKvPost, "part") == 300);
    std.debug.assert(@sizeOf(QsaDecQPost) == 72);
    std.debug.assert(@offsetOf(QsaDecQPost, "part") == 64);
    std.debug.assert(@sizeOf(RopeArgs) == 56);
    std.debug.assert(@sizeOf(QsaAttnPools) == 96);
    std.debug.assert(@sizeOf(QsaSegTable) == 32);
    std.debug.assert(@sizeOf(AttnArgs) == 240);
    std.debug.assert(@offsetOf(AttnArgs, "ids") == 136);
    std.debug.assert(@offsetOf(AttnArgs, "n_kv_heads") == 152);
    std.debug.assert(@offsetOf(AttnArgs, "stride") == 176);
    std.debug.assert(@offsetOf(AttnArgs, "scale") == 184);
    std.debug.assert(@offsetOf(AttnArgs, "xq") == 224);
    std.debug.assert(@sizeOf(Fp8TmaDescriptors) == 256);
    std.debug.assert(@sizeOf(Q8Planes) == 24);
    std.debug.assert(@sizeOf(Q8PlanesSegs) == 72);
    std.debug.assert(@sizeOf(SegArgs) == 88);
    std.debug.assert(@offsetOf(SegArgs, "x") == 40);
    std.debug.assert(@offsetOf(SegArgs, "y") == 64);
    std.debug.assert(@sizeOf(GdnCommitLayers) == 104);
    std.debug.assert(@offsetOf(GdnCommitLayers, "n_keep") == 80);
    std.debug.assert(@offsetOf(GdnCommitLayers, "in_place") == 96);
    std.debug.assert(@sizeOf(QsaCommitLayer) == 64);
    std.debug.assert(@sizeOf(QsaCommitLayers) == 1056);
    std.debug.assert(@offsetOf(QsaCommitLayers, "pos") == 1024);
    std.debug.assert(@sizeOf(RopeTab) == 24);
    std.debug.assert(@sizeOf(SegRow) == 40);
    std.debug.assert(@offsetOf(SegRow, "row0") == 8);
    std.debug.assert(@offsetOf(SegRow, "slot") == 24);
    std.debug.assert(@offsetOf(SegRow, "tree_parent") == 32);
    std.debug.assert(@sizeOf(KvStreamMap) == 72);
    std.debug.assert(@sizeOf(QsaSegSlot) == 304);
    std.debug.assert(@offsetOf(QsaSegSlot, "page_table") == 64);
    std.debug.assert(@offsetOf(QsaSegSlot, "host") == 72);
    std.debug.assert(@offsetOf(QsaSegSlot, "map") == 160);
    std.debug.assert(@offsetOf(QsaSegSlot, "tail") == 232);
    std.debug.assert(@offsetOf(QsaSegSlot, "max_cells") == 272);
    std.debug.assert(@offsetOf(QsaSegSlot, "k_q4") == 280);
    std.debug.assert(@offsetOf(QsaSegSlot, "kv_fp4") == 296);
    std.debug.assert(@sizeOf(QsaSeg) == 16);
    std.debug.assert(@sizeOf(GdnCommitSeg) == 96);
    std.debug.assert(@offsetOf(GdnCommitSeg, "h") == 40);
    std.debug.assert(@offsetOf(GdnCommitSeg, "C") == 72);
    std.debug.assert(@offsetOf(GdnCommitSeg, "single_in_place") == 92);
    std.debug.assert(@sizeOf(SamplerParams) == 216);
    std.debug.assert(@alignOf(SamplerParams) == 8);
    std.debug.assert(@offsetOf(SamplerParams, "seed") == 104);
    std.debug.assert(@offsetOf(SamplerParams, "greedy") == 144);
    std.debug.assert(@offsetOf(SamplerParams, "logit_bias") == 152);
    std.debug.assert(@offsetOf(SamplerParams, "draw_drafts") == 180);
    std.debug.assert(@offsetOf(SamplerParams, "drafts") == 184);
    std.debug.assert(@offsetOf(SamplerParams, "n_drawn") == 212);
}

// Note: C++ MP has alignof=64 (TmaDesc is alignas(64)) and sizeof=576!
// Zig's cuda.TensorMap is align(128) so @sizeOf(MidChainMP) is 640 unless we store stm as [128]u8 align(64).
// Let's provide a 576-byte wire helper so cuFuncGetParamInfo sees exact 576 bytes!
pub const MidChainMPWire = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    bytes: [576]u8 = @splat(0),

    pub fn from(mp: *const MidChainMP) MidChainMPWire {
        var w: MidChainMPWire = .{};
        const src: [*]const u8 = @ptrCast(mp);
        @memcpy(&w.bytes, src[0..576]);
        return w;
    }
};

// ============================================================================
// PLE N-gram Hashing + IQ4_NL CPU Dequant (exact Basalt ngram.cpp parity)
// ============================================================================
const IQ4_NL_TABLE = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

pub fn computePleRows(tok: i32, prev2: [2]i32, ple: basalt_pack.PleConsts) [PLE_N_HEADS]u32 {
    var ctx: [3]i64 = .{ tok, 0, 0 };
    var cut = false;
    // prev2 is oldest-first: prev2[1] is t-1, prev2[0] is t-2
    for (1..3) |s| {
        const t: i32 = if (cut) -1 else prev2[2 - s];
        cut = cut or t < 0 or t == ple.eos;
        ctx[s] = if (cut) ple.eos else t;
    }
    var out: [PLE_N_HEADS]u32 = undefined;
    for (2..4) |n| {
        var mixed: u64 = @as(u64, @bitCast(ctx[0])) *% ple.mult[0];
        for (1..n) |j| {
            mixed ^= @as(u64, @bitCast(ctx[j])) *% ple.mult[j];
        }
        const base = (n - 2) * 8;
        for (0..8) |g| {
            const h = base + g;
            out[h] = @intCast((mixed % ple.vocab[h]) + ple.offset[h]);
        }
    }
    return out;
}

pub fn dequantIq4NlRow(row: []const u8, out: []f32) void {
    std.debug.assert(row.len == PLE_ROW_BYTES and out.len == PLE_HEAD_DIM);
    for (0..PLE_HEAD_DIM / 32) |b| {
        const blk = row[b * 18 ..][0..18];
        const d_bits = std.mem.readInt(u16, blk[0..2], .little);
        const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
        const qbytes = blk[2..18];
        for (0..16) |j| {
            out[b * 32 + j] = d * @as(f32, @floatFromInt(IQ4_NL_TABLE[qbytes[j] & 0x0F]));
            out[b * 32 + j + 16] = d * @as(f32, @floatFromInt(IQ4_NL_TABLE[qbytes[j] >> 4]));
        }
    }
}

// ============================================================================
// Sanctioned op_contract Declaration + Exact 34 Cubin Kernels
// ============================================================================
const CudaStepArg = enum(u8) { work };
const CudaStepRoute = enum(u8) { cuda };
const CudaStepScalars = struct { bytes: u64 };

const CUDA_STEP_KERNELS = [_][:0]const u8{
    // 0..1: Preamble
    "_ZN6basalt7kernels46_GLOBAL__N__f6888d86_13_iq_kernels_cu_32b16f2c17embed_rows_kernelEiPKhS3_lmPKilPf",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad24broadcast_streams_kernelEPKfPfli",
    // 2..16: HC FP8 mix (stream T=1, T=2; encoded T=3..8)
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi1ELNS1_4ModeE0ELb1EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi1ELNS1_4ModeE1ELb1EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi1ELNS1_4ModeE1ELb0EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi1ELNS1_4ModeE2ELb1EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi2ELNS1_4ModeE0ELb1EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi2ELNS1_4ModeE1ELb1EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi2ELNS1_4ModeE1ELb0EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi2ELNS1_4ModeE2ELb1EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04721combine_stream_encodeINS1_7SegmentILi16ELi16EEELNS1_4ModeE0ELb1EEEvNS1_6InputsEPK13__nv_bfloat16PhPfPS7_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04721combine_stream_encodeINS1_7SegmentILi16ELi16EEELNS1_4ModeE1ELb1EEEvNS1_6InputsEPK13__nv_bfloat16PhPfPS7_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04721combine_stream_encodeINS1_7SegmentILi16ELi16EEELNS1_4ModeE1ELb0EEEvNS1_6InputsEPK13__nv_bfloat16PhPfPS7_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04710down_smallINS1_7SegmentILi16ELi16EEELi16ELi4EEEvNS0_7fp8_tma17Fp8TmaDescriptorsEPfi",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04717finish_small_downINS1_7SegmentILi16ELi16EEELb1ELi16EEEvPKfPK13__nv_bfloat16S6_PhPfSB_i",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04717finish_small_downINS1_7SegmentILi16ELi16EEELb0ELi16EEEvPKfPK13__nv_bfloat16S6_PhPfSB_i",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04717grouped_up_kernelINS1_7SegmentILi16ELi16EEELi16ELb1EEEvPKhPKfS6_PK13__nv_bfloat16NS1_8UpOutputES8_S8_Pf",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04717grouped_up_kernelINS1_7SegmentILi16ELi16EEELi16ELb0EEEvPKhPKfS6_PK13__nv_bfloat16NS1_8UpOutputES8_S8_Pf",
    // 18..25: GDN mid_chain T=1..8
    "_ZN9mkmid_a3b5k_midILi1ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    "_ZN9mkmid_a3b5k_midILi2ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    "_ZN9mkmid_a3b5k_midILi3ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    "_ZN9mkmid_a3b5k_midILi4ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    "_ZN9mkmid_a3b5k_midILi5ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    "_ZN9mkmid_a3b5k_midILi6ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    "_ZN9mkmid_a3b5k_midILi7ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    "_ZN9mkmid_a3b5k_midILi8ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    // 26..34: BF16 MMVF / pair / multi
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c20bf16_f32_mmvf_kernelILi256EEEvPKfPKtPfi",
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c25bf16_f32_mmvf_pair_kernelILi256ELi1ELi2EEEvPKflPKtPfliS6_S7_liii",
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c25bf16_f32_mmvf_pair_kernelILi256ELi4ELi2EEEvPKflPKtPfliS6_S7_liii",
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c25bf16_f32_mmvf_pair_kernelILi256ELi8ELi2EEEvPKflPKtPfliS6_S7_liii",
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c25bf16_f32_mmvf_pair_kernelILi256ELi1ELi4EEEvPKflPKtPfliS6_S7_liii",
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c25bf16_f32_mmvf_pair_kernelILi256ELi4ELi4EEEvPKflPKtPfliS6_S7_liii",
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c25bf16_f32_mmvf_pair_kernelILi256ELi8ELi4EEEvPKflPKtPfliS6_S7_liii",
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c26bf16_f32_mmvf_multi_kernelILi256ELi4ELi2ELi0ELb0EEEvPKflPKtPfliii",
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c26bf16_f32_mmvf_multi_kernelILi256ELi8ELi2ELi0ELb0EEEvPKflPKtPfliii",
    // 35..37: Router + Resident Plan
    "_ZN6basalt7kernels49_GLOBAL__N__1000bc3e_16_native_router_cu_8f043a7e11route_plan1ILi8ELi8ELb1EEEvPKfPiPfNS0_16ResidentPlanArgsE",
    "_ZN6basalt7kernels49_GLOBAL__N__1000bc3e_16_native_router_cu_8f043a7e14route_plan_fewILi8ELi8ELb1EEEvPKfPiPfiNS0_16ResidentPlanArgsE",
    "_ZN6basalt7kernels49_GLOBAL__N__1000bc3e_16_native_router_cu_8f043a7e10route_planILi8ELi8ELb1EEEvPKfPiPfiNS0_16ResidentPlanArgsE",
    // 38..43: Q8_1 quantize + Shared Expert + Combine
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0027native_quantize_q8_1_kernelEPKfPNS1_8Q81BlockEi",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0024native_i8row_gemv_kernelILi1ELb0EEEvNS1_6I8MatsEPKNS1_8Q81BlockEiPKfS8_",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0024native_i8row_gemv_kernelILi1ELb1EEEvNS1_6I8MatsEPKNS1_8Q81BlockEiPKfS8_",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0023native_q8p_chain_kernelILi1ELi1ELi2ELi1ENS1_12Q8PlanesSegsEEEvT3_NS1_7SegArgsEiif",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0034native_swiglu_quantize_q8_1_kernelEPKfS3_PNS1_8Q81BlockEi",
    "_ZN6basalt7kernels49_GLOBAL__N__510e817f_16_shared_expert_cu_3993a7da25sigmoid_scale_rows_kernelEPfPKfi",
    // 44..49: Routed NVFP4 Experts + MoE Combine
    "_ZN6basalt7kernels3moe44_GLOBAL__N__848b0d71_11_moe_tile_cu_ffdd8cff11rows_kernelILb1EEEvPKfiPj",
    "_ZN6basalt7kernels2xt11gate_up_tmaILi2048ENS1_6TmaCfgILi2048ELi4ELi8ELi4ELb1ELi256ELi4EEELb1EEEvNS1_4PlanENS0_18NativeExpertLayoutEPKvPt",
    "_ZN6basalt7kernels2xt11gate_up_tmaILi2048ENS1_6TmaCfgILi2048ELi2ELi8ELi1ELb0ELi2048ELi1EEELb1EEEvNS1_4PlanENS0_18NativeExpertLayoutEPKvPt",
    "_ZN6basalt7kernels2xt8down_tmaILi512ENS1_6TmaCfgILi512ELi4ELi8ELi2ELb0ELi512ELi1EEELb1EEEvNS1_4PlanENS0_18NativeExpertLayoutEPKtPf",
    "_ZN6basalt7kernels2xt8down_tmaILi512ENS1_6TmaCfgILi512ELi8ELi8ELi2ELb0ELi512ELi1EEELb1EEEvNS1_4PlanENS0_18NativeExpertLayoutEPKtPf",
    "_ZN6basalt7kernels46_GLOBAL__N__3735c867_13_native_moe_cu_6ec5c7907combineEPKfS3_S3_Pfli",
    // 50..51: PLE Window
    "_ZN6basalt7kernels8ple_204854_GLOBAL__N__be7fec25_21_native_ple_postops_cu_72f7f7b219ple_win_rows_kernelENS2_10PleWinRowsE",
    "_ZN6basalt7kernels8ple_204854_GLOBAL__N__be7fec25_21_native_ple_postops_cu_72f7f7b219ple_win_conv_kernelEPfPKfS5_PKtS3_S3_i",
    // 52..62: QSA Select + Post + Attention
    "_ZN6basalt7kernels8q4_flash49_GLOBAL__N__47cefc46_16_qsa_dec_fused_cu_c020f1b115idx_post_kernelILb0EEEvNS0_12QsaDecKvPostENS0_11QsaDecQPostEiiiiiNS2_8RopeArgsE",
    "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3122block_scores_rg_kernelILi1ELi0EEEvPKflS4_S4_PKiilPfi",
    "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3122block_scores_rg_kernelILi2ELi0EEEvPKflS4_S4_PKiilPfi",
    "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3122block_scores_rg_kernelILi4ELi0EEEvPKflS4_S4_PKiilPfi",
    "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3122block_scores_rg_kernelILi4ELi4EEEvPKflS4_S4_PKiilPfi",
    "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3125block_topk_cluster_kernelILi8EEEvPKfPKillPi",
    "_ZN6basalt7kernels8q4_flash49_GLOBAL__N__47cefc46_16_qsa_dec_fused_cu_c020f1b114kv_post_kernelILb0ELb1EEEvNS0_12QsaDecKvPostEiiiNS2_8RopeArgsE",
    "_ZN6basalt7kernels8q4_flash49_GLOBAL__N__47cefc46_16_qsa_dec_fused_cu_c020f1b113q_post_kernelILb0EEEvNS0_11QsaDecQPostEiiiNS2_8RopeArgsE",
    "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede11verify_attnILi1ELi8ELi4ELb0EEEvNS2_8AttnArgsE",
    "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede11verify_attnILi2ELi4ELi1ELb0EEEvNS2_8AttnArgsE",
    "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede17verify_attn_mergeILb0EEEvNS2_8AttnArgsE",
    // 63..78: Dense SK (K=2048 -> CH=4, K=4096 -> CH=8) for T=1..8
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi1ELi4EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi2ELi4EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi3ELi4EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi4ELi4EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi5ELi4EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi6ELi4EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi7ELi4EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi8ELi4EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi1ELi8EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi2ELi8EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi3ELi8EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi4ELi8EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi5ELi8EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi6ELi8EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi7ELi8EEEvPKhPfiS4_S5_iS4_",
    "_ZN6basalt7kernels44_GLOBAL__N__18103632_11_dense_sk_cu_9a38bf0c15dense_sk_kernelILi8ELi8EEEvPKhPfiS4_S5_iS4_",
    // 79..97: Head (W8A8 + I8P screen/rows T=1..8 + Greedy Cluster Sampler)
    "_ZN6basalt7kernels46_GLOBAL__N__d5bfaef0_13_dense_w8a8_cu_aa93e34520w8a8_quantize_kernelEPKfPaPfii",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_pack_kernelEPhl",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da17i8p_screen_kernelILi1EEEvPKhPKfPKaS6_PfiiPKiPNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da17i8p_screen_kernelILi2EEEvPKhPKfPKaS6_PfiiPKiPNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da17i8p_screen_kernelILi3EEEvPKhPKfPKaS6_PfiiPKiPNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da17i8p_screen_kernelILi4EEEvPKhPKfPKaS6_PfiiPKiPNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da17i8p_screen_kernelILi5EEEvPKhPKfPKaS6_PfiiPKiPNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da17i8p_screen_kernelILi6EEEvPKhPKfPKaS6_PfiiPKiPNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da17i8p_screen_kernelILi7EEEvPKhPKfPKaS6_PfiiPKiPNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da17i8p_screen_kernelILi8EEEvPKhPKfPKaS6_PfiiPKiPNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi1EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi2EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi3EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi4EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi5EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi6EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi7EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi8EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE",
    "_ZN6basalt7kernels43_GLOBAL__N__76ec4c2a_10_sampler_cu_ba63258429sampler_greedy_cluster_kernelEPKfiPi",
    // 98..102: Verify State Commit (GDN + QSA indexer + PLE history) + Pinned Staging
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad23gdn_commit_begin_kernelEPNS0_9CommitCtlEPKiPVj",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad28gdn_commit_layers_dyn_kernelILi8EEEvNS0_15GdnCommitLayersEiPNS0_9CommitCtlE",
    "_ZN6basalt7kernels8q4_flash54_GLOBAL__N__c679195e_21_native_qsa_indexer_cu_1078a3b413commit_layersILb0EEEvNS0_15QsaCommitLayersEffffffPKiNS0_7RopeTabE",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad19copy_indexed_kernelEPfPKflPKil",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad16mtp_stage_kernelENS1_12MtpStageArgsE",
    // 103..113: Multi-slot segmented batch decode (`B = 1..16`, gdn_window + segmented PLE/QSA/commit)
    "_ZN6basalt7kernels46_GLOBAL__N__b050d4ec_13_gdn_window_cu_d7c0359712gates_kernelILi8EEEvNS0_10DecRecArgsEiPf",
    "_ZN6basalt7kernels46_GLOBAL__N__b050d4ec_13_gdn_window_cu_d7c0359715seg_conv_kernelILi2EEEvNS0_10DecRecArgsEPKNS0_6SegRowEmPKNS0_6SegDstEmmPKfi",
    "_ZN6basalt7kernels46_GLOBAL__N__b050d4ec_13_gdn_window_cu_d7c0359720rec_split_seg_kernelILi2EEEvNS0_10DecRecArgsEPKNS0_6SegRowEmPKNS0_6SegDstEmmPKfi",
    "_ZN6basalt7kernels46_GLOBAL__N__b050d4ec_13_gdn_window_cu_d7c0359715rec_norm_kernelENS0_10DecRecArgsEi",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad28gdn_commit_layers_seg_kernelILi8EEEvNS0_12GdnCommitSegEi",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad19ple_hist_seg_kernelEPfPKS2_PKNS0_6SegRowEli",
    "_ZN6basalt7kernels8ple_204854_GLOBAL__N__be7fec25_21_native_ple_postops_cu_72f7f7b223ple_win_conv_seg_kernelEPfPKfS5_PKtS3_S3_PKNS0_6SegRowE",
    "_ZN6basalt7kernels8q4_flash49_GLOBAL__N__47cefc46_16_qsa_dec_fused_cu_c020f1b118kv_post_seg_kernelILb0ELb1EEEvNS0_12QsaDecKvPostENS0_11QsaSegTableEiiiNS2_8RopeArgsE",
    "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3123block_scores_seg_kernelENS0_11QsaSegTableEPKfPKiilPfi",
    "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede11verify_attnILi1ELi8ELi4ELb1EEEvNS2_8AttnArgsE",
    "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede11verify_attnILi2ELi4ELi1ELb1EEEvNS2_8AttnArgsE",
    // 114..115: Stochastic GPU sampling (`sampler.cubin`: top_k <= 32 bitonic split + top_k <= 64 one-block)
    "_ZN6basalt7kernels43_GLOBAL__N__76ec4c2a_10_sampler_cu_ba63258419sampler_sort_kernelEPKfiPKiiNS0_13SamplerParamsEiiP4int2PjPiS5_iPfPKS6_",
    "_ZN6basalt7kernels43_GLOBAL__N__76ec4c2a_10_sampler_cu_ba63258424sampler_one_block_kernelEPKfiPKiiNS0_13SamplerParamsEPiS5_iPf",
    // 116..118: Batched speculative MTP verify & commit (`MAXT=8` segmented GDN + segmented QSA indexer commit)
    "_ZN6basalt7kernels8q4_flash54_GLOBAL__N__c679195e_21_native_qsa_indexer_cu_1078a3b410commit_segILb0EEEvNS0_12QsaSegCommitEffffffPKiNS0_7RopeTabE",
    "_ZN6basalt7kernels46_GLOBAL__N__b050d4ec_13_gdn_window_cu_d7c0359715seg_conv_kernelILi8EEEvNS0_10DecRecArgsEPKNS0_6SegRowEmPKNS0_6SegDstEmmPKfi",
    "_ZN6basalt7kernels46_GLOBAL__N__b050d4ec_13_gdn_window_cu_d7c0359720rec_split_seg_kernelILi8EEEvNS0_10DecRecArgsEPKNS0_6SegRowEmPKNS0_6SegDstEmmPKfi",
    // 119..132: 2-stage 1-bit sign-sketch screen + exact 0-ULP i8p refine (`dflash2.cubin`)
    "df2_lmhead_pack_1b_i8p_kernel",
    "df2_lmhead_x_bplanes_kernel",
    "df2_lmhead_screen_1b_m1_p2_kernel",
    "df2_lmhead_screen_1b_m2_p2_kernel",
    "df2_lmhead_screen_1b_m3_p2_kernel",
    "df2_lmhead_screen_1b_m4_p2_kernel",
    "df2_lmhead_screen_1b_m5_p2_kernel",
    "df2_lmhead_screen_1b_m6_p2_kernel",
    "df2_lmhead_screen_1b_m7_p2_kernel",
    "df2_lmhead_screen_1b_m8_p2_kernel",
    "df2_lmhead_select_global_kernel",
    "df2_lmhead_refine_i8p_kernel",
    "df2_lmhead_cand_argmax_kernel",
    "df2_lmhead_cand_sampler_topk_kernel",
};

fn validateCudaStepDims(
    f: *const qs.op_contract.Facts(CudaStepArg),
    s: CudaStepScalars,
) qs.op_contract.Error!qs.op_contract.Need(CudaStepArg, void) {
    const wf = f.get(.work) orelse return error.InvalidShape;
    if (wf.ndim != 1 or s.bytes == 0 or s.bytes > std.math.maxInt(i32)) return error.InvalidShape;
    if (@as(u64, @intCast(wf.shape[0])) < s.bytes) return error.InvalidShape;
    return .{ .dims = {}, .elems = .init(.{ .work = s.bytes }) };
}

const CUDA_STEP_CONTRACT: qs.op_contract.OpContract(CudaStepArg, CudaStepRoute, CudaStepScalars, void) = .{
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
    .kernels = .init(.{ .cuda = &CUDA_STEP_KERNELS }),
    .dims = validateCudaStepDims,
};

const CudaStepValidated = qs.op_contract.Validated(CudaStepRoute, void);

fn validateStepContract(buf_raw: *anyopaque, bytes: usize) qs.Error!CudaStepValidated {
    if (bytes == 0 or bytes > std.math.maxInt(i32)) return qs.Error.InvalidShape;
    const facts: qs.op_contract.Facts(CudaStepArg) = .init(.{
        .work = .{
            .dtype = .uint8,
            .ndim = 1,
            .shape = .{ @intCast(bytes), 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .buffer_id = @intFromPtr(buf_raw),
            .byte_offset = 0,
        },
    });
    return qs.op_contract.validate(&CUDA_STEP_CONTRACT, .cuda, &facts, .{ .bytes = bytes }) catch
        return qs.Error.InvalidShape;
}

// ============================================================================
// Compiled Kernel Set (all kernels needed for T=1..8 verify windows + commit)
// ============================================================================
pub const Kernels = struct {
    embed_rows: qs.Pipeline,
    broadcast_streams: qs.Pipeline,
    hc_down1_none_inj: qs.Pipeline,
    hc_down1_block_inj: qs.Pipeline,
    hc_down1_block_noinj: qs.Pipeline,
    hc_down1_parts_inj: qs.Pipeline,
    hc_down2_none_inj: qs.Pipeline,
    hc_down2_block_inj: qs.Pipeline,
    hc_down2_block_noinj: qs.Pipeline,
    hc_down2_parts_inj: qs.Pipeline,
    hc_enc_none_inj: qs.Pipeline,
    hc_enc_block_inj: qs.Pipeline,
    hc_enc_block_noinj: qs.Pipeline,
    hc_down_small: qs.Pipeline,
    hc_finish_inj: qs.Pipeline,
    hc_finish_noinj: qs.Pipeline,
    hc_up_latent: qs.Pipeline,
    hc_up_enc: qs.Pipeline,
    k_mid: [MAX_VERIFY_T]qs.Pipeline,
    bf16_mmvf: qs.Pipeline,
    bf16_mmvf_pair_1_2: qs.Pipeline,
    bf16_mmvf_pair_4_2: qs.Pipeline,
    bf16_mmvf_pair_8_2: qs.Pipeline,
    bf16_mmvf_pair_1_4: qs.Pipeline,
    bf16_mmvf_pair_4_4: qs.Pipeline,
    bf16_mmvf_pair_8_4: qs.Pipeline,
    bf16_mmvf_multi_4: qs.Pipeline,
    bf16_mmvf_multi_8: qs.Pipeline,
    route_plan1: qs.Pipeline,
    route_plan_few: qs.Pipeline,
    route_plan: qs.Pipeline,
    quantize_q8_1: qs.Pipeline,
    i8row_gemv_nosw: qs.Pipeline,
    i8row_gemv_sw: qs.Pipeline,
    q8p_chain: qs.Pipeline,
    swiglu_quantize_q8_1: qs.Pipeline,
    sigmoid_scale: qs.Pipeline,
    moe_rows_f16: qs.Pipeline,
    gate_up_tma_small: qs.Pipeline,
    gate_up_tma_bulk: qs.Pipeline,
    down_tma_64: qs.Pipeline,
    down_tma_128: qs.Pipeline,
    moe_combine: qs.Pipeline,
    ple_win_rows: qs.Pipeline,
    ple_win_conv: qs.Pipeline,
    qsa_idx_post: qs.Pipeline,
    qsa_block_scores_1: qs.Pipeline,
    qsa_block_scores_2: qs.Pipeline,
    qsa_block_scores_4: qs.Pipeline,
    qsa_block_scores_4x4: qs.Pipeline,
    qsa_block_topk_cluster: qs.Pipeline,
    qsa_kv_post: qs.Pipeline,
    qsa_q_post: qs.Pipeline,
    qsa_verify_attn_1: qs.Pipeline,
    qsa_verify_attn_wide: qs.Pipeline,
    qsa_verify_attn_merge: qs.Pipeline,
    dense_sk_4: [MAX_VERIFY_T]qs.Pipeline,
    dense_sk_8: [MAX_VERIFY_T]qs.Pipeline,
    w8a8_quantize: qs.Pipeline,
    i8p_pack: qs.Pipeline,
    i8p_screen: [MAX_VERIFY_T]qs.Pipeline,
    i8p_rows: [MAX_VERIFY_T]qs.Pipeline,
    sampler_greedy_cluster: qs.Pipeline,
    sampler_sort: qs.Pipeline,
    sampler_one_block: qs.Pipeline,
    gdn_commit_begin: qs.Pipeline,
    gdn_commit_layers: qs.Pipeline,
    qsa_commit_layers: qs.Pipeline,
    copy_indexed: qs.Pipeline,
    mtp_stage: qs.Pipeline,
    // Multi-slot segmented batch decode (`gdn_window.cubin` loaded when `load_batch_kernels` is true)
    gdn_gates: ?qs.Pipeline = null,
    gdn_seg_conv: ?qs.Pipeline = null,
    gdn_rec_split_seg: ?qs.Pipeline = null,
    gdn_seg_conv_8: ?qs.Pipeline = null,
    gdn_rec_split_seg_8: ?qs.Pipeline = null,
    gdn_rec_norm: ?qs.Pipeline = null,
    gdn_commit_layers_seg: qs.Pipeline,
    qsa_commit_seg: qs.Pipeline,
    ple_hist_seg: qs.Pipeline,
    ple_win_conv_seg: qs.Pipeline,
    qsa_kv_post_seg: qs.Pipeline,
    qsa_block_scores_seg: qs.Pipeline,
    qsa_verify_attn_seg_1: qs.Pipeline,
    qsa_verify_attn_seg_wide: qs.Pipeline,
    kgdag: qwen4_cuda.dispatch.KgdagPipelines,
    lmhead_1b: ?LmHead1bPipelines = null,

    pub const LmHead1bPipelines = struct {
        pack_1b_i8p: qs.Pipeline,
        x_bplanes: qs.Pipeline,
        screen_1b_p2: [MAX_VERIFY_T]qs.Pipeline,
        select_global: qs.Pipeline,
        refine_i8p: qs.Pipeline,
        cand_argmax: qs.Pipeline,
        cand_sampler_topk: qs.Pipeline,

        fn deinit(self: *LmHead1bPipelines) void {
            self.pack_1b_i8p.deinit();
            self.x_bplanes.deinit();
            for (&self.screen_1b_p2) |*p| p.deinit();
            self.select_global.deinit();
            self.refine_i8p.deinit();
            self.cand_argmax.deinit();
            self.cand_sampler_topk.deinit();
        }
    };

    pub fn loadFromBytes(
        dev: qs.Device,
        bytes: []const u8,
        sym: [:0]const u8,
        attrs: cuda.LaunchAttrs,
    ) !qs.Pipeline {
        const resolved = basalt_cubin.findFunctionSymbol(bytes, sym) catch |err| switch (err) {
            error.SymbolNotFound => sym,
            else => return err,
        };
        var p = try dev.compileKernel(.cubin, bytes, resolved, .fast);
        errdefer p.deinit();
        // Pin `kernel_id` to the canonical contract symbol so cubins compiled with a different
        // nvcc anonymous-namespace hash still pass `op_contract` validation.
        p.kernel_id = qs.op_contract.kernelId(sym);
        if (attrs.cluster_dim[0] != 0 or attrs.programmatic_dependent_launch) {
            try cuda.setKernelLaunchAttrs(p, attrs);
        }
        return p;
    }

    pub const CubinCache = struct {
        gpa: Allocator,
        dir: []const u8,
        manifest: basalt_cubin.Manifest,
        map: std.StringHashMapUnmanaged([]u8) = .empty,

        /// Test-only manifest override for synthetic host cubin directories (compiled out of
        /// non-test builds). Still runs full `Manifest.parse`, arch check, embedded-manifest
        /// exact equality check, and per-file SHA-256 verification.
        pub var test_override_manifest: if (@import("builtin").is_test) ?[]const u8 else void =
            if (@import("builtin").is_test) null else {};

        pub fn init(dev: qs.Device, gpa: Allocator, dir: []const u8) !CubinCache {
            const manifest_path = try std.fs.path.join(gpa, &.{ dir, basalt_cubin.MANIFEST_FILENAME });
            defer gpa.free(manifest_path);
            const manifest_bytes = readEntireFileAlloc(gpa, manifest_path) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidCubinManifest,
            };
            defer gpa.free(manifest_bytes);
            var manifest = try basalt_cubin.Manifest.parse(gpa, manifest_bytes);
            errdefer manifest.deinit();
            const cc = try cuda.computeCap(dev);
            try manifest.verifyArchForDevice(cc.major, cc.minor);
            if (comptime @import("builtin").is_test) {
                if (test_override_manifest) |ov| {
                    try manifest.verifyAgainstEmbeddedManifests(&.{ov});
                    return .{ .gpa = gpa, .dir = dir, .manifest = manifest };
                }
            }
            const embedded = qwen4_cuda.cubin_manifest.embedded_manifests;
            if (embedded.len > 0) {
                try manifest.verifyAgainstEmbeddedManifests(embedded);
            } else {
                try manifest.verifyAgainstCommittedReference();
            }
            return .{ .gpa = gpa, .dir = dir, .manifest = manifest };
        }

        pub fn deinit(self: *CubinCache) void {
            var it = self.map.iterator();
            while (it.next()) |e| {
                self.gpa.free(e.key_ptr.*);
                self.gpa.free(e.value_ptr.*);
            }
            self.map.deinit(self.gpa);
            self.manifest.deinit();
        }

        pub fn get(self: *CubinCache, file_name: []const u8) ![]const u8 {
            if (self.map.get(file_name)) |b| return b;
            const path = try std.fs.path.join(self.gpa, &.{ self.dir, file_name });
            defer self.gpa.free(path);
            const bytes = try readEntireFileAlloc(self.gpa, path);
            errdefer self.gpa.free(bytes);
            try self.manifest.verifyFile(file_name, bytes);
            const key = try self.gpa.dupe(u8, file_name);
            errdefer self.gpa.free(key);
            try self.map.put(self.gpa, key, bytes);
            return bytes;
        }
    };

    fn init(dev: qs.Device, gpa: Allocator, dir: []const u8, load_batch_kernels: bool, vr_opt: ?*cond_graph.CondGraphRunner) !Kernels {
        const plain: cuda.LaunchAttrs = .{};
        const pdl: cuda.LaunchAttrs = .{ .programmatic_dependent_launch = true };
        const cluster8_pdl: cuda.LaunchAttrs = .{ .cluster_dim = .{ 8, 1, 1 }, .programmatic_dependent_launch = true };
        const K = CUDA_STEP_KERNELS;

        var cache = try CubinCache.init(dev, gpa, dir);
        defer cache.deinit();

        // Track every loaded pipeline so partial load failures cleanly release all prior modules.
        var loaded: std.ArrayListUnmanaged(qs.Pipeline) = .empty;
        defer loaded.deinit(gpa);
        errdefer for (loaded.items) |*p| p.deinit();

        const load = struct {
            fn f(
                c: *CubinCache,
                list: *std.ArrayListUnmanaged(qs.Pipeline),
                d: qs.Device,
                a: Allocator,
                vr: ?*cond_graph.CondGraphRunner,
                file_name: []const u8,
                sym: [:0]const u8,
                attrs: cuda.LaunchAttrs,
            ) !qs.Pipeline {
                const bytes = try c.get(file_name);
                var p = try loadFromBytes(d, bytes, sym, attrs);
                errdefer p.deinit();
                if (vr) |r| {
                    r.registerKernel(p, file_name, bytes, sym, attrs) catch {};
                }
                try list.append(a, p);
                return p;
            }
        }.f;

        var k_mid: [MAX_VERIFY_T]qs.Pipeline = undefined;
        var dense_sk_4: [MAX_VERIFY_T]qs.Pipeline = undefined;
        var dense_sk_8: [MAX_VERIFY_T]qs.Pipeline = undefined;
        var i8p_screen: [MAX_VERIFY_T]qs.Pipeline = undefined;
        var i8p_rows: [MAX_VERIFY_T]qs.Pipeline = undefined;
        for (0..MAX_VERIFY_T) |i| {
            k_mid[i] = try load(&cache, &loaded, dev, gpa, vr_opt, "mid_chain_a3b.cubin", K[18 + i], pdl);
            dense_sk_4[i] = try load(&cache, &loaded, dev, gpa, vr_opt, "dense_sk.cubin", K[63 + i], pdl);
            dense_sk_8[i] = try load(&cache, &loaded, dev, gpa, vr_opt, "dense_sk.cubin", K[71 + i], pdl);
            i8p_screen[i] = try load(&cache, &loaded, dev, gpa, vr_opt, "i8p_head.cubin", K[81 + i], pdl);
            i8p_rows[i] = try load(&cache, &loaded, dev, gpa, vr_opt, "i8p_head.cubin", K[89 + i], pdl);
        }
        const kgdag_bytes = try cache.get(qwen4_cuda.dispatch.KGDAG_CUBIN_FILENAME);
        var kgdag = try qwen4_cuda.dispatch.KgdagPipelines.initFromCubinBytes(dev, kgdag_bytes);
        errdefer kgdag.deinit();
        if (vr_opt) |r| {
            const kn = qwen4_cuda.dispatch.KGDAG_KERNEL_NAMES;
            const kfile = qwen4_cuda.dispatch.KGDAG_CUBIN_FILENAME;
            r.registerKernel(kgdag.broadcast_streams, kfile, kgdag_bytes, kn[0], plain) catch {};
            r.registerKernel(kgdag.add_streams_broadcast, kfile, kgdag_bytes, kn[1], pdl) catch {};
            r.registerKernel(kgdag.sigmoid_scale_rows, kfile, kgdag_bytes, kn[2], pdl) catch {};
            r.registerKernel(kgdag.moe_combine, kfile, kgdag_bytes, kn[3], pdl) catch {};
            r.registerKernel(kgdag.gr_post, kfile, kgdag_bytes, kn[4], pdl) catch {};
            r.registerKernel(kgdag.mask_unmapped, kfile, kgdag_bytes, kn[5], plain) catch {};
            r.registerKernel(kgdag.copy_i32, kfile, kgdag_bytes, kn[6], plain) catch {};
            r.registerKernel(kgdag.copy_f4, kfile, kgdag_bytes, kn[7], plain) catch {};
        }

        const gdn_gates = if (load_batch_kernels) try load(&cache, &loaded, dev, gpa, vr_opt, "gdn_window.cubin", K[103], pdl) else null;
        const gdn_seg_conv = if (load_batch_kernels) try load(&cache, &loaded, dev, gpa, vr_opt, "gdn_window.cubin", K[104], pdl) else null;
        const gdn_rec_split_seg = if (load_batch_kernels) try load(&cache, &loaded, dev, gpa, vr_opt, "gdn_window.cubin", K[105], pdl) else null;
        const gdn_seg_conv_8 = if (load_batch_kernels) try load(&cache, &loaded, dev, gpa, vr_opt, "gdn_window.cubin", K[117], pdl) else null;
        const gdn_rec_split_seg_8 = if (load_batch_kernels) try load(&cache, &loaded, dev, gpa, vr_opt, "gdn_window.cubin", K[118], pdl) else null;
        const gdn_rec_norm = if (load_batch_kernels) try load(&cache, &loaded, dev, gpa, vr_opt, "gdn_window.cubin", K[106], pdl) else null;

        return .{
            .embed_rows = try load(&cache, &loaded, dev, gpa, vr_opt, "iq_kernels.cubin", K[0], plain),
            .broadcast_streams = try load(&cache, &loaded, dev, gpa, vr_opt, "verify_kernels.cubin", K[1], plain),
            .hc_down1_none_inj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[2], plain),
            .hc_down1_block_inj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[3], pdl),
            .hc_down1_block_noinj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[4], pdl),
            .hc_down1_parts_inj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[5], pdl),
            .hc_down2_none_inj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[6], plain),
            .hc_down2_block_inj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[7], pdl),
            .hc_down2_block_noinj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[8], pdl),
            .hc_down2_parts_inj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[9], pdl),
            .hc_enc_none_inj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[10], plain),
            .hc_enc_block_inj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[11], pdl),
            .hc_enc_block_noinj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[12], pdl),
            .hc_down_small = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[13], pdl),
            .hc_finish_inj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[14], pdl),
            .hc_finish_noinj = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[15], pdl),
            .hc_up_latent = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[16], pdl),
            .hc_up_enc = try load(&cache, &loaded, dev, gpa, vr_opt, "hc_fp8_mix.cubin", K[17], pdl),
            .k_mid = k_mid,
            .bf16_mmvf = try load(&cache, &loaded, dev, gpa, vr_opt, "native_bf16.cubin", K[26], plain),
            .bf16_mmvf_pair_1_2 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_bf16.cubin", K[27], pdl),
            .bf16_mmvf_pair_4_2 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_bf16.cubin", K[28], pdl),
            .bf16_mmvf_pair_8_2 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_bf16.cubin", K[29], pdl),
            .bf16_mmvf_pair_1_4 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_bf16.cubin", K[30], plain),
            .bf16_mmvf_pair_4_4 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_bf16.cubin", K[31], plain),
            .bf16_mmvf_pair_8_4 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_bf16.cubin", K[32], plain),
            .bf16_mmvf_multi_4 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_bf16.cubin", K[33], plain),
            .bf16_mmvf_multi_8 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_bf16.cubin", K[34], plain),
            .route_plan1 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_router.cubin", K[35], pdl),
            .route_plan_few = try load(&cache, &loaded, dev, gpa, vr_opt, "native_router.cubin", K[36], pdl),
            .route_plan = try load(&cache, &loaded, dev, gpa, vr_opt, "native_router.cubin", K[37], pdl),
            .quantize_q8_1 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_mmvq.cubin", K[38], pdl),
            .i8row_gemv_nosw = try load(&cache, &loaded, dev, gpa, vr_opt, "native_mmvq.cubin", K[39], plain),
            .i8row_gemv_sw = try load(&cache, &loaded, dev, gpa, vr_opt, "native_mmvq.cubin", K[40], plain),
            .q8p_chain = try load(&cache, &loaded, dev, gpa, vr_opt, "native_mmvq.cubin", K[41], pdl),
            .swiglu_quantize_q8_1 = try load(&cache, &loaded, dev, gpa, vr_opt, "native_mmvq.cubin", K[42], pdl),
            .sigmoid_scale = try load(&cache, &loaded, dev, gpa, vr_opt, "shared_expert.cubin", K[43], pdl),
            .moe_rows_f16 = try load(&cache, &loaded, dev, gpa, vr_opt, "moe_tile.cubin", K[44], plain),
            .gate_up_tma_small = try load(&cache, &loaded, dev, gpa, vr_opt, "moe_tile.cubin", K[45], pdl),
            .gate_up_tma_bulk = try load(&cache, &loaded, dev, gpa, vr_opt, "moe_tile.cubin", K[46], pdl),
            .down_tma_64 = try load(&cache, &loaded, dev, gpa, vr_opt, "moe_tile.cubin", K[47], pdl),
            .down_tma_128 = try load(&cache, &loaded, dev, gpa, vr_opt, "moe_tile.cubin", K[48], pdl),
            .moe_combine = try load(&cache, &loaded, dev, gpa, vr_opt, "native_moe.cubin", K[49], pdl),
            .ple_win_rows = try load(&cache, &loaded, dev, gpa, vr_opt, "native_ple_postops.cubin", K[50], plain),
            .ple_win_conv = try load(&cache, &loaded, dev, gpa, vr_opt, "native_ple_postops.cubin", K[51], plain),
            .qsa_idx_post = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_dec_fused.cubin", K[52], pdl),
            .qsa_block_scores_1 = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_select.cubin", K[53], pdl),
            .qsa_block_scores_2 = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_select.cubin", K[54], pdl),
            .qsa_block_scores_4 = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_select.cubin", K[55], pdl),
            .qsa_block_scores_4x4 = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_select.cubin", K[56], pdl),
            .qsa_block_topk_cluster = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_select.cubin", K[57], cluster8_pdl),
            .qsa_kv_post = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_dec_fused.cubin", K[58], plain),
            .qsa_q_post = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_dec_fused.cubin", K[59], plain),
            .qsa_verify_attn_1 = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_dec_attn.cubin", K[60], pdl),
            .qsa_verify_attn_wide = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_dec_attn.cubin", K[61], pdl),
            .qsa_verify_attn_merge = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_dec_attn.cubin", K[62], pdl),
            .dense_sk_4 = dense_sk_4,
            .dense_sk_8 = dense_sk_8,
            .w8a8_quantize = try load(&cache, &loaded, dev, gpa, vr_opt, "dense_w8a8.cubin", K[79], pdl),
            .i8p_pack = try load(&cache, &loaded, dev, gpa, vr_opt, "i8p_head.cubin", K[80], plain),
            .i8p_screen = i8p_screen,
            .i8p_rows = i8p_rows,
            .sampler_greedy_cluster = try load(&cache, &loaded, dev, gpa, vr_opt, "sampler.cubin", K[97], cluster8_pdl),
            .sampler_sort = try load(&cache, &loaded, dev, gpa, vr_opt, "sampler.cubin", K[114], plain),
            .sampler_one_block = try load(&cache, &loaded, dev, gpa, vr_opt, "sampler.cubin", K[115], plain),
            .gdn_commit_begin = try load(&cache, &loaded, dev, gpa, vr_opt, "verify_kernels.cubin", K[98], plain),
            .gdn_commit_layers = try load(&cache, &loaded, dev, gpa, vr_opt, "verify_kernels.cubin", K[99], plain),
            .qsa_commit_layers = try load(&cache, &loaded, dev, gpa, vr_opt, "native_qsa_indexer.cubin", K[100], plain),
            .copy_indexed = try load(&cache, &loaded, dev, gpa, vr_opt, "verify_kernels.cubin", K[101], plain),
            .mtp_stage = try load(&cache, &loaded, dev, gpa, vr_opt, "verify_kernels.cubin", K[102], plain),
            .gdn_gates = gdn_gates,
            .gdn_seg_conv = gdn_seg_conv,
            .gdn_rec_split_seg = gdn_rec_split_seg,
            .gdn_seg_conv_8 = gdn_seg_conv_8,
            .gdn_rec_split_seg_8 = gdn_rec_split_seg_8,
            .gdn_rec_norm = gdn_rec_norm,
            .gdn_commit_layers_seg = try load(&cache, &loaded, dev, gpa, vr_opt, "verify_kernels.cubin", K[107], plain),
            .qsa_commit_seg = try load(&cache, &loaded, dev, gpa, vr_opt, "native_qsa_indexer.cubin", K[116], plain),
            .ple_hist_seg = try load(&cache, &loaded, dev, gpa, vr_opt, "verify_kernels.cubin", K[108], plain),
            .ple_win_conv_seg = try load(&cache, &loaded, dev, gpa, vr_opt, "native_ple_postops.cubin", K[109], plain),
            .qsa_kv_post_seg = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_dec_fused.cubin", K[110], plain),
            .qsa_block_scores_seg = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_select.cubin", K[111], pdl),
            .qsa_verify_attn_seg_1 = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_dec_attn.cubin", K[112], pdl),
            .qsa_verify_attn_seg_wide = try load(&cache, &loaded, dev, gpa, vr_opt, "qsa_dec_attn.cubin", K[113], pdl),
            .kgdag = kgdag,
            .lmhead_1b = try loadLmHead1bOpt(dev, gpa, &cache, vr_opt, pdl, plain),
        };
    }

    fn loadLmHead1bOpt(
        dev: qs.Device,
        gpa: Allocator,
        cache: *CubinCache,
        vr_opt: ?*cond_graph.CondGraphRunner,
        pdl: cuda.LaunchAttrs,
        plain: cuda.LaunchAttrs,
    ) !?LmHead1bPipelines {
        const K = CUDA_STEP_KERNELS;
        if (!cache.manifest.digests.contains("dflash2.cubin")) return null;
        // Propagate CubinChecksumMismatch / read errors fail-closed instead of silently falling back.
        const df2_bytes = try cache.get("dflash2.cubin");

        var loc: std.ArrayListUnmanaged(qs.Pipeline) = .empty;
        var ok = false;
        defer {
            if (!ok) for (loc.items) |*p| p.deinit();
            loc.deinit(gpa);
        }

        const loadOne = struct {
            fn f(
                d: qs.Device,
                bytes: []const u8,
                list: *std.ArrayListUnmanaged(qs.Pipeline),
                a: Allocator,
                vr: ?*cond_graph.CondGraphRunner,
                sym: [:0]const u8,
                attrs: cuda.LaunchAttrs,
            ) !qs.Pipeline {
                var p = try loadFromBytes(d, bytes, sym, attrs);
                errdefer p.deinit();
                if (vr) |r| r.registerKernel(p, "dflash2.cubin", bytes, sym, attrs) catch {};
                try list.append(a, p);
                return p;
            }
        }.f;

        const pack = loadOne(dev, df2_bytes, &loc, gpa, vr_opt, K[119], plain) catch |err| switch (err) {
            error.SymbolNotFound => return null,
            else => return err,
        };
        const xbp = loadOne(dev, df2_bytes, &loc, gpa, vr_opt, K[120], pdl) catch |err| switch (err) {
            error.SymbolNotFound => return null,
            else => return err,
        };
        var scr: [MAX_VERIFY_T]qs.Pipeline = undefined;
        for (0..MAX_VERIFY_T) |mi| {
            scr[mi] = loadOne(dev, df2_bytes, &loc, gpa, vr_opt, K[121 + mi], pdl) catch |err| switch (err) {
                error.SymbolNotFound => return null,
                else => return err,
            };
        }
        const sel = loadOne(dev, df2_bytes, &loc, gpa, vr_opt, K[129], pdl) catch |err| switch (err) {
            error.SymbolNotFound => return null,
            else => return err,
        };
        const ref = loadOne(dev, df2_bytes, &loc, gpa, vr_opt, K[130], pdl) catch |err| switch (err) {
            error.SymbolNotFound => return null,
            else => return err,
        };
        const argm = loadOne(dev, df2_bytes, &loc, gpa, vr_opt, K[131], pdl) catch |err| switch (err) {
            error.SymbolNotFound => return null,
            else => return err,
        };
        const samp = loadOne(dev, df2_bytes, &loc, gpa, vr_opt, K[132], pdl) catch |err| switch (err) {
            error.SymbolNotFound => return null,
            else => return err,
        };
        ok = true;
        return .{
            .pack_1b_i8p = pack,
            .x_bplanes = xbp,
            .screen_1b_p2 = scr,
            .select_global = sel,
            .refine_i8p = ref,
            .cand_argmax = argm,
            .cand_sampler_topk = samp,
        };
    }

    fn deinit(self: *Kernels) void {
        inline for (comptime std.meta.fieldNames(Kernels)) |name| {
            const fld = &@field(self, name);
            if (@TypeOf(fld.*) == qs.Pipeline) {
                fld.deinit();
            } else if (@TypeOf(fld.*) == ?qs.Pipeline) {
                if (fld.*) |*p| p.deinit();
            } else if (@TypeOf(fld.*) == ?LmHead1bPipelines) {
                if (fld.*) |*p| p.deinit();
            } else if (@TypeOf(fld.*) == qwen4_cuda.dispatch.KgdagPipelines) {
                fld.deinit();
            } else {
                for (fld) |*p| p.deinit();
            }
        }
    }
};

pub fn CudaEnc(comptime Route: type) type {
    return struct {
        enc: *qs.Encoder,
        validated: qs.op_contract.Validated(Route, void),
        raw_rec: ?*cond_graph.Recorder = null,

        pub fn init(enc: *qs.Encoder, validated: qs.op_contract.Validated(Route, void)) @This() {
            return .{ .enc = enc, .validated = validated };
        }
        pub fn initRecorder(enc: *qs.Encoder, validated: qs.op_contract.Validated(Route, void), rec: *cond_graph.Recorder) @This() {
            return .{ .enc = enc, .validated = validated, .raw_rec = rec };
        }
        pub inline fn cmdCount(self: @This(), rg_opt: ?*const qs.ReplayGraph) u32 {
            if (self.raw_rec) |r| return @intCast(r.cmdCount());
            if (rg_opt) |rg| return @intCast(rg.cmdCount());
            return 0;
        }
        pub inline fn bind(self: @This(), pipe: qs.Pipeline) qs.Error!void {
            if (self.raw_rec) |r| {
                r.bind(pipe);
                return;
            }
            try self.enc.bindPipeline(self.validated.ticket(), pipe);
            try self.enc.setThreadgroupMemory(0, 0);
        }
        pub inline fn setVal(self: @This(), val_ptr: anytype, slot: u32) qs.Error!void {
            const T = std.meta.Child(@TypeOf(val_ptr));
            if (self.raw_rec) |r| {
                r.setArgValue(T, val_ptr, slot) catch return qs.Error.OutOfMemory;
                return;
            }
            try self.enc.setValue(T, val_ptr, slot);
        }
        pub inline fn setShared(self: @This(), len: usize) qs.Error!void {
            if (self.raw_rec) |r| {
                r.setShared(len);
                return;
            }
            try self.enc.setThreadgroupMemory(len, 0);
        }
        pub inline fn launch(self: @This(), grid: [3]u32, block: [3]u32) qs.Error!void {
            if (self.raw_rec) |r| {
                r.launch(grid, block) catch return qs.Error.OutOfMemory;
                return;
            }
            try self.enc.launchThreadgroups(self.validated.ticket(), grid, block);
        }
    };
}

const StepEnc = CudaEnc(CudaStepRoute);

// ============================================================================
// Per-Layer Resolved Device Addresses
// ============================================================================
pub const LayerAddrs = struct {
    is_qsa: bool = false,
    gdn_idx: usize = 0,
    qsa_idx: usize = 0,

    // Hyper-connections
    hc_attn_norm: u64 = 0,
    hc_attn_down_codes: u64 = 0,
    hc_attn_down_scales: u64 = 0,
    hc_attn_up_codes: u64 = 0,
    hc_attn_up_scales: u64 = 0,
    hc_attn_inject: u64 = 0,

    hc_ffn_norm: u64 = 0,
    hc_ffn_down_codes: u64 = 0,
    hc_ffn_down_scales: u64 = 0,
    hc_ffn_up_codes: u64 = 0,
    hc_ffn_up_scales: u64 = 0,
    hc_ffn_inject: u64 = 0,

    // GDN weights
    attn_qkv: u64 = 0,
    attn_qkv_s: u64 = 0,
    attn_gate: u64 = 0,
    attn_gate_s: u64 = 0,
    ssm_out: u64 = 0,
    ssm_out_s: u64 = 0,
    ssm_conv1d: u64 = 0,
    ssm_alpha: u64 = 0,
    ssm_beta: u64 = 0,
    ssm_dt_bias: u64 = 0,
    ssm_a: u64 = 0,
    ssm_norm: u64 = 0,

    // QSA weights
    attn_q: u64 = 0,
    attn_q_s: u64 = 0,
    attn_k: u64 = 0,
    attn_k_s: u64 = 0,
    attn_v: u64 = 0,
    attn_v_s: u64 = 0,
    attn_output: u64 = 0,
    attn_output_s: u64 = 0,
    attn_q_norm: u64 = 0,
    attn_k_norm: u64 = 0,
    idx_q_proj: u64 = 0,
    idx_k_proj: u64 = 0,
    idx_q_i8_w: u64 = 0,
    idx_q_i8_s: u64 = 0,
    idx_k_i8_w: u64 = 0,
    idx_k_i8_s: u64 = 0,
    idx_q_norm: u64 = 0,
    idx_k_norm: u64 = 0,

    // MoE + shared expert
    router: u64 = 0,
    shexp_gate_inp: u64 = 0,
    shexp_gate_w: u64 = 0,
    shexp_gate_s: u64 = 0,
    shexp_up_w: u64 = 0,
    shexp_up_s: u64 = 0,
    shexp_down_w: u64 = 0,
    shexp_down_s: u64 = 0,
};

pub const PleAddrs = struct {
    key_bf16: u64 = 0,
    value_bf16: u64 = 0,
    norm_key: u64 = 0,
    norm_query: u64 = 0,
    norm_conv: u64 = 0,
    conv1d_f16: u64 = 0,
};

pub const HeadAddrs = struct {
    hc_norm: u64 = 0,
    hc_down_codes: u64 = 0,
    hc_down_scales: u64 = 0,
    hc_up_codes: u64 = 0,
    hc_up_scales: u64 = 0,
    head_codes: u64 = 0,
    head_scales: u64 = 0,
};

pub const QsaLayerState = struct {
    k_q: u64,
    v_q: u64,
    k_scale: u64,
    v_scale: u64,
    idx_tail: u64,
    idx_dead: u64,
    idx_pooled: u64,
    idx_block_pos: u64,
};

// ============================================================================
// File Helpers (single-owner `src/shared/pack_fs.zig` boundary, #45)
// ============================================================================
pub fn cPreadAll(fd: c_int, offset: u64, dst: []u8) !void {
    try pack_fs.readFdAt(fd, offset, dst);
}

/// Reads `dst` from `fd` at `offset` across up to 4 concurrent reader threads to saturate
/// Linux page-cache copy bandwidth (~16+ GB/s) when staging into page-locked DMA buffers.
pub fn cPreadParallel(fd: c_int, offset: u64, dst: []u8) !void {
    if (dst.len < (8 << 20)) return cPreadAll(fd, offset, dst);
    const n_thr: usize = 4;
    const Stripe = struct {
        fd: c_int,
        offset: u64,
        dst: []u8,
        err: ?anyerror = null,

        fn run(s: *@This()) void {
            cPreadAll(s.fd, s.offset, s.dst) catch |e| {
                s.err = e;
            };
        }
    };
    var stripes: [n_thr]Stripe = undefined;
    var threads: [n_thr]?std.Thread = @splat(null);
    const chunk = ((dst.len + n_thr - 1) / n_thr + 4095) & ~@as(usize, 4095);
    for (0..n_thr) |i| {
        const s0 = @min(i * chunk, dst.len);
        const e0 = @min(s0 + chunk, dst.len);
        stripes[i] = .{ .fd = fd, .offset = offset + s0, .dst = dst[s0..e0] };
        if (i > 0 and s0 < e0) {
            threads[i] = std.Thread.spawn(.{}, Stripe.run, .{&stripes[i]}) catch null;
            if (threads[i] == null) stripes[i].run();
        }
    }
    if (stripes[0].dst.len > 0) stripes[0].run();
    for (1..n_thr) |i| {
        if (threads[i]) |thr| thr.join();
    }
    for (stripes) |s| {
        if (s.err) |e| return e;
    }
}

pub fn readEntireFileAlloc(gpa: Allocator, path: []const u8) ![]u8 {
    return pack_fs.readOperatorFile(gpa, path, 64 << 20);
}

/// Uploads a file range into a newly allocated device buffer.
/// When `staging_alt` is provided (two `.host_pinned` 64 MiB buffers), overlaps background
/// file reads of the next chunk with full-speed pinned PCIe DMA of the current chunk.
pub fn uploadFileRange(
    dev: qs.Device,
    stream: qs.Stream,
    hc: *qs.HoldContext,
    fd: c_int,
    file_offset: u64,
    total_bytes: usize,
    staging: []u8,
) !qs.Buffer {
    return uploadFileRangePipelined(dev, stream, hc, fd, file_offset, total_bytes, staging, null);
}

pub fn uploadFileRangePipelined(
    dev: qs.Device,
    stream: qs.Stream,
    hc: *qs.HoldContext,
    fd: c_int,
    file_offset: u64,
    total_bytes: usize,
    staging_a: []u8,
    staging_b_opt: ?[]u8,
) !qs.Buffer {
    var buf = try qs.Buffer.allocDomainWithHoldContext(dev, total_bytes, .device_local, hc);
    errdefer buf.deinit();
    const chunk_cap = staging_a.len;
    if (staging_b_opt == null or total_bytes <= chunk_cap) {
        var off: usize = 0;
        while (off < total_bytes) {
            const chunk = @min(chunk_cap, total_bytes - off);
            try cPreadParallel(fd, file_offset + off, staging_a[0..chunk]);
            try buf.copyFromHost(stream, off, staging_a[0..chunk]);
            off += chunk;
        }
        return buf;
    }

    const staging_b = staging_b_opt.?;
    const bufs = [2][]u8{ staging_a, staging_b[0..@min(chunk_cap, staging_b.len)] };
    const ReadJob = struct {
        fd: c_int,
        offset: u64,
        dst: []u8,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            cPreadParallel(self.fd, self.offset, self.dst) catch |e| {
                self.err = e;
            };
        }
    };

    var cur_idx: usize = 0;
    var off: usize = 0;
    var cur_len: usize = @min(bufs[0].len, total_bytes);
    try cPreadParallel(fd, file_offset, bufs[0][0..cur_len]);

    while (off < total_bytes) {
        const next_off = off + cur_len;
        const next_idx = cur_idx ^ 1;
        var next_len: usize = 0;
        var job: ReadJob = undefined;
        var reader: ?std.Thread = null;
        if (next_off < total_bytes) {
            next_len = @min(bufs[next_idx].len, total_bytes - next_off);
            job = .{ .fd = fd, .offset = file_offset + next_off, .dst = bufs[next_idx][0..next_len] };
            reader = std.Thread.spawn(.{}, ReadJob.run, .{&job}) catch null;
            if (reader == null) {
                try cPreadAll(fd, job.offset, job.dst);
            }
        }
        const copy_res = buf.copyFromHost(stream, off, bufs[cur_idx][0..cur_len]);
        if (reader) |thr| thr.join();
        try copy_res;
        if (next_off < total_bytes) {
            if (job.err) |e| return e;
        }
        off = next_off;
        cur_idx = next_idx;
        cur_len = next_len;
    }
    return buf;
}

pub fn spinWaitNonNegWithEvent(slot: *const i32, ev_opt: ?*const cuda.GpuEvent) qs.Error!i32 {
    var spins: u32 = 0;
    var t0_ns: i128 = 0;
    while (true) {
        const v = @atomicLoad(i32, slot, .acquire);
        if (v >= 0) return v;
        std.atomic.spinLoopHint();
        spins +%= 1;
        if ((spins & 4095) == 0) {
            if (ev_opt) |ev| {
                const done = ev.isComplete() catch return qs.Error.CommandBufferExecutionFailed;
                if (done) {
                    const final_v = @atomicLoad(i32, slot, .acquire);
                    if (final_v >= 0) return final_v;
                    return qs.Error.CommandBufferExecutionFailed;
                }
            }
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            const now_ns = @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
            if (t0_ns == 0) {
                t0_ns = now_ns;
            } else if (now_ns - t0_ns > 20 * 1_000_000_000) {
                return qs.Error.CommandBufferExecutionFailed;
            }
        }
    }
}

pub fn spinWaitNonNeg(slot: *const i32) qs.Error!i32 {
    return spinWaitNonNegWithEvent(slot, null);
}

pub const CudaSlotState = struct {
    gdn_state_buf: qs.Buffer,
    gdn_base: u64,
    qsa_state_buf: qs.Buffer,
    qsa_states: [N_QSA_LAYERS]QsaLayerState,
    ple_hist_buf: qs.Buffer,
    ple_hist_base: u64,
    prev_tokens: [2]i32 = .{ -1, -1 },

    fn deinit(self: *CudaSlotState) void {
        self.ple_hist_buf.deinit();
        self.qsa_state_buf.deinit();
        self.gdn_state_buf.deinit();
    }
};

// ============================================================================
// CudaExecutor
// ============================================================================
pub const CudaExecutor = struct {
    gpa: Allocator,
    dev: qs.Device,
    stream: qs.Stream,
    hc: *qs.HoldContext,
    commit_stream: qs.Stream,
    commit_hc: *qs.HoldContext,
    commit_cmd: ?qs.CommandBuffer = null,
    commit_done_ev: cuda.GpuEvent,
    step_done_ev: cuda.GpuEvent,
    unusable: bool = false,
    kernels: Kernels,
    pack: basalt_pack.ValidatedQwen4Pack,

    // Weight VRAM buffers
    dense_buf: qs.Buffer,
    dense_i8_buf: qs.Buffer,
    hc_fp8_buf: qs.Buffer,
    head_i8_buf: qs.Buffer,
    emb_buf: qs.Buffer, // Full Q8_0 embedding table in page-locked mapped host memory (saves ~500 MiB VRAM)
    emb_hot_buf: qs.Buffer, // First EMB_HOT_ROWS (8192) hot rows resident in VRAM (17 MiB)
    experts_buf: qs.Buffer,

    // Expert residency tables (all 10,240 experts resident 1:1)
    d_res_buf: qs.Buffer,
    slot_off_buf: qs.Buffer,
    plan_err_buf: qs.Buffer,

    // Per-slot model state VRAM buffers (1..=MAX_CONCURRENT_SLOTS)
    slot_states: []CudaSlotState,
    max_slots: usize,
    sm_count: u32,
    gdn_tmaps: [N_GDN_LAYERS]cuda.TensorMap, // bound to slot 0 for proven solo CUDA Graph fast path
    qsa_page_table_buf: qs.Buffer,
    d_qsa_slots_buf: qs.Buffer, // [N_QSA_LAYERS][max_slots]QsaSegSlot
    d_ple_slots_buf: qs.Buffer, // [max_slots]u64 (ple_hist_base per slot)
    max_cells: usize,
    max_blocks: usize,

    // PLE storage on host (10.73 GiB IQ4_NL): controlled by single-owner `ple_mode` (`auto`|`resident`|`cached`)
    // + `ple_cache_mb` from `src/shared/ple_storage.zig`:
    // - `.resident`: `mmap(MAP_PRIVATE | MAP_POPULATE)` into host RAM (`ple_map_ptr != null`).
    // - `.cached`: on-demand `pread` + bounded sharded CLOCK `PleRowCache` (`ple_map_ptr == null`).
    model_fd: c_int,
    ple_mode: ple_storage.PleMode = .resident,
    ple_map_ptr: ?[*]const u8 = null,
    ple_map_len: usize = 0,
    ple_data_offset_in_map: usize = 0,
    ple_data_file_offset: u64 = 0,
    ple_row_cache: ?ple_storage.PleRowCache = null,
    // Inline PLE prefetch state (populated during `MtpDrafter.draft()` while CPU spins on GPU)
    pre_ple_count: usize = 0,
    pre_ple_start_prev: [2]i32 = .{ 0, 0 },
    pre_ple_cur_prev: [2]i32 = .{ 0, 0 },
    pre_ple_toks: [MAX_VERIFY_T]i32 = @splat(0),

    // Decode/verify/batch workspace VRAM buffer + offsets (sized for `max_work_rows`: 8 solo, up to 64 batched)
    max_work_rows: usize,
    prefill_chunk_max: usize = 2048,
    work_buf: qs.Buffer,
    work_base: u64,
    // Pinned host staging for per-window/per-batch inputs, commit params, and outputs
    host_io: qs.Buffer,
    host_io_base: u64,
    hio_sampler_params: usize,
    hio_commit: usize,
    hio_out_tok: usize,
    hio_out_sampled: usize,
    hio_total: usize,
    // Pre-recorded CUDA Graphs for solo T=1..8 verify windows, state commit, B=1..16 plain batch, and Rb<=64 batched MTP verify
    verify_runner: ?cond_graph.CondGraphRunner = null,
    verify_plain: [MAX_VERIFY_T]cond_graph.CUgraphExec = @splat(null),
    verify_plain_full: [MAX_VERIFY_T]cond_graph.CUgraphExec = @splat(null),
    commit_plain: cond_graph.CUgraphExec = null,
    last_verify_committed_df2: bool = false,
    last_verify_pos0: i32 = -1,
    verify_graphs: [MAX_VERIFY_T]?qs.ReplayGraph = @splat(null),
    verify_graphs_full: [MAX_VERIFY_T]?qs.ReplayGraph = @splat(null),
    // Lazy 1-bit sign-sketch `lm_head` index (67.5 MiB VRAM, packed from i8p `head_codes` in ~1.5 ms on first verify)
    lmhead_1b_bits_buf: ?qs.Buffer = null,
    lmhead_1b_alpha_buf: ?qs.Buffer = null,
    lmhead_1b_bits: u64 = 0,
    lmhead_1b_alpha: u64 = 0,
    use_lmhead_1b: bool = false,
    lmhead_1b_tried: bool = false,
    commit_graph: ?qs.ReplayGraph = null,
    batch_graphs: [MAX_BATCH_B]?qs.ReplayGraph = @splat(null),
    verify_batch_graphs: [MAX_WORK_ROWS_BATCH]?qs.ReplayGraph = @splat(null),
    last_verify_t: usize = 0,
    last_verify_batch_rb: usize = 0,
    commit_epoch: i32 = 0,

    // Pre-resolved weight addresses
    layers: [N_LAYERS]LayerAddrs,
    ple_addrs: PleAddrs,
    head_addrs: HeadAddrs,
    expert_layout: NativeExpertLayout,

    wo: WorkOffsets,
    cubin_dir_owned: []u8,
    prefill_state: ?cuda_prefill.PrefillState = null,
    df2_drafter: ?*cuda_dflash2.DFlash2Drafter = null,
    df2_prefill_start_pos: usize = 0,

    pub const WorkOffsets = cuda_plan.DecodeWorkOffsets;

    pub fn init(gpa: Allocator, model_path: []const u8, cubin_dir: []const u8, max_cells: usize) !CudaExecutor {
        return initWithSlots(gpa, model_path, cubin_dir, max_cells, 1);
    }

    pub fn initWithSlots(
        gpa: Allocator,
        model_path: []const u8,
        cubin_dir: []const u8,
        max_cells: usize,
        max_slots: usize,
    ) !CudaExecutor {
        return initWithSlotsAndPle(gpa, model_path, cubin_dir, max_cells, max_slots, .auto, null, 0, null);
    }

    pub fn initWithSlotsAndPle(
        gpa: Allocator,
        model_path: []const u8,
        cubin_dir: []const u8,
        max_cells: usize,
        max_slots: usize,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        memory_budget: u64,
        refusal_out: ?*model_weights.Refusal,
    ) !CudaExecutor {
        _ = refusal_out;
        if (max_slots == 0 or max_slots > MAX_CONCURRENT_SLOTS) return error.InvalidShape;
        var model_file = try pack_fs.openOperatorFile(gpa, model_path);
        errdefer model_file.close();
        var why: basalt_pack.Why = .{};
        const pack = basalt_pack.open(gpa, model_file, &why) catch |err| {
            std.debug.print("basalt_pack.open failed: {s}\n", .{why.message()});
            return err;
        };
        var dev = try qs.Device.initBackend(.cuda);
        errdefer dev.deinit();
        return initFromValidatedPackWithPle(
            gpa,
            dev,
            model_file.fd(),
            pack,
            cubin_dir,
            max_cells,
            max_slots,
            ple_mode_opt,
            ple_cache_mb_opt,
            memory_budget,
        );
    }

    /// Initializes `CudaExecutor` from an already-opened `dev`, validated `.basalt` pack, and
    /// open file descriptor. Caller retains ownership of `dev` and `fd` on error; on success
    /// `CudaExecutor.deinit()` owns and releases both.
    pub fn initFromValidatedPack(
        gpa: Allocator,
        dev: qs.Device,
        fd: c_int,
        pack: basalt_pack.ValidatedQwen4Pack,
        cubin_dir: []const u8,
        max_cells: usize,
        max_slots: usize,
    ) !CudaExecutor {
        return initFromValidatedPackWithPle(gpa, dev, fd, pack, cubin_dir, max_cells, max_slots, .resident, null, 0);
    }

    fn initFromValidatedPackWithPle(
        gpa: Allocator,
        dev: qs.Device,
        fd: c_int,
        pack: basalt_pack.ValidatedQwen4Pack,
        cubin_dir: []const u8,
        max_cells: usize,
        max_slots: usize,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        memory_budget: u64,
    ) !CudaExecutor {
        if (max_slots == 0 or max_slots > MAX_CONCURRENT_SLOTS) return error.InvalidShape;

        // The launch sizes come from it, so there is no default.
        const sm_count = try cuda.smCount(dev);
        if (sm_count == 0) return error.UnknownSmCount;
        var stream = try dev.createStream();
        errdefer stream.deinit();
        const hc = try qs.HoldContext.createForQueue(
            stream.raw,
            stream.vt.residencyAdd,
            stream.vt.residencyRemove,
            stream.vt.residencyCommit,
            try dev.ledger(),
        );
        errdefer hc.destroy();

        var commit_stream = try dev.createStream();
        errdefer commit_stream.deinit();
        const commit_hc = try qs.HoldContext.createForQueue(
            commit_stream.raw,
            commit_stream.vt.residencyAdd,
            commit_stream.vt.residencyRemove,
            commit_stream.vt.residencyCommit,
            try dev.ledger(),
        );
        errdefer commit_hc.destroy();

        var commit_done_ev = try cuda.GpuEvent.init(dev);
        errdefer commit_done_ev.deinit();

        var step_done_ev = try cuda.GpuEvent.init(dev);
        errdefer step_done_ev.deinit();

        var verify_runner = cond_graph.CondGraphRunner.init(gpa, dev) catch null;
        errdefer if (verify_runner) |*vr| vr.deinit();

        var kernels = try Kernels.init(dev, gpa, cubin_dir, max_slots > 1, if (verify_runner) |*vr| vr else null);
        errdefer kernels.deinit();

        // Double-buffered 2x 64 MiB page-locked staging buffers for pipelined file read + full-speed PCIe DMA.
        const stage_bytes: usize = 64 << 20;
        var stage_buf_a = try qs.Buffer.allocDomainWithHoldContext(dev, stage_bytes, .host_pinned, hc);
        defer stage_buf_a.deinit();
        var stage_buf_b = try qs.Buffer.allocDomainWithHoldContext(dev, stage_bytes, .host_pinned, hc);
        defer stage_buf_b.deinit();
        const staging = stage_buf_a.sliceAs(u8, stage_bytes).?;
        const staging_b = stage_buf_b.sliceAs(u8, stage_bytes).?;

        const sec_dense = pack.sec_dense;
        const sec_i8 = pack.sec_dense_i8;
        const sec_hc = pack.sec_hc_fp8;
        const sec_head = pack.sec_head_i8;
        const sec_exp = pack.sec_experts;
        const t_emb = pack.token_embd;
        const t_ple = pack.ple_table;
        const emb_bytes: usize = @intCast(t_emb.data.bytes);

        // Resolve PLE storage mode via the single-owner Quicksilver policy lever (`ple_mode` + `ple_cache_mb`).
        const vram_resident_bytes: u64 = sec_dense.bytes +| sec_i8.bytes +| sec_hc.bytes +| sec_head.bytes +| sec_exp.bytes;
        const raw_ceiling: u64 = if (dev.info.has_unified_memory) gpu_device.memoryLimitBytes(dev) else 0;
        const resolved_ple_mode = cuda_plan.resolveCudaPleMode(
            ple_mode_opt,
            true,
            t_ple.data.bytes,
            emb_bytes +| if (dev.info.has_unified_memory) vram_resident_bytes else 0,
            dev.info.has_unified_memory,
            memory_budget,
            raw_ceiling,
            ple_storage.hostRamBytes(),
        );
        const ple_cache_plan = if (resolved_ple_mode == .cached)
            cuda_plan.basaltPleCachePlan(t_ple.data.bytes, ple_cache_mb_opt)
        else
            ple_storage.PleRowCache.Plan{};
        var ple_row_cache: ?ple_storage.PleRowCache = if (resolved_ple_mode == .cached)
            try ple_storage.PleRowCache.init(gpa, ple_cache_plan, PLE_HEAD_DIM * 2)
        else
            null;
        errdefer if (ple_row_cache) |*c| c.deinit(gpa);

        // When `ple_mode == .resident`, start `mmap(MAP_POPULATE)` of the 10.73 GiB PLE table on a
        // background thread while the main thread uploads dense/i8/experts to VRAM.
        // When `ple_mode == .cached`, leave the table on disk (0 resident table RAM) and serve rows
        // via `PleRowCache` + `pread`.
        const page = std.heap.pageSize();
        const ple_map_off = t_ple.data.offset & ~@as(u64, page - 1);
        const ple_off_in_map: usize = @intCast(t_ple.data.offset - ple_map_off);
        const ple_map_len: usize = @intCast(t_ple.data.bytes + ple_off_in_map);
        const PleMapJob = struct {
            fd: c_int,
            off: u64,
            len: usize,
            ptr: ?[*]const u8 = null,

            fn run(j: *@This()) void {
                const map_flags: std.c.MAP = comptime if (@hasField(std.c.MAP, "POPULATE"))
                    .{ .TYPE = .PRIVATE, .POPULATE = true }
                else
                    .{ .TYPE = .PRIVATE };
                const raw = std.c.mmap(null, j.len, .{ .READ = true }, map_flags, j.fd, @intCast(j.off));
                if (raw != std.c.MAP_FAILED) {
                    j.ptr = @ptrCast(raw);
                }
            }
        };
        var ple_job: PleMapJob = .{ .fd = fd, .off = ple_map_off, .len = ple_map_len };
        var ple_thr: ?std.Thread = null;
        var ple_joined = true;
        if (resolved_ple_mode == .resident) {
            ple_thr = std.Thread.spawn(.{}, PleMapJob.run, .{&ple_job}) catch null;
            if (ple_thr == null) {
                ple_job.run();
            } else {
                ple_joined = false;
            }
        }
        errdefer {
            if (!ple_joined) {
                ple_thr.?.join();
                ple_joined = true;
            }
            if (ple_job.ptr) |p| _ = std.c.munmap(@ptrCast(@alignCast(@constCast(p))), ple_map_len);
        }

        var dense_buf = try uploadFileRangePipelined(dev, stream, hc, fd, sec_dense.offset, @intCast(sec_dense.bytes), staging, staging_b);
        errdefer dense_buf.deinit();
        var dense_i8_buf = try uploadFileRangePipelined(dev, stream, hc, fd, sec_i8.offset, @intCast(sec_i8.bytes), staging, staging_b);
        errdefer dense_i8_buf.deinit();
        var hc_fp8_buf = try uploadFileRangePipelined(dev, stream, hc, fd, sec_hc.offset, @intCast(sec_hc.bytes), staging, staging_b);
        errdefer hc_fp8_buf.deinit();
        var head_i8_buf = try uploadFileRangePipelined(dev, stream, hc, fd, sec_head.offset, @intCast(sec_head.bytes), staging, staging_b);
        errdefer head_i8_buf.deinit();

        // Keep full Q8_0 token_embd.weight (~515 MiB) in page-locked mapped host memory and copy
        // only the first EMB_HOT_ROWS (8,192 rows = 17 MiB) into VRAM, matching Basalt's VRAM budget.
        var emb_buf = try qs.Buffer.allocDomainWithHoldContext(dev, emb_bytes, .host_pinned, hc);
        errdefer emb_buf.deinit();
        try cPreadParallel(fd, t_emb.data.offset, emb_buf.sliceAs(u8, emb_bytes).?);
        const emb_hot_bytes: usize = @min(emb_bytes, EMB_HOT_ROWS * Q8_0_ROW_BYTES_2048);
        var emb_hot_buf = try qs.Buffer.allocDomainWithHoldContext(dev, emb_hot_bytes, .device_local, hc);
        errdefer emb_hot_buf.deinit();
        try emb_hot_buf.copyFromHost(stream, 0, emb_buf.sliceAs(u8, emb_bytes).?[0..emb_hot_bytes]);

        var experts_buf = try uploadFileRangePipelined(dev, stream, hc, fd, sec_exp.offset, @intCast(sec_exp.bytes), staging, staging_b);
        errdefer experts_buf.deinit();

        // Pack head_i8 bit-planes in place once at load time.
        {
            const validated = try validateStepContract(head_i8_buf.raw, head_i8_buf.len);
            var cmd = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            const ce = StepEnc.init(&enc, validated);
            try ce.bind(kernels.i8p_pack);
            const head_addr = try cuda.bufferDeviceAddress(head_i8_buf);
            const n_vocab_i64: i64 = N_VOCAB;
            try ce.setVal(&head_addr, 0);
            try ce.setVal(&n_vocab_i64, 1);
            try ce.launch(.{ @intCast((N_VOCAB + 7) / 8), 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cmd.commitAndWait();
        }

        if (!ple_joined) {
            ple_thr.?.join();
            ple_joined = true;
        }
        const ple_map_ptr: ?[*]const u8 = if (resolved_ple_mode == .resident)
            (ple_job.ptr orelse return error.ReadFailed)
        else
            null;

        // Expert residency tables (100% VRAM resident, identity slots 0..10239).
        const total_slots = N_LAYERS * N_EXPERT;
        const blob_bytes: u64 = pack.expert_blob_bytes;
        var d_res_buf = try qs.Buffer.allocDomainWithHoldContext(dev, total_slots * @sizeOf(i32), .device_local, hc);
        errdefer d_res_buf.deinit();
        var slot_off_buf = try qs.Buffer.allocDomainWithHoldContext(dev, total_slots * @sizeOf(u64), .device_local, hc);
        errdefer slot_off_buf.deinit();
        var plan_err_buf = try qs.Buffer.allocDomainWithHoldContext(dev, 64, .host_pinned, hc);
        errdefer plan_err_buf.deinit();
        @memset(plan_err_buf.sliceAs(u32, 16).?, 0);
        {
            const res_host = try gpa.alloc(i32, total_slots);
            defer gpa.free(res_host);
            const off_host = try gpa.alloc(u64, total_slots);
            defer gpa.free(off_host);
            for (0..total_slots) |i| {
                res_host[i] = @intCast(i);
                off_host[i] = @as(u64, @intCast(i)) * blob_bytes;
            }
            try d_res_buf.copyFromHost(stream, 0, std.mem.sliceAsBytes(res_host));
            try slot_off_buf.copyFromHost(stream, 0, std.mem.sliceAsBytes(off_host));
        }

        // Shared QSA identity page table (0..n_pages-1) across all slots.
        const n_pages = (max_cells + QSA_PAGE_SIZE - 1) / QSA_PAGE_SIZE;
        const max_blocks = max_cells / QSA_IDX_BLOCK + 2;
        const kv_q_bytes = n_pages * QSA_NKV * QSA_PAGE_SIZE * QSA_HD;
        const kv_s_bytes = n_pages * QSA_NKV * QSA_PAGE_SIZE * (QSA_HD / 64) * 2;
        const idx_tail_bytes = (QSA_IDX_BLOCK - 1) * QSA_ID * 4;
        const idx_dead_bytes = QSA_ID * 4;
        const idx_pooled_bytes = max_blocks * QSA_ID * 4;
        const idx_bpos_bytes = max_blocks * 4;
        const align256 = struct {
            fn f(x: usize) usize {
                return (x + 255) & ~@as(usize, 255);
            }
        }.f;
        const qsa_layer_stride =
            align256(kv_q_bytes) * 2 +
            align256(kv_s_bytes) * 2 +
            align256(idx_tail_bytes) +
            align256(idx_dead_bytes) +
            align256(idx_pooled_bytes) +
            align256(idx_bpos_bytes);
        var qsa_page_table_buf = try qs.Buffer.allocDomainWithHoldContext(dev, n_pages * @sizeOf(i32), .device_local, hc);
        errdefer qsa_page_table_buf.deinit();
        {
            const pt = try gpa.alloc(i32, n_pages);
            defer gpa.free(pt);
            for (pt, 0..) |*v, i| v.* = @intCast(i);
            try qsa_page_table_buf.copyFromHost(stream, 0, std.mem.sliceAsBytes(pt));
        }
        const page_table_addr = try cuda.bufferDeviceAddress(qsa_page_table_buf);

        // Allocate isolated per-slot state (GDN 30 layers + QSA 10 layers + PLE conv history) for `max_slots`.
        const slot_states = try gpa.alloc(CudaSlotState, max_slots);
        var slots_inited: usize = 0;
        errdefer {
            for (0..slots_inited) |si| slot_states[si].deinit();
            gpa.free(slot_states);
        }
        for (0..max_slots) |si| {
            var gdn_buf = try qs.Buffer.allocDomainWithHoldContext(dev, N_GDN_LAYERS * GDN_STATE_BYTES, .device_local, hc);
            errdefer gdn_buf.deinit();
            const gdn_base = try cuda.bufferDeviceAddress(gdn_buf);
            try cuda.memsetD8(stream, gdn_buf, 0, 0, gdn_buf.len);

            var qsa_buf = try qs.Buffer.allocDomainWithHoldContext(dev, N_QSA_LAYERS * qsa_layer_stride, .device_local, hc);
            errdefer qsa_buf.deinit();
            const qsa_base = try cuda.bufferDeviceAddress(qsa_buf);
            try cuda.memsetD8(stream, qsa_buf, 0, 0, qsa_buf.len);
            var qsa_states: [N_QSA_LAYERS]QsaLayerState = undefined;
            for (0..N_QSA_LAYERS) |qi| {
                var p = qsa_base + @as(u64, qi) * qsa_layer_stride;
                qsa_states[qi].k_q = p;
                p += align256(kv_q_bytes);
                qsa_states[qi].v_q = p;
                p += align256(kv_q_bytes);
                qsa_states[qi].k_scale = p;
                p += align256(kv_s_bytes);
                qsa_states[qi].v_scale = p;
                p += align256(kv_s_bytes);
                qsa_states[qi].idx_tail = p;
                p += align256(idx_tail_bytes);
                qsa_states[qi].idx_dead = p;
                p += align256(idx_dead_bytes);
                qsa_states[qi].idx_pooled = p;
                p += align256(idx_pooled_bytes);
                qsa_states[qi].idx_block_pos = p;
            }

            var ple_buf = try qs.Buffer.allocDomainWithHoldContext(dev, PLE_HIST_LEN * HC_DIM * @sizeOf(f32), .device_local, hc);
            errdefer ple_buf.deinit();
            const ple_base = try cuda.bufferDeviceAddress(ple_buf);
            try cuda.memsetD8(stream, ple_buf, 0, 0, ple_buf.len);

            slot_states[si] = .{
                .gdn_state_buf = gdn_buf,
                .gdn_base = gdn_base,
                .qsa_state_buf = qsa_buf,
                .qsa_states = qsa_states,
                .ple_hist_buf = ple_buf,
                .ple_hist_base = ple_base,
            };
            slots_inited += 1;
        }

        // GDN TMA descriptors bound to slot 0 for proven solo CUDA Graph fast path.
        var gdn_tmaps: [N_GDN_LAYERS]cuda.TensorMap = undefined;
        for (0..N_GDN_LAYERS) |gi| {
            gdn_tmaps[gi] = try cuda.encodeTensorMap2D(
                dev,
                cuda.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                slot_states[0].gdn_state_buf,
                gi * GDN_STATE_BYTES,
                GDN_HV * GDN_S,
                GDN_S,
                GDN_HV * GDN_S * 4,
                GDN_S,
                GDN_S,
            );
        }

        // Workspace + pinned host IO (dynamically sized for `max_work_rows`: 8 solo, up to 64 batched MTP)
        const max_work_rows = cuda_plan.maxWorkRowsForSlots(@intCast(max_slots));
        const wo = WorkOffsets.compute(max_blocks, max_work_rows);
        var work_buf = try qs.Buffer.allocDomainWithHoldContext(dev, wo.total, .device_local, hc);
        errdefer work_buf.deinit();
        const work_base = try cuda.bufferDeviceAddress(work_buf);
        try cuda.memsetD8(stream, work_buf, 0, 0, work_buf.len);

        const align4k = struct {
            fn f(v: usize) usize {
                return (v + 4095) & ~@as(usize, 4095);
            }
        }.f;
        const hio_sampler_params: usize = align4k(wo.step_upload_bytes);
        const hio_commit: usize = align4k(hio_sampler_params + max_work_rows * @sizeOf(SamplerParams));
        const hio_out_tok: usize = align4k(hio_commit + MAX_CONCURRENT_SLOTS * (2 + MAX_VERIFY_T) * 4 + 512);
        const hio_out_sampled: usize = align4k(hio_out_tok + max_work_rows * 4);
        const hio_total: usize = align4k(hio_out_sampled + max_work_rows * 4);
        var host_io = try qs.Buffer.allocDomainWithHoldContext(dev, hio_total, .host_pinned, hc);
        errdefer host_io.deinit();
        @memset(host_io.sliceAs(u8, hio_total).?, 0);

        // Static per-slot QSA & PLE device pointer tables for segmented multi-slot batch decode & batched MTP verify.
        var d_qsa_slots_buf = try qs.Buffer.allocDomainWithHoldContext(dev, N_QSA_LAYERS * max_slots * @sizeOf(QsaSegSlot), .device_local, hc);
        errdefer d_qsa_slots_buf.deinit();
        {
            const host_qslots = try gpa.alloc(QsaSegSlot, N_QSA_LAYERS * max_slots);
            defer gpa.free(host_qslots);
            for (0..N_QSA_LAYERS) |qi| {
                for (0..max_slots) |si| {
                    const st = &slot_states[si].qsa_states[qi];
                    const snap_off = wo.idx_tail_snap_L + (qi * max_slots + si) * (QSA_IDX_BLOCK - 1) * QSA_ID * 4;
                    host_qslots[qi * max_slots + si] = .{
                        .k_q = st.k_q,
                        .v_q = st.v_q,
                        .k_scale = st.k_scale,
                        .v_scale = st.v_scale,
                        .page_table = page_table_addr,
                        .tail = st.idx_tail,
                        .dead = st.idx_dead,
                        .pooled = st.idx_pooled,
                        .tail_snap = work_base + snap_off,
                        .block_pos = st.idx_block_pos,
                        .max_cells = @intCast(max_cells),
                        .pooled_stride = QSA_ID,
                    };
                }
            }
            try d_qsa_slots_buf.copyFromHost(stream, 0, std.mem.sliceAsBytes(host_qslots));
        }

        var d_ple_slots_buf = try qs.Buffer.allocDomainWithHoldContext(dev, max_slots * @sizeOf(u64), .device_local, hc);
        errdefer d_ple_slots_buf.deinit();
        {
            const host_pslots = try gpa.alloc(u64, max_slots);
            defer gpa.free(host_pslots);
            for (0..max_slots) |si| host_pslots[si] = slot_states[si].ple_hist_base;
            try d_ple_slots_buf.copyFromHost(stream, 0, std.mem.sliceAsBytes(host_pslots));
        }

        // The device address of every weight, from the checked pack.
        const dense_base = try cuda.bufferDeviceAddress(dense_buf);
        const i8_base = try cuda.bufferDeviceAddress(dense_i8_buf);
        const hc_base = try cuda.bufferDeviceAddress(hc_fp8_buf);
        const head_base = try cuda.bufferDeviceAddress(head_i8_buf);

        const relAddr = struct {
            fn f(base: u64, sec_off: u64, r: basalt_pack.Range) u64 {
                return base + (r.offset - sec_off);
            }
        }.f;

        var layers: [N_LAYERS]LayerAddrs = undefined;
        var gdn_i: usize = 0;
        var qsa_i: usize = 0;
        for (0..N_LAYERS) |l| {
            const vl = pack.layers[l];
            var la: LayerAddrs = .{};
            la.is_qsa = vl.is_qsa;
            if (la.is_qsa) {
                la.qsa_idx = qsa_i;
                qsa_i += 1;
            } else {
                la.gdn_idx = gdn_i;
                gdn_i += 1;
            }

            la.hc_attn_norm = relAddr(dense_base, sec_dense.offset, vl.hc_attn.norm);
            la.hc_attn_down_codes = relAddr(hc_base, sec_hc.offset, vl.hc_attn.down.data);
            la.hc_attn_down_scales = relAddr(hc_base, sec_hc.offset, vl.hc_attn.down.scales);
            la.hc_attn_up_codes = relAddr(hc_base, sec_hc.offset, vl.hc_attn.up.data);
            la.hc_attn_up_scales = relAddr(hc_base, sec_hc.offset, vl.hc_attn.up.scales);
            la.hc_attn_inject = relAddr(dense_base, sec_dense.offset, vl.hc_attn.inject);

            la.hc_ffn_norm = relAddr(dense_base, sec_dense.offset, vl.hc_ffn.norm);
            la.hc_ffn_down_codes = relAddr(hc_base, sec_hc.offset, vl.hc_ffn.down.data);
            la.hc_ffn_down_scales = relAddr(hc_base, sec_hc.offset, vl.hc_ffn.down.scales);
            la.hc_ffn_up_codes = relAddr(hc_base, sec_hc.offset, vl.hc_ffn.up.data);
            la.hc_ffn_up_scales = relAddr(hc_base, sec_hc.offset, vl.hc_ffn.up.scales);
            la.hc_ffn_inject = relAddr(dense_base, sec_dense.offset, vl.hc_ffn.inject);

            switch (vl.attn) {
                .qsa => |q| {
                    la.attn_q = relAddr(i8_base, sec_i8.offset, q.attn_q.data);
                    la.attn_q_s = relAddr(i8_base, sec_i8.offset, q.attn_q.scales);
                    la.attn_k = relAddr(i8_base, sec_i8.offset, q.attn_k.data);
                    la.attn_k_s = relAddr(i8_base, sec_i8.offset, q.attn_k.scales);
                    la.attn_v = relAddr(i8_base, sec_i8.offset, q.attn_v.data);
                    la.attn_v_s = relAddr(i8_base, sec_i8.offset, q.attn_v.scales);
                    la.attn_output = relAddr(i8_base, sec_i8.offset, q.attn_output.data);
                    la.attn_output_s = relAddr(i8_base, sec_i8.offset, q.attn_output.scales);
                    la.attn_q_norm = relAddr(dense_base, sec_dense.offset, q.attn_q_norm);
                    la.attn_k_norm = relAddr(dense_base, sec_dense.offset, q.attn_k_norm);
                    la.idx_q_proj = relAddr(dense_base, sec_dense.offset, q.idx_q_proj);
                    la.idx_k_proj = relAddr(dense_base, sec_dense.offset, q.idx_k_proj);
                    if (q.idx_q_i8) |iq| {
                        la.idx_q_i8_w = relAddr(i8_base, sec_i8.offset, iq.data);
                        la.idx_q_i8_s = relAddr(i8_base, sec_i8.offset, iq.scales);
                    }
                    if (q.idx_k_i8) |ik| {
                        la.idx_k_i8_w = relAddr(i8_base, sec_i8.offset, ik.data);
                        la.idx_k_i8_s = relAddr(i8_base, sec_i8.offset, ik.scales);
                    }
                    la.idx_q_norm = relAddr(dense_base, sec_dense.offset, q.idx_q_norm);
                    la.idx_k_norm = relAddr(dense_base, sec_dense.offset, q.idx_k_norm);
                },
                .gdn => |g| {
                    la.attn_qkv = relAddr(i8_base, sec_i8.offset, g.attn_qkv.data);
                    la.attn_qkv_s = relAddr(i8_base, sec_i8.offset, g.attn_qkv.scales);
                    la.attn_gate = relAddr(i8_base, sec_i8.offset, g.attn_gate.data);
                    la.attn_gate_s = relAddr(i8_base, sec_i8.offset, g.attn_gate.scales);
                    la.ssm_out = relAddr(i8_base, sec_i8.offset, g.ssm_out.data);
                    la.ssm_out_s = relAddr(i8_base, sec_i8.offset, g.ssm_out.scales);
                    la.ssm_conv1d = relAddr(dense_base, sec_dense.offset, g.ssm_conv1d);
                    la.ssm_alpha = relAddr(dense_base, sec_dense.offset, g.ssm_alpha);
                    la.ssm_beta = relAddr(dense_base, sec_dense.offset, g.ssm_beta);
                    la.ssm_dt_bias = relAddr(dense_base, sec_dense.offset, g.ssm_dt_bias);
                    la.ssm_a = relAddr(dense_base, sec_dense.offset, g.ssm_a);
                    la.ssm_norm = relAddr(dense_base, sec_dense.offset, g.ssm_norm);
                },
            }

            la.router = relAddr(dense_base, sec_dense.offset, vl.router);
            la.shexp_gate_inp = relAddr(dense_base, sec_dense.offset, vl.shexp_gate_inp);
            la.shexp_gate_w = relAddr(i8_base, sec_i8.offset, vl.shexp_gate.data);
            la.shexp_gate_s = relAddr(i8_base, sec_i8.offset, vl.shexp_gate.scales);
            la.shexp_up_w = relAddr(i8_base, sec_i8.offset, vl.shexp_up.data);
            la.shexp_up_s = relAddr(i8_base, sec_i8.offset, vl.shexp_up.scales);
            la.shexp_down_w = relAddr(i8_base, sec_i8.offset, vl.shexp_down.data);
            la.shexp_down_s = relAddr(i8_base, sec_i8.offset, vl.shexp_down.scales);

            layers[l] = la;
        }

        const ple_addrs: PleAddrs = .{
            .key_bf16 = relAddr(dense_base, sec_dense.offset, pack.ple_key),
            .value_bf16 = relAddr(dense_base, sec_dense.offset, pack.ple_value),
            .norm_key = relAddr(dense_base, sec_dense.offset, pack.ple_norm_key),
            .norm_query = relAddr(dense_base, sec_dense.offset, pack.ple_norm_query),
            .norm_conv = relAddr(dense_base, sec_dense.offset, pack.ple_norm_conv),
            .conv1d_f16 = relAddr(dense_base, sec_dense.offset, pack.ple_conv1d),
        };

        const head_addrs: HeadAddrs = .{
            .hc_norm = relAddr(dense_base, sec_dense.offset, pack.output_hc.norm),
            .hc_down_codes = relAddr(hc_base, sec_hc.offset, pack.output_hc.down.data),
            .hc_down_scales = relAddr(hc_base, sec_hc.offset, pack.output_hc.down.scales),
            .hc_up_codes = relAddr(hc_base, sec_hc.offset, pack.output_hc.up.data),
            .hc_up_scales = relAddr(hc_base, sec_hc.offset, pack.output_hc.up.scales),
            .head_codes = relAddr(head_base, sec_head.offset, pack.output_head.data),
            .head_scales = relAddr(head_base, sec_head.offset, pack.output_head.scales),
        };

        const cubin_dir_owned = try gpa.dupe(u8, cubin_dir);
        errdefer gpa.free(cubin_dir_owned);

        var exec: CudaExecutor = .{
            .gpa = gpa,
            .dev = dev,
            .stream = stream,
            .hc = hc,
            .commit_stream = commit_stream,
            .commit_hc = commit_hc,
            .commit_done_ev = commit_done_ev,
            .step_done_ev = step_done_ev,
            .kernels = kernels,
            .pack = pack,
            .dense_buf = dense_buf,
            .dense_i8_buf = dense_i8_buf,
            .hc_fp8_buf = hc_fp8_buf,
            .head_i8_buf = head_i8_buf,
            .emb_buf = emb_buf,
            .emb_hot_buf = emb_hot_buf,
            .experts_buf = experts_buf,
            .d_res_buf = d_res_buf,
            .slot_off_buf = slot_off_buf,
            .plan_err_buf = plan_err_buf,
            .slot_states = slot_states,
            .max_slots = max_slots,
            .sm_count = sm_count,
            .gdn_tmaps = gdn_tmaps,
            .qsa_page_table_buf = qsa_page_table_buf,
            .d_qsa_slots_buf = d_qsa_slots_buf,
            .d_ple_slots_buf = d_ple_slots_buf,
            .max_cells = max_cells,
            .max_blocks = max_blocks,
            .model_fd = fd,
            .ple_mode = resolved_ple_mode,
            .ple_map_ptr = ple_map_ptr,
            .ple_map_len = if (ple_map_ptr != null) ple_map_len else 0,
            .ple_data_offset_in_map = if (ple_map_ptr != null) ple_off_in_map else 0,
            .ple_data_file_offset = t_ple.data.offset,
            .ple_row_cache = ple_row_cache,
            .max_work_rows = max_work_rows,
            .work_buf = work_buf,
            .work_base = work_base,
            .host_io = host_io,
            .host_io_base = try cuda.bufferDeviceAddress(host_io),
            .hio_sampler_params = hio_sampler_params,
            .hio_commit = hio_commit,
            .hio_out_tok = hio_out_tok,
            .hio_out_sampled = hio_out_sampled,
            .hio_total = hio_total,
            .verify_runner = verify_runner,
            .layers = layers,
            .ple_addrs = ple_addrs,
            .head_addrs = head_addrs,
            .expert_layout = .{ .bytes = blob_bytes },
            .wo = wo,
            .cubin_dir_owned = cubin_dir_owned,
            .use_lmhead_1b = if (std.c.getenv("QWEN4_LMHEAD_1B")) |v| (v[0] != 0 and v[0] != '0') else false,
        };
        errdefer exec.deinitGraphs();
        // Record and bake T=1 verify graph + commit graph once at init (T=2..8 and batch graphs baked on demand).
        try exec.ensureVerifyGraph(1);
        try exec.ensureCommitGraph();
        return exec;
    }

    pub fn invalidateVerifyGraphs(self: *CudaExecutor) void {
        if (self.verify_runner) |*vr| {
            vr.syncIfBusy() catch {};
            for (&self.verify_plain) |*vp| {
                vr.destroyExec(vp.*);
                vp.* = null;
            }
            for (&self.verify_plain_full) |*vp| {
                vr.destroyExec(vp.*);
                vp.* = null;
            }
        }
        for (&self.verify_graphs) |*og| {
            if (og.*) |*g| g.deinit();
            og.* = null;
        }
        for (&self.verify_graphs_full) |*og| {
            if (og.*) |*g| g.deinit();
            og.* = null;
        }
        self.last_verify_committed_df2 = false;
    }

    fn deinitGraphs(self: *CudaExecutor) void {
        if (self.verify_runner) |*vr| {
            vr.syncCommitIfBusy() catch {};
            vr.syncIfBusy() catch {};
            for (&self.verify_plain) |*vp| {
                vr.destroyExec(vp.*);
                vp.* = null;
            }
            for (&self.verify_plain_full) |*vp| {
                vr.destroyExec(vp.*);
                vp.* = null;
            }
            vr.destroyExec(self.commit_plain);
            self.commit_plain = null;
        }
        for (&self.verify_graphs) |*og| {
            if (og.*) |*g| g.deinit();
            og.* = null;
        }
        for (&self.verify_graphs_full) |*og| {
            if (og.*) |*g| g.deinit();
            og.* = null;
        }
        if (self.commit_graph) |*cg| cg.deinit();
        self.commit_graph = null;
        for (&self.batch_graphs) |*bg| {
            if (bg.*) |*g| g.deinit();
            bg.* = null;
        }
        for (&self.verify_batch_graphs) |*vg| {
            if (vg.*) |*g| g.deinit();
            vg.* = null;
        }
    }

    pub fn deinit(self: *CudaExecutor) void {
        self.drainCommit() catch {};
        if (self.prefill_state) |*ps| ps.deinit();
        self.gpa.free(self.cubin_dir_owned);
        self.deinitGraphs();
        self.host_io.deinit();
        self.work_buf.deinit();
        self.d_ple_slots_buf.deinit();
        self.d_qsa_slots_buf.deinit();
        self.qsa_page_table_buf.deinit();
        for (self.slot_states) |*ss| ss.deinit();
        self.gpa.free(self.slot_states);
        self.plan_err_buf.deinit();
        self.slot_off_buf.deinit();
        self.d_res_buf.deinit();
        self.experts_buf.deinit();
        self.emb_hot_buf.deinit();
        self.emb_buf.deinit();
        self.head_i8_buf.deinit();
        if (self.lmhead_1b_alpha_buf) |*b| b.deinit();
        if (self.lmhead_1b_bits_buf) |*b| b.deinit();
        self.hc_fp8_buf.deinit();
        self.dense_i8_buf.deinit();
        self.dense_buf.deinit();
        if (self.ple_row_cache) |*c| c.deinit(self.gpa);
        if (self.ple_map_ptr) |p| {
            _ = std.c.munmap(@ptrCast(@alignCast(@constCast(p))), self.ple_map_len);
        }
        _ = std.c.close(self.model_fd);
        if (self.verify_runner) |*vr| {
            vr.deinit();
            self.verify_runner = null;
        }
        self.kernels.deinit();
        self.step_done_ev.deinit();
        self.commit_done_ev.deinit();
        self.commit_hc.destroy();
        self.commit_stream.deinit();
        self.hc.destroy();
        self.stream.deinit();
        self.dev.deinit();
    }

    pub fn residualRowAddr(self: *const CudaExecutor, row: usize) u64 {
        return self.wptr(self.wo.R) + @as(u64, row * HC_DIM * @sizeOf(f32));
    }

    pub inline fn wptr(self: *const CudaExecutor, off: usize) u64 {
        return self.work_base + off;
    }

    inline fn hptr(self: *const CudaExecutor, off: usize) u64 {
        return self.host_io_base + off;
    }

    /// Device address of the final `[T][HC_DIM]` f32 residual rows written by `verifyWindow`.
    pub fn lastWindowResidualAddr(self: *const CudaExecutor) u64 {
        return self.wptr(self.wo.R);
    }

    /// Gathers one token's PLE n-gram embedding (2048 f32) and advances slot 0's `prev_tokens`.
    pub fn pleRow(self: *CudaExecutor, token_id: i32, dst: []f32) void {
        self.pleRowSlot(0, token_id, dst);
    }

    pub fn pleCacheStats(self: *const CudaExecutor) ple_storage.PleCacheStats {
        return if (self.ple_row_cache) |*c| c.stats() else .{};
    }

    pub fn pleCacheBytes(self: *const CudaExecutor) u64 {
        return self.pleCacheStats().allocated_bytes;
    }

    /// Gathers one PLE head row (`PLE_HEAD_DIM = 128` f32) obeying `self.ple_mode` (`resident` vs `cached`).
    pub fn gatherPleRow(self: *CudaExecutor, row_id: u32, dst: []f32) void {
        if (self.ple_map_ptr) |p| {
            const ple_table = p[self.ple_data_offset_in_map..self.ple_map_len];
            const row_off = @as(usize, row_id) * PLE_ROW_BYTES;
            dequantIq4NlRow(ple_table[row_off..][0..PLE_ROW_BYTES], dst);
            return;
        }
        const dst_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(dst)));
        if (self.ple_row_cache) |*cache| {
            if (cache.get(row_id, dst_u16)) return;
        }
        var raw: [PLE_ROW_BYTES]u8 = @splat(0);
        const file_off = self.ple_data_file_offset + @as(u64, row_id) * PLE_ROW_BYTES;
        cPreadAll(self.model_fd, file_off, &raw) catch {};
        dequantIq4NlRow(&raw, dst);
        if (self.ple_row_cache) |*cache| {
            cache.put(row_id, dst_u16);
        }
    }

    /// Gathers one token's PLE n-gram embedding (2048 f32) and advances `slot`'s `prev_tokens`.
    pub fn pleRowSlot(self: *CudaExecutor, slot: usize, token_id: i32, dst: []f32) void {
        const ss = &self.slot_states[slot];
        const ple_rows = computePleRows(token_id, ss.prev_tokens, self.pack.ple);
        ss.prev_tokens = .{ ss.prev_tokens[1], token_id };
        for (0..PLE_N_HEADS) |h| {
            self.gatherPleRow(ple_rows[h], dst[h * PLE_HEAD_DIM ..][0..PLE_HEAD_DIM]);
        }
    }

    /// Drains any pending async commit on `self.commit_stream` before accessing recurrent/indexer/PLE state.
    pub fn drainCommit(self: *CudaExecutor) !void {
        if (self.verify_runner) |*vr| {
            vr.syncCommitIfBusy() catch |err| {
                self.unusable = true;
                return err;
            };
        }
        if (self.commit_cmd) |*c| {
            defer {
                c.release();
                self.commit_cmd = null;
            }
            _ = c.wait() catch |err| {
                self.unusable = true;
                return err;
            };
        }
    }

    pub fn commitAndWaitChecked(self: *CudaExecutor, cmd: *qs.CommandBuffer) qs.Error!void {
        _ = cmd.commitAndWait() catch |err| {
            self.unusable = true;
            return err;
        };
    }

    pub fn commitAsyncChecked(self: *CudaExecutor, cmd: *qs.CommandBuffer) qs.Error!void {
        cmd.commitAsync() catch |err| {
            self.unusable = true;
            return err;
        };
    }

    fn copyFromHostChecked(self: *CudaExecutor, buf: qs.Buffer, off: usize, src: []const u8) !void {
        buf.copyFromHost(self.stream, off, src) catch |err| {
            self.unusable = true;
            return err;
        };
    }

    fn copyToHostChecked(self: *CudaExecutor, buf: qs.Buffer, dst: []u8, off: usize) !void {
        buf.copyToHost(self.stream, dst, off) catch |err| {
            self.unusable = true;
            return err;
        };
    }

    pub fn syncMainStream(self: *CudaExecutor) !void {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
        defer cmd.release();
        try self.commitAndWaitChecked(&cmd);
    }

    /// Fills `buf` with zeros, in the order of the main stream.
    pub fn zeroChecked(self: *CudaExecutor, buf: qs.Buffer) !void {
        cuda.memsetD8(self.stream, buf, 0, 0, buf.len) catch |err| {
            self.unusable = true;
            return err;
        };
    }

    /// Reads the exact FP32 logit computed by the most recent LM head dispatch for `(row, tok)`.
    pub fn readHeadLogit(self: *CudaExecutor, row: usize, tok: i32) !f32 {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        if (row >= self.max_work_rows or tok < 0 or tok >= N_VOCAB) return error.InvalidShape;
        var val: f32 = 0.0;
        const off = self.wo.head_logits + (row * N_VOCAB + @as(usize, @intCast(tok))) * @sizeOf(f32);
        try self.copyToHostChecked(self.work_buf, std.mem.asBytes(&val), off);
        return val;
    }

    /// Resets ONLY `slot`'s per-request model state (GDN recurrent/conv, QSA KV/indexer, PLE
    /// history, and token history) on the device, leaving all other concurrent slots untouched.
    pub fn resetSlot(self: *CudaExecutor, slot: usize) !void {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        if (slot >= self.slot_states.len) return error.InvalidShape;
        if (slot == 0) {
            try self.drainCommit();
            if (self.verify_runner) |*vr| try vr.syncIfBusy();
        }
        try self.syncMainStream();
        const ss = &self.slot_states[slot];
        for ([_]qs.Buffer{ ss.gdn_state_buf, ss.qsa_state_buf, ss.ple_hist_buf }) |buf| try self.zeroChecked(buf);
        ss.prev_tokens = .{ -1, -1 };
        if (slot == 0) {
            @memset(self.plan_err_buf.sliceAs(u32, 16).?, 0);
            self.last_verify_t = 0;
            self.commit_epoch = 0;
        }
    }

    /// Resets all allocated slots' per-request model state.
    pub fn reset(self: *CudaExecutor) !void {
        for (0..self.slot_states.len) |si| {
            try self.resetSlot(si);
        }
    }

    /// Eagerly loads prefill cubins and allocates the shared prefill workspace for `chunk_max` tokens.
    pub fn warmPrefillWithChunk(self: *CudaExecutor, chunk_max: usize) !void {
        const eff = @min(@max(chunk_max, 1), cuda_prefill.CHUNK_MAX);
        self.prefill_chunk_max = eff;
        if (self.prefill_state == null) {
            self.prefill_state = try cuda_prefill.PrefillState.init(self, self.cubin_dir_owned, eff);
        }
    }

    /// Eagerly loads prefill cubins and allocates the shared prefill workspace.
    pub fn warmPrefill(self: *CudaExecutor) !void {
        try self.warmPrefillWithChunk(self.prefill_chunk_max);
    }

    /// Eagerly captures, instantiates, and uploads a baked `ReplayGraph` onto the GPU
    /// without executing it, eliminating first-launch graph upload latency from timed decode.
    pub fn preuploadGraph(self: *CudaExecutor, g: *const qs.ReplayGraph) !void {
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try g.replay(&enc, &.{});
        enc.end();
    }

    /// Eagerly records, bakes, and uploads all `T = 1..8` verify window CUDA Graphs + the commit graph.
    pub fn warmVerifyWindows(self: *CudaExecutor) !void {
        try self.ensureLmHead1b();
        for (1..MAX_VERIFY_T + 1) |t| try self.ensureVerifyGraph(t);
        try self.ensureCommitGraph();
    }

    fn ensureLmHead1b(self: *CudaExecutor) !void {
        if (self.lmhead_1b_tried or !self.use_lmhead_1b) return;
        const lm = self.kernels.lmhead_1b orelse return error.UnsupportedBackend;
        const n_vocab: usize = N_VOCAB;
        const n_tiles32: usize = (n_vocab + 31) / 32;
        const bits_bytes = std.mem.alignForward(usize, n_tiles32 * 64 * 32 * @sizeOf(u32), 256);
        const alpha_bytes = std.mem.alignForward(usize, n_tiles32 * 8 * 32 * @sizeOf(u16), 256);
        var bits_buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, bits_bytes, .device_local, self.hc);
        errdefer bits_buf.deinit();
        var alpha_buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, alpha_bytes, .device_local, self.hc);
        errdefer alpha_buf.deinit();
        const bits_addr = try cuda.bufferDeviceAddress(bits_buf);
        const alpha_addr = try cuda.bufferDeviceAddress(alpha_buf);
        const validated = try validateStepContract(bits_buf.raw, bits_buf.len);
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        const ce = StepEnc.init(&enc, validated);
        const n_i32: i32 = @intCast(N_VOCAB);
        try ce.bind(lm.pack_1b_i8p);
        try ce.setVal(&self.head_addrs.head_codes, 0);
        try ce.setVal(&self.head_addrs.head_scales, 1);
        try ce.setVal(&bits_addr, 2);
        try ce.setVal(&alpha_addr, 3);
        try ce.setVal(&n_i32, 4);
        try ce.launch(.{ @intCast((n_vocab + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        try self.commitAndWaitChecked(&cmd);
        self.lmhead_1b_tried = true;
        self.lmhead_1b_bits_buf = bits_buf;
        self.lmhead_1b_alpha_buf = alpha_buf;
        self.lmhead_1b_bits = bits_addr;
        self.lmhead_1b_alpha = alpha_addr;
        // Re-bake pre-baked T=1 graph with 1-bit head on next ensureVerifyGraph(1)
        self.invalidateVerifyGraphs();
    }

    fn ensureVerifyGraph(self: *CudaExecutor, t: usize) !void {
        if (t < 1 or t > MAX_VERIFY_T) return error.InvalidShape;
        const use_1b = (self.lmhead_1b_bits != 0 and self.kernels.lmhead_1b != null);
        if (self.verify_runner) |*vr| {
            if (self.verify_plain[t - 1] != null) return;
            var rec = cond_graph.Recorder.init(self.gpa);
            defer rec.deinit();
            var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
            defer lanes.deinit(self.gpa);
            const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
            var dummy_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
            try self.encodeVerifyWindow(&dummy_enc, validated, &rec, t, null, &lanes, use_1b);
            self.verify_plain[t - 1] = try vr.capturePlainGraph(&rec, lanes.items);
            return;
        }
        if (self.verify_graphs[t - 1] != null) return;
        var g = qs.ReplayGraph.init(self.gpa);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.gpa);
        const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
        var rec_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        try self.encodeVerifyWindow(&rec_enc, validated, null, t, &g, &lanes, use_1b);
        try g.bakeReplayBatch();
        try cuda.setNextReplayGraphLanes(self.stream, lanes.items);
        errdefer cuda.setNextReplayGraphLanes(self.stream, &.{}) catch {};
        try self.preuploadGraph(&g);
        self.verify_graphs[t - 1] = g;
    }

    fn ensureVerifyGraphFull(self: *CudaExecutor, t: usize) !void {
        if (t < 1 or t > MAX_VERIFY_T) return error.InvalidShape;
        if (self.lmhead_1b_bits == 0) return self.ensureVerifyGraph(t);
        if (self.verify_runner) |*vr| {
            if (self.verify_plain_full[t - 1] != null) return;
            var rec = cond_graph.Recorder.init(self.gpa);
            defer rec.deinit();
            var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
            defer lanes.deinit(self.gpa);
            const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
            var dummy_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
            try self.encodeVerifyWindow(&dummy_enc, validated, &rec, t, null, &lanes, false);
            self.verify_plain_full[t - 1] = try vr.capturePlainGraph(&rec, lanes.items);
            return;
        }
        if (self.verify_graphs_full[t - 1] != null) return;
        var g = qs.ReplayGraph.init(self.gpa);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.gpa);
        const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
        var rec_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        try self.encodeVerifyWindow(&rec_enc, validated, null, t, &g, &lanes, false);
        try g.bakeReplayBatch();
        try cuda.setNextReplayGraphLanes(self.stream, lanes.items);
        errdefer cuda.setNextReplayGraphLanes(self.stream, &.{}) catch {};
        try self.preuploadGraph(&g);
        self.verify_graphs_full[t - 1] = g;
    }
    pub fn ensureCommitGraph(self: *CudaExecutor) !void {
        if (self.verify_runner) |*vr| {
            if (self.commit_plain != null) return;
            var rec = cond_graph.Recorder.init(self.gpa);
            defer rec.deinit();
            const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
            var dummy_enc: qs.Encoder = .{ .vt = self.commit_stream.vt, .raw = null };
            try self.encodeCommit(&dummy_enc, validated, &rec);
            self.commit_plain = try vr.capturePlainGraph(&rec, &.{});
            return;
        }
        if (self.commit_graph != null) return;
        var g = qs.ReplayGraph.init(self.gpa);
        errdefer g.deinit();
        const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
        var rec_enc: qs.Encoder = .{ .vt = self.commit_stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        try self.encodeCommit(&rec_enc, validated, null);
        try g.bakeReplayBatch();
        {
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.commit_stream, false, self.commit_hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try g.replay(&enc, &.{});
            enc.end();
        }
        self.commit_graph = g;
    }

    /// Records every real `.device_local` GPU buffer owned by `CudaExecutor` (plus `PrefillState`
    /// if warmed) for non-circular `MemoryPlan.verify(&reserved)` after open.
    pub fn recordReserved(self: *const CudaExecutor, reserved: *memory_plan.Reserved) memory_plan.Error!void {
        try reserved.add(.weights, self.dense_buf.len);
        try reserved.add(.weights, self.dense_i8_buf.len);
        try reserved.add(.weights, self.hc_fp8_buf.len);
        try reserved.add(.weights, self.head_i8_buf.len);
        try reserved.add(.weights, self.emb_hot_buf.len);
        try reserved.add(.weights, self.experts_buf.len);
        try reserved.add(.weights, self.d_res_buf.len);
        try reserved.add(.weights, self.slot_off_buf.len);

        try reserved.add(.slot_state, self.qsa_page_table_buf.len);
        for (self.slot_states) |*ss| {
            try reserved.add(.slot_state, ss.gdn_state_buf.len);
            try reserved.add(.slot_state, ss.qsa_state_buf.len);
            try reserved.add(.slot_state, ss.ple_hist_buf.len);
        }
        try reserved.add(.slot_state, self.d_qsa_slots_buf.len);
        try reserved.add(.slot_state, self.d_ple_slots_buf.len);

        try reserved.add(.scratch, self.work_buf.len);
        if (self.prefill_state) |*ps| {
            try reserved.add(.scratch, ps.buf.len);
        }
    }

    fn spinWaitResult(self: *CudaExecutor, slot: *const i32) qs.Error!i32 {
        return spinWaitNonNegWithEvent(slot, &self.step_done_ev) catch |err| {
            self.unusable = true;
            return err;
        };
    }

    fn spinWaitRunner(self: *CudaExecutor, vr: *cond_graph.CondGraphRunner, slot: *const i32) qs.Error!i32 {
        var polls: u32 = 0;
        while (true) {
            const v = @atomicLoad(i32, slot, .acquire);
            if (v >= 0) return v;
            polls +%= 1;
            if ((polls & 0x3FFF) == 0) {
                const done = vr.streamDone() catch |err| {
                    self.unusable = true;
                    return err;
                };
                if (done) {
                    const v2 = @atomicLoad(i32, slot, .acquire);
                    if (v2 >= 0) return v2;
                    self.unusable = true;
                    return error.CommandBufferExecutionFailed;
                }
            }
            std.atomic.spinLoopHint();
        }
    }

    /// Runs batched prompt prefill for `tokens` starting at position `pos0` into slot 0.
    pub fn prefillTokens(self: *CudaExecutor, tokens: []const i32, pos0: usize) !void {
        try self.prefillTokensSlot(0, tokens, pos0);
    }

    /// Runs batched prompt prefill for `tokens` starting at position `pos0` into `slot`.
    pub fn prefillTokensSlot(self: *CudaExecutor, slot: usize, tokens: []const i32, pos0: usize) !void {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        if (tokens.len == 0) return;
        if (slot >= self.slot_states.len) return error.InvalidShape;
        if (slot == 0) {
            try self.drainCommit();
            if (self.verify_runner) |*vr| try vr.syncIfBusy();
        }
        try self.warmPrefill();
        try self.prefill_state.?.prefillTokensSlot(self, slot, tokens, pos0);
    }

    /// Runs batched prompt prefill for `tokens` and streams exact full-vocab FP32 logits for every
    /// token row through `row_sink` (`--prompt-logits-dump` / `kld_run.sh`) with zero extra GPU
    /// arena allocation.
    pub fn prefillAllLogitsSlot(
        self: *CudaExecutor,
        slot: usize,
        tokens: []const u32,
        pos0: usize,
        row_sink: anytype,
    ) !void {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        if (tokens.len == 0) return;
        if (slot >= self.slot_states.len) return error.InvalidShape;
        if (slot == 0) {
            try self.drainCommit();
            if (self.verify_runner) |*vr| try vr.syncIfBusy();
        }
        try self.warmPrefill();
        const ps = &(self.prefill_state.?);

        const chunk_toks = try self.gpa.alloc(i32, @min(tokens.len, ps.chunk_max));
        defer self.gpa.free(chunk_toks);
        const logits_host = try self.gpa.alloc(f32, MAX_VERIFY_T * N_VOCAB);
        defer self.gpa.free(logits_host);

        const zero_screen_k: i32 = 0;
        try self.copyFromHostChecked(self.work_buf, self.wo.screen_k, std.mem.asBytes(&zero_screen_k));

        const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
        const k_list_cap: u32 = 1024;
        const n_vocab_u32: u32 = @intCast(N_VOCAB);
        var rows_grid: u32 = self.sm_count * 4;
        if (@as(u64, rows_grid) * k_list_cap < n_vocab_u32) rows_grid = (n_vocab_u32 + k_list_cap - 1) / k_list_cap;
        const per_block_u32: u32 = (n_vocab_u32 + rows_grid - 1) / rows_grid;
        const per_block: i32 = @intCast(per_block_u32);
        rows_grid = (n_vocab_u32 + per_block_u32 - 1) / per_block_u32;

        var offset: usize = 0;
        while (offset < tokens.len) {
            const chunk_len: usize = @min(ps.chunk_max, tokens.len - offset);
            for (0..chunk_len) |i| chunk_toks[i] = @intCast(tokens[offset + i]);
            try ps.prefillChunkSlot(self, slot, chunk_toks[0..chunk_len], pos0 + offset, true);
            const r_base = ps.lastChunkRAddr();

            var r: usize = 0;
            while (r < chunk_len) {
                const t: usize = @min(MAX_VERIFY_T, chunk_len - r);
                const ti: usize = t - 1;
                const t_i32: i32 = @intCast(t);
                const t_u32: u32 = @intCast(t);
                const r_addr = r_base + @as(u64, r * HC_DIM * @sizeOf(f32));

                var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
                defer cmd.release();
                var enc = try cmd.beginCompute();
                const ce = StepEnc.init(&enc, validated);

                // `prefillChunkSlot(..., widen_r=true)` already folded layer 39's `bo` into `R`
                // and widened `R` to FP32, so run the output HC read in `.none` mode (using a
                // valid throwaway inject weight/buffer since `.none` kernels compute inject too).
                try self.encodeHcRead(
                    ce,
                    t,
                    .none,
                    .{
                        .R = r_addr,
                        .R_out = r_addr,
                        .bo = 0,
                        .inj_prev = 0,
                        .w_norm = self.head_addrs.hc_norm,
                        .epsilon = RMS_EPS,
                        .columns = t_i32,
                    },
                    self.head_addrs.hc_down_codes,
                    self.head_addrs.hc_down_scales,
                    self.layers[0].hc_attn_inject,
                    self.head_addrs.hc_up_codes,
                    self.head_addrs.hc_up_scales,
                    self.wptr(self.wo.head_mixed),
                    self.wptr(self.wo.inj),
                );

                const hm_p = self.wptr(self.wo.head_mixed);
                const wx_p = self.wptr(self.wo.head_w8_x);
                const ws_p = self.wptr(self.wo.head_w8_s);
                const n_in: i32 = N_EMBD;
                try ce.bind(self.kernels.w8a8_quantize);
                try ce.setVal(&hm_p, 0);
                try ce.setVal(&wx_p, 1);
                try ce.setVal(&ws_p, 2);
                try ce.setVal(&n_in, 3);
                try ce.setVal(&t_i32, 4);
                try ce.launch(.{ t_u32, 1, 1 }, .{ 256, 1, 1 });

                const logits_p = self.wptr(self.wo.head_logits);
                const vscratch_p = self.wptr(self.wo.head_vscratch);
                const screen_k_p = self.wptr(self.wo.screen_k);
                const n_rows: i32 = N_VOCAB;
                const ld: i32 = N_VOCAB;
                const null_p: u64 = 0;

                try ce.bind(self.kernels.i8p_screen[ti]);
                try ce.setVal(&self.head_addrs.head_codes, 0);
                try ce.setVal(&self.head_addrs.head_scales, 1);
                try ce.setVal(&wx_p, 2);
                try ce.setVal(&ws_p, 3);
                try ce.setVal(&logits_p, 4);
                try ce.setVal(&n_rows, 5);
                try ce.setVal(&ld, 6);
                try ce.setVal(&screen_k_p, 7);
                try ce.setVal(&vscratch_p, 8);
                try ce.launch(.{ self.sm_count * 3, 1, 1 }, .{ 256, 1, 1 });

                try ce.bind(self.kernels.i8p_rows[ti]);
                try ce.setVal(&self.head_addrs.head_codes, 0);
                try ce.setVal(&self.head_addrs.head_scales, 1);
                try ce.setVal(&wx_p, 2);
                try ce.setVal(&ws_p, 3);
                try ce.setVal(&logits_p, 4);
                try ce.setVal(&n_rows, 5);
                try ce.setVal(&ld, 6);
                try ce.setVal(&null_p, 7);
                try ce.setVal(&per_block, 8);
                try ce.setVal(&screen_k_p, 9);
                try ce.setVal(&vscratch_p, 10);
                try ce.launch(.{ rows_grid, 1, 1 }, .{ 256, 1, 1 });

                enc.end();
                try self.commitAndWaitChecked(&cmd);

                const bytes = t * N_VOCAB * @sizeOf(f32);
                try self.copyToHostChecked(self.work_buf, std.mem.sliceAsBytes(logits_host[0 .. t * N_VOCAB])[0..bytes], self.wo.head_logits);
                try row_sink.on_rows(row_sink.ctx, offset + r, t, logits_host[0 .. t * N_VOCAB]);
                r += t;
            }
            offset += chunk_len;
        }
    }

    /// Runs batched prompt prefill for `prompt[0 .. prompt.len - 1]` into slot 0 and feeds each chunk's
    /// final residual rows + next tokens `prompt[c + 1 ..]` into `mtp` (if provided).
    pub fn prefillPromptWithMtp(self: *CudaExecutor, prompt: []const i32, pos0: usize, mtp: anytype) !void {
        try self.prefillPromptWithMtpSlot(0, prompt, pos0, mtp);
    }

    /// Runs batched prompt prefill for `prompt[0 .. prompt.len - 1]` into `slot` and feeds the
    /// in-window tail of each chunk's final residual rows + next tokens into `mtp` (if provided).
    pub const DeferredMtpChunk = struct {
        r_addr: u64,
        next_offset: usize,
        next_len: usize,
        cell0: usize,
    };

    /// Prefills `prompt[0 .. prompt.len - 1]` on `slot`. When `defer_last_mtp` is true (solo slot 0),
    /// runs intermediate chunks' MTP prefill inline but returns the final chunk's widened `R` slice
    /// so the caller can emit token 0 (TTFT) immediately before running the final MTP prefill pass.
    pub fn prefillPromptWithMtpSlotDeferred(
        self: *CudaExecutor,
        slot: usize,
        prompt: []const i32,
        pos0: usize,
        mtp: anytype,
        defer_last_mtp: bool,
    ) !?DeferredMtpChunk {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        if (prompt.len <= 1) return null;
        if (slot >= self.slot_states.len) return error.InvalidShape;
        if (slot == 0) {
            try self.drainCommit();
            if (self.verify_runner) |*vr| try vr.syncIfBusy();
        }
        try self.warmPrefill();
        const ps = &(self.prefill_state.?);
        const n = prompt.len - 1;
        const end_pos = pos0 + n;
        const mtp_win: usize = if (@typeInfo(@TypeOf(mtp)) == .optional)
            (if (mtp) |d| d.window else 0)
        else if (@typeInfo(@TypeOf(mtp)) != .null)
            mtp.window
        else
            0;
        const keep_start: usize = if (mtp_win > 0 and end_pos > mtp_win) end_pos - mtp_win else 0;
        var deferred: ?DeferredMtpChunk = null;
        var offset: usize = 0;
        while (offset < n) {
            const chunk_len: usize = @min(ps.chunk_max, n - offset);
            const is_last = (offset + chunk_len >= n);
            const c_start = pos0 + offset;
            const c_end = c_start + chunk_len;
            const has_mtp = @typeInfo(@TypeOf(mtp)) != .null and (if (@typeInfo(@TypeOf(mtp)) == .optional) mtp != null else true);
            const need_mtp_chunk = has_mtp and c_end > keep_start;
            try ps.prefillChunkSlot(self, slot, prompt[offset .. offset + chunk_len], c_start, need_mtp_chunk);
            if (need_mtp_chunk) {
                const skip: usize = if (c_start < keep_start) keep_start - c_start else 0;
                const r_addr = ps.lastChunkRAddr() + @as(u64, skip * HC_DIM * @sizeOf(f32));
                const next_off = offset + 1 + skip;
                const next_len = chunk_len - skip;
                if (defer_last_mtp and is_last) {
                    deferred = .{
                        .r_addr = r_addr,
                        .next_offset = next_off,
                        .next_len = next_len,
                        .cell0 = c_start + skip,
                    };
                } else {
                    const next_slice = prompt[next_off .. next_off + next_len];
                    if (@typeInfo(@TypeOf(mtp)) == .optional) {
                        if (mtp) |d| try d.prefillSlot(slot, r_addr, next_slice, c_start + skip);
                    } else if (@typeInfo(@TypeOf(mtp)) != .null) {
                        try mtp.prefillSlot(slot, r_addr, next_slice, c_start + skip);
                    }
                }
            }
            offset += chunk_len;
        }
        return deferred;
    }

    pub fn prefillPromptWithMtpSlot(self: *CudaExecutor, slot: usize, prompt: []const i32, pos0: usize, mtp: anytype) !void {
        _ = try self.prefillPromptWithMtpSlotDeferred(slot, prompt, pos0, mtp, false);
    }

    /// Eagerly records, bakes, and uploads multi-slot batch CUDA Graphs for `B = 1..max_b`.
    pub fn warmBatchSizes(self: *CudaExecutor, max_b: usize) !void {
        const cap = @min(max_b, self.max_slots);
        if (cap <= 1) return;
        for (1..cap + 1) |b| try self.ensureBatchGraph(b);
    }

    fn ensureBatchGraph(self: *CudaExecutor, b: usize) !void {
        if (b < 1 or b > MAX_BATCH_B) return error.InvalidShape;
        if (self.kernels.gdn_gates == null) return error.Unsupported;
        if (self.batch_graphs[b - 1] != null) return;
        var g = qs.ReplayGraph.init(self.gpa);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.gpa);
        const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
        var rec_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        try self.encodeBatchStep(&rec_enc, validated, b, false, &g, &lanes);
        try g.bakeReplayBatch();
        try cuda.setNextReplayGraphLanes(self.stream, lanes.items);
        errdefer cuda.setNextReplayGraphLanes(self.stream, &.{}) catch {};
        try self.preuploadGraph(&g);
        self.batch_graphs[b - 1] = g;
    }

    pub fn verifyBatchBucket(r: usize, max_rows: usize) usize {
        const buckets = [_]usize{ 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64 };
        for (buckets) |bk| {
            if (bk >= r and bk <= max_rows) return bk;
        }
        return max_rows;
    }

    pub fn hasBatchedVerifyKernels(self: *const CudaExecutor) bool {
        return self.kernels.gdn_gates != null and
            self.kernels.gdn_seg_conv_8 != null and
            self.kernels.gdn_rec_split_seg_8 != null;
    }

    /// Eagerly records, bakes, and uploads batched speculative verify CUDA Graphs for every
    /// reachable bucket up to `min(max_conc * MAX_VERIFY_T, self.max_work_rows)` so the first
    /// concurrent MTP round pays zero graph-capture latency.
    pub fn warmVerifyBatchBuckets(self: *CudaExecutor, max_conc: usize) !void {
        if (self.max_slots <= 1 or max_conc <= 1) return;
        if (!self.hasBatchedVerifyKernels()) return;
        const limit = @min(max_conc * MAX_VERIFY_T, self.max_work_rows);
        const buckets = [_]usize{ 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64 };
        for (buckets) |bk| {
            if (bk <= limit) try self.ensureVerifyBatchGraph(bk);
        }
        if (limit > 0 and self.verify_batch_graphs[limit - 1] == null) {
            try self.ensureVerifyBatchGraph(limit);
        }
    }

    fn ensureVerifyBatchGraph(self: *CudaExecutor, rb: usize) !void {
        if (rb < 1 or rb > self.max_work_rows) return error.InvalidShape;
        if (self.kernels.gdn_gates == null or self.kernels.gdn_seg_conv_8 == null or self.kernels.gdn_rec_split_seg_8 == null) {
            return error.Unsupported;
        }
        if (self.verify_batch_graphs[rb - 1] != null) return;
        var g = qs.ReplayGraph.init(self.gpa);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.gpa);
        const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
        var rec_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        try self.encodeBatchStep(&rec_enc, validated, rb, true, &g, &lanes);
        try g.bakeReplayBatch();
        try cuda.setNextReplayGraphLanes(self.stream, lanes.items);
        errdefer cuda.setNextReplayGraphLanes(self.stream, &.{}) catch {};
        try self.preuploadGraph(&g);
        self.verify_batch_graphs[rb - 1] = g;
    }

    /// Executes one multi-slot batched speculative verify round (`S` slots, `lens[sg]` rows per slot,
    /// `sum(lens) <= self.max_work_rows`). Strictly read-only on live GDN/QSA-indexer/PLE slot state;
    /// caller MUST follow with `commitVerifyBatchSeg` to commit `n_keeps[sg]` accepted rows per slot.
    pub fn verifyBatchSlotsSeg(
        self: *CudaExecutor,
        slots: []const u32,
        lens: []const u32,
        tokens: []const i32,
        pos0s: []const i32,
        out_tokens: []i32,
        row_samplers_opt: ?[]const SamplerParams,
    ) !void {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        const S = slots.len;
        if (S == 0 or S > self.max_slots or lens.len != S or pos0s.len != S) return error.InvalidShape;
        var total_r: usize = 0;
        for (lens) |ln| {
            if (ln == 0 or ln > MAX_VERIFY_T) return error.InvalidShape;
            total_r += ln;
        }
        if (total_r == 0 or total_r > self.max_work_rows or tokens.len < total_r or out_tokens.len < total_r) {
            return error.InvalidShape;
        }
        if (row_samplers_opt) |rs| {
            if (rs.len < total_r) return error.InvalidShape;
        }
        const rb = verifyBatchBucket(total_r, self.max_work_rows);
        try self.ensureVerifyBatchGraph(rb);

        var row_params: [MAX_WORK_ROWS_BATCH]SamplerParams = undefined;
        var max_k: i32 = 1;
        var has_gpu_sampled = false;
        if (row_samplers_opt) |rs| {
            var r0: usize = 0;
            for (0..S) |sg| {
                const ln: usize = lens[sg];
                for (0..ln) |j| {
                    const row = r0 + j;
                    var p = rs[row];
                    p.counter = @intCast(pos0s[sg] + @as(i32, @intCast(j)));
                    const k = sampledK(p.top_k);
                    if (p.greedy or p.temperature <= 0.0 or k <= 1 or p.min_p >= 1.0) {
                        p.greedy = true;
                        p.temperature = 0.0;
                    } else {
                        if (k > 64) return error.InvalidShape;
                        if (k > max_k) max_k = k;
                        has_gpu_sampled = true;
                    }
                    row_params[row] = p;
                }
                r0 += ln;
            }
            for (total_r..rb) |row| {
                row_params[row] = .{ .greedy = true, .temperature = 0.0 };
            }
        }

        const hio_u8 = self.host_io.sliceAs(u8, self.hio_total).?;
        const hio_i32 = self.host_io.sliceAs(i32, self.hio_total / 4).?;
        const hio_f32 = self.host_io.sliceAs(f32, self.hio_total / 4).?;
        const seg_rows_dst: [*]SegRow = @ptrCast(@alignCast(&hio_u8[self.wo.seg_rows]));
        const segf_dst: [*]SegRow = @ptrCast(@alignCast(&hio_u8[self.wo.segf]));
        const qsa_segs_dst: [*]QsaSeg = @ptrCast(@alignCast(&hio_u8[self.wo.qsa_segs]));

        for (0..QSA_SEG_MAX_ROWS + MAX_CONCURRENT_SLOTS) |qi_s| {
            qsa_segs_dst[qi_s] = .{ .slot = -1, .first = 0, .len = 0, .pad = 0 };
        }

        var r0: usize = 0;
        for (0..S) |sg| {
            const s: usize = slots[sg];
            if (s >= self.max_slots) return error.InvalidShape;
            const ss = &self.slot_states[s];
            const ln: usize = lens[sg];
            var prev = ss.prev_tokens;
            qsa_segs_dst[QSA_SEG_MAX_ROWS + sg] = .{
                .slot = @intCast(s),
                .first = @intCast(r0),
                .len = @intCast(ln),
                .pad = 0,
            };
            for (0..ln) |j| {
                const row = r0 + j;
                const tok = tokens[row];
                const pos: i32 = pos0s[sg] + @as(i32, @intCast(j));
                const n_kv = pos + 1;
                const n_bid = @divTrunc(n_kv, @as(i32, QSA_IDX_BLOCK));
                const width: i32 = @min(n_kv, @as(i32, QSA_CAP));

                hio_i32[self.wo.tok / 4 + row] = tok;
                const sb = self.wo.step / 4 + row * QSA_STEP_COUNT;
                hio_i32[sb + 0] = pos;
                hio_i32[sb + 1] = n_kv;
                hio_i32[sb + 2] = n_bid;
                hio_i32[sb + 3] = width;
                @memset(hio_i32[self.wo.pos_q / 4 + row * QSA_NH ..][0..QSA_NH], pos);
                @memset(hio_i32[self.wo.pos_k / 4 + row * QSA_NKV ..][0..QSA_NKV], pos);
                @memset(hio_i32[self.wo.pos_i / 4 + row * QSA_IQ ..][0..QSA_IQ], pos);

                const ple_rows = computePleRows(tok, prev, self.pack.ple);
                prev = .{ prev[1], tok };
                const ple_dst = hio_f32[self.wo.ple_row / 4 + row * N_EMBD ..][0..N_EMBD];
                for (0..PLE_N_HEADS) |h| {
                    self.gatherPleRow(ple_rows[h], ple_dst[h * PLE_HEAD_DIM ..][0..PLE_HEAD_DIM]);
                }

                seg_rows_dst[row] = .{
                    .gdn = ss.gdn_base,
                    .row0 = @intCast(r0),
                    .j = @intCast(j),
                    .n = @intCast(ln),
                    .n_keep = @intCast(ln),
                    .slot = @intCast(s),
                    .pos = pos,
                    .tree_parent = 0,
                };
                qsa_segs_dst[row] = .{
                    .slot = @intCast(s),
                    .first = @intCast(r0),
                    .len = @intCast(ln),
                    .pad = 0,
                };
            }
            segf_dst[sg] = seg_rows_dst[r0];
            r0 += ln;
        }
        // Masked padding rows [total_r .. rb): valid token/pos for dense/MoE, slot=-1 & j=1 so GDN/QSA/PLE skip them.
        for (total_r..rb) |row| {
            hio_i32[self.wo.tok / 4 + row] = 0;
            const sb = self.wo.step / 4 + row * QSA_STEP_COUNT;
            hio_i32[sb + 0] = 0;
            hio_i32[sb + 1] = 0;
            hio_i32[sb + 2] = -1;
            hio_i32[sb + 3] = 0;
            @memset(hio_i32[self.wo.pos_q / 4 + row * QSA_NH ..][0..QSA_NH], 0);
            @memset(hio_i32[self.wo.pos_k / 4 + row * QSA_NKV ..][0..QSA_NKV], 0);
            @memset(hio_i32[self.wo.pos_i / 4 + row * QSA_IQ ..][0..QSA_IQ], 0);
            @memset(hio_f32[self.wo.ple_row / 4 + row * N_EMBD ..][0..N_EMBD], 0.0);
            seg_rows_dst[row] = .{
                .gdn = 0,
                .row0 = 0,
                .j = 1,
                .n = 0,
                .n_keep = 0,
                .slot = -1,
                .pos = 0,
                .tree_parent = 0,
            };
        }
        for (S..MAX_CONCURRENT_SLOTS) |sg| {
            segf_dst[sg] = .{
                .gdn = 0,
                .row0 = 0,
                .j = 1,
                .n = 0,
                .n_keep = 0,
                .slot = -1,
                .pos = 0,
                .tree_parent = 0,
            };
        }

        for (0..rb) |row| {
            @atomicStore(i32, &hio_i32[self.hio_out_tok / 4 + row], -1, .release);
        }
        const screen_k_val: i32 = if (has_gpu_sampled) max_k else 1;
        @atomicStore(i32, &hio_i32[self.wo.screen_k / 4], screen_k_val, .seq_cst);

        try self.drainCommit();

        if (has_gpu_sampled) {
            if (max_k <= 32) {
                try self.copyFromHostChecked(self.work_buf, self.wo.sampler_row_params, std.mem.sliceAsBytes(row_params[0..rb]));
            }
            const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.verify_batch_graphs[rb - 1].?.replay(&enc, &.{});
            const ce = StepEnc.init(&enc, validated);
            if (max_k <= 32) {
                try self.encodeSamplerSort(ce, rb, .{}, 0, self.hptr(self.hio_out_tok), self.wptr(self.wo.sampler_row_params));
            } else {
                const logits_base = self.wptr(self.wo.head_logits);
                for (0..total_r) |row| {
                    if (row_params[row].greedy or row_params[row].temperature <= 0.0) continue;
                    try self.encodeSamplerOneBlock(
                        ce,
                        logits_base + @as(u64, row * N_VOCAB * 4),
                        1,
                        row_params[row],
                        self.hptr(self.hio_out_tok) + @as(u64, row * 4),
                    );
                }
            }
            enc.end();
            try self.commitAndWaitChecked(&cmd);
            for (0..total_r) |row| {
                out_tokens[row] = @atomicLoad(i32, &hio_i32[self.hio_out_tok / 4 + row], .acquire);
                if (out_tokens[row] < 0) return error.InvalidShape;
            }
        } else {
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.verify_batch_graphs[rb - 1].?.replay(&enc, &.{});
            enc.end();
            try cmd.commitAsync();
            try self.step_done_ev.record(self.stream);
            for (0..total_r) |row| {
                out_tokens[row] = try self.spinWaitResult(&hio_i32[self.hio_out_tok / 4 + row]);
            }
        }

        const plan_err_ptr = &self.plan_err_buf.sliceAs(u32, 1).?[0];
        if (@atomicLoad(u32, plan_err_ptr, .acquire) != 0) return error.InvalidShape;
        self.last_verify_batch_rb = rb;
    }

    /// Commits `n_keeps[sg]` accepted rows per slot from the immediately preceding `verifyBatchSlotsSeg`
    /// round into QSA indexer, PLE conv history, and all 30 GDN layers in ONE CommandBuffer on `self.stream`.
    pub fn commitVerifyBatchSeg(
        self: *CudaExecutor,
        slots: []const u32,
        lens: []const u32,
        tokens: []const i32,
        pos0s: []const i32,
        n_keeps: []const u32,
    ) !void {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        const S = slots.len;
        if (S == 0 or S > self.max_slots or lens.len != S or pos0s.len != S or n_keeps.len != S) return error.InvalidShape;
        const rb = self.last_verify_batch_rb;
        if (rb == 0) return error.InvalidShape;

        const hio_u8 = self.host_io.sliceAs(u8, self.hio_total).?;
        const hio_i32 = self.host_io.sliceAs(i32, self.hio_total / 4).?;
        const seg_rows_dst: [*]SegRow = @ptrCast(@alignCast(&hio_u8[self.wo.seg_rows]));
        const segf_dst: [*]SegRow = @ptrCast(@alignCast(&hio_u8[self.wo.segf]));
        const cb_stride: usize = 2 + MAX_VERIFY_T;
        const cb_base: usize = self.hio_commit / 4;
        @memset(hio_i32[cb_base .. cb_base + self.max_slots * cb_stride], -1);

        var r0: usize = 0;
        for (0..S) |sg| {
            const s: usize = slots[sg];
            const ln: usize = lens[sg];
            const nk: usize = n_keeps[sg];
            if (s >= self.max_slots or nk < 1 or nk > ln) return error.InvalidShape;
            for (0..ln) |j| {
                seg_rows_dst[r0 + j].n_keep = @intCast(nk);
            }
            segf_dst[sg] = seg_rows_dst[r0];
            segf_dst[sg].n_keep = @intCast(nk);

            const slot_cb = cb_base + s * cb_stride;
            hio_i32[slot_cb + 0] = @intCast(nk);
            hio_i32[slot_cb + 1] = @intCast(nk - 1);
            for (0..MAX_VERIFY_T) |j| {
                hio_i32[slot_cb + 2 + j] = if (j < nk) pos0s[sg] + @as(i32, @intCast(j)) else -1;
            }
            for (0..nk) |j| {
                self.slot_states[s].prev_tokens = .{ self.slot_states[s].prev_tokens[1], tokens[r0 + j] };
            }
            r0 += ln;
        }

        // Upload updated `seg_rows`, `segf`, and per-slot `commit_data` pos array.
        try self.copyFromHostChecked(self.work_buf, self.wo.seg_rows, hio_u8[self.wo.seg_rows .. self.wo.seg_rows + rb * @sizeOf(SegRow)]);
        try self.copyFromHostChecked(self.work_buf, self.wo.segf, hio_u8[self.wo.segf .. self.wo.segf + S * @sizeOf(SegRow)]);
        try self.copyFromHostChecked(self.work_buf, self.wo.commit_data, hio_u8[self.hio_commit .. self.hio_commit + self.max_slots * cb_stride * 4]);

        const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
        const d_qsa_slots_base = try cuda.bufferDeviceAddress(self.d_qsa_slots_buf);
        const d_ple_slots_addr = try cuda.bufferDeviceAddress(self.d_ple_slots_buf);

        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        const ce = StepEnc.init(&enc, validated);

        // 1. Segmented QSA indexer commit (restore tail_snap + append `n_keeps[sg]` rows for all 10 QSA layers).
        {
            var qc: QsaSegCommit = .{
                .segs = self.wptr(self.wo.qsa_segs) + @as(u64, QSA_SEG_MAX_ROWS * @sizeOf(QsaSeg)),
                .pos = self.wptr(self.wo.commit_data) + 2 * 4,
                .pos_stride = @intCast(cb_stride),
                .rope_pos = self.wptr(self.wo.pos_k),
                .rope_stride = QSA_NKV,
                .epsilon = RMS_EPS,
                .n_layers = N_QSA_LAYERS,
                .n_seg = @intCast(S),
            };
            var qi: usize = 0;
            for (0..N_LAYERS) |l| {
                const la = &self.layers[l];
                if (!la.is_qsa) continue;
                qc.layer[qi] = .{
                    .slots = d_qsa_slots_base + @as(u64, qi * self.max_slots) * @sizeOf(QsaSegSlot),
                    .raw = self.wptr(self.wo.idx_raw_L + qi * self.max_work_rows * QSA_ID * 4),
                    .gamma = la.idx_k_norm,
                };
                qi += 1;
            }
            const theta_scale: f32 = 0.6042963902381328;
            const freq_scale: f32 = 1.0;
            const zero_f32: f32 = 0.0;
            const mscale: f32 = 1.0;
            const null_u64: u64 = 0;
            const rt: RopeTab = .{};
            try ce.bind(self.kernels.qsa_commit_seg);
            try ce.setVal(&qc, 0);
            try ce.setVal(&theta_scale, 1);
            try ce.setVal(&freq_scale, 2);
            try ce.setVal(&zero_f32, 3);
            try ce.setVal(&zero_f32, 4);
            try ce.setVal(&zero_f32, 5);
            try ce.setVal(&mscale, 6);
            try ce.setVal(&null_u64, 7);
            try ce.setVal(&rt, 8);
            try ce.launch(.{ N_QSA_LAYERS, @intCast(S), 1 }, .{ 256, 1, 1 });
        }

        // 2. Segmented PLE conv history scatter (`ple_hist_snap[row0 + n_keep - 1]` -> each slot's buffer).
        {
            const snap_p = self.wptr(self.wo.ple_hist_snap);
            const seg_rows_p = self.wptr(self.wo.seg_rows);
            const ple_elems: i64 = PLE_HIST_LEN * HC_DIM;
            const dir_scatter: i32 = 1;
            try ce.bind(self.kernels.ple_hist_seg);
            try ce.setVal(&snap_p, 0);
            try ce.setVal(&d_ple_slots_addr, 1);
            try ce.setVal(&seg_rows_p, 2);
            try ce.setVal(&ple_elems, 3);
            try ce.setVal(&dir_scatter, 4);
            try ce.launch(.{ 64, @intCast(rb), 1 }, .{ 256, 1, 1 });
        }

        // 3. Segmented GDN commit (all 30 layers, recurrent state + conv history for `n_keeps[sg]` rows per slot).
        {
            const gs: GdnCommitSeg = .{
                .rows = self.wptr(self.wo.segf),
                .state_off = 0,
                .state_stride = GDN_STATE_FLOATS,
                .h_stride = self.max_work_rows * GDN_C,
                .gb_stride = self.max_work_rows * GDN_HV,
                .h = self.wptr(self.wo.gdn_h_L),
                .qkv = self.wptr(self.wo.qkv_L),
                .gate = self.wptr(self.wo.gdn_gate_L),
                .beta = self.wptr(self.wo.gdn_beta_L),
                .C = GDN_C,
                .h_k = GDN_HK,
                .h_v = GDN_HV,
                .n_layers = N_GDN_LAYERS,
                .n_rows = @intCast(S),
                .single_in_place = 0,
            };
            const conv_blocks: i32 = (GDN_C + 127) / 128;
            try ce.bind(self.kernels.gdn_commit_layers_seg);
            try ce.setVal(&gs, 0);
            try ce.setVal(&conv_blocks, 1);
            try ce.launch(.{ @min(self.sm_count, 128), 1, 1 }, .{ 32, 4, 1 });
        }

        enc.end();
        try cmd.commitAsync();
    }

    fn encodeSamplerSort(
        self: *const CudaExecutor,
        ce: StepEnc,
        n_rows: usize,
        pv: SamplerParams,
        k: i32,
        out_addr: u64,
        prow_addr: u64,
    ) qs.Error!void {
        const logits_p = self.wptr(self.wo.head_logits);
        const n_vocab_i32: i32 = @intCast(N_VOCAB);
        const n_blocks_i32: i32 = @intCast((N_VOCAB + 4095) / 4096);
        const cand_p = self.wptr(self.wo.sampler_cand);
        const done_p = self.wptr(self.wo.sampler_done);
        const zero64: u64 = 0;
        const zero32: i32 = 0;
        try ce.bind(self.kernels.sampler_sort);
        try ce.setVal(&logits_p, 0);
        try ce.setVal(&n_vocab_i32, 1);
        try ce.setVal(&zero64, 2);
        try ce.setVal(&zero32, 3);
        try ce.setVal(&pv, 4);
        try ce.setVal(&k, 5);
        try ce.setVal(&n_blocks_i32, 6);
        try ce.setVal(&cand_p, 7);
        try ce.setVal(&done_p, 8);
        try ce.setVal(&out_addr, 9);
        try ce.setVal(&zero64, 10);
        try ce.setVal(&zero32, 11);
        try ce.setVal(&zero64, 12);
        try ce.setVal(&prow_addr, 13);
        try ce.launch(.{ @intCast(n_blocks_i32), @intCast(n_rows), 1 }, .{ 512, 1, 1 });
    }

    fn encodeSamplerOneBlock(
        self: *const CudaExecutor,
        ce: StepEnc,
        logits_addr: u64,
        n_rows: usize,
        p: SamplerParams,
        out_addr: u64,
    ) qs.Error!void {
        const n_vocab_i32: i32 = @intCast(N_VOCAB);
        const zero64: u64 = 0;
        const zero32: i32 = 0;
        try ce.bind(self.kernels.sampler_one_block);
        try ce.setVal(&logits_addr, 0);
        try ce.setVal(&n_vocab_i32, 1);
        try ce.setVal(&zero64, 2);
        try ce.setVal(&zero32, 3);
        try ce.setVal(&p, 4);
        try ce.setVal(&out_addr, 5);
        try ce.setVal(&zero64, 6);
        try ce.setVal(&zero32, 7);
        try ce.setVal(&zero64, 8);
        try ce.launch(.{ @intCast(n_rows), 1, 1 }, .{ 1024, 1, 1 });
    }

    /// Executes one multi-slot batched decode step for `1 <= slots.len <= MAX_BATCH_B` active slots.
    /// - When `slots.len == 1 and slots[0] == 0`, routes directly to the proven solo `stepTokenEx`
    ///   CUDA Graph (works for both `max_slots == 1` and `max_slots > 1`, greedy, GPU-sampled, and full-logits).
    /// - Otherwise runs the captured segmented `batch_graphs[b - 1]` CUDA Graph updating all `b`
    ///   slots' GDN, QSA KV/indexer, and PLE states in place with strict slot isolation.
    /// - When `row_samplers_opt` is non-null (and `out_logits_opt == null`), dynamically sets
    ///   `screen_k = max_k` (`2..64`) with ZERO graph recapture and appends `sampler_sort` (`top_k <= 32`)
    ///   or `sampler_one_block` (`33..64`) right after the graph in the same CommandBuffer.
    /// - When `out_logits_opt` is non-null, sets `screen_k = 0` so `i8p_rows` computes exact logits
    ///   across the full vocabulary and copies `[b * N_VOCAB]` f32 into `out_logits_opt.?`.
    pub fn decodeBatchSlots(
        self: *CudaExecutor,
        slots: []const u32,
        tokens: []const i32,
        positions: []const i32,
        out_tokens: []i32,
        out_logits_opt: ?[]f32,
    ) !void {
        return self.decodeBatchSlotsEx(slots, tokens, positions, out_tokens, null, out_logits_opt);
    }

    pub fn decodeBatchSlotsEx(
        self: *CudaExecutor,
        slots: []const u32,
        tokens: []const i32,
        positions: []const i32,
        out_tokens: []i32,
        row_samplers_opt: ?[]const SamplerParams,
        out_logits_opt: ?[]f32,
    ) !void {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        const b = slots.len;
        if (b < 1 or b > MAX_BATCH_B or tokens.len != b or positions.len != b or out_tokens.len < b) {
            return error.InvalidShape;
        }
        if (row_samplers_opt) |rs| {
            if (rs.len != b) return error.InvalidShape;
        }
        if (out_logits_opt) |lg| {
            if (lg.len < b * N_VOCAB) return error.InvalidShape;
        }
        // Fail-closed slot bounds & distinctness validation (prevents aliasing two rows to one slot).
        var seen_mask: u32 = 0;
        for (0..b) |i| {
            const s = slots[i];
            if (s >= self.max_slots) return error.InvalidShape;
            const bit: u32 = @as(u32, 1) << @intCast(s);
            if ((seen_mask & bit) != 0) return error.InvalidShape;
            seen_mask |= bit;
            if (positions[i] < 0 or @as(usize, @intCast(positions[i])) >= self.max_cells) return error.InvalidShape;
        }

        // Preserve exact proven B=1 solo fast path on slot 0 (works even when `max_slots == 1`).
        if (b == 1 and slots[0] == 0) {
            const sp_opt: ?SamplerParams = if (row_samplers_opt) |rs| rs[0] else null;
            out_tokens[0] = try self.stepTokenEx(tokens[0], positions[0], sp_opt, out_logits_opt);
            return;
        }

        try self.ensureBatchGraph(b);

        var row_params: [MAX_BATCH_B]SamplerParams = undefined;
        var max_k: i32 = 1;
        var has_gpu_sampled = false;
        if (out_logits_opt == null) {
            if (row_samplers_opt) |rs| {
                for (0..b) |row| {
                    var p = rs[row];
                    p.counter = @intCast(positions[row]);
                    const k = sampledK(p.top_k);
                    if (p.greedy or p.temperature <= 0.0 or k <= 1 or p.min_p >= 1.0) {
                        p.greedy = true;
                        p.temperature = 0.0;
                    } else {
                        if (k > 64) return error.InvalidShape;
                        if (k > max_k) max_k = k;
                        has_gpu_sampled = true;
                    }
                    row_params[row] = p;
                }
            }
        }

        const hio_u8 = self.host_io.sliceAs(u8, self.hio_total).?;
        const hio_i32 = self.host_io.sliceAs(i32, self.hio_total / 4).?;
        const hio_f32 = self.host_io.sliceAs(f32, self.hio_total / 4).?;
        const seg_rows_dst: [*]SegRow = @ptrCast(@alignCast(&hio_u8[self.wo.seg_rows]));
        const qsa_segs_dst: [*]QsaSeg = @ptrCast(@alignCast(&hio_u8[self.wo.qsa_segs]));

        for (0..b) |row| {
            const s: usize = slots[row];
            const ss = &self.slot_states[s];
            const tok = tokens[row];
            const pos = positions[row];
            const n_kv = pos + 1;
            const n_bid = @divTrunc(n_kv, @as(i32, QSA_IDX_BLOCK));
            const width: i32 = @min(n_kv, @as(i32, QSA_CAP));

            hio_i32[self.wo.tok / 4 + row] = tok;
            const sb = self.wo.step / 4 + row * QSA_STEP_COUNT;
            hio_i32[sb + 0] = pos;
            hio_i32[sb + 1] = n_kv;
            hio_i32[sb + 2] = n_bid;
            hio_i32[sb + 3] = width;
            @memset(hio_i32[self.wo.pos_q / 4 + row * QSA_NH ..][0..QSA_NH], pos);
            @memset(hio_i32[self.wo.pos_k / 4 + row * QSA_NKV ..][0..QSA_NKV], pos);
            @memset(hio_i32[self.wo.pos_i / 4 + row * QSA_IQ ..][0..QSA_IQ], pos);

            const ple_rows = computePleRows(tok, ss.prev_tokens, self.pack.ple);
            const ple_dst = hio_f32[self.wo.ple_row / 4 + row * N_EMBD ..][0..N_EMBD];
            for (0..PLE_N_HEADS) |h| {
                self.gatherPleRow(ple_rows[h], ple_dst[h * PLE_HEAD_DIM ..][0..PLE_HEAD_DIM]);
            }

            seg_rows_dst[row] = .{
                .gdn = ss.gdn_base,
                .row0 = @intCast(row),
                .j = 0,
                .n = 1,
                .n_keep = 1,
                .slot = @intCast(s),
                .pos = pos,
                .tree_parent = 0,
            };
            qsa_segs_dst[row] = .{
                .slot = @intCast(s),
                .first = @intCast(row),
                .len = 1,
                .pad = 0,
            };
        }
        for (0..b) |row| {
            @atomicStore(i32, &hio_i32[self.hio_out_tok / 4 + row], -1, .release);
        }
        const screen_k_val: i32 = if (out_logits_opt != null) 0 else if (has_gpu_sampled) max_k else 1;
        @atomicStore(i32, &hio_i32[self.wo.screen_k / 4], screen_k_val, .seq_cst);

        // Drain any prior async speculative commit on slot 0 before launching the batch graph.
        try self.drainCommit();

        if (has_gpu_sampled) {
            if (max_k <= 32) {
                try self.copyFromHostChecked(self.work_buf, self.wo.sampler_row_params, std.mem.sliceAsBytes(row_params[0..b]));
            }
            const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.batch_graphs[b - 1].?.replay(&enc, &.{});
            const ce = StepEnc.init(&enc, validated);
            if (max_k <= 32) {
                try self.encodeSamplerSort(ce, b, .{}, 0, self.hptr(self.hio_out_tok), self.wptr(self.wo.sampler_row_params));
            } else {
                const logits_base = self.wptr(self.wo.head_logits);
                for (0..b) |row| {
                    if (row_params[row].greedy or row_params[row].temperature <= 0.0) continue;
                    try self.encodeSamplerOneBlock(
                        ce,
                        logits_base + @as(u64, row * N_VOCAB * 4),
                        1,
                        row_params[row],
                        self.hptr(self.hio_out_tok) + @as(u64, row * 4),
                    );
                }
            }
            enc.end();
            try self.commitAndWaitChecked(&cmd);
            for (0..b) |row| {
                out_tokens[row] = @atomicLoad(i32, &hio_i32[self.hio_out_tok / 4 + row], .acquire);
                if (out_tokens[row] < 0) return error.InvalidShape;
            }
        } else {
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.batch_graphs[b - 1].?.replay(&enc, &.{});
            enc.end();
            if (out_logits_opt != null) {
                try self.commitAndWaitChecked(&cmd);
                for (0..b) |row| {
                    out_tokens[row] = @atomicLoad(i32, &hio_i32[self.hio_out_tok / 4 + row], .acquire);
                }
            } else {
                try cmd.commitAsync();
                try self.step_done_ev.record(self.stream);
                for (0..b) |row| {
                    out_tokens[row] = try self.spinWaitResult(&hio_i32[self.hio_out_tok / 4 + row]);
                }
            }
        }

        const plan_err_ptr = &self.plan_err_buf.sliceAs(u32, 1).?[0];
        if (@atomicLoad(u32, plan_err_ptr, .acquire) != 0) return error.InvalidShape;

        if (out_logits_opt) |lg| {
            const bytes = b * N_VOCAB * @sizeOf(f32);
            try self.copyToHostChecked(self.work_buf, std.mem.sliceAsBytes(lg[0 .. b * N_VOCAB])[0..bytes], self.wo.head_logits);
        }

        for (0..b) |row| {
            const ss = &self.slot_states[slots[row]];
            ss.prev_tokens = .{ ss.prev_tokens[1], tokens[row] };
        }
    }

    /// Begins incremental host PLE prefetch into `host_io[wo.ple_row]` during `MtpDrafter.draft()`,
    /// hiding 100% of host PLE IQ4_NL gather behind GPU MTP execution (0-ULP bit-exact).
    pub fn beginPlePrefetch(self: *CudaExecutor, root_tok: i32) void {
        self.pre_ple_count = 0;
        self.pre_ple_start_prev = self.slot_states[0].prev_tokens;
        self.pre_ple_cur_prev = self.slot_states[0].prev_tokens;
        self.prefetchPleRow(root_tok);
    }

    pub fn prefetchPleRow(self: *CudaExecutor, tok: i32) void {
        if (self.pre_ple_count >= MAX_VERIFY_T) return;
        const hio_f32 = self.host_io.sliceAs(f32, self.hio_total / 4) orelse return;
        const row = self.pre_ple_count;
        const ple_rows = computePleRows(tok, self.pre_ple_cur_prev, self.pack.ple);
        self.pre_ple_cur_prev = .{ self.pre_ple_cur_prev[1], tok };
        const ple_dst = hio_f32[self.wo.ple_row / 4 + row * N_EMBD ..][0..N_EMBD];
        for (0..PLE_N_HEADS) |h| {
            self.gatherPleRow(ple_rows[h], ple_dst[h * PLE_HEAD_DIM ..][0..PLE_HEAD_DIM]);
        }
        self.pre_ple_toks[row] = tok;
        self.pre_ple_count = row + 1;
    }

    /// Runs a multi-token verify window (`1 <= tokens.len <= 8`) starting at `pos0` via a single
    /// captured CUDA Graph and writes the greedy argmax token for each row into `out_tokens[0..T]`.
    /// For `T == 1`, GDN state, QSA indexer, and PLE history are updated in place; for `T > 1`,
    /// call `commitWindow(tokens, pos0, n_keep)` once acceptance is known.
    pub fn verifyWindow(self: *CudaExecutor, tokens: []const i32, pos0: i32, out_tokens: []i32) !void {
        return self.verifyWindowEx(tokens, pos0, out_tokens, null, null);
    }

    /// Runs a verify window with optional GPU stochastic sampling (`sampler_opt`, `top_k in 1..64`)
    /// or exact full-vocab logits readout (`out_logits_opt`).
    /// - Greedy (`sampler_opt == null` or `greedy/temperature <= 0/top_k == 1` and `out_logits_opt == null`):
    ///   100% unchanged fast path (`screen_k = 1`, `sampler_greedy_cluster`, zero extra kernels).
    /// - Sampled (`top_k in 2..64`, `out_logits_opt == null`):
    ///   writes `screen_k = k` with zero graph recapture, appends `sampler_sort` (`k <= 32`) or
    ///   `sampler_one_block` (`33..64`) in the same CommandBuffer targeting `HIO_OUT_SAMPLED` with
    ///   `pv.counter = pos0` (row `t` draws `Philox(seed, pos0 + t)`).
    pub fn verifyWindowEx(
        self: *CudaExecutor,
        tokens: []const i32,
        pos0: i32,
        out_tokens: []i32,
        sampler_opt: ?SamplerParams,
        out_logits_opt: ?[]f32,
    ) !void {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        const t = tokens.len;
        if (t < 1 or t > MAX_VERIFY_T or out_tokens.len < t) return error.InvalidShape;
        if (pos0 < 0 or @as(usize, @intCast(pos0)) + t > self.max_cells) return error.InvalidShape;
        if (out_logits_opt) |lg| {
            if (lg.len < t * N_VOCAB) return error.InvalidShape;
        }
        if (out_logits_opt == null) try self.ensureLmHead1b();
        try self.ensureVerifyGraph(t);

        var sp: SamplerParams = .{};
        var samp_k: i32 = 1;
        var use_gpu_sampler = false;
        if (out_logits_opt == null) {
            if (sampler_opt) |in_sp| {
                const k = sampledK(in_sp.top_k);
                if (!in_sp.greedy and in_sp.temperature > 0.0 and k > 1 and in_sp.min_p < 1.0) {
                    if (k > 64) return error.InvalidShape;
                    sp = in_sp;
                    sp.counter = @intCast(pos0);
                    samp_k = k;
                    use_gpu_sampler = true;
                }
            }
        }

        const hio_u8 = self.host_io.sliceAs(u8, self.hio_total).?;
        const hio_i32 = self.host_io.sliceAs(i32, self.hio_total / 4).?;
        const hio_f32 = self.host_io.sliceAs(f32, self.hio_total / 4).?;

        // Pack per-window inputs contiguously in pinned host memory.
        const ple_hit = (self.pre_ple_count == t and
            self.pre_ple_start_prev[0] == self.slot_states[0].prev_tokens[0] and
            self.pre_ple_start_prev[1] == self.slot_states[0].prev_tokens[1] and
            std.mem.eql(i32, self.pre_ple_toks[0..t], tokens));
        self.pre_ple_count = 0;
        var ple_prev = self.slot_states[0].prev_tokens;
        for (0..t) |row| {
            const tok = tokens[row];
            const pos = pos0 + @as(i32, @intCast(row));
            const n_kv = pos + 1;
            const n_bid = @divTrunc(n_kv, @as(i32, QSA_IDX_BLOCK));
            const width: i32 = @min(n_kv, @as(i32, QSA_CAP));
            hio_i32[self.wo.tok / 4 + row] = tok;
            const sb = self.wo.step / 4 + row * QSA_STEP_COUNT;
            hio_i32[sb + 0] = pos;
            hio_i32[sb + 1] = n_kv;
            hio_i32[sb + 2] = n_bid;
            hio_i32[sb + 3] = width;
            @memset(hio_i32[self.wo.pos_q / 4 + row * QSA_NH ..][0..QSA_NH], pos);
            @memset(hio_i32[self.wo.pos_k / 4 + row * QSA_NKV ..][0..QSA_NKV], pos);
            @memset(hio_i32[self.wo.pos_i / 4 + row * QSA_IQ ..][0..QSA_IQ], pos);

            if (!ple_hit) {
                const ple_rows = computePleRows(tok, ple_prev, self.pack.ple);
                ple_prev = .{ ple_prev[1], tok };
                const ple_dst = hio_f32[self.wo.ple_row / 4 + row * N_EMBD ..][0..N_EMBD];
                for (0..PLE_N_HEADS) |h| {
                    self.gatherPleRow(ple_rows[h], ple_dst[h * PLE_HEAD_DIM ..][0..PLE_HEAD_DIM]);
                }
            }
        }
        @memset(hio_u8[self.wo.mid_cnt..][0..8192], 0);
        for (0..t) |row| {
            @atomicStore(i32, &hio_i32[self.hio_out_tok / 4 + row], -1, .release);
            if (use_gpu_sampler) {
                @atomicStore(i32, &hio_i32[self.hio_out_sampled / 4 + row], -1, .release);
            }
        }
        const screen_k_val: i32 = if (out_logits_opt != null) 0 else if (use_gpu_sampler) samp_k else 1;
        @atomicStore(i32, &hio_i32[self.wo.screen_k / 4], screen_k_val, .seq_cst);

        // Replay the pre-baked T-row verify CUDA Graph asynchronously and poll pinned output directly.
        self.last_verify_committed_df2 = false;
        self.last_verify_pos0 = pos0;
        const use_1b_card = (self.lmhead_1b_bits != 0 and self.kernels.lmhead_1b != null and use_gpu_sampler and
            sp.penalty_last_n <= 0 and sp.logit_bias == 0 and sp.allow_mask == 0 and
            sp.tfs_z == 0.0 and sp.typical_p == 0.0 and sp.top_a == 0.0 and
            sp.xtc_prob == 0.0 and sp.dyna_low == 0.0 and sp.dyna_high == 0.0 and sp.smooth_factor == 0.0 and
            samp_k <= 64);
        const need_full_logits = (out_logits_opt != null or (use_gpu_sampler and !use_1b_card));
        if (need_full_logits) try self.ensureVerifyGraphFull(t);

        if (self.verify_runner) |*vr| {
            try vr.waitCommitOnRun();
            if (use_gpu_sampler) {
                const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
                if (use_1b_card) {
                    try vr.launchAsync(self.verify_plain[t - 1]);
                    var samp_rec = cond_graph.Recorder.init(self.gpa);
                    defer samp_rec.deinit();
                    var dummy_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
                    const ce = StepEnc.initRecorder(&dummy_enc, validated, &samp_rec);
                    const logits_p = self.wptr(self.wo.head_logits);
                    const d_cand_logits = logits_p + LM1B_CAND_LOGITS_OFF;
                    const d_cand_ids = logits_p + LM1B_CAND_IDS_OFF;
                    const d_ccnt = logits_p + LM1B_CCNT_OFF;
                    const k_max_i32: i32 = @intCast(LM1B_KMAX);
                    const out_s = self.hptr(self.hio_out_sampled);
                    try ce.bind(self.kernels.lmhead_1b.?.cand_sampler_topk);
                    try ce.setVal(&d_cand_logits, 0);
                    try ce.setVal(&d_cand_ids, 1);
                    try ce.setVal(&d_ccnt, 2);
                    try ce.setVal(&k_max_i32, 3);
                    try ce.setVal(&samp_k, 4);
                    try ce.setVal(&sp.temperature, 5);
                    try ce.setVal(&sp.top_p, 6);
                    try ce.setVal(&sp.min_p, 7);
                    try ce.setVal(&sp.seed, 8);
                    try ce.setVal(&sp.counter, 9);
                    try ce.setVal(&out_s, 10);
                    try ce.launch(.{ 1, @intCast(t), 1 }, .{ 256, 1, 1 });
                    try vr.launchRecorderAsync(&samp_rec);
                } else {
                    const exec_full = if (self.lmhead_1b_bits != 0) self.verify_plain_full[t - 1] else self.verify_plain[t - 1];
                    try vr.launchAsync(exec_full);
                    var samp_rec = cond_graph.Recorder.init(self.gpa);
                    defer samp_rec.deinit();
                    var dummy_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
                    const ce = StepEnc.initRecorder(&dummy_enc, validated, &samp_rec);
                    if (samp_k <= 32) {
                        try self.encodeSamplerSort(ce, t, sp, samp_k, self.hptr(self.hio_out_sampled), 0);
                    } else {
                        try self.encodeSamplerOneBlock(ce, self.wptr(self.wo.head_logits), t, sp, self.hptr(self.hio_out_sampled));
                    }
                    try vr.launchRecorderAsync(&samp_rec);
                }
                try vr.recordStepDone();
                for (0..t) |row| {
                    out_tokens[row] = try self.spinWaitRunner(vr, &hio_i32[self.hio_out_sampled / 4 + row]);
                }
            } else if (out_logits_opt != null) {
                const exec_full = if (self.lmhead_1b_bits != 0) self.verify_plain_full[t - 1] else self.verify_plain[t - 1];
                try vr.launchAsync(exec_full);
                try vr.recordStepDone();
                try vr.syncIfBusy();
                for (0..t) |row| {
                    out_tokens[row] = @atomicLoad(i32, &hio_i32[self.hio_out_tok / 4 + row], .acquire);
                }
            } else {
                try vr.launchAsync(self.verify_plain[t - 1]);
                try vr.recordStepDone();
                for (0..t) |row| {
                    out_tokens[row] = try self.spinWaitRunner(vr, &hio_i32[self.hio_out_tok / 4 + row]);
                }
            }
            self.last_verify_committed_df2 = (self.df2_drafter != null);
        } else if (use_gpu_sampler) {
            if (self.commit_cmd != null) {
                try self.commit_done_ev.waitOnStream(self.stream);
            }
            const validated = try validateStepContract(self.work_buf.raw, self.work_buf.len);
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            if (use_1b_card) {
                try self.verify_graphs[t - 1].?.replay(&enc, &.{});
                const ce = StepEnc.init(&enc, validated);
                const logits_p = self.wptr(self.wo.head_logits);
                const d_cand_logits = logits_p + LM1B_CAND_LOGITS_OFF;
                const d_cand_ids = logits_p + LM1B_CAND_IDS_OFF;
                const d_ccnt = logits_p + LM1B_CCNT_OFF;
                const k_max_i32: i32 = @intCast(LM1B_KMAX);
                const out_s = self.hptr(self.hio_out_sampled);
                try ce.bind(self.kernels.lmhead_1b.?.cand_sampler_topk);
                try ce.setVal(&d_cand_logits, 0);
                try ce.setVal(&d_cand_ids, 1);
                try ce.setVal(&d_ccnt, 2);
                try ce.setVal(&k_max_i32, 3);
                try ce.setVal(&samp_k, 4);
                try ce.setVal(&sp.temperature, 5);
                try ce.setVal(&sp.top_p, 6);
                try ce.setVal(&sp.min_p, 7);
                try ce.setVal(&sp.seed, 8);
                try ce.setVal(&sp.counter, 9);
                try ce.setVal(&out_s, 10);
                try ce.launch(.{ 1, @intCast(t), 1 }, .{ 256, 1, 1 });
            } else {
                const g_full = if (self.lmhead_1b_bits != 0) &self.verify_graphs_full[t - 1].? else &self.verify_graphs[t - 1].?;
                try g_full.replay(&enc, &.{});
                const ce = StepEnc.init(&enc, validated);
                if (samp_k <= 32) {
                    try self.encodeSamplerSort(ce, t, sp, samp_k, self.hptr(self.hio_out_sampled), 0);
                } else {
                    try self.encodeSamplerOneBlock(ce, self.wptr(self.wo.head_logits), t, sp, self.hptr(self.hio_out_sampled));
                }
            }
            enc.end();
            try cmd.commitAsync();
            try self.step_done_ev.record(self.stream);
            for (0..t) |row| {
                out_tokens[row] = try self.spinWaitResult(&hio_i32[self.hio_out_sampled / 4 + row]);
            }
        } else {
            if (self.commit_cmd != null) {
                try self.commit_done_ev.waitOnStream(self.stream);
            }
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            if (out_logits_opt != null and self.lmhead_1b_bits != 0) {
                try self.verify_graphs_full[t - 1].?.replay(&enc, &.{});
            } else {
                try self.verify_graphs[t - 1].?.replay(&enc, &.{});
            }
            enc.end();
            if (out_logits_opt != null) {
                try self.commitAndWaitChecked(&cmd);
                for (0..t) |row| {
                    out_tokens[row] = @atomicLoad(i32, &hio_i32[self.hio_out_tok / 4 + row], .acquire);
                }
            } else {
                try cmd.commitAsync();
                try self.step_done_ev.record(self.stream);
                for (0..t) |row| {
                    out_tokens[row] = try self.spinWaitResult(&hio_i32[self.hio_out_tok / 4 + row]);
                }
            }
        }

        const plan_err_ptr = &self.plan_err_buf.sliceAs(u32, 1).?[0];
        if (@atomicLoad(u32, plan_err_ptr, .acquire) != 0) return error.InvalidShape;

        if (out_logits_opt) |lg| {
            const bytes = t * N_VOCAB * @sizeOf(f32);
            try self.copyToHostChecked(self.work_buf, std.mem.sliceAsBytes(lg[0 .. t * N_VOCAB])[0..bytes], self.wo.head_logits);
        }
        self.last_verify_t = t;
    }

    /// Commits the first `n_keep` rows (`1 <= n_keep <= last_verify_t`) of the most recent verify
    /// window into GDN recurrent/conv state, QSA indexer state, PLE history, and `prev_tokens`.
    /// Submitted asynchronously on `self.commit_stream` so it overlaps in parallel with MTP drafting.
    pub fn commitWindow(self: *CudaExecutor, tokens: []const i32, pos0: i32, n_keep: usize) !void {
        if (self.unusable) return error.CommandBufferExecutionFailed;
        if (n_keep < 1 or n_keep > self.last_verify_t or tokens.len < n_keep) return error.InvalidShape;
        for (0..n_keep) |i| {
            self.slot_states[0].prev_tokens = .{ self.slot_states[0].prev_tokens[1], tokens[i] };
        }
        if (self.last_verify_t == 1) return; // T == 1 updated GDN, QSA indexer, and PLE in place.

        try self.drainCommit();
        try self.ensureCommitGraph();
        const hio_i32 = self.host_io.sliceAs(i32, self.hio_total / 4).?;
        const cb = self.hio_commit / 4;
        hio_i32[cb + 0] = @intCast(n_keep);
        hio_i32[cb + 1] = @intCast(n_keep - 1);
        for (0..MAX_VERIFY_T) |row| {
            hio_i32[cb + 2 + row] = if (row < n_keep) pos0 + @as(i32, @intCast(row)) else -1;
        }
        @memset(hio_i32[cb + 2 + MAX_VERIFY_T ..][0..N_GDN_LAYERS], 0);
        self.commit_epoch +%= 1;
        if (self.commit_epoch == 0) self.commit_epoch = 1;
        hio_i32[cb + 2 + MAX_VERIFY_T + N_GDN_LAYERS] = self.commit_epoch;
        @atomicStore(i32, &hio_i32[cb + 2 + MAX_VERIFY_T + N_GDN_LAYERS + 1], 0, .seq_cst);

        if (self.verify_runner) |*vr| {
            try vr.launchCommitAsync(self.commit_plain);
            return;
        }
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.commit_stream, false, self.commit_hc);
        errdefer cmd.release();
        var enc = try cmd.beginCompute();
        try self.commit_graph.?.replay(&enc, &.{});
        enc.end();
        try cmd.commitAsync();
        try self.commit_done_ev.record(self.commit_stream);
        self.commit_cmd = cmd;
    }

    /// Runs one single-token decode step (all 40 layers + LM head + greedy sampler) via the
    /// captured CUDA Graph and returns the greedy argmax next token ID.
    pub fn stepToken(self: *CudaExecutor, token_id: i32, pos: i32) !i32 {
        return self.stepTokenEx(token_id, pos, null, null);
    }

    /// Runs one single-token decode step with optional GPU stochastic sampling or full-vocab logits.
    pub fn stepTokenEx(
        self: *CudaExecutor,
        token_id: i32,
        pos: i32,
        sampler_opt: ?SamplerParams,
        out_logits_opt: ?[]f32,
    ) !i32 {
        var out: [1]i32 = undefined;
        try self.verifyWindowEx(&.{token_id}, pos, &out, sampler_opt, out_logits_opt);
        try self.commitWindow(&.{token_id}, pos, 1);
        return out[0];
    }

    const HcMode = enum { none, block, parts };

    fn encodeVerifyPreamble(
        self: *const CudaExecutor,
        enc: *qs.Encoder,
        validated: CudaStepValidated,
        raw_rec: ?*cond_graph.Recorder,
        t: usize,
    ) !void {
        const ce = if (raw_rec) |r| StepEnc.initRecorder(enc, validated, r) else StepEnc.init(enc, validated);
        const t_u32: u32 = @intCast(t);

        // --- Stage per-window header from pinned host_io -> device work_buf on GPU ---
        {
            const n4: usize = self.wo.step_upload_bytes / 16;
            const stage: MtpStageArgs = .{
                .ns = 0,
                .fdst = self.work_base,
                .fsrc = self.host_io_base,
                .n4 = @intCast(n4),
            };
            const fb: u32 = @intCast(@min((n4 + 255) / 256, 30));
            try ce.bind(self.kernels.mtp_stage);
            try ce.setVal(&stage, 0);
            try ce.launch(.{ fb, 1, 1 }, .{ 256, 1, 1 });
        }

        // --- Preamble: Q8_0 token embedding (8192 hot VRAM rows + mapped host fallback) + broadcast ---
        {
            const emb_addr = try cuda.bufferDeviceAddress(self.emb_buf);
            const emb_hot_addr = try cuda.bufferDeviceAddress(self.emb_hot_buf);
            const ty: i32 = NATIVE_TYPE_Q8_0;
            const n_hot: i64 = EMB_HOT_ROWS;
            const row_bytes: u64 = Q8_0_ROW_BYTES_2048;
            const tok_p = self.wptr(self.wo.tok);
            const n_embd_i64: i64 = N_EMBD;
            const emb_out = self.wptr(self.wo.emb);
            try ce.bind(self.kernels.embed_rows);
            try ce.setVal(&ty, 0);
            try ce.setVal(&emb_addr, 1);
            try ce.setVal(&emb_hot_addr, 2);
            try ce.setVal(&n_hot, 3);
            try ce.setVal(&row_bytes, 4);
            try ce.setVal(&tok_p, 5);
            try ce.setVal(&n_embd_i64, 6);
            try ce.setVal(&emb_out, 7);
            try ce.launch(.{ t_u32, 1, 1 }, .{ 128, 1, 1 });

            const r_p = self.wptr(self.wo.R);
            if (raw_rec != null) {
                try qwen4_cuda.dispatch.encodeBroadcastStreamsWith(
                    ce,
                    self.work_buf.raw,
                    self.work_buf.len,
                    self.kernels.kgdag.broadcast_streams,
                    emb_out,
                    r_p,
                    N_EMBD,
                    HC,
                    t_u32,
                );
            } else {
                try qwen4_cuda.dispatch.encodeBroadcastStreams(
                    enc,
                    self.work_buf.raw,
                    self.work_buf.len,
                    self.kernels.kgdag.broadcast_streams,
                    emb_out,
                    r_p,
                    N_EMBD,
                    HC,
                    t_u32,
                );
            }
        }
    }

    fn encodeRoutePlan(
        self: *const CudaExecutor,
        ce: StepEnc,
        n_tok: usize,
        l: usize,
        d_res_base: u64,
        exp_base: u64,
        slot_off_addr: u64,
        plan_err_addr: u64,
    ) qs.Error!void {
        const n_tok_u32: u32 = @intCast(n_tok);
        const n_tok_i32: i32 = @intCast(n_tok);
        const logits_p = self.wptr(self.wo.router_logits);
        const ids_p = self.wptr(self.wo.router_ids);
        const w_p = self.wptr(self.wo.router_w);
        const rpa: ResidentPlanArgs = .{
            .res = d_res_base + @as(u64, l * N_EXPERT) * @sizeOf(i32),
            .n_expert = N_EXPERT,
            .cache_base = exp_base,
            .slot_off = slot_off_addr,
            .blob = @intCast(self.expert_layout.bytes),
            .plan = self.wptr(self.wo.plan),
            .capx = @intCast(self.max_work_rows * K_USED),
            .plan_err = plan_err_addr,
            .tally = 0,
        };
        if (n_tok == 1) {
            try ce.bind(self.kernels.route_plan1);
            try ce.setVal(&logits_p, 0);
            try ce.setVal(&ids_p, 1);
            try ce.setVal(&w_p, 2);
            try ce.setVal(&rpa, 3);
            try ce.launch(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        } else if (n_tok * K_USED <= 32) {
            try ce.bind(self.kernels.route_plan_few);
            try ce.setVal(&logits_p, 0);
            try ce.setVal(&ids_p, 1);
            try ce.setVal(&w_p, 2);
            try ce.setVal(&n_tok_i32, 3);
            try ce.setVal(&rpa, 4);
            try ce.launch(.{ 1, 1, 1 }, .{ 32, n_tok_u32, 1 });
        } else {
            try ce.bind(self.kernels.route_plan);
            try ce.setVal(&logits_p, 0);
            try ce.setVal(&ids_p, 1);
            try ce.setVal(&w_p, 2);
            try ce.setVal(&n_tok_i32, 3);
            try ce.setVal(&rpa, 4);
            try ce.launch(.{ 1, 1, 1 }, .{ 32, 32, 1 });
        }
    }

    fn encodeVerifyLayerPre(
        self: *const CudaExecutor,
        enc: *qs.Encoder,
        validated: CudaStepValidated,
        raw_rec: ?*cond_graph.Recorder,
        t: usize,
        l: usize,
        g: ?*const qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
        d_res_base: u64,
        exp_base: u64,
        slot_off_addr: u64,
        plan_err_addr: u64,
        page_table_addr: u64,
        join_shared_now: bool,
        df2_commit_span_out: ?*?cuda.GraphLaneSpan,
    ) !cuda.GraphLaneSpan {
        const ce = if (raw_rec) |r| StepEnc.initRecorder(enc, validated, r) else StepEnc.init(enc, validated);
        const t_u32: u32 = @intCast(t);
        const t_i32: i32 = @intCast(t);
        const ti: usize = t - 1;
        const rope: RopeArgs = .{};
        const gdn_base = self.slot_states[0].gdn_base;
        const ple_hist_addr = self.slot_states[0].ple_hist_base;
        const defer_combine = (t <= 2);
        const la = &self.layers[l];

        // Layer 1 PLE injection (runs after layer 0's combine, before layer 1's attn HC read).
        if (l == 1) {
            try self.encodePle(ce, ple_hist_addr, t, g, lanes);
        }

        // (A) Attention / Mixer Hyper-Connection Read
        const attn_mode: HcMode = if (l <= 1) .none else if (defer_combine) .parts else .block;
        try self.encodeHcRead(
            ce,
            t,
            attn_mode,
            .{
                .R = self.wptr(self.wo.R),
                .R_out = self.wptr(self.wo.R),
                .bo = self.wptr(self.wo.bo),
                .c_parts = if (attn_mode == .parts) self.wptr(self.wo.parts) else 0,
                .c_w = if (attn_mode == .parts) self.wptr(self.wo.router_w) else 0,
                .c_shared = if (attn_mode == .parts) self.wptr(self.wo.shared_out) else 0,
                .c_k = if (attn_mode == .parts) K_USED else 0,
                .inj_prev = self.wptr(self.wo.inj2),
                .w_norm = la.hc_attn_norm,
                .epsilon = RMS_EPS,
                .columns = t_i32,
            },
            la.hc_attn_down_codes,
            la.hc_attn_down_scales,
            la.hc_attn_inject,
            la.hc_attn_up_codes,
            la.hc_attn_up_scales,
            self.wptr(self.wo.mixed),
            self.wptr(self.wo.inj),
        );
        if (self.df2_drafter) |df2| {
            if (df2.tapSlotForLayer(l)) |tap_k| {
                try df2.encodeCaptureVerifyTap(enc, raw_rec, self.wptr(self.wo.mixed), t, tap_k);
                if (tap_k == cuda_dflash2.N_TAPS - 1) {
                    if (raw_rec) |r| {
                        if (df2_commit_span_out) |out_sp| {
                            const df2_fork: u32 = ce.cmdCount(g);
                            try df2.encodeCommitBodyRec(enc, r, df2.tap_base, self.wptr(self.wo.step), t);
                            const df2_end: u32 = ce.cmdCount(g);
                            out_sp.* = .{
                                .fork_before_cmd = df2_fork,
                                .start_cmd = df2_fork,
                                .end_cmd = df2_end,
                                .join_before_cmd = df2_end,
                                .lane = 3,
                                .disable_pdl = true,
                            };
                        }
                    }
                }
            }
        }

        // Quantize `mixed[t][N_EMBD]` -> `xq` (Q8_1) for GDN or QSA projections.
        try self.encodeQuantQ81(ce, self.wptr(self.wo.mixed), self.wptr(self.wo.xq), t_i32 * @as(i32, N_EMBD));

        // (B) Sequence Mixer: GDN (`k_mid<T>`) or QSA
        if (!la.is_qsa) {
            const gi = la.gdn_idx;
            const qkv_p = self.wptr(self.wo.qkv_L + gi * self.max_work_rows * GDN_C * 4);
            const h_p = self.wptr(self.wo.gdn_h_L + gi * self.max_work_rows * GDN_C * 4);
            const gate_p = self.wptr(self.wo.gdn_gate_L + gi * self.max_work_rows * GDN_HV * 4);
            const beta_p = self.wptr(self.wo.gdn_beta_L + gi * self.max_work_rows * GDN_HV * 4);
            var geo: MidGeo = .{};
            geo.ox = if (t <= 4) 71936 else 78080;
            var mp: MidChainMP = .{
                .geo = geo,
                .xq = self.wptr(self.wo.xq),
                .wq = la.attn_qkv,
                .wz = la.attn_gate,
                .wo = la.ssm_out,
                .rec = .{
                    .state = gdn_base + @as(u64, gi) * GDN_STATE_BYTES,
                    .qkv = qkv_p,
                    .conv_w = la.ssm_conv1d,
                    .x = self.wptr(self.wo.mixed),
                    .w_alpha = la.ssm_alpha,
                    .w_beta = la.ssm_beta,
                    .dt = la.ssm_dt_bias,
                    .ssm_a = la.ssm_a,
                    .z = self.wptr(self.wo.z),
                    .gamma = la.ssm_norm,
                    .h = h_p,
                    .gate = gate_p,
                    .beta = beta_p,
                    .yq = self.wptr(self.wo.xq),
                    .C = GDN_C,
                    .n_embd = N_EMBD,
                    .h_k = GDN_HK,
                    .h_v = GDN_HV,
                    .eps = RMS_EPS,
                    .early_trigger = 1,
                    .gate_act = 0,
                },
                .qkv = qkv_p,
                .z = self.wptr(self.wo.z),
                .bo = self.wptr(self.wo.bo),
                .abv = self.wptr(self.wo.mid_abv),
                .cnt = self.wptr(self.wo.mid_cnt),
                .par = @intCast(gi & 1),
                .pair_only = 0,
                .out = 1,
                .stm = self.gdn_tmaps[gi],
                .stamps = 0,
                .lay = @intCast(gi),
                .in_place = if (t == 1) 1 else 0,
                .rflag = 0,
            };
            const wire = MidChainMPWire.from(&mp);
            try ce.bind(self.kernels.k_mid[ti]);
            try ce.setVal(&wire, 0);
            try ce.setShared(101376);
            try ce.launch(.{ @min(self.sm_count, 170), 1, 1 }, .{ 512, 1, 1 });
        } else {
            try self.encodeQsa(ce, la, page_table_addr, rope, t, g, lanes);
        }

        // (C) FFN Hyper-Connection Read (Mode::Block, applies mixer `bo` + `inj` into `R`)
        try self.encodeHcRead(
            ce,
            t,
            .block,
            .{
                .R = self.wptr(self.wo.R),
                .R_out = self.wptr(self.wo.R),
                .bo = self.wptr(self.wo.bo),
                .inj_prev = self.wptr(self.wo.inj),
                .w_norm = la.hc_ffn_norm,
                .epsilon = RMS_EPS,
                .columns = t_i32,
            },
            la.hc_ffn_down_codes,
            la.hc_ffn_down_scales,
            la.hc_ffn_inject,
            la.hc_ffn_up_codes,
            la.hc_ffn_up_scales,
            self.wptr(self.wo.mixed),
            self.wptr(self.wo.inj2),
        );

        const sh_fork_cmd: u32 = ce.cmdCount(g);

        // (D) Router + Shared Expert Gate Scalar (`bf16_f32_mmvf_pair_kernel<256, 1|4|8, 2>`) on Lane 0
        {
            const x_p = self.wptr(self.wo.mixed);
            const ldx: i64 = N_EMBD;
            const y0 = self.wptr(self.wo.router_logits);
            const ldy0: i64 = N_EXPERT;
            const n0: i32 = N_EXPERT;
            const y1 = self.wptr(self.wo.sh_g);
            const ldy1: i64 = 1;
            const n1: i32 = 1;
            const n_in: i32 = N_EMBD;
            const pair_pipe = if (t == 1) self.kernels.bf16_mmvf_pair_1_2 else if (t <= 4) self.kernels.bf16_mmvf_pair_4_2 else self.kernels.bf16_mmvf_pair_8_2;
            try ce.bind(pair_pipe);
            try ce.setVal(&x_p, 0);
            try ce.setVal(&ldx, 1);
            try ce.setVal(&la.router, 2);
            try ce.setVal(&y0, 3);
            try ce.setVal(&ldy0, 4);
            try ce.setVal(&n0, 5);
            try ce.setVal(&la.shexp_gate_inp, 6);
            try ce.setVal(&y1, 7);
            try ce.setVal(&ldy1, 8);
            try ce.setVal(&n1, 9);
            try ce.setVal(&n_in, 10);
            try ce.setVal(&t_i32, 11);
            try ce.launch(.{ 129, 1, 1 }, .{ 256, 1, 1 });
        }
        const rg_done_cmd: u32 = ce.cmdCount(g) - 1;

        // (E) Route top-8 + Build Resident NVFP4 Plan on Lane 0
        try self.encodeRoutePlan(ce, t, l, d_res_base, exp_base, slot_off_addr, plan_err_addr);

        // (F) Shared Expert on Lane 1 (`disable_pdl = true`, forked before D, waits on D before sigmoid_scale)
        const sh_start_cmd: u32 = ce.cmdCount(g);
        try self.encodeQuantQ81(ce, self.wptr(self.wo.mixed), self.wptr(self.wo.sh_xq), t_i32 * @as(i32, N_EMBD));
        if (t == 1) {
            const m_gu: I8Mats = .{
                .w = .{ la.shexp_gate_w, la.shexp_up_w, la.shexp_up_w },
                .s = .{ la.shexp_gate_s, la.shexp_up_s, la.shexp_up_s },
                .y = .{ self.wptr(self.wo.sh_gate), self.wptr(self.wo.sh_up), self.wptr(self.wo.sh_up) },
                .n_out = .{ FF_SHARED, FF_SHARED, FF_SHARED },
                .end = .{ 128, 256, 256 },
            };
            const x_p = self.wptr(self.wo.sh_xq);
            const n_in: i32 = N_EMBD;
            const null_p: u64 = 0;
            try ce.bind(self.kernels.i8row_gemv_nosw);
            try ce.setVal(&m_gu, 0);
            try ce.setVal(&x_p, 1);
            try ce.setVal(&n_in, 2);
            try ce.setVal(&null_p, 3);
            try ce.setVal(&null_p, 4);
            try ce.launch(.{ 256, 1, 1 }, .{ 128, 1, 1 });

            const m_dn: I8Mats = .{
                .w = .{ la.shexp_down_w, la.shexp_down_w, la.shexp_down_w },
                .s = .{ la.shexp_down_s, la.shexp_down_s, la.shexp_down_s },
                .y = .{ self.wptr(self.wo.shared_out), self.wptr(self.wo.shared_out), self.wptr(self.wo.shared_out) },
                .n_out = .{ N_EMBD, N_EMBD, N_EMBD },
                .end = .{ 512, 512, 512 },
            };
            const n_in_dn: i32 = FF_SHARED;
            const g_p = self.wptr(self.wo.sh_gate);
            const u_p = self.wptr(self.wo.sh_up);
            try ce.bind(self.kernels.i8row_gemv_sw);
            try ce.setVal(&m_dn, 0);
            try ce.setVal(&null_p, 1);
            try ce.setVal(&n_in_dn, 2);
            try ce.setVal(&g_p, 3);
            try ce.setVal(&u_p, 4);
            try ce.setShared((FF_SHARED / 32) * Q8_1_BLOCK_BYTES); // 576 B
            try ce.launch(.{ 512, 1, 1 }, .{ 128, 1, 1 });
        } else {
            const x_p = self.wptr(self.wo.sh_xq);
            const g_p = self.wptr(self.wo.sh_gate);
            const u_p = self.wptr(self.wo.sh_up);
            const sh_out_p = self.wptr(self.wo.shared_out);
            const softcap: f32 = 0.0;
            const ws_gu: Q8PlanesSegs = .{ .w = .{
                .{ .codes = la.shexp_gate_w, .scales = 0, .row_scales = la.shexp_gate_s },
                .{ .codes = la.shexp_up_w, .scales = 0, .row_scales = la.shexp_up_s },
                .{ .codes = la.shexp_up_w, .scales = 0, .row_scales = la.shexp_up_s },
            } };
            const sa_gu: SegArgs = .{
                .end = .{ 16, 32, 32 },
                .row0 = .{ 0, 0, 0 },
                .n_out = .{ FF_SHARED, FF_SHARED, FF_SHARED },
                .x = .{ x_p, x_p, x_p },
                .y = .{ g_p, u_p, u_p },
            };
            const n_in_gu: i32 = N_EMBD;
            try ce.bind(self.kernels.q8p_chain);
            try ce.setVal(&ws_gu, 0);
            try ce.setVal(&sa_gu, 1);
            try ce.setVal(&n_in_gu, 2);
            try ce.setVal(&t_i32, 3);
            try ce.setVal(&softcap, 4);
            try ce.setShared(48768);
            try ce.launch(.{ 1, 32, 1 }, .{ 64, 1, 1 });

            const n_tot_sw: i32 = t_i32 * @as(i32, FF_SHARED);
            try ce.bind(self.kernels.swiglu_quantize_q8_1);
            try ce.setVal(&g_p, 0);
            try ce.setVal(&u_p, 1);
            try ce.setVal(&x_p, 2);
            try ce.setVal(&n_tot_sw, 3);
            try ce.launch(.{ @intCast(@divTrunc(n_tot_sw + 255, 256)), 1, 1 }, .{ 256, 1, 1 });

            const ws_dn: Q8PlanesSegs = .{ .w = .{
                .{ .codes = la.shexp_down_w, .scales = 0, .row_scales = la.shexp_down_s },
                .{ .codes = la.shexp_down_w, .scales = 0, .row_scales = la.shexp_down_s },
                .{ .codes = la.shexp_down_w, .scales = 0, .row_scales = la.shexp_down_s },
            } };
            const sa_dn: SegArgs = .{
                .end = .{ 64, 64, 64 },
                .row0 = .{ 0, 0, 0 },
                .n_out = .{ N_EMBD, N_EMBD, N_EMBD },
                .x = .{ x_p, x_p, x_p },
                .y = .{ sh_out_p, sh_out_p, sh_out_p },
            };
            const n_in_dn: i32 = FF_SHARED;
            try ce.bind(self.kernels.q8p_chain);
            try ce.setVal(&ws_dn, 0);
            try ce.setVal(&sa_dn, 1);
            try ce.setVal(&n_in_dn, 2);
            try ce.setVal(&t_i32, 3);
            try ce.setVal(&softcap, 4);
            try ce.setShared(48768);
            try ce.launch(.{ 1, 64, 1 }, .{ 64, 1, 1 });
        }
        const sh_sigmoid_cmd: u32 = ce.cmdCount(g);
        {
            const sh_out_p = self.wptr(self.wo.shared_out);
            const sh_g_p = self.wptr(self.wo.sh_g);
            if (raw_rec != null) {
                try qwen4_cuda.dispatch.encodeSigmoidScaleRowsWith(
                    ce,
                    self.work_buf.raw,
                    self.work_buf.len,
                    self.kernels.kgdag.sigmoid_scale_rows,
                    sh_g_p,
                    sh_out_p,
                    N_EMBD,
                    t_u32,
                );
            } else {
                try qwen4_cuda.dispatch.encodeSigmoidScaleRows(
                    enc,
                    self.work_buf.raw,
                    self.work_buf.len,
                    self.kernels.kgdag.sigmoid_scale_rows,
                    sh_g_p,
                    sh_out_p,
                    N_EMBD,
                    t_u32,
                );
            }
        }
        const sh_end_cmd: u32 = ce.cmdCount(g);

        const pending_span: cuda.GraphLaneSpan = .{
            .fork_before_cmd = sh_fork_cmd,
            .start_cmd = sh_start_cmd,
            .end_cmd = sh_end_cmd,
            .join_before_cmd = sh_end_cmd,
            .lane = 1,
            .extra_wait_after_cmd = rg_done_cmd,
            .extra_wait_before_cmd = sh_sigmoid_cmd,
            .disable_pdl = true,
        };
        if (join_shared_now) {
            try lanes.append(self.gpa, pending_span);
        }
        return pending_span;
    }

    const LM1B_CTAS: usize = (N_VOCAB + 255) / 256;
    const LM1B_KMAX: usize = 2048;
    const LM1B_TMIN: i32 = 512;
    const LM1B_CAND_LOGITS_OFF: usize = 0;
    const LM1B_CAND_IDS_OFF: usize = 64 * 1024;
    const LM1B_XPLANES_OFF: usize = 128 * 1024;
    const LM1B_XSEFF_OFF: usize = 136 * 1024;
    const LM1B_XBEFF_OFF: usize = 137 * 1024;
    const LM1B_GHIST_OFF: usize = 140 * 1024;
    const LM1B_CCNT_OFF: usize = 160 * 1024;
    const LM1B_SCORES_OFF: usize = 256 * 1024;

    fn encodeVerifyHead(
        self: *const CudaExecutor,
        enc: *qs.Encoder,
        validated: CudaStepValidated,
        raw_rec: ?*cond_graph.Recorder,
        t: usize,
        use_1b_head: bool,
    ) !void {
        const ce = if (raw_rec) |r| StepEnc.initRecorder(enc, validated, r) else StepEnc.init(enc, validated);
        const t_u32: u32 = @intCast(t);
        const t_i32: i32 = @intCast(t);
        const ti: usize = t - 1;
        // --- Final Output HC Read (writes final R[0..T] in place!) + W8A8 Quantize + Screened I8P Head + Greedy ---
        try self.encodeHcRead(
            ce,
            t,
            .block,
            .{
                .R = self.wptr(self.wo.R),
                .R_out = self.wptr(self.wo.R),
                .bo = self.wptr(self.wo.bo),
                .inj_prev = self.wptr(self.wo.inj2),
                .w_norm = self.head_addrs.hc_norm,
                .epsilon = RMS_EPS,
                .columns = t_i32,
            },
            self.head_addrs.hc_down_codes,
            self.head_addrs.hc_down_scales,
            0, // no inject
            self.head_addrs.hc_up_codes,
            self.head_addrs.hc_up_scales,
            self.wptr(self.wo.head_mixed),
            0, // no inject_out
        );
        {
            const hm_p = self.wptr(self.wo.head_mixed);
            const wx_p = self.wptr(self.wo.head_w8_x);
            const ws_p = self.wptr(self.wo.head_w8_s);
            const n_in: i32 = N_EMBD;
            try ce.bind(self.kernels.w8a8_quantize);
            try ce.setVal(&hm_p, 0);
            try ce.setVal(&wx_p, 1);
            try ce.setVal(&ws_p, 2);
            try ce.setVal(&n_in, 3);
            try ce.setVal(&t_i32, 4);
            try ce.launch(.{ t_u32, 1, 1 }, .{ 256, 1, 1 });

            // 2-stage 1-bit sign-sketch screen + exact 0-ULP i8p refine (~70 us vs 279 us!)
            const logits_p = self.wptr(self.wo.head_logits);
            const n_rows: i32 = N_VOCAB;
            const out_tok_p = self.hptr(self.hio_out_tok);
            if (use_1b_head and self.lmhead_1b_bits != 0 and self.kernels.lmhead_1b != null) {
                const lm = self.kernels.lmhead_1b.?;
                const two_i32: i32 = 2;
                const k_max_i32: i32 = @intCast(LM1B_KMAX);
                const t_min_i32: i32 = LM1B_TMIN;
                const d_cand_logits = logits_p + LM1B_CAND_LOGITS_OFF;
                const d_cand_ids = logits_p + LM1B_CAND_IDS_OFF;
                const d_xplanes = logits_p + LM1B_XPLANES_OFF;
                const d_xs_eff = logits_p + LM1B_XSEFF_OFF;
                const d_xb_eff = logits_p + LM1B_XBEFF_OFF;
                const d_ghist = logits_p + LM1B_GHIST_OFF;
                const d_ccnt = logits_p + LM1B_CCNT_OFF;
                const d_scores = logits_p + LM1B_SCORES_OFF;

                try ce.bind(lm.x_bplanes);
                try ce.setVal(&wx_p, 0);
                try ce.setVal(&ws_p, 1);
                try ce.setVal(&d_xplanes, 2);
                try ce.setVal(&d_xs_eff, 3);
                try ce.setVal(&d_xb_eff, 4);
                try ce.setVal(&d_ghist, 5);
                try ce.setVal(&d_ccnt, 6);
                try ce.setVal(&t_i32, 7);
                try ce.setVal(&two_i32, 8);
                try ce.launch(.{ t_u32, 1, 1 }, .{ 256, 1, 1 });

                try ce.bind(lm.screen_1b_p2[ti]);
                try ce.setVal(&self.lmhead_1b_bits, 0);
                try ce.setVal(&self.lmhead_1b_alpha, 1);
                try ce.setVal(&d_xplanes, 2);
                try ce.setVal(&d_xs_eff, 3);
                try ce.setVal(&d_xb_eff, 4);
                try ce.setVal(&d_scores, 5);
                try ce.setVal(&d_ghist, 6);
                try ce.setVal(&n_rows, 7);
                try ce.launch(.{ @intCast(LM1B_CTAS), 1, 1 }, .{ 256, 1, 1 });

                try ce.bind(lm.select_global);
                try ce.setVal(&d_scores, 0);
                try ce.setVal(&d_ghist, 1);
                try ce.setVal(&d_cand_ids, 2);
                try ce.setVal(&d_ccnt, 3);
                try ce.setVal(&n_rows, 4);
                try ce.setVal(&k_max_i32, 5);
                try ce.setVal(&t_min_i32, 6);
                try ce.launch(.{ 128, t_u32, 1 }, .{ 256, 1, 1 });

                try ce.bind(lm.refine_i8p);
                try ce.setVal(&wx_p, 0);
                try ce.setVal(&ws_p, 1);
                try ce.setVal(&self.head_addrs.head_codes, 2);
                try ce.setVal(&self.head_addrs.head_scales, 3);
                try ce.setVal(&d_cand_ids, 4);
                try ce.setVal(&d_ccnt, 5);
                try ce.setVal(&d_cand_logits, 6);
                try ce.setVal(&t_i32, 7);
                try ce.setVal(&n_rows, 8);
                try ce.setVal(&k_max_i32, 9);
                try ce.launch(.{ @intCast((LM1B_KMAX + 3) / 4), t_u32, 1 }, .{ 128, 1, 1 });

                try ce.bind(lm.cand_argmax);
                try ce.setVal(&d_cand_logits, 0);
                try ce.setVal(&d_cand_ids, 1);
                try ce.setVal(&d_ccnt, 2);
                try ce.setVal(&k_max_i32, 3);
                try ce.setVal(&out_tok_p, 4);
                try ce.launch(.{ 1, t_u32, 1 }, .{ 256, 1, 1 });
            } else {
                // Screened exact top-1 LM head (`i8p_screen_kernel<T>` + `i8p_rows_kernel<T>`).
                const vscratch_p = self.wptr(self.wo.head_vscratch);
                const screen_k_p = self.wptr(self.wo.screen_k);
                const ld: i32 = N_VOCAB;
                const null_p: u64 = 0;
                const k_list_cap: u32 = 1024; // i8p_head.cu: kListCap = 1024 (__shared__ uint32_t list[1024])
                const n_vocab_u32: u32 = @intCast(N_VOCAB);
                var rows_grid: u32 = self.sm_count * 4;
                if (@as(u64, rows_grid) * k_list_cap < n_vocab_u32) rows_grid = (n_vocab_u32 + k_list_cap - 1) / k_list_cap;
                const per_block_u32: u32 = (n_vocab_u32 + rows_grid - 1) / rows_grid;
                const per_block: i32 = @intCast(per_block_u32);
                rows_grid = (n_vocab_u32 + per_block_u32 - 1) / per_block_u32;
                try ce.bind(self.kernels.i8p_screen[ti]);
                try ce.setVal(&self.head_addrs.head_codes, 0);
                try ce.setVal(&self.head_addrs.head_scales, 1);
                try ce.setVal(&wx_p, 2);
                try ce.setVal(&ws_p, 3);
                try ce.setVal(&logits_p, 4);
                try ce.setVal(&n_rows, 5);
                try ce.setVal(&ld, 6);
                try ce.setVal(&screen_k_p, 7);
                try ce.setVal(&vscratch_p, 8);
                try ce.launch(.{ self.sm_count * 3, 1, 1 }, .{ 256, 1, 1 });

                try ce.bind(self.kernels.i8p_rows[ti]);
                try ce.setVal(&self.head_addrs.head_codes, 0);
                try ce.setVal(&self.head_addrs.head_scales, 1);
                try ce.setVal(&wx_p, 2);
                try ce.setVal(&ws_p, 3);
                try ce.setVal(&logits_p, 4);
                try ce.setVal(&n_rows, 5);
                try ce.setVal(&ld, 6);
                try ce.setVal(&null_p, 7);
                try ce.setVal(&per_block, 8);
                try ce.setVal(&screen_k_p, 9);
                try ce.setVal(&vscratch_p, 10);
                try ce.launch(.{ rows_grid, 1, 1 }, .{ 256, 1, 1 });

                // Greedy cluster argmax (8-CTA cluster per token) writing directly to pinned host memory.
                try ce.bind(self.kernels.sampler_greedy_cluster);
                try ce.setVal(&logits_p, 0);
                try ce.setVal(&n_rows, 1);
                try ce.setVal(&out_tok_p, 2);
                try ce.launch(.{ 8, t_u32, 1 }, .{ 1024, 1, 1 });
            }
        }
    }

    fn encodeVerifyWindow(
        self: *const CudaExecutor,
        enc: *qs.Encoder,
        validated: CudaStepValidated,
        raw_rec: ?*cond_graph.Recorder,
        t: usize,
        g: ?*const qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
        use_1b_head: bool,
    ) !void {
        try self.encodeVerifyPreamble(enc, validated, raw_rec, t);

        const d_res_base = try cuda.bufferDeviceAddress(self.d_res_buf);
        const exp_base = try cuda.bufferDeviceAddress(self.experts_buf);
        const slot_off_addr = try cuda.bufferDeviceAddress(self.slot_off_buf);
        const plan_err_addr = try cuda.bufferDeviceAddress(self.plan_err_buf);
        const page_table_addr = try cuda.bufferDeviceAddress(self.qsa_page_table_buf);
        const ce = if (raw_rec) |r| StepEnc.initRecorder(enc, validated, r) else StepEnc.init(enc, validated);
        var df2_commit_span: ?cuda.GraphLaneSpan = null;

        for (0..N_LAYERS) |l| {
            var span = try self.encodeVerifyLayerPre(
                enc,
                validated,
                raw_rec,
                t,
                l,
                g,
                lanes,
                d_res_base,
                exp_base,
                slot_off_addr,
                plan_err_addr,
                page_table_addr,
                false,
                &df2_commit_span,
            );
            // In resident full-graph mode, join Lane 1 right before `moe_combine` (after `down_tma`).
            const t_i32: i32 = @intCast(t);
            const t_u32: u32 = @intCast(t);
            const defer_combine = (t <= 2);
            {
                const capx: usize = self.max_work_rows * K_USED;
                const pl = self.wptr(self.wo.plan);
                const p_counts = pl;
                const p_start = pl + 4 * 4;
                const p_dst = p_start + (capx + 1) * 4;
                const p_tok = p_dst + capx * 4;
                const ptr_i32_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~@as(usize, 1);
                const p_ptr = pl + ptr_i32_off * 4;
                const xp: XtPlan = .{
                    .ptr = p_ptr,
                    .start = p_start,
                    .n_groups = p_counts,
                    .dst = p_dst,
                    .tok = p_tok,
                };
                const mixed_p = self.wptr(self.wo.mixed);
                const xh16_p = self.wptr(self.wo.xh16);
                const hit_p = self.wptr(self.wo.hit_scratch);
                const parts_p = self.wptr(self.wo.parts);

                if (t == 1) {
                    try ce.bind(self.kernels.gate_up_tma_small);
                    try ce.setVal(&xp, 0);
                    try ce.setVal(&self.expert_layout, 1);
                    try ce.setVal(&mixed_p, 2);
                    try ce.setVal(&hit_p, 3);
                    try ce.setShared(80000);
                    try ce.launch(.{ @min(self.sm_count, 144), 1, 1 }, .{ 256, 1, 1 });
                } else {
                    const words: i32 = t_i32 * @as(i32, N_EMBD / 2);
                    try ce.bind(self.kernels.moe_rows_f16);
                    try ce.setVal(&mixed_p, 0);
                    try ce.setVal(&words, 1);
                    try ce.setVal(&xh16_p, 2);
                    try ce.launch(.{ @intCast(@divTrunc(words + 255, 256)), 1, 1 }, .{ 256, 1, 1 });

                    try ce.bind(self.kernels.gate_up_tma_bulk);
                    try ce.setVal(&xp, 0);
                    try ce.setVal(&self.expert_layout, 1);
                    try ce.setVal(&xh16_p, 2);
                    try ce.setVal(&hit_p, 3);
                    try ce.setShared(69792);
                    try ce.launch(.{ self.sm_count, 1, 1 }, .{ 96, 1, 1 });
                }

                if (t <= 2) {
                    try ce.bind(self.kernels.down_tma_64);
                    try ce.setVal(&xp, 0);
                    try ce.setVal(&self.expert_layout, 1);
                    try ce.setVal(&hit_p, 2);
                    try ce.setVal(&parts_p, 3);
                    try ce.setShared(53568);
                    try ce.launch(.{ self.sm_count, 1, 1 }, .{ 160, 1, 1 });
                } else {
                    try ce.bind(self.kernels.down_tma_128);
                    try ce.setVal(&xp, 0);
                    try ce.setVal(&self.expert_layout, 1);
                    try ce.setVal(&hit_p, 2);
                    try ce.setVal(&parts_p, 3);
                    try ce.setShared(90432);
                    try ce.launch(.{ self.sm_count, 1, 1 }, .{ 288, 1, 1 });
                }
            }
            span.join_before_cmd = ce.cmdCount(g);
            try lanes.append(self.gpa, span);

            if (!defer_combine or l == 0 or l == N_LAYERS - 1) {
                const parts_p = self.wptr(self.wo.parts);
                const rw_p = self.wptr(self.wo.router_w);
                const sh_p = self.wptr(self.wo.shared_out);
                const bo_p = self.wptr(self.wo.bo);
                if (raw_rec != null) {
                    try qwen4_cuda.dispatch.encodeMoeCombineWith(
                        ce,
                        self.work_buf.raw,
                        self.work_buf.len,
                        self.kernels.kgdag.moe_combine,
                        parts_p,
                        rw_p,
                        sh_p,
                        bo_p,
                        N_EMBD,
                        K_USED,
                        t_u32,
                    );
                } else {
                    try qwen4_cuda.dispatch.encodeMoeCombine(
                        enc,
                        self.work_buf.raw,
                        self.work_buf.len,
                        self.kernels.kgdag.moe_combine,
                        parts_p,
                        rw_p,
                        sh_p,
                        bo_p,
                        N_EMBD,
                        K_USED,
                        t_u32,
                    );
                }
            }
        }

        if (df2_commit_span) |*sp| {
            sp.join_before_cmd = ce.cmdCount(g);
            try lanes.append(self.gpa, sp.*);
        }

        try self.encodeVerifyHead(enc, validated, raw_rec, t, use_1b_head);
    }
    fn encodeCommit(
        self: *const CudaExecutor,
        enc: *qs.Encoder,
        validated: CudaStepValidated,
        raw_rec: ?*cond_graph.Recorder,
    ) qs.Error!void {
        const ce = if (raw_rec) |r| StepEnc.initRecorder(enc, validated, r) else StepEnc.init(enc, validated);
        const cd = self.wptr(self.wo.commit_data);
        const ctl = self.wptr(self.wo.commit_ctl);
        const epoch_p = cd + (2 + MAX_VERIFY_T + N_GDN_LAYERS) * 4;
        const begun_p = epoch_p + 4;

        // 0. Stage commit_data (256 B) from pinned host_io -> device work_buf on GPU.
        {
            const stage: MtpStageArgs = .{
                .ns = 0,
                .fdst = cd,
                .fsrc = self.hptr(self.hio_commit),
                .n4 = 256 / 16,
            };
            try ce.bind(self.kernels.mtp_stage);
            try ce.setVal(&stage, 0);
            try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
        }

        // 1. Initialize GDN commit epoch counters.
        try ce.bind(self.kernels.gdn_commit_begin);
        try ce.setVal(&ctl, 0);
        try ce.setVal(&epoch_p, 1);
        try ce.setVal(&begun_p, 2);
        try ce.launch(.{ 1, 1, 1 }, .{ 1, 1, 1 });

        // 2. Commit all 10 QSA indexers (restore tail from snapshot + append n_keep rows).
        var qa: QsaCommitLayers = .{
            .pos = cd + 2 * 4,
            .rope_pos = self.wptr(self.wo.pos_k),
            .rope_stride = QSA_NKV,
            .epsilon = RMS_EPS,
            .n_layers = N_QSA_LAYERS,
            .n_tok = MAX_VERIFY_T,
        };
        var qi: usize = 0;
        for (0..N_LAYERS) |l| {
            const la = &self.layers[l];
            if (!la.is_qsa) continue;
            const st = &self.slot_states[0].qsa_states[qi];
            qa.layer[qi] = .{
                .raw = self.wptr(self.wo.idx_raw_L + qi * self.max_work_rows * QSA_ID * 4),
                .tail_snap = self.wptr(self.wo.idx_tail_snap_L + (qi * self.max_slots) * (QSA_IDX_BLOCK - 1) * QSA_ID * 4),
                .gamma = la.idx_k_norm,
                .tail = st.idx_tail,
                .dead = st.idx_dead,
                .pooled = st.idx_pooled,
                .block_pos = st.idx_block_pos,
                .max_cells = @intCast(self.max_cells),
                .pooled_stride = QSA_ID,
            };
            qi += 1;
        }
        const theta_scale: f32 = 0.6042963902381328;
        const freq_scale: f32 = 1.0;
        const zero_f32: f32 = 0.0;
        const mscale: f32 = 1.0;
        const null_u64: u64 = 0;
        const rt: RopeTab = .{};
        try ce.bind(self.kernels.qsa_commit_layers);
        try ce.setVal(&qa, 0);
        try ce.setVal(&theta_scale, 1);
        try ce.setVal(&freq_scale, 2);
        try ce.setVal(&zero_f32, 3);
        try ce.setVal(&zero_f32, 4);
        try ce.setVal(&zero_f32, 5);
        try ce.setVal(&mscale, 6);
        try ce.setVal(&null_u64, 7);
        try ce.setVal(&rt, 8);
        try ce.launch(.{ N_QSA_LAYERS, 1, 1 }, .{ 256, 1, 1 });

        // 3. Restore PLE conv history to snapshot `n_keep - 1`.
        const ple_hist_addr = self.slot_states[0].ple_hist_base;
        const ple_snap_addr = self.wptr(self.wo.ple_hist_snap);
        const ple_stride: i64 = PLE_HIST_LEN * HC_DIM;
        const idx_p = cd + 4;
        try ce.bind(self.kernels.copy_indexed);
        try ce.setVal(&ple_hist_addr, 0);
        try ce.setVal(&ple_snap_addr, 1);
        try ce.setVal(&ple_stride, 2);
        try ce.setVal(&idx_p, 3);
        try ce.setVal(&ple_stride, 4);
        try ce.launch(.{ 64, 1, 1 }, .{ 256, 1, 1 });

        // 4. Commit all 30 GDN layers' recurrent state + conv history for `n_keep` rows.
        const gdn_base = self.slot_states[0].gdn_base;
        const ga: GdnCommitLayers = .{
            .state = gdn_base,
            .h = self.wptr(self.wo.gdn_h_L),
            .qkv = self.wptr(self.wo.qkv_L),
            .gate = self.wptr(self.wo.gdn_gate_L),
            .beta = self.wptr(self.wo.gdn_beta_L),
            .state_stride = GDN_STATE_FLOATS,
            .h_stride = self.max_work_rows * GDN_C,
            .gb_stride = self.max_work_rows * GDN_HV,
            .C = GDN_C,
            .h_k = GDN_HK,
            .h_v = GDN_HV,
            .n_layers = N_GDN_LAYERS,
            .n_keep = cd,
            .conv_only = 0,
            .in_place = cd + (2 + MAX_VERIFY_T) * 4,
        };
        const conv_blocks: i32 = (GDN_C + 127) / 128;
        try ce.bind(self.kernels.gdn_commit_layers);
        try ce.setVal(&ga, 0);
        try ce.setVal(&conv_blocks, 1);
        try ce.setVal(&ctl, 2);
        try ce.launch(.{ @min(self.sm_count, 128), 1, 1 }, .{ 32, 4, 1 });
    }

    fn encodeHcRead(
        self: *const CudaExecutor,
        ce: StepEnc,
        t: usize,
        mode: HcMode,
        inputs: HcInputs,
        down_codes: u64,
        down_scales: u64,
        inject_w: u64,
        up_codes: u64,
        up_scales: u64,
        mixed_out: u64,
        inject_out: u64,
    ) qs.Error!void {
        if (t > MAX_BATCH_B) {
            var r0: usize = 0;
            while (r0 < t) {
                const nc: usize = @min(MAX_BATCH_B, t - r0);
                var sub = inputs;
                sub.R = inputs.R + @as(u64, r0 * HC_DIM * 4);
                sub.R_out = inputs.R_out + @as(u64, r0 * HC_DIM * 4);
                if (inputs.bo != 0) sub.bo = inputs.bo + @as(u64, r0 * N_EMBD * 4);
                if (inputs.c_parts != 0) sub.c_parts = inputs.c_parts + @as(u64, r0 * K_USED * N_EMBD * 4);
                if (inputs.c_w != 0) sub.c_w = inputs.c_w + @as(u64, r0 * K_USED * 4);
                if (inputs.c_shared != 0) sub.c_shared = inputs.c_shared + @as(u64, r0 * N_EMBD * 4);
                if (inputs.inj_prev != 0) sub.inj_prev = inputs.inj_prev + @as(u64, r0 * HC * 4);
                sub.columns = @intCast(nc);
                const sub_mixed = mixed_out + @as(u64, r0 * N_EMBD * 4);
                const sub_inj: u64 = if (inject_out != 0) inject_out + @as(u64, r0 * HC * 4) else 0;
                try self.encodeHcRead(ce, nc, mode, sub, down_codes, down_scales, inject_w, up_codes, up_scales, sub_mixed, sub_inj);
                r0 += nc;
            }
            return;
        }
        const t_i32: i32 = @intCast(t);
        const t_u32: u32 = @intCast(t);
        const has_inj = (inject_w != 0);
        const norm_p = self.wptr(self.wo.hc_norm);
        const partials_p = self.wptr(self.wo.hc_partials);

        if (t <= 2) {
            const stage_r = (mode != .none) or (inputs.R_out != inputs.R);
            const staged: u64 = if (stage_r) self.wptr(self.wo.hc_staged) else 0;
            const down_pipe = if (t == 1) switch (mode) {
                .none => self.kernels.hc_down1_none_inj,
                .block => if (has_inj) self.kernels.hc_down1_block_inj else self.kernels.hc_down1_block_noinj,
                .parts => self.kernels.hc_down1_parts_inj,
            } else switch (mode) {
                .none => self.kernels.hc_down2_none_inj,
                .block => if (has_inj) self.kernels.hc_down2_block_inj else self.kernels.hc_down2_block_noinj,
                .parts => self.kernels.hc_down2_parts_inj,
            };
            const down_smem: usize = 8 * HC_DIM + t * HC_DIM;

            try ce.bind(down_pipe);
            try ce.setVal(&inputs, 0);
            try ce.setVal(&down_codes, 1);
            try ce.setVal(&down_scales, 2);
            try ce.setVal(&inject_w, 3);
            try ce.setVal(&staged, 4);
            try ce.setVal(&norm_p, 5);
            try ce.setVal(&partials_p, 6);
            try ce.setVal(&inject_out, 7);
            try ce.setShared(down_smem);
            try ce.launch(.{ 32, 1, 1 }, .{ 1024, 1, 1 });

            const null_p: u64 = 0;
            const up_out: UpOutput = .{ .z = norm_p, .x = mixed_out, .columns = t_i32 };
            try ce.bind(self.kernels.hc_up_latent);
            try ce.setVal(&null_p, 0);
            try ce.setVal(&null_p, 1);
            try ce.setVal(&up_codes, 2);
            try ce.setVal(&up_scales, 3);
            try ce.setVal(&up_out, 4);
            try ce.setVal(&partials_p, 5);
            try ce.setVal(&staged, 6);
            try ce.setVal(&inputs.R_out, 7);
            try ce.launch(.{ 256, 1, 1 }, .{ 128, 1, 1 });
        } else {
            // Encoded TMA route (T = 3..8): combine_stream_encode -> down_small -> finish_small_down -> grouped_up_kernel<false>
            const codes_p = self.wptr(self.wo.hc_codes);
            const controls_p = self.wptr(self.wo.hc_controls);
            const enc_pipe = switch (mode) {
                .none => self.kernels.hc_enc_none_inj,
                .block => if (has_inj) self.kernels.hc_enc_block_inj else self.kernels.hc_enc_block_noinj,
                .parts => unreachable,
            };
            try ce.bind(enc_pipe);
            try ce.setVal(&inputs, 0);
            try ce.setVal(&inject_w, 1);
            try ce.setVal(&codes_p, 2);
            try ce.setVal(&controls_p, 3);
            try ce.setVal(&norm_p, 4);
            try ce.launch(.{ t_u32 * @as(u32, HC), 1, 1 }, .{ 256, 1, 1 });

            const hc_fp8_base = try cuda.bufferDeviceAddress(self.hc_fp8_buf);
            const maps: Fp8TmaDescriptors = .{
                .activation = try cuda.encodeTensorMap2DEx(
                    self.dev,
                    cuda.CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    self.work_buf,
                    self.wo.hc_codes,
                    HC_DIM,
                    t,
                    HC_DIM,
                    128,
                    16,
                    cuda.CU_TENSOR_MAP_SWIZZLE_128B,
                    cuda.CU_TENSOR_MAP_L2_PROMOTION_NONE,
                ),
                .weight = try cuda.encodeTensorMap2DEx(
                    self.dev,
                    cuda.CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    self.hc_fp8_buf,
                    @intCast(down_codes - hc_fp8_base),
                    HC_DIM,
                    HC_LR,
                    HC_DIM,
                    128,
                    16,
                    cuda.CU_TENSOR_MAP_SWIZZLE_128B,
                    cuda.CU_TENSOR_MAP_L2_PROMOTION_NONE,
                ),
            };
            try ce.bind(self.kernels.hc_down_small);
            try ce.setVal(&maps, 0);
            try ce.setVal(&partials_p, 1);
            try ce.setVal(&t_i32, 2);
            try ce.setShared(16448);
            try ce.launch(.{ 256, 1, 1 }, .{ 64, 1, 1 });

            const ctrl_elems: usize = t * 16 * @as(usize, if (has_inj) 5 else 1);
            const uscales_p = controls_p + ctrl_elems * 4;
            try ce.bind(if (has_inj) self.kernels.hc_finish_inj else self.kernels.hc_finish_noinj);
            try ce.setVal(&partials_p, 0);
            try ce.setVal(&down_scales, 1);
            try ce.setVal(&controls_p, 2);
            try ce.setVal(&codes_p, 3);
            try ce.setVal(&uscales_p, 4);
            try ce.setVal(&inject_out, 5);
            try ce.setVal(&t_i32, 6);
            try ce.launch(.{ 1, t_u32, 1 }, .{ 256, 1, 1 });

            const null_p: u64 = 0;
            const up_out: UpOutput = .{ .z = norm_p, .x = mixed_out, .columns = t_i32 };
            try ce.bind(self.kernels.hc_up_enc);
            try ce.setVal(&codes_p, 0);
            try ce.setVal(&uscales_p, 1);
            try ce.setVal(&up_codes, 2);
            try ce.setVal(&up_scales, 3);
            try ce.setVal(&up_out, 4);
            try ce.setVal(&null_p, 5);
            try ce.setVal(&null_p, 6);
            try ce.setVal(&null_p, 7);
            try ce.launch(.{ 256, 1, 1 }, .{ 128, 1, 1 });
        }
    }

    fn encodeQuantQ81(self: *const CudaExecutor, ce: StepEnc, x_p: u64, y_p: u64, n_total: i32) qs.Error!void {
        try ce.bind(self.kernels.quantize_q8_1);
        try ce.setVal(&x_p, 0);
        try ce.setVal(&y_p, 1);
        try ce.setVal(&n_total, 2);
        try ce.launch(.{ @intCast(@divTrunc(n_total + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodePle(
        self: *const CudaExecutor,
        ce: StepEnc,
        ple_hist_addr: u64,
        t: usize,
        g: ?*const qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
    ) !void {
        const ple_x = self.wptr(self.wo.ple_row);
        const ple_val = self.wptr(self.wo.ple_val);
        const ple_key = self.wptr(self.wo.ple_key);
        const n_in: i32 = N_EMBD;
        const t_i32: i32 = @intCast(t);
        const t_u32: u32 = @intCast(t);

        const ple_fork_cmd: u32 = ce.cmdCount(g);
        const ple_val_start: u32 = ple_fork_cmd;
        if (t == 1) {
            try ce.bind(self.kernels.bf16_mmvf);
            try ce.setVal(&ple_x, 0);
            try ce.setVal(&self.ple_addrs.value_bf16, 1);
            try ce.setVal(&ple_val, 2);
            try ce.setVal(&n_in, 3);
            try ce.launch(.{ N_EMBD, 1, 1 }, .{ 256, 1, 1 });
        } else {
            const multi_pipe = if (t <= 4) self.kernels.bf16_mmvf_multi_4 else self.kernels.bf16_mmvf_multi_8;
            const ldx: i64 = N_EMBD;
            const ldy_v: i64 = N_EMBD;
            const n_out_v: i32 = N_EMBD;
            try ce.bind(multi_pipe);
            try ce.setVal(&ple_x, 0);
            try ce.setVal(&ldx, 1);
            try ce.setVal(&self.ple_addrs.value_bf16, 2);
            try ce.setVal(&ple_val, 3);
            try ce.setVal(&ldy_v, 4);
            try ce.setVal(&n_in, 5);
            try ce.setVal(&t_i32, 6);
            try ce.setVal(&n_out_v, 7);
            try ce.launch(.{ N_EMBD / 2, 1, 1 }, .{ 256, 1, 1 });
        }
        const ple_val_end: u32 = ce.cmdCount(g);

        if (t == 1) {
            try ce.bind(self.kernels.bf16_mmvf);
            try ce.setVal(&ple_x, 0);
            try ce.setVal(&self.ple_addrs.key_bf16, 1);
            try ce.setVal(&ple_key, 2);
            try ce.setVal(&n_in, 3);
            try ce.launch(.{ HC_DIM, 1, 1 }, .{ 256, 1, 1 });
        } else {
            const multi_pipe = if (t <= 4) self.kernels.bf16_mmvf_multi_4 else self.kernels.bf16_mmvf_multi_8;
            const ldx: i64 = N_EMBD;
            const ldy_k: i64 = HC_DIM;
            const n_out_k: i32 = HC_DIM;
            try ce.bind(multi_pipe);
            try ce.setVal(&ple_x, 0);
            try ce.setVal(&ldx, 1);
            try ce.setVal(&self.ple_addrs.key_bf16, 2);
            try ce.setVal(&ple_key, 3);
            try ce.setVal(&ldy_k, 4);
            try ce.setVal(&n_in, 5);
            try ce.setVal(&t_i32, 6);
            try ce.setVal(&n_out_k, 7);
            try ce.launch(.{ HC_DIM / 2, 1, 1 }, .{ 256, 1, 1 });
        }
        const ple_join_cmd: u32 = ce.cmdCount(g);
        try lanes.append(self.gpa, .{
            .fork_before_cmd = ple_fork_cmd,
            .start_cmd = ple_val_start,
            .end_cmd = ple_val_end,
            .join_before_cmd = ple_join_cmd,
            .lane = 1,
        });

        const gated_p = self.wptr(self.wo.ple_scratch);
        const norm_p = gated_p + t * HC_DIM * @sizeOf(f32);
        const pwr: PleWinRows = .{
            .R = self.wptr(self.wo.R),
            .bo = self.wptr(self.wo.bo),
            .inject = self.wptr(self.wo.inj2),
            .key = ple_key,
            .value = ple_val,
            .norm_key = self.ple_addrs.norm_key,
            .norm_query = self.ple_addrs.norm_query,
            .norm_conv = self.ple_addrs.norm_conv,
            .gated = gated_p,
            .normalized = norm_p,
        };
        try ce.bind(self.kernels.ple_win_rows);
        try ce.setVal(&pwr, 0);
        try ce.launch(.{ HC, t_u32, 1 }, .{ 1024, 1, 1 });

        const r_p = self.wptr(self.wo.R);
        const snap_p = self.wptr(self.wo.ple_hist_snap);
        try ce.bind(self.kernels.ple_win_conv);
        try ce.setVal(&r_p, 0);
        try ce.setVal(&gated_p, 1);
        try ce.setVal(&norm_p, 2);
        try ce.setVal(&self.ple_addrs.conv1d_f16, 3);
        try ce.setVal(&ple_hist_addr, 4);
        try ce.setVal(&snap_p, 5);
        try ce.setVal(&t_i32, 6);
        try ce.launch(.{ HC_DIM / 128, 1, 1 }, .{ 128, 1, 1 });
    }

    fn encodeQsa(
        self: *const CudaExecutor,
        ce: StepEnc,
        la: *const LayerAddrs,
        page_table_addr: u64,
        rope: RopeArgs,
        t: usize,
        g: ?*const qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
    ) !void {
        const qi = la.qsa_idx;
        const st = &self.slot_states[0].qsa_states[qi];
        const t_i32: i32 = @intCast(t);
        const t_u32: u32 = @intCast(t);
        const ti: usize = t - 1;
        const idx_raw_p = self.wptr(self.wo.idx_raw_L + qi * self.max_work_rows * QSA_ID * 4);
        const tail_snap_p = self.wptr(self.wo.idx_tail_snap_L + (qi * self.max_slots) * (QSA_IDX_BLOCK - 1) * QSA_ID * 4);

        // 3-way parallel QSA preamble after `quantize_q8_1(mixed -> xq)`:
        //   Lane 1: idx_pair -> qsa_idx_post -> block_scores -> block_topk
        //   Lane 2: V -> K -> qsa_kv_post
        //   Lane 0: Q -> qsa_q_post
        // All three join onto Lane 0 immediately before `verify_attn`.
        const qsa_fork_cmd: u32 = ce.cmdCount(g);
        const idx_start_cmd: u32 = qsa_fork_cmd;

        // 1. Indexer K (128) + Indexer Q (512) pair GEMV (`bf16_f32_mmvf_pair_kernel<256, 1|4|8, 4>`)
        {
            const x_p = self.wptr(self.wo.mixed);
            const ldx: i64 = N_EMBD;
            const ldy0: i64 = QSA_ID;
            const n0: i32 = QSA_ID;
            const y1 = self.wptr(self.wo.qidx);
            const ldy1: i64 = QSA_IQ * QSA_ID;
            const n1: i32 = QSA_IQ * QSA_ID;
            const n_in: i32 = N_EMBD;
            const pair_pipe = if (t == 1) self.kernels.bf16_mmvf_pair_1_4 else if (t <= 4) self.kernels.bf16_mmvf_pair_4_4 else self.kernels.bf16_mmvf_pair_8_4;
            try ce.bind(pair_pipe);
            try ce.setVal(&x_p, 0);
            try ce.setVal(&ldx, 1);
            try ce.setVal(&la.idx_k_proj, 2);
            try ce.setVal(&idx_raw_p, 3);
            try ce.setVal(&ldy0, 4);
            try ce.setVal(&n0, 5);
            try ce.setVal(&la.idx_q_proj, 6);
            try ce.setVal(&y1, 7);
            try ce.setVal(&ldy1, 8);
            try ce.setVal(&n1, 9);
            try ce.setVal(&n_in, 10);
            try ce.setVal(&t_i32, 11);
            try ce.launch(.{ 160, 1, 1 }, .{ 256, 1, 1 });
        }

        const kv_base: QsaDecKvPost = .{
            .kcur = self.wptr(self.wo.kcur),
            .vcur = self.wptr(self.wo.vcur),
            .pos_k = self.wptr(self.wo.pos_k),
            .pos_stride = 0,
            .k_norm = la.attn_k_norm,
            .steps = self.wptr(self.wo.step),
            .k_q = st.k_q,
            .v_q = st.v_q,
            .k_scale = st.k_scale,
            .v_scale = st.v_scale,
            .page_table = page_table_addr,
            .idx_raw = idx_raw_p,
            .idx_k_norm = la.idx_k_norm,
            .tail = st.idx_tail,
            .dead = st.idx_dead,
            .pooled = st.idx_pooled,
            .block_pos = st.idx_block_pos,
            .tail_snap = tail_snap_p,
            .max_cells = @intCast(self.max_cells),
            .pooled_stride = QSA_ID,
            .eps = RMS_EPS,
            .part = 0,
        };
        const q_base: QsaDecQPost = .{
            .q_full = self.wptr(self.wo.qfull),
            .qcur = self.wptr(self.wo.qcur),
            .pos_q = self.wptr(self.wo.pos_q),
            .q_norm = la.attn_q_norm,
            .q_idx = self.wptr(self.wo.qidx),
            .pos_i = self.wptr(self.wo.pos_i),
            .idx_q_norm = la.idx_q_norm,
            .eps = RMS_EPS,
            .rot = 0,
            .part = 0,
        };

        // 2. Indexer post (norm + RoPE + tail snapshot + pool append)
        {
            var kp = kv_base;
            kp.part = 2;
            var qp = q_base;
            qp.part = 2;
            const n_kv: i32 = QSA_NKV;
            const n_head: i32 = QSA_NH;
            const idx_heads: i32 = QSA_IQ;
            const q_blocks: i32 = t_i32 * @as(i32, QSA_IQ);
            try ce.bind(self.kernels.qsa_idx_post);
            try ce.setVal(&kp, 0);
            try ce.setVal(&qp, 1);
            try ce.setVal(&t_i32, 2);
            try ce.setVal(&n_kv, 3);
            try ce.setVal(&n_head, 4);
            try ce.setVal(&idx_heads, 5);
            try ce.setVal(&q_blocks, 6);
            try ce.setVal(&rope, 7);
            try ce.launch(.{ @intCast(q_blocks + 1), 1, 1 }, .{ 256, 1, 1 });
        }

        // 3. Block scores + Top-K cluster (8-CTA cluster per token)
        {
            const ps: i64 = QSA_ID;
            const qidx_p = self.wptr(self.wo.qidx);
            const step_p = self.wptr(self.wo.step);
            const mb: i64 = @intCast(self.max_blocks);
            const scores_p = self.wptr(self.wo.qsa_scores);
            const skip_id: i32 = 1;
            const score_pipe = if (t == 1) self.kernels.qsa_block_scores_1 else if (t == 2) self.kernels.qsa_block_scores_2 else if (t <= 4) self.kernels.qsa_block_scores_4 else self.kernels.qsa_block_scores_4x4;
            const score_grid: [3]u32 = if (t <= 4) .{ self.sm_count * 2, 1, 1 } else .{ self.sm_count, 2, 1 };
            try ce.bind(score_pipe);
            try ce.setVal(&st.idx_pooled, 0);
            try ce.setVal(&ps, 1);
            try ce.setVal(&st.idx_dead, 2);
            try ce.setVal(&qidx_p, 3);
            try ce.setVal(&step_p, 4);
            try ce.setVal(&t_i32, 5);
            try ce.setVal(&mb, 6);
            try ce.setVal(&scores_p, 7);
            try ce.setVal(&skip_id, 8);
            try ce.launch(score_grid, .{ 256, 1, 1 });

            const cap: i64 = QSA_CAP;
            const sel_p = self.wptr(self.wo.qsa_sel);
            try ce.bind(self.kernels.qsa_block_topk_cluster);
            try ce.setVal(&scores_p, 0);
            try ce.setVal(&step_p, 1);
            try ce.setVal(&mb, 2);
            try ce.setVal(&cap, 3);
            try ce.setVal(&sel_p, 4);
            try ce.launch(.{ 8, t_u32, 1 }, .{ 1024, 1, 1 });
        }
        const idx_end_cmd: u32 = ce.cmdCount(g);
        const kv_start_cmd: u32 = idx_end_cmd;

        // 4. Paired V+K projection + KV post on Lane 2; Q projection + Q post on Lane 0
        const xq_p = self.wptr(self.wo.xq);
        try self.encodeDenseSkPair(
            ce,
            self.kernels.dense_sk_4[ti],
            la.attn_v,
            self.wptr(self.wo.vcur),
            QSA_NKV * QSA_HD,
            la.attn_k,
            self.wptr(self.wo.kcur),
            QSA_NKV * QSA_HD,
            xq_p,
        );
        {
            var kp = kv_base;
            kp.part = 1;
            const n_kv: i32 = QSA_NKV;
            const pg: i32 = QSA_PAGE_SIZE;
            try ce.bind(self.kernels.qsa_kv_post);
            try ce.setVal(&kp, 0);
            try ce.setVal(&t_i32, 1);
            try ce.setVal(&n_kv, 2);
            try ce.setVal(&pg, 3);
            try ce.setVal(&rope, 4);
            try ce.launch(.{ t_u32 * @as(u32, QSA_NKV), 1, 1 }, .{ 256, 1, 1 });
        }
        const kv_end_cmd: u32 = ce.cmdCount(g);

        try self.encodeDenseSk(ce, self.kernels.dense_sk_4[ti], la.attn_q, self.wptr(self.wo.qfull), QSA_NH * 2 * QSA_HD, xq_p);
        {
            var qp = q_base;
            qp.part = 1;
            const n_head: i32 = QSA_NH;
            const idx_heads: i32 = QSA_IQ;
            try ce.bind(self.kernels.qsa_q_post);
            try ce.setVal(&qp, 0);
            try ce.setVal(&t_i32, 1);
            try ce.setVal(&n_head, 2);
            try ce.setVal(&idx_heads, 3);
            try ce.setVal(&rope, 4);
            try ce.launch(.{ t_u32 * @as(u32, QSA_NH), 1, 1 }, .{ 256, 1, 1 });
        }
        const qsa_join_cmd: u32 = ce.cmdCount(g);
        try lanes.append(self.gpa, .{
            .fork_before_cmd = qsa_fork_cmd,
            .start_cmd = idx_start_cmd,
            .end_cmd = idx_end_cmd,
            .join_before_cmd = qsa_join_cmd,
            .lane = 1,
        });
        try lanes.append(self.gpa, .{
            .fork_before_cmd = qsa_fork_cmd,
            .start_cmd = kv_start_cmd,
            .end_cmd = kv_end_cmd,
            .join_before_cmd = qsa_join_cmd,
            .lane = 2,
        });

        // 5. Sparse Attention (`verify_attn` + `verify_attn_merge`, which also writes gated Q8_1 into `xq`)
        {
            const aa: AttnArgs = .{
                .q = self.wptr(self.wo.qcur),
                .p = .{
                    .k_q = st.k_q,
                    .v_q = st.v_q,
                    .k_scale = st.k_scale,
                    .v_scale = st.v_scale,
                    .page_table = page_table_addr,
                },
                .ids = self.wptr(self.wo.qsa_sel),
                .steps = self.wptr(self.wo.step),
                .scratch = self.wptr(self.wo.qsa_attn_scratch),
                .attn = self.wptr(self.wo.qsa_attn_out),
                .q_full = self.wptr(self.wo.qfull),
                .attn_gated = self.wptr(self.wo.qsa_attn_gated),
                .xq = xq_p,
                .n_rows = t_i32,
            };
            if (t == 1) {
                try ce.bind(self.kernels.qsa_verify_attn_1);
                try ce.setVal(&aa, 0);
                try ce.setShared(84992);
                try ce.launch(.{ QSA_ATTN_CHUNKS, QSA_NKV, 1 }, .{ 256, 1, 1 });
            } else {
                try ce.bind(self.kernels.qsa_verify_attn_wide);
                try ce.setVal(&aa, 0);
                try ce.setShared(34304);
                try ce.launch(.{ QSA_ATTN_CHUNKS, QSA_NKV, t_u32 }, .{ 128, 1, 1 });
            }

            try ce.bind(self.kernels.qsa_verify_attn_merge);
            try ce.setVal(&aa, 0);
            try ce.setShared(136);
            try ce.launch(.{ QSA_NH, t_u32, 1 }, .{ 256, 1, 1 });
        }

        // 6. Output projection (`dense_sk_kernel<T, 8>`, 4096 -> 2048 -> `bo`)
        try self.encodeDenseSk(ce, self.kernels.dense_sk_8[ti], la.attn_output, self.wptr(self.wo.bo), N_EMBD, xq_p);
    }

    fn encodeDenseSkPair(
        self: *const CudaExecutor,
        ce: StepEnc,
        pipe: qs.Pipeline,
        w0: u64,
        y0: u64,
        n0: i32,
        w1: u64,
        y1: u64,
        n1: i32,
        x_p: u64,
    ) qs.Error!void {
        _ = self;
        try ce.bind(pipe);
        try ce.setVal(&w0, 0);
        try ce.setVal(&y0, 1);
        try ce.setVal(&n0, 2);
        try ce.setVal(&w1, 3);
        try ce.setVal(&y1, 4);
        try ce.setVal(&n1, 5);
        try ce.setVal(&x_p, 6);
        try ce.launch(.{ @intCast(@divTrunc(n0 + n1 + 7, 8)), 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeDenseSk(
        self: *const CudaExecutor,
        ce: StepEnc,
        pipe: qs.Pipeline,
        w0: u64,
        y0: u64,
        n0: i32,
        x_p: u64,
    ) qs.Error!void {
        _ = self;
        const zero_u64: u64 = 0;
        const zero_i32: i32 = 0;
        try ce.bind(pipe);
        try ce.setVal(&w0, 0);
        try ce.setVal(&y0, 1);
        try ce.setVal(&n0, 2);
        try ce.setVal(&zero_u64, 3);
        try ce.setVal(&zero_u64, 4);
        try ce.setVal(&zero_i32, 5);
        try ce.setVal(&x_p, 6);
        try ce.launch(.{ @intCast(@divTrunc(n0 + 7, 8)), 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeDenseSkPairBatch(
        self: *const CudaExecutor,
        ce: StepEnc,
        b: usize,
        comptime ch: usize,
        w0: u64,
        y0: u64,
        n0: i32,
        w1: u64,
        y1: u64,
        n1: i32,
        x_p: u64,
    ) qs.Error!void {
        const pipes = if (ch == 4) &self.kernels.dense_sk_4 else &self.kernels.dense_sk_8;
        const nb_bytes: u64 = @as(u64, ch * 16) * Q8_1_BLOCK_BYTES;
        const full: usize = b / MAX_VERIFY_T;
        const rest: usize = b % MAX_VERIFY_T;
        const gx: u32 = @intCast(@divTrunc(n0 + n1 + 7, 8));
        if (full > 0) {
            try ce.bind(pipes[MAX_VERIFY_T - 1]);
            try ce.setVal(&w0, 0);
            try ce.setVal(&y0, 1);
            try ce.setVal(&n0, 2);
            try ce.setVal(&w1, 3);
            try ce.setVal(&y1, 4);
            try ce.setVal(&n1, 5);
            try ce.setVal(&x_p, 6);
            try ce.launch(.{ gx, @intCast(full), 1 }, .{ 256, 1, 1 });
        }
        if (rest > 0) {
            const done: u64 = @intCast(full * MAX_VERIFY_T);
            const xr = x_p + done * nb_bytes;
            const y0r = y0 + done * @as(u64, @intCast(n0)) * 4;
            const y1r: u64 = if (n1 > 0) y1 + done * @as(u64, @intCast(n1)) * 4 else 0;
            try ce.bind(pipes[rest - 1]);
            try ce.setVal(&w0, 0);
            try ce.setVal(&y0r, 1);
            try ce.setVal(&n0, 2);
            try ce.setVal(&w1, 3);
            try ce.setVal(&y1r, 4);
            try ce.setVal(&n1, 5);
            try ce.setVal(&xr, 6);
            try ce.launch(.{ gx, 1, 1 }, .{ 256, 1, 1 });
        }
    }

    fn encodeDenseSkBatch(
        self: *const CudaExecutor,
        ce: StepEnc,
        b: usize,
        comptime ch: usize,
        w0: u64,
        y0: u64,
        n0: i32,
        x_p: u64,
    ) qs.Error!void {
        try self.encodeDenseSkPairBatch(ce, b, ch, w0, y0, n0, 0, 0, 0, x_p);
    }

    fn encodePleBatchSeg(
        self: *const CudaExecutor,
        ce: StepEnc,
        d_ple_slots_addr: u64,
        b: usize,
        spec_verify: bool,
    ) qs.Error!void {
        const ple_x = self.wptr(self.wo.ple_row);
        const ple_val = self.wptr(self.wo.ple_val);
        const ple_key = self.wptr(self.wo.ple_key);
        const ple_work = self.wptr(self.wo.ple_work);
        const seg_rows_p = self.wptr(self.wo.seg_rows);
        const ple_elems: i64 = PLE_HIST_LEN * HC_DIM;
        const n_in: i32 = N_EMBD;
        const b_i32: i32 = @intCast(b);
        const b_u32: u32 = @intCast(b);

        // 1. Gather each active slot's PLE conv history into contiguous `ple_work[0..b]`.
        {
            const dir_gather: i32 = 0;
            try ce.bind(self.kernels.ple_hist_seg);
            try ce.setVal(&ple_work, 0);
            try ce.setVal(&d_ple_slots_addr, 1);
            try ce.setVal(&seg_rows_p, 2);
            try ce.setVal(&ple_elems, 3);
            try ce.setVal(&dir_gather, 4);
            try ce.launch(.{ 64, b_u32, 1 }, .{ 256, 1, 1 });
        }

        // 2. Project PLE value & key across all `b` rows (`grid.y = ceil(b / 8)` for `b > 4`).
        if (b == 1) {
            try ce.bind(self.kernels.bf16_mmvf);
            try ce.setVal(&ple_x, 0);
            try ce.setVal(&self.ple_addrs.value_bf16, 1);
            try ce.setVal(&ple_val, 2);
            try ce.setVal(&n_in, 3);
            try ce.launch(.{ N_EMBD, 1, 1 }, .{ 256, 1, 1 });

            try ce.bind(self.kernels.bf16_mmvf);
            try ce.setVal(&ple_x, 0);
            try ce.setVal(&self.ple_addrs.key_bf16, 1);
            try ce.setVal(&ple_key, 2);
            try ce.setVal(&n_in, 3);
            try ce.launch(.{ HC_DIM, 1, 1 }, .{ 256, 1, 1 });
        } else {
            const multi_pipe = if (b <= 4) self.kernels.bf16_mmvf_multi_4 else self.kernels.bf16_mmvf_multi_8;
            const gy: u32 = if (b <= 4) 1 else @intCast((b + 7) / 8);
            const ldx: i64 = N_EMBD;
            const ldy_v: i64 = N_EMBD;
            const n_out_v: i32 = N_EMBD;
            try ce.bind(multi_pipe);
            try ce.setVal(&ple_x, 0);
            try ce.setVal(&ldx, 1);
            try ce.setVal(&self.ple_addrs.value_bf16, 2);
            try ce.setVal(&ple_val, 3);
            try ce.setVal(&ldy_v, 4);
            try ce.setVal(&n_in, 5);
            try ce.setVal(&b_i32, 6);
            try ce.setVal(&n_out_v, 7);
            try ce.launch(.{ N_EMBD / 2, gy, 1 }, .{ 256, 1, 1 });

            const ldy_k: i64 = HC_DIM;
            const n_out_k: i32 = HC_DIM;
            try ce.bind(multi_pipe);
            try ce.setVal(&ple_x, 0);
            try ce.setVal(&ldx, 1);
            try ce.setVal(&self.ple_addrs.key_bf16, 2);
            try ce.setVal(&ple_key, 3);
            try ce.setVal(&ldy_k, 4);
            try ce.setVal(&n_in, 5);
            try ce.setVal(&b_i32, 6);
            try ce.setVal(&n_out_k, 7);
            try ce.launch(.{ HC_DIM / 2, gy, 1 }, .{ 256, 1, 1 });
        }

        // 3. Per-row PLE gate & norm.
        const gated_p = self.wptr(self.wo.ple_scratch);
        const norm_p = gated_p + b * HC_DIM * @sizeOf(f32);
        const pwr: PleWinRows = .{
            .R = self.wptr(self.wo.R),
            .bo = self.wptr(self.wo.bo),
            .inject = self.wptr(self.wo.inj2),
            .key = ple_key,
            .value = ple_val,
            .norm_key = self.ple_addrs.norm_key,
            .norm_query = self.ple_addrs.norm_query,
            .norm_conv = self.ple_addrs.norm_conv,
            .gated = gated_p,
            .normalized = norm_p,
        };
        try ce.bind(self.kernels.ple_win_rows);
        try ce.setVal(&pwr, 0);
        try ce.launch(.{ HC, b_u32, 1 }, .{ 1024, 1, 1 });

        // 4. Segmented PLE conv1d + residual add + in-place `ple_work` history advance.
        const r_p = self.wptr(self.wo.R);
        const snap_p = self.wptr(self.wo.ple_hist_snap);
        try ce.bind(self.kernels.ple_win_conv_seg);
        try ce.setVal(&r_p, 0);
        try ce.setVal(&gated_p, 1);
        try ce.setVal(&norm_p, 2);
        try ce.setVal(&self.ple_addrs.conv1d_f16, 3);
        try ce.setVal(&ple_work, 4);
        try ce.setVal(&snap_p, 5);
        try ce.setVal(&seg_rows_p, 6);
        try ce.launch(.{ HC_DIM / 128, b_u32, 1 }, .{ 128, 1, 1 });

        // 5. Scatter updated PLE history from `ple_work` back into each slot's buffer (in-place mode only;
        //    speculative verify defers scatter to `commitVerifyBatchSeg` from `ple_hist_snap`).
        if (!spec_verify) {
            const dir_scatter: i32 = 1;
            try ce.bind(self.kernels.ple_hist_seg);
            try ce.setVal(&ple_work, 0);
            try ce.setVal(&d_ple_slots_addr, 1);
            try ce.setVal(&seg_rows_p, 2);
            try ce.setVal(&ple_elems, 3);
            try ce.setVal(&dir_scatter, 4);
            try ce.launch(.{ 64, b_u32, 1 }, .{ 256, 1, 1 });
        }
    }

    fn encodeQsaBatchSeg(
        self: *const CudaExecutor,
        ce: StepEnc,
        la: *const LayerAddrs,
        d_qsa_slots_base: u64,
        rope: RopeArgs,
        b: usize,
        spec_verify: bool,
        g: *const qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
    ) !void {
        const qi = la.qsa_idx;
        const b_i32: i32 = @intCast(b);
        const b_u32: u32 = @intCast(b);
        const n_segs_u32: u32 = if (spec_verify) @intCast(self.max_slots) else b_u32;
        const idx_raw_p = self.wptr(self.wo.idx_raw_L + qi * self.max_work_rows * QSA_ID * 4);
        const seg_tab: QsaSegTable = .{
            .slots = d_qsa_slots_base + @as(u64, qi * self.max_slots) * @sizeOf(QsaSegSlot),
            .rows = self.wptr(self.wo.qsa_segs),
            .segs = self.wptr(self.wo.qsa_segs) + (if (spec_verify) @as(u64, QSA_SEG_MAX_ROWS * @sizeOf(QsaSeg)) else 0),
            .n_rows = b_i32,
            .n_seg = @intCast(n_segs_u32),
        };

        const kv_base: QsaDecKvPost = .{
            .kcur = self.wptr(self.wo.kcur),
            .vcur = self.wptr(self.wo.vcur),
            .pos_k = self.wptr(self.wo.pos_k),
            .pos_stride = 0,
            .k_norm = la.attn_k_norm,
            .steps = self.wptr(self.wo.step),
            .idx_raw = idx_raw_p,
            .idx_k_norm = la.idx_k_norm,
            .tail_snap = if (spec_verify) self.wptr(self.wo.idx_tail_snap_L) else 0,
            .max_cells = @intCast(self.max_cells),
            .pooled_stride = QSA_ID,
            .eps = RMS_EPS,
            .part = 0,
        };
        const q_base: QsaDecQPost = .{
            .q_full = self.wptr(self.wo.qfull),
            .qcur = self.wptr(self.wo.qcur),
            .pos_q = self.wptr(self.wo.pos_q),
            .q_norm = la.attn_q_norm,
            .q_idx = self.wptr(self.wo.qidx),
            .pos_i = self.wptr(self.wo.pos_i),
            .idx_q_norm = la.idx_q_norm,
            .eps = RMS_EPS,
            .rot = 0,
            .part = 0,
        };

        // 3-way parallel QSA preamble (matching Basalt batch_capture + record_qsa):
        //   Lane 1: idx_pair -> qsa_q_post(part=2) -> qsa_kv_post_seg(part=2) -> block_scores_seg -> topk
        //   Lane 2: V+K paired dense_sk -> qsa_kv_post_seg(part=1)
        //   Lane 0: Q dense_sk -> qsa_q_post(part=1)
        const qsa_fork_cmd: u32 = @intCast(g.cmdCount());
        const idx_start_cmd: u32 = qsa_fork_cmd;

        // 1. Indexer K (128) + Indexer Q (512) pair GEMV (`grid.y = ceil(b / 8)` for `b > 4`)
        {
            const x_p = self.wptr(self.wo.mixed);
            const ldx: i64 = N_EMBD;
            const ldy0: i64 = QSA_ID;
            const n0: i32 = QSA_ID;
            const y1 = self.wptr(self.wo.qidx);
            const ldy1: i64 = QSA_IQ * QSA_ID;
            const n1: i32 = QSA_IQ * QSA_ID;
            const n_in: i32 = N_EMBD;
            const pair_pipe = if (b == 1) self.kernels.bf16_mmvf_pair_1_4 else if (b <= 4) self.kernels.bf16_mmvf_pair_4_4 else self.kernels.bf16_mmvf_pair_8_4;
            const gy: u32 = if (b <= 4) 1 else @intCast((b + 7) / 8);
            try ce.bind(pair_pipe);
            try ce.setVal(&x_p, 0);
            try ce.setVal(&ldx, 1);
            try ce.setVal(&la.idx_k_proj, 2);
            try ce.setVal(&idx_raw_p, 3);
            try ce.setVal(&ldy0, 4);
            try ce.setVal(&n0, 5);
            try ce.setVal(&la.idx_q_proj, 6);
            try ce.setVal(&y1, 7);
            try ce.setVal(&ldy1, 8);
            try ce.setVal(&n1, 9);
            try ce.setVal(&n_in, 10);
            try ce.setVal(&b_i32, 11);
            try ce.launch(.{ 160, gy, 1 }, .{ 256, 1, 1 });
        }

        // 2. Indexer Q post (`part = 2`) + segmented Indexer K append (`part = 2`, in place)
        {
            var qp2 = q_base;
            qp2.part = 2;
            const n_head: i32 = QSA_NH;
            const idx_heads: i32 = QSA_IQ;
            try ce.bind(self.kernels.qsa_q_post);
            try ce.setVal(&qp2, 0);
            try ce.setVal(&b_i32, 1);
            try ce.setVal(&n_head, 2);
            try ce.setVal(&idx_heads, 3);
            try ce.setVal(&rope, 4);
            try ce.launch(.{ b_u32 * @as(u32, QSA_IQ), 1, 1 }, .{ 256, 1, 1 });

            var kp2 = kv_base;
            kp2.part = 2;
            const n_kv: i32 = QSA_NKV;
            const pg: i32 = QSA_PAGE_SIZE;
            try ce.bind(self.kernels.qsa_kv_post_seg);
            try ce.setVal(&kp2, 0);
            try ce.setVal(&seg_tab, 1);
            try ce.setVal(&b_i32, 2);
            try ce.setVal(&n_kv, 3);
            try ce.setVal(&pg, 4);
            try ce.setVal(&rope, 5);
            try ce.launch(.{ n_segs_u32, 1, 1 }, .{ 256, 1, 1 });
        }

        // 3. Segmented block scores (`SEG_WARPS = 4` -> 128 threads/CTA!) + Top-K cluster
        {
            const qidx_p = self.wptr(self.wo.qidx);
            const step_p = self.wptr(self.wo.step);
            const mb: i64 = @intCast(self.max_blocks);
            const scores_p = self.wptr(self.wo.qsa_scores);
            const skip_id: i32 = 1;
            try ce.bind(self.kernels.qsa_block_scores_seg);
            try ce.setVal(&seg_tab, 0);
            try ce.setVal(&qidx_p, 1);
            try ce.setVal(&step_p, 2);
            try ce.setVal(&b_i32, 3);
            try ce.setVal(&mb, 4);
            try ce.setVal(&scores_p, 5);
            try ce.setVal(&skip_id, 6);
            try ce.launch(.{ self.sm_count * 2, 1, 1 }, .{ 128, 1, 1 });

            const cap: i64 = QSA_CAP;
            const sel_p = self.wptr(self.wo.qsa_sel);
            try ce.bind(self.kernels.qsa_block_topk_cluster);
            try ce.setVal(&scores_p, 0);
            try ce.setVal(&step_p, 1);
            try ce.setVal(&mb, 2);
            try ce.setVal(&cap, 3);
            try ce.setVal(&sel_p, 4);
            try ce.launch(.{ 8, b_u32, 1 }, .{ 1024, 1, 1 });
        }
        const idx_end_cmd: u32 = @intCast(g.cmdCount());
        const kv_start_cmd: u32 = idx_end_cmd;

        // 4. V+K paired projection + segmented KV append on Lane 2; Q projection + Q post on Lane 0
        const xq_p = self.wptr(self.wo.xq);
        try self.encodeDenseSkPairBatch(
            ce,
            b,
            4,
            la.attn_v,
            self.wptr(self.wo.vcur),
            QSA_NKV * QSA_HD,
            la.attn_k,
            self.wptr(self.wo.kcur),
            QSA_NKV * QSA_HD,
            xq_p,
        );
        {
            var kp1 = kv_base;
            kp1.part = 1;
            const n_kv: i32 = QSA_NKV;
            const pg: i32 = QSA_PAGE_SIZE;
            try ce.bind(self.kernels.qsa_kv_post_seg);
            try ce.setVal(&kp1, 0);
            try ce.setVal(&seg_tab, 1);
            try ce.setVal(&b_i32, 2);
            try ce.setVal(&n_kv, 3);
            try ce.setVal(&pg, 4);
            try ce.setVal(&rope, 5);
            try ce.launch(.{ b_u32 * @as(u32, QSA_NKV), 1, 1 }, .{ 256, 1, 1 });
        }
        const kv_end_cmd: u32 = @intCast(g.cmdCount());

        try self.encodeDenseSkBatch(ce, b, 4, la.attn_q, self.wptr(self.wo.qfull), QSA_NH * 2 * QSA_HD, xq_p);
        {
            var qp1 = q_base;
            qp1.part = 1;
            const n_head: i32 = QSA_NH;
            const idx_heads: i32 = QSA_IQ;
            try ce.bind(self.kernels.qsa_q_post);
            try ce.setVal(&qp1, 0);
            try ce.setVal(&b_i32, 1);
            try ce.setVal(&n_head, 2);
            try ce.setVal(&idx_heads, 3);
            try ce.setVal(&rope, 4);
            try ce.launch(.{ b_u32 * @as(u32, QSA_NH), 1, 1 }, .{ 256, 1, 1 });
        }
        const qsa_join_cmd: u32 = @intCast(g.cmdCount());
        try lanes.append(self.gpa, .{
            .fork_before_cmd = qsa_fork_cmd,
            .start_cmd = idx_start_cmd,
            .end_cmd = idx_end_cmd,
            .join_before_cmd = qsa_join_cmd,
            .lane = 1,
        });
        try lanes.append(self.gpa, .{
            .fork_before_cmd = qsa_fork_cmd,
            .start_cmd = kv_start_cmd,
            .end_cmd = kv_end_cmd,
            .join_before_cmd = qsa_join_cmd,
            .lane = 2,
        });

        // 5. Segmented Sparse Attention (`verify_attn<..., true>` + `verify_attn_merge`)
        {
            const aa: AttnArgs = .{
                .q = self.wptr(self.wo.qcur),
                .tab = seg_tab,
                .ids = self.wptr(self.wo.qsa_sel),
                .steps = self.wptr(self.wo.step),
                .scratch = self.wptr(self.wo.qsa_attn_scratch),
                .attn = self.wptr(self.wo.qsa_attn_out),
                .q_full = self.wptr(self.wo.qfull),
                .attn_gated = self.wptr(self.wo.qsa_attn_gated),
                .xq = xq_p,
                .n_rows = b_i32,
            };
            if (b == 1) {
                try ce.bind(self.kernels.qsa_verify_attn_seg_1);
                try ce.setVal(&aa, 0);
                try ce.setShared(84992);
                try ce.launch(.{ QSA_ATTN_CHUNKS, QSA_NKV, 1 }, .{ 256, 1, 1 });
            } else {
                try ce.bind(self.kernels.qsa_verify_attn_seg_wide);
                try ce.setVal(&aa, 0);
                try ce.setShared(34304);
                try ce.launch(.{ QSA_ATTN_CHUNKS, QSA_NKV, b_u32 }, .{ 128, 1, 1 });
            }

            try ce.bind(self.kernels.qsa_verify_attn_merge);
            try ce.setVal(&aa, 0);
            try ce.setShared(136);
            try ce.launch(.{ QSA_NH, b_u32, 1 }, .{ 256, 1, 1 });
        }

        // 6. Output projection (4096 -> 2048 -> `bo`)
        try self.encodeDenseSkBatch(ce, b, 8, la.attn_output, self.wptr(self.wo.bo), N_EMBD, xq_p);
    }

    fn encodeBatchStep(
        self: *const CudaExecutor,
        enc: *qs.Encoder,
        validated: CudaStepValidated,
        b: usize,
        spec_verify: bool,
        g: *const qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
    ) !void {
        const ce = StepEnc.init(enc, validated);
        const b_u32: u32 = @intCast(b);
        const b_i32: i32 = @intCast(b);
        const gdn_gates_pipe = self.kernels.gdn_gates orelse return error.Unsupported;
        const gdn_seg_conv_pipe = (if (spec_verify) self.kernels.gdn_seg_conv_8 else self.kernels.gdn_seg_conv) orelse return error.Unsupported;
        const gdn_rec_split_seg_pipe = (if (spec_verify) self.kernels.gdn_rec_split_seg_8 else self.kernels.gdn_rec_split_seg) orelse return error.Unsupported;
        const gdn_rec_norm_pipe = self.kernels.gdn_rec_norm orelse return error.Unsupported;

        // --- Stage per-batch header from pinned host_io -> device work_buf on GPU ---
        {
            const n4: usize = self.wo.step_upload_bytes / 16;
            const stage: MtpStageArgs = .{
                .ns = 0,
                .fdst = self.work_base,
                .fsrc = self.host_io_base,
                .n4 = @intCast(n4),
            };
            const fb: u32 = @intCast(@min((n4 + 255) / 256, 30));
            try ce.bind(self.kernels.mtp_stage);
            try ce.setVal(&stage, 0);
            try ce.launch(.{ fb, 1, 1 }, .{ 256, 1, 1 });
        }

        // --- Preamble: Q8_0 token embedding + broadcast to 4 HC streams ---
        {
            const emb_addr = try cuda.bufferDeviceAddress(self.emb_buf);
            const emb_hot_addr = try cuda.bufferDeviceAddress(self.emb_hot_buf);
            const ty: i32 = NATIVE_TYPE_Q8_0;
            const n_hot: i64 = EMB_HOT_ROWS;
            const row_bytes: u64 = Q8_0_ROW_BYTES_2048;
            const tok_p = self.wptr(self.wo.tok);
            const n_embd_i64: i64 = N_EMBD;
            const emb_out = self.wptr(self.wo.emb);
            try ce.bind(self.kernels.embed_rows);
            try ce.setVal(&ty, 0);
            try ce.setVal(&emb_addr, 1);
            try ce.setVal(&emb_hot_addr, 2);
            try ce.setVal(&n_hot, 3);
            try ce.setVal(&row_bytes, 4);
            try ce.setVal(&tok_p, 5);
            try ce.setVal(&n_embd_i64, 6);
            try ce.setVal(&emb_out, 7);
            try ce.launch(.{ b_u32, 1, 1 }, .{ 128, 1, 1 });

            const r_p = self.wptr(self.wo.R);
            try qwen4_cuda.dispatch.encodeBroadcastStreams(
                enc,
                self.work_buf.raw,
                self.work_buf.len,
                self.kernels.kgdag.broadcast_streams,
                emb_out,
                r_p,
                N_EMBD,
                HC,
                b_u32,
            );
        }

        const rope: RopeArgs = .{};
        const d_res_base = try cuda.bufferDeviceAddress(self.d_res_buf);
        const exp_base = try cuda.bufferDeviceAddress(self.experts_buf);
        const slot_off_addr = try cuda.bufferDeviceAddress(self.slot_off_buf);
        const plan_err_addr = try cuda.bufferDeviceAddress(self.plan_err_buf);
        const d_qsa_slots_base = try cuda.bufferDeviceAddress(self.d_qsa_slots_buf);
        const d_ple_slots_addr = try cuda.bufferDeviceAddress(self.d_ple_slots_buf);
        const seg_rows_p = self.wptr(self.wo.seg_rows);
        const defer_combine = (b <= 2);

        // --- 40 Transformer Layers ---
        for (0..N_LAYERS) |l| {
            const la = &self.layers[l];

            // Layer 1 segmented PLE injection (gather per-slot history -> conv -> optional scatter back).
            if (l == 1) {
                try self.encodePleBatchSeg(ce, d_ple_slots_addr, b, spec_verify);
            }

            // (A) Attention / Mixer Hyper-Connection Read (`Segment<16,16>` handles `b <= 80` in 1 tile!)
            const attn_mode: HcMode = if (l <= 1) .none else if (defer_combine) .parts else .block;
            try self.encodeHcRead(
                ce,
                b,
                attn_mode,
                .{
                    .R = self.wptr(self.wo.R),
                    .R_out = self.wptr(self.wo.R),
                    .bo = self.wptr(self.wo.bo),
                    .c_parts = if (attn_mode == .parts) self.wptr(self.wo.parts) else 0,
                    .c_w = if (attn_mode == .parts) self.wptr(self.wo.router_w) else 0,
                    .c_shared = if (attn_mode == .parts) self.wptr(self.wo.shared_out) else 0,
                    .c_k = if (attn_mode == .parts) K_USED else 0,
                    .inj_prev = self.wptr(self.wo.inj2),
                    .w_norm = la.hc_attn_norm,
                    .epsilon = RMS_EPS,
                    .columns = b_i32,
                },
                la.hc_attn_down_codes,
                la.hc_attn_down_scales,
                la.hc_attn_inject,
                la.hc_attn_up_codes,
                la.hc_attn_up_scales,
                self.wptr(self.wo.mixed),
                self.wptr(self.wo.inj),
            );

            // Quantize `mixed[b][N_EMBD]` -> `xq` (Q8_1) for GDN or QSA projections.
            try self.encodeQuantQ81(ce, self.wptr(self.wo.mixed), self.wptr(self.wo.xq), b_i32 * @as(i32, N_EMBD));

            // (B) Sequence Mixer: segmented in-place GDN (`gdn_window`) or segmented QSA
            if (!la.is_qsa) {
                const gi = la.gdn_idx;
                const qkv_p = self.wptr(self.wo.qkv_L + gi * self.max_work_rows * GDN_C * 4);
                const h_p = self.wptr(self.wo.gdn_h_L + gi * self.max_work_rows * GDN_C * 4);
                const gate_p = self.wptr(self.wo.gdn_gate_L + gi * self.max_work_rows * GDN_HV * 4);
                const beta_p = self.wptr(self.wo.gdn_beta_L + gi * self.max_work_rows * GDN_HV * 4);
                const gab_p = self.wptr(self.wo.gdn_gab);
                const z_p = self.wptr(self.wo.z);
                const y_p = self.wptr(self.wo.gdn_y);
                const xq_p = self.wptr(self.wo.xq);
                const state_off: u64 = @as(u64, gi) * GDN_STATE_FLOATS;
                const zero_u64: u64 = 0;

                const ra: DecRecArgs = .{
                    .state = 0, // resolved per-slot from `seg_rows[s].gdn + state_off`
                    .qkv = qkv_p,
                    .conv_w = la.ssm_conv1d,
                    .x = self.wptr(self.wo.mixed),
                    .w_alpha = la.ssm_alpha,
                    .w_beta = la.ssm_beta,
                    .dt = la.ssm_dt_bias,
                    .ssm_a = la.ssm_a,
                    .z = z_p,
                    .gamma = la.ssm_norm,
                    .h = h_p,
                    .gate = gate_p,
                    .beta = beta_p,
                    .o = y_p,
                    .yq = xq_p,
                    .C = GDN_C,
                    .n_embd = N_EMBD,
                    .h_k = GDN_HK,
                    .h_v = GDN_HV,
                    .eps = RMS_EPS,
                    .single_in_place = if (spec_verify) 0 else 1,
                    .early_trigger = 1,
                    .gate_act = 0,
                };

                // 1. GDN alpha/beta gates for all `b` rows (`gates_kernel<8>`)
                try ce.bind(gdn_gates_pipe);
                try ce.setVal(&ra, 0);
                try ce.setVal(&b_i32, 1);
                try ce.setVal(&gab_p, 2);
                try ce.launch(.{ GDN_HV, @intCast((b + 3) / 4), 1 }, .{ 128, 1, 1 });

                // 2. Paired QKV (8192) + Gate Z (4096) projection (`dense_sk_4`)
                try self.encodeDenseSkPairBatch(ce, b, 4, la.attn_qkv, qkv_p, GDN_C, la.attn_gate, z_p, GDN_ZV, xq_p);

                // 3. Segmented conv1d + Q/K L2 norm (`seg_conv_kernel<2>`)
                try ce.bind(gdn_seg_conv_pipe);
                try ce.setVal(&ra, 0);
                try ce.setVal(&seg_rows_p, 1);
                try ce.setVal(&state_off, 2);
                try ce.setVal(&zero_u64, 3);
                try ce.setVal(&zero_u64, 4);
                try ce.setVal(&zero_u64, 5);
                try ce.setVal(&gab_p, 6);
                try ce.setVal(&b_i32, 7);
                try ce.launch(.{ GDN_HK + GDN_HV, b_u32, 1 }, .{ 128, 1, 1 });

                // 4. Segmented in-place recurrent step (`rec_split_seg_kernel<2>`, updates each slot's 2 MiB state in place!)
                try ce.bind(gdn_rec_split_seg_pipe);
                try ce.setVal(&ra, 0);
                try ce.setVal(&seg_rows_p, 1);
                try ce.setVal(&state_off, 2);
                try ce.setVal(&zero_u64, 3);
                try ce.setVal(&zero_u64, 4);
                try ce.setVal(&zero_u64, 5);
                try ce.setVal(&gab_p, 6);
                try ce.setVal(&b_i32, 7);
                try ce.launch(.{ GDN_HV * 4, b_u32, 1 }, .{ 128, 1, 1 });

                // 5. Gated RMS norm + Q8_1 quantize (`rec_norm_kernel`) -> `xq`
                try ce.bind(gdn_rec_norm_pipe);
                try ce.setVal(&ra, 0);
                try ce.setVal(&b_i32, 1);
                try ce.launch(.{ @intCast((b * GDN_HV + 3) / 4), 1, 1 }, .{ 128, 1, 1 });

                // 6. Output projection (`dense_sk_8`, 4096 -> 2048 -> `bo`)
                try self.encodeDenseSkBatch(ce, b, 8, la.ssm_out, self.wptr(self.wo.bo), N_EMBD, xq_p);
            } else {
                try self.encodeQsaBatchSeg(ce, la, d_qsa_slots_base, rope, b, spec_verify, g, lanes);
            }

            // (C) FFN Hyper-Connection Read
            try self.encodeHcRead(
                ce,
                b,
                .block,
                .{
                    .R = self.wptr(self.wo.R),
                    .R_out = self.wptr(self.wo.R),
                    .bo = self.wptr(self.wo.bo),
                    .inj_prev = self.wptr(self.wo.inj),
                    .w_norm = la.hc_ffn_norm,
                    .epsilon = RMS_EPS,
                    .columns = b_i32,
                },
                la.hc_ffn_down_codes,
                la.hc_ffn_down_scales,
                la.hc_ffn_inject,
                la.hc_ffn_up_codes,
                la.hc_ffn_up_scales,
                self.wptr(self.wo.mixed),
                self.wptr(self.wo.inj2),
            );

            // (D+E+F+G) Multi-stream MoE + Shared Expert Lane 1 overlap
            const sh_fork_cmd: u32 = @intCast(g.cmdCount());

            // (D) Router + Shared Expert Gate Scalar (`grid.y = ceil(b / 8)` for `b > 4`)
            {
                const x_p = self.wptr(self.wo.mixed);
                const ldx: i64 = N_EMBD;
                const y0 = self.wptr(self.wo.router_logits);
                const ldy0: i64 = N_EXPERT;
                const n0: i32 = N_EXPERT;
                const y1 = self.wptr(self.wo.sh_g);
                const ldy1: i64 = 1;
                const n1: i32 = 1;
                const n_in: i32 = N_EMBD;
                const pair_pipe = if (b == 1) self.kernels.bf16_mmvf_pair_1_2 else if (b <= 4) self.kernels.bf16_mmvf_pair_4_2 else self.kernels.bf16_mmvf_pair_8_2;
                const gy: u32 = if (b <= 4) 1 else @intCast((b + 7) / 8);
                try ce.bind(pair_pipe);
                try ce.setVal(&x_p, 0);
                try ce.setVal(&ldx, 1);
                try ce.setVal(&la.router, 2);
                try ce.setVal(&y0, 3);
                try ce.setVal(&ldy0, 4);
                try ce.setVal(&n0, 5);
                try ce.setVal(&la.shexp_gate_inp, 6);
                try ce.setVal(&y1, 7);
                try ce.setVal(&ldy1, 8);
                try ce.setVal(&n1, 9);
                try ce.setVal(&n_in, 10);
                try ce.setVal(&b_i32, 11);
                try ce.launch(.{ 129, gy, 1 }, .{ 256, 1, 1 });
            }
            const rg_done_cmd: u32 = @intCast(g.cmdCount() - 1);

            // (E) Route top-8 + Build Resident NVFP4 Plan (`capx = MAX_BATCH_B * K_USED = 128`)
            {
                const logits_p = self.wptr(self.wo.router_logits);
                const ids_p = self.wptr(self.wo.router_ids);
                const w_p = self.wptr(self.wo.router_w);
                const rpa: ResidentPlanArgs = .{
                    .res = d_res_base + @as(u64, l * N_EXPERT) * @sizeOf(i32),
                    .n_expert = N_EXPERT,
                    .cache_base = exp_base,
                    .slot_off = slot_off_addr,
                    .blob = @intCast(self.expert_layout.bytes),
                    .plan = self.wptr(self.wo.plan),
                    .capx = @intCast(self.max_work_rows * K_USED),
                    .plan_err = plan_err_addr,
                    .tally = 0,
                };
                if (b == 1) {
                    try ce.bind(self.kernels.route_plan1);
                    try ce.setVal(&logits_p, 0);
                    try ce.setVal(&ids_p, 1);
                    try ce.setVal(&w_p, 2);
                    try ce.setVal(&rpa, 3);
                    try ce.launch(.{ 1, 1, 1 }, .{ 32, 1, 1 });
                } else if (b * K_USED <= 32) {
                    try ce.bind(self.kernels.route_plan_few);
                    try ce.setVal(&logits_p, 0);
                    try ce.setVal(&ids_p, 1);
                    try ce.setVal(&w_p, 2);
                    try ce.setVal(&b_i32, 3);
                    try ce.setVal(&rpa, 4);
                    try ce.launch(.{ 1, 1, 1 }, .{ 32, b_u32, 1 });
                } else {
                    try ce.bind(self.kernels.route_plan);
                    try ce.setVal(&logits_p, 0);
                    try ce.setVal(&ids_p, 1);
                    try ce.setVal(&w_p, 2);
                    try ce.setVal(&b_i32, 3);
                    try ce.setVal(&rpa, 4);
                    try ce.launch(.{ 1, 1, 1 }, .{ 32, 32, 1 });
                }
            }

            // (F) Shared Expert on Lane 1 (`q8p_chain` uses `grid.x = ceil(b / 8)` for `b > 1`)
            const sh_start_cmd: u32 = @intCast(g.cmdCount());
            try self.encodeQuantQ81(ce, self.wptr(self.wo.mixed), self.wptr(self.wo.sh_xq), b_i32 * @as(i32, N_EMBD));
            if (b == 1) {
                const m_gu: I8Mats = .{
                    .w = .{ la.shexp_gate_w, la.shexp_up_w, la.shexp_up_w },
                    .s = .{ la.shexp_gate_s, la.shexp_up_s, la.shexp_up_s },
                    .y = .{ self.wptr(self.wo.sh_gate), self.wptr(self.wo.sh_up), self.wptr(self.wo.sh_up) },
                    .n_out = .{ FF_SHARED, FF_SHARED, FF_SHARED },
                    .end = .{ 128, 256, 256 },
                };
                const x_p = self.wptr(self.wo.sh_xq);
                const n_in: i32 = N_EMBD;
                const null_p: u64 = 0;
                try ce.bind(self.kernels.i8row_gemv_nosw);
                try ce.setVal(&m_gu, 0);
                try ce.setVal(&x_p, 1);
                try ce.setVal(&n_in, 2);
                try ce.setVal(&null_p, 3);
                try ce.setVal(&null_p, 4);
                try ce.launch(.{ 256, 1, 1 }, .{ 128, 1, 1 });

                const m_dn: I8Mats = .{
                    .w = .{ la.shexp_down_w, la.shexp_down_w, la.shexp_down_w },
                    .s = .{ la.shexp_down_s, la.shexp_down_s, la.shexp_down_s },
                    .y = .{ self.wptr(self.wo.shared_out), self.wptr(self.wo.shared_out), self.wptr(self.wo.shared_out) },
                    .n_out = .{ N_EMBD, N_EMBD, N_EMBD },
                    .end = .{ 512, 512, 512 },
                };
                const n_in_dn: i32 = FF_SHARED;
                const g_p = self.wptr(self.wo.sh_gate);
                const u_p = self.wptr(self.wo.sh_up);
                try ce.bind(self.kernels.i8row_gemv_sw);
                try ce.setVal(&m_dn, 0);
                try ce.setVal(&null_p, 1);
                try ce.setVal(&n_in_dn, 2);
                try ce.setVal(&g_p, 3);
                try ce.setVal(&u_p, 4);
                try ce.setShared((FF_SHARED / 32) * Q8_1_BLOCK_BYTES);
                try ce.launch(.{ 512, 1, 1 }, .{ 128, 1, 1 });
            } else {
                const col_tiles: u32 = @intCast((b + 7) / 8);
                const x_p = self.wptr(self.wo.sh_xq);
                const g_p = self.wptr(self.wo.sh_gate);
                const u_p = self.wptr(self.wo.sh_up);
                const sh_out_p = self.wptr(self.wo.shared_out);
                const softcap: f32 = 0.0;
                const ws_gu: Q8PlanesSegs = .{ .w = .{
                    .{ .codes = la.shexp_gate_w, .scales = 0, .row_scales = la.shexp_gate_s },
                    .{ .codes = la.shexp_up_w, .scales = 0, .row_scales = la.shexp_up_s },
                    .{ .codes = la.shexp_up_w, .scales = 0, .row_scales = la.shexp_up_s },
                } };
                const sa_gu: SegArgs = .{
                    .end = .{ 16, 32, 32 },
                    .row0 = .{ 0, 0, 0 },
                    .n_out = .{ FF_SHARED, FF_SHARED, FF_SHARED },
                    .x = .{ x_p, x_p, x_p },
                    .y = .{ g_p, u_p, u_p },
                };
                const n_in_gu: i32 = N_EMBD;
                try ce.bind(self.kernels.q8p_chain);
                try ce.setVal(&ws_gu, 0);
                try ce.setVal(&sa_gu, 1);
                try ce.setVal(&n_in_gu, 2);
                try ce.setVal(&b_i32, 3);
                try ce.setVal(&softcap, 4);
                try ce.setShared(48768);
                try ce.launch(.{ col_tiles, 32, 1 }, .{ 64, 1, 1 });

                const n_tot_sw: i32 = b_i32 * @as(i32, FF_SHARED);
                try ce.bind(self.kernels.swiglu_quantize_q8_1);
                try ce.setVal(&g_p, 0);
                try ce.setVal(&u_p, 1);
                try ce.setVal(&x_p, 2);
                try ce.setVal(&n_tot_sw, 3);
                try ce.launch(.{ @intCast(@divTrunc(n_tot_sw + 255, 256)), 1, 1 }, .{ 256, 1, 1 });

                const ws_dn: Q8PlanesSegs = .{ .w = .{
                    .{ .codes = la.shexp_down_w, .scales = 0, .row_scales = la.shexp_down_s },
                    .{ .codes = la.shexp_down_w, .scales = 0, .row_scales = la.shexp_down_s },
                    .{ .codes = la.shexp_down_w, .scales = 0, .row_scales = la.shexp_down_s },
                } };
                const sa_dn: SegArgs = .{
                    .end = .{ 64, 64, 64 },
                    .row0 = .{ 0, 0, 0 },
                    .n_out = .{ N_EMBD, N_EMBD, N_EMBD },
                    .x = .{ x_p, x_p, x_p },
                    .y = .{ sh_out_p, sh_out_p, sh_out_p },
                };
                const n_in_dn: i32 = FF_SHARED;
                try ce.bind(self.kernels.q8p_chain);
                try ce.setVal(&ws_dn, 0);
                try ce.setVal(&sa_dn, 1);
                try ce.setVal(&n_in_dn, 2);
                try ce.setVal(&b_i32, 3);
                try ce.setVal(&softcap, 4);
                try ce.setShared(48768);
                try ce.launch(.{ col_tiles, 64, 1 }, .{ 64, 1, 1 });
            }
            const sh_sigmoid_cmd: u32 = @intCast(g.cmdCount());
            {
                const sh_out_p = self.wptr(self.wo.shared_out);
                const sh_g_p = self.wptr(self.wo.sh_g);
                try qwen4_cuda.dispatch.encodeSigmoidScaleRows(
                    enc,
                    self.work_buf.raw,
                    self.work_buf.len,
                    self.kernels.kgdag.sigmoid_scale_rows,
                    sh_g_p,
                    sh_out_p,
                    N_EMBD,
                    b_u32,
                );
            }
            const sh_end_cmd: u32 = @intCast(g.cmdCount());

            // (G) Routed NVFP4 Experts (`gate_up_tma` + `down_tma`) on Lane 0
            {
                const capx: usize = self.max_work_rows * K_USED;
                const pl = self.wptr(self.wo.plan);
                const p_counts = pl;
                const p_start = pl + 4 * 4;
                const p_dst = p_start + (capx + 1) * 4;
                const p_tok = p_dst + capx * 4;
                const ptr_i32_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~@as(usize, 1);
                const p_ptr = pl + ptr_i32_off * 4;
                const xp: XtPlan = .{
                    .ptr = p_ptr,
                    .start = p_start,
                    .n_groups = p_counts,
                    .dst = p_dst,
                    .tok = p_tok,
                };
                const mixed_p = self.wptr(self.wo.mixed);
                const xh16_p = self.wptr(self.wo.xh16);
                const hit_p = self.wptr(self.wo.hit_scratch);
                const parts_p = self.wptr(self.wo.parts);

                if (b == 1) {
                    try ce.bind(self.kernels.gate_up_tma_small);
                    try ce.setVal(&xp, 0);
                    try ce.setVal(&self.expert_layout, 1);
                    try ce.setVal(&mixed_p, 2);
                    try ce.setVal(&hit_p, 3);
                    try ce.setShared(80000);
                    try ce.launch(.{ @min(self.sm_count, 144), 1, 1 }, .{ 256, 1, 1 });
                } else {
                    const words: i32 = b_i32 * @as(i32, N_EMBD / 2);
                    try ce.bind(self.kernels.moe_rows_f16);
                    try ce.setVal(&mixed_p, 0);
                    try ce.setVal(&words, 1);
                    try ce.setVal(&xh16_p, 2);
                    try ce.launch(.{ @intCast(@divTrunc(words + 255, 256)), 1, 1 }, .{ 256, 1, 1 });

                    try ce.bind(self.kernels.gate_up_tma_bulk);
                    try ce.setVal(&xp, 0);
                    try ce.setVal(&self.expert_layout, 1);
                    try ce.setVal(&xh16_p, 2);
                    try ce.setVal(&hit_p, 3);
                    try ce.setShared(69792);
                    try ce.launch(.{ self.sm_count, 1, 1 }, .{ 96, 1, 1 });
                }

                if (b <= 2) {
                    try ce.bind(self.kernels.down_tma_64);
                    try ce.setVal(&xp, 0);
                    try ce.setVal(&self.expert_layout, 1);
                    try ce.setVal(&hit_p, 2);
                    try ce.setVal(&parts_p, 3);
                    try ce.setShared(53568);
                    try ce.launch(.{ self.sm_count, 1, 1 }, .{ 160, 1, 1 });
                } else {
                    try ce.bind(self.kernels.down_tma_128);
                    try ce.setVal(&xp, 0);
                    try ce.setVal(&self.expert_layout, 1);
                    try ce.setVal(&hit_p, 2);
                    try ce.setVal(&parts_p, 3);
                    try ce.setShared(90432);
                    try ce.launch(.{ self.sm_count, 1, 1 }, .{ 288, 1, 1 });
                }
            }

            // Join Shared Expert (Lane 1) onto main stream before `moe_combine` (or next layer's HC read).
            try lanes.append(self.gpa, .{
                .fork_before_cmd = sh_fork_cmd,
                .start_cmd = sh_start_cmd,
                .end_cmd = sh_end_cmd,
                .join_before_cmd = @intCast(g.cmdCount()),
                .lane = 1,
                .extra_wait_after_cmd = rg_done_cmd,
                .extra_wait_before_cmd = sh_sigmoid_cmd,
                .disable_pdl = true,
            });

            if (!defer_combine or l == 0 or l == N_LAYERS - 1) {
                const parts_p = self.wptr(self.wo.parts);
                const rw_p = self.wptr(self.wo.router_w);
                const sh_p = self.wptr(self.wo.shared_out);
                const bo_p = self.wptr(self.wo.bo);
                try qwen4_cuda.dispatch.encodeMoeCombine(
                    enc,
                    self.work_buf.raw,
                    self.work_buf.len,
                    self.kernels.kgdag.moe_combine,
                    parts_p,
                    rw_p,
                    sh_p,
                    bo_p,
                    N_EMBD,
                    K_USED,
                    b_u32,
                );
            }
        }

        // --- Commit 3-step GDN conv history for all 30 layers across all `b` active slots ---
        // (In-place 1-token batch only; speculative verify defers full GDN commit to `commitVerifyBatchSeg`.)
        if (!spec_verify) {
            const gs: GdnCommitSeg = .{
                .rows = seg_rows_p,
                .state_off = 0,
                .state_stride = GDN_STATE_FLOATS,
                .h_stride = self.max_work_rows * GDN_C,
                .gb_stride = self.max_work_rows * GDN_HV,
                .h = self.wptr(self.wo.gdn_h_L),
                .qkv = self.wptr(self.wo.qkv_L),
                .gate = self.wptr(self.wo.gdn_gate_L),
                .beta = self.wptr(self.wo.gdn_beta_L),
                .C = GDN_C,
                .h_k = GDN_HK,
                .h_v = GDN_HV,
                .n_layers = N_GDN_LAYERS,
                .n_rows = b_i32,
                .single_in_place = 1,
            };
            const conv_blocks: i32 = (GDN_C + 127) / 128;
            try ce.bind(self.kernels.gdn_commit_layers_seg);
            try ce.setVal(&gs, 0);
            try ce.setVal(&conv_blocks, 1);
            try ce.launch(.{ @min(self.sm_count, 128), 1, 1 }, .{ 32, 4, 1 });
        }

        // --- Final Output HC Read + W8A8 Quantize + I8P Head (1 or 2 chunks of <=8) + Greedy ---
        try self.encodeHcRead(
            ce,
            b,
            .block,
            .{
                .R = self.wptr(self.wo.R),
                .R_out = self.wptr(self.wo.R),
                .bo = self.wptr(self.wo.bo),
                .inj_prev = self.wptr(self.wo.inj2),
                .w_norm = self.head_addrs.hc_norm,
                .epsilon = RMS_EPS,
                .columns = b_i32,
            },
            self.head_addrs.hc_down_codes,
            self.head_addrs.hc_down_scales,
            0,
            self.head_addrs.hc_up_codes,
            self.head_addrs.hc_up_scales,
            self.wptr(self.wo.head_mixed),
            0,
        );
        {
            const hm_p = self.wptr(self.wo.head_mixed);
            const wx_p = self.wptr(self.wo.head_w8_x);
            const ws_p = self.wptr(self.wo.head_w8_s);
            const n_in: i32 = N_EMBD;
            try ce.bind(self.kernels.w8a8_quantize);
            try ce.setVal(&hm_p, 0);
            try ce.setVal(&wx_p, 1);
            try ce.setVal(&ws_p, 2);
            try ce.setVal(&n_in, 3);
            try ce.setVal(&b_i32, 4);
            try ce.launch(.{ b_u32, 1, 1 }, .{ 256, 1, 1 });

            const logits_base = self.wptr(self.wo.head_logits);
            const vscratch_base = self.wptr(self.wo.head_vscratch);
            const screen_k_p = self.wptr(self.wo.screen_k);
            const n_rows: i32 = N_VOCAB;
            const ld: i32 = N_VOCAB;
            const null_p: u64 = 0;
            const k_list_cap: u32 = 1024; // i8p_head.cu: kListCap = 1024 (__shared__ uint32_t list[1024])
            const n_vocab_u32: u32 = @intCast(N_VOCAB);
            var rows_grid: u32 = self.sm_count * 4;
            if (@as(u64, rows_grid) * k_list_cap < n_vocab_u32) rows_grid = (n_vocab_u32 + k_list_cap - 1) / k_list_cap;
            const per_block_u32: u32 = (n_vocab_u32 + rows_grid - 1) / rows_grid;
            const per_block: i32 = @intCast(per_block_u32);
            rows_grid = (n_vocab_u32 + per_block_u32 - 1) / per_block_u32;

            // Process rows in sequential chunks of `<= MAX_VERIFY_T` (8) reusing `vscratch_base`.
            var off_rows: usize = 0;
            while (off_rows < b) {
                const nc: usize = @min(MAX_VERIFY_T, b - off_rows);
                const wx_c = wx_p + @as(u64, off_rows * N_EMBD);
                const ws_c = ws_p + @as(u64, off_rows * 4);
                const lg_c = logits_base + @as(u64, off_rows * N_VOCAB * 4);
                const vs_c = vscratch_base;
                try ce.bind(self.kernels.i8p_screen[nc - 1]);
                try ce.setVal(&self.head_addrs.head_codes, 0);
                try ce.setVal(&self.head_addrs.head_scales, 1);
                try ce.setVal(&wx_c, 2);
                try ce.setVal(&ws_c, 3);
                try ce.setVal(&lg_c, 4);
                try ce.setVal(&n_rows, 5);
                try ce.setVal(&ld, 6);
                try ce.setVal(&screen_k_p, 7);
                try ce.setVal(&vs_c, 8);
                try ce.launch(.{ self.sm_count * 3, 1, 1 }, .{ 256, 1, 1 });

                try ce.bind(self.kernels.i8p_rows[nc - 1]);
                try ce.setVal(&self.head_addrs.head_codes, 0);
                try ce.setVal(&self.head_addrs.head_scales, 1);
                try ce.setVal(&wx_c, 2);
                try ce.setVal(&ws_c, 3);
                try ce.setVal(&lg_c, 4);
                try ce.setVal(&n_rows, 5);
                try ce.setVal(&ld, 6);
                try ce.setVal(&null_p, 7);
                try ce.setVal(&per_block, 8);
                try ce.setVal(&screen_k_p, 9);
                try ce.setVal(&vs_c, 10);
                try ce.launch(.{ rows_grid, 1, 1 }, .{ 256, 1, 1 });

                off_rows += nc;
            }

            // Greedy cluster argmax (8-CTA cluster per active slot) writing directly to pinned host memory.
            const out_tok_p = self.hptr(self.hio_out_tok);
            try ce.bind(self.kernels.sampler_greedy_cluster);
            try ce.setVal(&logits_base, 0);
            try ce.setVal(&n_rows, 1);
            try ce.setVal(&out_tok_p, 2);
            try ce.launch(.{ 8, b_u32, 1 }, .{ 1024, 1, 1 });
        }
    }
};

test "cuda_executor: PLE n-gram hash and IQ4_NL dequant match Basalt" {
    // Smoke test PLE hash determinism & IQ4_NL split-halves layout.
    const ple: basalt_pack.PleConsts = .{
        .mult = .{ 23703573157769, 20109073645365, 8052911324071 },
        .vocab = .{ 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 },
        .offset = .{ 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747 },
        .eos = 248044,
        .present = true,
    };
    const r0 = computePleRows(814, .{ -1, -1 }, ple);
    try std.testing.expect(r0[0] < 10000019);
    try std.testing.expect(r0[15] >= 150002747);

    var blk: [PLE_ROW_BYTES]u8 = @splat(0);
    // f16 1.0 = 0x3c00, qs[0] = 0x80 -> low nibble 0 (-127), high nibble 8 (+1)
    blk[0] = 0x00;
    blk[1] = 0x3c;
    blk[2] = 0x80;
    var out: [PLE_HEAD_DIM]f32 = undefined;
    dequantIq4NlRow(&blk, &out);
    try std.testing.expectEqual(@as(f32, -127.0), out[0]);
    try std.testing.expectEqual(@as(f32, 1.0), out[16]);
}

test "cuda_executor: SamplerParams matches Basalt ABI and sampledK bounds" {
    try std.testing.expectEqual(@as(usize, 216), @sizeOf(SamplerParams));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(SamplerParams));
    try std.testing.expectEqual(@as(usize, 104), @offsetOf(SamplerParams, "seed"));
    try std.testing.expectEqual(@as(usize, 144), @offsetOf(SamplerParams, "greedy"));
    try std.testing.expectEqual(@as(usize, 152), @offsetOf(SamplerParams, "logit_bias"));
    try std.testing.expectEqual(@as(usize, 212), @offsetOf(SamplerParams, "n_drawn"));
    try std.testing.expectEqual(@as(i32, 20), sampledK(20));
    try std.testing.expectEqual(@as(i32, @intCast(N_VOCAB)), sampledK(0));
    try std.testing.expectEqual(@as(i32, @intCast(N_VOCAB)), sampledK(-1));
}

test "cuda_executor (#352 N3): WorkOffsets.compute fits within routes/cuda/plan decode_scratch_vram_bytes across 16K..1M and B=1..16" {
    const cfg = @import("config.zig").Config{
        .model_type = "qwen4_moe",
        .pack_format = .cuda,
        .vocab_size = cuda_plan.SUPPORTED_VOCAB_SIZE,
        .hidden_size = cuda_plan.SUPPORTED_HIDDEN_SIZE,
        .num_hidden_layers = cuda_plan.SUPPORTED_NUM_LAYERS,
        .num_attention_heads = cuda_plan.SUPPORTED_Q_HEADS,
        .num_key_value_heads = cuda_plan.SUPPORTED_KV_HEADS,
        .head_dim = cuda_plan.SUPPORTED_HEAD_DIM,
        .full_attention_interval = 4,
        .has_ple = true,
        .num_experts = cuda_plan.SUPPORTED_MOE_EXPERTS,
        .num_experts_per_tok = cuda_plan.SUPPORTED_MOE_TOPK,
        .moe_intermediate_size = cuda_plan.SUPPORTED_MOE_INTER,
        .shared_expert_intermediate_size = cuda_plan.SUPPORTED_SHARED_INTER,
    };
    const contexts = [_]u32{ 16384, 32768, 131072, 262144, 524288, 1048576 };
    const concs = [_]u32{ 1, 4, 8, 16 };
    for (contexts) |ctx| {
        const max_blocks: usize = @as(usize, ctx) / QSA_IDX_BLOCK + 2;
        for (concs) |conc| {
            const max_rows = cuda_plan.maxWorkRowsForSlots(conc);
            const wo = CudaExecutor.WorkOffsets.compute(max_blocks, max_rows);
            const bd = cuda_plan.computeCudaMemoryBreakdownWithOptions(cfg, ctx, conc, true, 2048, 32768);
            try std.testing.expect(wo.total <= bd.decode_scratch_vram_bytes);
        }
    }
}

/// Test-only helper shared by `cuda_executor.zig`, `cuda_prefill.zig`, and `cuda_mtp.zig`:
/// writes stub `.cubin` files for all 37 pinned units plus a matching `cubin.manifest` in `tmp`
/// and returns `{ dir_path, manifest_text }` (caller frees both).
pub const TestCubinFixture = struct {
    dir_path: [:0]u8,
    manifest_text: []u8,

    /// Minimal valid 128-byte ELF64 little-endian EM_CUDA (190) header + 1 SHT_NULL section header
    /// accepted by both `cuda.checkCubin` and `elf64.Elf64.parse`.
    pub const VALID_STUB_CUBIN: [128]u8 = blk: {
        var hdr: [128]u8 = @splat(0);
        hdr[0] = 0x7f;
        hdr[1] = 'E';
        hdr[2] = 'L';
        hdr[3] = 'F';
        hdr[4] = 2; // ELFCLASS64
        hdr[5] = 1; // ELFDATA2LSB
        hdr[6] = 1; // EV_CURRENT
        hdr[16] = 2; // ET_EXEC
        hdr[18] = 190; // EM_CUDA (0xBE)
        hdr[20] = 1; // EV_CURRENT
        hdr[40] = 64; // e_shoff = 64 (u64 LE)
        hdr[52] = 64; // e_ehsize = 64 (u16 LE)
        hdr[58] = 64; // e_shentsize = 64 (u16 LE)
        hdr[60] = 1; // e_shnum = 1 (u16 LE)
        break :blk hdr;
    };

    pub fn init(gpa: Allocator, tmp: *std.testing.TmpDir) !TestCubinFixture {
        const io = std.Io.Threaded.global_single_threaded.io();
        const stub = &VALID_STUB_CUBIN;
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(stub, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);

        var m_buf: std.ArrayListUnmanaged(u8) = .empty;
        errdefer m_buf.deinit(gpa);
        try m_buf.appendSlice(gpa, basalt_cubin.MANIFEST_HEADER ++ "\nbasalt_commit " ++ basalt_cubin.EXPECTED_BASALT_COMMIT ++ "\narch sm_120a\n");
        for (basalt_cubin.REF_DIGESTS_SM120A) |ref| {
            try tmp.dir.writeFile(io, .{ .sub_path = ref.name, .data = stub });
            try m_buf.appendSlice(gpa, &hex);
            try m_buf.appendSlice(gpa, "  ");
            try m_buf.appendSlice(gpa, ref.name);
            try m_buf.appendSlice(gpa, "\n");
        }
        try tmp.dir.writeFile(io, .{ .sub_path = basalt_cubin.MANIFEST_FILENAME, .data = m_buf.items });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        errdefer gpa.free(dir_path);
        return .{
            .dir_path = dir_path,
            .manifest_text = try m_buf.toOwnedSlice(gpa),
        };
    }

    pub fn deinit(self: *TestCubinFixture, gpa: Allocator) void {
        gpa.free(self.dir_path);
        gpa.free(self.manifest_text);
    }
};

pub fn initTestCudaFacts(gpa: Allocator) !*qs.DeviceFacts {
    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(gpa);
    try prof.setField(gpa, .page_size, 4096, .host);
    try prof.setField(gpa, .max_buffer_bytes, 64 << 30, .host);
    try prof.setField(gpa, .recommended_working_set_bytes, 64 << 30, .host);
    return qs.device_facts.initForTestWithHostMemory(&prof, 64 << 30);
}

pub fn buildTinyValidatedPack() basalt_pack.ValidatedQwen4Pack {
    const r: basalt_pack.Range = .{ .offset = 0, .bytes = 4096 };
    const st: basalt_pack.ValidatedScaledTensor = .{ .data = r, .scales = r };
    const hc: basalt_pack.ValidatedHcBlock = .{ .norm = r, .down = st, .up = st, .inject = r };
    var layers: [N_LAYERS]basalt_pack.ValidatedLayer = undefined;
    for (0..N_LAYERS) |l| {
        const is_qsa = (l % 4 == 3);
        layers[l] = .{
            .is_qsa = is_qsa,
            .hc_attn = hc,
            .hc_ffn = hc,
            .attn = if (is_qsa) .{ .qsa = .{
                .attn_q = st,
                .attn_k = st,
                .attn_v = st,
                .attn_output = st,
                .attn_q_norm = r,
                .attn_k_norm = r,
                .idx_q_proj = r,
                .idx_k_proj = r,
                .idx_q_i8 = st,
                .idx_k_i8 = st,
                .idx_q_norm = r,
                .idx_k_norm = r,
            } } else .{ .gdn = .{
                .attn_qkv = st,
                .attn_gate = st,
                .ssm_out = st,
                .ssm_conv1d = r,
                .ssm_alpha = r,
                .ssm_beta = r,
                .ssm_dt_bias = r,
                .ssm_a = r,
                .ssm_norm = r,
            } },
            .router = r,
            .shexp_gate_inp = r,
            .shexp_gate = st,
            .shexp_up = st,
            .shexp_down = st,
        };
    }
    return .{
        .sec_dense = r,
        .sec_dense_i8 = r,
        .sec_hc_fp8 = r,
        .sec_head_i8 = r,
        .sec_experts = r,
        .sec_gguf = r,
        .expert_blob_bytes = basalt_pack.QWEN4_EXPERT_BLOB_BYTES,
        .token_embd = .{ .form = .q8_0, .cols = N_EMBD, .rows = 1, .data = r, .scales = null },
        .ple_table = .{ .form = .iq4_nl, .cols = PLE_HEAD_DIM, .rows = 1, .data = r, .scales = null },
        .ple = .{
            .mult = .{ 3, 5, 7 },
            .vocab = @splat(16),
            .offset = @splat(0),
            .eos = 248044,
            .present = true,
        },
        .output_head = st,
        .output_hc = .{ .norm = r, .down = st, .up = st },
        .ple_key = r,
        .ple_value = r,
        .ple_norm_key = r,
        .ple_norm_query = r,
        .ple_norm_conv = r,
        .ple_conv1d = r,
        .layers = layers,
        .mtp = null,
    };
}

pub fn buildTinyValidatedPackWithMtp() basalt_pack.ValidatedQwen4Pack {
    var pack = buildTinyValidatedPack();
    const r: basalt_pack.Range = .{ .offset = 0, .bytes = 4096 };
    // Size dense/i8/hc_fp8 sections so `cuda.encodeTensorMap2DEx` bounds checks pass during
    // fake-driver prefill & verify steps (the test file is sparse so 0 disk blocks are used).
    pack.sec_dense = .{ .offset = 0, .bytes = 32 << 20 };
    pack.sec_dense_i8 = .{ .offset = 0, .bytes = 32 << 20 };
    pack.sec_hc_fp8 = .{ .offset = 0, .bytes = 4 << 20 };
    const r_exp: basalt_pack.Range = .{ .offset = 4096, .bytes = N_EXPERT * basalt_pack.QWEN4_MTP_Q2_BLOB_BYTES };
    const st: basalt_pack.ValidatedScaledTensor = .{ .data = r, .scales = r };
    const hc: basalt_pack.ValidatedHcBlock = .{ .norm = r, .down = st, .up = st, .inject = r };
    pack.mtp = .{
        .dense = r,
        .experts = r_exp,
        .draft_vocab = null,
        .fc_embedding = r,
        .fc_hidden = r,
        .pre_fc_norm_embedding = r,
        .pre_fc_norm_hidden = r,
        .attn_hc = hc,
        .mlp_hc = hc,
        .mixer_hc = .{ .norm = r, .down = st, .up = st },
        .q_proj = r,
        .k_proj = r,
        .v_proj = r,
        .o_proj = r,
        .q_norm = r,
        .k_norm = r,
        .router = r,
        .shexp_gate = r,
        .shexp_up = r,
        .shexp_down = r,
        .shexp_gate_inp = r,
    };
    return pack;
}

test "cuda_executor (#456): Kernels.loadFromBytes propagates InvalidCubin instead of falling back to raw sym" {
    const gpa = std.testing.allocator;
    cuda.test_driver.install();
    defer cuda.test_driver.uninstall();
    cuda.test_driver.setDeviceProps(12, 0, 170, 64 << 30, 64 << 30);

    const facts = try initTestCudaFacts(gpa);
    defer qs.device_facts.deinitForTest(facts);
    var dev = try qs.Device.initForTest(&cuda.vtable, facts);
    defer {
        dev.deinit();
        cuda.test_driver.expectAllFreed() catch unreachable;
    }

    const garbage = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7 };
    try std.testing.expectError(error.InvalidCubin, Kernels.loadFromBytes(dev, &garbage, "q4_sym", .{}));
}

test "cuda_executor (#456): KgdagPipelines.initFromCubinBytes driver-call failure sweep leaves zero leaks" {
    const gpa = std.testing.allocator;
    cuda.test_driver.install();
    defer cuda.test_driver.uninstall();
    cuda.test_driver.setDeviceProps(12, 0, 170, 64 << 30, 64 << 30);

    const facts = try initTestCudaFacts(gpa);
    defer qs.device_facts.deinitForTest(facts);
    var dev = try qs.Device.initForTest(&cuda.vtable, facts);
    defer {
        dev.deinit();
        cuda.test_driver.expectAllFreed() catch unreachable;
    }

    var fail_at: u32 = 0;
    while (true) : (fail_at += 1) {
        const before = cuda.test_driver.liveCounts();
        cuda.test_driver.setFailAtCall(fail_at);
        if (qwen4_cuda.dispatch.KgdagPipelines.initFromCubinBytes(dev, &TestCubinFixture.VALID_STUB_CUBIN)) |kp| {
            var mut_kp = kp;
            cuda.test_driver.setFailAtCall(null);
            mut_kp.deinit();
            try std.testing.expectEqual(before, cuda.test_driver.liveCounts());
            try std.testing.expect(fail_at >= 8);
            break;
        } else |_| {
            cuda.test_driver.setFailAtCall(null);
            try std.testing.expectEqual(before, cuda.test_driver.liveCounts());
        }
        if (fail_at > 64) return error.TestUnexpectedResult;
    }
}

test "cuda_executor (#456): Kernels.init (solo + batch) host-alloc and driver-call failure sweeps leave zero leaks" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var fixture = try TestCubinFixture.init(gpa, &tmp);
    defer fixture.deinit(gpa);

    Kernels.CubinCache.test_override_manifest = fixture.manifest_text;
    defer Kernels.CubinCache.test_override_manifest = null;

    cuda.test_driver.install();
    defer cuda.test_driver.uninstall();
    cuda.test_driver.setDeviceProps(12, 0, 170, 64 << 30, 64 << 30);

    const facts = try initTestCudaFacts(gpa);
    defer qs.device_facts.deinitForTest(facts);
    var dev = try qs.Device.initForTest(&cuda.vtable, facts);
    defer {
        dev.deinit();
        cuda.test_driver.expectAllFreed() catch unreachable;
    }

    for ([_]bool{ false, true }) |load_batch| {
        // 1. Host allocation failure sweep.
        var alloc_fail: usize = 0;
        while (true) : (alloc_fail += 1) {
            const before = cuda.test_driver.liveCounts();
            var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = alloc_fail });
            if (Kernels.init(dev, fa.allocator(), fixture.dir_path, load_batch, null)) |k| {
                var mut_k = k;
                mut_k.deinit();
                try std.testing.expectEqual(before, cuda.test_driver.liveCounts());
                try std.testing.expect(alloc_fail > 20);
                break;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                try std.testing.expectEqual(before, cuda.test_driver.liveCounts());
            }
            if (alloc_fail > 2000) return error.TestUnexpectedResult;
        }

        // 2. CUDA driver-call failure sweep.
        var drv_fail: u32 = 0;
        while (true) : (drv_fail += 1) {
            const before = cuda.test_driver.liveCounts();
            cuda.test_driver.setFailAtCall(drv_fail);
            if (Kernels.init(dev, gpa, fixture.dir_path, load_batch, null)) |k| {
                var mut_k = k;
                cuda.test_driver.setFailAtCall(null);
                mut_k.deinit();
                try std.testing.expectEqual(before, cuda.test_driver.liveCounts());
                try std.testing.expect(drv_fail > 50);
                break;
            } else |_| {
                cuda.test_driver.setFailAtCall(null);
                try std.testing.expectEqual(before, cuda.test_driver.liveCounts());
            }
            if (drv_fail > 2000) return error.TestUnexpectedResult;
        }
    }
}

test "cuda_executor (#456): CudaExecutor.initFromValidatedPack (B=1 + B=2) host-alloc and driver-call failure sweeps leave zero leaks" {
    const gpa = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var fixture = try TestCubinFixture.init(gpa, &tmp);
    defer fixture.deinit(gpa);

    var backing: [8192]u8 = @splat(0);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.basalt", .data = &backing });
    const model_path = try std.fs.path.join(gpa, &.{ fixture.dir_path, "tiny.basalt" });
    defer gpa.free(model_path);

    Kernels.CubinCache.test_override_manifest = fixture.manifest_text;
    defer Kernels.CubinCache.test_override_manifest = null;

    cuda.test_driver.install();
    defer cuda.test_driver.uninstall();
    cuda.test_driver.setDeviceProps(12, 0, 170, 64 << 30, 64 << 30);

    const facts = try initTestCudaFacts(gpa);
    defer qs.device_facts.deinitForTest(facts);
    const pack = buildTinyValidatedPack();

    for ([_]usize{ 1, 2 }) |max_slots| {
        // 1. Host allocation failure sweep over full CudaExecutor init (including Kernels, slots, graphs).
        var alloc_fail: usize = 0;
        while (true) : (alloc_fail += 1) {
            var op_f = try pack_fs.openOperatorFile(gpa, model_path);
            const fd = std.c.dup(op_f.fd());
            op_f.close();
            try std.testing.expect(fd >= 0);
            var owned_fd: ?c_int = fd;
            defer if (owned_fd) |f| {
                _ = std.c.close(f);
            };
            var owned_dev: ?qs.Device = try qs.Device.initForTest(&cuda.vtable, facts);
            defer if (owned_dev) |*d| d.deinit();

            var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = alloc_fail });
            if (CudaExecutor.initFromValidatedPack(fa.allocator(), owned_dev.?, fd, pack, fixture.dir_path, 64, max_slots)) |exec| {
                owned_dev = null;
                owned_fd = null;
                var mut_exec = exec;
                mut_exec.deinit();
                try cuda.test_driver.expectAllFreed();
                try std.testing.expect(alloc_fail > 20);
                break;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                owned_dev.?.deinit();
                owned_dev = null;
                try cuda.test_driver.expectAllFreed();
            }
            if (alloc_fail > 2000) return error.TestUnexpectedResult;
        }

        // 2. CUDA driver-call failure sweep over full CudaExecutor init (including Kernels, buffers, tmaps, graphs).
        var drv_fail: u32 = 0;
        while (true) : (drv_fail += 1) {
            var op_f = try pack_fs.openOperatorFile(gpa, model_path);
            const fd = std.c.dup(op_f.fd());
            op_f.close();
            try std.testing.expect(fd >= 0);
            var owned_fd: ?c_int = fd;
            defer if (owned_fd) |f| {
                _ = std.c.close(f);
            };

            cuda.test_driver.setFailAtCall(drv_fail);
            var owned_dev: ?qs.Device = qs.Device.initForTest(&cuda.vtable, facts) catch {
                cuda.test_driver.setFailAtCall(null);
                try cuda.test_driver.expectAllFreed();
                continue;
            };
            defer if (owned_dev) |*d| d.deinit();

            if (CudaExecutor.initFromValidatedPack(gpa, owned_dev.?, fd, pack, fixture.dir_path, 64, max_slots)) |exec| {
                cuda.test_driver.setFailAtCall(null);
                owned_dev = null;
                owned_fd = null;
                var mut_exec = exec;
                mut_exec.deinit();
                try cuda.test_driver.expectAllFreed();
                try std.testing.expect(drv_fail > 80);
                break;
            } else |err| {
                cuda.test_driver.setFailAtCall(null);
                owned_dev.?.deinit();
                owned_dev = null;
                if (err == error.CommandBufferExecutionFailed) {
                    // Quicksilver intentionally holds kernels/buffers of an unproven command
                    // (`CMD_STATUS_NOT_TERMINAL`) when completion sync fails. Verify all streams/events
                    // still closed cleanly, then reset fake-driver state for the next sweep step.
                    const lc = cuda.test_driver.liveCounts();
                    try std.testing.expectEqual(@as(i32, 0), lc.streams_live);
                    try std.testing.expectEqual(@as(i32, 0), lc.events_live);
                    cuda.test_driver.uninstall();
                    cuda.test_driver.install();
                    cuda.test_driver.setDeviceProps(12, 0, 170, 64 << 30, 64 << 30);
                } else {
                    try cuda.test_driver.expectAllFreed();
                }
            }
            if (drv_fail > 2000) return error.TestUnexpectedResult;
        }
    }
}

test "cuda_executor (#518): 1-bit target lm_head defaults OFF and tampered dflash2.cubin fails closed" {
    const gpa = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    // Pin struct default: target verify 1-bit head is lossless full-head by default.
    inline for (@typeInfo(CudaExecutor).@"struct".fields) |f| {
        if (comptime std.mem.eql(u8, f.name, "use_lmhead_1b")) {
            try std.testing.expectEqual(false, f.defaultValue().?);
        }
    }

    // Tampered dflash2.cubin must surface CubinChecksumMismatch instead of silently returning null.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var fixture = try TestCubinFixture.init(gpa, &tmp);
    defer fixture.deinit(gpa);

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&TestCubinFixture.VALID_STUB_CUBIN, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    const manifest_with_df2 = try std.fmt.allocPrint(gpa, "{s}{s}  dflash2.cubin\n", .{ fixture.manifest_text, hex });
    defer gpa.free(manifest_with_df2);
    try tmp.dir.writeFile(io, .{ .sub_path = basalt_cubin.MANIFEST_FILENAME, .data = manifest_with_df2 });

    var tampered = TestCubinFixture.VALID_STUB_CUBIN;
    tampered[tampered.len - 1] ^= 0xff;
    try tmp.dir.writeFile(io, .{ .sub_path = "dflash2.cubin", .data = &tampered });

    Kernels.CubinCache.test_override_manifest = manifest_with_df2;
    defer Kernels.CubinCache.test_override_manifest = null;

    cuda.test_driver.install();
    defer cuda.test_driver.uninstall();
    cuda.test_driver.setDeviceProps(12, 0, 170, 32 << 30, 32 << 30);

    const facts = try initTestCudaFacts(gpa);
    defer qs.device_facts.deinitForTest(facts);
    var dev = try qs.Device.initForTest(&cuda.vtable, facts);
    defer dev.deinit();

    try std.testing.expectError(error.CubinChecksumMismatch, Kernels.load(dev, gpa, fixture.dir_path, null, false));
    try cuda.test_driver.expectAllFreed();
}
