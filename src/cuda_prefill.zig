// SPDX-License-Identifier: Apache-2.0
//! Batched CUDA prompt prefill for Qwen4 35B-A3B (`.basalt` NVFP4 pack) on Blackwell (`sm_120`).
//!
//! Mirrors Basalt v0.11.0 (MIT) `src/models/qwen4exp/prefill/` kernel-for-kernel over
//! `quicksilver`'s CUDA driver backend (`src/backend/cuda.zig`) and `op_contract` dispatch.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const qwen4_cuda = @import("qwen4_cuda");
const cuda = qs.backend.cuda;
const ce_mod = @import("cuda_executor.zig");
const basalt_cubin = @import("shared/basalt_cubin.zig");

const N_LAYERS = ce_mod.N_LAYERS;
const N_EMBD = ce_mod.N_EMBD;
const HC = ce_mod.HC;
const HC_DIM = ce_mod.HC_DIM;
const HC_LR = ce_mod.HC_LR;
const N_EXPERT = ce_mod.N_EXPERT;
const K_USED = ce_mod.K_USED;
const FF_EXP = ce_mod.FF_EXP;
const FF_SHARED = ce_mod.FF_SHARED;
const RMS_EPS = ce_mod.RMS_EPS;

const GDN_HK = ce_mod.GDN_HK;
const GDN_HV = ce_mod.GDN_HV;
const GDN_S = ce_mod.GDN_S;
const GDN_C = ce_mod.GDN_C;
const GDN_ZV = ce_mod.GDN_ZV;
const GDN_STATE_FLOATS = ce_mod.GDN_STATE_FLOATS;
const GDN_STATE_BYTES = ce_mod.GDN_STATE_BYTES;

const QSA_NH = ce_mod.QSA_NH;
const QSA_NKV = ce_mod.QSA_NKV;
const QSA_HD = ce_mod.QSA_HD;
const QSA_IQ = ce_mod.QSA_IQ;
const QSA_ID = ce_mod.QSA_ID;
const QSA_IDX_BLOCK = ce_mod.QSA_IDX_BLOCK;
const QSA_PAGE_SIZE = ce_mod.QSA_PAGE_SIZE;
const QSA_TOP_K = ce_mod.QSA_TOP_K;
const QSA_CAP = ce_mod.QSA_CAP;
const QSA_STEP_COUNT = ce_mod.QSA_STEP_COUNT;

const NATIVE_TYPE_Q8_0 = ce_mod.NATIVE_TYPE_Q8_0;
const Q8_0_ROW_BYTES_2048 = ce_mod.Q8_0_ROW_BYTES_2048;

pub const CHUNK_MAX: usize = 2560;
/// Larger chunk cap used when `quickstream` VRAM streaming is active: doubles tokens per
/// chunk (`2560 -> 5120`) to halve total spilled-layer PCIe DMA traffic across long prompts!
pub const STREAMING_CHUNK_MAX: usize = 5120;

/// Single-owner exact byte footprint (`buf` + pinned `ple_emb_buf`) for `PrefillState.init`.
pub fn requiredWorkspaceBytes(t_max: usize, max_blocks: usize) usize {
    return PrefillOffsets.compute(t_max, max_blocks).total + t_max * N_EMBD * @sizeOf(f32);
}
const FP4_MAX_EXPERTS: usize = 16;
const FP4_TILE_TOKENS: usize = 64;
const FP4_K_TILE: usize = 128;
const FP4_A_STAGE: usize = 4608;
const FP4_SMEM: u32 = 77824;

const I8_MAX_SEGMENTS: usize = 5;
const I8_BK: usize = 128;
const I8_SMEM_BIG: u32 = 99880;
const I8_SMEM_MID: u32 = 66600;
const I8_SMEM_SMALL: u32 = 74552;
const I8_SMEM_TINY: u32 = 62136;

const THIN_SMEM: u32 = 49152;
const UM_SMEM: u32 = 49152;
const GDN_CHUNK_SMEM: u32 = 45632;
const BF_SCORE_SMEM: u32 = 17408;
const UNION_ATTN_SMEM: u32 = 49984;
const SPLIT_D_SMEM: u32 = 49664;
const UNION_TILE_BYTES: usize = 16392;
const UNION_LIMIT: i32 = 2048;
const PART_BLOCKS: usize = 4096;
const PART_KMAX: usize = 513;
const PART_FAN: usize = 16;

// ============================================================================
// ABI-Pinned Prefill Kernel Parameter Structs (verified via nvcc on sm_120)
// ============================================================================

const HcCombine = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    Dm: u64 = 0,
    slot: u64 = 0,
    w: u64 = 0,
    shared: u64 = 0,
    sg: u64 = 0,
    k: i32 = 0,
    _pad0: i32 = 0,
};

const ThinSegs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    W: [3]u64 = @splat(0),
    Y: [3]u64 = @splat(0),
    N: [3]i32 = @splat(0),
    tile0: [4]i32 = @splat(0),
    _pad0: i32 = 0,
    ldy: [3]i64 = @splat(0),
    n: i32 = 0,
    _pad1: i32 = 0,
};

const TmaDesc64 = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    w: [16]u64 align(64) = @splat(0),
};

const I8Seg = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    scale: u64 = 0,
    dst: u64 = 0,
    ld: i64 = 0,
    rows: i32 = 0,
    tile0: i32 = 0,
    part_off: i32 = 0,
    wide: i32 = 0,
    planes: i32 = 0,
    _pad0: i32 = 0,
};

const I8Args = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    tm: [1 + I8_MAX_SEGMENTS]TmaDesc64 = @splat(.{}),
    seg: [I8_MAX_SEGMENTS]I8Seg = @splat(.{}),
    a_scale: u64 = 0,
    part: u64 = 0,
    part_ld: i32 = 0,
    nseg: i32 = 0,
    ntok: i32 = 0,
    tok_tiles: i32 = 0,
    k_tiles: i32 = 0,
    epi: i32 = 0,
    tiles: i32 = 0,
    splits: i32 = 1,
    group: i32 = 1,
    _pad0: i32 = 0,
    sk: u64 = 0,
    sk_tok0: i32 = 0,
    sk_ctas: i32 = 0,
    sk_units: i32 = 0,
    persist: i32 = 0,
};

const Fp8TmaDescriptors = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    activation: TmaDesc64 = .{},
    weight: TmaDesc64 = .{},
};

const Fp8A8Operands = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    x: u64 = 0,
    x_scales: u64 = 0,
    codes: u64 = 0,
    scales: u64 = 0,
    rows: i32 = 0,
    k: i32 = 0,
    tokens: i32 = 0,
    _pad0: i32 = 0,
};

const LinearF32Output = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    data: u64 = 0,
    rows: i32 = 0,
    _pad0: i32 = 0,
};

const Fp8TmaSplitKPlan = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    full_tiles: i32 = 0,
    tail_tiles: i32 = 0,
    split_ctas: i32 = 0,
};

const RowQ = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    codes: u64 = 0,
    scales: u64 = 0,
    count: u64 = 0,
    pamax: u64 = 0,
};

pub const RopeTab = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    cos: u64 = 0,
    sin: u64 = 0,
    n_pos: i32 = 0,
    _pad0: i32 = 0,
};

const FusedTables = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    cnt: u64 = 0,
    off: u64 = 0,
    fill: u64 = 0,
    ts: u64 = 0,
    tiles: u64 = 0,
};

const Fp4GemmArgs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    blob: [FP4_MAX_EXPERTS]u64 = @splat(0),
    w_off: u64 = 0,
    w_cols: i32 = 0,
    half: i32 = 0,
    a4: u64 = 0,
    a4s: u64 = 0,
    gs: u64 = 0,
    bounds: u64 = 0,
    tile_off: u64 = 0,
    ids: u64 = 0,
    dst: u64 = 0,
    dst_f16: u64 = 0,
    ld_dst: i64 = 0,
    tail_off: u64 = 0,
    base: u64 = 0,
    stride: u64 = 0,
    blobs: u64 = 0,
    blk_off: u64 = 0,
    n: i32 = 0,
    _pad0: i32 = 0,
    dst_ids: u64 = 0,
    cg: f32 = 0.0,
    cu: f32 = 0.0,
    swiglu_limit: f32 = 0.0,
    gelu: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(HcCombine) == 48);
    std.debug.assert(@offsetOf(HcCombine, "k") == 40);
    std.debug.assert(@sizeOf(ThinSegs) == 112);
    std.debug.assert(@offsetOf(ThinSegs, "N") == 48);
    std.debug.assert(@offsetOf(ThinSegs, "tile0") == 60);
    std.debug.assert(@offsetOf(ThinSegs, "ldy") == 80);
    std.debug.assert(@offsetOf(ThinSegs, "n") == 104);
    std.debug.assert(@sizeOf(I8Seg) == 48);
    std.debug.assert(@offsetOf(I8Seg, "rows") == 24);
    std.debug.assert(@offsetOf(I8Seg, "planes") == 40);
    std.debug.assert(@sizeOf(I8Args) == 1088);
    std.debug.assert(@offsetOf(I8Args, "seg") == 768);
    std.debug.assert(@offsetOf(I8Args, "a_scale") == 1008);
    std.debug.assert(@offsetOf(I8Args, "nseg") == 1028);
    std.debug.assert(@offsetOf(I8Args, "sk") == 1064);
    std.debug.assert(@offsetOf(I8Args, "persist") == 1084);
    std.debug.assert(@sizeOf(Fp8TmaDescriptors) == 256);
    std.debug.assert(@sizeOf(Fp8A8Operands) == 48);
    std.debug.assert(@offsetOf(Fp8A8Operands, "rows") == 32);
    std.debug.assert(@offsetOf(Fp8A8Operands, "tokens") == 40);
    std.debug.assert(@sizeOf(LinearF32Output) == 16);
    std.debug.assert(@sizeOf(Fp8TmaSplitKPlan) == 12);
    std.debug.assert(@sizeOf(RowQ) == 32);
    std.debug.assert(@sizeOf(RopeTab) == 24);
    std.debug.assert(@sizeOf(FusedTables) == 40);
    std.debug.assert(@offsetOf(FusedTables, "tiles") == 32);
    std.debug.assert(@sizeOf(Fp4GemmArgs) == 288);
    std.debug.assert(@offsetOf(Fp4GemmArgs, "w_off") == 128);
    std.debug.assert(@offsetOf(Fp4GemmArgs, "a4") == 144);
    std.debug.assert(@offsetOf(Fp4GemmArgs, "dst") == 192);
    std.debug.assert(@offsetOf(Fp4GemmArgs, "base") == 224);
    std.debug.assert(@offsetOf(Fp4GemmArgs, "n") == 256);
    std.debug.assert(@offsetOf(Fp4GemmArgs, "cg") == 272);
    std.debug.assert(@offsetOf(Fp4GemmArgs, "gelu") == 284);
}

// ============================================================================
// Exact Prefill Cubin Kernel Symbols (pinned comptime for op_contract)
// ============================================================================

const SYM_EMBED_ROWS: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__f6888d86_13_iq_kernels_cu_32b16f2c17embed_rows_kernelEiPKhS3_lmPKilPf";
const SYM_GR_BROADCAST: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f19gr_broadcast_kernelEPKfPtl";
const SYM_HC_READ_NOWR: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f14hc_read_kernelILb0ELb0ELb1EEEvPtPKtPfPKfS6_fS7_S4_PaS7_NS0_9HcCombineE";
const SYM_HC_READ_WR: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f14hc_read_kernelILb1ELb0ELb1EEEvPtPKtPfPKfS6_fS7_S4_PaS7_NS0_9HcCombineE";
const SYM_GR_SILU_Q: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f16gr_silu_q_kernelILb1EEEvPKfPaPfl";
const SYM_GR_UP_MIX_Q: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f18gr_up_mix_q_kernelILb1EEEvPKaPKfS5_PKvPKtS7_S7_PfPtSD_l";
const SYM_GR_WRITE: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f15gr_write_kernelEPtPKtPKfl";
const SYM_R_WIDEN: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f14r_widen_kernelEPtll";
const SYM_R_NARROW: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f15r_narrow_kernelEPtll";
const SYM_ROUTE: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f12route_kernelILi8ELi8ELb1EEEvPKfPiPfl";
const SYM_SWIGLU_PAIR_I8: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f21swiglu_pair_i8_kernelEPKtS4_PaPflS6_PKf";
const SYM_MOE_COMBINE: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f18moe_combine_kernelILi8EEEvPKfPKiS5_PKtS5_Ptl";
const SYM_NORM_ROPE_BF16: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f16norm_rope_kernelILb0EttEEvPKT0_llPT1_llPKflflffffffPKiNS_7kernels7RopeTabEij";
const SYM_NORM_ROPE_F32: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f16norm_rope_kernelILb0EffEEvPKT0_llPT1_llPKflflffffffPKiNS_7kernels7RopeTabEij";
const SYM_KV_APPEND_BF16: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f16kv_append_kernelItEEvPKT_S6_lPKilPtS9_PaSA_S9_S9_NS_7kernels11KvHostPoolsESC_i";
const SYM_TO_BF16: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f14to_bf16_kernelEPKfPtS5_l";
const SYM_COPY_I32: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f15copy_i32_kernelEPiPKil";

const SYM_FP8_THIN_P: [:0]const u8 = "_ZN6basalt7kernels7fp8_tma21fp8_a8_tma_mma_kernelINS1_19Fp8A8TmaMmaScheduleILi32ELi64ELi128ELi1ELi2ELi3ELi2ELNS1_12Fp8MmaRasterE1ELi1EEELb0ENS0_44_GLOBAL__N__2b32b106_11_fp8_gemm_cu_bf03944815LinearF32OutputENS1_22LinearIdentityEpilogueELb0ENS1_15Fp8IdentityRowsEEEvNS1_17Fp8TmaDescriptorsENS1_13Fp8A8OperandsET1_T2_T4_iiNS1_16Fp8TmaSplitKPlanEPf";
const SYM_FP8_THIN_F: [:0]const u8 = "_ZN6basalt7kernels7fp8_tma21fp8_a8_tma_mma_kernelINS1_19Fp8A8TmaMmaScheduleILi32ELi64ELi128ELi1ELi2ELi3ELi2ELNS1_12Fp8MmaRasterE1ELi1EEELb1ENS0_44_GLOBAL__N__2b32b106_11_fp8_gemm_cu_bf03944815LinearF32OutputENS1_22LinearIdentityEpilogueELb0ENS1_15Fp8IdentityRowsEEEvNS1_17Fp8TmaDescriptorsENS1_13Fp8A8OperandsET1_T2_T4_iiNS1_16Fp8TmaSplitKPlanEPf";
const SYM_FP8_MID_P: [:0]const u8 = "_ZN6basalt7kernels7fp8_tma21fp8_a8_tma_mma_kernelINS1_19Fp8A8TmaMmaScheduleILi64ELi128ELi128ELi2ELi4ELi3ELi1ELNS1_12Fp8MmaRasterE1ELi1EEELb0ENS0_44_GLOBAL__N__2b32b106_11_fp8_gemm_cu_bf03944815LinearF32OutputENS1_22LinearIdentityEpilogueELb0ENS1_15Fp8IdentityRowsEEEvNS1_17Fp8TmaDescriptorsENS1_13Fp8A8OperandsET1_T2_T4_iiNS1_16Fp8TmaSplitKPlanEPf";
const SYM_FP8_MID_F: [:0]const u8 = "_ZN6basalt7kernels7fp8_tma21fp8_a8_tma_mma_kernelINS1_19Fp8A8TmaMmaScheduleILi64ELi128ELi128ELi2ELi4ELi3ELi1ELNS1_12Fp8MmaRasterE1ELi1EEELb1ENS0_44_GLOBAL__N__2b32b106_11_fp8_gemm_cu_bf03944815LinearF32OutputENS1_22LinearIdentityEpilogueELb0ENS1_15Fp8IdentityRowsEEEvNS1_17Fp8TmaDescriptorsENS1_13Fp8A8OperandsET1_T2_T4_iiNS1_16Fp8TmaSplitKPlanEPf";
const SYM_FP8_NARROW_P: [:0]const u8 = "_ZN6basalt7kernels7fp8_tma21fp8_a8_tma_mma_kernelINS1_19Fp8A8TmaMmaScheduleILi64ELi128ELi128ELi1ELi4ELi2ELi2ELNS1_12Fp8MmaRasterE0ELi1EEELb0ENS0_44_GLOBAL__N__2b32b106_11_fp8_gemm_cu_bf03944815LinearF32OutputENS1_22LinearIdentityEpilogueELb0ENS1_15Fp8IdentityRowsEEEvNS1_17Fp8TmaDescriptorsENS1_13Fp8A8OperandsET1_T2_T4_iiNS1_16Fp8TmaSplitKPlanEPf";
const SYM_FP8_NARROW_F: [:0]const u8 = "_ZN6basalt7kernels7fp8_tma21fp8_a8_tma_mma_kernelINS1_19Fp8A8TmaMmaScheduleILi64ELi128ELi128ELi1ELi4ELi2ELi2ELNS1_12Fp8MmaRasterE0ELi1EEELb1ENS0_44_GLOBAL__N__2b32b106_11_fp8_gemm_cu_bf03944815LinearF32OutputENS1_22LinearIdentityEpilogueELb0ENS1_15Fp8IdentityRowsEEEvNS1_17Fp8TmaDescriptorsENS1_13Fp8A8OperandsET1_T2_T4_iiNS1_16Fp8TmaSplitKPlanEPf";

const SYM_I8_QUANT_F16: [:0]const u8 = "_ZN6basalt7prefill2i843_GLOBAL__N__8cdd9a9d_10_i8_gemm_cu_6688a35e15quantize_kernelI6__halfEEvPKT_llPaPf";
const SYM_I8_GEMM_BIG: [:0]const u8 = "_ZN6basalt7prefill2i843_GLOBAL__N__8cdd9a9d_10_i8_gemm_cu_6688a35e11gemm_kernelINS2_3CfgILi128ELi256ELi2ELi4ELi2EEEEEvNS2_4ArgsE";
const SYM_I8_GEMM_MID: [:0]const u8 = "_ZN6basalt7prefill2i843_GLOBAL__N__8cdd9a9d_10_i8_gemm_cu_6688a35e11gemm_kernelINS2_3CfgILi128ELi128ELi4ELi2ELi2EEEEEvNS2_4ArgsE";
const SYM_I8_GEMM_SMALL: [:0]const u8 = "_ZN6basalt7prefill2i843_GLOBAL__N__8cdd9a9d_10_i8_gemm_cu_6688a35e11gemm_kernelINS2_3CfgILi64ELi128ELi2ELi4ELi3EEEEEvNS2_4ArgsE";
const SYM_I8_GEMM_TINY: [:0]const u8 = "_ZN6basalt7prefill2i843_GLOBAL__N__8cdd9a9d_10_i8_gemm_cu_6688a35e11gemm_kernelINS2_3CfgILi32ELi128ELi1ELi4ELi3EEEEEvNS2_4ArgsE";
const SYM_I8_GEMV_1: [:0]const u8 = "_ZN6basalt7prefill2i843_GLOBAL__N__8cdd9a9d_10_i8_gemm_cu_6688a35e11gemv_kernelILi1EEEvNS2_4ArgsEPKvl";
const SYM_I8_GEMV_2: [:0]const u8 = "_ZN6basalt7prefill2i843_GLOBAL__N__8cdd9a9d_10_i8_gemm_cu_6688a35e11gemv_kernelILi2EEEvNS2_4ArgsEPKvl";
const SYM_I8_GEMV_4: [:0]const u8 = "_ZN6basalt7prefill2i843_GLOBAL__N__8cdd9a9d_10_i8_gemm_cu_6688a35e11gemv_kernelILi4EEEvNS2_4ArgsEPKvl";
const SYM_I8_GEMV_8: [:0]const u8 = "_ZN6basalt7prefill2i843_GLOBAL__N__8cdd9a9d_10_i8_gemm_cu_6688a35e11gemv_kernelILi8EEEvNS2_4ArgsEPKvl";

const SYM_THIN_BF16: [:0]const u8 = "_ZN6basalt7prefill39_GLOBAL__N__6ec157b3_7_gemm_cu_cc3c054611thin_kernelILb0EEEvPKtNS1_8ThinSegsEiif";

const SYM_GDN_GATES: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__849d6199_13_gdn_prompt_cu_1d4e960a16gdn_gates_kernelILi32EEEvPKfS4_S4_PfS5_l";
const SYM_GDN_PREPARE: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__849d6199_13_gdn_prompt_cu_1d4e960a18gdn_prepare_kernelI13__nv_bfloat16Li16ELi32EEEvPKfPKT_S5_S5_S5_fiPNS1_7QkChunkEPNS1_7ControlE";
const SYM_GDN_CHUNK: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__849d6199_13_gdn_prompt_cu_1d4e960a16gdn_chunk_kernelI13__nv_bfloat16Li16ELi32ELi32EEEvPfPKfPKT_S6_PKNS1_7QkChunkEPKNS1_7ControlEPS3_i";
const SYM_GDN_CONV_HIST: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__849d6199_13_gdn_prompt_cu_1d4e960a20gdn_conv_hist_kernelI13__nv_bfloat16Li16ELi32EEEvPfPKT_l";
const SYM_GDN_OUT_NORM: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__849d6199_13_gdn_prompt_cu_1d4e960a25gdn_out_norm_token_kernelI13__nv_bfloat16LNS1_7NormOutE1ELi32EEEvPKT_PKffPKS3_PhPfPS3_SD_PtSD_NS0_7GdnGateESD_S9_";

const SYM_IDX_APPEND_FIRST: [:0]const u8 = "_ZN6basalt7kernels8q4_flash54_GLOBAL__N__c679195e_21_native_qsa_indexer_cu_1078a3b412append_firstILb0EEEvPKfS5_fPfS6_ffffffPKiNS0_7RopeTabE";
const SYM_IDX_APPEND_BLOCKS: [:0]const u8 = "_ZN6basalt7kernels8q4_flash54_GLOBAL__N__c679195e_21_native_qsa_indexer_cu_1078a3b413append_blocksILb0EEEvPKflliS5_fS5_S5_PfiPillffffffPKiNS0_7RopeTabE";
const SYM_IDX_APPEND_TAIL: [:0]const u8 = "_ZN6basalt7kernels8q4_flash54_GLOBAL__N__c679195e_21_native_qsa_indexer_cu_1078a3b411append_tailEPKfllPf";

const SYM_BLOCK_SCORES_BF16: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3124block_scores_bf16_kernelEPKflS3_PKilllPf";
const SYM_BLOCK_SCORES_TAIL: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3124block_scores_tail_kernelEPKfS3_PKilPf";
const SYM_PART_TOPK: [:0]const u8 = "_ZN6basalt7kernels49_GLOBAL__N__12403a67_16_qsa_topk_part_cu_a5f14ecc16partition_kernelEPKfPKilliPmPi";
const SYM_MERGE_FAN_CONT: [:0]const u8 = "_ZN6basalt7kernels49_GLOBAL__N__12403a67_16_qsa_topk_part_cu_a5f14ecc12merge_kernelILi33ELb0EEEvPKiliiiPmPi";
const SYM_MERGE_FEW_LAST: [:0]const u8 = "_ZN6basalt7kernels49_GLOBAL__N__12403a67_16_qsa_topk_part_cu_a5f14ecc12merge_kernelILi15ELb1EEEvPKiliiiPmPi";
const SYM_MERGE_FAN_LAST: [:0]const u8 = "_ZN6basalt7kernels49_GLOBAL__N__12403a67_16_qsa_topk_part_cu_a5f14ecc12merge_kernelILi33ELb1EEEvPKiliiiPmPi";

const SYM_UNION: [:0]const u8 = "_ZN6basalt7kernels52_GLOBAL__N__f91cbfd3_19_qsa_prompt_union_cu_7f3d784712union_kernelEPKiS3_iiiPNS1_9UnionTileE";
const SYM_UNION_ATTN: [:0]const u8 = "_ZN6basalt7kernels52_GLOBAL__N__f91cbfd3_19_qsa_prompt_union_cu_7f3d784717union_attn_kernelILb1ELb1ELb1EEEvPKvNS0_12QsaAttnPoolsEPKNS1_9UnionTileEiiiPfS4_PtNS1_4RowQE";
const SYM_SPLIT_D: [:0]const u8 = "_ZN6basalt7kernels52_GLOBAL__N__f91cbfd3_19_qsa_prompt_union_cu_7f3d784714split_d_kernelILb1ELb1ELb1EEEvPKvNS0_12QsaAttnPoolsEPKiS7_iPKNS1_9UnionTileEiiiPfS4_PtNS1_4RowQE";

const SYM_FP4_QUANT_TOK_F16: [:0]const u8 = "_ZN6basalt7prefill3fp443_GLOBAL__N__b465d36d_10_moe_fp4_cu_f7fcb8a715quantize_kernelILi4ELb1ELb0EtEEvPKT2_PKiS8_S8_iPhPfill";
const SYM_FP4_QUANT_H_F32: [:0]const u8 = "_ZN6basalt7prefill3fp443_GLOBAL__N__b465d36d_10_moe_fp4_cu_f7fcb8a715quantize_kernelILi1ELb0ELb0EfEEvPKT2_PKiS8_S8_iPhPfill";
const SYM_FP4_FLAT_GU: [:0]const u8 = "_ZN6basalt7prefill3fp443_GLOBAL__N__b465d36d_10_moe_fp4_cu_f7fcb8a711gemm_kernelILb1ELb1ELb1ELb0EEEvNS2_8GemmArgsE";
const SYM_FP4_FLAT_DN: [:0]const u8 = "_ZN6basalt7prefill3fp443_GLOBAL__N__b465d36d_10_moe_fp4_cu_f7fcb8a711gemm_kernelILb0ELb0ELb1ELb0EEEvNS2_8GemmArgsE";
const SYM_FP4_PLAN_BLOCKS: [:0]const u8 = "_ZN6basalt7prefill3fp443_GLOBAL__N__b465d36d_10_moe_fp4_cu_f7fcb8a718plan_blocks_kernelEPKiiPiS5_S5_i";

const SYM_FUSED_COUNT: [:0]const u8 = "_ZN6basalt7prefill5fused45_GLOBAL__N__26d1cd3c_12_moe_fused_cu_03ea007c12count_kernelEPKiliPi";
const SYM_FUSED_SCAN: [:0]const u8 = "_ZN6basalt7prefill5fused45_GLOBAL__N__26d1cd3c_12_moe_fused_cu_03ea007c11scan_kernelENS2_6TablesEi";
const SYM_FUSED_PLACE: [:0]const u8 = "_ZN6basalt7prefill5fused45_GLOBAL__N__26d1cd3c_12_moe_fused_cu_03ea007c12place_kernelEPKiliiNS2_6TablesEPiS6_";

const SYM_PLE_GATE_NORM: [:0]const u8 = "_ZN6basalt7kernels8ple_204854_GLOBAL__N__be7fec25_21_native_ple_postops_cu_72f7f7b216gate_norm_kernelEPKfS4_S4_S4_Pff";
const SYM_PLE_RMS_GATED: [:0]const u8 = "_ZN6basalt7kernels8ple_204854_GLOBAL__N__be7fec25_21_native_ple_postops_cu_72f7f7b216rms_gated_kernelEPKfS4_S4_Pf";
const SYM_PLE_CONV_BATCH: [:0]const u8 = "_ZN6basalt7kernels8ple_204854_GLOBAL__N__be7fec25_21_native_ple_postops_cu_72f7f7b226conv_residual_batch_kernelEPKfS4_PKtPfS4_S4_i";
const SYM_PLE_HIST_BATCH: [:0]const u8 = "_ZN6basalt7kernels8ple_204854_GLOBAL__N__be7fec25_21_native_ple_postops_cu_72f7f7b220history_batch_kernelEPfPKfi";

const PREFILL_KERNEL_NAMES = [_][:0]const u8{
    SYM_EMBED_ROWS,
    SYM_GR_BROADCAST,
    SYM_HC_READ_NOWR,
    SYM_HC_READ_WR,
    SYM_GR_SILU_Q,
    SYM_GR_UP_MIX_Q,
    SYM_GR_WRITE,
    SYM_R_WIDEN,
    SYM_R_NARROW,
    SYM_ROUTE,
    SYM_SWIGLU_PAIR_I8,
    SYM_MOE_COMBINE,
    SYM_NORM_ROPE_BF16,
    SYM_NORM_ROPE_F32,
    SYM_KV_APPEND_BF16,
    SYM_TO_BF16,
    SYM_COPY_I32,
    SYM_FP8_THIN_P,
    SYM_FP8_THIN_F,
    SYM_FP8_MID_P,
    SYM_FP8_MID_F,
    SYM_FP8_NARROW_P,
    SYM_FP8_NARROW_F,
    SYM_I8_QUANT_F16,
    SYM_I8_GEMM_BIG,
    SYM_I8_GEMM_MID,
    SYM_I8_GEMM_SMALL,
    SYM_I8_GEMM_TINY,
    SYM_I8_GEMV_1,
    SYM_I8_GEMV_2,
    SYM_I8_GEMV_4,
    SYM_I8_GEMV_8,
    SYM_THIN_BF16,
    SYM_GDN_GATES,
    SYM_GDN_PREPARE,
    SYM_GDN_CHUNK,
    SYM_GDN_CONV_HIST,
    SYM_GDN_OUT_NORM,
    SYM_IDX_APPEND_FIRST,
    SYM_IDX_APPEND_BLOCKS,
    SYM_IDX_APPEND_TAIL,
    SYM_BLOCK_SCORES_BF16,
    SYM_BLOCK_SCORES_TAIL,
    SYM_PART_TOPK,
    SYM_MERGE_FAN_CONT,
    SYM_MERGE_FEW_LAST,
    SYM_MERGE_FAN_LAST,
    SYM_UNION,
    SYM_UNION_ATTN,
    SYM_SPLIT_D,
    SYM_FP4_QUANT_TOK_F16,
    SYM_FP4_QUANT_H_F32,
    SYM_FP4_FLAT_GU,
    SYM_FP4_FLAT_DN,
    SYM_FP4_PLAN_BLOCKS,
    SYM_FUSED_COUNT,
    SYM_FUSED_SCAN,
    SYM_FUSED_PLACE,
    SYM_PLE_GATE_NORM,
    SYM_PLE_RMS_GATED,
    SYM_PLE_CONV_BATCH,
    SYM_PLE_HIST_BATCH,
};

const PrefillArg = enum { work };
const PrefillRoute = enum { cuda };
const PrefillScalars = struct { bytes: usize };

fn validatePrefillDims(
    f: *const qs.op_contract.Facts(PrefillArg),
    s: PrefillScalars,
) qs.op_contract.Error!qs.op_contract.Need(PrefillArg, void) {
    const wf = f.get(.work) orelse return error.InvalidShape;
    if (wf.ndim != 1 or s.bytes == 0 or s.bytes > std.math.maxInt(i64)) return error.InvalidShape;
    if (@as(u64, @intCast(wf.shape[0])) < s.bytes) return error.InvalidShape;
    return .{ .dims = {}, .elems = .init(.{ .work = s.bytes }) };
}

const CUDA_PREFILL_CONTRACT: qs.op_contract.OpContract(PrefillArg, PrefillRoute, PrefillScalars, void) = .{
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
    .kernels = .init(.{ .cuda = &PREFILL_KERNEL_NAMES }),
    .dims = validatePrefillDims,
};

const PrefillEnc = ce_mod.CudaEnc(PrefillRoute);

fn validatePrefillContract(raw_buf: *anyopaque, byte_len: usize) qs.Error!qs.op_contract.Validated(PrefillRoute, void) {
    if (byte_len == 0 or byte_len > std.math.maxInt(i64)) return qs.Error.InvalidShape;
    const facts: qs.op_contract.Facts(PrefillArg) = .init(.{
        .work = .{
            .dtype = .uint8,
            .ndim = 1,
            .shape = .{ @intCast(byte_len), 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .buffer_id = @intFromPtr(raw_buf),
            .byte_offset = 0,
        },
    });
    return qs.op_contract.validate(&CUDA_PREFILL_CONTRACT, .cuda, &facts, .{ .bytes = byte_len }) catch
        return qs.Error.InvalidShape;
}

// ============================================================================
// Prefill Kernels
// ============================================================================

pub const PrefillKernels = struct {
    embed_rows: qs.Pipeline,
    gr_broadcast: qs.Pipeline,
    hc_read_nowr: qs.Pipeline,
    hc_read_wr: qs.Pipeline,
    gr_silu_q: qs.Pipeline,
    gr_up_mix_q: qs.Pipeline,
    gr_write: qs.Pipeline,
    r_widen: qs.Pipeline,
    r_narrow: qs.Pipeline,
    route: qs.Pipeline,
    swiglu_pair_i8: qs.Pipeline,
    moe_combine: qs.Pipeline,
    norm_rope_bf16: qs.Pipeline,
    norm_rope_f32: qs.Pipeline,
    kv_append_bf16: qs.Pipeline,
    to_bf16: qs.Pipeline,
    copy_i32: qs.Pipeline,

    fp8_thin_p: qs.Pipeline,
    fp8_thin_f: qs.Pipeline,
    fp8_mid_p: qs.Pipeline,
    fp8_mid_f: qs.Pipeline,
    fp8_narrow_p: qs.Pipeline,
    fp8_narrow_f: qs.Pipeline,

    i8_quant_f16: qs.Pipeline,
    i8_gemm_big: qs.Pipeline,
    i8_gemm_mid: qs.Pipeline,
    i8_gemm_small: qs.Pipeline,
    i8_gemm_tiny: qs.Pipeline,
    i8_gemv_1: qs.Pipeline,
    i8_gemv_2: qs.Pipeline,
    i8_gemv_4: qs.Pipeline,
    i8_gemv_8: qs.Pipeline,

    thin_bf16: qs.Pipeline,

    gdn_gates: qs.Pipeline,
    gdn_prepare: qs.Pipeline,
    gdn_chunk: qs.Pipeline,
    gdn_conv_hist: qs.Pipeline,
    gdn_out_norm: qs.Pipeline,

    idx_append_first: qs.Pipeline,
    idx_append_blocks: qs.Pipeline,
    idx_append_tail: qs.Pipeline,

    block_scores_bf16: qs.Pipeline,
    block_scores_tail: qs.Pipeline,
    part_topk: qs.Pipeline,
    merge_fan_cont: qs.Pipeline,
    merge_few_last: qs.Pipeline,
    merge_fan_last: qs.Pipeline,

    union_k: qs.Pipeline,
    union_attn: qs.Pipeline,
    split_d: qs.Pipeline,

    fp4_quant_tok_f16: qs.Pipeline,
    fp4_quant_h_f32: qs.Pipeline,
    fp4_flat_gu: qs.Pipeline,
    fp4_flat_dn: qs.Pipeline,
    fp4_plan_blocks: qs.Pipeline,

    fused_count: qs.Pipeline,
    fused_scan: qs.Pipeline,
    fused_place: qs.Pipeline,

    ple_gate_norm: qs.Pipeline,
    ple_rms_gated: qs.Pipeline,
    ple_conv_batch: qs.Pipeline,
    ple_hist_batch: qs.Pipeline,

    pub fn init(dev: qs.Device, gpa: Allocator, cubin_dir: []const u8) !PrefillKernels {
        var cache = ce_mod.Kernels.CubinCache.init(gpa, cubin_dir);
        defer cache.deinit();

        var loaded: std.ArrayListUnmanaged(qs.Pipeline) = .empty;
        defer loaded.deinit(gpa);
        errdefer for (loaded.items) |*p| p.deinit();

        const load = struct {
            fn f(
                c: *ce_mod.Kernels.CubinCache,
                list: *std.ArrayListUnmanaged(qs.Pipeline),
                d: qs.Device,
                a: Allocator,
                file: []const u8,
                sym: [:0]const u8,
            ) !qs.Pipeline {
                var name_buf: [128]u8 = undefined;
                const fname = std.fmt.bufPrint(&name_buf, "{s}.cubin", .{file}) catch return error.InvalidShape;
                const bytes = try c.get(fname);
                var p = try ce_mod.Kernels.loadFromBytes(d, bytes, sym, .{});
                errdefer p.deinit();
                try list.append(a, p);
                return p;
            }
        }.f;

        const k: PrefillKernels = .{
            .embed_rows = try load(&cache, &loaded, dev, gpa, "iq_kernels", SYM_EMBED_ROWS),
            .gr_broadcast = try load(&cache, &loaded, dev, gpa, "kernels", SYM_GR_BROADCAST),
            .hc_read_nowr = try load(&cache, &loaded, dev, gpa, "kernels", SYM_HC_READ_NOWR),
            .hc_read_wr = try load(&cache, &loaded, dev, gpa, "kernels", SYM_HC_READ_WR),
            .gr_silu_q = try load(&cache, &loaded, dev, gpa, "kernels", SYM_GR_SILU_Q),
            .gr_up_mix_q = try load(&cache, &loaded, dev, gpa, "kernels", SYM_GR_UP_MIX_Q),
            .gr_write = try load(&cache, &loaded, dev, gpa, "kernels", SYM_GR_WRITE),
            .r_widen = try load(&cache, &loaded, dev, gpa, "kernels", SYM_R_WIDEN),
            .r_narrow = try load(&cache, &loaded, dev, gpa, "kernels", SYM_R_NARROW),
            .route = try load(&cache, &loaded, dev, gpa, "kernels", SYM_ROUTE),
            .swiglu_pair_i8 = try load(&cache, &loaded, dev, gpa, "kernels", SYM_SWIGLU_PAIR_I8),
            .moe_combine = try load(&cache, &loaded, dev, gpa, "kernels", SYM_MOE_COMBINE),
            .norm_rope_bf16 = try load(&cache, &loaded, dev, gpa, "kernels", SYM_NORM_ROPE_BF16),
            .norm_rope_f32 = try load(&cache, &loaded, dev, gpa, "kernels", SYM_NORM_ROPE_F32),
            .kv_append_bf16 = try load(&cache, &loaded, dev, gpa, "kernels", SYM_KV_APPEND_BF16),
            .to_bf16 = try load(&cache, &loaded, dev, gpa, "kernels", SYM_TO_BF16),
            .copy_i32 = try load(&cache, &loaded, dev, gpa, "kernels", SYM_COPY_I32),

            .fp8_thin_p = try load(&cache, &loaded, dev, gpa, "fp8_gemm", SYM_FP8_THIN_P),
            .fp8_thin_f = try load(&cache, &loaded, dev, gpa, "fp8_gemm", SYM_FP8_THIN_F),
            .fp8_mid_p = try load(&cache, &loaded, dev, gpa, "fp8_gemm", SYM_FP8_MID_P),
            .fp8_mid_f = try load(&cache, &loaded, dev, gpa, "fp8_gemm", SYM_FP8_MID_F),
            .fp8_narrow_p = try load(&cache, &loaded, dev, gpa, "fp8_gemm", SYM_FP8_NARROW_P),
            .fp8_narrow_f = try load(&cache, &loaded, dev, gpa, "fp8_gemm", SYM_FP8_NARROW_F),

            .i8_quant_f16 = try load(&cache, &loaded, dev, gpa, "i8_gemm", SYM_I8_QUANT_F16),
            .i8_gemm_big = try load(&cache, &loaded, dev, gpa, "i8_gemm", SYM_I8_GEMM_BIG),
            .i8_gemm_mid = try load(&cache, &loaded, dev, gpa, "i8_gemm", SYM_I8_GEMM_MID),
            .i8_gemm_small = try load(&cache, &loaded, dev, gpa, "i8_gemm", SYM_I8_GEMM_SMALL),
            .i8_gemm_tiny = try load(&cache, &loaded, dev, gpa, "i8_gemm", SYM_I8_GEMM_TINY),
            .i8_gemv_1 = try load(&cache, &loaded, dev, gpa, "i8_gemm", SYM_I8_GEMV_1),
            .i8_gemv_2 = try load(&cache, &loaded, dev, gpa, "i8_gemm", SYM_I8_GEMV_2),
            .i8_gemv_4 = try load(&cache, &loaded, dev, gpa, "i8_gemm", SYM_I8_GEMV_4),
            .i8_gemv_8 = try load(&cache, &loaded, dev, gpa, "i8_gemm", SYM_I8_GEMV_8),

            .thin_bf16 = try load(&cache, &loaded, dev, gpa, "gemm", SYM_THIN_BF16),

            .gdn_gates = try load(&cache, &loaded, dev, gpa, "gdn_prompt", SYM_GDN_GATES),
            .gdn_prepare = try load(&cache, &loaded, dev, gpa, "gdn_prompt", SYM_GDN_PREPARE),
            .gdn_chunk = try load(&cache, &loaded, dev, gpa, "gdn_prompt", SYM_GDN_CHUNK),
            .gdn_conv_hist = try load(&cache, &loaded, dev, gpa, "gdn_prompt", SYM_GDN_CONV_HIST),
            .gdn_out_norm = try load(&cache, &loaded, dev, gpa, "gdn_prompt", SYM_GDN_OUT_NORM),

            .idx_append_first = try load(&cache, &loaded, dev, gpa, "native_qsa_indexer", SYM_IDX_APPEND_FIRST),
            .idx_append_blocks = try load(&cache, &loaded, dev, gpa, "native_qsa_indexer", SYM_IDX_APPEND_BLOCKS),
            .idx_append_tail = try load(&cache, &loaded, dev, gpa, "native_qsa_indexer", SYM_IDX_APPEND_TAIL),

            .block_scores_bf16 = try load(&cache, &loaded, dev, gpa, "qsa_select", SYM_BLOCK_SCORES_BF16),
            .block_scores_tail = try load(&cache, &loaded, dev, gpa, "qsa_select", SYM_BLOCK_SCORES_TAIL),
            .part_topk = try load(&cache, &loaded, dev, gpa, "qsa_topk_part", SYM_PART_TOPK),
            .merge_fan_cont = try load(&cache, &loaded, dev, gpa, "qsa_topk_part", SYM_MERGE_FAN_CONT),
            .merge_few_last = try load(&cache, &loaded, dev, gpa, "qsa_topk_part", SYM_MERGE_FEW_LAST),
            .merge_fan_last = try load(&cache, &loaded, dev, gpa, "qsa_topk_part", SYM_MERGE_FAN_LAST),

            .union_k = try load(&cache, &loaded, dev, gpa, "qsa_prompt_union", SYM_UNION),
            .union_attn = try load(&cache, &loaded, dev, gpa, "qsa_prompt_union", SYM_UNION_ATTN),
            .split_d = try load(&cache, &loaded, dev, gpa, "qsa_prompt_union", SYM_SPLIT_D),

            .fp4_quant_tok_f16 = try load(&cache, &loaded, dev, gpa, "moe_fp4", SYM_FP4_QUANT_TOK_F16),
            .fp4_quant_h_f32 = try load(&cache, &loaded, dev, gpa, "moe_fp4", SYM_FP4_QUANT_H_F32),
            .fp4_flat_gu = try load(&cache, &loaded, dev, gpa, "moe_fp4", SYM_FP4_FLAT_GU),
            .fp4_flat_dn = try load(&cache, &loaded, dev, gpa, "moe_fp4", SYM_FP4_FLAT_DN),
            .fp4_plan_blocks = try load(&cache, &loaded, dev, gpa, "moe_fp4", SYM_FP4_PLAN_BLOCKS),

            .fused_count = try load(&cache, &loaded, dev, gpa, "moe_fused", SYM_FUSED_COUNT),
            .fused_scan = try load(&cache, &loaded, dev, gpa, "moe_fused", SYM_FUSED_SCAN),
            .fused_place = try load(&cache, &loaded, dev, gpa, "moe_fused", SYM_FUSED_PLACE),

            .ple_gate_norm = try load(&cache, &loaded, dev, gpa, "native_ple_postops", SYM_PLE_GATE_NORM),
            .ple_rms_gated = try load(&cache, &loaded, dev, gpa, "native_ple_postops", SYM_PLE_RMS_GATED),
            .ple_conv_batch = try load(&cache, &loaded, dev, gpa, "native_ple_postops", SYM_PLE_CONV_BATCH),
            .ple_hist_batch = try load(&cache, &loaded, dev, gpa, "native_ple_postops", SYM_PLE_HIST_BATCH),
        };
        try cuda.setKernelLaunchAttrs(k.split_d, .{ .programmatic_dependent_launch = true });
        return k;
    }

    pub fn deinit(self: *PrefillKernels) void {
        inline for (comptime std.meta.fieldNames(PrefillKernels)) |name| {
            @field(self, name).deinit();
        }
    }
};

// ============================================================================
// Prefill Workspace Layout (shared GDN / QSA / MoE / PLE scratch region)
// ============================================================================

const PrefillOffsets = struct {
    // Persistent chunk buffers
    tok_dev: usize,
    steps_dev: usize,
    R: usize, // Rb[T, 8192] bf16 occupies first half; widened R[T, 8192] f32 fills whole buffer
    lo: usize,
    inj: usize,
    grs: usize,
    bo: usize,
    mixed_bf: usize,
    mixed_h: usize,
    i8_plane: usize,
    zeros_dev: usize, // CHUNK_MAX zeroed i32s for sync-free GPU zeroing inside CB

    // Shared scratch region start (also overlays `emb` at chunk entry!)
    region: usize,
    region_bytes: usize,

    // GDN offsets (inside region)
    gdn_qkv: usize,
    gdn_z: usize,
    gdn_y: usize,
    gdn_ab: usize,
    gdn_gate: usize,
    gdn_beta: usize,
    gdn_work: usize,

    // QSA offsets (inside region)
    qsa_Qfb: usize,
    qsa_qb: usize,
    qsa_Kb: usize,
    qsa_Vb: usize,
    qsa_q_idx: usize,
    qsa_idx_raw: usize,
    qsa_attn_h: usize,
    qsa_sel_ids: usize,
    qsa_sel_scores: usize,
    qsa_sel_scores_bytes: usize,
    qsa_attn: usize,
    qsa_attn_bytes: usize,
    qsa_rq_count: usize,
    qsa_rq_pamax: usize,

    // MoE offsets (inside region)
    moe_logits: usize,
    moe_ids: usize,
    moe_w: usize,
    moe_slot: usize,
    moe_src: usize,
    moe_grp: usize, // fused::Tables scratch (cnt, off, fill, ts, tiles)
    moe_tile_off: usize,
    moe_blk_off: usize,
    moe_sg: usize,
    moe_sgate: usize,
    moe_sup: usize,
    moe_shared: usize,
    moe_Dm: usize,
    moe_a4x: usize,
    moe_gsx: usize,
    moe_H_f32: usize,
    moe_a4h: usize,
    moe_gsh: usize,

    total: usize,

    fn alignUp(v: usize, a: usize) usize {
        return (v + a - 1) & ~(a - 1);
    }

    fn take(c: *usize, bytes: usize) usize {
        const off = alignUp(c.*, 256);
        c.* = off + bytes;
        return off;
    }

    fn compute(t_max: usize, max_blocks: usize) PrefillOffsets {
        var o: PrefillOffsets = undefined;
        var cur: usize = 0;

        o.tok_dev = take(&cur, t_max * @sizeOf(i32));
        o.steps_dev = take(&cur, t_max * QSA_STEP_COUNT * @sizeOf(i32));
        o.lo = take(&cur, t_max * HC_LR * @sizeOf(f32));
        o.inj = take(&cur, t_max * HC * @sizeOf(f32));
        o.grs = take(&cur, t_max * HC * @sizeOf(f32));
        o.bo = take(&cur, t_max * N_EMBD * @sizeOf(u16));
        o.zeros_dev = take(&cur, t_max * @sizeOf(i32));
        // `R` holds BF16 [t_max, 8192] (64 MiB) during all 40 layers; at layer 39 end `encodeRWiden`
        // widens it in-place to FP32 (128 MiB), overflowing into the now-idle first 64 MiB of `o.region`.
        o.R = take(&cur, t_max * HC_DIM * @sizeOf(u16));

        o.region = alignUp(cur, 256);

        // GDN overlay
        var g_cur = o.region;
        o.gdn_qkv = take(&g_cur, t_max * GDN_C * @sizeOf(u16));
        o.gdn_z = take(&g_cur, t_max * GDN_ZV * @sizeOf(u16));
        o.gdn_y = take(&g_cur, t_max * GDN_ZV * @sizeOf(u16));
        o.gdn_ab = take(&g_cur, t_max * 2 * GDN_HV * @sizeOf(f32));
        o.gdn_gate = take(&g_cur, t_max * GDN_HV * @sizeOf(f32));
        o.gdn_beta = take(&g_cur, t_max * GDN_HV * @sizeOf(f32));
        const gdn_chunks = (t_max + 15) / 16;
        o.gdn_work = take(&g_cur, gdn_chunks * (GDN_HK * 8192 + GDN_HV * 2304));

        // QSA overlay
        var q_cur = o.region;
        o.qsa_Qfb = take(&q_cur, t_max * QSA_NH * 2 * QSA_HD * @sizeOf(u16));
        o.qsa_qb = take(&q_cur, t_max * QSA_NH * QSA_HD * @sizeOf(u16));
        o.qsa_Kb = take(&q_cur, t_max * QSA_NKV * QSA_HD * @sizeOf(u16));
        o.qsa_Vb = take(&q_cur, t_max * QSA_NKV * QSA_HD * @sizeOf(u16));
        o.qsa_q_idx = take(&q_cur, t_max * QSA_IQ * QSA_ID * @sizeOf(f32));
        o.qsa_idx_raw = take(&q_cur, t_max * QSA_ID * @sizeOf(f32));
        o.qsa_attn_h = take(&q_cur, t_max * QSA_NH * QSA_HD * @sizeOf(u16));
        o.qsa_sel_ids = take(&q_cur, t_max * QSA_CAP * @sizeOf(i32));
        const sel_scores_min: usize = 256 * @max(max_blocks, 4096) * @sizeOf(f32);
        o.qsa_sel_scores_bytes = @max(sel_scores_min, 24 << 20);
        o.qsa_sel_scores = take(&q_cur, o.qsa_sel_scores_bytes);
        const groups = (t_max + 7) / 8;
        const union_bytes = alignUp(groups * UNION_TILE_BYTES, 256);
        const parts_max = (@max(max_blocks, 4096) + PART_BLOCKS - 1) / PART_BLOCKS;
        const part_scratch = if (parts_max > 1) 256 * parts_max * PART_KMAX * @sizeOf(u64) else 0;
        o.qsa_attn_bytes = @max(union_bytes, @max(part_scratch, 16 << 20));
        o.qsa_attn = take(&q_cur, o.qsa_attn_bytes);
        o.qsa_rq_count = take(&q_cur, t_max * @sizeOf(i32));
        o.qsa_rq_pamax = take(&q_cur, t_max * QSA_NKV * @sizeOf(f32));

        // MoE overlay (100% GPU-grouped fp4_fused batch layout, zero host syncs).
        // `moe_logits`, `moe_sgate+moe_sup`, and `moe_H_f32` are all dead before `fp4_flat_dn` writes `moe_Dm`.
        var m_cur = o.region;
        const max_tk = t_max * K_USED;
        o.moe_ids = take(&m_cur, max_tk * @sizeOf(i32));
        o.moe_w = take(&m_cur, max_tk * @sizeOf(f32));
        o.moe_slot = take(&m_cur, max_tk * @sizeOf(i32));
        o.moe_src = take(&m_cur, max_tk * @sizeOf(i32));
        const grp_tiles_off = alignUp((4 * N_EXPERT + 2) * @sizeOf(i32), 16);
        const grp_bytes = grp_tiles_off + ((max_tk + 31) / 32 + N_EXPERT) * 8 + 64;
        o.moe_grp = take(&m_cur, grp_bytes);
        o.moe_tile_off = take(&m_cur, (N_EXPERT + 1) * @sizeOf(i32));
        o.moe_blk_off = take(&m_cur, (N_EXPERT + 1) * @sizeOf(i32));
        o.moe_sg = take(&m_cur, t_max * @sizeOf(f32));
        o.moe_shared = take(&m_cur, t_max * N_EMBD * @sizeOf(u16));
        o.moe_a4x = take(&m_cur, t_max * (N_EMBD / 2 + N_EMBD / 16));
        o.moe_gsx = take(&m_cur, t_max * @sizeOf(f32));
        const max_h_tiles = (max_tk + FP4_TILE_TOKENS - 1) / FP4_TILE_TOKENS + N_EXPERT;
        const a4h_bytes = max_h_tiles * ((FF_EXP + FP4_K_TILE - 1) / FP4_K_TILE) * FP4_A_STAGE;
        o.moe_a4h = take(&m_cur, a4h_bytes);
        o.moe_gsh = take(&m_cur, max_h_tiles * FP4_TILE_TOKENS * @sizeOf(f32));

        const dm_start = alignUp(m_cur, 256);
        o.moe_Dm = take(&m_cur, max_tk * N_EMBD * @sizeOf(f32));
        // Overlay short-lived MoE intermediates at the start of `moe_Dm` (strictly dead before `fp4_flat_dn`).
        var ov_cur = dm_start;
        o.moe_logits = take(&ov_cur, t_max * N_EXPERT * @sizeOf(f32));
        var sh_cur = dm_start;
        o.moe_sgate = take(&sh_cur, t_max * FF_SHARED * @sizeOf(u16));
        o.moe_sup = take(&sh_cur, t_max * FF_SHARED * @sizeOf(u16));
        var hf_cur = dm_start;
        o.moe_H_f32 = take(&hf_cur, max_tk * FF_EXP * @sizeOf(f32));
        const moe_pre_dn_end = @max(ov_cur, @max(sh_cur, hf_cur));

        // `i8_plane`, `mixed_bf`, and `mixed_h` live above GDN, QSA, and all pre-down MoE intermediates,
        // overlapping only the upper tail of `moe_Dm` (which is written strictly after they are dead).
        var tail_cur = @max(@max(g_cur, q_cur), moe_pre_dn_end);
        o.i8_plane = take(&tail_cur, alignUp(t_max * HC_DIM, 16) + t_max * @sizeOf(f32));
        o.mixed_bf = take(&tail_cur, t_max * N_EMBD * @sizeOf(u16));
        o.mixed_h = take(&tail_cur, t_max * N_EMBD * @sizeOf(u16));

        const end_max = @max(tail_cur, m_cur);
        o.region_bytes = end_max - o.region;
        o.total = alignUp(end_max, 4096);
        return o;
    }
};

// ============================================================================
// Prefill State
// ============================================================================

pub const PrefillState = struct {
    gpa: Allocator,
    kernels: PrefillKernels,
    buf: qs.Buffer,
    base: u64,
    o: PrefillOffsets,
    chunk_cap: usize,
    sms: i32,

    // Host staging buffers (pinned for direct zero-copy GPU read in PLE!)
    tok_host: []i32,
    steps_host: []i32,
    ple_rows_host: [][ce_mod.PLE_N_HEADS]u32,
    ple_emb_buf: qs.Buffer,
    ple_emb_dev: u64,
    ple_emb_host: []f32,

    pub fn init(exec: *ce_mod.CudaExecutor, cubin_dir: []const u8) !PrefillState {
        const gpa = exec.gpa;
        var kernels = try PrefillKernels.init(exec.dev, gpa, cubin_dir);
        errdefer kernels.deinit();

        const cap: usize = if (exec.vram_streamer != null) STREAMING_CHUNK_MAX else CHUNK_MAX;
        const o = PrefillOffsets.compute(cap, exec.max_blocks);
        var buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, o.total, .device_local, exec.hc);
        errdefer buf.deinit();

        // Pre-zero the small `zeros_dev` slice once so GPU kernels can zero `qsa_rq_count` and
        // `tb.cnt` inside the same CB with zero host syncs.
        {
            const z = try gpa.alloc(u8, cap * @sizeOf(i32));
            defer gpa.free(z);
            @memset(z, 0);
            try buf.copyFromHost(exec.stream, o.zeros_dev, z);
        }

        const tok_host = try gpa.alloc(i32, cap);
        errdefer gpa.free(tok_host);
        const steps_host = try gpa.alloc(i32, cap * QSA_STEP_COUNT);
        errdefer gpa.free(steps_host);
        const ple_rows_host = try gpa.alloc([ce_mod.PLE_N_HEADS]u32, cap);
        errdefer gpa.free(ple_rows_host);
        var ple_emb_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, cap * N_EMBD * @sizeOf(f32), .host_pinned, exec.hc);
        errdefer ple_emb_buf.deinit();
        const ple_emb_host = ple_emb_buf.sliceAs(f32, cap * N_EMBD).?;

        const sms: i32 = @intCast(exec.sm_count);

        return .{
            .gpa = gpa,
            .kernels = kernels,
            .buf = buf,
            .base = try cuda.bufferDeviceAddress(buf),
            .o = o,
            .chunk_cap = cap,
            .sms = sms,
            .tok_host = tok_host,
            .steps_host = steps_host,
            .ple_rows_host = ple_rows_host,
            .ple_emb_buf = ple_emb_buf,
            .ple_emb_dev = try cuda.bufferDeviceAddress(ple_emb_buf),
            .ple_emb_host = ple_emb_host,
        };
    }

    pub fn deinit(self: *PrefillState) void {
        self.ple_emb_buf.deinit();
        self.gpa.free(self.ple_rows_host);
        self.gpa.free(self.steps_host);
        self.gpa.free(self.tok_host);
        self.buf.deinit();
        self.kernels.deinit();
    }

    pub const ScratchView = struct {
        buf: qs.Buffer,
        base: u64,
        total: usize,
        tok_dev: usize,
        region: usize,
        region_bytes: usize,
        sms: i32,
    };

    pub fn scratchView(self: *const PrefillState) ScratchView {
        return .{
            .buf = self.buf,
            .base = self.base,
            .total = self.o.total,
            .tok_dev = self.o.tok_dev,
            .region = self.o.region,
            .region_bytes = self.o.region_bytes,
            .sms = self.sms,
        };
    }

    inline fn ptr(self: *const PrefillState, off: usize) u64 {
        return self.base + off;
    }

    inline fn planeScales(self: *const PrefillState, rows: usize, cols: usize) u64 {
        return self.ptr(self.o.i8_plane) + PrefillOffsets.alignUp(rows * cols, 16);
    }

    fn tmap2d(
        exec: *ce_mod.CudaExecutor,
        buf: qs.Buffer,
        byte_offset: usize,
        rows: usize,
        cols: usize,
        box_rows: u32,
        box_cols: u32,
        swizzle: c_int,
        l2_promo: c_int,
    ) !TmaDesc64 {
        const tm = try cuda.encodeTensorMap2DEx(
            exec.dev,
            cuda.CU_TENSOR_MAP_DATA_TYPE_UINT8,
            buf,
            byte_offset,
            @intCast(cols),
            @intCast(rows),
            @intCast(cols),
            box_cols,
            box_rows,
            swizzle,
            l2_promo,
        );
        return .{ .w = tm.opaque_words };
    }

    // ------------------------------------------------------------------------
    // Kernel Launch Helpers
    // ------------------------------------------------------------------------

    fn encodeFp8Down(
        self: *const PrefillState,
        exec: *ce_mod.CudaExecutor,
        ce: PrefillEnc,
        w_codes: u64,
        w_scales: u64,
        T: usize,
    ) !void {
        const rows: usize = HC_LR; // 256
        const k: usize = HC_DIM; // 8192
        const x_addr = self.ptr(self.o.i8_plane);
        const xs_addr = self.planeScales(T, k);
        const out_addr = self.ptr(self.o.lo);

        const bt: u32 = if (T <= 32) 32 else 64;
        const br: u32 = if (T <= 32) 64 else 128;
        const threads: u32 = if (T <= 32) 96 else if (T <= 256) 288 else 160;
        const smem: u32 = if (T <= 32) 36912 else if (T <= 256) 73776 else 49184;
        const full = (T % bt) == 0;
        const pipe = if (T <= 32)
            (if (full) self.kernels.fp8_thin_f else self.kernels.fp8_thin_p)
        else if (T <= 256)
            (if (full) self.kernels.fp8_mid_f else self.kernels.fp8_mid_p)
        else
            (if (full) self.kernels.fp8_narrow_f else self.kernels.fp8_narrow_p);

        const hc_fp8_base = try cuda.bufferDeviceAddress(exec.hc_fp8_buf);
        const desc: Fp8TmaDescriptors = .{
            .activation = try tmap2d(exec, self.buf, self.o.i8_plane, T, k, bt, 128, cuda.CU_TENSOR_MAP_SWIZZLE_128B, cuda.CU_TENSOR_MAP_L2_PROMOTION_NONE),
            .weight = try tmap2d(exec, exec.hc_fp8_buf, @intCast(w_codes - hc_fp8_base), rows, k, br, 128, cuda.CU_TENSOR_MAP_SWIZZLE_128B, cuda.CU_TENSOR_MAP_L2_PROMOTION_NONE),
        };
        const ops: Fp8A8Operands = .{
            .x = x_addr,
            .x_scales = xs_addr,
            .codes = w_codes,
            .scales = w_scales,
            .rows = @intCast(rows),
            .k = @intCast(k),
            .tokens = @intCast(T),
        };
        const out: LinearF32Output = .{ .data = out_addr, .rows = @intCast(rows) };
        const dummy: u8 = 0;
        const tok_off: i32 = 0;
        const count: i32 = @intCast(T);
        const plan: Fp8TmaSplitKPlan = .{ .full_tiles = @intCast((rows / br) * ((T + bt - 1) / bt)), .tail_tiles = 0, .split_ctas = 0 };
        const partials: u64 = 0;

        try ce.bind(pipe);
        try ce.setShared(smem);
        try ce.setVal(&desc, 0);
        try ce.setVal(&ops, 1);
        try ce.setVal(&out, 2);
        try ce.setVal(&dummy, 3);
        try ce.setVal(&dummy, 4);
        try ce.setVal(&tok_off, 5);
        try ce.setVal(&count, 6);
        try ce.setVal(&plan, 7);
        try ce.setVal(&partials, 8);
        try ce.launch(.{ @intCast((rows / br) * ((T + bt - 1) / bt)), 1, 1 }, .{ threads, 1, 1 });
    }

    fn encodeGrUpMix(
        self: *const PrefillState,
        ce: PrefillEnc,
        w_up_codes: u64,
        w_up_scales: u64,
        w_norm: u64,
        mixed_bf: u64,
        T: usize,
    ) !void {
        const lo_addr = self.ptr(self.o.lo);
        const lq_addr = self.ptr(self.o.i8_plane);
        const ls_addr = self.planeScales(T, HC_LR);
        const T_i64: i64 = @intCast(T);

        try ce.bind(self.kernels.gr_silu_q);
        try ce.setVal(&lo_addr, 0);
        try ce.setVal(&lq_addr, 1);
        try ce.setVal(&ls_addr, 2);
        try ce.setVal(&T_i64, 3);
        try ce.launch(.{ @intCast((T + 7) / 8), 1, 1 }, .{ 256, 1, 1 });

        const r_addr = self.ptr(self.o.R);
        const grs_addr = self.ptr(self.o.grs);
        const mixed32: u64 = 0;
        const mixed_h = self.ptr(self.o.mixed_h);

        try ce.bind(self.kernels.gr_up_mix_q);
        try ce.setShared(UM_SMEM);
        try ce.setVal(&lq_addr, 0);
        try ce.setVal(&ls_addr, 1);
        try ce.setVal(&w_up_codes, 2);
        try ce.setVal(&w_up_scales, 3);
        try ce.setVal(&r_addr, 4);
        try ce.setVal(&grs_addr, 5);
        try ce.setVal(&w_norm, 6);
        try ce.setVal(&mixed32, 7);
        try ce.setVal(&mixed_bf, 8);
        try ce.setVal(&mixed_h, 9);
        try ce.setVal(&T_i64, 10);
        try ce.launch(.{ @intCast(N_EMBD / 32), @intCast((T + 127) / 128), 1 }, .{ 256, 1, 1 });
    }

    fn encodeHcRead(
        self: *const PrefillState,
        ce: PrefillEnc,
        write_prev: bool,
        w_norm: u64,
        w_inj: u64,
        T: usize,
    ) !void {
        const r_addr = self.ptr(self.o.R);
        const bo_addr: u64 = if (write_prev) self.ptr(self.o.bo) else 0;
        const inj_addr = self.ptr(self.o.inj);
        const eps: f32 = RMS_EPS;
        const grs_addr = self.ptr(self.o.grs);
        const xn16: u64 = 0;
        const xq_addr = self.ptr(self.o.i8_plane);
        const xs_addr = self.planeScales(T, HC_DIM);
        const cb: HcCombine = .{};

        try ce.bind(if (write_prev) self.kernels.hc_read_wr else self.kernels.hc_read_nowr);
        try ce.setVal(&r_addr, 0);
        try ce.setVal(&bo_addr, 1);
        try ce.setVal(&inj_addr, 2);
        try ce.setVal(&w_norm, 3);
        try ce.setVal(&w_inj, 4);
        try ce.setVal(&eps, 5);
        try ce.setVal(&grs_addr, 6);
        try ce.setVal(&xn16, 7);
        try ce.setVal(&xq_addr, 8);
        try ce.setVal(&xs_addr, 9);
        try ce.setVal(&cb, 10);
        try ce.launch(.{ @intCast(T), 1, 1 }, .{ 1024, 1, 1 });
    }

    fn encodeI8QuantF16(self: *const PrefillState, ce: PrefillEnc, x_addr: u64, T: usize, cols: usize) !void {
        const cols_i64: i64 = @intCast(cols);
        const codes_addr = self.ptr(self.o.i8_plane);
        const scales_addr = self.planeScales(T, cols);
        try ce.bind(self.kernels.i8_quant_f16);
        try ce.setVal(&x_addr, 0);
        try ce.setVal(&cols_i64, 1);
        try ce.setVal(&cols_i64, 2);
        try ce.setVal(&codes_addr, 3);
        try ce.setVal(&scales_addr, 4);
        try ce.launch(.{ @intCast(T), 1, 1 }, .{ 256, 1, 1 });
    }

    const I8SegmentSpec = struct {
        w: u64,
        s: u64,
        rows: usize,
        dst: u64,
    };

    fn encodeI8Gemm(
        self: *const PrefillState,
        exec: *ce_mod.CudaExecutor,
        ce: PrefillEnc,
        segs: []const I8SegmentSpec,
        w_cols: usize,
        T: usize,
        epi_bf16: bool,
    ) !void {
        const epi: i32 = if (epi_bf16) 2 else 0; // Store=0, Add=1, StoreBF16=2
        const act_addr = self.ptr(self.o.i8_plane);
        const act_scales = self.planeScales(T, w_cols);

        if (T <= 8) {
            var p: I8Args = .{};
            var total_rows: usize = 0;
            for (segs, 0..) |sg, i| {
                p.tm[1 + i].w[0] = sg.w;
                p.seg[i] = .{
                    .scale = sg.s,
                    .dst = sg.dst,
                    .ld = @intCast(sg.rows),
                    .rows = @intCast(sg.rows),
                };
                total_rows += sg.rows;
            }
            p.a_scale = act_scales;
            p.nseg = @intCast(segs.len);
            p.ntok = @intCast(T);
            p.epi = epi;
            const pipe = if (T == 1)
                self.kernels.i8_gemv_1
            else if (T == 2)
                self.kernels.i8_gemv_2
            else if (T <= 4)
                self.kernels.i8_gemv_4
            else
                self.kernels.i8_gemv_8;
            const k_i64: i64 = @intCast(w_cols);
            try ce.bind(pipe);
            try ce.setVal(&p, 0);
            try ce.setVal(&act_addr, 1);
            try ce.setVal(&k_i64, 2);
            try ce.launch(.{ @intCast((total_rows + 7) / 8), 1, 1 }, .{ 256, 1, 1 });
            return;
        }

        // Select tile schedule matching i8_gemm.cu::plan_of (ws_bytes = 0)
        var bt: u32 = 128;
        var br: u32 = 256;
        var nt: u32 = 288;
        var smem: u32 = I8_SMEM_BIG;
        var pipe = self.kernels.i8_gemm_big;
        var persist = false;

        if (T <= 32) {
            bt = 32;
            br = 128;
            nt = 160;
            smem = I8_SMEM_TINY;
            pipe = self.kernels.i8_gemm_tiny;
        } else if (T < 128) {
            bt = 64;
            br = 128;
            nt = 288;
            smem = I8_SMEM_SMALL;
            pipe = self.kernels.i8_gemm_small;
        } else {
            const sms: usize = @intCast(self.sms);
            var r_big: usize = 0;
            var r_mid: usize = 0;
            for (segs) |sg| {
                r_big += (sg.rows + 255) / 256;
                r_mid += (sg.rows + 127) / 128;
            }
            const tok_tiles = (T + 127) / 128;
            const t_big = r_big * tok_tiles;
            const t_mid = r_mid * tok_tiles;
            const w_big: f64 = @floatFromInt((t_big + sms - 1) / sms);
            const w_mid: f64 = @floatFromInt((t_mid + sms - 1) / sms);
            if (0.77 * w_mid < w_big) {
                bt = 128;
                br = 128;
                nt = 288;
                smem = I8_SMEM_MID;
                pipe = self.kernels.i8_gemm_mid;
            } else {
                persist = t_big > sms;
            }
        }

        var p: I8Args = .{};
        const dense_i8_base = try cuda.bufferDeviceAddress(exec.dense_i8_buf);
        p.tm[0] = try tmap2d(exec, self.buf, self.o.i8_plane, T, w_cols, bt, I8_BK, cuda.CU_TENSOR_MAP_SWIZZLE_128B, cuda.CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        var r_tiles: i32 = 0;
        const elem_sz: usize = if (epi_bf16) 2 else 4;
        for (segs, 0..) |sg, i| {
            p.tm[1 + i] = try tmap2d(exec, exec.dense_i8_buf, @intCast(sg.w - dense_i8_base), sg.rows, w_cols, br, I8_BK, cuda.CU_TENSOR_MAP_SWIZZLE_128B, cuda.CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            const wide: i32 = if ((sg.dst & 15) == 0 and (sg.rows * elem_sz) % 16 == 0) 1 else 0;
            p.seg[i] = .{
                .scale = sg.s,
                .dst = sg.dst,
                .ld = @intCast(sg.rows),
                .rows = @intCast(sg.rows),
                .tile0 = r_tiles,
                .part_off = p.part_ld,
                .wide = wide,
                .planes = 0,
            };
            r_tiles += @intCast((sg.rows + br - 1) / br);
            p.part_ld += @intCast(sg.rows);
        }
        p.a_scale = act_scales;
        p.nseg = @intCast(segs.len);
        p.ntok = @intCast(T);
        p.tok_tiles = @intCast((T + bt - 1) / bt);
        p.group = @min(4, p.tok_tiles); // L2 >= 64 MiB -> 4 token tiles per raster group
        p.k_tiles = @intCast(w_cols / I8_BK);
        p.epi = epi;
        p.tiles = r_tiles * p.tok_tiles;
        p.splits = 1;
        p.persist = if (persist) 1 else 0;

        const grid_x: u32 = if (persist) @intCast(@min(p.tiles, self.sms)) else @intCast(p.tiles);
        try ce.bind(pipe);
        try ce.setShared(smem);
        try ce.setVal(&p, 0);
        try ce.launch(.{ grid_x, 1, 1 }, .{ nt, 1, 1 });
    }

    fn encodeThinBf16(
        self: *const PrefillState,
        ce: PrefillEnc,
        x_addr: u64,
        W: []const u64,
        Y: []const u64,
        N: []const i32,
        ldy: []const i64,
        T: usize,
        K: usize,
    ) !void {
        var sg: ThinSegs = .{};
        sg.n = @intCast(W.len);
        var tile_acc: i32 = 0;
        for (0..W.len) |i| {
            sg.W[i] = W[i];
            sg.Y[i] = Y[i];
            sg.N[i] = N[i];
            sg.tile0[i] = tile_acc;
            sg.ldy[i] = ldy[i];
            tile_acc += @divTrunc(N[i] + 63, 64);
        }
        sg.tile0[W.len] = tile_acc;

        const T_i32: i32 = @intCast(T);
        const K_i32: i32 = @intCast(K);
        const beta: f32 = 0.0;
        try ce.bind(self.kernels.thin_bf16);
        try ce.setShared(THIN_SMEM);
        try ce.setVal(&x_addr, 0);
        try ce.setVal(&sg, 1);
        try ce.setVal(&T_i32, 2);
        try ce.setVal(&K_i32, 3);
        try ce.setVal(&beta, 4);
        try ce.launch(.{ @intCast(tile_acc), @intCast((T + 63) / 64), 1 }, .{ 128, 1, 1 });
    }

    fn encodeRWiden(self: *const PrefillState, ce: PrefillEnc, n: usize) !void {
        const r_addr = self.ptr(self.o.R);
        try ce.bind(self.kernels.r_widen);
        var b: usize = n;
        while (b > 1) {
            const half = (b + 1) / 2;
            const a_i64: i64 = @intCast(half);
            const b_i64: i64 = @intCast(b);
            try ce.setVal(&r_addr, 0);
            try ce.setVal(&a_i64, 1);
            try ce.setVal(&b_i64, 2);
            try ce.launch(.{ @intCast((b - half + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
            b = half;
        }
        const z0: i64 = 0;
        const z1: i64 = 1;
        try ce.setVal(&r_addr, 0);
        try ce.setVal(&z0, 1);
        try ce.setVal(&z1, 2);
        try ce.launch(.{ 1, 1, 1 }, .{ 1, 1, 1 });
    }

    fn encodeRNarrow(self: *const PrefillState, ce: PrefillEnc, n: usize) !void {
        const r_addr = self.ptr(self.o.R);
        try ce.bind(self.kernels.r_narrow);
        const z0: i64 = 0;
        const z1: i64 = 1;
        try ce.setVal(&r_addr, 0);
        try ce.setVal(&z0, 1);
        try ce.setVal(&z1, 2);
        try ce.launch(.{ 1, 1, 1 }, .{ 1, 1, 1 });
        var a: usize = 1;
        while (a < n) {
            const b = @min(2 * a, n);
            const a_i64: i64 = @intCast(a);
            const b_i64: i64 = @intCast(b);
            try ce.setVal(&r_addr, 0);
            try ce.setVal(&a_i64, 1);
            try ce.setVal(&b_i64, 2);
            try ce.launch(.{ @intCast((b - a + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
            a *= 2;
        }
    }

    fn encodePleBatch(self: *const PrefillState, exec: *ce_mod.CudaExecutor, ce: PrefillEnc, T: usize, slot: usize) !void {
        try self.encodeRWiden(ce, T * HC_DIM);

        const pa = &exec.ple_addrs;
        const ple_hist = exec.slot_states[slot].ple_hist_base;
        const sb_max: usize = 1024;
        const gate_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(N_EMBD)));
        const ylo_zero: u64 = 0;

        var s0: usize = 0;
        while (s0 < T) {
            const nb = @min(sb_max, T - s0);
            // Leave the widened FP32 `o.R` overflow area (`chunk_cap * HC_DIM * 2`) untouched.
            var cur = self.o.region + self.chunk_cap * HC_DIM * @sizeOf(u16);
            const key_addr = self.ptr(PrefillOffsets.take(&cur, nb * HC_DIM * @sizeOf(f32)));
            const qn_addr = self.ptr(PrefillOffsets.take(&cur, nb * HC_DIM * @sizeOf(f32)));
            const val_addr = self.ptr(PrefillOffsets.take(&cur, nb * N_EMBD * @sizeOf(f32)));
            const gate_addr = self.ptr(PrefillOffsets.take(&cur, nb * HC * @sizeOf(f32)));
            const e16_addr = self.ptr(PrefillOffsets.take(&cur, nb * N_EMBD * @sizeOf(u16)));

            const emb_addr = self.ple_emb_dev + s0 * N_EMBD * @sizeOf(f32);
            const n_elems: i64 = @intCast(nb * N_EMBD);
            try ce.bind(self.kernels.to_bf16);
            try ce.setVal(&emb_addr, 0);
            try ce.setVal(&e16_addr, 1);
            try ce.setVal(&ylo_zero, 2);
            try ce.setVal(&n_elems, 3);
            try ce.launch(.{ @intCast(@min((nb * N_EMBD + 255) / 256, 4096)), 1, 1 }, .{ 256, 1, 1 });

            // key[nb, 8192] and val[nb, 2048] via fused 2-segment BF16 MMA thin_kernel
            try self.encodeThinBf16(
                ce,
                e16_addr,
                &.{ pa.key_bf16, pa.value_bf16 },
                &.{ key_addr, val_addr },
                &.{ HC_DIM, N_EMBD },
                &.{ HC_DIM, N_EMBD },
                nb,
                N_EMBD,
            );

            const hid_addr = self.ptr(self.o.R) + s0 * HC_DIM * @sizeOf(f32);
            const rows_u32: u32 = @intCast(nb * HC);
            const nb_i32: i32 = @intCast(nb);

            try ce.bind(self.kernels.ple_gate_norm);
            try ce.setVal(&key_addr, 0);
            try ce.setVal(&hid_addr, 1);
            try ce.setVal(&pa.norm_key, 2);
            try ce.setVal(&pa.norm_query, 3);
            try ce.setVal(&gate_addr, 4);
            try ce.setVal(&gate_scale, 5);
            try ce.launch(.{ rows_u32, 1, 1 }, .{ 1024, 1, 1 });

            try ce.bind(self.kernels.ple_rms_gated);
            try ce.setVal(&val_addr, 0);
            try ce.setVal(&gate_addr, 1);
            try ce.setVal(&pa.norm_conv, 2);
            try ce.setVal(&qn_addr, 3);
            try ce.launch(.{ rows_u32, 1, 1 }, .{ 1024, 1, 1 });

            try ce.bind(self.kernels.ple_conv_batch);
            try ce.setVal(&ple_hist, 0);
            try ce.setVal(&qn_addr, 1);
            try ce.setVal(&pa.conv1d_f16, 2);
            try ce.setVal(&hid_addr, 3);
            try ce.setVal(&val_addr, 4);
            try ce.setVal(&gate_addr, 5);
            try ce.setVal(&nb_i32, 6);
            try ce.launch(.{ @intCast((nb * HC_DIM + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

            try ce.bind(self.kernels.ple_hist_batch);
            try ce.setVal(&ple_hist, 0);
            try ce.setVal(&qn_addr, 1);
            try ce.setVal(&nb_i32, 2);
            try ce.launch(.{ @intCast(HC_DIM / 256), 1, 1 }, .{ 256, 1, 1 });

            s0 += nb;
        }

        try self.encodeRNarrow(ce, T * HC_DIM);
    }

    fn encodeGdnHalf(
        self: *const PrefillState,
        exec: *ce_mod.CudaExecutor,
        ce: PrefillEnc,
        la: *const ce_mod.LayerAddrs,
        T: usize,
        slot: usize,
    ) !void {
        const gdn_base = exec.slot_states[slot].gdn_base;
        const state_addr = gdn_base + @as(u64, la.gdn_idx) * GDN_STATE_BYTES;
        const hist_addr = state_addr + GDN_S * GDN_ZV * @sizeOf(f32);
        const qkv_addr = self.ptr(self.o.gdn_qkv);
        const z_addr = self.ptr(self.o.gdn_z);
        const y_addr = self.ptr(self.o.gdn_y);
        const ab_addr = self.ptr(self.o.gdn_ab);
        const gate_addr = self.ptr(self.o.gdn_gate);
        const beta_addr = self.ptr(self.o.gdn_beta);
        const work_addr = self.ptr(self.o.gdn_work);

        try self.encodeI8QuantF16(ce, self.ptr(self.o.mixed_h), T, N_EMBD);
        try self.encodeI8Gemm(exec, ce, &.{
            .{ .w = la.attn_qkv, .s = la.attn_qkv_s, .rows = GDN_C, .dst = qkv_addr },
            .{ .w = la.attn_gate, .s = la.attn_gate_s, .rows = GDN_ZV, .dst = z_addr },
        }, N_EMBD, T, true);

        try self.encodeThinBf16(
            ce,
            self.ptr(self.o.mixed_bf),
            &.{ la.ssm_alpha, la.ssm_beta },
            &.{ ab_addr, ab_addr + GDN_HV * @sizeOf(f32) },
            &.{ GDN_HV, GDN_HV },
            &.{ 2 * GDN_HV, 2 * GDN_HV },
            T,
            N_EMBD,
        );

        const T_i64: i64 = @intCast(T);
        const T_i32: i32 = @intCast(T);
        try ce.bind(self.kernels.gdn_gates);
        try ce.setVal(&ab_addr, 0);
        try ce.setVal(&la.ssm_dt_bias, 1);
        try ce.setVal(&la.ssm_a, 2);
        try ce.setVal(&gate_addr, 3);
        try ce.setVal(&beta_addr, 4);
        try ce.setVal(&T_i64, 5);
        try ce.launch(.{ @intCast((T * GDN_HV + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

        const chunks = (T + 15) / 16;
        const qk_addr = work_addr;
        const ctl_addr = work_addr + GDN_HK * chunks * 8192;
        const eps: f32 = RMS_EPS;

        try ce.bind(self.kernels.gdn_prepare);
        try ce.setVal(&hist_addr, 0);
        try ce.setVal(&qkv_addr, 1);
        try ce.setVal(&la.ssm_conv1d, 2);
        try ce.setVal(&gate_addr, 3);
        try ce.setVal(&beta_addr, 4);
        try ce.setVal(&eps, 5);
        try ce.setVal(&T_i32, 6);
        try ce.setVal(&qk_addr, 7);
        try ce.setVal(&ctl_addr, 8);
        try ce.launch(.{ @intCast(GDN_HK * chunks), 1, 1 }, .{ 256, 1, 1 });

        try ce.bind(self.kernels.gdn_chunk);
        try ce.setShared(GDN_CHUNK_SMEM);
        try ce.setVal(&state_addr, 0);
        try ce.setVal(&hist_addr, 1);
        try ce.setVal(&qkv_addr, 2);
        try ce.setVal(&la.ssm_conv1d, 3);
        try ce.setVal(&qk_addr, 4);
        try ce.setVal(&ctl_addr, 5);
        try ce.setVal(&y_addr, 6);
        try ce.setVal(&T_i32, 7);
        try ce.launch(.{ @intCast(GDN_HV * (GDN_S / 32)), 1, 1 }, .{ 160, 1, 1 });

        try ce.bind(self.kernels.gdn_conv_hist);
        try ce.setVal(&hist_addr, 0);
        try ce.setVal(&qkv_addr, 1);
        try ce.setVal(&T_i64, 2);
        try ce.launch(.{ @intCast(GDN_C / 128), 1, 1 }, .{ 128, 1, 1 });

        const plane_codes = self.ptr(self.o.i8_plane);
        const plane_scales = self.planeScales(T, GDN_ZV);
        const zero64: u64 = 0;
        const gate_act: i32 = 0; // GdnGate::Sigmoid
        try ce.bind(self.kernels.gdn_out_norm);
        try ce.setVal(&z_addr, 0);
        try ce.setVal(&la.ssm_norm, 1);
        try ce.setVal(&eps, 2);
        try ce.setVal(&y_addr, 3);
        try ce.setVal(&plane_codes, 4);
        try ce.setVal(&plane_scales, 5);
        try ce.setVal(&zero64, 6);
        try ce.setVal(&zero64, 7);
        try ce.setVal(&zero64, 8);
        try ce.setVal(&zero64, 9);
        try ce.setVal(&gate_act, 10);
        try ce.setVal(&zero64, 11);
        try ce.setVal(&zero64, 12);
        try ce.launch(.{ @intCast(T), 1, 1 }, .{ 512, 1, 1 });

        try self.encodeI8Gemm(exec, ce, &.{
            .{ .w = la.ssm_out, .s = la.ssm_out_s, .rows = N_EMBD, .dst = self.ptr(self.o.bo) },
        }, GDN_ZV, T, true);
    }

    fn encodeNormRope(
        self: *const PrefillState,
        ce: PrefillEnc,
        is_bf16: bool,
        src: u64,
        s_ld: i64,
        s_hs: i64,
        dst: u64,
        d_ld: i64,
        d_hs: i64,
        w: u64,
        T: usize,
        heads: i64,
        dim: i32,
        pos0: i64,
    ) !void {
        const rope: ce_mod.RopeArgs = .{};
        const rt: RopeTab = .{};
        const eps: f32 = RMS_EPS;
        const rows: u32 = @intCast(T * @as(usize, @intCast(heads)));
        try ce.bind(if (is_bf16) self.kernels.norm_rope_bf16 else self.kernels.norm_rope_f32);
        try ce.setVal(&src, 0);
        try ce.setVal(&s_ld, 1);
        try ce.setVal(&s_hs, 2);
        try ce.setVal(&dst, 3);
        try ce.setVal(&d_ld, 4);
        try ce.setVal(&d_hs, 5);
        try ce.setVal(&w, 6);
        try ce.setVal(&heads, 7);
        try ce.setVal(&eps, 8);
        try ce.setVal(&pos0, 9);
        try ce.setVal(&rope.theta_scale, 10);
        try ce.setVal(&rope.freq_scale, 11);
        try ce.setVal(&rope.corr_low, 12);
        try ce.setVal(&rope.corr_high, 13);
        try ce.setVal(&rope.ext_factor, 14);
        try ce.setVal(&rope.mscale, 15);
        try ce.setVal(&rope.mtab, 16);
        try ce.setVal(&rt, 17);
        try ce.setVal(&dim, 18);
        try ce.setVal(&rows, 19);
        try ce.launch(.{ 1 + (rows - 1) / 4, 1, 1 }, .{ 128, 1, 1 });
    }

    fn encodeQsaHalfNoZero(
        self: *const PrefillState,
        exec: *ce_mod.CudaExecutor,
        ce: PrefillEnc,
        la: *const ce_mod.LayerAddrs,
        T: usize,
        pos0: usize,
        slot: usize,
    ) !void {
        const st = &exec.slot_states[slot].qsa_states[la.qsa_idx];
        const page_table = try cuda.bufferDeviceAddress(exec.qsa_page_table_buf);
        const Qfb = self.ptr(self.o.qsa_Qfb);
        const qb = self.ptr(self.o.qsa_qb);
        const Kb = self.ptr(self.o.qsa_Kb);
        const Vb = self.ptr(self.o.qsa_Vb);
        const q_idx = self.ptr(self.o.qsa_q_idx);
        const idx_raw = self.ptr(self.o.qsa_idx_raw);
        const attn_h = self.ptr(self.o.qsa_attn_h);
        const sel_ids = self.ptr(self.o.qsa_sel_ids);
        const sel_scores = self.ptr(self.o.qsa_sel_scores);
        const attn_scratch = self.ptr(self.o.qsa_attn);
        const steps_dev = self.ptr(self.o.steps_dev);

        try self.encodeI8QuantF16(ce, self.ptr(self.o.mixed_h), T, N_EMBD);
        try self.encodeI8Gemm(exec, ce, &.{
            .{ .w = la.attn_q, .s = la.attn_q_s, .rows = QSA_NH * 2 * QSA_HD, .dst = Qfb },
            .{ .w = la.attn_k, .s = la.attn_k_s, .rows = QSA_NKV * QSA_HD, .dst = Kb },
            .{ .w = la.attn_v, .s = la.attn_v_s, .rows = QSA_NKV * QSA_HD, .dst = Vb },
        }, N_EMBD, T, true);

        if (la.idx_q_i8_w != 0 and la.idx_k_i8_w != 0) {
            try self.encodeI8Gemm(exec, ce, &.{
                .{ .w = la.idx_q_i8_w, .s = la.idx_q_i8_s, .rows = QSA_IQ * QSA_ID, .dst = q_idx },
                .{ .w = la.idx_k_i8_w, .s = la.idx_k_i8_s, .rows = QSA_ID, .dst = idx_raw },
            }, N_EMBD, T, false);
        } else {
            try self.encodeThinBf16(
                ce,
                self.ptr(self.o.mixed_bf),
                &.{ la.idx_k_proj, la.idx_q_proj },
                &.{ idx_raw, q_idx },
                &.{ QSA_ID, QSA_IQ * QSA_ID },
                &.{ QSA_ID, QSA_IQ * QSA_ID },
                T,
                N_EMBD,
            );
        }

        const p0_i64: i64 = @intCast(pos0);
        try self.encodeNormRope(ce, true, Kb, QSA_NKV * QSA_HD, QSA_HD, Kb, QSA_NKV * QSA_HD, QSA_HD, la.attn_k_norm, T, QSA_NKV, QSA_HD, p0_i64);

        {
            const ps_i64: i64 = QSA_PAGE_SIZE;
            const zero64: u64 = 0;
            const empty_host: ce_mod.KvHostPools = .{};
            const nkv_i32: i32 = QSA_NKV;
            try ce.bind(self.kernels.kv_append_bf16);
            try ce.setVal(&Kb, 0);
            try ce.setVal(&Vb, 1);
            try ce.setVal(&p0_i64, 2);
            try ce.setVal(&page_table, 3);
            try ce.setVal(&ps_i64, 4);
            try ce.setVal(&zero64, 5);
            try ce.setVal(&zero64, 6);
            try ce.setVal(&st.k_q, 7);
            try ce.setVal(&st.v_q, 8);
            try ce.setVal(&st.k_scale, 9);
            try ce.setVal(&st.v_scale, 10);
            try ce.setVal(&empty_host, 11);
            try ce.setVal(&empty_host, 12);
            try ce.setVal(&nkv_i32, 13);
            try ce.launch(.{ @intCast(T), QSA_NKV, 8 }, .{ 64, 1, 1 });
        }

        try self.encodeNormRope(ce, true, Qfb, QSA_NH * 2 * QSA_HD, 2 * QSA_HD, qb, QSA_NH * QSA_HD, QSA_HD, la.attn_q_norm, T, QSA_NH, QSA_HD, p0_i64);
        try self.encodeNormRope(ce, false, q_idx, QSA_IQ * QSA_ID, QSA_ID, q_idx, QSA_IQ * QSA_ID, QSA_ID, la.idx_q_norm, T, QSA_IQ, QSA_ID, p0_i64);

        {
            const rope: ce_mod.RopeArgs = .{};
            const rt: RopeTab = .{};
            const eps: f32 = RMS_EPS;
            const n_i64: i64 = @intCast(T);
            const pos_base: i32 = 0;
            const pstride: i32 = QSA_ID;

            if (pos0 == 0) {
                try ce.bind(self.kernels.idx_append_first);
                try ce.setVal(&idx_raw, 0);
                try ce.setVal(&la.idx_k_norm, 1);
                try ce.setVal(&eps, 2);
                try ce.setVal(&st.idx_dead, 3);
                try ce.setVal(&st.idx_pooled, 4);
                try ce.setVal(&rope.theta_scale, 5);
                try ce.setVal(&rope.freq_scale, 6);
                try ce.setVal(&rope.corr_low, 7);
                try ce.setVal(&rope.corr_high, 8);
                try ce.setVal(&rope.ext_factor, 9);
                try ce.setVal(&rope.mscale, 10);
                try ce.setVal(&rope.mtab, 11);
                try ce.setVal(&rt, 12);
                try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            }

            const first_blk: i64 = if (p0_i64 <= 3) 0 else @divTrunc(p0_i64, 4);
            const hi_blk: i64 = if (p0_i64 + n_i64 - 1 >= 3) @divTrunc(p0_i64 + n_i64 - 4, 4) else -1;
            if (hi_blk >= first_blk) {
                try ce.bind(self.kernels.idx_append_blocks);
                try ce.setVal(&idx_raw, 0);
                try ce.setVal(&n_i64, 1);
                try ce.setVal(&p0_i64, 2);
                try ce.setVal(&pos_base, 3);
                try ce.setVal(&la.idx_k_norm, 4);
                try ce.setVal(&eps, 5);
                try ce.setVal(&st.idx_tail, 6);
                try ce.setVal(&st.idx_dead, 7);
                try ce.setVal(&st.idx_pooled, 8);
                try ce.setVal(&pstride, 9);
                try ce.setVal(&st.idx_block_pos, 10);
                try ce.setVal(&first_blk, 11);
                try ce.setVal(&hi_blk, 12);
                try ce.setVal(&rope.theta_scale, 13);
                try ce.setVal(&rope.freq_scale, 14);
                try ce.setVal(&rope.corr_low, 15);
                try ce.setVal(&rope.corr_high, 16);
                try ce.setVal(&rope.ext_factor, 17);
                try ce.setVal(&rope.mscale, 18);
                try ce.setVal(&rope.mtab, 19);
                try ce.setVal(&rt, 20);
                try ce.launch(.{ @intCast(hi_blk - first_blk + 1), 1, 1 }, .{ 256, 1, 1 });
            }

            try ce.bind(self.kernels.idx_append_tail);
            try ce.setVal(&idx_raw, 0);
            try ce.setVal(&n_i64, 1);
            try ce.setVal(&p0_i64, 2);
            try ce.setVal(&st.idx_tail, 3);
            try ce.launch(.{ QSA_IDX_BLOCK - 1, 1, 1 }, .{ QSA_ID, 1, 1 });
        }

        {
            const last_nbid: usize = @intCast(self.steps_host[(T - 1) * QSA_STEP_COUNT + 2]);
            const cols: usize = @min(exec.max_blocks, ((last_nbid + 2 + 63) / 64) * 64);
            const sel_stride: usize = @max(cols, 64);
            const max_rows_by_buf = self.o.qsa_sel_scores_bytes / (sel_stride * @sizeOf(f32));
            const win_raw = (max_rows_by_buf / 256) * 256;
            const sel_win: usize = if (win_raw >= 256) @min(win_raw, 4096) else @min(max_rows_by_buf, 256);

            var t0: usize = 0;
            while (t0 < T) {
                const nb = @min(sel_win, T - t0);
                const steps0 = steps_dev + t0 * QSA_STEP_COUNT * @sizeOf(i32);
                const q_idx0 = q_idx + t0 * QSA_IQ * QSA_ID * @sizeOf(f32);
                const active: usize = @intCast(self.steps_host[(t0 + nb - 1) * QSA_STEP_COUNT + 2] + 1);
                const reach: usize = @min(active, sel_stride);

                const tiles = (nb + 31) / 32;
                const stages = (reach + 31) / 32;
                var stripes = (4 * @as(usize, @intCast(self.sms)) + tiles - 1) / tiles;
                if (stripes > stages / 8) stripes = stages / 8;
                if (stripes < 1) stripes = 1;

                const ps_i64: i64 = QSA_ID;
                const nb_i64: i64 = @intCast(nb);
                const stride_i64: i64 = @intCast(sel_stride);
                const reach_i64: i64 = @intCast(reach);

                try ce.bind(self.kernels.block_scores_bf16);
                try ce.setShared(BF_SCORE_SMEM);
                try ce.setVal(&st.idx_pooled, 0);
                try ce.setVal(&ps_i64, 1);
                try ce.setVal(&q_idx0, 2);
                try ce.setVal(&steps0, 3);
                try ce.setVal(&nb_i64, 4);
                try ce.setVal(&stride_i64, 5);
                try ce.setVal(&reach_i64, 6);
                try ce.setVal(&sel_scores, 7);
                try ce.launch(.{ @intCast(stripes), @intCast(tiles), 1 }, .{ 256, 1, 1 });

                try ce.bind(self.kernels.block_scores_tail);
                try ce.setVal(&st.idx_dead, 0);
                try ce.setVal(&q_idx0, 1);
                try ce.setVal(&steps0, 2);
                try ce.setVal(&stride_i64, 3);
                try ce.setVal(&sel_scores, 4);
                try ce.launch(.{ @intCast(nb), 1, 1 }, .{ 32, 1, 1 });

                const parts: usize = (reach + PART_BLOCKS - 1) / PART_BLOCKS;
                const per_q: usize = if (parts > 1) parts * PART_KMAX * @sizeOf(u64) else 0;
                if (per_q > 0 and self.o.qsa_attn_bytes < per_q) return error.InvalidShape;
                const sub_max: usize = if (per_q > 0) self.o.qsa_attn_bytes / per_q else nb;
                const cap_i64: i64 = QSA_CAP;
                const parts_i32: i32 = @intCast(parts);

                var q0: usize = 0;
                while (q0 < nb) {
                    const nq = @min(sub_max, nb - q0);
                    const st_sub = steps0 + q0 * QSA_STEP_COUNT * @sizeOf(i32);
                    const sc_sub = sel_scores + q0 * sel_stride * @sizeOf(f32);
                    const ids_sub = sel_ids + (t0 + q0) * QSA_CAP * @sizeOf(i32);

                    try ce.bind(self.kernels.part_topk);
                    try ce.setVal(&sc_sub, 0);
                    try ce.setVal(&st_sub, 1);
                    try ce.setVal(&stride_i64, 2);
                    try ce.setVal(&cap_i64, 3);
                    try ce.setVal(&parts_i32, 4);
                    try ce.setVal(&attn_scratch, 5);
                    try ce.setVal(&ids_sub, 6);
                    try ce.launch(.{ @intCast(nq * parts), 1, 1 }, .{ 256, 1, 1 });

                    if (parts > 1) {
                        var stride_p: usize = 1;
                        const null64: u64 = 0;
                        while (parts > stride_p * PART_FAN) : (stride_p *= PART_FAN) {
                            const groups_p = (parts + stride_p * PART_FAN - 1) / (stride_p * PART_FAN);
                            const st_p_i32: i32 = @intCast(stride_p);
                            const gr_p_i32: i32 = @intCast(groups_p);
                            try ce.bind(self.kernels.merge_fan_cont);
                            try ce.setVal(&st_sub, 0);
                            try ce.setVal(&cap_i64, 1);
                            try ce.setVal(&parts_i32, 2);
                            try ce.setVal(&st_p_i32, 3);
                            try ce.setVal(&gr_p_i32, 4);
                            try ce.setVal(&attn_scratch, 5);
                            try ce.setVal(&null64, 6);
                            try ce.launch(.{ @intCast(nq * groups_p), 1, 1 }, .{ 256, 1, 1 });
                        }
                        const rem_lists = (parts + stride_p - 1) / stride_p;
                        const st_p_i32: i32 = @intCast(stride_p);
                        const one_i32: i32 = 1;
                        try ce.bind(if (rem_lists <= 7) self.kernels.merge_few_last else self.kernels.merge_fan_last);
                        try ce.setVal(&st_sub, 0);
                        try ce.setVal(&cap_i64, 1);
                        try ce.setVal(&parts_i32, 2);
                        try ce.setVal(&st_p_i32, 3);
                        try ce.setVal(&one_i32, 4);
                        try ce.setVal(&attn_scratch, 5);
                        try ce.setVal(&ids_sub, 6);
                        try ce.launch(.{ @intCast(nq), 1, 1 }, .{ 256, 1, 1 });
                    }
                    q0 += nq;
                }
                t0 += nb;
            }
        }

        const groups: usize = (T + 7) / 8;
        const tiles_addr = self.ptr(self.o.qsa_attn);
        const rq: RowQ = .{
            .codes = self.ptr(self.o.i8_plane),
            .scales = self.planeScales(T, QSA_NH * QSA_HD),
            .count = self.ptr(self.o.qsa_rq_count),
            .pamax = self.ptr(self.o.qsa_rq_pamax),
        };
        const pools: ce_mod.QsaAttnPools = .{
            .k_q = st.k_q,
            .v_q = st.v_q,
            .k_scale = st.k_scale,
            .v_scale = st.v_scale,
            .page_table = page_table,
            .kv_fp4 = 0,
        };

        const T_i32: i32 = @intCast(T);
        const cap_i32: i32 = QSA_CAP;
        const lim_i32: i32 = UNION_LIMIT;
        const nkv_i32: i32 = QSA_NKV;
        const ps_i32: i32 = QSA_PAGE_SIZE;
        const zero64: u64 = 0;

        try ce.bind(self.kernels.union_k);
        try ce.setVal(&sel_ids, 0);
        try ce.setVal(&steps_dev, 1);
        try ce.setVal(&T_i32, 2);
        try ce.setVal(&cap_i32, 3);
        try ce.setVal(&lim_i32, 4);
        try ce.setVal(&tiles_addr, 5);
        try ce.launch(.{ @intCast(groups), 1, 1 }, .{ 256, 1, 1 });

        try ce.bind(self.kernels.union_attn);
        try ce.setShared(UNION_ATTN_SMEM);
        try ce.setVal(&qb, 0);
        try ce.setVal(&pools, 1);
        try ce.setVal(&tiles_addr, 2);
        try ce.setVal(&T_i32, 3);
        try ce.setVal(&nkv_i32, 4);
        try ce.setVal(&ps_i32, 5);
        try ce.setVal(&zero64, 6);
        try ce.setVal(&Qfb, 7);
        try ce.setVal(&attn_h, 8);
        try ce.setVal(&rq, 9);
        try ce.launch(.{ @intCast(groups), QSA_NKV, 1 }, .{ 256, 1, 1 });

        try ce.bind(self.kernels.split_d);
        try ce.setShared(SPLIT_D_SMEM);
        try ce.setVal(&qb, 0);
        try ce.setVal(&pools, 1);
        try ce.setVal(&sel_ids, 2);
        try ce.setVal(&steps_dev, 3);
        try ce.setVal(&cap_i32, 4);
        try ce.setVal(&tiles_addr, 5);
        try ce.setVal(&T_i32, 6);
        try ce.setVal(&nkv_i32, 7);
        try ce.setVal(&ps_i32, 8);
        try ce.setVal(&zero64, 9);
        try ce.setVal(&Qfb, 10);
        try ce.setVal(&attn_h, 11);
        try ce.setVal(&rq, 12);
        try ce.launch(.{ @intCast(T), 1, QSA_NKV }, .{ 256, 1, 1 });

        try self.encodeI8Gemm(exec, ce, &.{
            .{ .w = la.attn_output, .s = la.attn_output_s, .rows = N_EMBD, .dst = self.ptr(self.o.bo) },
        }, QSA_NH * QSA_HD, T, true);
    }

    // ------------------------------------------------------------------------
    // Public Entry: Batched Prefill of `tokens[0..tokens.len]` starting at `pos0`
    // ------------------------------------------------------------------------

    pub fn prefillTokens(self: *PrefillState, exec: *ce_mod.CudaExecutor, tokens: []const i32, pos0_start: usize) !void {
        try self.prefillTokensSlot(exec, 0, tokens, pos0_start);
    }

    pub fn prefillTokensSlot(self: *PrefillState, exec: *ce_mod.CudaExecutor, slot: usize, tokens: []const i32, pos0_start: usize) !void {
        var offset: usize = 0;
        while (offset < tokens.len) {
            const chunk_len = @min(self.chunk_cap, tokens.len - offset);
            try self.prefillChunkSlot(exec, slot, tokens[offset .. offset + chunk_len], pos0_start + offset, false);
            offset += chunk_len;
        }
    }

    pub fn lastChunkRAddr(self: *const PrefillState) u64 {
        return self.ptr(self.o.R);
    }

    pub fn prefillChunk(self: *PrefillState, exec: *ce_mod.CudaExecutor, tokens: []const i32, pos0: usize, widen_r: bool) !void {
        try self.prefillChunkSlot(exec, 0, tokens, pos0, widen_r);
    }

    pub fn prefillChunkSlot(self: *PrefillState, exec: *ce_mod.CudaExecutor, slot: usize, tokens: []const i32, pos0: usize, widen_r: bool) !void {
        const T = tokens.len;
        if (T == 0) return;
        if (slot >= exec.slot_states.len) return error.InvalidShape;
        if (T > self.chunk_cap or pos0 + T > exec.max_cells) return error.InvalidShape;
        const ticket = try validatePrefillContract(self.buf.raw, self.buf.len);

        // 1. Prepare host QSA step records, token IDs, and PLE n-gram row indices.
        const st_slot = &exec.slot_states[slot];
        for (0..T) |t| {
            const tok = tokens[t];
            self.tok_host[t] = tok;
            const pos: i32 = @intCast(pos0 + t);
            const n_kv: i32 = pos + 1;
            const n_bid: i32 = @divTrunc(n_kv, @as(i32, QSA_IDX_BLOCK));
            const width: i32 = @min(n_kv, @as(i32, QSA_CAP));
            self.steps_host[t * 4 + 0] = pos;
            self.steps_host[t * 4 + 1] = n_kv;
            self.steps_host[t * 4 + 2] = n_bid;
            self.steps_host[t * 4 + 3] = width;
            self.ple_rows_host[t] = ce_mod.computePleRows(tok, st_slot.prev_tokens, exec.pack.ple);
            st_slot.prev_tokens = .{ st_slot.prev_tokens[1], tok };
        }

        // Parallelize PLE IQ4_NL table gather across CPU threads into page-locked `ple_emb_host`.
        {
            const ple_table = exec.ple_map_ptr[exec.ple_data_offset_in_map..exec.ple_map_len];
            const Worker = struct {
                table: []const u8,
                rows: []const [ce_mod.PLE_N_HEADS]u32,
                dst: []f32,
                start: usize,
                end: usize,

                fn run(w: *@This()) void {
                    for (w.start..w.end) |t| {
                        const dst_row = w.dst[t * N_EMBD ..][0..N_EMBD];
                        for (0..ce_mod.PLE_N_HEADS) |h| {
                            const row_off = @as(usize, w.rows[t][h]) * ce_mod.PLE_ROW_BYTES;
                            ce_mod.dequantIq4NlRow(
                                w.table[row_off..][0..ce_mod.PLE_ROW_BYTES],
                                dst_row[h * ce_mod.PLE_HEAD_DIM ..][0..ce_mod.PLE_HEAD_DIM],
                            );
                        }
                    }
                }
            };
            const max_thr: usize = 8;
            const n_thr: usize = if (T >= 256) max_thr else 1;
            var jobs: [max_thr]Worker = undefined;
            var threads: [max_thr]?std.Thread = @splat(null);
            const slice = (T + n_thr - 1) / n_thr;
            for (0..n_thr) |ti| {
                const s0 = ti * slice;
                const e0 = @min(T, s0 + slice);
                jobs[ti] = .{
                    .table = ple_table,
                    .rows = self.ple_rows_host[0..T],
                    .dst = self.ple_emb_host,
                    .start = s0,
                    .end = e0,
                };
                if (ti > 0 and s0 < e0) {
                    threads[ti] = std.Thread.spawn(.{}, Worker.run, .{&jobs[ti]}) catch null;
                    if (threads[ti] == null) jobs[ti].run();
                }
            }
            if (jobs[0].start < jobs[0].end) jobs[0].run();
            for (1..n_thr) |ti| {
                if (threads[ti]) |thr| thr.join();
            }
        }

        // Upload tiny tok_dev and steps_dev (PLE rows are read directly from page-locked `ple_emb_buf`!)
        try self.buf.copyFromHost(exec.stream, self.o.tok_dev, std.mem.sliceAsBytes(self.tok_host[0..T]));
        try self.buf.copyFromHost(exec.stream, self.o.steps_dev, std.mem.sliceAsBytes(self.steps_host[0 .. T * 4]));

        const emb_table = try cuda.bufferDeviceAddress(exec.emb_buf);
        const emb_hot = try cuda.bufferDeviceAddress(exec.emb_hot_buf);
        const exp_base = try cuda.bufferDeviceAddress(exec.experts_buf);
        const blob_bytes = exec.expert_layout.bytes;
        const down_off = exec.expert_layout.down_off;
        const tail_off = blob_bytes - 16;

        var cmd = try qs.CommandBuffer.beginWithHoldContext(exec.stream, false, exec.hc);
        var cmd_open = true;
        errdefer if (cmd_open) cmd.release();
        var enc = try cmd.beginCompute();
        var enc_open = true;
        errdefer if (enc_open) enc.end();
        var ce = PrefillEnc.init(&enc, ticket);

        // Embed + broadcast to 4 HC streams (BF16 Rb); overlays `o.region` (free before layer 0)
        {
            const ty: i32 = NATIVE_TYPE_Q8_0;
            const n_hot: i64 = ce_mod.EMB_HOT_ROWS;
            const row_bytes: u64 = Q8_0_ROW_BYTES_2048;
            const tok_addr = self.ptr(self.o.tok_dev);
            const n_embd_i64: i64 = N_EMBD;
            const emb_addr = self.ptr(self.o.region);
            try ce.bind(self.kernels.embed_rows);
            try ce.setVal(&ty, 0);
            try ce.setVal(&emb_table, 1);
            try ce.setVal(&emb_hot, 2);
            try ce.setVal(&n_hot, 3);
            try ce.setVal(&row_bytes, 4);
            try ce.setVal(&tok_addr, 5);
            try ce.setVal(&n_embd_i64, 6);
            try ce.setVal(&emb_addr, 7);
            try ce.launch(.{ @intCast(T), 1, 1 }, .{ 128, 1, 1 });

            const r_addr = self.ptr(self.o.R);
            const T_i64: i64 = @intCast(T);
            try ce.bind(self.kernels.gr_broadcast);
            try ce.setVal(&emb_addr, 0);
            try ce.setVal(&r_addr, 1);
            try ce.setVal(&T_i64, 2);
            try ce.launch(.{ @intCast((T * HC_DIM + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
        }

        var normed = false;
        const T_i64: i64 = @intCast(T);
        var prev_fallback_streamed = false;
        const use_double_buf: bool = if (exec.vram_streamer) |*vs| vs.double_buf_active else false;
        const first_spilled: usize = if (exec.vram_streamer) |*vs| vs.prefill_sticky_groups else N_LAYERS;
        var prefetched_db: [2]?@import("cuda_vram_stream.zig").DoubleBufPrefillLaunch = .{ null, null };

        // Kick off layer `first_spilled` DMA BEFORE sticky layers even finish executing on GPU!
        // `buf[0]` (`[sticky_slabs .. sticky_slabs + 256)`) is disjoint from sticky layers `0..first_spilled-1`,
        // so DMA(first_spilled) overlaps 100% with Sticky(0..first_spilled-1) + Attn(first_spilled).
        if (use_double_buf and first_spilled < N_LAYERS) {
            const vs = &exec.vram_streamer.?;
            if (vs.canZeroCopyPrefillTail()) {
                prefetched_db[0] = try vs.enqueueDoubleBufferedPrefillLayer(first_spilled, 0, false);
            }
        }

        for (0..N_LAYERS) |l| {
            const la = &exec.layers[l];

            // Layer 1 PLE block
            if (l == 1) {
                try self.encodePleBatch(exec, ce, T, slot);
                normed = false;
            }

            // (A) Attention Half (GDN or QSA)
            if (!normed) {
                try self.encodeHcRead(ce, false, la.hc_attn_norm, la.hc_attn_inject, T);
            }
            normed = false;
            try self.encodeFp8Down(exec, ce, la.hc_attn_down_codes, la.hc_attn_down_scales, T);
            const qsa_i8_all = la.is_qsa and la.idx_q_i8_w != 0 and la.idx_k_i8_w != 0;
            try self.encodeGrUpMix(
                ce,
                la.hc_attn_up_codes,
                la.hc_attn_up_scales,
                la.hc_attn_norm,
                if (qsa_i8_all) 0 else self.ptr(self.o.mixed_bf),
                T,
            );

            if (!la.is_qsa) {
                try self.encodeGdnHalf(exec, ce, la, T, slot);
            } else {
                // Zero qsa_rq_count on GPU inside the same CommandBuffer (zero host sync!).
                const rq_cnt_addr = self.ptr(self.o.qsa_rq_count);
                const zeros_addr = self.ptr(self.o.zeros_dev);
                try qwen4_cuda.dispatch.encodeCopyI32(
                    &enc,
                    self.buf.raw,
                    self.buf.len,
                    exec.kernels.kgdag.copy_i32,
                    zeros_addr,
                    rq_cnt_addr,
                    @intCast(T),
                );
                try self.encodeQsaHalfNoZero(exec, ce, la, T, pos0, slot);
            }

            // Fused HC write (attn) + HC read (ffn)
            try self.encodeHcRead(ce, true, la.hc_ffn_norm, la.hc_ffn_inject, T);

            // (B) MoE Half: HC down + up_mix + router + shared expert + fp4 act quantize
            try self.encodeFp8Down(exec, ce, la.hc_ffn_down_codes, la.hc_ffn_down_scales, T);
            try self.encodeGrUpMix(ce, la.hc_ffn_up_codes, la.hc_ffn_up_scales, la.hc_ffn_norm, self.ptr(self.o.mixed_bf), T);

            // Router + shared expert scalar gate
            try self.encodeThinBf16(
                ce,
                self.ptr(self.o.mixed_bf),
                &.{ la.router, la.shexp_gate_inp },
                &.{ self.ptr(self.o.moe_logits), self.ptr(self.o.moe_sg) },
                &.{ N_EXPERT, 1 },
                &.{ N_EXPERT, 1 },
                T,
                N_EMBD,
            );

            // Top-8 routing
            {
                const lg_addr = self.ptr(self.o.moe_logits);
                const ids_addr = self.ptr(self.o.moe_ids);
                const w_addr = self.ptr(self.o.moe_w);
                try ce.bind(self.kernels.route);
                try ce.setVal(&lg_addr, 0);
                try ce.setVal(&ids_addr, 1);
                try ce.setVal(&w_addr, 2);
                try ce.setVal(&T_i64, 3);
                try ce.launch(.{ @intCast((T + 7) / 8), 1, 1 }, .{ 256, 1, 1 });
            }

            // Shared expert (int8)
            try self.encodeI8QuantF16(ce, self.ptr(self.o.mixed_h), T, N_EMBD);
            try self.encodeI8Gemm(exec, ce, &.{
                .{ .w = la.shexp_gate_w, .s = la.shexp_gate_s, .rows = FF_SHARED, .dst = self.ptr(self.o.moe_sgate) },
                .{ .w = la.shexp_up_w, .s = la.shexp_up_s, .rows = FF_SHARED, .dst = self.ptr(self.o.moe_sup) },
            }, N_EMBD, T, true);
            {
                const sg_addr = self.ptr(self.o.moe_sgate);
                const su_addr = self.ptr(self.o.moe_sup);
                const pl_codes = self.ptr(self.o.i8_plane);
                const pl_scales = self.planeScales(T, FF_SHARED);
                const width_i64: i64 = FF_SHARED;
                const zero64: u64 = 0;
                try ce.bind(self.kernels.swiglu_pair_i8);
                try ce.setVal(&sg_addr, 0);
                try ce.setVal(&su_addr, 1);
                try ce.setVal(&pl_codes, 2);
                try ce.setVal(&pl_scales, 3);
                try ce.setVal(&width_i64, 4);
                try ce.setVal(&zero64, 5);
                try ce.setVal(&zero64, 6);
                try ce.launch(.{ @intCast(T), 1, 1 }, .{ 128, 1, 1 });
            }
            try self.encodeI8Gemm(exec, ce, &.{
                .{ .w = la.shexp_down_w, .s = la.shexp_down_s, .rows = N_EMBD, .dst = self.ptr(self.o.moe_shared) },
            }, FF_SHARED, T, true);

            // Quantize mixed_h -> NVFP4 token activations (a4x, gsx)
            {
                const x_addr = self.ptr(self.o.mixed_h);
                const zero64: u64 = 0;
                const zero32: i32 = 0;
                const a4x_addr = self.ptr(self.o.moe_a4x);
                const gsx_addr = self.ptr(self.o.moe_gsx);
                const cols_i32: i32 = N_EMBD;
                const ld_i64: i64 = N_EMBD;
                try ce.bind(self.kernels.fp4_quant_tok_f16);
                try ce.setVal(&x_addr, 0);
                try ce.setVal(&zero64, 1);
                try ce.setVal(&zero64, 2);
                try ce.setVal(&zero64, 3);
                try ce.setVal(&zero32, 4);
                try ce.setVal(&a4x_addr, 5);
                try ce.setVal(&gsx_addr, 6);
                try ce.setVal(&cols_i32, 7);
                try ce.setVal(&ld_i64, 8);
                try ce.setVal(&T_i64, 9);
                try ce.launch(.{ @intCast((T + 7) / 8), 1, 1 }, .{ 256, 1, 1 });
            }

            // 100% GPU-grouped flat NVFP4 MoE (zero host syncs across all 40 layers!)
            const tk: usize = T * K_USED;
            const tk_i64: i64 = @intCast(tk);
            const e_i32: i32 = N_EXPERT;
            const k_i32: i32 = K_USED;
            const grp_base = self.ptr(self.o.moe_grp);
            const grp_tiles_off = PrefillOffsets.alignUp((4 * N_EXPERT + 2) * @sizeOf(i32), 16);
            const tb: FusedTables = .{
                .cnt = grp_base,
                .off = grp_base + N_EXPERT * @sizeOf(i32),
                .fill = grp_base + (2 * N_EXPERT + 1) * @sizeOf(i32),
                .ts = grp_base + (3 * N_EXPERT + 1) * @sizeOf(i32),
                .tiles = grp_base + grp_tiles_off,
            };
            const ids_addr = self.ptr(self.o.moe_ids);
            const slot_addr = self.ptr(self.o.moe_slot);
            const src_addr = self.ptr(self.o.moe_src);
            const tile_off_addr = self.ptr(self.o.moe_tile_off);
            const blk_off_addr = self.ptr(self.o.moe_blk_off);

            // 1. Zero tb.cnt[0..256] on GPU inside the same CB
            {
                const zeros_addr = self.ptr(self.o.zeros_dev);
                try qwen4_cuda.dispatch.encodeCopyI32(
                    &enc,
                    self.buf.raw,
                    self.buf.len,
                    exec.kernels.kgdag.copy_i32,
                    zeros_addr,
                    tb.cnt,
                    N_EXPERT,
                );
            }
            // 2. fused::count_kernel + scan_kernel + place_kernel
            {
                const nb_cnt: u32 = @intCast(@min((tk + 1023) / 1024, @as(usize, @intCast(self.sms)) * 4));
                try ce.bind(self.kernels.fused_count);
                try ce.setShared(N_EXPERT * @sizeOf(i32));
                try ce.setVal(&ids_addr, 0);
                try ce.setVal(&tk_i64, 1);
                try ce.setVal(&e_i32, 2);
                try ce.setVal(&tb.cnt, 3);
                try ce.launch(.{ nb_cnt, 1, 1 }, .{ 1024, 1, 1 });

                try ce.bind(self.kernels.fused_scan);
                try ce.setVal(&tb, 0);
                try ce.setVal(&e_i32, 1);
                try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });

                try ce.bind(self.kernels.fused_place);
                try ce.setVal(&ids_addr, 0);
                try ce.setVal(&tk_i64, 1);
                try ce.setVal(&k_i32, 2);
                try ce.setVal(&e_i32, 3);
                try ce.setVal(&tb, 4);
                try ce.setVal(&slot_addr, 5);
                try ce.setVal(&src_addr, 6);
                try ce.launch(.{ @intCast((tk + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
            }
            // 3. fp4::plan_blocks_kernel (computes tile_off[0..E] and blk_off[0..E] for all 256 experts)
            {
                const null64: u64 = 0;
                const gate_tiles: i32 = 3;
                try ce.bind(self.kernels.fp4_plan_blocks);
                try ce.setVal(&tb.off, 0);
                try ce.setVal(&e_i32, 1);
                try ce.setVal(&tile_off_addr, 2);
                try ce.setVal(&blk_off_addr, 3);
                try ce.setVal(&null64, 4);
                try ce.setVal(&gate_tiles, 5);
                try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            }

            // 4. Single-launch FLAT NVFP4 across all 256 experts (exact FP32 H -> exact 0-ULP parity!)
            // - Contiguous 1:1 resident layers (`l < first_spilled` or 100% resident): zero-flush, zero-DMA.
            // - Multi-chunk spilled layers (`use_double_buf` & `l >= first_spilled`): true double-buffered
            //   `buf 0 / buf 1` contiguous 16 MiB super-chunk DMA overlapped with `MoE(l-1) + Attn(l)`.
            // - Single-chunk fallback: per-expert `preparePrefillLayer` with double-buffered `blobs[2]`.
            var prefill_blobs_addr: u64 = 0;
            var layer_exp_base: u64 = exp_base + @as(u64, l * N_EXPERT) * blob_bytes;
            const stream_double_buf: bool = use_double_buf and l >= first_spilled;
            const stream_fallback: bool = !stream_double_buf and (if (exec.vram_streamer) |*vs| !vs.isContiguous1to1Layer(l) else false);
            var cur_db_buf: u1 = 0;

            if (stream_double_buf) {
                const vs = &exec.vram_streamer.?;
                cur_db_buf = @intCast((l - first_spilled) & 1);
                const wait_prev_buf = (l >= first_spilled + 2);
                enc.end();
                enc_open = false;
                try cmd.commitAsync();
                cmd.release();
                cmd_open = false;

                const db = prefetched_db[cur_db_buf] orelse try vs.enqueueDoubleBufferedPrefillLayer(l, cur_db_buf, wait_prev_buf);
                prefetched_db[cur_db_buf] = null;
                try vs.waitPrefillLayerOnCompute(exec.stream, db.fence);
                layer_exp_base = db.base_addr;

                cmd = try qs.CommandBuffer.beginWithHoldContext(exec.stream, false, exec.hc);
                cmd_open = true;
                enc = try cmd.beginCompute();
                enc_open = true;
                ce = PrefillEnc.init(&enc, ticket);
            } else if (stream_fallback) {
                const vs = &exec.vram_streamer.?;
                enc.end();
                enc_open = false;
                try cmd.commitAsync();
                cmd.release();
                cmd_open = false;

                // On short chunks (`T <= 256`), read back the immutable 1 KiB `tb.off[0..257]`
                // prefix-sum bounds so `preparePrefillLayer` skips every expert with 0 routed tokens!
                const use_sparse = (T <= 256);
                if (use_sparse) {
                    try cuda.copyD2HAsync(exec.stream, vs.prefillCountsHostBytes(), tb.off);
                    try vs.syncComputeStreamFast(exec.stream);
                }

                prefill_blobs_addr = try vs.preparePrefillLayer(l, exec.stream, prev_fallback_streamed, use_sparse);
                layer_exp_base = 0;

                cmd = try qs.CommandBuffer.beginWithHoldContext(exec.stream, false, exec.hc);
                cmd_open = true;
                enc = try cmd.beginCompute();
                enc_open = true;
                ce = PrefillEnc.init(&enc, ticket);
            }

            const a4x_addr = self.ptr(self.o.moe_a4x);
            const a4xs_addr = a4x_addr + T * (N_EMBD / 2);
            const gsx_addr = self.ptr(self.o.moe_gsx);
            const h_f32_addr = self.ptr(self.o.moe_H_f32);
            const dm_addr = self.ptr(self.o.moe_Dm);
            const a4h_addr = self.ptr(self.o.moe_a4h);
            const gsh_addr = self.ptr(self.o.moe_gsh);
            const max_blk: u32 = @intCast((tk + 2 * FP4_TILE_TOKENS - 1) / (2 * FP4_TILE_TOKENS) + N_EXPERT);

            const gu: Fp4GemmArgs = .{
                .w_off = 0,
                .w_cols = N_EMBD,
                .half = FF_EXP,
                .a4 = a4x_addr,
                .a4s = a4xs_addr,
                .gs = gsx_addr,
                .bounds = tb.off,
                .ids = src_addr,
                .dst = h_f32_addr,
                .ld_dst = FF_EXP,
                .tail_off = tail_off,
                .base = layer_exp_base,
                .stride = blob_bytes,
                .blobs = prefill_blobs_addr,
                .blk_off = blk_off_addr,
                .n = e_i32,
            };
            try ce.bind(self.kernels.fp4_flat_gu);
            try ce.setShared(FP4_SMEM);
            try ce.setVal(&gu, 0);
            try ce.launch(.{ @intCast((2 * FF_EXP) / 128), max_blk, 1 }, .{ 256, 1, 1 });

            {
                const null64: u64 = 0;
                const ff_i32: i32 = FF_EXP;
                const ff_i64: i64 = FF_EXP;
                try ce.bind(self.kernels.fp4_quant_h_f32);
                try ce.setVal(&h_f32_addr, 0);
                try ce.setVal(&null64, 1);
                try ce.setVal(&tb.off, 2);
                try ce.setVal(&tile_off_addr, 3);
                try ce.setVal(&e_i32, 4);
                try ce.setVal(&a4h_addr, 5);
                try ce.setVal(&gsh_addr, 6);
                try ce.setVal(&ff_i32, 7);
                try ce.setVal(&ff_i64, 8);
                try ce.setVal(&tk_i64, 9);
                try ce.launch(.{ @intCast((tk + 7) / 8), 1, 1 }, .{ 256, 1, 1 });
            }

            const dn: Fp4GemmArgs = .{
                .w_off = down_off,
                .w_cols = FF_EXP,
                .half = N_EMBD / 2,
                .a4 = a4h_addr,
                .gs = gsh_addr,
                .bounds = tb.off,
                .tile_off = tile_off_addr,
                .dst = dm_addr,
                .ld_dst = N_EMBD,
                .base = layer_exp_base,
                .stride = blob_bytes,
                .blobs = prefill_blobs_addr,
                .blk_off = blk_off_addr,
                .n = e_i32,
            };
            try ce.bind(self.kernels.fp4_flat_dn);
            try ce.setShared(FP4_SMEM);
            try ce.setVal(&dn, 0);
            try ce.launch(.{ @intCast(N_EMBD / 128), max_blk, 1 }, .{ 256, 1, 1 });

            {
                const w_addr = self.ptr(self.o.moe_w);
                const sh_addr = self.ptr(self.o.moe_shared);
                const sg_addr = self.ptr(self.o.moe_sg);
                const bo_addr = self.ptr(self.o.bo);
                try ce.bind(self.kernels.moe_combine);
                try ce.setVal(&dm_addr, 0);
                try ce.setVal(&slot_addr, 1);
                try ce.setVal(&w_addr, 2);
                try ce.setVal(&sh_addr, 3);
                try ce.setVal(&sg_addr, 4);
                try ce.setVal(&bo_addr, 5);
                try ce.setVal(&T_i64, 6);
                try ce.launch(.{ @intCast((T * N_EMBD + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
            }

            if (l == 0 or l == N_LAYERS - 1) {
                const r_addr = self.ptr(self.o.R);
                const bo_addr = self.ptr(self.o.bo);
                const inj_addr = self.ptr(self.o.inj);
                try ce.bind(self.kernels.gr_write);
                try ce.setVal(&r_addr, 0);
                try ce.setVal(&bo_addr, 1);
                try ce.setVal(&inj_addr, 2);
                try ce.setVal(&T_i64, 3);
                try ce.launch(.{ @intCast((T * HC_DIM + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
                if (l == N_LAYERS - 1 and widen_r) {
                    try self.encodeRWiden(ce, T * HC_DIM);
                }
                normed = false;
            } else {
                const next_la = &exec.layers[l + 1];
                try self.encodeHcRead(ce, true, next_la.hc_attn_norm, next_la.hc_attn_inject, T);
                normed = true;
            }

            if (stream_double_buf) {
                const vs = &exec.vram_streamer.?;
                enc.end();
                enc_open = false;
                if (l == N_LAYERS - 1) {
                    _ = try cmd.commitAndWait();
                    cmd.release();
                    cmd_open = false;
                } else {
                    try cmd.commitAsync();
                    cmd.release();
                    cmd_open = false;
                    try vs.recordDoubleBufferedMoeDone(exec.stream, cur_db_buf);

                    // Immediately enqueue next layer's zero-copy DMA into the opposite buffer
                    // (`1 - cur_db_buf`) so it overlaps 100% with `MoE(l) + Attn(l + 1)` on GPU!
                    if (vs.canZeroCopyPrefillTail()) {
                        const next_buf: u1 = 1 - cur_db_buf;
                        const next_wait_prev = (l >= first_spilled + 1);
                        prefetched_db[next_buf] = try vs.enqueueDoubleBufferedPrefillLayer(l + 1, next_buf, next_wait_prev);
                    }

                    cmd = try qs.CommandBuffer.beginWithHoldContext(exec.stream, false, exec.hc);
                    cmd_open = true;
                    enc = try cmd.beginCompute();
                    enc_open = true;
                    ce = PrefillEnc.init(&enc, ticket);
                }
            } else if (stream_fallback) {
                const vs = &exec.vram_streamer.?;
                enc.end();
                enc_open = false;
                if (l == N_LAYERS - 1) {
                    _ = try cmd.commitAndWait();
                    cmd.release();
                    cmd_open = false;
                    vs.pool.unpinAll();
                } else {
                    try cmd.commitAsync();
                    cmd.release();
                    cmd_open = false;
                    try vs.recordPrefillMoeDone(exec.stream);

                    cmd = try qs.CommandBuffer.beginWithHoldContext(exec.stream, false, exec.hc);
                    cmd_open = true;
                    enc = try cmd.beginCompute();
                    enc_open = true;
                    ce = PrefillEnc.init(&enc, ticket);
                }
                prev_fallback_streamed = true;
            }
        }

        if (enc_open) {
            enc.end();
            enc_open = false;
        }
        if (cmd_open) {
            _ = try cmd.commitAndWait();
            cmd.release();
            cmd_open = false;
        }
        if (exec.vram_streamer) |*vs| {
            // Inside a prompt session, `endPrefillSession` syncs residency ONCE after all chunks.
            if (!vs.in_prefill_session and prev_fallback_streamed) {
                const d_res_addr = try cuda.bufferDeviceAddress(exec.d_res_buf);
                try vs.syncFullResidencyToDevice(exec.stream, d_res_addr);
            }
        }
    }
};
