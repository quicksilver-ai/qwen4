// SPDX-License-Identifier: Apache-2.0
//! Native CUDA MTP (Multi-Token Prediction) speculative drafter for Qwen4 35B-A3B
//! (`.basalt` NVFP4 pack) on Blackwell (`sm_120`).
//!
//! Mirrors Basalt v0.11.0 (MIT) `src/models/qwen4exp/decode/mtp/` verbatim over
//! `quicksilver`'s CUDA driver backend (`src/backend/cuda.zig`), `op_contract`,
//! and `ReplayGraph` (CUDA Graphs).

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const cuda = qs.backend.cuda;
const basalt_pack = @import("shared/basalt_pack.zig");
const ce_mod = @import("cuda_executor.zig");

const MAX_VERIFY_T = ce_mod.MAX_VERIFY_T;
const N_EMBD = ce_mod.N_EMBD;
const HC = ce_mod.HC;
const HC_DIM = ce_mod.HC_DIM;
const HC_LR = ce_mod.HC_LR;
const N_EXPERT = ce_mod.N_EXPERT;
const K_USED = ce_mod.K_USED;
const FF_EXP = ce_mod.FF_EXP;
const FF_SHARED = ce_mod.FF_SHARED;
const N_VOCAB = ce_mod.N_VOCAB;
const RMS_EPS = ce_mod.RMS_EPS;

const QSA_NH = ce_mod.QSA_NH;
const QSA_NKV = ce_mod.QSA_NKV;
const QSA_HD = ce_mod.QSA_HD;
const QSA_PAGE_SIZE = ce_mod.QSA_PAGE_SIZE;
const QSA_STEP_COUNT = ce_mod.QSA_STEP_COUNT;
const QSA_ATTN_SCALE = ce_mod.QSA_ATTN_SCALE;
const Q8_1_BLOCK_BYTES = ce_mod.Q8_1_BLOCK_BYTES;
const Q8_0_ROW_BYTES_2048 = ce_mod.Q8_0_ROW_BYTES_2048;
const NATIVE_TYPE_Q8_0 = ce_mod.NATIVE_TYPE_Q8_0;

const HcInputs = ce_mod.HcInputs;
const UpOutput = ce_mod.UpOutput;
const Fp8TmaDescriptors = ce_mod.Fp8TmaDescriptors;
const QsaDecKvPost = ce_mod.QsaDecKvPost;
const QsaDecQPost = ce_mod.QsaDecQPost;
const RopeArgs = ce_mod.RopeArgs;
const AttnArgs = ce_mod.AttnArgs;
const CudaEnc = ce_mod.CudaEnc;

const Q2_BLOB_BYTES: usize = 884736; // 2048x512 Q2_0 blob: (2*512*512 + 2048*128) + (2*512*32 + 2048*8)*2
const DRAFT_CTX_ROWS: usize = 512;
const DRAFT_CTX_PROMPT_ROWS: usize = 384;
const DRAFT_ATTN_SMEM: usize = 79424; // sizeof(q4_moe::DSmem)

// ============================================================================
// Cumulative Draft-Length Rule (exact Basalt include/basalt/core/draft_cum.hpp)
// ============================================================================
pub const DraftCumAdapt = struct {
    base: f32 = 0.35,
    obs: f64 = 0.0,
    exp: f64 = 0.0,
    cur: f32 = 0.35,

    pub fn acc(p: f32) f32 {
        if (!(p >= 0.0)) return 0.12;
        if (p < 0.30) return 0.12;
        if (p < 0.50) return 0.26;
        if (p < 0.70) return 0.43;
        if (p < 0.80) return 0.51;
        if (p < 0.90) return 0.59;
        if (p < 0.95) return 0.66;
        if (p < 0.99) return 0.79;
        return 0.96;
    }

    pub fn keep(self: *const DraftCumAdapt, probs: []const f32, j: usize) bool {
        var c: f32 = 1.0;
        for (0..j + 1) |i| {
            c = c * acc(probs[i]);
        }
        return c >= self.cur;
    }

    pub fn observe(self: *DraftCumAdapt, probs: []const f32, n: usize, accepted: usize) void {
        if (n == 0) return;
        var c: f64 = 1.0;
        var e: f64 = 0.0;
        for (0..n) |j| {
            c *= @as(f64, acc(probs[j]));
            e += c;
        }
        const decay: f64 = 0.97;
        const rlo: f64 = 0.9;
        const rhi: f64 = 1.1;
        const k_lo: f32 = 0.25;
        self.obs = self.obs * decay + @as(f64, @floatFromInt(accepted));
        self.exp = self.exp * decay + e;
        if (self.exp < 0.5) return;
        const t = @min(@max((self.obs / self.exp - rlo) / (rhi - rlo), 0.0), 1.0);
        self.cur = self.base + @as(f32, @floatCast(t)) * (@min(k_lo, self.base) - self.base);
    }

    pub fn reset(self: *DraftCumAdapt) void {
        self.obs = 0.0;
        self.exp = 0.0;
        self.cur = self.base;
    }
};

// ============================================================================
// ABI-Pinned MTP Kernel Structs (verified via clang++ -std=c++20)
// ============================================================================
const MtpStageSeg = extern struct {
    dst: u64 = 0,
    src: u64 = 0,
    n: i32 = 0,
    _pad: i32 = 0,
};

const MtpStageArgs = extern struct {
    s: [6]MtpStageSeg = @splat(.{}),
    ns: i32 = 0,
    _pad: i32 = 0,
    fdst: u64 = 0,
    fsrc: u64 = 0,
    n4: i64 = 0,
};

const StepEndCond = extern struct {
    h: [16]u64 = @splat(0),
};

comptime {
    std.debug.assert(@sizeOf(MtpStageSeg) == 24);
    std.debug.assert(@offsetOf(MtpStageSeg, "n") == 16);
    std.debug.assert(@sizeOf(MtpStageArgs) == 176);
    std.debug.assert(@offsetOf(MtpStageArgs, "ns") == 144);
    std.debug.assert(@offsetOf(MtpStageArgs, "fdst") == 152);
    std.debug.assert(@offsetOf(MtpStageArgs, "n4") == 168);
    std.debug.assert(@sizeOf(StepEndCond) == 128);
}

// ============================================================================
// op_contract Declaration + 43 MTP Cubin Kernels
// ============================================================================
const MtpArg = enum(u8) { work };
const MtpRoute = enum(u8) { cuda };
const MtpScalars = struct { bytes: u64 };

const CUDA_MTP_KERNELS = [_][:0]const u8{
    // 0..6: Staging, Embedding, Norms, Broadcast, Post
    "_ZN6basalt7kernels46_GLOBAL__N__f6888d86_13_iq_kernels_cu_32b16f2c17embed_rows_kernelEiPKhS3_lmPKilPf",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad28add_streams_broadcast_kernelEPKfS3_Pfli",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad16mtp_stage_kernelENS1_12MtpStageArgsE",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad19mtp_take_row_kernelEPfxS2_xS2_xPKi",
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad19mtp_step_end_kernelEPKiS3_PiS4_iPKfPfNS1_11StepEndCondEiS3_S6_",
    "_ZN6basalt7kernels46_GLOBAL__N__6953e753_13_native_qsa_cu_bd6584fd4normILi1024EEEvPKfS4_Pfif",
    "_ZN6basalt7kernels53_GLOBAL__N__f2e163d1_20_native_gr_postops_cu_d32427904postEPKfS3_S3_Pfiif",
    // 7..17: Q8_1 quantize + Q8_0 MMVQ / MMA (ncols = 1..8)
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0027native_quantize_q8_1_kernelEPKfPNS1_8Q81BlockEi",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0034native_swiglu_quantize_q8_1_kernelEPKfS3_PNS1_8Q81BlockEi",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0023native_small_q80_kernelILb0ELb0ELi1EEEvPKNS1_8Q80BlockEPKNS1_8Q81BlockEPfii",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0023native_small_q80_kernelILb1ELb0ELi1EEEvPKNS1_8Q80BlockEPKNS1_8Q81BlockEPfii",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0023native_small_q80_kernelILb0ELb1ELi1EEEvPKNS1_8Q80BlockEPKNS1_8Q81BlockEPfii",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0023native_small_q80_kernelILb0ELb0ELi2EEEvPKNS1_8Q80BlockEPKNS1_8Q81BlockEPfii",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0023native_small_q80_kernelILb0ELb0ELi3EEEvPKNS1_8Q80BlockEPKNS1_8Q81BlockEPfii",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0024native_mmvq_multi_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi4ELi4ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0024native_mmvq_multi_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi5ELi4ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0024native_mmvq_multi_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi6ELi4ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
    "_ZN6basalt7kernels47_GLOBAL__N__9cfdee39_14_native_mmvq_cu_6000dc0021native_q80_mma_kernelEPKNS1_8Q80BlockEPKNS1_8Q81BlockEPfiii",
    // 18..25: HC FP8 Mix (Mode::None for T=1..8)
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi1ELNS1_4ModeE0ELb1EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi1ELNS1_4ModeE0ELb0EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04719combine_stream_downILi2ELNS1_4ModeE0ELb1EEEvNS1_6InputsEPKhPK13__nv_bfloat16S9_PfPS7_SA_SA_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04721combine_stream_encodeINS1_7SegmentILi16ELi16EEELNS1_4ModeE0ELb1EEEvNS1_6InputsEPK13__nv_bfloat16PhPfPS7_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04710down_smallINS1_7SegmentILi16ELi16EEELi16ELi4EEEvNS0_7fp8_tma17Fp8TmaDescriptorsEPfi",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04717finish_small_downINS1_7SegmentILi16ELi16EEELb1ELi16EEEvPKfPK13__nv_bfloat16S6_PhPfSB_i",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04717grouped_up_kernelINS1_7SegmentILi16ELi16EEELi16ELb1EEEvPKhPKfS6_PK13__nv_bfloat16NS1_8UpOutputES8_S8_Pf",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04717grouped_up_kernelINS1_7SegmentILi16ELi16EEELi16ELb0EEEvPKhPKfS6_PK13__nv_bfloat16NS1_8UpOutputES8_S8_Pf",
    // 26..29: Dense Attention (KV/Q post + Draft Tensor-Core Attn + Merge)
    "_ZN6basalt7kernels8q4_flash49_GLOBAL__N__47cefc46_16_qsa_dec_fused_cu_c020f1b114kv_post_kernelILb0ELb1EEEvNS0_12QsaDecKvPostEiiiNS2_8RopeArgsE",
    "_ZN6basalt7kernels8q4_flash49_GLOBAL__N__47cefc46_16_qsa_dec_fused_cu_c020f1b113q_post_kernelILb0EEEvNS0_11QsaDecQPostEiiiNS2_8RopeArgsE",
    "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede16draft_attn_chunkENS2_8AttnArgsE",
    "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede11draft_mergeENS2_8AttnArgsE",
    // 30..38: Router, S2 Q2_0 Routed Experts, Shared Expert, Combine
    "_ZN6basalt7kernels47_GLOBAL__N__ec628ace_14_native_bf16_cu_a8b9736c20bf16_f32_mmvf_kernelILi256EEEvPKfPKtPfi",
    "_ZN6basalt7kernels49_GLOBAL__N__1000bc3e_16_native_router_cu_8f043a7e5routeILi8ELi8ELb1EEEvPKfPiPf",
    "_ZN6basalt7kernels7s2_204853_GLOBAL__N__86a01249_20_s2_expert_grouped_cu_720162ee21group_resident_kernelEPKiiiPKhxPyPiS8_S8_S8_",
    "_ZN6basalt7kernels48_GLOBAL__N__bd068f15_15_quantize_act_cu_7fdd52d932quantize_q8_0_scaled_warp_kernelEPKfPhPfx",
    "_ZN6basalt7kernels7s2_204853_GLOBAL__N__86a01249_20_s2_expert_grouped_cu_720162ee19gu_grouped_t_kernelEPKyPKiS6_S6_PKhPKfPfi",
    "_ZN6basalt7kernels7s2_204853_GLOBAL__N__86a01249_20_s2_expert_grouped_cu_720162ee13swiglu_kernelEPfx",
    "_ZN6basalt7kernels7s2_204853_GLOBAL__N__86a01249_20_s2_expert_grouped_cu_720162ee21down_grouped_t_kernelEPKyPKiS6_S6_PKhPKfPf",
    "_ZN6basalt7kernels49_GLOBAL__N__510e817f_16_shared_expert_cu_3993a7da25sigmoid_scale_rows_kernelEPfPKfi",
    "_ZN6basalt7kernels46_GLOBAL__N__3735c867_13_native_moe_cu_6ec5c7907combineEPKfS3_S3_Pfli",
    // 39..42: Draft Head (W8A8 + I8P Mapped Rows + Mask Unmapped + Top-Prob Cluster Greedy)
    "_ZN6basalt7kernels46_GLOBAL__N__d5bfaef0_13_dense_w8a8_cu_aa93e34520w8a8_quantize_kernelEPKfPaPfii",
    "_ZN6basalt7kernels44_GLOBAL__N__d3c00988_11_i8p_head_cu_9d73f7da15i8p_rows_kernelILi1EEEvPKhPKfPKaS6_PfiiPKiiSB_PKNS1_8VScratchE",
    "_ZN6basalt7kernels44_GLOBAL__N__1c9e7b1a_11_q5k_head_cu_b033447220mask_unmapped_kernelEPfPKii",
    "_ZN6basalt7kernels43_GLOBAL__N__76ec4c2a_10_sampler_cu_ba63258438sampler_greedy_top_prob_cluster_kernelEPKfiPKiPiPf",
};

fn validateMtpDims(
    f: *const qs.op_contract.Facts(MtpArg),
    s: MtpScalars,
) qs.op_contract.Error!qs.op_contract.Need(MtpArg, void) {
    const wf = f.get(.work) orelse return error.InvalidShape;
    if (wf.ndim != 1 or s.bytes == 0 or s.bytes > std.math.maxInt(i32)) return error.InvalidShape;
    if (@as(u64, @intCast(wf.shape[0])) < s.bytes) return error.InvalidShape;
    return .{ .dims = {}, .elems = .init(.{ .work = s.bytes }) };
}

const CUDA_MTP_CONTRACT: qs.op_contract.OpContract(MtpArg, MtpRoute, MtpScalars, void) = .{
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
    .kernels = .init(.{ .cuda = &CUDA_MTP_KERNELS }),
    .dims = validateMtpDims,
};

fn mintMtpTicket(buf_raw: *anyopaque, bytes: usize) qs.Error!qs.op_contract.DispatchTicket {
    if (bytes == 0 or bytes > std.math.maxInt(i32)) return qs.Error.InvalidShape;
    const facts: qs.op_contract.Facts(MtpArg) = .init(.{
        .work = .{
            .dtype = .uint8,
            .ndim = 1,
            .shape = .{ @intCast(bytes), 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .buffer_id = @intFromPtr(buf_raw),
            .byte_offset = 0,
        },
    });
    const validated = qs.op_contract.validate(&CUDA_MTP_CONTRACT, .cuda, &facts, .{ .bytes = bytes }) catch
        return qs.Error.InvalidShape;
    return validated.ticket();
}

const MtpKernels = struct {
    embed_rows: qs.Pipeline,
    add_streams_broadcast: qs.Pipeline,
    mtp_stage: qs.Pipeline,
    mtp_take_row: qs.Pipeline,
    mtp_step_end: qs.Pipeline,
    norm_1024: qs.Pipeline,
    gr_post: qs.Pipeline,
    quantize_q8_1: qs.Pipeline,
    swiglu_quantize_q8_1: qs.Pipeline,
    q80_1_big: qs.Pipeline,
    q80_1_small: qs.Pipeline,
    q80_1_stream: qs.Pipeline,
    q80_2: qs.Pipeline,
    q80_3: qs.Pipeline,
    q80_4: qs.Pipeline,
    q80_5: qs.Pipeline,
    q80_6: qs.Pipeline,
    q80_mma: qs.Pipeline,
    hc_down1_inj: qs.Pipeline,
    hc_down1_noinj: qs.Pipeline,
    hc_down2_inj: qs.Pipeline,
    hc_enc_inj: qs.Pipeline,
    hc_down_small: qs.Pipeline,
    hc_finish_inj: qs.Pipeline,
    hc_up_latent: qs.Pipeline,
    hc_up_enc: qs.Pipeline,
    qsa_kv_post: qs.Pipeline,
    qsa_q_post: qs.Pipeline,
    draft_attn_chunk: qs.Pipeline,
    draft_merge: qs.Pipeline,
    bf16_mmvf: qs.Pipeline,
    route_top8: qs.Pipeline,
    s2_group_resident: qs.Pipeline,
    quantize_q8_0_scaled: qs.Pipeline,
    s2_gu_grouped: qs.Pipeline,
    s2_swiglu: qs.Pipeline,
    s2_down_grouped: qs.Pipeline,
    sigmoid_scale: qs.Pipeline,
    moe_combine: qs.Pipeline,
    w8a8_quantize: qs.Pipeline,
    i8p_rows_1: qs.Pipeline,
    mask_unmapped: qs.Pipeline,
    sampler_top_prob_cluster: qs.Pipeline,

    fn init(dev: qs.Device, gpa: Allocator, dir: []const u8) !MtpKernels {
        const plain: cuda.LaunchAttrs = .{};
        const pdl: cuda.LaunchAttrs = .{ .programmatic_dependent_launch = true };
        const cluster8: cuda.LaunchAttrs = .{ .cluster_dim = .{ 8, 1, 1 } };
        const K = CUDA_MTP_KERNELS;
        const load = ce_mod.Kernels.loadOne;
        return .{
            .embed_rows = try load(dev, gpa, dir, "iq_kernels.cubin", K[0], plain),
            .add_streams_broadcast = try load(dev, gpa, dir, "verify_kernels.cubin", K[1], plain),
            .mtp_stage = try load(dev, gpa, dir, "verify_kernels.cubin", K[2], plain),
            .mtp_take_row = try load(dev, gpa, dir, "verify_kernels.cubin", K[3], plain),
            .mtp_step_end = try load(dev, gpa, dir, "verify_kernels.cubin", K[4], plain),
            .norm_1024 = try load(dev, gpa, dir, "native_qsa.cubin", K[5], plain),
            .gr_post = try load(dev, gpa, dir, "native_gr_postops.cubin", K[6], plain),
            .quantize_q8_1 = try load(dev, gpa, dir, "native_mmvq.cubin", K[7], pdl),
            .swiglu_quantize_q8_1 = try load(dev, gpa, dir, "native_mmvq.cubin", K[8], pdl),
            .q80_1_big = try load(dev, gpa, dir, "native_mmvq.cubin", K[9], pdl),
            .q80_1_small = try load(dev, gpa, dir, "native_mmvq.cubin", K[10], pdl),
            .q80_1_stream = try load(dev, gpa, dir, "native_mmvq.cubin", K[11], pdl),
            .q80_2 = try load(dev, gpa, dir, "native_mmvq.cubin", K[12], pdl),
            .q80_3 = try load(dev, gpa, dir, "native_mmvq.cubin", K[13], pdl),
            .q80_4 = try load(dev, gpa, dir, "native_mmvq.cubin", K[14], pdl),
            .q80_5 = try load(dev, gpa, dir, "native_mmvq.cubin", K[15], pdl),
            .q80_6 = try load(dev, gpa, dir, "native_mmvq.cubin", K[16], pdl),
            .q80_mma = try load(dev, gpa, dir, "native_mmvq.cubin", K[17], pdl),
            .hc_down1_inj = try load(dev, gpa, dir, "hc_fp8_mix.cubin", K[18], plain),
            .hc_down1_noinj = try load(dev, gpa, dir, "hc_fp8_mix.cubin", K[19], plain),
            .hc_down2_inj = try load(dev, gpa, dir, "hc_fp8_mix.cubin", K[20], plain),
            .hc_enc_inj = try load(dev, gpa, dir, "hc_fp8_mix.cubin", K[21], plain),
            .hc_down_small = try load(dev, gpa, dir, "hc_fp8_mix.cubin", K[22], pdl),
            .hc_finish_inj = try load(dev, gpa, dir, "hc_fp8_mix.cubin", K[23], pdl),
            .hc_up_latent = try load(dev, gpa, dir, "hc_fp8_mix.cubin", K[24], pdl),
            .hc_up_enc = try load(dev, gpa, dir, "hc_fp8_mix.cubin", K[25], pdl),
            .qsa_kv_post = try load(dev, gpa, dir, "qsa_dec_fused.cubin", K[26], plain),
            .qsa_q_post = try load(dev, gpa, dir, "qsa_dec_fused.cubin", K[27], plain),
            .draft_attn_chunk = try load(dev, gpa, dir, "qsa_dec_attn.cubin", K[28], pdl),
            .draft_merge = try load(dev, gpa, dir, "qsa_dec_attn.cubin", K[29], pdl),
            .bf16_mmvf = try load(dev, gpa, dir, "native_bf16.cubin", K[30], plain),
            .route_top8 = try load(dev, gpa, dir, "native_router.cubin", K[31], pdl),
            .s2_group_resident = try load(dev, gpa, dir, "s2_expert_grouped.cubin", K[32], plain),
            .quantize_q8_0_scaled = try load(dev, gpa, dir, "quantize_act.cubin", K[33], plain),
            .s2_gu_grouped = try load(dev, gpa, dir, "s2_expert_grouped.cubin", K[34], plain),
            .s2_swiglu = try load(dev, gpa, dir, "s2_expert_grouped.cubin", K[35], plain),
            .s2_down_grouped = try load(dev, gpa, dir, "s2_expert_grouped.cubin", K[36], plain),
            .sigmoid_scale = try load(dev, gpa, dir, "shared_expert.cubin", K[37], pdl),
            .moe_combine = try load(dev, gpa, dir, "native_moe.cubin", K[38], pdl),
            .w8a8_quantize = try load(dev, gpa, dir, "dense_w8a8.cubin", K[39], pdl),
            .i8p_rows_1 = try load(dev, gpa, dir, "i8p_head.cubin", K[40], pdl),
            .mask_unmapped = try load(dev, gpa, dir, "q5k_head.cubin", K[41], plain),
            .sampler_top_prob_cluster = try load(dev, gpa, dir, "sampler.cubin", K[42], cluster8),
        };
    }

    fn deinit(self: *MtpKernels) void {
        inline for (comptime std.meta.fieldNames(MtpKernels)) |name| {
            @field(self, name).deinit();
        }
    }
};

const MtpAddrs = struct {
    fc_embedding: u64 = 0,
    fc_hidden: u64 = 0,
    pre_fc_norm_embedding: u64 = 0,
    pre_fc_norm_hidden: u64 = 0,

    attn_hc_norm: u64 = 0,
    attn_hc_down_codes: u64 = 0,
    attn_hc_down_scales: u64 = 0,
    attn_hc_up_codes: u64 = 0,
    attn_hc_up_scales: u64 = 0,
    attn_hc_inject: u64 = 0,

    mlp_hc_norm: u64 = 0,
    mlp_hc_down_codes: u64 = 0,
    mlp_hc_down_scales: u64 = 0,
    mlp_hc_up_codes: u64 = 0,
    mlp_hc_up_scales: u64 = 0,
    mlp_hc_inject: u64 = 0,

    mixer_hc_norm: u64 = 0,
    mixer_hc_down_codes: u64 = 0,
    mixer_hc_down_scales: u64 = 0,
    mixer_hc_up_codes: u64 = 0,
    mixer_hc_up_scales: u64 = 0,

    q_proj: u64 = 0,
    k_proj: u64 = 0,
    v_proj: u64 = 0,
    o_proj: u64 = 0,
    q_norm: u64 = 0,
    k_norm: u64 = 0,

    router: u64 = 0,
    shexp_gate: u64 = 0,
    shexp_up: u64 = 0,
    shexp_down: u64 = 0,
    shexp_gate_inp: u64 = 0,
};

fn maxDraftChunks(cap: usize) usize {
    const tiles = (cap + 63) / 64;
    const m1: usize = if (tiles < 95) tiles else 95;
    const m2: usize = if (tiles >= 96) ((if (tiles < 255) tiles else 255) + 1) / 2 else 0;
    const m4: usize = if (tiles >= 256) (tiles + 3) / 4 else 0;
    return @max(@as(usize, 1), @max(m1, @max(m2, m4)));
}

// ============================================================================
// MtpDrafter
// ============================================================================
pub const MtpDrafter = struct {
    exec: *ce_mod.CudaExecutor,
    kernels: MtpKernels,
    addrs: MtpAddrs,

    dense_buf: qs.Buffer,
    experts_buf: qs.Buffer,
    experts_base: u64,

    // Single-layer INT8 KV cache + dense identity index table
    kv_buf: qs.Buffer,
    kv_k_q: u64,
    kv_v_q: u64,
    kv_k_scale: u64,
    kv_v_scale: u64,
    ident_buf: qs.Buffer,
    ident_base: u64,
    cap: usize,
    n_draft_chunks: usize,
    attn_scratch_stride: usize,

    // Draft vocabulary subset (base + 512 context slots + tier-2 added rows)
    dvocab_buf: ?qs.Buffer = null,
    dvocab_base: u64 = 0,
    n_dvocab: usize = 0,
    n_base: usize = 0,
    n_tier1: usize = 0,
    n_xcap: usize = 0,
    xbase: usize = 0,
    n_xused: usize = 0,
    tier: usize = 1,
    tier2_recent: usize = 0,
    in_sub: []u8 = &.{},
    tier2: []u8 = &.{},
    xlist: std.ArrayListUnmanaged(i32) = .empty,
    xpend: std.ArrayListUnmanaged(i32) = .empty,
    has_tier2: bool = false,

    // Workspace + pinned host staging
    work_buf: qs.Buffer,
    work_base: u64,
    wo: WorkOffsets,
    host_io: qs.Buffer,
    host_io_base: u64,

    // Prefill record upload buffer (allocated on demand)
    pf_dev_buf: ?qs.Buffer = null,
    pf_dev_cap: usize = 0,

    // Captured CUDA graphs: [tier 0..1][T 1..8], [tier 0..1][chain step 1..7], and prefill [T 1..8]
    round_graphs: [2][MAX_VERIFY_T]?qs.ReplayGraph = .{ @splat(null), @splat(null) },
    step_graphs: [2][MAX_VERIFY_T]?qs.ReplayGraph = .{ @splat(null), @splat(null) },
    prefill_graphs: [MAX_VERIFY_T]?qs.ReplayGraph = @splat(null),

    const HIO_TOK: usize = 0; // MAX_VERIFY_T * 4 = 32
    const HIO_STEP: usize = 64; // 2 * MAX_VERIFY_T * 4 * 4 = 256
    const HIO_POS: usize = 512; // 2 * MAX_VERIFY_T * QSA_NH * 4 = 1024
    const HIO_ROW: usize = 2048; // 8 * 4 = 32 (row[0] = a, row[1] = 0)
    const HIO_OUT: usize = 2304; // MAX_VERIFY_T * 4 = 32
    const HIO_PROB: usize = 2560; // MAX_VERIFY_T * 4 = 32
    const HIO_TOTAL: usize = 4096;

    const WorkOffsets = struct {
        tok: usize,
        step: usize,
        pos: usize,
        row: usize,
        Rin: usize,
        R: usize,
        emb: usize,
        en: usize,
        e2: usize,
        hn: usize,
        h2: usize,
        mixed: usize,
        inj: usize,
        inj2: usize,
        xq: usize,
        hc_codes: usize,
        hc_controls: usize,
        hc_staged: usize,
        hc_norm: usize,
        hc_partials: usize,
        qfull: usize,
        qcur: usize,
        kcur: usize,
        vcur: usize,
        attn: usize,
        attn32: usize,
        attn_scratch: usize,
        bo: usize,
        logits: usize,
        w: usize,
        ids: usize,
        shared: usize,
        parts: usize,
        y: usize,
        sample: usize,
        hit_slot: usize,
        hit_dst: usize,
        hit_count: usize,
        grp_ptr: usize,
        grp_start: usize,
        grp_counts: usize,
        hit_xq: usize,
        hit_xs: usize,
        hit_gu: usize,
        hit_h_q8: usize,
        hit_h_scales: usize,
        sh_gate: usize,
        sh_up: usize,
        sh_g: usize,
        w8_x: usize,
        w8_s: usize,
        head_logits: usize,
        out_ids: usize,
        probs: usize,
        dummy_inj: usize,
        total: usize,

        fn compute(attn_scratch_stride: usize) WorkOffsets {
            var cur: usize = 0;
            const take = struct {
                fn f(c: *usize, bytes: usize) usize {
                    const a = (c.* + 255) & ~@as(usize, 255);
                    c.* = a + bytes;
                    return a;
                }
            }.f;
            const R2 = 2 * MAX_VERIFY_T;
            var o: WorkOffsets = undefined;
            o.tok = take(&cur, MAX_VERIFY_T * 4);
            o.step = take(&cur, R2 * QSA_STEP_COUNT * 4);
            o.pos = take(&cur, R2 * QSA_NH * 4);
            o.row = take(&cur, 64);
            o.Rin = take(&cur, MAX_VERIFY_T * HC_DIM * 4);
            o.R = take(&cur, MAX_VERIFY_T * HC_DIM * 4);
            o.emb = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
            o.en = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
            o.e2 = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
            o.hn = take(&cur, MAX_VERIFY_T * HC_DIM * 4);
            o.h2 = take(&cur, MAX_VERIFY_T * HC_DIM * 4);
            o.mixed = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
            o.inj = take(&cur, MAX_VERIFY_T * HC * 4);
            o.inj2 = take(&cur, MAX_VERIFY_T * HC * 4);
            o.xq = take(&cur, MAX_VERIFY_T * (QSA_NH * QSA_HD / 32) * Q8_1_BLOCK_BYTES);
            o.hc_codes = take(&cur, MAX_VERIFY_T * HC_DIM);
            o.hc_controls = take(&cur, MAX_VERIFY_T * (16 * 5 + 1) * 4);
            o.hc_staged = take(&cur, 4 * HC_DIM * 4);
            o.hc_norm = take(&cur, MAX_VERIFY_T * HC_DIM * 2);
            o.hc_partials = take(&cur, HC_LR * 16 * MAX_VERIFY_T * 4);
            o.qfull = take(&cur, MAX_VERIFY_T * QSA_NH * 2 * QSA_HD * 4);
            o.qcur = take(&cur, MAX_VERIFY_T * QSA_NH * QSA_HD * 4);
            o.kcur = take(&cur, MAX_VERIFY_T * QSA_NKV * QSA_HD * 4);
            o.vcur = take(&cur, MAX_VERIFY_T * QSA_NKV * QSA_HD * 4);
            o.attn = take(&cur, MAX_VERIFY_T * QSA_NH * QSA_HD * 4);
            o.attn32 = take(&cur, MAX_VERIFY_T * QSA_NH * QSA_HD * 4);
            o.attn_scratch = take(&cur, attn_scratch_stride * 4);
            o.bo = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
            o.logits = take(&cur, MAX_VERIFY_T * N_EXPERT * 4);
            o.w = take(&cur, MAX_VERIFY_T * K_USED * 4);
            o.ids = take(&cur, MAX_VERIFY_T * K_USED * 4);
            o.shared = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
            o.parts = take(&cur, MAX_VERIFY_T * K_USED * N_EMBD * 4);
            o.y = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
            o.sample = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
            o.hit_slot = take(&cur, MAX_VERIFY_T * K_USED * 4);
            o.hit_dst = take(&cur, MAX_VERIFY_T * K_USED * 4);
            o.hit_count = take(&cur, 16);
            o.grp_ptr = take(&cur, MAX_VERIFY_T * K_USED * 8);
            o.grp_start = take(&cur, (MAX_VERIFY_T * K_USED + 1) * 4);
            o.grp_counts = take(&cur, 16);
            o.hit_xq = take(&cur, MAX_VERIFY_T * (N_EMBD / 32) * 34);
            o.hit_xs = take(&cur, MAX_VERIFY_T * (N_EMBD / 32) * 4);
            o.hit_gu = take(&cur, K_USED * 2 * FF_EXP * 4);
            o.hit_h_q8 = take(&cur, K_USED * (FF_EXP / 32) * 34);
            o.hit_h_scales = take(&cur, K_USED * (FF_EXP / 32) * 4);
            o.sh_gate = take(&cur, FF_SHARED * 4);
            o.sh_up = take(&cur, FF_SHARED * 4);
            o.sh_g = take(&cur, 16);
            o.w8_x = take(&cur, MAX_VERIFY_T * N_EMBD);
            o.w8_s = take(&cur, MAX_VERIFY_T * 4);
            o.head_logits = take(&cur, N_VOCAB * 4);
            o.out_ids = take(&cur, (MAX_VERIFY_T + 4) * 4);
            o.probs = take(&cur, (MAX_VERIFY_T + 4) * 4);
            o.dummy_inj = take(&cur, HC * 4);
            o.total = (cur + 255) & ~@as(usize, 255);
            return o;
        }
    };

    pub fn init(exec: *ce_mod.CudaExecutor) !MtpDrafter {
        const mtp = exec.pack.mtp orelse return error.UnsupportedPack;
        const gpa = exec.gpa;

        // Validate experts section matches 256 x Q2_0 blobs
        if (mtp.experts.bytes < @as(u64, N_EXPERT) * Q2_BLOB_BYTES) return error.InvalidPack;

        var kernels = try MtpKernels.init(exec.dev, gpa, exec.cubin_dir_owned);
        errdefer kernels.deinit();

        const staging = try gpa.alloc(u8, 64 << 20);
        defer gpa.free(staging);

        var dense_buf = try ce_mod.uploadFileRange(exec.dev, exec.stream, exec.hc, exec.model_fd, mtp.dense.offset, @intCast(mtp.dense.bytes), staging);
        errdefer dense_buf.deinit();
        const dense_base = try cuda.bufferDeviceAddress(dense_buf);

        var experts_buf = try ce_mod.uploadFileRange(exec.dev, exec.stream, exec.hc, exec.model_fd, mtp.experts.offset, N_EXPERT * Q2_BLOB_BYTES, staging);
        errdefer experts_buf.deinit();
        const experts_base = try cuda.bufferDeviceAddress(experts_buf);

        // Resolve dense + HC FP8 tensor device addresses
        const hc_fp8_sec = exec.pack.sections.get("hc_fp8") orelse return error.InvalidPack;
        const hc_fp8_base = try cuda.bufferDeviceAddress(exec.hc_fp8_buf);
        const getDense = struct {
            fn f(tbl: *const basalt_pack.Table, base: u64, sec_off: u64, name: []const u8) !u64 {
                const t = tbl.get(name) orelse return error.InvalidPack;
                return base + (t.data.offset - sec_off);
            }
        }.f;
        const getFp8 = struct {
            fn f(tbl: *const basalt_pack.Table, base: u64, sec_off: u64, name: []const u8) !struct { c: u64, s: u64 } {
                const t = tbl.get(name) orelse return error.InvalidPack;
                const sc = t.scales orelse return error.InvalidPack;
                return .{ .c = base + (t.data.offset - sec_off), .s = base + (sc.offset - sec_off) };
            }
        }.f;

        const attn_dn = try getFp8(&exec.pack.tensors, hc_fp8_base, hc_fp8_sec.offset, "mtp.attn_hyper_connection.input_mix_weight_down.weight");
        const attn_up = try getFp8(&exec.pack.tensors, hc_fp8_base, hc_fp8_sec.offset, "mtp.attn_hyper_connection.input_mix_weight_up.weight");
        const mlp_dn = try getFp8(&exec.pack.tensors, hc_fp8_base, hc_fp8_sec.offset, "mtp.mlp_hyper_connection.input_mix_weight_down.weight");
        const mlp_up = try getFp8(&exec.pack.tensors, hc_fp8_base, hc_fp8_sec.offset, "mtp.mlp_hyper_connection.input_mix_weight_up.weight");
        const mix_dn = try getFp8(&exec.pack.tensors, hc_fp8_base, hc_fp8_sec.offset, "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
        const mix_up = try getFp8(&exec.pack.tensors, hc_fp8_base, hc_fp8_sec.offset, "mtp.hyper_connection_mixer.input_mix_weight_up.weight");

        const addrs: MtpAddrs = .{
            .fc_embedding = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "fc_embedding.weight"),
            .fc_hidden = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "fc_hidden.weight"),
            .pre_fc_norm_embedding = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "pre_fc_norm_embedding.weight"),
            .pre_fc_norm_hidden = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "pre_fc_norm_hidden.weight"),
            .attn_hc_norm = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "attn_hyper_connection.hc_norm.weight"),
            .attn_hc_down_codes = attn_dn.c,
            .attn_hc_down_scales = attn_dn.s,
            .attn_hc_up_codes = attn_up.c,
            .attn_hc_up_scales = attn_up.s,
            .attn_hc_inject = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "attn_hyper_connection.block_inject_weight.weight"),
            .mlp_hc_norm = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "mlp_hyper_connection.hc_norm.weight"),
            .mlp_hc_down_codes = mlp_dn.c,
            .mlp_hc_down_scales = mlp_dn.s,
            .mlp_hc_up_codes = mlp_up.c,
            .mlp_hc_up_scales = mlp_up.s,
            .mlp_hc_inject = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "mlp_hyper_connection.block_inject_weight.weight"),
            .mixer_hc_norm = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "hyper_connection_mixer.hc_norm.weight"),
            .mixer_hc_down_codes = mix_dn.c,
            .mixer_hc_down_scales = mix_dn.s,
            .mixer_hc_up_codes = mix_up.c,
            .mixer_hc_up_scales = mix_up.s,
            .q_proj = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "self_attn.q_proj.weight"),
            .k_proj = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "self_attn.k_proj.weight"),
            .v_proj = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "self_attn.v_proj.weight"),
            .o_proj = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "self_attn.o_proj.weight"),
            .q_norm = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "self_attn.q_norm.weight"),
            .k_norm = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "self_attn.k_norm.weight"),
            .router = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "mlp.gate.weight"),
            .shexp_gate = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "mlp.shared_expert.gate_proj.weight"),
            .shexp_up = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "mlp.shared_expert.up_proj.weight"),
            .shexp_down = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "mlp.shared_expert.down_proj.weight"),
            .shexp_gate_inp = try getDense(&mtp.tensors, dense_base, mtp.dense.offset, "mlp.shared_expert_gate.weight"),
        };

        // Allocate single-layer INT8 KV cache
        const n_pages = (exec.max_cells + QSA_PAGE_SIZE - 1) / QSA_PAGE_SIZE;
        const kv_code_bytes = ((n_pages * QSA_NKV * QSA_PAGE_SIZE * QSA_HD) + 255) & ~@as(usize, 255);
        const kv_scale_bytes = ((n_pages * QSA_NKV * QSA_PAGE_SIZE * (QSA_HD / 64) * 2) + 255) & ~@as(usize, 255);
        const kv_total = 2 * kv_code_bytes + 2 * kv_scale_bytes;
        var kv_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, kv_total, .device_local, exec.hc);
        errdefer kv_buf.deinit();
        try ce_mod.zeroDeviceBuf(exec.stream, kv_buf, staging);
        const kv_base = try cuda.bufferDeviceAddress(kv_buf);

        // Dense attention cap (always >= 8192 so q4_moe::draft_attn_chunk runs)
        const cap = @max(@as(usize, 8192), (exec.max_cells + 63) & ~@as(usize, 63));
        const n_draft_chunks = maxDraftChunks(cap);
        const attn_scratch_stride = ((cap + 63) / 64) * QSA_NH * (QSA_HD + 2);

        var ident_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, cap * 4, .device_local, exec.hc);
        errdefer ident_buf.deinit();
        {
            const id_host = try gpa.alloc(i32, cap);
            defer gpa.free(id_host);
            for (0..cap) |i| id_host[i] = @intCast(i);
            try ident_buf.copyFromHost(exec.stream, 0, std.mem.sliceAsBytes(id_host));
        }

        const wo = WorkOffsets.compute(attn_scratch_stride);
        var work_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, wo.total, .device_local, exec.hc);
        errdefer work_buf.deinit();
        try ce_mod.zeroDeviceBuf(exec.stream, work_buf, staging);

        var host_io = try qs.Buffer.allocDomainWithHoldContext(exec.dev, HIO_TOTAL, .host_pinned, exec.hc);
        errdefer host_io.deinit();
        @memset(host_io.sliceAs(u8, HIO_TOTAL).?, 0);

        var self: MtpDrafter = .{
            .exec = exec,
            .kernels = kernels,
            .addrs = addrs,
            .dense_buf = dense_buf,
            .experts_buf = experts_buf,
            .experts_base = experts_base,
            .kv_buf = kv_buf,
            .kv_k_q = kv_base,
            .kv_v_q = kv_base + kv_code_bytes,
            .kv_k_scale = kv_base + 2 * kv_code_bytes,
            .kv_v_scale = kv_base + 2 * kv_code_bytes + kv_scale_bytes,
            .ident_buf = ident_buf,
            .ident_base = try cuda.bufferDeviceAddress(ident_buf),
            .cap = cap,
            .n_draft_chunks = n_draft_chunks,
            .attn_scratch_stride = attn_scratch_stride,
            .work_buf = work_buf,
            .work_base = try cuda.bufferDeviceAddress(work_buf),
            .wo = wo,
            .host_io = host_io,
            .host_io_base = try cuda.bufferDeviceAddress(host_io),
        };
        errdefer self.deinit();

        // Parse optional draft_vocab subset (base + 512 context rows + tier-2 added rows)
        if (mtp.draft_vocab) |dv| {
            const n_raw: usize = @intCast(dv.bytes / 4);
            const raw_ids = try gpa.alloc(i32, n_raw);
            defer gpa.free(raw_ids);
            try ce_mod.cPreadAll(exec.model_fd, dv.offset, std.mem.sliceAsBytes(raw_ids));
            for (raw_ids) |id| {
                if (id < 0 or id >= N_VOCAB) return error.InvalidPack;
            }
            var n_base: usize = n_raw;
            for (1..n_raw) |i| {
                if (raw_ids[i] < raw_ids[i - 1]) {
                    n_base = i;
                    break;
                }
            }
            const n_xcap: usize = DRAFT_CTX_ROWS;
            if (n_raw + n_xcap > N_VOCAB) return error.InvalidPack;

            const n_dvocab = n_raw + n_xcap;
            const map = try gpa.alloc(i32, n_dvocab);
            defer gpa.free(map);
            @memcpy(map[0..n_base], raw_ids[0..n_base]);
            @memset(map[n_base .. n_base + n_xcap], -1);
            @memcpy(map[n_base + n_xcap ..], raw_ids[n_base..n_raw]);

            var dv_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, n_dvocab * 4, .device_local, exec.hc);
            errdefer dv_buf.deinit();
            try dv_buf.copyFromHost(exec.stream, 0, std.mem.sliceAsBytes(map));

            self.dvocab_buf = dv_buf;
            self.dvocab_base = try cuda.bufferDeviceAddress(dv_buf);
            self.n_dvocab = n_dvocab;
            self.n_base = n_base;
            self.n_tier1 = n_base + n_xcap;
            self.n_xcap = n_xcap;
            self.xbase = n_base;
            self.n_xused = 0;

            self.in_sub = try gpa.alloc(u8, N_VOCAB);
            @memset(self.in_sub, 0);
            for (raw_ids) |id| self.in_sub[@intCast(id)] = 1;

            if (n_base < n_raw) {
                self.has_tier2 = true;
                self.tier2 = try gpa.alloc(u8, N_VOCAB);
                @memset(self.tier2, 0);
                for (raw_ids[n_base..n_raw]) |id| self.tier2[@intCast(id)] = 1;
                for (raw_ids[0..n_base]) |id| self.tier2[@intCast(id)] = 0;
                self.tier = 0;
            } else {
                self.tier = 1;
            }
        }

        return self;
    }

    pub fn deinit(self: *MtpDrafter) void {
        const gpa = self.exec.gpa;
        for (&self.round_graphs) |*row| {
            for (row) |*g| {
                if (g.*) |*rg| rg.deinit();
                g.* = null;
            }
        }
        for (&self.step_graphs) |*row| {
            for (row) |*g| {
                if (g.*) |*rg| rg.deinit();
                g.* = null;
            }
        }
        for (&self.prefill_graphs) |*g| {
            if (g.*) |*rg| rg.deinit();
            g.* = null;
        }
        if (self.pf_dev_buf) |*b| b.deinit();
        if (self.dvocab_buf) |*b| b.deinit();
        if (self.in_sub.len > 0) gpa.free(self.in_sub);
        if (self.tier2.len > 0) gpa.free(self.tier2);
        self.xlist.deinit(gpa);
        self.xpend.deinit(gpa);
        self.host_io.deinit();
        self.work_buf.deinit();
        self.ident_buf.deinit();
        self.kv_buf.deinit();
        self.experts_buf.deinit();
        self.dense_buf.deinit();
        self.kernels.deinit();
        self.* = undefined;
    }

    inline fn wptr(self: *const MtpDrafter, off: usize) u64 {
        return self.work_base + off;
    }
    inline fn hptr(self: *const MtpDrafter, off: usize) u64 {
        return self.host_io_base + off;
    }
    inline fn hostI32(self: *MtpDrafter, off: usize, len: usize) []i32 {
        return self.host_io.sliceAs(i32, HIO_TOTAL / 4).?[off / 4 ..][0..len];
    }
    inline fn hostF32(self: *MtpDrafter, off: usize, len: usize) []f32 {
        return self.host_io.sliceAs(f32, HIO_TOTAL / 4).?[off / 4 ..][0..len];
    }

    pub fn warm(self: *MtpDrafter) !void {
        const n_tiers: usize = if (self.has_tier2) 2 else 1;
        for (0..n_tiers) |tier| {
            for (1..MAX_VERIFY_T + 1) |t| {
                if (self.round_graphs[tier][t - 1] == null) {
                    self.round_graphs[tier][t - 1] = try self.captureRound(t, tier);
                }
            }
            for (1..MAX_VERIFY_T - 1) |j| {
                if (self.step_graphs[tier][j] == null) {
                    self.step_graphs[tier][j] = try self.captureStep(j, tier);
                }
            }
        }
        for (1..MAX_VERIFY_T + 1) |t| {
            if (self.prefill_graphs[t - 1] == null) {
                self.prefill_graphs[t - 1] = try self.capturePrefill(t);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Dynamic Context Rows (exact Basalt decode/mtp/context.cpp)
    // ------------------------------------------------------------------------
    fn ctxNote(self: *MtpDrafter, tok: i32) !void {
        if (self.n_xcap == 0 or tok < 0 or tok >= N_VOCAB) return;
        const u: usize = @intCast(tok);
        if (self.in_sub[u] != 0) return;
        if (self.xlist.items.len + self.xpend.items.len >= self.n_xcap) return;
        self.in_sub[u] = 1;
        try self.xpend.append(self.exec.gpa, tok);
    }

    fn ctxFlush(self: *MtpDrafter) !void {
        if (self.xpend.items.len == 0) return;
        const dv_buf = &(self.dvocab_buf orelse return);
        const n = self.xpend.items.len;
        const at = self.xbase + self.n_xused;
        try dv_buf.copyFromHost(self.exec.stream, at * 4, std.mem.sliceAsBytes(self.xpend.items));
        try self.xlist.appendSlice(self.exec.gpa, self.xpend.items);
        self.n_xused += n;
        self.xpend.clearRetainingCapacity();
    }

    pub fn beginRequest(self: *MtpDrafter, prompt: []const i32) !void {
        self.tier2_recent = 0;
        self.tier = if (self.has_tier2) 0 else 1;
        if (self.n_xcap == 0) return;
        for (self.xlist.items) |t| self.in_sub[@intCast(t)] = 0;
        for (self.xpend.items) |t| self.in_sub[@intCast(t)] = 0;
        if (self.n_xused > 0) {
            var neg: [DRAFT_CTX_ROWS]i32 = @splat(-1);
            try self.dvocab_buf.?.copyFromHost(self.exec.stream, self.xbase * 4, std.mem.sliceAsBytes(neg[0..self.n_xused]));
        }
        self.xlist.clearRetainingCapacity();
        self.xpend.clearRetainingCapacity();
        self.n_xused = 0;

        const cap: usize = @min(self.n_xcap, DRAFT_CTX_PROMPT_ROWS);
        var from: usize = 0;
        var distinct: usize = 0;
        var i: usize = prompt.len;
        while (i > 0) {
            i -= 1;
            const t = prompt[i];
            if (t < 0 or t >= N_VOCAB or self.in_sub[@intCast(t)] != 0) continue;
            if (distinct == cap) {
                from = i + 1;
                break;
            }
            self.in_sub[@intCast(t)] = 2;
            distinct += 1;
        }
        for (prompt[from..]) |t| {
            if (t >= 0 and t < N_VOCAB and self.in_sub[@intCast(t)] == 2) self.in_sub[@intCast(t)] = 0;
        }
        for (prompt[from..]) |t| {
            try self.ctxNote(t);
        }
        try self.ctxFlush();
    }

    // ------------------------------------------------------------------------
    // MTP Prompt Prefill (K/V append in groups of MAX_VERIFY_T = 8 in one CB)
    // ------------------------------------------------------------------------
    pub fn prefill(self: *MtpDrafter, r_rows_dev: u64, next_tokens: []const i32, cell0: usize) !void {
        const n = next_tokens.len;
        if (n == 0) return;
        const gpa = self.exec.gpa;
        const per_row: usize = 1 + QSA_STEP_COUNT + QSA_NH;
        const total_ints = n * per_row;
        if (self.pf_dev_cap < total_ints) {
            if (self.pf_dev_buf) |*b| b.deinit();
            self.pf_dev_buf = try qs.Buffer.allocDomainWithHoldContext(self.exec.dev, total_ints * 4, .device_local, self.exec.hc);
            self.pf_dev_cap = total_ints;
        }
        const rec = try gpa.alloc(i32, total_ints);
        defer gpa.free(rec);
        const tk = rec[0..n];
        const stp = rec[n .. n + 4 * n];
        const ps = rec[n + 4 * n .. total_ints];
        for (0..n) |i| {
            const cell: i32 = @intCast(cell0 + i);
            tk[i] = next_tokens[i];
            stp[i * 4 + 0] = cell;
            stp[i * 4 + 1] = cell + 1;
            stp[i * 4 + 2] = @divTrunc(cell + 1, 4);
            stp[i * 4 + 3] = cell + 1;
            for (0..QSA_NH) |h| ps[i * QSA_NH + h] = cell;
        }
        try self.pf_dev_buf.?.copyFromHost(self.exec.stream, 0, std.mem.sliceAsBytes(rec));
        const d_tk = try cuda.bufferDeviceAddress(self.pf_dev_buf.?);
        const d_stp = d_tk + n * 4;
        const d_ps = d_stp + 4 * n * 4;

        const ticket = try mintMtpTicket(self.work_buf.raw, self.wo.total);
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        const ce = CudaEnc.init(&enc, ticket);

        var c: usize = 0;
        while (c < n) : (c += MAX_VERIFY_T) {
            const t: usize = @min(MAX_VERIFY_T, n - c);
            if (self.prefill_graphs[t - 1] == null) {
                self.prefill_graphs[t - 1] = try self.capturePrefill(t);
            }
            var stage: MtpStageArgs = .{
                .ns = 3,
                .fdst = self.wptr(self.wo.Rin),
                .fsrc = r_rows_dev + @as(u64, c) * HC_DIM * 4,
                .n4 = @intCast((t * HC_DIM) / 4),
            };
            stage.s[0] = .{ .dst = self.wptr(self.wo.tok), .src = d_tk + c * 4, .n = @intCast(t) };
            stage.s[1] = .{ .dst = self.wptr(self.wo.step), .src = d_stp + c * 16, .n = @intCast(t * 4) };
            stage.s[2] = .{ .dst = self.wptr(self.wo.pos), .src = d_ps + c * QSA_NH * 4, .n = @intCast(t * QSA_NH) };
            const fb: u32 = @intCast(@min((@as(usize, @intCast(stage.n4)) + 255) / 256, 30));
            try ce.bind(self.kernels.mtp_stage);
            try ce.setBytes(&stage, @sizeOf(MtpStageArgs), 0);
            try ce.launch(.{ @as(u32, @intCast(stage.ns)) + fb, 1, 1 }, .{ 256, 1, 1 });

            try self.prefill_graphs[t - 1].?.replay(&enc, &.{});
        }
        enc.end();
        _ = try cmd.commitAndWait();
    }

    // ------------------------------------------------------------------------
    // MTP Draft Round (catch-up T rows + chain steps 0..max_drafts-1)
    // ------------------------------------------------------------------------
    pub fn draft(
        self: *MtpDrafter,
        t: usize,
        tokens: []const i32,
        pos: usize,
        accepted: usize,
        out_drafts: []i32,
        out_probs: []f32,
        cum: *const DraftCumAdapt,
    ) !usize {
        if (t < 1 or t > MAX_VERIFY_T or accepted >= t) return error.InvalidShape;
        const max_steps: usize = @min(MAX_VERIFY_T - 1, @min(out_drafts.len, out_probs.len));
        if (max_steps == 0) return 0;

        if (self.n_xcap > 0) {
            for (0..accepted + 1) |i| try self.ctxNote(tokens[i]);
            try self.ctxFlush();
        }
        if (self.has_tier2) {
            for (0..t) |i| {
                const tok = tokens[i];
                if (tok >= 0 and tok < N_VOCAB and self.tier2[@intCast(tok)] != 0) self.tier2_recent = 32;
            }
            self.tier = if (self.tier2_recent > 0) 1 else 0;
            if (self.tier2_recent > 0) self.tier2_recent -= 1;
        }
        const tier = self.tier;

        // Ensure round graph and chain step graphs are captured for (tier, t)
        if (self.round_graphs[tier][t - 1] == null) {
            self.round_graphs[tier][t - 1] = try self.captureRound(t, tier);
        }
        for (1..max_steps) |j| {
            if (self.step_graphs[tier][j] == null) {
                self.step_graphs[tier][j] = try self.captureStep(j, tier);
            }
        }

        // Populate pinned host staging
        const h_tok = self.hostI32(HIO_TOK, MAX_VERIFY_T);
        const h_step = self.hostI32(HIO_STEP, 2 * MAX_VERIFY_T * 4);
        const h_pos = self.hostI32(HIO_POS, 2 * MAX_VERIFY_T * QSA_NH);
        const h_row = self.hostI32(HIO_ROW, 4);
        const h_out = self.hostI32(HIO_OUT, MAX_VERIFY_T);
        const h_prob = self.hostF32(HIO_PROB, MAX_VERIFY_T);

        const putRow = struct {
            fn f(step_buf: []i32, pos_buf: []i32, row: usize, cell_u: usize) void {
                const cell: i32 = @intCast(cell_u);
                step_buf[row * 4 + 0] = cell;
                step_buf[row * 4 + 1] = cell + 1;
                step_buf[row * 4 + 2] = @divTrunc(cell + 1, 4);
                step_buf[row * 4 + 3] = cell + 1;
                for (0..QSA_NH) |h| pos_buf[row * QSA_NH + h] = cell;
            }
        }.f;

        for (0..t) |i| {
            h_tok[i] = tokens[i];
            putRow(h_step, h_pos, i, pos + i);
        }
        putRow(h_step, h_pos, 2 * MAX_VERIFY_T - 1, pos + accepted);
        for (1..max_steps) |j| {
            putRow(h_step, h_pos, MAX_VERIFY_T + j - 1, pos + accepted + j);
        }
        for (0..max_steps) |j| @atomicStore(i32, &h_out[j], -1, .release);
        h_row[0] = @intCast(accepted);
        @atomicStore(i32, &h_row[1], 0, .seq_cst);

        // Launch round graph asynchronously and spin on pinned h_out[0] (matching Basalt draft.cpp).
        {
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.round_graphs[tier][t - 1].?.replay(&enc, &.{});
            enc.end();
            try cmd.commitAsync();
        }
        while (@atomicLoad(i32, &h_out[0], .acquire) < 0) std.atomic.spinLoopHint();
        out_drafts[0] = @atomicLoad(i32, &h_out[0], .acquire);
        out_probs[0] = @atomicLoad(f32, &h_prob[0], .acquire);
        var n_drafts: usize = 1;

        // Chain steps 1..max_steps-1 gated by Basalt's exact cumulative draft rule
        var j: usize = 1;
        while (j < max_steps and cum.keep(out_probs[0..n_drafts], j - 1)) : (j += 1) {
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.step_graphs[tier][j].?.replay(&enc, &.{});
            enc.end();
            try cmd.commitAsync();

            while (@atomicLoad(i32, &h_out[j], .acquire) < 0) std.atomic.spinLoopHint();
            out_drafts[j] = @atomicLoad(i32, &h_out[j], .acquire);
            out_probs[j] = @atomicLoad(f32, &h_prob[j], .acquire);
            n_drafts += 1;
        }

        return n_drafts;
    }

    // ------------------------------------------------------------------------
    // Graph Capture: Prefill (K/V only), Round (T catch-up + draft 0), and Chain Step j
    // ------------------------------------------------------------------------
    fn capturePrefill(self: *MtpDrafter, t: usize) !qs.ReplayGraph {
        var g = qs.ReplayGraph.init(self.exec.gpa);
        errdefer g.deinit();
        const ticket = try mintMtpTicket(self.work_buf.raw, self.wo.total);
        var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = CudaEnc.init(&rec_enc, ticket);
        try self.encodeForward(ce, t, 0, false, false, false, 0);
        try g.bakeReplayBatch();
        try self.exec.preuploadGraph(&g);
        return g;
    }
    fn captureRound(self: *MtpDrafter, t: usize, tier: usize) !qs.ReplayGraph {
        var g = qs.ReplayGraph.init(self.exec.gpa);
        errdefer g.deinit();
        const ticket = try mintMtpTicket(self.work_buf.raw, self.wo.total);
        var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = CudaEnc.init(&rec_enc, ticket);
        const ra: usize = 2 * MAX_VERIFY_T - 1;
        const rows: usize = 2 * MAX_VERIFY_T;

        // Stage all per-round host inputs + verify window residuals [t][HC_DIM] -> Rin_
        var stage: MtpStageArgs = .{
            .ns = 4,
            .fdst = self.wptr(self.wo.Rin),
            .fsrc = self.exec.lastWindowResidualAddr(),
            .n4 = @intCast((t * HC_DIM) / 4),
        };
        stage.s[0] = .{ .dst = self.wptr(self.wo.tok), .src = self.hptr(HIO_TOK), .n = @intCast(t) };
        stage.s[1] = .{ .dst = self.wptr(self.wo.step), .src = self.hptr(HIO_STEP), .n = @intCast(rows * 4) };
        stage.s[2] = .{ .dst = self.wptr(self.wo.pos), .src = self.hptr(HIO_POS), .n = @intCast(rows * QSA_NH) };
        stage.s[3] = .{ .dst = self.wptr(self.wo.row), .src = self.hptr(HIO_ROW), .n = 2 };
        const fb: u32 = @intCast(@min((@as(usize, @intCast(stage.n4)) + 255) / 256, 30));
        try ce.bind(self.kernels.mtp_stage);
        try ce.setBytes(&stage, @sizeOf(MtpStageArgs), 0);
        try ce.launch(.{ 4 + fb, 1, 1 }, .{ 256, 1, 1 });

        // Catch-up K/V append over T rows
        try self.encodeForward(ce, t, 0, false, false, false, tier);
        // Full draft step 0 reusing catch-up row `accepted`
        try self.encodeForward(ce, 1, ra, true, true, false, tier);
        try self.encodeStepEnd(ce, 0);
        try g.bakeReplayBatch();
        try self.exec.preuploadGraph(&g);
        return g;
    }

    fn captureStep(self: *MtpDrafter, j: usize, tier: usize) !qs.ReplayGraph {
        var g = qs.ReplayGraph.init(self.exec.gpa);
        errdefer g.deinit();
        const ticket = try mintMtpTicket(self.work_buf.raw, self.wo.total);
        var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = CudaEnc.init(&rec_enc, ticket);
        const step_row = MAX_VERIFY_T + j - 1;
        // Chain step j reads residual left in R_ and token left in tok_[0] by previous step!
        try self.encodeForward(ce, 1, step_row, true, false, true, tier);
        try self.encodeStepEnd(ce, j);
        try g.bakeReplayBatch();
        try self.exec.preuploadGraph(&g);
        return g;
    }

    fn encodeStepEnd(self: *const MtpDrafter, ce: CudaEnc, j: usize) qs.Error!void {
        const out_ids = self.wptr(self.wo.out_ids);
        const row_zero = self.wptr(self.wo.row) + 4; // h_row[1] == 0
        const tok_dst = self.wptr(self.wo.tok);
        const m_out = self.hptr(HIO_OUT);
        const j_i32: i32 = @intCast(j);
        const probs = self.wptr(self.wo.probs);
        const m_prob = self.hptr(HIO_PROB);
        const cond: StepEndCond = .{};
        const n_cond: i32 = 0;
        const null_p: u64 = 0;

        try ce.bind(self.kernels.mtp_step_end);
        try ce.setBytes(&out_ids, 8, 0);
        try ce.setBytes(&row_zero, 8, 1);
        try ce.setBytes(&tok_dst, 8, 2);
        try ce.setBytes(&m_out, 8, 3);
        try ce.setBytes(&j_i32, 4, 4);
        try ce.setBytes(&probs, 8, 5);
        try ce.setBytes(&m_prob, 8, 6);
        try ce.setBytes(&cond, @sizeOf(StepEndCond), 7);
        try ce.setBytes(&n_cond, 4, 8);
        try ce.setBytes(&null_p, 8, 9);
        try ce.setBytes(&null_p, 8, 10);
        try ce.launch(.{ 1, 1, 1 }, .{ 1, 1, 1 });
    }

    // ------------------------------------------------------------------------
    // Core Forward Pass (mirrors Basalt decode/mtp/forward.cpp verbatim)
    // ------------------------------------------------------------------------
    fn encodeForward(
        self: *const MtpDrafter,
        ce: CudaEnc,
        t: usize,
        step_row0: usize,
        full: bool,
        reuse_row: bool,
        from_prev_r: bool,
        tier: usize,
    ) qs.Error!void {
        const t_i32: i32 = @intCast(t);
        const t_u32: u32 = @intCast(t);
        const rope: RopeArgs = .{};
        const page_table_addr = try cuda.bufferDeviceAddress(self.exec.qsa_page_table_buf);

        const step_p = self.wptr(self.wo.step + step_row0 * 4 * 4);
        const pos_p = self.wptr(self.wo.pos + step_row0 * QSA_NH * 4);

        if (reuse_row) {
            // Take accepted row `a` from catch-up R_, inj_, mixed_ into row 0
            const r_p = self.wptr(self.wo.R);
            const r_s: i64 = HC_DIM;
            const i_p = self.wptr(self.wo.inj);
            const i_s: i64 = HC;
            const m_p = self.wptr(self.wo.mixed);
            const m_s: i64 = N_EMBD;
            const row_p = self.wptr(self.wo.row);
            const total: usize = HC_DIM + HC + N_EMBD;
            const blocks: u32 = @intCast(@min((total + 255) / 256, 64));
            try ce.bind(self.kernels.mtp_take_row);
            try ce.setBytes(&r_p, 8, 0);
            try ce.setBytes(&r_s, 8, 1);
            try ce.setBytes(&i_p, 8, 2);
            try ce.setBytes(&i_s, 8, 3);
            try ce.setBytes(&m_p, 8, 4);
            try ce.setBytes(&m_s, 8, 5);
            try ce.setBytes(&row_p, 8, 6);
            try ce.launch(.{ blocks, 1, 1 }, .{ 256, 1, 1 });

            try self.encodeQuantQ81(ce, self.wptr(self.wo.mixed), self.wptr(self.wo.xq), N_EMBD);
        } else {
            // 1. Embedding branch: embed_rows -> norm<1024> -> q8_1 -> fc_embedding
            {
                const emb_type: i32 = NATIVE_TYPE_Q8_0;
                const emb_base = try cuda.bufferDeviceAddress(self.exec.emb_buf);
                const hot_rows: i64 = 0;
                const row_bytes: u64 = Q8_0_ROW_BYTES_2048;
                const tok_p = self.wptr(self.wo.tok);
                const n_embd_i64: i64 = N_EMBD;
                const emb_out = self.wptr(self.wo.emb);
                try ce.bind(self.kernels.embed_rows);
                try ce.setBytes(&emb_type, 4, 0);
                try ce.setBytes(&emb_base, 8, 1);
                try ce.setBytes(&emb_base, 8, 2);
                try ce.setBytes(&hot_rows, 8, 3);
                try ce.setBytes(&row_bytes, 8, 4);
                try ce.setBytes(&tok_p, 8, 5);
                try ce.setBytes(&n_embd_i64, 8, 6);
                try ce.setBytes(&emb_out, 8, 7);
                try ce.launch(.{ t_u32, 1, 1 }, .{ 128, 1, 1 });
            }
            try self.encodeNorm1024(ce, self.wptr(self.wo.emb), self.addrs.pre_fc_norm_embedding, self.wptr(self.wo.en), N_EMBD, t);
            try self.encodeQuantQ81(ce, self.wptr(self.wo.en), self.wptr(self.wo.xq), t_i32 * @as(i32, N_EMBD));
            try self.encodeQ80Mmvq(ce, self.addrs.fc_embedding, self.wptr(self.wo.xq), self.wptr(self.wo.e2), N_EMBD, N_EMBD, t, false);

            // 2. Hidden branch: norm<1024> over [t][HC_DIM] -> fc_hidden per stream (chunks of 8 cols)
            const r_in = if (from_prev_r) self.wptr(self.wo.R) else self.wptr(self.wo.Rin);
            try self.encodeNorm1024(ce, r_in, self.addrs.pre_fc_norm_hidden, self.wptr(self.wo.hn), HC_DIM, t);
            var c0: usize = 0;
            while (c0 < t * HC) : (c0 += 8) {
                const nc: usize = @min(@as(usize, 8), t * HC - c0);
                const hn_p = self.wptr(self.wo.hn) + c0 * N_EMBD * 4;
                const h2_p = self.wptr(self.wo.h2) + c0 * N_EMBD * 4;
                try self.encodeQuantQ81(ce, hn_p, self.wptr(self.wo.xq), @intCast(nc * N_EMBD));
                try self.encodeQ80Mmvq(ce, self.addrs.fc_hidden, self.wptr(self.wo.xq), h2_p, N_EMBD, N_EMBD, nc, false);
            }

            // 3. R = h2 + broadcast(e2)
            {
                const h2_p = self.wptr(self.wo.h2);
                const e2_p = self.wptr(self.wo.e2);
                const r_p = self.wptr(self.wo.R);
                const n_embd_i64: i64 = N_EMBD;
                const hc_i32: i32 = HC;
                try ce.bind(self.kernels.add_streams_broadcast);
                try ce.setBytes(&h2_p, 8, 0);
                try ce.setBytes(&e2_p, 8, 1);
                try ce.setBytes(&r_p, 8, 2);
                try ce.setBytes(&n_embd_i64, 8, 3);
                try ce.setBytes(&hc_i32, 4, 4);
                try ce.launch(.{ (HC_DIM + 255) / 256, t_u32, 1 }, .{ 256, 1, 1 });
            }

            // 4. Attention Hyper-Connection Read (Mode::None, Inject = true)
            try self.encodeHcReadNone(
                ce,
                t,
                self.wptr(self.wo.R),
                self.addrs.attn_hc_norm,
                self.addrs.attn_hc_down_codes,
                self.addrs.attn_hc_down_scales,
                self.addrs.attn_hc_inject,
                self.addrs.attn_hc_up_codes,
                self.addrs.attn_hc_up_scales,
                self.wptr(self.wo.mixed),
                self.wptr(self.wo.inj),
            );

            // 5. K/V projections + fused K norm/RoPE/INT8 KV append
            try self.encodeQuantQ81(ce, self.wptr(self.wo.mixed), self.wptr(self.wo.xq), t_i32 * @as(i32, N_EMBD));
            try self.encodeQ80Mmvq(ce, self.addrs.k_proj, self.wptr(self.wo.xq), self.wptr(self.wo.kcur), N_EMBD, QSA_NKV * QSA_HD, t, false);
            try self.encodeQ80Mmvq(ce, self.addrs.v_proj, self.wptr(self.wo.xq), self.wptr(self.wo.vcur), N_EMBD, QSA_NKV * QSA_HD, t, false);
            {
                const kp: QsaDecKvPost = .{
                    .kcur = self.wptr(self.wo.kcur),
                    .vcur = self.wptr(self.wo.vcur),
                    .pos_k = pos_p,
                    .pos_stride = QSA_NH,
                    .k_norm = self.addrs.k_norm,
                    .steps = step_p,
                    .k_q = self.kv_k_q,
                    .v_q = self.kv_v_q,
                    .k_scale = self.kv_k_scale,
                    .v_scale = self.kv_v_scale,
                    .page_table = page_table_addr,
                    .idx_raw = 0, // dense attention: skip indexer!
                    .eps = RMS_EPS,
                    .part = 0,
                };
                const n_kv: i32 = QSA_NKV;
                const pg: i32 = QSA_PAGE_SIZE;
                try ce.bind(self.kernels.qsa_kv_post);
                try ce.setBytes(&kp, @sizeOf(QsaDecKvPost), 0);
                try ce.setBytes(&t_i32, 4, 1);
                try ce.setBytes(&n_kv, 4, 2);
                try ce.setBytes(&pg, 4, 3);
                try ce.setBytes(&rope, @sizeOf(RopeArgs), 4);
                try ce.launch(.{ t_u32 * @as(u32, QSA_NKV), 1, 1 }, .{ 256, 1, 1 });
            }
        }

        if (!full) return;

        // 6. Query projection (Stream = true) + Q split/norm/RoPE
        try self.encodeQ80Mmvq(ce, self.addrs.q_proj, self.wptr(self.wo.xq), self.wptr(self.wo.qfull), N_EMBD, QSA_NH * 2 * QSA_HD, 1, true);
        {
            const qp: QsaDecQPost = .{
                .q_full = self.wptr(self.wo.qfull),
                .qcur = self.wptr(self.wo.qcur),
                .pos_q = pos_p,
                .q_norm = self.addrs.q_norm,
                .q_idx = 0,
                .eps = RMS_EPS,
                .part = 0,
            };
            const one: i32 = 1;
            const n_head: i32 = QSA_NH;
            const idx_heads: i32 = ce_mod.QSA_IQ;
            try ce.bind(self.kernels.qsa_q_post);
            try ce.setBytes(&qp, @sizeOf(QsaDecQPost), 0);
            try ce.setBytes(&one, 4, 1);
            try ce.setBytes(&n_head, 4, 2);
            try ce.setBytes(&idx_heads, 4, 3);
            try ce.setBytes(&rope, @sizeOf(RopeArgs), 4);
            try ce.launch(.{ QSA_NH, 1, 1 }, .{ 256, 1, 1 });
        }

        // 7. Dense Draft Attention (`draft_attn_chunk` + `draft_merge`, also gates + quantizes Q8_1 -> `xq`)
        {
            const aa: AttnArgs = .{
                .q = self.wptr(self.wo.qcur),
                .p = .{
                    .k_q = self.kv_k_q,
                    .v_q = self.kv_v_q,
                    .k_scale = self.kv_k_scale,
                    .v_scale = self.kv_v_scale,
                    .page_table = page_table_addr,
                },
                .ids = self.ident_base,
                .steps = step_p,
                .n_kv_heads = QSA_NKV,
                .page_size = QSA_PAGE_SIZE,
                .n_chunks = @intCast(self.n_draft_chunks),
                .cap = @intCast(self.cap),
                .chunk = 0,
                .stride = @intCast(self.attn_scratch_stride),
                .scale = QSA_ATTN_SCALE,
                .scratch = self.wptr(self.wo.attn_scratch),
                .attn = self.wptr(self.wo.attn),
                .q_full = self.wptr(self.wo.qfull),
                .attn_gated = self.wptr(self.wo.attn32),
                .xq = self.wptr(self.wo.xq),
                .n_rows = 1,
                .rot = 0,
            };
            try ce.bind(self.kernels.draft_attn_chunk);
            try ce.setBytes(&aa, @sizeOf(AttnArgs), 0);
            try ce.setShared(DRAFT_ATTN_SMEM);
            try ce.launch(.{ @intCast(self.n_draft_chunks), QSA_NKV, 1 }, .{ 256, 1, 1 });

            const merge_smem = (2 * self.n_draft_chunks + 8 + QSA_HD) * 4;
            try ce.bind(self.kernels.draft_merge);
            try ce.setBytes(&aa, @sizeOf(AttnArgs), 0);
            try ce.setShared(merge_smem);
            try ce.launch(.{ QSA_NH, 1, 1 }, .{ 256, 1, 1 });
        }

        // 8. Output projection (`o_proj`, 4096 -> 2048 -> `bo`)
        try self.encodeQ80Mmvq(ce, self.addrs.o_proj, self.wptr(self.wo.xq), self.wptr(self.wo.bo), QSA_NH * QSA_HD, N_EMBD, 1, false);

        // 9. MLP Hyper-Connection: gr_write (`post`) + gr_read (Mode::None, Inject = true)
        try self.encodeGrPost(ce, self.wptr(self.wo.R), self.wptr(self.wo.bo), self.wptr(self.wo.inj), self.wptr(self.wo.R));
        try self.encodeHcReadNone(
            ce,
            1,
            self.wptr(self.wo.R),
            self.addrs.mlp_hc_norm,
            self.addrs.mlp_hc_down_codes,
            self.addrs.mlp_hc_down_scales,
            self.addrs.mlp_hc_inject,
            self.addrs.mlp_hc_up_codes,
            self.addrs.mlp_hc_up_scales,
            self.wptr(self.wo.mixed),
            self.wptr(self.wo.inj2),
        );

        // 10. Router (bf16 MMVF + native_router top-8 normalized)
        {
            const x_p = self.wptr(self.wo.mixed);
            const y_p = self.wptr(self.wo.logits);
            const n_in: i32 = N_EMBD;
            try ce.bind(self.kernels.bf16_mmvf);
            try ce.setBytes(&x_p, 8, 0);
            try ce.setBytes(&self.addrs.router, 8, 1);
            try ce.setBytes(&y_p, 8, 2);
            try ce.setBytes(&n_in, 4, 3);
            try ce.launch(.{ N_EXPERT, 1, 1 }, .{ 256, 1, 1 });

            const ids_p = self.wptr(self.wo.ids);
            const w_p = self.wptr(self.wo.w);
            try ce.bind(self.kernels.route_top8);
            try ce.setBytes(&y_p, 8, 0);
            try ce.setBytes(&ids_p, 8, 1);
            try ce.setBytes(&w_p, 8, 2);
            try ce.launch(.{ 1, 1, 1 }, .{ 32, 8, 1 });
        }

        // 11. Routed Q2_0 Experts (256 resident blobs -> s2_2048 grouped)
        {
            const ids_p = self.wptr(self.wo.ids);
            const k_i32: i32 = K_USED;
            const blob_i64: i64 = Q2_BLOB_BYTES;
            const grp_ptr = self.wptr(self.wo.grp_ptr);
            const grp_start = self.wptr(self.wo.grp_start);
            const grp_counts = self.wptr(self.wo.grp_counts);
            const hit_dst = self.wptr(self.wo.hit_dst);
            const hit_slot = self.wptr(self.wo.hit_slot);
            try ce.bind(self.kernels.s2_group_resident);
            try ce.setBytes(&ids_p, 8, 0);
            try ce.setBytes(&k_i32, 4, 1);
            try ce.setBytes(&k_i32, 4, 2);
            try ce.setBytes(&self.experts_base, 8, 3);
            try ce.setBytes(&blob_i64, 8, 4);
            try ce.setBytes(&grp_ptr, 8, 5);
            try ce.setBytes(&grp_start, 8, 6);
            try ce.setBytes(&grp_counts, 8, 7);
            try ce.setBytes(&hit_dst, 8, 8);
            try ce.setBytes(&hit_slot, 8, 9);
            try ce.launch(.{ 1, 1, 1 }, .{ 128, 1, 1 });

            const mixed_p = self.wptr(self.wo.mixed);
            const hit_xq = self.wptr(self.wo.hit_xq);
            const hit_xs = self.wptr(self.wo.hit_xs);
            const nb_in: i64 = N_EMBD / 32;
            try ce.bind(self.kernels.quantize_q8_0_scaled);
            try ce.setBytes(&mixed_p, 8, 0);
            try ce.setBytes(&hit_xq, 8, 1);
            try ce.setBytes(&hit_xs, 8, 2);
            try ce.setBytes(&nb_in, 8, 3);
            try ce.launch(.{ @intCast((@as(usize, @intCast(nb_in)) * 32 + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

            const hit_gu = self.wptr(self.wo.hit_gu);
            try ce.bind(self.kernels.s2_gu_grouped);
            try ce.setBytes(&grp_ptr, 8, 0);
            try ce.setBytes(&grp_start, 8, 1);
            try ce.setBytes(&grp_counts, 8, 2);
            try ce.setBytes(&hit_slot, 8, 3);
            try ce.setBytes(&hit_xq, 8, 4);
            try ce.setBytes(&hit_xs, 8, 5);
            try ce.setBytes(&hit_gu, 8, 6);
            try ce.setBytes(&k_i32, 4, 7);
            try ce.launch(.{ (2 * FF_EXP) / 32, K_USED, 1 }, .{ 256, 1, 1 });

            const n_pairs: i64 = K_USED * FF_EXP;
            try ce.bind(self.kernels.s2_swiglu);
            try ce.setBytes(&hit_gu, 8, 0);
            try ce.setBytes(&n_pairs, 8, 1);
            try ce.launch(.{ (K_USED * FF_EXP + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            const hit_h_q8 = self.wptr(self.wo.hit_h_q8);
            const hit_h_scales = self.wptr(self.wo.hit_h_scales);
            const nb_h: i64 = (K_USED * FF_EXP) / 32;
            try ce.bind(self.kernels.quantize_q8_0_scaled);
            try ce.setBytes(&hit_gu, 8, 0);
            try ce.setBytes(&hit_h_q8, 8, 1);
            try ce.setBytes(&hit_h_scales, 8, 2);
            try ce.setBytes(&nb_h, 8, 3);
            try ce.launch(.{ @intCast((@as(usize, @intCast(nb_h)) * 32 + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

            const parts_p = self.wptr(self.wo.parts);
            try ce.bind(self.kernels.s2_down_grouped);
            try ce.setBytes(&grp_ptr, 8, 0);
            try ce.setBytes(&grp_start, 8, 1);
            try ce.setBytes(&grp_counts, 8, 2);
            try ce.setBytes(&hit_dst, 8, 3);
            try ce.setBytes(&hit_h_q8, 8, 4);
            try ce.setBytes(&hit_h_scales, 8, 5);
            try ce.setBytes(&parts_p, 8, 6);
            try ce.launch(.{ N_EMBD / 64, K_USED, 1 }, .{ 256, 1, 1 });
        }

        // 12. Shared Q8_0 Expert
        {
            const mixed_p = self.wptr(self.wo.mixed);
            const xq_p = self.wptr(self.wo.xq);
            const sh_gate = self.wptr(self.wo.sh_gate);
            const sh_up = self.wptr(self.wo.sh_up);
            const sh_g = self.wptr(self.wo.sh_g);
            const shared_p = self.wptr(self.wo.shared);

            try self.encodeQuantQ81(ce, mixed_p, xq_p, N_EMBD);
            try self.encodeQ80Mmvq(ce, self.addrs.shexp_gate, xq_p, sh_gate, N_EMBD, FF_SHARED, 1, false);
            try self.encodeQ80Mmvq(ce, self.addrs.shexp_up, xq_p, sh_up, N_EMBD, FF_SHARED, 1, false);

            const n_ff_i32: i32 = FF_SHARED;
            try ce.bind(self.kernels.swiglu_quantize_q8_1);
            try ce.setBytes(&sh_gate, 8, 0);
            try ce.setBytes(&sh_up, 8, 1);
            try ce.setBytes(&xq_p, 8, 2);
            try ce.setBytes(&n_ff_i32, 4, 3);
            try ce.launch(.{ (FF_SHARED + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            try self.encodeQ80Mmvq(ce, self.addrs.shexp_down, xq_p, shared_p, FF_SHARED, N_EMBD, 1, false);

            const n_in: i32 = N_EMBD;
            try ce.bind(self.kernels.bf16_mmvf);
            try ce.setBytes(&mixed_p, 8, 0);
            try ce.setBytes(&self.addrs.shexp_gate_inp, 8, 1);
            try ce.setBytes(&sh_g, 8, 2);
            try ce.setBytes(&n_in, 4, 3);
            try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });

            try ce.bind(self.kernels.sigmoid_scale);
            try ce.setBytes(&shared_p, 8, 0);
            try ce.setBytes(&sh_g, 8, 1);
            try ce.setBytes(&n_in, 4, 2);
            try ce.launch(.{ (N_EMBD + 127) / 128, 1, 1 }, .{ 128, 1, 1 });
        }

        // 13. MoE Combine + Residual Write (`post`)
        {
            const parts_p = self.wptr(self.wo.parts);
            const w_p = self.wptr(self.wo.w);
            const shared_p = self.wptr(self.wo.shared);
            const y_p = self.wptr(self.wo.y);
            const n_embd_i64: i64 = N_EMBD;
            const k_i32: i32 = K_USED;
            try ce.bind(self.kernels.moe_combine);
            try ce.setBytes(&parts_p, 8, 0);
            try ce.setBytes(&w_p, 8, 1);
            try ce.setBytes(&shared_p, 8, 2);
            try ce.setBytes(&y_p, 8, 3);
            try ce.setBytes(&n_embd_i64, 8, 4);
            try ce.setBytes(&k_i32, 4, 5);
            try ce.launch(.{ (N_EMBD + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            try self.encodeGrPost(ce, self.wptr(self.wo.R), y_p, self.wptr(self.wo.inj2), self.wptr(self.wo.R));
        }

        // 14. Final Mixer (Mode::None, Inject = false -> `sample`)
        try self.encodeHcReadNone(
            ce,
            1,
            self.wptr(self.wo.R),
            self.addrs.mixer_hc_norm,
            self.addrs.mixer_hc_down_codes,
            self.addrs.mixer_hc_down_scales,
            0, // no inject
            self.addrs.mixer_hc_up_codes,
            self.addrs.mixer_hc_up_scales,
            self.wptr(self.wo.sample),
            self.wptr(self.wo.dummy_inj),
        );

        // 15. Draft Head (W8A8 + I8P mapped subset rows + mask unmapped context rows + greedy top-prob cluster)
        {
            const sample_p = self.wptr(self.wo.sample);
            const wx_p = self.wptr(self.wo.w8_x);
            const ws_p = self.wptr(self.wo.w8_s);
            const n_in: i32 = N_EMBD;
            const one: i32 = 1;
            try ce.bind(self.kernels.w8a8_quantize);
            try ce.setBytes(&sample_p, 8, 0);
            try ce.setBytes(&wx_p, 8, 1);
            try ce.setBytes(&ws_p, 8, 2);
            try ce.setBytes(&n_in, 4, 3);
            try ce.setBytes(&one, 4, 4);
            try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });

            const sub = (self.dvocab_base != 0);
            const nv: usize = if (sub) (if (tier == 0) self.n_tier1 else self.n_dvocab) else N_VOCAB;
            const nv_i32: i32 = @intCast(nv);
            const logits_p = self.wptr(self.wo.head_logits);
            const ids_ptr: u64 = if (sub) self.dvocab_base else 0;
            const null_p: u64 = 0;

            const base_grid: usize = 680;
            const per_block: usize = (nv + base_grid - 1) / base_grid;
            const grid: usize = (nv + per_block - 1) / per_block;
            const per_block_i32: i32 = @intCast(per_block);

            try ce.bind(self.kernels.i8p_rows_1);
            try ce.setBytes(&self.exec.head_addrs.head_codes, 8, 0);
            try ce.setBytes(&self.exec.head_addrs.head_scales, 8, 1);
            try ce.setBytes(&wx_p, 8, 2);
            try ce.setBytes(&ws_p, 8, 3);
            try ce.setBytes(&logits_p, 8, 4);
            try ce.setBytes(&nv_i32, 4, 5);
            try ce.setBytes(&nv_i32, 4, 6);
            try ce.setBytes(&ids_ptr, 8, 7);
            try ce.setBytes(&per_block_i32, 4, 8);
            try ce.setBytes(&null_p, 8, 9);
            try ce.setBytes(&null_p, 8, 10);
            try ce.launch(.{ @intCast(grid), 1, 1 }, .{ 256, 1, 1 });

            if (sub and self.n_xcap > 0) {
                const ctx_logits = logits_p + self.xbase * 4;
                const ctx_map = self.dvocab_base + self.xbase * 4;
                const n_xcap_i32: i32 = @intCast(self.n_xcap);
                try ce.bind(self.kernels.mask_unmapped);
                try ce.setBytes(&ctx_logits, 8, 0);
                try ce.setBytes(&ctx_map, 8, 1);
                try ce.setBytes(&n_xcap_i32, 4, 2);
                try ce.launch(.{ @intCast((self.n_xcap + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
            }

            const out_ids = self.wptr(self.wo.out_ids);
            const probs = self.wptr(self.wo.probs);
            try ce.bind(self.kernels.sampler_top_prob_cluster);
            try ce.setBytes(&logits_p, 8, 0);
            try ce.setBytes(&nv_i32, 4, 1);
            try ce.setBytes(&ids_ptr, 8, 2);
            try ce.setBytes(&out_ids, 8, 3);
            try ce.setBytes(&probs, 8, 4);
            try ce.launch(.{ 8, 1, 1 }, .{ 1024, 1, 1 });
        }
    }

    // ------------------------------------------------------------------------
    // Kernel Launch Helpers
    // ------------------------------------------------------------------------
    fn encodeNorm1024(self: *const MtpDrafter, ce: CudaEnc, x: u64, gamma: u64, out: u64, n_cols: usize, n_rows: usize) qs.Error!void {
        const cols_i32: i32 = @intCast(n_cols);
        const eps: f32 = RMS_EPS;
        try ce.bind(self.kernels.norm_1024);
        try ce.setBytes(&x, 8, 0);
        try ce.setBytes(&gamma, 8, 1);
        try ce.setBytes(&out, 8, 2);
        try ce.setBytes(&cols_i32, 4, 3);
        try ce.setBytes(&eps, 4, 4);
        try ce.launch(.{ @intCast(n_rows), 1, 1 }, .{ 1024, 1, 1 });
    }

    fn encodeGrPost(self: *const MtpDrafter, ce: CudaEnc, r_in: u64, bo: u64, inj: u64, r_out: u64) qs.Error!void {
        const n_embd_i32: i32 = N_EMBD;
        const hc_i32: i32 = HC;
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
        try ce.bind(self.kernels.gr_post);
        try ce.setBytes(&r_in, 8, 0);
        try ce.setBytes(&bo, 8, 1);
        try ce.setBytes(&inj, 8, 2);
        try ce.setBytes(&r_out, 8, 3);
        try ce.setBytes(&n_embd_i32, 4, 4);
        try ce.setBytes(&hc_i32, 4, 5);
        try ce.setBytes(&inv_hc, 4, 6);
        try ce.launch(.{ (HC_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeQuantQ81(self: *const MtpDrafter, ce: CudaEnc, x_p: u64, y_p: u64, n_total: i32) qs.Error!void {
        try ce.bind(self.kernels.quantize_q8_1);
        try ce.setBytes(&x_p, 8, 0);
        try ce.setBytes(&y_p, 8, 1);
        try ce.setBytes(&n_total, 4, 2);
        try ce.launch(.{ @intCast(@divTrunc(n_total + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeQ80Mmvq(
        self: *const MtpDrafter,
        ce: CudaEnc,
        w_p: u64,
        x_p: u64,
        y_p: u64,
        n_in: usize,
        n_out: usize,
        ncols: usize,
        stream_w: bool,
    ) qs.Error!void {
        const n_in_i32: i32 = @intCast(n_in);
        const n_out_i32: i32 = @intCast(n_out);
        if (ncols == 1) {
            const small_k = (n_in / 32) < 32;
            const pipe = if (small_k) self.kernels.q80_1_small else if (stream_w) self.kernels.q80_1_stream else self.kernels.q80_1_big;
            const grid_x: u32 = @intCast(if (small_k) (n_out + 3) / 4 else n_out);
            try ce.bind(pipe);
            try ce.setBytes(&w_p, 8, 0);
            try ce.setBytes(&x_p, 8, 1);
            try ce.setBytes(&y_p, 8, 2);
            try ce.setBytes(&n_in_i32, 4, 3);
            try ce.setBytes(&n_out_i32, 4, 4);
            try ce.launch(.{ grid_x, 1, 1 }, .{ 32, 4, 1 });
        } else if (ncols <= 6) {
            const pipe = switch (ncols) {
                2 => self.kernels.q80_2,
                3 => self.kernels.q80_3,
                4 => self.kernels.q80_4,
                5 => self.kernels.q80_5,
                6 => self.kernels.q80_6,
                else => unreachable,
            };
            try ce.bind(pipe);
            try ce.setBytes(&w_p, 8, 0);
            try ce.setBytes(&x_p, 8, 1);
            try ce.setBytes(&y_p, 8, 2);
            try ce.setBytes(&n_in_i32, 4, 3);
            try ce.setBytes(&n_out_i32, 4, 4);
            try ce.launch(.{ @intCast(n_out), 1, 1 }, .{ 32, 4, 1 });
        } else {
            const ncols_i32: i32 = @intCast(ncols);
            try ce.bind(self.kernels.q80_mma);
            try ce.setBytes(&w_p, 8, 0);
            try ce.setBytes(&x_p, 8, 1);
            try ce.setBytes(&y_p, 8, 2);
            try ce.setBytes(&n_in_i32, 4, 3);
            try ce.setBytes(&n_out_i32, 4, 4);
            try ce.setBytes(&ncols_i32, 4, 5);
            try ce.launch(.{ @intCast((n_out + 15) / 16), 1, 1 }, .{ 256, 1, 1 });
        }
    }

    fn encodeHcReadNone(
        self: *const MtpDrafter,
        ce: CudaEnc,
        t: usize,
        r_p: u64,
        w_norm: u64,
        down_codes: u64,
        down_scales: u64,
        inject_w: u64,
        up_codes: u64,
        up_scales: u64,
        mixed_out: u64,
        inject_out: u64,
    ) qs.Error!void {
        const t_i32: i32 = @intCast(t);
        const t_u32: u32 = @intCast(t);
        const has_inj = (inject_w != 0);
        const inputs: HcInputs = .{
            .R = r_p,
            .R_out = r_p,
            .w_norm = w_norm,
            .epsilon = RMS_EPS,
            .columns = t_i32,
        };
        const norm_p = self.wptr(self.wo.hc_norm);
        const partials_p = self.wptr(self.wo.hc_partials);

        if (t <= 2) {
            const staged: u64 = 0;
            const down_pipe = if (t == 1) (if (has_inj) self.kernels.hc_down1_inj else self.kernels.hc_down1_noinj) else self.kernels.hc_down2_inj;
            const down_smem: usize = 8 * HC_DIM + t * HC_DIM;
            try ce.bind(down_pipe);
            try ce.setBytes(&inputs, @sizeOf(HcInputs), 0);
            try ce.setBytes(&down_codes, 8, 1);
            try ce.setBytes(&down_scales, 8, 2);
            try ce.setBytes(&inject_w, 8, 3);
            try ce.setBytes(&staged, 8, 4);
            try ce.setBytes(&norm_p, 8, 5);
            try ce.setBytes(&partials_p, 8, 6);
            try ce.setBytes(&inject_out, 8, 7);
            try ce.setShared(down_smem);
            try ce.launch(.{ 32, 1, 1 }, .{ 1024, 1, 1 });

            const null_p: u64 = 0;
            const up_out: UpOutput = .{ .z = norm_p, .x = mixed_out, .columns = t_i32 };
            try ce.bind(self.kernels.hc_up_latent);
            try ce.setBytes(&null_p, 8, 0);
            try ce.setBytes(&null_p, 8, 1);
            try ce.setBytes(&up_codes, 8, 2);
            try ce.setBytes(&up_scales, 8, 3);
            try ce.setBytes(&up_out, @sizeOf(UpOutput), 4);
            try ce.setBytes(&partials_p, 8, 5);
            try ce.setBytes(&staged, 8, 6);
            try ce.setBytes(&inputs.R_out, 8, 7);
            try ce.launch(.{ 256, 1, 1 }, .{ 128, 1, 1 });
        } else {
            const codes_p = self.wptr(self.wo.hc_codes);
            const controls_p = self.wptr(self.wo.hc_controls);
            try ce.bind(self.kernels.hc_enc_inj);
            try ce.setBytes(&inputs, @sizeOf(HcInputs), 0);
            try ce.setBytes(&inject_w, 8, 1);
            try ce.setBytes(&codes_p, 8, 2);
            try ce.setBytes(&controls_p, 8, 3);
            try ce.setBytes(&norm_p, 8, 4);
            try ce.launch(.{ t_u32 * @as(u32, HC), 1, 1 }, .{ 256, 1, 1 });

            const hc_fp8_base = try cuda.bufferDeviceAddress(self.exec.hc_fp8_buf);
            const maps: Fp8TmaDescriptors = .{
                .activation = try cuda.encodeTensorMap2DEx(
                    self.exec.dev,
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
                    self.exec.dev,
                    cuda.CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    self.exec.hc_fp8_buf,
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
            try ce.setBytes(&maps, @sizeOf(Fp8TmaDescriptors), 0);
            try ce.setBytes(&partials_p, 8, 1);
            try ce.setBytes(&t_i32, 4, 2);
            try ce.setShared(16448);
            try ce.launch(.{ 256, 1, 1 }, .{ 64, 1, 1 });

            const ctrl_elems: usize = t * 16 * 5;
            const uscales_p = controls_p + ctrl_elems * 4;
            try ce.bind(self.kernels.hc_finish_inj);
            try ce.setBytes(&partials_p, 8, 0);
            try ce.setBytes(&down_scales, 8, 1);
            try ce.setBytes(&controls_p, 8, 2);
            try ce.setBytes(&codes_p, 8, 3);
            try ce.setBytes(&uscales_p, 8, 4);
            try ce.setBytes(&inject_out, 8, 5);
            try ce.setBytes(&t_i32, 4, 6);
            try ce.launch(.{ 1, t_u32, 1 }, .{ 256, 1, 1 });

            const null_p: u64 = 0;
            const up_out: UpOutput = .{ .z = norm_p, .x = mixed_out, .columns = t_i32 };
            try ce.bind(self.kernels.hc_up_enc);
            try ce.setBytes(&codes_p, 8, 0);
            try ce.setBytes(&uscales_p, 8, 1);
            try ce.setBytes(&up_codes, 8, 2);
            try ce.setBytes(&up_scales, 8, 3);
            try ce.setBytes(&up_out, @sizeOf(UpOutput), 4);
            try ce.setBytes(&null_p, 8, 5);
            try ce.setBytes(&null_p, 8, 6);
            try ce.setBytes(&null_p, 8, 7);
            try ce.launch(.{ 256, 1, 1 }, .{ 128, 1, 1 });
        }
    }
};

test "cuda_mtp: DraftCumAdapt matches Basalt bins and ramp" {
    var cum: DraftCumAdapt = .{};
    try std.testing.expectEqual(@as(f32, 0.35), cum.cur);
    try std.testing.expectEqual(@as(f32, 0.96), DraftCumAdapt.acc(0.995));
    try std.testing.expectEqual(@as(f32, 0.12), DraftCumAdapt.acc(0.10));
    const p_hi = [_]f32{ 0.995, 0.995, 0.995 };
    try std.testing.expect(cum.keep(&p_hi, 0));
    try std.testing.expect(cum.keep(&p_hi, 2));
    const p_lo = [_]f32{ 0.10, 0.995 };
    try std.testing.expect(!cum.keep(&p_lo, 0));
    // Strong acceptance lowers threshold toward 0.25
    for (0..10) |_| cum.observe(&p_hi, 3, 3);
    try std.testing.expect(cum.cur < 0.35 and cum.cur >= 0.25);
}
