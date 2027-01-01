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
const qwen4_cuda = @import("qwen4_cuda");
const cuda = qs.backend.cuda;
const basalt_pack = @import("shared/basalt_pack.zig");
const owned = @import("shared/owned.zig");
const ce_mod = @import("cuda_executor.zig");
const cond_graph = @import("cuda_cond_graph.zig");
const prefill_mod = @import("cuda_prefill.zig");
const cuda_plan = @import("routes/cuda/plan.zig");
const memory_plan = @import("memory_plan.zig");

const MAX_VERIFY_T = ce_mod.MAX_VERIFY_T;
const MAX_CONCURRENT_SLOTS = ce_mod.MAX_CONCURRENT_SLOTS;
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
const MtpEnc = ce_mod.CudaEnc(MtpRoute);

const Q2_BLOB_BYTES: usize = basalt_pack.QWEN4_MTP_Q2_BLOB_BYTES; // 2048x512 Q2_0 blob: (2*512*512 + 2048*128) + (2*512*32 + 2048*8)*2
const DRAFT_CTX_ROWS: usize = cuda_plan.MTP_DRAFT_CTX_ROWS;
const DRAFT_CTX_PROMPT_ROWS: usize = 384;
const DRAFT_ATTN_SMEM: usize = 79424; // sizeof(q4_moe::DSmem)

// ============================================================================
// Cumulative Draft-Length Rule (exact Basalt include/basalt/core/draft_cum.hpp)
// ============================================================================
pub const DraftCumTable = enum {
    mtp,
    dflash2,
};

pub const DraftCumAdapt = struct {
    table: DraftCumTable = .mtp,
    base: f32 = 0.35,
    obs: f64 = 0.0,
    exp: f64 = 0.0,
    cur: f32 = 0.35,

    pub fn accTable(table: DraftCumTable, p: f32) f32 {
        if (!(p >= 0.0)) return 0.12;
        if (table == .dflash2) {
            if (p < 0.30) return 0.12;
            if (p < 0.50) return 0.32;
            if (p < 0.70) return 0.50;
            if (p < 0.80) return 0.64;
            if (p < 0.90) return 0.75;
            if (p < 0.95) return 0.85;
            if (p < 0.99) return 0.93;
            return 0.99;
        }
        if (p < 0.30) return 0.12;
        if (p < 0.50) return 0.26;
        if (p < 0.70) return 0.43;
        if (p < 0.80) return 0.51;
        if (p < 0.90) return 0.59;
        if (p < 0.95) return 0.66;
        if (p < 0.99) return 0.79;
        return 0.96;
    }

    pub fn acc(p: f32) f32 {
        return accTable(.mtp, p);
    }

    pub fn keep(self: *const DraftCumAdapt, probs: []const f32, j: usize) bool {
        var c: f32 = 1.0;
        for (0..j + 1) |i| {
            c = c * accTable(self.table, probs[i]);
        }
        return c >= self.cur;
    }

    pub fn observe(self: *DraftCumAdapt, probs: []const f32, n: usize, accepted: usize) void {
        if (n == 0) return;
        var c: f64 = 1.0;
        var e: f64 = 0.0;
        for (0..n) |j| {
            c *= @as(f64, accTable(self.table, probs[j]));
            e += c;
        }
        const decay: f64 = 0.97;
        const rlo: f64 = 0.9;
        const rhi: f64 = 1.1;
        const k_lo: f32 = if (self.table == .dflash2) 0.08 else 0.25;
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
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    dst: u64 = 0,
    src: u64 = 0,
    n: i32 = 0,
    _pad: i32 = 0,
};

const MtpStageArgs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    s: [6]MtpStageSeg = @splat(.{}),
    ns: i32 = 0,
    _pad: i32 = 0,
    fdst: u64 = 0,
    fsrc: u64 = 0,
    n4: i64 = 0,
};

const StepEndCond = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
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
    // 43..46: Batched Draft-KV Prefill Helpers (kernels.cubin, prefill_a3b)
    "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f15rms_rows_kernelEPfPKfllf",
    "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f14copy_f4_kernelEP6float4PKS3_l",
    "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f11rope_kernelILb0EEEvPfllllffffffPKiNS_7kernels7RopeTabE",
    "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f16kv_append_kernelIfEEvPKT_S6_lPKilPtS9_PaSA_S9_S9_NS_7kernels11KvHostPoolsESC_i",
    // 47..57: MMQ Q8_1 Quantize (D4) + Q8_0 Tensor-Core GEMM & Stream-K Fixup (J = 8, 16, 32, 64, 128)
    "_Z17quantize_mmq_q8_1IL18mmq_q8_1_ds_layout0EEvPKfPKiPvllli",
    "_Z9mul_mat_qIL9ggml_type8ELi8ELb0ELb0EEvPKcPKiS4_S4_PfS5_5uint3iiiiiS6_S6_iiiS6_S6_iiiS6_",
    "_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    "_Z9mul_mat_qIL9ggml_type8ELi16ELb0ELb0EEvPKcPKiS4_S4_PfS5_5uint3iiiiiS6_S6_iiiS6_S6_iiiS6_",
    "_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    "_Z9mul_mat_qIL9ggml_type8ELi32ELb0ELb0EEvPKcPKiS4_S4_PfS5_5uint3iiiiiS6_S6_iiiS6_S6_iiiS6_",
    "_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    "_Z9mul_mat_qIL9ggml_type8ELi64ELb0ELb0EEvPKcPKiS4_S4_PfS5_5uint3iiiiiS6_S6_iiiS6_S6_iiiS6_",
    "_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    "_Z9mul_mat_qIL9ggml_type8ELi128ELb0ELb0EEvPKcPKiS4_S4_PfS5_5uint3iiiiiS6_S6_iiiS6_S6_iiiS6_",
    "_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    // 58..62: Wide HC FP8 Mix (80 < m <= 512)
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04721combine_stream_encodeINS1_7SegmentILi16ELi32EEELNS1_4ModeE0ELb1EEEvNS1_6InputsEPK13__nv_bfloat16PhPfPS7_",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04710down_smallINS1_7SegmentILi16ELi32EEELi64ELi2EEEvNS0_7fp8_tma17Fp8TmaDescriptorsEPfi",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04717finish_small_downINS1_7SegmentILi16ELi32EEELb1ELi64EEEvPKfPK13__nv_bfloat16S6_PhPfSB_i",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04722grouped_up_wide_kernelINS1_7SegmentILi16ELi16EEELi2EEEvPKhPKfS6_PK13__nv_bfloat16NS1_8UpOutputE",
    "_ZN6basalt7kernels46_GLOBAL__N__bf573f44_13_hc_fp8_mix_cu_ed9ed04722grouped_up_wide_kernelINS1_7SegmentILi16ELi16EEELi4EEEvPKhPKfS6_PK13__nv_bfloat16NS1_8UpOutputE",
    // 63: Sliding-window ring attention index builder (verify_kernels.cubin)
    "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad17window_ids_kernelEPiiS2_x",
};

fn validateMtpDims(
    f: *const qs.op_contract.Facts(MtpArg),
    s: MtpScalars,
) qs.op_contract.Error!qs.op_contract.Need(MtpArg, void) {
    const wf = f.get(.work) orelse return error.InvalidShape;
    if (wf.ndim != 1 or s.bytes == 0 or s.bytes > std.math.maxInt(i64)) return error.InvalidShape;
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

fn validateMtpContract(buf_raw: *anyopaque, bytes: usize) qs.Error!qs.op_contract.Validated(MtpRoute, void) {
    if (bytes == 0 or bytes > std.math.maxInt(i64)) return qs.Error.InvalidShape;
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
    return qs.op_contract.validate(&CUDA_MTP_CONTRACT, .cuda, &facts, .{ .bytes = bytes }) catch
        return qs.Error.InvalidShape;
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
    // Batched draft-KV prefill kernels
    rms_rows: qs.Pipeline,
    copy_f4: qs.Pipeline,
    rope_f32: qs.Pipeline,
    kv_append_f32: qs.Pipeline,
    quantize_mmq_d4: qs.Pipeline,
    mmq_j8: qs.Pipeline,
    mmq_fix_j8: qs.Pipeline,
    mmq_j16: qs.Pipeline,
    mmq_fix_j16: qs.Pipeline,
    mmq_j32: qs.Pipeline,
    mmq_fix_j32: qs.Pipeline,
    mmq_j64: qs.Pipeline,
    mmq_fix_j64: qs.Pipeline,
    mmq_j128: qs.Pipeline,
    mmq_fix_j128: qs.Pipeline,
    hc_enc_inj_w: qs.Pipeline,
    hc_down_small_w: qs.Pipeline,
    hc_finish_inj_w: qs.Pipeline,
    hc_up_wide_2: qs.Pipeline,
    hc_up_wide_4: qs.Pipeline,
    window_ids: qs.Pipeline,

    fn init(dev: qs.Device, gpa: Allocator, dir: []const u8, cond_runner_opt: ?*cond_graph.CondGraphRunner) !MtpKernels {
        const plain: cuda.LaunchAttrs = .{};
        const pdl: cuda.LaunchAttrs = .{ .programmatic_dependent_launch = true };
        const cluster8_pdl: cuda.LaunchAttrs = .{ .cluster_dim = .{ 8, 1, 1 }, .programmatic_dependent_launch = true };
        const K = CUDA_MTP_KERNELS;

        var cache = try ce_mod.Kernels.CubinCache.init(dev, gpa, dir);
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
                runner_opt: ?*cond_graph.CondGraphRunner,
                file_name: []const u8,
                sym: [:0]const u8,
                attrs: cuda.LaunchAttrs,
            ) !qs.Pipeline {
                const bytes = try c.get(file_name);
                var p = try ce_mod.Kernels.loadFromBytes(d, bytes, sym, attrs);
                errdefer p.deinit();
                if (runner_opt) |r| {
                    r.registerKernel(p, file_name, bytes, sym, attrs) catch {};
                }
                try list.append(a, p);
                return p;
            }
        }.f;

        return .{
            .embed_rows = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "iq_kernels.cubin", K[0], plain),
            .add_streams_broadcast = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "verify_kernels.cubin", K[1], plain),
            .mtp_stage = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "verify_kernels.cubin", K[2], plain),
            .mtp_take_row = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "verify_kernels.cubin", K[3], plain),
            .mtp_step_end = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "verify_kernels.cubin", K[4], plain),
            .norm_1024 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_qsa.cubin", K[5], plain),
            .gr_post = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_gr_postops.cubin", K[6], plain),
            .quantize_q8_1 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[7], pdl),
            .swiglu_quantize_q8_1 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[8], pdl),
            .q80_1_big = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[9], pdl),
            .q80_1_small = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[10], pdl),
            .q80_1_stream = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[11], pdl),
            .q80_2 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[12], pdl),
            .q80_3 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[13], pdl),
            .q80_4 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[14], pdl),
            .q80_5 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[15], pdl),
            .q80_6 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[16], pdl),
            .q80_mma = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_mmvq.cubin", K[17], pdl),
            .hc_down1_inj = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "hc_fp8_mix.cubin", K[18], plain),
            .hc_down1_noinj = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "hc_fp8_mix.cubin", K[19], plain),
            .hc_down2_inj = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "hc_fp8_mix.cubin", K[20], plain),
            .hc_enc_inj = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "hc_fp8_mix.cubin", K[21], plain),
            .hc_down_small = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "hc_fp8_mix.cubin", K[22], pdl),
            .hc_finish_inj = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "hc_fp8_mix.cubin", K[23], pdl),
            .hc_up_latent = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "hc_fp8_mix.cubin", K[24], pdl),
            .hc_up_enc = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "hc_fp8_mix.cubin", K[25], pdl),
            .qsa_kv_post = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "qsa_dec_fused.cubin", K[26], plain),
            .qsa_q_post = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "qsa_dec_fused.cubin", K[27], plain),
            .draft_attn_chunk = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "qsa_dec_attn.cubin", K[28], pdl),
            .draft_merge = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "qsa_dec_attn.cubin", K[29], pdl),
            .bf16_mmvf = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_bf16.cubin", K[30], plain),
            .route_top8 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_router.cubin", K[31], pdl),
            .s2_group_resident = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "s2_expert_grouped.cubin", K[32], plain),
            .quantize_q8_0_scaled = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "quantize_act.cubin", K[33], plain),
            .s2_gu_grouped = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "s2_expert_grouped.cubin", K[34], plain),
            .s2_swiglu = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "s2_expert_grouped.cubin", K[35], plain),
            .s2_down_grouped = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "s2_expert_grouped.cubin", K[36], plain),
            .sigmoid_scale = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "shared_expert.cubin", K[37], pdl),
            .moe_combine = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "native_moe.cubin", K[38], pdl),
            .w8a8_quantize = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "dense_w8a8.cubin", K[39], pdl),
            .i8p_rows_1 = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "i8p_head.cubin", K[40], pdl),
            .mask_unmapped = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "q5k_head.cubin", K[41], plain),
            .sampler_top_prob_cluster = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "sampler.cubin", K[42], cluster8_pdl),
            .rms_rows = try load(&cache, &loaded, dev, gpa, null, "kernels.cubin", K[43], plain),
            .copy_f4 = try load(&cache, &loaded, dev, gpa, null, "kernels.cubin", K[44], plain),
            .rope_f32 = try load(&cache, &loaded, dev, gpa, null, "kernels.cubin", K[45], plain),
            .kv_append_f32 = try load(&cache, &loaded, dev, gpa, null, "kernels.cubin", K[46], plain),
            .quantize_mmq_d4 = try load(&cache, &loaded, dev, gpa, null, "quantize.cubin", K[47], plain),
            .mmq_j8 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[48], plain),
            .mmq_fix_j8 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[49], plain),
            .mmq_j16 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[50], plain),
            .mmq_fix_j16 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[51], plain),
            .mmq_j32 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[52], plain),
            .mmq_fix_j32 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[53], plain),
            .mmq_j64 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[54], plain),
            .mmq_fix_j64 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[55], plain),
            .mmq_j128 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[56], plain),
            .mmq_fix_j128 = try load(&cache, &loaded, dev, gpa, null, "mmq_q8_0.cubin", K[57], plain),
            .hc_enc_inj_w = try load(&cache, &loaded, dev, gpa, null, "hc_fp8_mix.cubin", K[58], plain),
            .hc_down_small_w = try load(&cache, &loaded, dev, gpa, null, "hc_fp8_mix.cubin", K[59], pdl),
            .hc_finish_inj_w = try load(&cache, &loaded, dev, gpa, null, "hc_fp8_mix.cubin", K[60], pdl),
            .hc_up_wide_2 = try load(&cache, &loaded, dev, gpa, null, "hc_fp8_mix.cubin", K[61], pdl),
            .hc_up_wide_4 = try load(&cache, &loaded, dev, gpa, null, "hc_fp8_mix.cubin", K[62], pdl),
            .window_ids = try load(&cache, &loaded, dev, gpa, cond_runner_opt, "verify_kernels.cubin", K[63], plain),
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

    // Single-layer INT8 KV ring cache + modulo page table + dense identity index table
    window: usize, // 0 = full unwindowed context; > 0 = ring KV window in tokens
    ring_cells: usize,
    ring_pages: usize,
    kv_code_bytes: usize,
    kv_scale_bytes: usize,
    kv_total: usize,
    kv_buf: qs.Buffer,
    kv_k_q: u64,
    kv_v_q: u64,
    kv_k_scale: u64,
    kv_v_scale: u64,
    mtp_page_table_buf: qs.Buffer,
    mtp_page_table_addr: u64,
    ident_buf: qs.Buffer,
    ident_base: u64,
    cap: usize,
    n_draft_chunks: usize,
    attn_scratch_stride: usize,

    // Per-slot backing KV rings & pending residual rows for batched MTP (`max_slots > 1`; null when solo)
    kv_stores_buf: ?qs.Buffer = null,
    kv_stores_base: u64 = 0,
    slot_pend_r_buf: ?qs.Buffer = null,
    slot_pend_r_base: u64 = 0,
    cur_slot: ?usize = null,
    slot_pos: [MAX_CONCURRENT_SLOTS]usize = @splat(0),
    slot_pend_toks: [MAX_CONCURRENT_SLOTS][MAX_VERIFY_T]i32 = @splat(@splat(0)),
    slot_pend_t: [MAX_CONCURRENT_SLOTS]usize = @splat(0),
    slot_pend_pos0: [MAX_CONCURRENT_SLOTS]usize = @splat(0),
    slot_pend_acc: [MAX_CONCURRENT_SLOTS]usize = @splat(0),
    slot_adapt: [MAX_CONCURRENT_SLOTS]DraftCumAdapt = @splat(.{}),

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

    // Captured CUDA graphs: CUDA 12.4 conditional graphs [tier 0..1][n_keep 1..8],
    // fallback per-step graphs [tier 0..1][T 1..8] / [chain step 1..7], and prefill [T 1..8].
    cond_runner: ?cond_graph.CondGraphRunner = null,
    cond_execs: [2][MAX_VERIFY_T]cond_graph.CUgraphExec = .{ @splat(null), @splat(null) },
    round_graphs: [2][MAX_VERIFY_T]?qs.ReplayGraph = .{ @splat(null), @splat(null) },
    step_graphs: [2][MAX_VERIFY_T]?qs.ReplayGraph = .{ @splat(null), @splat(null) },
    prefill_graphs: [MAX_VERIFY_T]?qs.ReplayGraph = @splat(null),
    step_done_ev: cuda.GpuEvent,

    const HIO_TOK: usize = 0; // MAX_VERIFY_T * 4 = 32
    const HIO_STEP: usize = 64; // 2 * MAX_VERIFY_T * 4 * 4 = 256
    const HIO_POS: usize = 512; // 2 * MAX_VERIFY_T * QSA_NH * 4 = 1024
    const HIO_ROW: usize = 2048; // 40 * 4 = 160 ([a, 0, 0, th_bits, DraftRule(35)=0, cap])
    const HIO_OUT: usize = 2304; // MAX_VERIFY_T * 4 = 32
    const HIO_PROB: usize = 2560; // MAX_VERIFY_T * 4 = 32
    const HIO_TOTAL: usize = 4096;
    const ROW_WORDS: usize = 40;

    const WorkOffsets = cuda_plan.MtpWorkOffsets;

    pub fn init(exec: *ce_mod.CudaExecutor) !MtpDrafter {
        return initWithWindow(exec, cuda_plan.DEFAULT_DRAFTER_WINDOW);
    }

    pub fn initWithWindow(exec: *ce_mod.CudaExecutor, drafter_window_req: u32) !MtpDrafter {
        const mtp = exec.pack.mtp orelse return error.UnsupportedPack;
        const gpa = exec.gpa;

        var cond_runner: ?cond_graph.CondGraphRunner = cond_graph.CondGraphRunner.init(gpa, exec.dev) catch null;
        errdefer if (cond_runner) |*cr| cr.deinit();

        var kernels = try MtpKernels.init(exec.dev, gpa, exec.cubin_dir_owned, if (cond_runner) |*cr| cr else null);
        errdefer kernels.deinit();

        const stage_bytes: usize = 32 << 20;
        var stage_buf_a = try qs.Buffer.allocDomainWithHoldContext(exec.dev, stage_bytes, .host_pinned, exec.hc);
        defer stage_buf_a.deinit();
        var stage_buf_b = try qs.Buffer.allocDomainWithHoldContext(exec.dev, stage_bytes, .host_pinned, exec.hc);
        defer stage_buf_b.deinit();
        const staging = stage_buf_a.sliceAs(u8, stage_bytes).?;
        const staging_b = stage_buf_b.sliceAs(u8, stage_bytes).?;

        var dense_buf = try ce_mod.uploadFileRangePipelined(exec.dev, exec.stream, exec.hc, exec.model_fd, mtp.dense.offset, @intCast(mtp.dense.bytes), staging, staging_b);
        errdefer dense_buf.deinit();
        const dense_base = try cuda.bufferDeviceAddress(dense_buf);

        var experts_buf = try ce_mod.uploadFileRangePipelined(exec.dev, exec.stream, exec.hc, exec.model_fd, mtp.experts.offset, N_EXPERT * Q2_BLOB_BYTES, staging, staging_b);
        errdefer experts_buf.deinit();
        const experts_base = try cuda.bufferDeviceAddress(experts_buf);

        // Resolve dense + HC FP8 tensor device addresses directly from `ValidatedMtpPack`.
        const hc_fp8_sec = exec.pack.sec_hc_fp8;
        const hc_fp8_base = try cuda.bufferDeviceAddress(exec.hc_fp8_buf);
        const rel = struct {
            fn f(base: u64, sec_off: u64, r: basalt_pack.Range) u64 {
                return base + (r.offset - sec_off);
            }
        }.f;

        const addrs: MtpAddrs = .{
            .fc_embedding = rel(dense_base, mtp.dense.offset, mtp.fc_embedding),
            .fc_hidden = rel(dense_base, mtp.dense.offset, mtp.fc_hidden),
            .pre_fc_norm_embedding = rel(dense_base, mtp.dense.offset, mtp.pre_fc_norm_embedding),
            .pre_fc_norm_hidden = rel(dense_base, mtp.dense.offset, mtp.pre_fc_norm_hidden),
            .attn_hc_norm = rel(dense_base, mtp.dense.offset, mtp.attn_hc.norm),
            .attn_hc_down_codes = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.attn_hc.down.data),
            .attn_hc_down_scales = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.attn_hc.down.scales),
            .attn_hc_up_codes = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.attn_hc.up.data),
            .attn_hc_up_scales = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.attn_hc.up.scales),
            .attn_hc_inject = rel(dense_base, mtp.dense.offset, mtp.attn_hc.inject),
            .mlp_hc_norm = rel(dense_base, mtp.dense.offset, mtp.mlp_hc.norm),
            .mlp_hc_down_codes = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.mlp_hc.down.data),
            .mlp_hc_down_scales = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.mlp_hc.down.scales),
            .mlp_hc_up_codes = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.mlp_hc.up.data),
            .mlp_hc_up_scales = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.mlp_hc.up.scales),
            .mlp_hc_inject = rel(dense_base, mtp.dense.offset, mtp.mlp_hc.inject),
            .mixer_hc_norm = rel(dense_base, mtp.dense.offset, mtp.mixer_hc.norm),
            .mixer_hc_down_codes = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.mixer_hc.down.data),
            .mixer_hc_down_scales = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.mixer_hc.down.scales),
            .mixer_hc_up_codes = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.mixer_hc.up.data),
            .mixer_hc_up_scales = rel(hc_fp8_base, hc_fp8_sec.offset, mtp.mixer_hc.up.scales),
            .q_proj = rel(dense_base, mtp.dense.offset, mtp.q_proj),
            .k_proj = rel(dense_base, mtp.dense.offset, mtp.k_proj),
            .v_proj = rel(dense_base, mtp.dense.offset, mtp.v_proj),
            .o_proj = rel(dense_base, mtp.dense.offset, mtp.o_proj),
            .q_norm = rel(dense_base, mtp.dense.offset, mtp.q_norm),
            .k_norm = rel(dense_base, mtp.dense.offset, mtp.k_norm),
            .router = rel(dense_base, mtp.dense.offset, mtp.router),
            .shexp_gate = rel(dense_base, mtp.dense.offset, mtp.shexp_gate),
            .shexp_up = rel(dense_base, mtp.dense.offset, mtp.shexp_up),
            .shexp_down = rel(dense_base, mtp.dense.offset, mtp.shexp_down),
            .shexp_gate_inp = rel(dense_base, mtp.dense.offset, mtp.shexp_gate_inp),
        };

        // Allocate single-layer INT8 KV ring cache sized to `drafter_window` (default 32768)
        const eff_win: u32 = if (drafter_window_req > 0 and drafter_window_req < exec.max_cells)
            drafter_window_req
        else
            0;
        const window: usize = eff_win;
        const ring_cells: usize = cuda_plan.mtpRingCells(@intCast(exec.max_cells), if (eff_win > 0) eff_win else @intCast(exec.max_cells));
        const ring_pages: usize = (ring_cells + QSA_PAGE_SIZE - 1) / QSA_PAGE_SIZE;
        const kv_code_bytes = ((ring_pages * QSA_NKV * QSA_PAGE_SIZE * QSA_HD) + 255) & ~@as(usize, 255);
        const kv_scale_bytes = ((ring_pages * QSA_NKV * QSA_PAGE_SIZE * (QSA_HD / 64) * 2) + 255) & ~@as(usize, 255);
        const kv_total = 2 * kv_code_bytes + 2 * kv_scale_bytes;
        var kv_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, kv_total, .device_local, exec.hc);
        errdefer kv_buf.deinit();
        const kv_base = try cuda.bufferDeviceAddress(kv_buf);
        try exec.zeroChecked(kv_buf);

        // Modulo ring page table: logical page `p` maps to physical ring page `p % ring_pages`.
        const logical_pages = (exec.max_cells + QSA_PAGE_SIZE - 1) / QSA_PAGE_SIZE;
        var mtp_page_table_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, logical_pages * @sizeOf(i32), .device_local, exec.hc);
        errdefer mtp_page_table_buf.deinit();
        {
            const pt_host = try gpa.alloc(i32, logical_pages);
            defer gpa.free(pt_host);
            for (0..logical_pages) |p| pt_host[p] = @intCast(p % ring_pages);
            try mtp_page_table_buf.copyFromHost(exec.stream, 0, std.mem.sliceAsBytes(pt_host));
        }
        const mtp_page_table_addr = try cuda.bufferDeviceAddress(mtp_page_table_buf);

        // Per-slot backing KV rings & pending residual rows for batched MTP (`max_slots > 1`).
        // Single-owner slots: assigned directly so `errdefer` never overlaps a local handle.
        var kv_stores_buf: ?qs.Buffer = null;
        errdefer owned.deinitOpt(qs.Buffer, &kv_stores_buf);
        var kv_stores_base: u64 = 0;
        var slot_pend_r_buf: ?qs.Buffer = null;
        errdefer owned.deinitOpt(qs.Buffer, &slot_pend_r_buf);
        var slot_pend_r_base: u64 = 0;
        if (exec.max_slots > 1) {
            kv_stores_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, exec.max_slots * kv_total, .device_local, exec.hc);
            kv_stores_base = try cuda.bufferDeviceAddress(kv_stores_buf.?);
            try exec.zeroChecked(kv_stores_buf.?);

            slot_pend_r_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, exec.max_slots * MAX_VERIFY_T * HC_DIM * @sizeOf(f32), .device_local, exec.hc);
            slot_pend_r_base = try cuda.bufferDeviceAddress(slot_pend_r_buf.?);
        }

        // Dense attention cap (always >= 8192 so q4_moe::draft_attn_chunk runs)
        const cap_basis: usize = if (window > 0) window else exec.max_cells;
        const cap = @max(@as(usize, 8192), (cap_basis + 63) & ~@as(usize, 63));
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
        try exec.zeroChecked(work_buf);

        var host_io = try qs.Buffer.allocDomainWithHoldContext(exec.dev, HIO_TOTAL, .host_pinned, exec.hc);
        errdefer host_io.deinit();
        @memset(host_io.sliceAs(u8, HIO_TOTAL).?, 0);

        // Parse optional draft_vocab subset BEFORE constructing `self` so errdefer ownership
        // never overlaps (prevents double-free on InvalidPack / OOM).
        var dvocab_buf: ?qs.Buffer = null;
        errdefer owned.deinitOpt(qs.Buffer, &dvocab_buf);
        var dvocab_base: u64 = 0;
        var n_dvocab: usize = 0;
        var n_base: usize = 0;
        var n_tier1: usize = 0;
        var n_xcap: usize = 0;
        var xbase: usize = 0;
        var in_sub: []u8 = &.{};
        errdefer if (in_sub.len > 0) gpa.free(in_sub);
        var tier2: []u8 = &.{};
        errdefer if (tier2.len > 0) gpa.free(tier2);
        var has_tier2: bool = false;
        var tier: usize = 1;

        if (mtp.draft_vocab) |dv| {
            n_xcap = DRAFT_CTX_ROWS;
            const n_raw: usize = @intCast(dv.bytes / 4);
            const raw_ids = try gpa.alloc(i32, n_raw);
            defer gpa.free(raw_ids);
            try ce_mod.cPreadAll(exec.model_fd, dv.offset, std.mem.sliceAsBytes(raw_ids));
            for (raw_ids) |id| {
                if (id < 0 or id >= N_VOCAB) return error.InvalidPack;
            }
            n_base = n_raw;
            for (1..n_raw) |i| {
                if (raw_ids[i] < raw_ids[i - 1]) {
                    n_base = i;
                    break;
                }
            }
            n_dvocab = n_raw + n_xcap;
            const map = try gpa.alloc(i32, n_dvocab);
            defer gpa.free(map);
            @memcpy(map[0..n_base], raw_ids[0..n_base]);
            @memset(map[n_base .. n_base + n_xcap], -1);
            @memcpy(map[n_base + n_xcap ..], raw_ids[n_base..n_raw]);

            dvocab_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, n_dvocab * 4, .device_local, exec.hc);
            try dvocab_buf.?.copyFromHost(exec.stream, 0, std.mem.sliceAsBytes(map));
            dvocab_base = try cuda.bufferDeviceAddress(dvocab_buf.?);

            n_tier1 = n_base + n_xcap;
            xbase = n_base;

            in_sub = try gpa.alloc(u8, N_VOCAB);
            @memset(in_sub, 0);
            for (raw_ids) |id| in_sub[@intCast(id)] = 1;

            if (n_base < n_raw) {
                has_tier2 = true;
                tier2 = try gpa.alloc(u8, N_VOCAB);
                @memset(tier2, 0);
                for (raw_ids[n_base..n_raw]) |id| tier2[@intCast(id)] = 1;
                for (raw_ids[0..n_base]) |id| tier2[@intCast(id)] = 0;
                tier = 0;
            } else {
                tier = 1;
            }
        }

        const ident_base = try cuda.bufferDeviceAddress(ident_buf);
        const work_base = try cuda.bufferDeviceAddress(work_buf);
        const host_io_base = try cuda.bufferDeviceAddress(host_io);

        // Pre-allocate `pf_dev_buf` up front for `exec.prefill_chunk_max` so zero lazy
        // `.device_local` allocations happen after post-load `plan.verify(&reserved)`.
        const pf_dev_cap: usize = @max(exec.prefill_chunk_max, 1) * cuda_plan.MTP_PF_INTS_PER_ROW;
        var pf_dev_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, pf_dev_cap * @sizeOf(i32), .device_local, exec.hc);
        errdefer pf_dev_buf.deinit();

        var step_done_ev = try cuda.GpuEvent.init(exec.dev);
        errdefer step_done_ev.deinit();

        return .{
            .exec = exec,
            .kernels = kernels,
            .addrs = addrs,
            .dense_buf = dense_buf,
            .experts_buf = experts_buf,
            .experts_base = experts_base,
            .window = window,
            .ring_cells = ring_cells,
            .ring_pages = ring_pages,
            .kv_code_bytes = kv_code_bytes,
            .kv_scale_bytes = kv_scale_bytes,
            .kv_total = kv_total,
            .kv_buf = kv_buf,
            .kv_k_q = kv_base,
            .kv_v_q = kv_base + kv_code_bytes,
            .kv_k_scale = kv_base + 2 * kv_code_bytes,
            .kv_v_scale = kv_base + 2 * kv_code_bytes + kv_scale_bytes,
            .mtp_page_table_buf = mtp_page_table_buf,
            .mtp_page_table_addr = mtp_page_table_addr,
            .ident_buf = ident_buf,
            .ident_base = ident_base,
            .cap = cap,
            .n_draft_chunks = n_draft_chunks,
            .attn_scratch_stride = attn_scratch_stride,
            .kv_stores_buf = kv_stores_buf,
            .kv_stores_base = kv_stores_base,
            .slot_pend_r_buf = slot_pend_r_buf,
            .slot_pend_r_base = slot_pend_r_base,
            .dvocab_buf = dvocab_buf,
            .dvocab_base = dvocab_base,
            .n_dvocab = n_dvocab,
            .n_base = n_base,
            .n_tier1 = n_tier1,
            .n_xcap = n_xcap,
            .xbase = xbase,
            .n_xused = 0,
            .tier = tier,
            .tier2_recent = 0,
            .in_sub = in_sub,
            .tier2 = tier2,
            .has_tier2 = has_tier2,
            .work_buf = work_buf,
            .work_base = work_base,
            .wo = wo,
            .host_io = host_io,
            .host_io_base = host_io_base,
            .pf_dev_buf = pf_dev_buf,
            .pf_dev_cap = pf_dev_cap,
            .cond_runner = cond_runner,
            .step_done_ev = step_done_ev,
        };
    }

    /// Records every real `.device_local` GPU buffer owned by `MtpDrafter` for non-circular
    /// `MemoryPlan.verify(&reserved)` after open.
    pub fn recordReserved(self: *const MtpDrafter, reserved: *memory_plan.Reserved) memory_plan.Error!void {
        try reserved.add(.drafter, self.dense_buf.len);
        try reserved.add(.drafter, self.experts_buf.len);
        try reserved.add(.drafter, self.kv_buf.len);
        try reserved.add(.drafter, self.mtp_page_table_buf.len);
        if (self.kv_stores_buf) |b| try reserved.add(.drafter, b.len);
        if (self.slot_pend_r_buf) |b| try reserved.add(.drafter, b.len);
        try reserved.add(.drafter, self.ident_buf.len);
        try reserved.add(.drafter, self.work_buf.len);
        if (self.dvocab_buf) |b| try reserved.add(.drafter, b.len);
        if (self.pf_dev_buf) |b| try reserved.add(.drafter, b.len);
    }

    pub fn deinit(self: *MtpDrafter) void {
        const gpa = self.exec.gpa;
        if (self.cond_runner) |*cr| {
            cr.syncIfBusy() catch {};
            for (&self.cond_execs) |*row| {
                for (row) |*ex| {
                    cr.destroyExec(ex.*);
                    ex.* = null;
                }
            }
            cr.deinit();
            self.cond_runner = null;
        }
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
        self.step_done_ev.deinit();
        if (self.pf_dev_buf) |*b| b.deinit();
        if (self.dvocab_buf) |*b| b.deinit();
        if (self.in_sub.len > 0) gpa.free(self.in_sub);
        if (self.tier2.len > 0) gpa.free(self.tier2);
        self.xlist.deinit(gpa);
        self.xpend.deinit(gpa);
        self.host_io.deinit();
        self.work_buf.deinit();
        if (self.slot_pend_r_buf) |*b| b.deinit();
        if (self.kv_stores_buf) |*b| b.deinit();
        self.mtp_page_table_buf.deinit();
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
        if (self.exec.unusable) return error.CommandBufferExecutionFailed;
        const n_tiers: usize = if (self.has_tier2) 2 else 1;
        if (self.cond_runner != null) {
            var cond_ok = true;
            for (0..n_tiers) |tier| {
                for (1..MAX_VERIFY_T + 1) |t| {
                    if (self.cond_execs[tier][t - 1] == null) {
                        self.cond_execs[tier][t - 1] = self.captureCond(t, tier) catch |err| blk: {
                            std.log.warn("qwen4 cuda mtp: conditional graph capture failed ({s}); falling back to per-step graphs", .{@errorName(err)});
                            cond_ok = false;
                            break :blk null;
                        };
                    }
                    if (!cond_ok) break;
                }
                if (!cond_ok) break;
            }
            if (cond_ok) return;
            // Clean up partial conditional runner on fallback
            if (self.cond_runner) |*cr| {
                for (&self.cond_execs) |*row| {
                    for (row) |*ex| {
                        cr.destroyExec(ex.*);
                        ex.* = null;
                    }
                }
                cr.deinit();
                self.cond_runner = null;
            }
        }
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

    fn ctxFlush(self: *MtpDrafter) !bool {
        if (self.xpend.items.len == 0) return false;
        const dv_buf = &(self.dvocab_buf orelse return false);
        const n = self.xpend.items.len;
        const at = self.xbase + self.n_xused;
        try dv_buf.copyFromHost(self.exec.stream, at * 4, std.mem.sliceAsBytes(self.xpend.items));
        try self.xlist.appendSlice(self.exec.gpa, self.xpend.items);
        self.n_xused += n;
        self.xpend.clearRetainingCapacity();
        return true;
    }

    /// Swaps `slot`'s backing KV ring into working `kv_buf` (0 copies when solo or already active;
    /// copies only active ring pages via vectorized `copy_f4` when switching between concurrent slots).
    pub fn useSlot(self: *MtpDrafter, slot: usize) !void {
        if (self.exec.unusable) return error.CommandBufferExecutionFailed;
        if (self.cond_runner) |*cr| try cr.syncIfBusy();
        if (slot >= self.exec.max_slots) return error.InvalidShape;
        if (self.kv_stores_buf == null) {
            self.cur_slot = slot;
            return;
        }
        if (self.cur_slot == slot) return;
        const ks = self.kv_stores_buf.?;
        const copyPages = struct {
            fn run(d: *MtpDrafter, dst_base: u64, src_base: u64, active_cells: usize, buf_handle: qs.Buffer) !void {
                if (active_cells == 0) return;
                const active_pages = @min(d.ring_pages, (active_cells + 64 + QSA_PAGE_SIZE - 1) / QSA_PAGE_SIZE);
                const code_bytes = ((active_pages * QSA_NKV * QSA_PAGE_SIZE * QSA_HD) + 15) & ~@as(usize, 15);
                const scale_bytes = ((active_pages * QSA_NKV * QSA_PAGE_SIZE * (QSA_HD / 64) * 2) + 15) & ~@as(usize, 15);
                var cmd = try qs.CommandBuffer.beginWithHoldContext(d.exec.stream, false, d.exec.hc);
                defer cmd.release();
                var enc = try cmd.beginCompute();
                try qwen4_cuda.dispatch.encodeCopyF4(&enc, buf_handle.raw, buf_handle.len, d.exec.kernels.kgdag.copy_f4, src_base, dst_base, @intCast(code_bytes / 16));
                try qwen4_cuda.dispatch.encodeCopyF4(&enc, buf_handle.raw, buf_handle.len, d.exec.kernels.kgdag.copy_f4, src_base + d.kv_code_bytes, dst_base + d.kv_code_bytes, @intCast(code_bytes / 16));
                try qwen4_cuda.dispatch.encodeCopyF4(&enc, buf_handle.raw, buf_handle.len, d.exec.kernels.kgdag.copy_f4, src_base + 2 * d.kv_code_bytes, dst_base + 2 * d.kv_code_bytes, @intCast(scale_bytes / 16));
                try qwen4_cuda.dispatch.encodeCopyF4(&enc, buf_handle.raw, buf_handle.len, d.exec.kernels.kgdag.copy_f4, src_base + 2 * d.kv_code_bytes + d.kv_scale_bytes, dst_base + 2 * d.kv_code_bytes + d.kv_scale_bytes, @intCast(scale_bytes / 16));
                enc.end();
                try cmd.commitAsync();
            }
        }.run;

        if (self.cur_slot) |prev| {
            const prev_store = self.kv_stores_base + @as(u64, prev) * self.kv_total;
            try copyPages(self, prev_store, self.kv_k_q, self.slot_pos[prev], ks);
        }
        const next_store = self.kv_stores_base + @as(u64, slot) * self.kv_total;
        try copyPages(self, self.kv_k_q, next_store, self.slot_pos[slot], ks);
        self.cur_slot = slot;
    }

    pub fn resetSlot(self: *MtpDrafter, slot: usize) void {
        if (slot >= MAX_CONCURRENT_SLOTS) return;
        self.slot_pos[slot] = 0;
        self.slot_pend_t[slot] = 0;
        self.slot_pend_pos0[slot] = 0;
        self.slot_pend_acc[slot] = 0;
        self.slot_adapt[slot].reset();
        if (self.cur_slot == slot) self.cur_slot = null;
    }

    /// Saves `n_keep` accepted residual rows (`r_src_addr[0..n_keep]`) for `slot` after a batched
    /// verify round so the next round's `draftSlot` catches up and drafts for `slot`.
    pub fn saveSlotPendingR(
        self: *MtpDrafter,
        slot: usize,
        r_src_addr: u64,
        tokens: []const i32,
        pos0: usize,
        accepted: usize,
    ) !void {
        if (self.exec.unusable) return error.CommandBufferExecutionFailed;
        if (slot >= self.exec.max_slots or tokens.len == 0 or tokens.len > MAX_VERIFY_T) return error.InvalidShape;
        const pr_buf = self.slot_pend_r_buf orelse return;
        const dst_addr = self.slot_pend_r_base + @as(u64, slot * MAX_VERIFY_T * HC_DIM * @sizeOf(f32));
        const copy_f4: u32 = @intCast((tokens.len * HC_DIM) / 4);
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try qwen4_cuda.dispatch.encodeCopyF4(&enc, pr_buf.raw, pr_buf.len, self.exec.kernels.kgdag.copy_f4, r_src_addr, dst_addr, copy_f4);
        enc.end();
        try cmd.commitAsync();
        for (tokens, 0..) |tok, i| self.slot_pend_toks[slot][i] = tok;
        self.slot_pend_t[slot] = tokens.len;
        self.slot_pend_pos0[slot] = pos0;
        self.slot_pend_acc[slot] = accepted;
    }

    /// Prefills MTP KV ring for `slot` (supports `slot = 0..15` with lazy ring swap).
    pub fn prefillSlot(self: *MtpDrafter, slot: usize, r_rows_dev: u64, next_tokens: []const i32, cell0: usize) !void {
        try self.useSlot(slot);
        try self.prefill(r_rows_dev, next_tokens, cell0);
        self.slot_pos[slot] = @max(self.slot_pos[slot], cell0 + next_tokens.len);
    }

    /// Drafts `1..max_steps` tokens for `slot` using its saved `slot_pend_r` residuals and KV ring.
    pub fn draftSlot(
        self: *MtpDrafter,
        slot: usize,
        max_steps: usize,
        out_drafts: []i32,
        out_probs: []f32,
    ) !usize {
        if (self.exec.unusable) return error.CommandBufferExecutionFailed;
        if (slot >= self.exec.max_slots) return error.InvalidShape;
        const t = self.slot_pend_t[slot];
        if (t == 0 or t > MAX_VERIFY_T) return 0;
        try self.useSlot(slot);
        if (self.slot_pend_r_buf) |pr_buf| {
            // Stage this slot's saved residuals into `exec.lastWindowResidualAddr()` so the exact
            // same captured `round_graphs` + `step_graphs` replay with zero extra graphs!
            const src_addr = self.slot_pend_r_base + @as(u64, slot * MAX_VERIFY_T * HC_DIM * @sizeOf(f32));
            const dst_addr = self.exec.lastWindowResidualAddr();
            const copy_f4: u32 = @intCast((t * HC_DIM) / 4);
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try qwen4_cuda.dispatch.encodeCopyF4(&enc, pr_buf.raw, pr_buf.len, self.exec.kernels.kgdag.copy_f4, src_addr, dst_addr, copy_f4);
            enc.end();
            try cmd.commitAsync();
        }
        const lim: usize = @min(max_steps, @min(out_drafts.len, out_probs.len));
        const n = try self.draft(
            t,
            self.slot_pend_toks[slot][0..t],
            self.slot_pend_pos0[slot],
            self.slot_pend_acc[slot],
            out_drafts[0..lim],
            out_probs[0..lim],
            &self.slot_adapt[slot],
        );
        self.slot_pos[slot] = self.slot_pend_pos0[slot] + self.slot_pend_acc[slot] + 1;
        return n;
    }

    /// Catches up `slot`'s saved `slot_pend_r` residuals into its MTP KV ring without drafting
    /// (used when a slot rides a batched verify round with `d_lim == 0` so its KV ring stays synced).
    pub fn catchupSlot(self: *MtpDrafter, slot: usize) !void {
        if (self.exec.unusable) return error.CommandBufferExecutionFailed;
        if (slot >= self.exec.max_slots) return error.InvalidShape;
        const t = self.slot_pend_t[slot];
        if (t == 0 or t > MAX_VERIFY_T) return;
        const pr_buf = self.slot_pend_r_buf orelse return;
        _ = pr_buf;
        const n_keep = @min(self.slot_pend_acc[slot] + 1, t);
        const r_addr = self.slot_pend_r_base + @as(u64, slot * MAX_VERIFY_T * HC_DIM * @sizeOf(f32));
        try self.prefillSlot(slot, r_addr, self.slot_pend_toks[slot][0..n_keep], self.slot_pend_pos0[slot]);
        self.slot_pend_t[slot] = 0;
    }

    pub fn observeSlot(self: *MtpDrafter, slot: usize, probs: []const f32, n: usize, accepted: usize) void {
        if (slot >= MAX_CONCURRENT_SLOTS) return;
        self.slot_adapt[slot].observe(probs, n, accepted);
    }

    /// Resets the drafter's KV cache and tier state so a new request starts cleanly.
    pub fn reset(self: *MtpDrafter) !void {
        if (self.cond_runner) |*cr| try cr.syncIfBusy();
        try self.exec.syncMainStream();
        try self.exec.zeroChecked(self.kv_buf);
        self.cur_slot = null;
        for (0..MAX_CONCURRENT_SLOTS) |si| {
            self.slot_pos[si] = 0;
            self.slot_pend_t[si] = 0;
            self.slot_adapt[si].reset();
        }
        self.tier2_recent = 0;
        self.tier = if (self.has_tier2) 0 else 1;
    }

    pub fn beginRequest(self: *MtpDrafter, prompt: []const i32) !void {
        if (self.exec.unusable) return error.CommandBufferExecutionFailed;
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
        _ = try self.ctxFlush();
    }

    // ------------------------------------------------------------------------
    // MTP Prompt Prefill (batched MMQ Q8_0 + wide HC FP8 over PrefillState scratch,
    // mirroring Basalt prefill/draft_kv.cpp; falls back to T<=8 graphs when n < 64)
    // ------------------------------------------------------------------------
    fn initFastdiv(d_64: u64) [3]u32 {
        const d: u32 = @intCast(d_64);
        var l: u32 = 0;
        while (l < 32 and (@as(u32, 1) << @intCast(l)) < d) l += 1;
        const mp: u32 = @intCast(((@as(u64, 1) << 32) * ((@as(u64, 1) << @intCast(l)) - @as(u64, d))) / @as(u64, d) + 1);
        return .{ mp, l, d };
    }

    fn encodeMmqQ80(
        self: *const MtpDrafter,
        ce: MtpEnc,
        x_f32: u64,
        xq_mmq: u64,
        fixup_addr: u64,
        w_q80: u64,
        y_f32: u64,
        rows: usize,
        n_out: usize,
        k: usize,
        nsm: usize,
        reuse_xq: bool,
    ) qs.Error!void {
        // 1. Quantize FP32 [rows, k] -> block_q8_1_mmq (D4 layout)
        if (!reuse_xq) {
            const null64: u64 = 0;
            const k_i64: i64 = @intCast(k);
            const ne0_i64: i64 = @intCast((k + 511) & ~@as(usize, 511));
            const rows_i32: i32 = @intCast(rows);
            const blk_y: u32 = @intCast((@as(usize, @intCast(ne0_i64)) + 4 * 128 - 1) / (4 * 128));
            try ce.bind(self.kernels.quantize_mmq_d4);
            try ce.setVal(&x_f32, 0);
            try ce.setVal(&null64, 1);
            try ce.setVal(&xq_mmq, 2);
            try ce.setVal(&k_i64, 3);
            try ce.setVal(&k_i64, 4);
            try ce.setVal(&ne0_i64, 5);
            try ce.setVal(&rows_i32, 6);
            try ce.launch(.{ @intCast(rows), blk_y, 1 }, .{ 128, 1, 1 });
        }

        // 2. Select J tile matching Basalt mul_mat_q_switch_J (I = 128, fallback = false)
        const J: usize = if (rows <= 8) 8 else if (rows <= 16) 16 else if (rows <= 32) 32 else if (rows <= 64) 64 else 128;
        const mmq_pipe: qs.Pipeline = switch (J) {
            8 => self.kernels.mmq_j8,
            16 => self.kernels.mmq_j16,
            32 => self.kernels.mmq_j32,
            64 => self.kernels.mmq_j64,
            128 => self.kernels.mmq_j128,
            else => unreachable,
        };
        const fix_pipe: qs.Pipeline = switch (J) {
            8 => self.kernels.mmq_fix_j8,
            16 => self.kernels.mmq_fix_j16,
            32 => self.kernels.mmq_fix_j32,
            64 => self.kernels.mmq_fix_j64,
            128 => self.kernels.mmq_fix_j128,
            else => unreachable,
        };
        const smem_bytes: usize = J * 4 + 38912 + ((J * 144 + 1023) & ~@as(usize, 1023));

        const nty: usize = (n_out + 127) / 128;
        const ntx: usize = (rows + J - 1) / J;
        const ntiles_dst: usize = ntx * nty;
        const tiles_nwaves: usize = (ntiles_dst + nsm - 1) / nsm;
        const eff_pct: usize = (100 * ntiles_dst) / (nsm * tiles_nwaves);
        const whole: bool = eff_pct >= 90;
        const grid_x: usize = if (whole) ntiles_dst else nsm;
        const fixup_needed: bool = !whole and (ntiles_dst % nsm != 0);

        const null64: u64 = 0;
        const tmp_fixup: u64 = if (fixup_needed) fixup_addr else 0;
        const fd_k = initFastdiv(k / 32);
        const fd_1 = initFastdiv(1);
        const fd_ntx = initFastdiv(ntx);
        const nrows_x: i32 = @intCast(n_out);
        const ncols_dst: i32 = @intCast(rows);
        const stride_row_x: i32 = @intCast(k / 32);
        const ncols_y: i32 = @intCast(rows);
        const stride_col_dst: i32 = @intCast(n_out);
        const zero_i32: i32 = 0;

        try ce.bind(mmq_pipe);
        try ce.setShared(smem_bytes);
        try ce.setVal(&w_q80, 0);
        try ce.setVal(&xq_mmq, 1);
        try ce.setVal(&null64, 2);
        try ce.setVal(&null64, 3);
        try ce.setVal(&y_f32, 4);
        try ce.setVal(&tmp_fixup, 5);
        try ce.setVal(&fd_k, 6);
        try ce.setVal(&nrows_x, 7);
        try ce.setVal(&ncols_dst, 8);
        try ce.setVal(&stride_row_x, 9);
        try ce.setVal(&ncols_y, 10);
        try ce.setVal(&stride_col_dst, 11);
        try ce.setVal(&fd_1, 12);
        try ce.setVal(&fd_1, 13);
        try ce.setVal(&zero_i32, 14);
        try ce.setVal(&zero_i32, 15);
        try ce.setVal(&zero_i32, 16);
        try ce.setVal(&fd_1, 17);
        try ce.setVal(&fd_1, 18);
        try ce.setVal(&zero_i32, 19);
        try ce.setVal(&zero_i32, 20);
        try ce.setVal(&zero_i32, 21);
        try ce.setVal(&fd_ntx, 22);
        try ce.launch(.{ @intCast(grid_x), 1, 1 }, .{ 32, 8, 1 });

        if (fixup_needed) {
            try ce.bind(fix_pipe);
            try ce.setVal(&null64, 0);
            try ce.setVal(&null64, 1);
            try ce.setVal(&y_f32, 2);
            try ce.setVal(&tmp_fixup, 3);
            try ce.setVal(&fd_k, 4);
            try ce.setVal(&nrows_x, 5);
            try ce.setVal(&ncols_dst, 6);
            try ce.setVal(&stride_col_dst, 7);
            try ce.setVal(&fd_1, 8);
            try ce.setVal(&zero_i32, 9);
            try ce.setVal(&fd_1, 10);
            try ce.setVal(&zero_i32, 11);
            try ce.setVal(&fd_ntx, 12);
            try ce.launch(.{ @intCast(grid_x), 4, 1 }, .{ 32, 4, 1 });
        }
    }

    fn encodeHcReadNoneWide(
        self: *const MtpDrafter,
        ce: MtpEnc,
        m: usize,
        r_p: u64,
        mixed_out: u64,
        inject_out: u64,
        scratch_buf: qs.Buffer,
        hc_codes_off: usize,
        hc_codes_addr: u64,
        hc_controls_addr: u64,
        hc_partials_addr: u64,
        hc_norm_addr: u64,
    ) qs.Error!void {
        const m_i32: i32 = @intCast(m);
        const m_u32: u32 = @intCast(m);
        const inputs: HcInputs = .{
            .R = r_p,
            .R_out = r_p,
            .w_norm = self.addrs.attn_hc_norm,
            .epsilon = RMS_EPS,
            .columns = m_i32,
        };
        const hc_fp8_base = try cuda.bufferDeviceAddress(self.exec.hc_fp8_buf);
        const down_codes = self.addrs.attn_hc_down_codes;
        const down_scales = self.addrs.attn_hc_down_scales;
        const up_codes = self.addrs.attn_hc_up_codes;
        const up_scales = self.addrs.attn_hc_up_scales;
        const inject_w = self.addrs.attn_hc_inject;

        if (m <= 2) {
            const staged: u64 = 0;
            const down_pipe = if (m == 1) self.kernels.hc_down1_inj else self.kernels.hc_down2_inj;
            const down_smem: usize = 8 * HC_DIM + m * HC_DIM;
            try ce.bind(down_pipe);
            try ce.setVal(&inputs, 0);
            try ce.setVal(&down_codes, 1);
            try ce.setVal(&down_scales, 2);
            try ce.setVal(&inject_w, 3);
            try ce.setVal(&staged, 4);
            try ce.setVal(&hc_norm_addr, 5);
            try ce.setVal(&hc_partials_addr, 6);
            try ce.setVal(&inject_out, 7);
            try ce.setShared(down_smem);
            try ce.launch(.{ 32, 1, 1 }, .{ 1024, 1, 1 });

            const null_p: u64 = 0;
            const up_out: UpOutput = .{ .z = hc_norm_addr, .x = mixed_out, .columns = m_i32 };
            try ce.bind(self.kernels.hc_up_latent);
            try ce.setVal(&null_p, 0);
            try ce.setVal(&null_p, 1);
            try ce.setVal(&up_codes, 2);
            try ce.setVal(&up_scales, 3);
            try ce.setVal(&up_out, 4);
            try ce.setVal(&hc_partials_addr, 5);
            try ce.setVal(&staged, 6);
            try ce.setVal(&inputs.R_out, 7);
            try ce.launch(.{ 256, 1, 1 }, .{ 128, 1, 1 });
            return;
        }

        const ctrl_elems: usize = m * 16 * 5;
        const uscales_p = hc_controls_addr + ctrl_elems * 4;
        const up_out: UpOutput = .{ .z = hc_norm_addr, .x = mixed_out, .columns = m_i32 };

        if (m <= 80) {
            try ce.bind(self.kernels.hc_enc_inj);
            try ce.setVal(&inputs, 0);
            try ce.setVal(&inject_w, 1);
            try ce.setVal(&hc_codes_addr, 2);
            try ce.setVal(&hc_controls_addr, 3);
            try ce.setVal(&hc_norm_addr, 4);
            try ce.launch(.{ m_u32 * @as(u32, HC), 1, 1 }, .{ 256, 1, 1 });

            const maps: Fp8TmaDescriptors = .{
                .activation = try cuda.encodeTensorMap2DEx(
                    self.exec.dev,
                    cuda.CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    scratch_buf,
                    hc_codes_off,
                    HC_DIM,
                    @intCast(m),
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
            try ce.setVal(&maps, 0);
            try ce.setVal(&hc_partials_addr, 1);
            try ce.setVal(&m_i32, 2);
            try ce.setShared(16448);
            try ce.launch(.{ 256, (m_u32 + 15) / 16, 1 }, .{ 64, 1, 1 });

            try ce.bind(self.kernels.hc_finish_inj);
            try ce.setVal(&hc_partials_addr, 0);
            try ce.setVal(&down_scales, 1);
            try ce.setVal(&hc_controls_addr, 2);
            try ce.setVal(&hc_codes_addr, 3);
            try ce.setVal(&uscales_p, 4);
            try ce.setVal(&inject_out, 5);
            try ce.setVal(&m_i32, 6);
            try ce.launch(.{ 1, m_u32, 1 }, .{ 256, 1, 1 });

            const null_p: u64 = 0;
            try ce.bind(self.kernels.hc_up_enc);
            try ce.setVal(&hc_codes_addr, 0);
            try ce.setVal(&uscales_p, 1);
            try ce.setVal(&up_codes, 2);
            try ce.setVal(&up_scales, 3);
            try ce.setVal(&up_out, 4);
            try ce.setVal(&null_p, 5);
            try ce.setVal(&null_p, 6);
            try ce.setVal(&null_p, 7);
            try ce.launch(.{ 256, (m_u32 + 15) / 16, 1 }, .{ 128, 1, 1 });
        } else {
            // Wide route (80 < m <= 512): Segment<16, 32>, T=64, Stages=2
            try ce.bind(self.kernels.hc_enc_inj_w);
            try ce.setVal(&inputs, 0);
            try ce.setVal(&inject_w, 1);
            try ce.setVal(&hc_codes_addr, 2);
            try ce.setVal(&hc_controls_addr, 3);
            try ce.setVal(&hc_norm_addr, 4);
            try ce.launch(.{ m_u32 * @as(u32, HC), 1, 1 }, .{ 256, 1, 1 });

            const maps: Fp8TmaDescriptors = .{
                .activation = try cuda.encodeTensorMap2DEx(
                    self.exec.dev,
                    cuda.CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    scratch_buf,
                    hc_codes_off,
                    HC_DIM,
                    @intCast(m),
                    HC_DIM,
                    128,
                    64,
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
                    32,
                    cuda.CU_TENSOR_MAP_SWIZZLE_128B,
                    cuda.CU_TENSOR_MAP_L2_PROMOTION_NONE,
                ),
            };
            try ce.bind(self.kernels.hc_down_small_w);
            try ce.setVal(&maps, 0);
            try ce.setVal(&hc_partials_addr, 1);
            try ce.setVal(&m_i32, 2);
            try ce.setShared(24608);
            try ce.launch(.{ 128, (m_u32 + 63) / 64, 1 }, .{ 288, 1, 1 });

            try ce.bind(self.kernels.hc_finish_inj_w);
            try ce.setVal(&hc_partials_addr, 0);
            try ce.setVal(&down_scales, 1);
            try ce.setVal(&hc_controls_addr, 2);
            try ce.setVal(&hc_codes_addr, 3);
            try ce.setVal(&uscales_p, 4);
            try ce.setVal(&inject_out, 5);
            try ce.setVal(&m_i32, 6);
            try ce.launch(.{ 1, m_u32, 1 }, .{ 256, 1, 1 });

            const wide_pipe = if (m <= 160) self.kernels.hc_up_wide_2 else self.kernels.hc_up_wide_4;
            const tile_cols: u32 = if (m <= 160) 32 else 64;
            try ce.bind(wide_pipe);
            try ce.setVal(&hc_codes_addr, 0);
            try ce.setVal(&uscales_p, 1);
            try ce.setVal(&up_codes, 2);
            try ce.setVal(&up_scales, 3);
            try ce.setVal(&up_out, 4);
            try ce.launch(.{ 256, (m_u32 + tile_cols - 1) / tile_cols, 1 }, .{ 128, 1, 1 });
        }
    }

    fn prefillBatched(self: *MtpDrafter, r_rows_dev: u64, next_tokens: []const i32, cell0: usize) !bool {
        const ps = &(self.exec.prefill_state orelse return false);
        const n = next_tokens.len;
        const sv = ps.scratchView();
        if (n < 64 or n > sv.chunk_max) return false;
        const nsm: usize = @intCast(sv.sms);

        // Carve scratch inside PrefillState's o.region past the upper half of widened FP32 `o.R` (zero extra VRAM!)
        const r_overflow: usize = sv.chunk_max * HC_DIM * @sizeOf(u16);
        if (sv.region_bytes <= r_overflow) return false;
        const hc_max_t: usize = 512;
        const align256 = struct {
            fn f(c: *usize, bytes: usize) usize {
                const a = (c.* + 255) & ~@as(usize, 255);
                c.* = a + bytes;
                return a;
            }
        }.f;

        const avail = sv.region_bytes - r_overflow;
        const fixed_bytes = nsm * 128 * 128 * 4 + hc_max_t * (HC_DIM + (16 * 5 + 1) * 4 + HC_LR * 16 * 4 + HC_DIM * 2) + 8192;
        if (avail <= fixed_bytes) return false;
        const per_row_bytes: usize = 4 * (2 * N_EMBD + 3 * HC_DIM + HC + N_EMBD + 2 * QSA_NKV * QSA_HD) + HC * (N_EMBD / 128) * 144 + 64;
        var B: usize = @min(n, @as(usize, 1024));
        const max_b = ((avail - fixed_bytes) / per_row_bytes) & ~@as(usize, 63);
        if (max_b < 64) return false;
        if (B > max_b) B = max_b;

        var cur: usize = sv.region + r_overflow;
        const off_emb = align256(&cur, B * N_EMBD * 4);
        const off_e2 = align256(&cur, B * N_EMBD * 4);
        const off_hn = align256(&cur, B * HC_DIM * 4);
        const off_h2 = align256(&cur, B * HC_DIM * 4);
        const off_rm = align256(&cur, B * HC_DIM * 4);
        const off_grs = align256(&cur, B * HC * 4);
        const off_mixed = align256(&cur, B * N_EMBD * 4);
        const off_kc = align256(&cur, B * QSA_NKV * QSA_HD * 4);
        const off_vc = align256(&cur, B * QSA_NKV * QSA_HD * 4);
        const xq_bytes = (B * HC * (N_EMBD / 128) + 128) * 144;
        const off_xq = align256(&cur, xq_bytes);
        const off_fixup = align256(&cur, nsm * 128 * 128 * 4);
        const off_hc_codes = align256(&cur, hc_max_t * HC_DIM);
        const off_hc_controls = align256(&cur, hc_max_t * (16 * 5 + 1) * 4);
        const off_hc_partials = align256(&cur, HC_LR * 16 * hc_max_t * 4);
        const off_hc_norm = align256(&cur, hc_max_t * HC_DIM * 2);
        if (cur - sv.region > sv.region_bytes) return false;

        // Upload all `next_tokens` once into PrefillState's tok_dev slot (before o.region)
        var sbuf = sv.buf;
        try sbuf.copyFromHost(self.exec.stream, sv.tok_dev, std.mem.sliceAsBytes(next_tokens));

        const emb_addr = sv.base + off_emb;
        const e2_addr = sv.base + off_e2;
        const hn_addr = sv.base + off_hn;
        const h2_addr = sv.base + off_h2;
        const rm_addr = sv.base + off_rm;
        const grs_addr = sv.base + off_grs;
        const mixed_addr = sv.base + off_mixed;
        const kc_addr = sv.base + off_kc;
        const vc_addr = sv.base + off_vc;
        const xq_addr = sv.base + off_xq;
        const fixup_addr = sv.base + off_fixup;
        const hc_codes_addr = sv.base + off_hc_codes;
        const hc_controls_addr = sv.base + off_hc_controls;
        const hc_partials_addr = sv.base + off_hc_partials;
        const hc_norm_addr = sv.base + off_hc_norm;
        const tok_base = sv.base + sv.tok_dev;

        const emb_base = try cuda.bufferDeviceAddress(self.exec.emb_buf);
        const emb_hot = try cuda.bufferDeviceAddress(self.exec.emb_hot_buf);
        const page_table_addr = self.mtp_page_table_addr;

        const ticket = try validateMtpContract(sv.buf.raw, sv.total);
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        const ce = MtpEnc.init(&enc, ticket);

        var b0: usize = 0;
        while (b0 < n) : (b0 += B) {
            const nb: usize = @min(B, n - b0);
            const c0: i64 = @intCast(cell0 + b0);

            // 1. Embed next tokens -> rms_rows -> MMQ Q8_0 fc_embedding
            {
                const emb_type: i32 = NATIVE_TYPE_Q8_0;
                const hot_rows: i64 = ce_mod.EMB_HOT_ROWS;
                const row_bytes: u64 = Q8_0_ROW_BYTES_2048;
                const tok_p = tok_base + b0 * 4;
                const n_embd_i64: i64 = N_EMBD;
                try ce.bind(self.kernels.embed_rows);
                try ce.setVal(&emb_type, 0);
                try ce.setVal(&emb_base, 1);
                try ce.setVal(&emb_hot, 2);
                try ce.setVal(&hot_rows, 3);
                try ce.setVal(&row_bytes, 4);
                try ce.setVal(&tok_p, 5);
                try ce.setVal(&n_embd_i64, 6);
                try ce.setVal(&emb_addr, 7);
                try ce.launch(.{ @intCast(nb), 1, 1 }, .{ 128, 1, 1 });
            }
            {
                const cols_i64: i64 = N_EMBD;
                const eps: f32 = RMS_EPS;
                try ce.bind(self.kernels.rms_rows);
                try ce.setVal(&emb_addr, 0);
                try ce.setVal(&self.addrs.pre_fc_norm_embedding, 1);
                try ce.setVal(&cols_i64, 2);
                try ce.setVal(&cols_i64, 3);
                try ce.setVal(&eps, 4);
                try ce.launch(.{ @intCast(nb), 1, 1 }, .{ 256, 1, 1 });
            }
            try self.encodeMmqQ80(ce, emb_addr, xq_addr, fixup_addr, self.addrs.fc_embedding, e2_addr, nb, N_EMBD, N_EMBD, nsm, false);

            // 2. Copy R_rows[b0..b0+nb] -> hn -> rms_rows -> MMQ Q8_0 fc_hidden (nb * 4 rows)
            {
                const src_r = r_rows_dev + @as(u64, b0) * HC_DIM * 4;
                try qwen4_cuda.dispatch.encodeCopyF4(
                    &enc,
                    sv.buf.raw,
                    sv.total,
                    self.exec.kernels.kgdag.copy_f4,
                    src_r,
                    hn_addr,
                    @intCast((nb * HC_DIM) / 4),
                );
            }
            {
                const cols_i64: i64 = HC_DIM;
                const eps: f32 = RMS_EPS;
                try ce.bind(self.kernels.rms_rows);
                try ce.setVal(&hn_addr, 0);
                try ce.setVal(&self.addrs.pre_fc_norm_hidden, 1);
                try ce.setVal(&cols_i64, 2);
                try ce.setVal(&cols_i64, 3);
                try ce.setVal(&eps, 4);
                try ce.launch(.{ @intCast(nb), 1, 1 }, .{ 256, 1, 1 });
            }
            try self.encodeMmqQ80(ce, hn_addr, xq_addr, fixup_addr, self.addrs.fc_hidden, h2_addr, nb * HC, N_EMBD, N_EMBD, nsm, false);

            // 3. Rm = h2 + broadcast(e2)
            try qwen4_cuda.dispatch.encodeAddStreamsBroadcast(
                &enc,
                sv.buf.raw,
                sv.total,
                self.exec.kernels.kgdag.add_streams_broadcast,
                h2_addr,
                e2_addr,
                rm_addr,
                N_EMBD,
                HC,
                @intCast(nb),
            );

            // 4. Attention Hyper-Connection FP8 Read in tiles of up to 512 tokens
            var t0: usize = 0;
            while (t0 < nb) : (t0 += hc_max_t) {
                const nt: usize = @min(hc_max_t, nb - t0);
                try self.encodeHcReadNoneWide(
                    ce,
                    nt,
                    rm_addr + t0 * HC_DIM * 4,
                    mixed_addr + t0 * N_EMBD * 4,
                    grs_addr + t0 * HC * 4,
                    sv.buf,
                    off_hc_codes,
                    hc_codes_addr,
                    hc_controls_addr,
                    hc_partials_addr,
                    hc_norm_addr,
                );
            }

            // 5. K/V MMQ Q8_0 projections (single quantize of `mixed_addr`) + K rms_rows + K RoPE + INT8 KV append
            const kv_dim: usize = QSA_NKV * QSA_HD;
            try self.encodeMmqQ80(ce, mixed_addr, xq_addr, fixup_addr, self.addrs.k_proj, kc_addr, nb, kv_dim, N_EMBD, nsm, false);
            try self.encodeMmqQ80(ce, mixed_addr, xq_addr, fixup_addr, self.addrs.v_proj, vc_addr, nb, kv_dim, N_EMBD, nsm, true);
            {
                const hd_i64: i64 = QSA_HD;
                const eps: f32 = RMS_EPS;
                try ce.bind(self.kernels.rms_rows);
                try ce.setVal(&kc_addr, 0);
                try ce.setVal(&self.addrs.k_norm, 1);
                try ce.setVal(&hd_i64, 2);
                try ce.setVal(&hd_i64, 3);
                try ce.setVal(&eps, 4);
                try ce.launch(.{ @intCast(nb * QSA_NKV), 1, 1 }, .{ 256, 1, 1 });
            }
            {
                const rope: RopeArgs = .{};
                const rt: prefill_mod.RopeTab = .{};
                const heads_i64: i64 = QSA_NKV;
                const hd_i64: i64 = QSA_HD;
                const ld_i64: i64 = kv_dim;
                try ce.bind(self.kernels.rope_f32);
                try ce.setVal(&kc_addr, 0);
                try ce.setVal(&heads_i64, 1);
                try ce.setVal(&hd_i64, 2);
                try ce.setVal(&ld_i64, 3);
                try ce.setVal(&c0, 4);
                try ce.setVal(&rope.theta_scale, 5);
                try ce.setVal(&rope.freq_scale, 6);
                try ce.setVal(&rope.corr_low, 7);
                try ce.setVal(&rope.corr_high, 8);
                try ce.setVal(&rope.ext_factor, 9);
                try ce.setVal(&rope.mscale, 10);
                try ce.setVal(&rope.mtab, 11);
                try ce.setVal(&rt, 12);
                try ce.launch(.{ @intCast(nb * QSA_NKV), 1, 1 }, .{ 32, 1, 1 });
            }
            {
                const ps_i64: i64 = QSA_PAGE_SIZE;
                const zero64: u64 = 0;
                const empty_host: ce_mod.KvHostPools = .{};
                const nkv_i32: i32 = QSA_NKV;
                try ce.bind(self.kernels.kv_append_f32);
                try ce.setVal(&kc_addr, 0);
                try ce.setVal(&vc_addr, 1);
                try ce.setVal(&c0, 2);
                try ce.setVal(&page_table_addr, 3);
                try ce.setVal(&ps_i64, 4);
                try ce.setVal(&zero64, 5);
                try ce.setVal(&zero64, 6);
                try ce.setVal(&self.kv_k_q, 7);
                try ce.setVal(&self.kv_v_q, 8);
                try ce.setVal(&self.kv_k_scale, 9);
                try ce.setVal(&self.kv_v_scale, 10);
                try ce.setVal(&empty_host, 11);
                try ce.setVal(&empty_host, 12);
                try ce.setVal(&nkv_i32, 13);
                try ce.launch(.{ @intCast(nb), QSA_NKV, 8 }, .{ 64, 1, 1 });
            }
        }

        enc.end();
        try self.exec.commitAndWaitChecked(&cmd);
        return true;
    }

    pub fn prefill(self: *MtpDrafter, r_rows_dev: u64, next_tokens: []const i32, cell0: usize) !void {
        if (self.exec.unusable) return error.CommandBufferExecutionFailed;
        if (self.cond_runner) |*cr| try cr.syncIfBusy();
        const n = next_tokens.len;
        if (n == 0) return;
        if (cell0 + n > self.exec.max_cells or (self.window == 0 and cell0 + n > self.cap) or (self.window > 0 and n > self.ring_cells)) return error.InvalidShape;
        if (try self.prefillBatched(r_rows_dev, next_tokens, cell0)) return;
        const gpa = self.exec.gpa;
        const per_row: usize = 1 + QSA_STEP_COUNT + QSA_NH;
        const total_ints = n * per_row;
        if (self.pf_dev_cap < total_ints) {
            if (self.pf_dev_buf) |*b| {
                b.deinit();
                self.pf_dev_buf = null;
                self.pf_dev_cap = 0;
            }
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

        const ticket = try validateMtpContract(self.work_buf.raw, self.wo.total);
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        const ce = MtpEnc.init(&enc, ticket);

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
            try ce.setVal(&stage, 0);
            try ce.launch(.{ @as(u32, @intCast(stage.ns)) + fb, 1, 1 }, .{ 256, 1, 1 });

            try self.prefill_graphs[t - 1].?.replay(&enc, &.{});
        }
        enc.end();
        try self.exec.commitAndWaitChecked(&cmd);
    }

    fn spinWaitResult(self: *MtpDrafter, slot: *const i32) qs.Error!i32 {
        return ce_mod.spinWaitNonNegWithEvent(slot, &self.step_done_ev) catch |err| {
            self.exec.unusable = true;
            return err;
        };
    }

    // ------------------------------------------------------------------------
    // MTP Draft Round (CUDA 12.4 Conditional Graph + DraftCumAdapt, zero inter-step sync)
    // ------------------------------------------------------------------------
    fn spinWaitCond(cr: *cond_graph.CondGraphRunner, slot: *const i32) qs.Error!i32 {
        var spins: u32 = 0;
        while (true) {
            const v = @atomicLoad(i32, slot, .acquire);
            if (v >= 0) return v;
            spins +%= 1;
            if (spins < 10_000) {
                std.atomic.spinLoopHint();
            } else {
                std.Thread.yield() catch {};
            }
            const mask: u32 = if (spins < 10_000) 1023 else 63;
            if ((spins & mask) == 0) {
                if (try cr.streamDone()) {
                    return @atomicLoad(i32, slot, .acquire);
                }
            }
        }
    }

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
        if (self.exec.unusable) return error.CommandBufferExecutionFailed;
        if (t < 1 or t > MAX_VERIFY_T or accepted >= t) return error.InvalidShape;
        const max_steps: usize = @min(MAX_VERIFY_T - 1, @min(out_drafts.len, out_probs.len));
        if (max_steps == 0) return 0;
        const n_keep: usize = accepted + 1;
        if (pos + n_keep > self.exec.max_cells or pos + accepted + max_steps > self.exec.max_cells or
            (self.window == 0 and pos + accepted + max_steps > self.cap)) return error.InvalidShape;

        if (self.n_xcap > 0) {
            for (0..n_keep) |i| try self.ctxNote(tokens[i]);
            const flushed = try self.ctxFlush();
            if (flushed and self.cond_runner != null) {
                try self.exec.syncMainStream();
            }
        }
        if (self.has_tier2) {
            for (0..n_keep) |i| {
                const tok = tokens[i];
                if (tok >= 0 and tok < N_VOCAB and self.tier2[@intCast(tok)] != 0) self.tier2_recent = 32;
            }
            self.tier = if (self.tier2_recent > 0) 1 else 0;
            if (self.tier2_recent > 0) self.tier2_recent -= 1;
        }
        const tier = self.tier;

        // Sync any skipped conditional tail nodes from the previous round before touching host_io.
        if (self.cond_runner) |*cr| try cr.syncIfBusy();

        // Populate pinned host staging
        const h_tok = self.hostI32(HIO_TOK, MAX_VERIFY_T);
        const h_step = self.hostI32(HIO_STEP, 2 * MAX_VERIFY_T * 4);
        const h_pos = self.hostI32(HIO_POS, 2 * MAX_VERIFY_T * QSA_NH);
        const h_row = self.hostI32(HIO_ROW, ROW_WORDS);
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

        for (0..n_keep) |i| {
            h_tok[i] = tokens[i];
            putRow(h_step, h_pos, i, pos + i);
        }
        putRow(h_step, h_pos, 2 * MAX_VERIFY_T - 1, pos + accepted);
        for (1..max_steps) |j| {
            putRow(h_step, h_pos, MAX_VERIFY_T + j - 1, pos + accepted + j);
        }
        for (0..max_steps) |j| @atomicStore(i32, &h_out[j], -1, .release);
        @memset(h_row[0..ROW_WORDS], 0);
        h_row[0] = @intCast(accepted);
        h_row[1] = 0;
        h_row[2] = 0;
        h_row[3] = @bitCast(cum.cur);
        // h_row[4..39] = 0 (DraftRule.on == 0 -> device uses exact DraftCumAdapt)
        h_row[39] = @intCast(max_steps);
        @atomicStore(i32, &h_row[1], 0, .seq_cst);

        // Fast path: ONE CUDA 12.4 Conditional Graph launch covering steps 0..max_steps-1.
        // Zero inter-step host round trips, zero wasted steps, and returns immediately after
        // the last kept draft arrives while skipped conditional nodes finish concurrently!
        if (self.cond_runner) |*cr| {
            if (self.cond_execs[tier][n_keep - 1] == null) {
                self.cond_execs[tier][n_keep - 1] = try self.captureCond(n_keep, tier);
            }
            try cr.launchAsync(self.cond_execs[tier][n_keep - 1]);
            // Hide 100% of host PLE IQ4_NL gather behind GPU MTP execution!
            self.exec.beginPlePrefetch(tokens[accepted]);

            const d0 = try spinWaitCond(cr, &h_out[0]);
            if (d0 < 0) {
                try cr.syncIfBusy();
                return error.CommandBufferExecutionFailed;
            }
            out_drafts[0] = d0;
            out_probs[0] = @atomicLoad(f32, &h_prob[0], .acquire);
            self.exec.prefetchPleRow(d0);
            var n_drafts: usize = 1;

            var j: usize = 1;
            while (j < max_steps and cum.keep(out_probs[0..n_drafts], j - 1)) : (j += 1) {
                const dj = try spinWaitCond(cr, &h_out[j]);
                if (dj < 0) {
                    try cr.syncIfBusy();
                    return error.CommandBufferExecutionFailed;
                }
                out_drafts[j] = dj;
                out_probs[j] = @atomicLoad(f32, &h_prob[j], .acquire);
                self.exec.prefetchPleRow(dj);
                n_drafts += 1;
            }
            return n_drafts;
        }

        // Fallback: per-step CUDA graphs (used only if CUDA 12.4 conditional graphs are unavailable).
        if (self.round_graphs[tier][n_keep - 1] == null) {
            self.round_graphs[tier][n_keep - 1] = try self.captureRound(n_keep, tier);
        }
        for (1..max_steps) |j| {
            if (self.step_graphs[tier][j] == null) {
                self.step_graphs[tier][j] = try self.captureStep(j, tier);
            }
        }
        {
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.round_graphs[tier][n_keep - 1].?.replay(&enc, &.{});
            enc.end();
            try cmd.commitAsync();
            try self.step_done_ev.record(self.exec.stream);
        }
        out_drafts[0] = try self.spinWaitResult(&h_out[0]);
        out_probs[0] = @atomicLoad(f32, &h_prob[0], .acquire);
        var n_drafts: usize = 1;

        var j: usize = 1;
        while (j < max_steps and cum.keep(out_probs[0..n_drafts], j - 1)) : (j += 1) {
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.step_graphs[tier][j].?.replay(&enc, &.{});
            enc.end();
            try cmd.commitAsync();
            try self.step_done_ev.record(self.exec.stream);

            out_drafts[j] = try self.spinWaitResult(&h_out[j]);
            out_probs[j] = @atomicLoad(f32, &h_prob[j], .acquire);
            n_drafts += 1;
        }

        return n_drafts;
    }

    // ------------------------------------------------------------------------
    // Graph Capture: Prefill (K/V only), Round (T catch-up + draft 0), and Chain Step j
    // ------------------------------------------------------------------------
    const DeferredLaneSpan = struct {
        fork_before: u32,
        start: u32,
        end: u32,
    };

    fn capturePrefill(self: *MtpDrafter, t: usize) !qs.ReplayGraph {
        var g = qs.ReplayGraph.init(self.exec.gpa);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.exec.gpa);
        const ticket = try validateMtpContract(self.work_buf.raw, self.wo.total);
        var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = MtpEnc.init(&rec_enc, ticket);
        try self.encodeForward(ce, &g, &lanes, t, 0, false, false, false, false, null, null, null, 0);
        try g.bakeReplayBatch();
        try cuda.setNextReplayGraphLanes(self.exec.stream, lanes.items);
        errdefer cuda.setNextReplayGraphLanes(self.exec.stream, &.{}) catch {};
        try self.exec.preuploadGraph(&g);
        return g;
    }

    fn captureRound(self: *MtpDrafter, t: usize, tier: usize) !qs.ReplayGraph {
        var g = qs.ReplayGraph.init(self.exec.gpa);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.exec.gpa);
        const ticket = try validateMtpContract(self.work_buf.raw, self.wo.total);
        var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = MtpEnc.init(&rec_enc, ticket);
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
        try ce.setVal(&stage, 0);
        try ce.launch(.{ 4 + fb, 1, 1 }, .{ 256, 1, 1 });

        // Catch-up K/V append over T rows (K/V deferred on Lane 1 to overlap draft-0's Q!)
        var deferred_kv: DeferredLaneSpan = undefined;
        try self.encodeForward(ce, &g, &lanes, t, 0, false, false, false, false, &deferred_kv, null, null, tier);
        // Full draft step 0 reusing catch-up row `accepted`, precomputing step-1 `h2` on Lane 1 beside head!
        var deferred_nh: DeferredLaneSpan = undefined;
        try self.encodeForward(ce, &g, &lanes, 1, ra, true, true, false, true, null, deferred_kv, &deferred_nh, tier);
        try self.encodeStepEnd(ce, 0, &.{});
        // Join next-step hidden projection at graph end so `h_out[0]` wakes CPU immediately while `h2` finishes.
        try lanes.append(self.exec.gpa, .{
            .fork_before_cmd = deferred_nh.fork_before,
            .start_cmd = deferred_nh.start,
            .end_cmd = deferred_nh.end,
            .join_before_cmd = @intCast(g.cmdCount()),
            .lane = 1,
        });
        try g.bakeReplayBatch();
        try cuda.setNextReplayGraphLanes(self.exec.stream, lanes.items);
        errdefer cuda.setNextReplayGraphLanes(self.exec.stream, &.{}) catch {};
        try self.exec.preuploadGraph(&g);
        return g;
    }

    fn captureStep(self: *MtpDrafter, j: usize, tier: usize) !qs.ReplayGraph {
        var g = qs.ReplayGraph.init(self.exec.gpa);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.exec.gpa);
        const ticket = try validateMtpContract(self.work_buf.raw, self.wo.total);
        var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = MtpEnc.init(&rec_enc, ticket);
        const step_row = MAX_VERIFY_T + j - 1;
        const pre_next = (j + 1 < MAX_VERIFY_T - 1);
        // Chain step j reuses `h2` precomputed beside the previous step's head (`pre_hidden = true`)
        // and reads the drafted token left in `tok[0]` by previous `mtp_step_end`.
        var deferred_nh: DeferredLaneSpan = undefined;
        try self.encodeForward(
            ce,
            &g,
            &lanes,
            1,
            step_row,
            true,
            false,
            true,
            pre_next,
            null,
            null,
            if (pre_next) &deferred_nh else null,
            tier,
        );
        try self.encodeStepEnd(ce, j, &.{});
        if (pre_next) {
            try lanes.append(self.exec.gpa, .{
                .fork_before_cmd = deferred_nh.fork_before,
                .start_cmd = deferred_nh.start,
                .end_cmd = deferred_nh.end,
                .join_before_cmd = @intCast(g.cmdCount()),
                .lane = 1,
            });
        }
        try g.bakeReplayBatch();
        try cuda.setNextReplayGraphLanes(self.exec.stream, lanes.items);
        errdefer cuda.setNextReplayGraphLanes(self.exec.stream, &.{}) catch {};
        try self.exec.preuploadGraph(&g);
        return g;
    }

    /// Captures catch-up (`t` rows) + conditional draft chain (`0..MAX_VERIFY_T-2`) into ONE
    /// CUDA 12.4 Conditional Graph (`[round, h1] -> IF h1 [step 1, h2] -> ... -> IF h6 [step 6]`).
    fn captureCond(self: *MtpDrafter, t: usize, tier: usize) !cond_graph.CUgraphExec {
        const cr = &(self.cond_runner orelse return error.UnsupportedOperation);
        const ticket = try validateMtpContract(self.work_buf.raw, self.wo.total);
        const Ctx = struct {
            d: *MtpDrafter,
            t: usize,
            tier: usize,
            ticket: qs.op_contract.Validated(MtpRoute, void),
        };
        var ctx: Ctx = .{ .d = self, .t = t, .tier = tier, .ticket = ticket };
        const cb: cond_graph.CondGraphRunner.SegmentCallback = .{
            .ctx = @ptrCast(&ctx),
            .recordRound = struct {
                fn f(raw_ctx: *anyopaque, rec: *cond_graph.Recorder, lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan), handles: []const u64) anyerror!void {
                    const c: *Ctx = @ptrCast(@alignCast(raw_ctx));
                    const d = c.d;
                    var dummy_enc: qs.Encoder = .{ .vt = d.exec.stream.vt, .raw = null };
                    const ce = MtpEnc.initRecorder(&dummy_enc, c.ticket, rec);
                    const ra: usize = 2 * MAX_VERIFY_T - 1;
                    const rows: usize = 2 * MAX_VERIFY_T;

                    var stage: MtpStageArgs = .{
                        .ns = 4,
                        .fdst = d.wptr(d.wo.Rin),
                        .fsrc = d.exec.lastWindowResidualAddr(),
                        .n4 = @intCast((c.t * HC_DIM) / 4),
                    };
                    stage.s[0] = .{ .dst = d.wptr(d.wo.tok), .src = d.hptr(HIO_TOK), .n = @intCast(c.t) };
                    stage.s[1] = .{ .dst = d.wptr(d.wo.step), .src = d.hptr(HIO_STEP), .n = @intCast(rows * 4) };
                    stage.s[2] = .{ .dst = d.wptr(d.wo.pos), .src = d.hptr(HIO_POS), .n = @intCast(rows * QSA_NH) };
                    stage.s[3] = .{ .dst = d.wptr(d.wo.row), .src = d.hptr(HIO_ROW), .n = @intCast(ROW_WORDS) };
                    const fb: u32 = @intCast(@min((@as(usize, @intCast(stage.n4)) + 255) / 256, 30));
                    try ce.bind(d.kernels.mtp_stage);
                    try ce.setVal(&stage, 0);
                    try ce.launch(.{ 4 + fb, 1, 1 }, .{ 256, 1, 1 });

                    var deferred_kv: DeferredLaneSpan = undefined;
                    try d.encodeForward(ce, null, lanes, c.t, 0, false, false, false, false, &deferred_kv, null, null, c.tier);
                    var deferred_nh: DeferredLaneSpan = undefined;
                    try d.encodeForward(ce, null, lanes, 1, ra, true, true, false, true, null, deferred_kv, &deferred_nh, c.tier);
                    try d.encodeStepEnd(ce, 0, handles);
                    try lanes.append(d.exec.gpa, .{
                        .fork_before_cmd = deferred_nh.fork_before,
                        .start_cmd = deferred_nh.start,
                        .end_cmd = deferred_nh.end,
                        .join_before_cmd = ce.cmdCount(null),
                        .lane = 1,
                    });
                }
            }.f,
            .recordStep = struct {
                fn f(raw_ctx: *anyopaque, j: usize, rec: *cond_graph.Recorder, lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan), next_handle: u64) anyerror!void {
                    const c: *Ctx = @ptrCast(@alignCast(raw_ctx));
                    const d = c.d;
                    var dummy_enc: qs.Encoder = .{ .vt = d.exec.stream.vt, .raw = null };
                    const ce = MtpEnc.initRecorder(&dummy_enc, c.ticket, rec);
                    const step_row = MAX_VERIFY_T + j - 1;
                    const pre_next = (next_handle != 0);
                    var deferred_nh: DeferredLaneSpan = undefined;
                    try d.encodeForward(
                        ce,
                        null,
                        lanes,
                        1,
                        step_row,
                        true,
                        false,
                        true,
                        pre_next,
                        null,
                        null,
                        if (pre_next) &deferred_nh else null,
                        c.tier,
                    );
                    const h_arr = [_]u64{next_handle};
                    try d.encodeStepEnd(ce, j, if (next_handle != 0) h_arr[0..1] else &.{});
                    if (pre_next) {
                        try lanes.append(d.exec.gpa, .{
                            .fork_before_cmd = deferred_nh.fork_before,
                            .start_cmd = deferred_nh.start,
                            .end_cmd = deferred_nh.end,
                            .join_before_cmd = ce.cmdCount(null),
                            .lane = 1,
                        });
                    }
                }
            }.f,
        };
        return cr.captureConditional(MAX_VERIFY_T - 1, cb);
    }

    fn encodeStepEnd(self: *const MtpDrafter, ce: MtpEnc, j: usize, cond_handles: []const u64) qs.Error!void {
        const out_ids = self.wptr(self.wo.out_ids);
        const row_zero = self.wptr(self.wo.row) + 4; // h_row[1] == 0
        const tok_dst = self.wptr(self.wo.tok);
        const m_out = self.hptr(HIO_OUT);
        const j_i32: i32 = @intCast(j);
        const probs = self.wptr(self.wo.probs);
        const m_prob = self.hptr(HIO_PROB);
        var cond: StepEndCond = .{};
        const n_c: usize = @min(cond_handles.len, cond.h.len);
        for (0..n_c) |k| cond.h[k] = cond_handles[k];
        const n_cond: i32 = @intCast(n_c);
        const th_bits: u64 = if (n_c > 0) self.wptr(self.wo.row) + 12 else 0; // &row[3]
        const hist: u64 = if (n_c > 0) self.hptr(HIO_PROB) else 0;

        try ce.bind(self.kernels.mtp_step_end);
        try ce.setVal(&out_ids, 0);
        try ce.setVal(&row_zero, 1);
        try ce.setVal(&tok_dst, 2);
        try ce.setVal(&m_out, 3);
        try ce.setVal(&j_i32, 4);
        try ce.setVal(&probs, 5);
        try ce.setVal(&m_prob, 6);
        try ce.setVal(&cond, 7);
        try ce.setVal(&n_cond, 8);
        try ce.setVal(&th_bits, 9);
        try ce.setVal(&hist, 10);
        try ce.launch(.{ 1, 1, 1 }, .{ 1, 1, 1 });
    }

    // ------------------------------------------------------------------------
    // Core Forward Pass (mirrors Basalt decode/mtp/forward.cpp with multi-stream overlaps)
    // ------------------------------------------------------------------------
    fn encodeRecordHidden(self: *const MtpDrafter, ce: MtpEnc, r_in: u64, t: usize, xq_addr: u64) qs.Error!void {
        try self.encodeNorm1024(ce, r_in, self.addrs.pre_fc_norm_hidden, self.wptr(self.wo.hn), HC_DIM, t);
        var c0: usize = 0;
        while (c0 < t * HC) : (c0 += 8) {
            const nc: usize = @min(@as(usize, 8), t * HC - c0);
            const hn_p = self.wptr(self.wo.hn) + c0 * N_EMBD * 4;
            const h2_p = self.wptr(self.wo.h2) + c0 * N_EMBD * 4;
            try self.encodeQuantQ81(ce, hn_p, xq_addr, @intCast(nc * N_EMBD));
            try self.encodeQ80Mmvq(ce, self.addrs.fc_hidden, xq_addr, h2_p, N_EMBD, N_EMBD, nc, false);
        }
    }

    fn encodeForward(
        self: *const MtpDrafter,
        ce: MtpEnc,
        g: ?*const qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
        t: usize,
        step_row0: usize,
        full: bool,
        reuse_row: bool,
        pre_hidden: bool,
        pre_next: bool,
        kv_defer_out: ?*DeferredLaneSpan,
        kv_defer_in: ?DeferredLaneSpan,
        next_hidden_out: ?*DeferredLaneSpan,
        tier: usize,
    ) !void {
        const t_i32: i32 = @intCast(t);
        const t_u32: u32 = @intCast(t);
        const rope: RopeArgs = .{};
        const page_table_addr = self.mtp_page_table_addr;

        const step_p = self.wptr(self.wo.step + step_row0 * 4 * 4);
        const pos_p = self.wptr(self.wo.pos + step_row0 * QSA_NH * 4);
        var pending_kv: ?DeferredLaneSpan = kv_defer_in;
        var q_xq_addr: u64 = self.wptr(self.wo.xq);

        if (reuse_row) {
            // Take accepted row `a` from catch-up R_, inj_, mixed_ into row 0.
            // Use `xq2` when catch-up K/V is still reading `xq` concurrently on Lane 1!
            q_xq_addr = if (pending_kv != null) self.wptr(self.wo.xq2) else self.wptr(self.wo.xq);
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
            try ce.setVal(&r_p, 0);
            try ce.setVal(&r_s, 1);
            try ce.setVal(&i_p, 2);
            try ce.setVal(&i_s, 3);
            try ce.setVal(&m_p, 4);
            try ce.setVal(&m_s, 5);
            try ce.setVal(&row_p, 6);
            try ce.launch(.{ blocks, 1, 1 }, .{ 256, 1, 1 });

            try self.encodeQuantQ81(ce, self.wptr(self.wo.mixed), q_xq_addr, N_EMBD);
        } else {
            // 1. Embedding branch (Lane 1 when overlapped with hidden branch; Lane 0 when `pre_hidden`).
            const emb_start: u32 = ce.cmdCount(g);
            const xqe_addr = if (!pre_hidden) self.wptr(self.wo.xq2) else self.wptr(self.wo.xq);
            {
                const emb_type: i32 = NATIVE_TYPE_Q8_0;
                const emb_base = try cuda.bufferDeviceAddress(self.exec.emb_buf);
                const emb_hot = try cuda.bufferDeviceAddress(self.exec.emb_hot_buf);
                const hot_rows: i64 = ce_mod.EMB_HOT_ROWS;
                const row_bytes: u64 = Q8_0_ROW_BYTES_2048;
                const tok_p = self.wptr(self.wo.tok);
                const n_embd_i64: i64 = N_EMBD;
                const emb_out = self.wptr(self.wo.emb);
                try ce.bind(self.kernels.embed_rows);
                try ce.setVal(&emb_type, 0);
                try ce.setVal(&emb_base, 1);
                try ce.setVal(&emb_hot, 2);
                try ce.setVal(&hot_rows, 3);
                try ce.setVal(&row_bytes, 4);
                try ce.setVal(&tok_p, 5);
                try ce.setVal(&n_embd_i64, 6);
                try ce.setVal(&emb_out, 7);
                try ce.launch(.{ t_u32, 1, 1 }, .{ 128, 1, 1 });
            }
            try self.encodeNorm1024(ce, self.wptr(self.wo.emb), self.addrs.pre_fc_norm_embedding, self.wptr(self.wo.en), N_EMBD, t);
            try self.encodeQuantQ81(ce, self.wptr(self.wo.en), xqe_addr, t_i32 * @as(i32, N_EMBD));
            try self.encodeQ80Mmvq(ce, self.addrs.fc_embedding, xqe_addr, self.wptr(self.wo.e2), N_EMBD, N_EMBD, t, false);
            const emb_end: u32 = ce.cmdCount(g);

            // 2. Hidden branch on Lane 0 (skipped when previous step precomputed `h2` beside its head!).
            if (!pre_hidden) {
                try self.encodeRecordHidden(ce, self.wptr(self.wo.Rin), t, self.wptr(self.wo.xq));
                try lanes.append(self.exec.gpa, .{
                    .fork_before_cmd = emb_start,
                    .start_cmd = emb_start,
                    .end_cmd = emb_end,
                    .join_before_cmd = ce.cmdCount(g),
                    .lane = 1,
                });
            }

            // 3. R = h2 + broadcast(e2)
            if (ce.raw_rec != null) {
                const h_p = self.wptr(self.wo.h2);
                const e_p = self.wptr(self.wo.e2);
                const r_p = self.wptr(self.wo.R);
                const n_i64: i64 = N_EMBD;
                const hc_i32: i32 = HC;
                try ce.bind(self.kernels.add_streams_broadcast);
                try ce.setVal(&h_p, 0);
                try ce.setVal(&e_p, 1);
                try ce.setVal(&r_p, 2);
                try ce.setVal(&n_i64, 3);
                try ce.setVal(&hc_i32, 4);
                try ce.launch(.{ (N_EMBD * HC + 255) / 256, t_u32, 1 }, .{ 256, 1, 1 });
            } else {
                try qwen4_cuda.dispatch.encodeAddStreamsBroadcast(
                    ce.enc,
                    self.work_buf.raw,
                    self.wo.total,
                    self.exec.kernels.kgdag.add_streams_broadcast,
                    self.wptr(self.wo.h2),
                    self.wptr(self.wo.e2),
                    self.wptr(self.wo.R),
                    N_EMBD,
                    HC,
                    t_u32,
                );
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

            // 5. K/V projections + fused K norm/RoPE/INT8 KV append.
            // Run on Lane 1 alongside Q (for chain steps or catch-up deferred into draft-0)!
            try self.encodeQuantQ81(ce, self.wptr(self.wo.mixed), self.wptr(self.wo.xq), t_i32 * @as(i32, N_EMBD));
            const kv_start: u32 = ce.cmdCount(g);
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
                try ce.setVal(&kp, 0);
                try ce.setVal(&t_i32, 1);
                try ce.setVal(&n_kv, 2);
                try ce.setVal(&pg, 3);
                try ce.setVal(&rope, 4);
                try ce.launch(.{ t_u32 * @as(u32, QSA_NKV), 1, 1 }, .{ 256, 1, 1 });
            }
            const kv_end: u32 = ce.cmdCount(g);
            if (!full) {
                if (kv_defer_out) |out| {
                    out.* = .{ .fork_before = kv_start, .start = kv_start, .end = kv_end };
                }
                return;
            }
            pending_kv = .{ .fork_before = kv_start, .start = kv_start, .end = kv_end };
        }

        if (!full) return;

        // 6. Query projection (Stream = true) + Q split/norm/RoPE on Lane 0 (parallel with K/V on Lane 1)
        try self.encodeQ80Mmvq(ce, self.addrs.q_proj, q_xq_addr, self.wptr(self.wo.qfull), N_EMBD, QSA_NH * 2 * QSA_HD, 1, true);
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
            try ce.setVal(&qp, 0);
            try ce.setVal(&one, 1);
            try ce.setVal(&n_head, 2);
            try ce.setVal(&idx_heads, 3);
            try ce.setVal(&rope, 4);
            try ce.launch(.{ QSA_NH, 1, 1 }, .{ 256, 1, 1 });
        }

        // Join K/V Lane 1 before dense attention reads the updated KV cache.
        if (pending_kv) |kv| {
            try lanes.append(self.exec.gpa, .{
                .fork_before_cmd = kv.fork_before,
                .start_cmd = kv.start,
                .end_cmd = kv.end,
                .join_before_cmd = ce.cmdCount(g),
                .lane = 1,
            });
        }

        // 7. Dense Draft Attention (`window_ids_kernel` when windowed + `draft_attn_chunk` + `draft_merge`)
        if (self.window > 0) {
            const win_i32: i32 = @intCast(self.window);
            const cap_i64: i64 = @intCast(self.cap);
            try ce.bind(self.kernels.window_ids);
            try ce.setVal(&step_p, 0);
            try ce.setVal(&win_i32, 1);
            try ce.setVal(&self.ident_base, 2);
            try ce.setVal(&cap_i64, 3);
            try ce.launch(.{ 8, 1, 1 }, .{ 256, 1, 1 });
        }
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
            try ce.setVal(&aa, 0);
            try ce.setShared(DRAFT_ATTN_SMEM);
            try ce.launch(.{ @intCast(self.n_draft_chunks), QSA_NKV, 1 }, .{ 256, 1, 1 });

            const merge_smem = (2 * self.n_draft_chunks + 8 + QSA_HD) * 4;
            try ce.bind(self.kernels.draft_merge);
            try ce.setVal(&aa, 0);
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

        // 10. Shared Q8_0 Expert on Lane 1 (overlapped with Router + Routed Q2_0 Experts on Lane 0)
        const sh_start: u32 = ce.cmdCount(g);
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
            try ce.setVal(&sh_gate, 0);
            try ce.setVal(&sh_up, 1);
            try ce.setVal(&xq_p, 2);
            try ce.setVal(&n_ff_i32, 3);
            try ce.launch(.{ (FF_SHARED + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            try self.encodeQ80Mmvq(ce, self.addrs.shexp_down, xq_p, shared_p, FF_SHARED, N_EMBD, 1, false);

            const n_in: i32 = N_EMBD;
            try ce.bind(self.kernels.bf16_mmvf);
            try ce.setVal(&mixed_p, 0);
            try ce.setVal(&self.addrs.shexp_gate_inp, 1);
            try ce.setVal(&sh_g, 2);
            try ce.setVal(&n_in, 3);
            try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });

            if (ce.raw_rec != null) {
                try ce.bind(self.kernels.sigmoid_scale);
                try ce.setVal(&shared_p, 0);
                try ce.setVal(&sh_g, 1);
                try ce.setVal(&n_in, 2);
                try ce.launch(.{ (N_EMBD + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            } else {
                try qwen4_cuda.dispatch.encodeSigmoidScaleRows(
                    ce.enc,
                    self.work_buf.raw,
                    self.wo.total,
                    self.exec.kernels.kgdag.sigmoid_scale_rows,
                    sh_g,
                    shared_p,
                    N_EMBD,
                    1,
                );
            }
        }
        const sh_end: u32 = ce.cmdCount(g);

        // 11. Router (bf16 MMVF + native_router top-8 normalized) on Lane 0
        {
            const x_p = self.wptr(self.wo.mixed);
            const y_p = self.wptr(self.wo.logits);
            const n_in: i32 = N_EMBD;
            try ce.bind(self.kernels.bf16_mmvf);
            try ce.setVal(&x_p, 0);
            try ce.setVal(&self.addrs.router, 1);
            try ce.setVal(&y_p, 2);
            try ce.setVal(&n_in, 3);
            try ce.launch(.{ N_EXPERT, 1, 1 }, .{ 256, 1, 1 });

            const ids_p = self.wptr(self.wo.ids);
            const w_p = self.wptr(self.wo.w);
            try ce.bind(self.kernels.route_top8);
            try ce.setVal(&y_p, 0);
            try ce.setVal(&ids_p, 1);
            try ce.setVal(&w_p, 2);
            try ce.launch(.{ 1, 1, 1 }, .{ 32, 8, 1 });
        }

        // 12. Routed Q2_0 Experts (256 resident blobs -> s2_2048 grouped) on Lane 0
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
            try ce.setVal(&ids_p, 0);
            try ce.setVal(&k_i32, 1);
            try ce.setVal(&k_i32, 2);
            try ce.setVal(&self.experts_base, 3);
            try ce.setVal(&blob_i64, 4);
            try ce.setVal(&grp_ptr, 5);
            try ce.setVal(&grp_start, 6);
            try ce.setVal(&grp_counts, 7);
            try ce.setVal(&hit_dst, 8);
            try ce.setVal(&hit_slot, 9);
            try ce.launch(.{ 1, 1, 1 }, .{ 128, 1, 1 });

            const mixed_p = self.wptr(self.wo.mixed);
            const hit_xq = self.wptr(self.wo.hit_xq);
            const hit_xs = self.wptr(self.wo.hit_xs);
            const nb_in: i64 = N_EMBD / 32;
            try ce.bind(self.kernels.quantize_q8_0_scaled);
            try ce.setVal(&mixed_p, 0);
            try ce.setVal(&hit_xq, 1);
            try ce.setVal(&hit_xs, 2);
            try ce.setVal(&nb_in, 3);
            try ce.launch(.{ @intCast((@as(usize, @intCast(nb_in)) * 32 + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

            const hit_gu = self.wptr(self.wo.hit_gu);
            try ce.bind(self.kernels.s2_gu_grouped);
            try ce.setVal(&grp_ptr, 0);
            try ce.setVal(&grp_start, 1);
            try ce.setVal(&grp_counts, 2);
            try ce.setVal(&hit_slot, 3);
            try ce.setVal(&hit_xq, 4);
            try ce.setVal(&hit_xs, 5);
            try ce.setVal(&hit_gu, 6);
            try ce.setVal(&k_i32, 7);
            try ce.launch(.{ (2 * FF_EXP) / 32, K_USED, 1 }, .{ 256, 1, 1 });

            const n_pairs: i64 = K_USED * FF_EXP;
            try ce.bind(self.kernels.s2_swiglu);
            try ce.setVal(&hit_gu, 0);
            try ce.setVal(&n_pairs, 1);
            try ce.launch(.{ (K_USED * FF_EXP + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            const hit_h_q8 = self.wptr(self.wo.hit_h_q8);
            const hit_h_scales = self.wptr(self.wo.hit_h_scales);
            const nb_h: i64 = (K_USED * FF_EXP) / 32;
            try ce.bind(self.kernels.quantize_q8_0_scaled);
            try ce.setVal(&hit_gu, 0);
            try ce.setVal(&hit_h_q8, 1);
            try ce.setVal(&hit_h_scales, 2);
            try ce.setVal(&nb_h, 3);
            try ce.launch(.{ @intCast((@as(usize, @intCast(nb_h)) * 32 + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

            const parts_p = self.wptr(self.wo.parts);
            try ce.bind(self.kernels.s2_down_grouped);
            try ce.setVal(&grp_ptr, 0);
            try ce.setVal(&grp_start, 1);
            try ce.setVal(&grp_counts, 2);
            try ce.setVal(&hit_dst, 3);
            try ce.setVal(&hit_h_q8, 4);
            try ce.setVal(&hit_h_scales, 5);
            try ce.setVal(&parts_p, 6);
            try ce.launch(.{ N_EMBD / 64, K_USED, 1 }, .{ 256, 1, 1 });
        }

        // Join Shared Expert Lane 1 immediately before MoE combine.
        try lanes.append(self.exec.gpa, .{
            .fork_before_cmd = sh_start,
            .start_cmd = sh_start,
            .end_cmd = sh_end,
            .join_before_cmd = ce.cmdCount(g),
            .lane = 1,
        });

        // 13. MoE Combine + Residual Write (`post`)
        {
            const parts_p = self.wptr(self.wo.parts);
            const w_p = self.wptr(self.wo.w);
            const shared_p = self.wptr(self.wo.shared);
            const y_p = self.wptr(self.wo.y);
            if (ce.raw_rec != null) {
                const n_i64: i64 = N_EMBD;
                const k_i32: i32 = K_USED;
                try ce.bind(self.kernels.moe_combine);
                try ce.setVal(&parts_p, 0);
                try ce.setVal(&w_p, 1);
                try ce.setVal(&shared_p, 2);
                try ce.setVal(&y_p, 3);
                try ce.setVal(&n_i64, 4);
                try ce.setVal(&k_i32, 5);
                try ce.launch(.{ (N_EMBD + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            } else {
                try qwen4_cuda.dispatch.encodeMoeCombine(
                    ce.enc,
                    self.work_buf.raw,
                    self.wo.total,
                    self.exec.kernels.kgdag.moe_combine,
                    parts_p,
                    w_p,
                    shared_p,
                    y_p,
                    N_EMBD,
                    K_USED,
                    1,
                );
            }

            try self.encodeGrPost(ce, self.wptr(self.wo.R), y_p, self.wptr(self.wo.inj2), self.wptr(self.wo.R));
        }

        // Precompute next chain step's `h2` on Lane 1 concurrently with final mixer + LM head + sampler!
        if (pre_next) {
            const nh_start: u32 = ce.cmdCount(g);
            try self.encodeRecordHidden(ce, self.wptr(self.wo.R), 1, self.wptr(self.wo.xq2));
            const nh_end: u32 = ce.cmdCount(g);
            if (next_hidden_out) |out| {
                out.* = .{ .fork_before = nh_start, .start = nh_start, .end = nh_end };
            }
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
            try ce.setVal(&sample_p, 0);
            try ce.setVal(&wx_p, 1);
            try ce.setVal(&ws_p, 2);
            try ce.setVal(&n_in, 3);
            try ce.setVal(&one, 4);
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
            try ce.setVal(&self.exec.head_addrs.head_codes, 0);
            try ce.setVal(&self.exec.head_addrs.head_scales, 1);
            try ce.setVal(&wx_p, 2);
            try ce.setVal(&ws_p, 3);
            try ce.setVal(&logits_p, 4);
            try ce.setVal(&nv_i32, 5);
            try ce.setVal(&nv_i32, 6);
            try ce.setVal(&ids_ptr, 7);
            try ce.setVal(&per_block_i32, 8);
            try ce.setVal(&null_p, 9);
            try ce.setVal(&null_p, 10);
            try ce.launch(.{ @intCast(grid), 1, 1 }, .{ 256, 1, 1 });

            if (sub and self.n_xcap > 0) {
                const ctx_logits = logits_p + self.xbase * 4;
                const ctx_map = self.dvocab_base + self.xbase * 4;
                if (ce.raw_rec != null) {
                    const cnt_i32: i32 = @intCast(self.n_xcap);
                    try ce.bind(self.kernels.mask_unmapped);
                    try ce.setVal(&ctx_logits, 0);
                    try ce.setVal(&ctx_map, 1);
                    try ce.setVal(&cnt_i32, 2);
                    try ce.launch(.{ @intCast((self.n_xcap + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
                } else {
                    try qwen4_cuda.dispatch.encodeMaskUnmapped(
                        ce.enc,
                        self.work_buf.raw,
                        self.wo.total,
                        self.exec.kernels.kgdag.mask_unmapped,
                        ctx_map,
                        ctx_logits,
                        @intCast(self.n_xcap),
                    );
                }
            }

            const out_ids = self.wptr(self.wo.out_ids);
            const probs = self.wptr(self.wo.probs);
            try ce.bind(self.kernels.sampler_top_prob_cluster);
            try ce.setVal(&logits_p, 0);
            try ce.setVal(&nv_i32, 1);
            try ce.setVal(&ids_ptr, 2);
            try ce.setVal(&out_ids, 3);
            try ce.setVal(&probs, 4);
            try ce.launch(.{ 8, 1, 1 }, .{ 1024, 1, 1 });
        }
    }

    // ------------------------------------------------------------------------
    // Kernel Launch Helpers
    // ------------------------------------------------------------------------
    fn encodeNorm1024(self: *const MtpDrafter, ce: MtpEnc, x: u64, gamma: u64, out: u64, n_cols: usize, n_rows: usize) qs.Error!void {
        const cols_i32: i32 = @intCast(n_cols);
        const eps: f32 = RMS_EPS;
        try ce.bind(self.kernels.norm_1024);
        try ce.setVal(&x, 0);
        try ce.setVal(&gamma, 1);
        try ce.setVal(&out, 2);
        try ce.setVal(&cols_i32, 3);
        try ce.setVal(&eps, 4);
        try ce.launch(.{ @intCast(n_rows), 1, 1 }, .{ 1024, 1, 1 });
    }

    fn encodeGrPost(self: *const MtpDrafter, ce: MtpEnc, r_in: u64, bo: u64, inj: u64, r_out: u64) qs.Error!void {
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
        if (ce.raw_rec != null) {
            const n_i32: i32 = N_EMBD;
            const hc_i32: i32 = HC;
            try ce.bind(self.kernels.gr_post);
            try ce.setVal(&r_in, 0);
            try ce.setVal(&bo, 1);
            try ce.setVal(&inj, 2);
            try ce.setVal(&r_out, 3);
            try ce.setVal(&n_i32, 4);
            try ce.setVal(&hc_i32, 5);
            try ce.setVal(&inv_hc, 6);
            try ce.launch(.{ (N_EMBD * HC + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        } else {
            try qwen4_cuda.dispatch.encodeGrPost(
                ce.enc,
                self.work_buf.raw,
                self.wo.total,
                self.exec.kernels.kgdag.gr_post,
                inj,
                r_in,
                bo,
                r_out,
                inv_hc,
                N_EMBD,
                HC,
            );
        }
    }

    fn encodeQuantQ81(self: *const MtpDrafter, ce: MtpEnc, x_p: u64, y_p: u64, n_total: i32) qs.Error!void {
        try ce.bind(self.kernels.quantize_q8_1);
        try ce.setVal(&x_p, 0);
        try ce.setVal(&y_p, 1);
        try ce.setVal(&n_total, 2);
        try ce.launch(.{ @intCast(@divTrunc(n_total + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeQ80Mmvq(
        self: *const MtpDrafter,
        ce: MtpEnc,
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
            try ce.setVal(&w_p, 0);
            try ce.setVal(&x_p, 1);
            try ce.setVal(&y_p, 2);
            try ce.setVal(&n_in_i32, 3);
            try ce.setVal(&n_out_i32, 4);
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
            try ce.setVal(&w_p, 0);
            try ce.setVal(&x_p, 1);
            try ce.setVal(&y_p, 2);
            try ce.setVal(&n_in_i32, 3);
            try ce.setVal(&n_out_i32, 4);
            try ce.launch(.{ @intCast(n_out), 1, 1 }, .{ 32, 4, 1 });
        } else {
            const ncols_i32: i32 = @intCast(ncols);
            try ce.bind(self.kernels.q80_mma);
            try ce.setVal(&w_p, 0);
            try ce.setVal(&x_p, 1);
            try ce.setVal(&y_p, 2);
            try ce.setVal(&n_in_i32, 3);
            try ce.setVal(&n_out_i32, 4);
            try ce.setVal(&ncols_i32, 5);
            try ce.launch(.{ @intCast((n_out + 15) / 16), 1, 1 }, .{ 256, 1, 1 });
        }
    }

    fn encodeHcReadNone(
        self: *const MtpDrafter,
        ce: MtpEnc,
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
            const codes_p = self.wptr(self.wo.hc_codes);
            const controls_p = self.wptr(self.wo.hc_controls);
            try ce.bind(self.kernels.hc_enc_inj);
            try ce.setVal(&inputs, 0);
            try ce.setVal(&inject_w, 1);
            try ce.setVal(&codes_p, 2);
            try ce.setVal(&controls_p, 3);
            try ce.setVal(&norm_p, 4);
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
            try ce.setVal(&maps, 0);
            try ce.setVal(&partials_p, 1);
            try ce.setVal(&t_i32, 2);
            try ce.setShared(16448);
            try ce.launch(.{ 256, 1, 1 }, .{ 64, 1, 1 });

            const ctrl_elems: usize = t * 16 * 5;
            const uscales_p = controls_p + ctrl_elems * 4;
            try ce.bind(self.kernels.hc_finish_inj);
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

test "cuda_mtp (#456): MtpDrafter.initWithWindow (B=2 + draft_vocab) host-alloc and driver-call failure sweeps leave zero leaks" {
    const gpa = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var fixture = try ce_mod.TestCubinFixture.init(gpa, &tmp);
    defer fixture.deinit(gpa);

    // Sparse file large enough for `N_EXPERT * Q2_BLOB_BYTES` (~116 MiB) + small draft_vocab at offset 0.
    const dvocab_ids = [_]i32{ 10, 20, 30, 5, 15 };
    const file_len: i64 = @intCast(4096 + N_EXPERT * Q2_BLOB_BYTES);
    {
        var cf = try tmp.dir.createFile(io, "mtp.basalt", .{ .truncate = true });
        defer cf.close(io);
        try cf.writeStreamingAll(io, std.mem.sliceAsBytes(&dvocab_ids));
        try std.testing.expectEqual(@as(c_int, 0), std.c.ftruncate(cf.handle, file_len));
    }
    const model_path = try std.fs.path.join(gpa, &.{ fixture.dir_path, "mtp.basalt" });
    defer gpa.free(model_path);
    const pack_fs = @import("shared/pack_fs.zig");
    var op_f = try pack_fs.openOperatorFile(gpa, model_path);
    defer op_f.close();
    const fd = op_f.fd();

    ce_mod.Kernels.CubinCache.test_override_manifest = fixture.manifest_text;
    defer ce_mod.Kernels.CubinCache.test_override_manifest = null;

    cuda.test_driver.install();
    defer cuda.test_driver.uninstall();
    cuda.test_driver.setDeviceProps(12, 0, 170, 64 << 30, 64 << 30);

    const facts = try ce_mod.initTestCudaFacts(gpa);
    defer qs.device_facts.deinitForTest(facts);
    var dev = try qs.Device.initForTest(&cuda.vtable, facts);
    defer {
        dev.deinit();
        cuda.test_driver.expectAllFreed() catch unreachable;
    }
    var stream = try dev.createStream();
    defer stream.deinit();
    const hc = try qs.HoldContext.createForQueue(
        stream.raw,
        stream.vt.residencyAdd,
        stream.vt.residencyRemove,
        stream.vt.residencyCommit,
        try dev.ledger(),
    );
    defer hc.destroy();
    var hc_fp8_buf = try qs.Buffer.allocDomainWithHoldContext(dev, 4096, .device_local, hc);
    defer hc_fp8_buf.deinit();

    const r_dense: basalt_pack.Range = .{ .offset = 0, .bytes = 4096 };
    const r_exp: basalt_pack.Range = .{ .offset = 4096, .bytes = N_EXPERT * Q2_BLOB_BYTES };
    const r_dv: basalt_pack.Range = .{ .offset = 0, .bytes = @sizeOf(@TypeOf(dvocab_ids)) };
    const st: basalt_pack.ValidatedScaledTensor = .{ .data = r_dense, .scales = r_dense };
    const hc_blk: basalt_pack.ValidatedHcBlock = .{ .norm = r_dense, .down = st, .up = st, .inject = r_dense };

    var exec: ce_mod.CudaExecutor = undefined;
    exec.gpa = gpa;
    exec.dev = dev;
    exec.stream = stream;
    exec.hc = hc;
    exec.hc_fp8_buf = hc_fp8_buf;
    exec.model_fd = fd;
    exec.cubin_dir_owned = fixture.dir_path;
    exec.max_cells = 128;
    exec.max_slots = 2;
    exec.prefill_chunk_max = 64;
    exec.pack.sec_hc_fp8 = r_dense;
    exec.pack.mtp = .{
        .dense = r_dense,
        .experts = r_exp,
        .draft_vocab = r_dv,
        .fc_embedding = r_dense,
        .fc_hidden = r_dense,
        .pre_fc_norm_embedding = r_dense,
        .pre_fc_norm_hidden = r_dense,
        .attn_hc = hc_blk,
        .mlp_hc = hc_blk,
        .mixer_hc = .{ .norm = r_dense, .down = st, .up = st },
        .q_proj = r_dense,
        .k_proj = r_dense,
        .v_proj = r_dense,
        .o_proj = r_dense,
        .q_norm = r_dense,
        .k_norm = r_dense,
        .router = r_dense,
        .shexp_gate = r_dense,
        .shexp_up = r_dense,
        .shexp_down = r_dense,
        .shexp_gate_inp = r_dense,
    };

    // 1. Host allocation failure sweep (exercises MtpKernels, page table, ident, draft_vocab tiers 1 & 2).
    var alloc_fail: usize = 0;
    while (true) : (alloc_fail += 1) {
        const before = cuda.test_driver.liveCounts();
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = alloc_fail });
        exec.gpa = fa.allocator();
        if (MtpDrafter.initWithWindow(&exec, 64)) |mtp| {
            var mut_mtp = mtp;
            mut_mtp.deinit();
            try std.testing.expectEqual(before, cuda.test_driver.liveCounts());
            try std.testing.expect(alloc_fail > 15);
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            try std.testing.expectEqual(before, cuda.test_driver.liveCounts());
        }
        if (alloc_fail > 2000) return error.TestUnexpectedResult;
    }

    // 2. CUDA driver-call failure sweep (exercises MtpKernels, staging, uploads, kv ring, B=2 stores, dvocab, event).
    exec.gpa = gpa;
    var drv_fail: u32 = 0;
    while (true) : (drv_fail += 1) {
        const before = cuda.test_driver.liveCounts();
        cuda.test_driver.setFailAtCall(drv_fail);
        if (MtpDrafter.initWithWindow(&exec, 64)) |mtp| {
            var mut_mtp = mtp;
            cuda.test_driver.setFailAtCall(null);
            mut_mtp.deinit();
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
