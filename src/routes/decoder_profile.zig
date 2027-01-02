// SPDX-License-Identifier: Apache-2.0
//! Canonical block-capability profile (`DecoderProfile` / `BlockPlan`) for Qwen4 execution routes.
//!
//! Replaces scattered `active_route == .hint8 / .oq4e` checks across `forward_dataflow.zig`
//! with a single declarative per-pack capability descriptor covering HC, PLE, GDN, Full-Attn/QSA,
//! MoE, LM-Head, activation epilogue, and GDN gate dtype.
//!
//! Unified TurboNAX cores (`hc_unified`, `gdn_unified`, `qsa_unified`, `moe_unified`) swap
//! compile-time hooks cleanly inside each block without duplicating trunk control flow.

const std = @import("std");
const config = @import("../config.zig");
const route = @import("../route.zig");
const model_weights = @import("../shared/model_weights.zig");
const step_kernels = @import("../shared/step_kernels.zig");

/// Concrete model pack family resolved from `(active_route, config, weights)`.
pub const PackKind = enum {
    /// Hadamard-rotated INT8 trunk + INT8 B256 routed experts.
    hint8,
    /// Hadamard-rotated INT8 trunk + HINT4L-G16 4-bit routed experts.
    hint4l,
    /// Hadamard-rotated INT8/HINT4 trunk + HINT2v2 G8 4s x 8d (2.75 bpw, b256-plane) routed experts.
    hint2v2_s4d8,
    /// Hadamard-rotated INT8 trunk + HINT3v2 s16d16 (3.625 bpw, b256-plane) routed experts.
    hint3v2_s16d16,
    /// Hadamard-rotated INT8 trunk + HINT4v2 s16d16 (4.625 bpw, u8 mscales) routed experts.
    hint4v2_s16d16,
    /// Hadamard-rotated INT8 trunk + HINT5v2 s16d16 (5.625 bpw, b256-plane) routed experts.
    hint5v2_s16d16,
    /// Hadamard-rotated INT8 trunk + HINT6v2 s16d16 (6.625 bpw, b256-plane) routed experts.
    hint6v2_s16d16,
    /// MLX affine BF16/Q8-G64/Q4-G64/Q6-G64 non-INT8 pack.
    oq4e,
    /// AMD RDNA GGUF pack (`routes/rdna`).
    rdna_gguf,

    pub fn name(self: PackKind) []const u8 {
        return switch (self) {
            .hint8 => "hint8",
            .hint4l => "hint4l",
            .hint2v2_s4d8 => "hint2v2_s4d8",
            .hint3v2_s16d16 => "hint3v2_s16d16",
            .hint4v2_s16d16 => "hint4v2_s16d16",
            .hint5v2_s16d16 => "hint5v2_s16d16",
            .hint6v2_s16d16 => "hint6v2_s16d16",
            .oq4e => "oq4e",
            .rdna_gguf => "rdna_gguf",
        };
    }

    pub fn isHintFamily(self: PackKind) bool {
        return switch (self) {
            .hint8, .hint4l, .hint2v2_s4d8, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => true,
            .oq4e, .rdna_gguf => false,
        };
    }
};

/// Hyper-Connection (HC) block dispatch capability.
pub const HcKind = enum {
    /// HINT8/HINT4L NAX fused HC (`turbonax_hc.hc_unified` `.hint8` + FWHT-256).
    hint8_nax,
    /// oQ4e affine Q8-G64 fused HC (`turbonax_hc.hc_unified` `.q8g64` + prefill norm/upmix).
    oq4e_affine_q8,
    /// Generic BF16/fallback HC read+write.
    generic,
};

/// Per-Layer Embedding (PLE) block dispatch capability.
pub const PleKind = enum {
    /// HINT8/HINT4L joined-KV + `encodePleGateNormConvAddV2` / `encodePleGateNormJoined`.
    hint8_joined,
    /// oQ4e row-exact Q8-G64 PLE key/value projection + generic/conv path.
    oq4e_affine_q8,
    /// Generic BF16 PLE fallback.
    generic,
};

/// Gated DeltaNet (GDN) linear-attention block dispatch capability.
pub const GdnKind = enum {
    /// HINT8/HINT4L BF16-state GDN (`turbonax_gdn.gdn_unified`, WY prefill, small-M prefill).
    hint8_bf16_state,
    /// oQ4e F32-state GDN (`encodeOq4eDecodeStep` 1..16, WY prefill, generic fallback).
    oq4e_f32_state,
    /// Generic GDN fallback.
    generic,
};

/// Full-Attention / QSA block dispatch capability.
pub const QsaKind = enum {
    /// HINT8/HINT4L joined QKVI + `turbonax_qsa.qsa_unified` / `encodeAttnPrefillQkvPrepQuant`.
    hint8_joined_qkvi,
    /// oQ4e Group4 Q8-G64 + `encodeOq4ePrepQk` + `turbonax_qsa.qsa_unified` dense/sparse SDPA.
    oq4e_group4_q8,
    /// Generic attention fallback.
    generic,
};

/// MoE router + routed-expert block dispatch capability.
pub const MoeKind = enum {
    /// HINT4L-G16 routed experts (Form 2 `turbonax_nax_int8.moe_unified` 1..16, `hybrid` 17..511, `coop_b256`).
    hint4l_g16,
    /// HINT2v2 G8 4s x 8d routed experts (`halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs`, b256-plane).
    hint2v2_s4d8,
    /// HINT3v2 s16d16 routed experts (`halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs`, b256-plane).
    hint3v2_s16d16,
    /// HINT4v2 s16d16 routed experts (`halfbits-s384-o192-ns16-nd16-b13-d18-abs`, u8 mscales).
    hint4v2_s16d16,
    /// HINT5v2 s16d16 routed experts (`halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs`, b256-plane).
    hint5v2_s16d16,
    /// HINT6v2 s16d16 routed experts (`halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs`, b256-plane).
    hint6v2_s16d16,
    /// HINT8-B256 routed experts (Form 2 `moe_unified` 1..4, `hint8_small_m` 5..16, `coop_b256`).
    hint8_i8,
    /// oQ4e MLX affine Q4-G64 routed experts (Form 1 `moe_unified` 1..16, `moe_prefill_dispatch` compact > 16).
    oq4e_q4_g64,
    /// Generic BF16/fallback MoE.
    generic,
};

/// Final LM-Head projection capability.
pub const LmHeadKind = enum {
    /// HINT8 INT8 LM-head (direct-F32 rounded on M>=2, Q2-G64 greedy/top-k for drafters).
    hint8_i8,
    /// oQ4e affine Q6-G64 LM-head (`encodeOq4eLmHeadDecode`, Q2-G64 greedy for drafters).
    oq4e_q6_g64,
    /// Generic linear LM-head.
    generic,
};

/// Activation epilogue transform applied between attention/norm outputs and downstream GEMMs.
pub const ActEpilogue = enum {
    /// Plain BF16 activations (oQ4e / BF16 packs).
    bf16_identity,
    /// FWHT-256 rotated BF16 activations (HINT8/HINT4L decode / small-M W8A16/W4A16).
    fwht256_rot,
    /// FWHT-256 rotated + block-256 INT8 quantized activations (HINT8/HINT4L prefill).
    fwht256_quant_i8,
};

/// GDN recurrent state / gate precision regime.
pub const GdnGateDtype = enum {
    bf16,
    f32,
};

pub const PrecisionError = error{
    UnsupportedPrecisionCombination,
};

pub const PrecisionOptions = struct {
    prefill_precision: route.PrefillPrecision = .auto,
    kv_cache: route.KvCachePrecision = .auto,
    decode_precision: route.DecodePrecision = .auto,
};

/// Canonical per-pack block capability profile resolved once per forward step / model open.
pub const DecoderProfile = struct {
    active_route: route.ActiveRoute,
    pack: PackKind,
    hc_kind: HcKind,
    ple_kind: PleKind,
    gdn_kind: GdnKind,
    qsa_kind: QsaKind,
    moe_kind: MoeKind,
    lm_head_kind: LmHeadKind,
    /// Default activation epilogue for small-M decode (`M <= step_kernels.DENSE_GEMV_MAX_ROWS`).
    decode_act_epilogue: ActEpilogue,
    /// Default activation epilogue for prefill (`M > step_kernels.DENSE_GEMV_MAX_ROWS`).
    prefill_act_epilogue: ActEpilogue,
    gdn_gate_dtype: GdnGateDtype,

    /// Resolves a `DecoderProfile` purely from `(active_route, cfg)` without requiring loaded weights.
    pub fn resolveFromConfig(active_route: route.ActiveRoute, cfg: config.Config) DecoderProfile {
        return switch (active_route) {
            .hint8 => blk: {
                const pk: PackKind = switch (cfg.hint8.expert_format) {
                    .hint2v2_s4d8 => .hint2v2_s4d8,
                    .hint3v2_s16d16 => .hint3v2_s16d16,
                    .hint4v2_s16d16 => .hint4v2_s16d16,
                    .hint5v2_s16d16 => .hint5v2_s16d16,
                    .hint6v2_s16d16 => .hint6v2_s16d16,
                    .hint4l_g16 => .hint4l,
                    .hint8 => .hint8,
                    .unspecified => if (cfg.hint8.is_hint4l_experts) .hint4l else .hint8,
                };
                const mk: MoeKind = switch (pk) {
                    .hint2v2_s4d8 => .hint2v2_s4d8,
                    .hint3v2_s16d16 => .hint3v2_s16d16,
                    .hint4v2_s16d16 => .hint4v2_s16d16,
                    .hint5v2_s16d16 => .hint5v2_s16d16,
                    .hint6v2_s16d16 => .hint6v2_s16d16,
                    .hint4l => .hint4l_g16,
                    else => .hint8_i8,
                };
                break :blk .{
                    .active_route = .hint8,
                    .pack = pk,
                    .hc_kind = .hint8_nax,
                    .ple_kind = .hint8_joined,
                    .gdn_kind = .hint8_bf16_state,
                    .qsa_kind = .hint8_joined_qkvi,
                    .moe_kind = mk,
                    .lm_head_kind = .hint8_i8,
                    .decode_act_epilogue = .fwht256_rot,
                    .prefill_act_epilogue = .fwht256_quant_i8,
                    .gdn_gate_dtype = if (route.ActiveRoute.hint8.settings().gdn_state_f32) .f32 else .bf16,
                };
            },
            .oq4e => .{
                .active_route = .oq4e,
                .pack = .oq4e,
                .hc_kind = .oq4e_affine_q8,
                .ple_kind = .oq4e_affine_q8,
                .gdn_kind = .oq4e_f32_state,
                .qsa_kind = .oq4e_group4_q8,
                .moe_kind = .oq4e_q4_g64,
                .lm_head_kind = .oq4e_q6_g64,
                .decode_act_epilogue = .bf16_identity,
                .prefill_act_epilogue = .bf16_identity,
                .gdn_gate_dtype = if (route.ActiveRoute.oq4e.settings().gdn_state_f32) .f32 else .bf16,
            },
            .rdna_gguf, .rdna_hint => .{
                .active_route = active_route,
                .pack = .rdna_gguf,
                .hc_kind = .generic,
                .ple_kind = .generic,
                .gdn_kind = .generic,
                .qsa_kind = .generic,
                .moe_kind = .generic,
                .lm_head_kind = .generic,
                .decode_act_epilogue = .bf16_identity,
                .prefill_act_epilogue = .bf16_identity,
                .gdn_gate_dtype = .f32,
            },
        };
    }

    /// Resolves a `DecoderProfile` from `(active_route, cfg, weights)`, inspecting loaded layer 0
    /// expert layout and `lm_head` layout so synthetic or mixed-layout test fixtures match 1:1.
    pub fn resolve(
        active_route: route.ActiveRoute,
        cfg: config.Config,
        weights: *const model_weights.LoadedQwen4Weights,
    ) DecoderProfile {
        var prof = resolveFromConfig(active_route, cfg);
        if (active_route == .hint8 and weights.layers.len > 0) {
            switch (weights.layers[0].moe.experts) {
                .hint4l => {
                    prof.pack = .hint4l;
                    prof.moe_kind = .hint4l_g16;
                },
                .hint_v2 => |e| switch (e.format) {
                    .hint2v2_s4d8 => {
                        prof.pack = .hint2v2_s4d8;
                        prof.moe_kind = .hint2v2_s4d8;
                    },
                    .hint3v2_s16d16 => {
                        prof.pack = .hint3v2_s16d16;
                        prof.moe_kind = .hint3v2_s16d16;
                    },
                    .hint5v2_s16d16 => {
                        prof.pack = .hint5v2_s16d16;
                        prof.moe_kind = .hint5v2_s16d16;
                    },
                    .hint6v2_s16d16 => {
                        prof.pack = .hint6v2_s16d16;
                        prof.moe_kind = .hint6v2_s16d16;
                    },
                    else => {
                        prof.pack = .hint4v2_s16d16;
                        prof.moe_kind = .hint4v2_s16d16;
                    },
                },
                .hint8 => {
                    prof.pack = .hint8;
                    prof.moe_kind = .hint8_i8;
                },
                else => {},
            }
        } else if (active_route == .oq4e) {
            if (weights.layers.len > 0) {
                switch (weights.layers[0].moe.experts) {
                    .q4_g64 => prof.moe_kind = .oq4e_q4_g64,
                    .bf16 => prof.moe_kind = .generic,
                    else => {},
                }
            }
            if (!model_weights.isAffineQ6G64(weights.lm_head)) {
                prof.lm_head_kind = .generic;
            }
        }
        return prof;
    }

    pub fn usesHint8Nax(self: DecoderProfile) bool {
        return self.active_route == .hint8;
    }

    pub fn usesOq4eAffine(self: DecoderProfile) bool {
        return self.active_route == .oq4e;
    }

    pub fn recordsSigtabTelemetry(self: DecoderProfile) bool {
        return self.active_route == .oq4e;
    }

    pub fn allowsBranchingTreeVerify(self: DecoderProfile) bool {
        return self.active_route == .hint8;
    }

    pub fn stepKernelPack(self: DecoderProfile) ?step_kernels.Pack {
        return switch (self.pack) {
            .hint8 => .hint8,
            .hint4l => .hint4l,
            .hint2v2_s4d8 => .hint2v2_s4d8,
            .hint3v2_s16d16 => .hint3v2_s16d16,
            .hint4v2_s16d16 => .hint4v2_s16d16,
            .hint5v2_s16d16 => .hint5v2_s16d16,
            .hint6v2_s16d16 => .hint6v2_s16d16,
            .oq4e => .oq4e,
            .rdna_gguf => null,
        };
    }

    pub fn actEpilogueForRows(self: DecoderProfile, m_rows: u32) ActEpilogue {
        if (m_rows <= step_kernels.DENSE_GEMV_MAX_ROWS) {
            return self.decode_act_epilogue;
        }
        return self.prefill_act_epilogue;
    }

    pub fn blockPlanForStep(
        self: DecoderProfile,
        m_rows: u32,
        is_readonly_verify: bool,
        is_branching_tree: bool,
        check_kernels: ?step_kernels.Kernels,
    ) BlockPlan {
        return .{
            .profile = self,
            .m_rows = m_rows,
            .act_epilogue = self.actEpilogueForRows(m_rows),
            .is_readonly_verify = is_readonly_verify,
            .is_branching_tree = is_branching_tree,
            .check_kernels = check_kernels,
        };
    }

    /// Single-owner helper shared by `engine.zig` and `vtable.zig`: resolves `DecoderProfile`
    /// from `(active_route, cfg)` and validates explicit precision options fail-closed, copying
    /// any refusal diagnostic into `diag_buf`.
    pub fn resolveAndValidatePrecision(
        active_route: route.ActiveRoute,
        cfg: config.Config,
        opts: route.EngineOptions,
        diag_buf: ?[]u8,
    ) PrecisionError!DecoderProfile {
        const prof = resolveFromConfig(active_route, cfg);
        _ = try prof.validatePrecisionOptions(.{
            .prefill_precision = opts.prefill_precision,
            .kv_cache = opts.kv_cache,
            .decode_precision = opts.decode_precision,
        }, diag_buf);
        return prof;
    }

    /// Validates explicit orthogonal precision flags (`prefill_precision`, `kv_cache`,
    /// `decode_precision`) against this pack's wired kernels.
    ///
    /// - `.auto` ALWAYS succeeds (preserves 100% canonical per-pack defaults).
    /// - Any explicit non-`auto` option that has no wired kernel on this pack fails closed
    ///   with `error.UnsupportedPrecisionCombination` and populates `diag_out` (never falls back!).
    pub fn validatePrecisionOptions(
        self: DecoderProfile,
        opts: PrecisionOptions,
        diag_buf: ?[]u8,
    ) PrecisionError![]const u8 {
        const fail = struct {
            fn f(buf: ?[]u8, comptime fmt: []const u8, args: anytype) PrecisionError![]const u8 {
                if (buf) |b| {
                    _ = std.fmt.bufPrint(b, fmt, args) catch {};
                }
                return error.UnsupportedPrecisionCombination;
            }
        }.f;

        const target_name = if (self.active_route == .rdna_hint) self.active_route.name() else self.pack.name();

        const route_kv = self.active_route.settings().kv_cache;
        if (opts.kv_cache != .auto and opts.kv_cache != route_kv) {
            return fail(
                diag_buf,
                "qwen4: kv_cache={s} is not wired yet for pack '{s}' (route '{s}' uses kv_cache={s}; use kv_cache=auto or {s})",
                .{ opts.kv_cache.name(), target_name, self.active_route.name(), route_kv.name(), route_kv.name() },
            );
        }

        switch (opts.prefill_precision) {
            .auto => {},
            .int8 => if (!self.pack.isHintFamily()) {
                const rec = if (self.pack == .rdna_gguf) "auto" else "auto or bf16";
                return fail(
                    diag_buf,
                    "qwen4: prefill_precision=int8 is not wired for pack '{s}' (supported on hint8/hint4l/hint4v2; use prefill_precision={s})",
                    .{ target_name, rec },
                );
            },
            .bf16 => if (self.pack != .oq4e) {
                const detail = if (self.pack == .rdna_gguf)
                    "use prefill_precision=auto"
                else
                    "HINT8/HINT4L/HINT4v2 prefill uses FWHT-256 W8A8; use prefill_precision=auto or int8";
                return fail(
                    diag_buf,
                    "qwen4: prefill_precision=bf16 is not wired for pack '{s}' ({s})",
                    .{ target_name, detail },
                );
            },
        }

        switch (opts.decode_precision) {
            .auto => {},
            .int8 => if (!self.pack.isHintFamily()) {
                const rec = if (self.pack == .rdna_gguf) "auto" else "auto or bf16";
                return fail(
                    diag_buf,
                    "qwen4: decode_precision=int8 is not wired for pack '{s}' (supported on hint8/hint4l/hint4v2; use decode_precision={s})",
                    .{ target_name, rec },
                );
            },
            .bf16 => if (self.pack != .oq4e) {
                const detail = if (self.pack == .rdna_gguf)
                    "use decode_precision=auto"
                else
                    "HINT8/HINT4L/HINT4v2 decode uses FWHT-256 NAX; use decode_precision=auto or int8";
                return fail(
                    diag_buf,
                    "qwen4: decode_precision=bf16 is not wired for pack '{s}' ({s})",
                    .{ target_name, detail },
                );
            },
            .q4_0 => if (self.active_route != .rdna_gguf) {
                return fail(
                    diag_buf,
                    "qwen4: decode_precision=q4_0 is only supported for rdna_gguf (not '{s}')",
                    .{target_name},
                );
            },
        }

        return "";
    }
};

/// Per-step resolved block execution plan combining `DecoderProfile` with step row count & verify mode.
pub const BlockPlan = struct {
    profile: DecoderProfile,
    m_rows: u32,
    act_epilogue: ActEpilogue,
    is_readonly_verify: bool,
    is_branching_tree: bool,
    check_kernels: ?step_kernels.Kernels = null,
};

test "decoder_profile: resolveFromConfig maps HINT8, HINT4L, oQ4e, and RDNA GGUF cleanly" {
    const testing = std.testing;

    // Not served configs, here and in the tests below: the profile reads only the formats.
    var hint8_cfg: config.Config = .{};
    hint8_cfg.gdn_state_f32 = false;
    hint8_cfg.hint8.is_hint4l_experts = false;
    hint8_cfg.hint8.expert_format = .hint8;
    const p_h8 = DecoderProfile.resolveFromConfig(.hint8, hint8_cfg);
    try testing.expectEqual(PackKind.hint8, p_h8.pack);
    try testing.expectEqual(HcKind.hint8_nax, p_h8.hc_kind);
    try testing.expectEqual(PleKind.hint8_joined, p_h8.ple_kind);
    try testing.expectEqual(GdnKind.hint8_bf16_state, p_h8.gdn_kind);
    try testing.expectEqual(QsaKind.hint8_joined_qkvi, p_h8.qsa_kind);
    try testing.expectEqual(MoeKind.hint8_i8, p_h8.moe_kind);
    try testing.expectEqual(LmHeadKind.hint8_i8, p_h8.lm_head_kind);
    try testing.expectEqual(GdnGateDtype.bf16, p_h8.gdn_gate_dtype);
    try testing.expectEqual(ActEpilogue.fwht256_rot, p_h8.actEpilogueForRows(1));
    try testing.expectEqual(ActEpilogue.fwht256_quant_i8, p_h8.actEpilogueForRows(64));
    try testing.expectEqual(step_kernels.Pack.hint8, p_h8.stepKernelPack().?);
    try testing.expect(p_h8.usesHint8Nax());
    try testing.expect(!p_h8.usesOq4eAffine());
    try testing.expect(p_h8.allowsBranchingTreeVerify());

    var hint4l_cfg: config.Config = .{};
    hint4l_cfg.gdn_state_f32 = false;
    hint4l_cfg.hint8.is_hint4l_experts = true;
    hint4l_cfg.hint8.expert_format = .hint4l_g16;
    const p_h4l = DecoderProfile.resolveFromConfig(.hint8, hint4l_cfg);
    try testing.expectEqual(PackKind.hint4l, p_h4l.pack);
    try testing.expectEqual(MoeKind.hint4l_g16, p_h4l.moe_kind);
    try testing.expectEqual(step_kernels.Pack.hint4l, p_h4l.stepKernelPack().?);

    var oq4e_cfg: config.Config = .{};
    oq4e_cfg.gdn_state_f32 = true;
    const p_oq = DecoderProfile.resolveFromConfig(.oq4e, oq4e_cfg);
    try testing.expectEqual(PackKind.oq4e, p_oq.pack);
    try testing.expectEqual(HcKind.oq4e_affine_q8, p_oq.hc_kind);
    try testing.expectEqual(PleKind.oq4e_affine_q8, p_oq.ple_kind);
    try testing.expectEqual(GdnKind.oq4e_f32_state, p_oq.gdn_kind);
    try testing.expectEqual(QsaKind.oq4e_group4_q8, p_oq.qsa_kind);
    try testing.expectEqual(MoeKind.oq4e_q4_g64, p_oq.moe_kind);
    try testing.expectEqual(LmHeadKind.oq4e_q6_g64, p_oq.lm_head_kind);
    try testing.expectEqual(GdnGateDtype.f32, p_oq.gdn_gate_dtype);
    try testing.expectEqual(ActEpilogue.bf16_identity, p_oq.actEpilogueForRows(1));
    try testing.expectEqual(ActEpilogue.bf16_identity, p_oq.actEpilogueForRows(512));
    try testing.expectEqual(step_kernels.Pack.oq4e, p_oq.stepKernelPack().?);
    try testing.expect(p_oq.usesOq4eAffine());
    try testing.expect(p_oq.recordsSigtabTelemetry());
    try testing.expect(!p_oq.allowsBranchingTreeVerify());

    const p_rdna = DecoderProfile.resolveFromConfig(.rdna_gguf, .{});
    try testing.expectEqual(PackKind.rdna_gguf, p_rdna.pack);
    try testing.expectEqual(@as(?step_kernels.Pack, null), p_rdna.stepKernelPack());
}

test "decoder_profile: validatePrecisionOptions allows auto/wired combos and fails closed on unwired combos" {
    const testing = std.testing;
    var hint4l_cfg: config.Config = .{};
    hint4l_cfg.hint8.is_hint4l_experts = true;
    hint4l_cfg.hint8.expert_format = .hint4l_g16;
    const p_h4l = DecoderProfile.resolveFromConfig(.hint8, hint4l_cfg);
    const p_oq = DecoderProfile.resolveFromConfig(.oq4e, .{});

    var diag: [256]u8 = @splat(0);

    // Defaults (all auto) always succeed across every pack.
    _ = try p_h4l.validatePrecisionOptions(.{}, &diag);
    _ = try p_oq.validatePrecisionOptions(.{}, &diag);

    // Wired explicit combos succeed.
    _ = try p_h4l.validatePrecisionOptions(.{ .prefill_precision = .int8, .kv_cache = .bf16, .decode_precision = .int8 }, &diag);
    _ = try p_oq.validatePrecisionOptions(.{ .prefill_precision = .bf16, .kv_cache = .bf16, .decode_precision = .bf16 }, &diag);

    // Unwired combos fail closed with clear diagnostics (never silently fall back).
    try testing.expectError(error.UnsupportedPrecisionCombination, p_h4l.validatePrecisionOptions(.{ .kv_cache = .q8_5 }, &diag));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "q8_5") != null);

    @memset(&diag, 0);
    try testing.expectError(error.UnsupportedPrecisionCombination, p_oq.validatePrecisionOptions(.{ .prefill_precision = .int8 }, &diag));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "prefill_precision=int8") != null);

    @memset(&diag, 0);
    try testing.expectError(error.UnsupportedPrecisionCombination, p_h4l.validatePrecisionOptions(.{ .prefill_precision = .bf16 }, &diag));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "prefill_precision=bf16") != null);

    @memset(&diag, 0);
    try testing.expectError(error.UnsupportedPrecisionCombination, p_oq.validatePrecisionOptions(.{ .decode_precision = .int8 }, &diag));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "decode_precision=int8") != null);

    @memset(&diag, 0);
    try testing.expectError(error.UnsupportedPrecisionCombination, p_h4l.validatePrecisionOptions(.{ .decode_precision = .bf16 }, &diag));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "decode_precision=bf16") != null);

    // RDNA GGUF accepts only `auto` (and `kv_cache=bf16`); both explicit `bf16` and `int8`
    // prefill/decode overrides fail closed and recommend `auto`.
    const p_rdna = DecoderProfile.resolveFromConfig(.rdna_gguf, .{});
    _ = try p_rdna.validatePrecisionOptions(.{}, &diag);

    @memset(&diag, 0);
    try testing.expectError(error.UnsupportedPrecisionCombination, p_rdna.validatePrecisionOptions(.{ .prefill_precision = .bf16 }, &diag));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "prefill_precision=bf16") != null);
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "use prefill_precision=auto)") != null);

    @memset(&diag, 0);
    try testing.expectError(error.UnsupportedPrecisionCombination, p_rdna.validatePrecisionOptions(.{ .decode_precision = .bf16 }, &diag));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "decode_precision=bf16") != null);
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "use decode_precision=auto)") != null);

    @memset(&diag, 0);
    try testing.expectError(error.UnsupportedPrecisionCombination, p_rdna.validatePrecisionOptions(.{ .prefill_precision = .int8 }, &diag));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "use prefill_precision=auto)") != null);

    @memset(&diag, 0);
    try testing.expectError(error.UnsupportedPrecisionCombination, p_rdna.validatePrecisionOptions(.{ .decode_precision = .int8 }, &diag));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag, 0), "use decode_precision=auto)") != null);
}

test "decoder_profile: rdna_hint refuses decode_precision=q4_0 and names rdna_hint in precision refusals" {
    const testing = std.testing;
    var hint_cfg: config.Config = .{};
    hint_cfg.pack_format = .hint8;
    hint_cfg.hint8.trunk_bits = 8;
    hint_cfg.hint8.expert_bits = 4;

    var q4_opts = try route.parseOptionsJson(testing.allocator, "{\"decode_precision\":\"q4_0\"}");
    defer q4_opts.deinit(testing.allocator);

    // rdna_hint must fail closed on decode_precision=q4_0 and name rdna_hint.
    var diag: [256]u8 = @splat(0);
    try testing.expectError(
        error.UnsupportedPrecisionCombination,
        DecoderProfile.resolveAndValidatePrecision(.rdna_hint, hint_cfg, q4_opts, &diag),
    );
    const q4_msg = std.mem.sliceTo(&diag, 0);
    try testing.expect(std.mem.indexOf(u8, q4_msg, "decode_precision=q4_0") != null);
    try testing.expect(std.mem.indexOf(u8, q4_msg, "rdna_hint") != null);

    // rdna_gguf with decode_precision=q4_0 stays accepted.
    @memset(&diag, 0);
    _ = try DecoderProfile.resolveAndValidatePrecision(.rdna_gguf, .{}, q4_opts, &diag);

    // Other explicit precision overrides on rdna_hint also fail closed and name rdna_hint (never rdna_gguf).
    const p_hint = DecoderProfile.resolveFromConfig(.rdna_hint, hint_cfg);
    inline for (.{
        PrecisionOptions{ .prefill_precision = .int8 },
        PrecisionOptions{ .prefill_precision = .bf16 },
        PrecisionOptions{ .decode_precision = .int8 },
        PrecisionOptions{ .decode_precision = .bf16 },
    }) |bad_opts| {
        @memset(&diag, 0);
        try testing.expectError(error.UnsupportedPrecisionCombination, p_hint.validatePrecisionOptions(bad_opts, &diag));
        const msg = std.mem.sliceTo(&diag, 0);
        try testing.expect(std.mem.indexOf(u8, msg, "'rdna_hint'") != null);
        try testing.expect(std.mem.indexOf(u8, msg, "'rdna_gguf'") == null);
    }
}
