// SPDX-License-Identifier: Apache-2.0
//! Route- and drafter-agnostic speculative decoding state & `quickdraft` session coordinator
//! for `quicksilver-ai/qwen4`.
//!
//! Architecture invariants:
//!   1. All speculative tree construction, slot round lifecycle, acceptance verification,
//!      EOS/budget capping, and acceptance-rate tracking are owned by `quicksilver`'s
//!      `quickdraft` package (`TreeDraft`, `BatchDraftPool`, `MtpController`,
//!      `DFlash2Controller`, `verifyGreedyWithOptions`, `AcceptanceTracker`).
//!   2. Supports `2..MAX_VERIFY_TOKENS` (`2..8`) verify rows and any drafter behind
//!      `quickdraft.DrafterKind` (`.mtp` first, `.dflash2` next). Nothing in the verify
//!      pass, `quickdraft` session, or atomic commit assumes depth 2.
//!   3. `draftStep` and `verifyStep` keep target trunk GPU slot state (GDN, Full-Attention
//!      KV/QSA, PLE) strictly read-only; Round-0 DFlash2 draft flushes any deferred prefill
//!      append into DFlash2's own circular context ring in the same CommandBuffer before drafting.
//!   4. ONE single-owner `commitSpeculativeRound(slot, accepted, verified_tokens)` moves
//!      ALL 4 GPU subsystems atomically in one CommandBuffer — zero per-subsystem rewind.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const spec_tree = @import("spec_tree.zig");
pub const quickdraft = @import("quickdraft");

pub const MAX_VERIFY_TOKENS: u32 = 8;
pub const MAX_DRAFT_TOKENS: u32 = MAX_VERIFY_TOKENS - 1;
pub const MAX_DFLASH2_TAPS: usize = 16;
pub const DrafterKind = quickdraft.DrafterKind;

/// Trunk feature tap mode for DFlash2 conditioning (`MLX_SERVE_QWEN4_DFLASH2_TAP`).
/// Matches served plugin (`plugins/qwen4_hint8/src/dflash2.zig:tapMode`): defaults to `.attn_mix`
/// with `layer_shift = +1` (capturing `pre_a.mixed` at layer `tid + 1` concurrently with Attn/GDN).
pub const DFlash2TapMode = enum(u8) {
    attn_mix = 1,
    mlp_mix = 2,
    mean = 3,
    sum = 4,
    stream0 = 5,

    pub fn fromEnv() DFlash2TapMode {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_TAP") orelse return .attn_mix;
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.ascii.eqlIgnoreCase(val, "mean")) return .mean;
        if (std.ascii.eqlIgnoreCase(val, "sum")) return .sum;
        if (std.ascii.eqlIgnoreCase(val, "s0") or std.ascii.eqlIgnoreCase(val, "stream0")) return .stream0;
        if (std.ascii.eqlIgnoreCase(val, "mlp_mix") or std.ascii.eqlIgnoreCase(val, "mlpmix")) return .mlp_mix;
        return .attn_mix;
    }

    pub fn layerShiftFromEnv() i32 {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT") orelse return 1;
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, val, 10) catch 1;
        return std.math.clamp(parsed, -4, 4);
    }
};

/// Active per-step DFlash2 trunk target-layer tap specification.
/// During prefill, `max_rows = sliding_window` (only the last `min(M, sliding_window)` rows are copied);
/// during speculative verify (`2..MAX_VERIFY_TOKENS`), `max_rows = MAX_VERIFY_TOKENS` (`VerifyCaptureState.dflash2_taps`).
pub const DFlash2TapSpec = struct {
    target_layer_ids: [MAX_DFLASH2_TAPS]u32 = @splat(0),
    num_taps: usize = 0,
    layer_shift: i32 = 1,
    mode: DFlash2TapMode = .attn_mix,
    max_rows: u32 = MAX_VERIFY_TOKENS,
    /// Pre-allocated destination buffers `[max_rows, hidden_size] bf16` (slice of length `num_taps`).
    out_taps: []const qs.Tensor = &.{},

    /// Returns the tap slot index (`0..num_taps-1`) if trunk layer `layer_idx` should be tapped.
    pub fn capturesLayer(self: *const DFlash2TapSpec, layer_idx: u32) ?usize {
        const l_i64: i64 = @intCast(layer_idx);
        const shift: i64 = @intCast(self.layer_shift);
        for (self.target_layer_ids[0..self.num_taps], 0..) |tid, idx| {
            if (@as(i64, @intCast(tid)) + shift == l_i64) return idx;
        }
        return null;
    }
};

/// Returns `true` iff `path` is the contiguous sequential prefix `[0, 1, ..., path.len - 1]`.
pub fn isSequentialPrefix(path: []const u32) bool {
    for (path, 0..) |node, i| {
        if (node != @as(u32, @intCast(i))) return false;
    }
    return true;
}

/// Read-only capture buffers written during `verifyStep` (`2..MAX_VERIFY_TOKENS` rows)
/// and consumed exclusively by `commitSpeculativeRound`.
pub const VerifyCaptureState = struct {
    max_verify: u32 = MAX_VERIFY_TOKENS,
    active_len: u32 = 0,
    active_kv_pos: u32 = 0,
    active_tokens: [MAX_VERIFY_TOKENS]u32 = @splat(0),

    /// True iff `verifyStep` wrote full-accept final GDN states directly into
    /// `slot.gdn_states_alt` / `slot.gdn_conv_states_alt` (via `encodeStepSplit4VerifyLinear2Disp`),
    /// allowing `k_commit == active_len` to commit GDN via a zero-cost ping-pong flip.
    gdn_full_accept_valid: bool = false,
    /// True iff `verifyStep` populated per-layer GDN replay prework (`pk, pv, pg, conv_in`)
    /// via `encodeStepSplit4VerifyLinear2Disp` (linear) or `encodeStepSplit4VerifyTree2Disp`
    /// (branching tree), allowing single-CB `encodeDecodeReplay` commit along any accepted tree path.
    gdn_replay_valid: bool = false,

    /// Per-GDN-layer replay prework written by `GdnStepSplit4Core` verify:
    ///   `pk`: `[MAX_VERIFY_TOKENS, hk(16), dk(128)] f32`
    ///   `pv`: `[MAX_VERIFY_TOKENS, hv(32), dv(128)] f32`
    ///   `pg`: `[MAX_VERIFY_TOKENS, hv(32), 2] f32`
    ///   `conv_in`: `[3 + MAX_VERIFY_TOKENS, qkv_dim(8192)] bf16`
    gdn_pk: []qs.Tensor = &.{},
    gdn_pv: []qs.Tensor = &.{},
    gdn_pg: []qs.Tensor = &.{},
    gdn_conv_in: []qs.Tensor = &.{},

    /// Per-GDN-layer oQ4e linear-verify projection captures (`routes/oq4e` only):
    ///   `oq4e_gdn_qkv`: `[MAX_VERIFY_TOKENS, 8192] bf16`
    ///   `oq4e_gdn_z`:   `[MAX_VERIFY_TOKENS, 4096] bf16`
    ///   `oq4e_gdn_b`:   `[MAX_VERIFY_TOKENS, 32] bf16`
    ///   `oq4e_gdn_a`:   `[MAX_VERIFY_TOKENS, 32] bf16`
    /// Replayed on partial accept (`1 <= k_commit < active_len`) through `encodeOq4eDecodeStep`
    /// reading live F32 state + conv state and writing separate alt buffers (never aliasing).
    oq4e_gdn_qkv: []qs.Tensor = &.{},
    oq4e_gdn_z: []qs.Tensor = &.{},
    oq4e_gdn_b: []qs.Tensor = &.{},
    oq4e_gdn_a: []qs.Tensor = &.{},

    /// Per-Full-Attention-layer candidate KV & raw QSA indexer K:
    ///   `cand_k`: `[1, hkv, MAX_VERIFY_TOKENS, head_dim] bf16`
    ///   `cand_v`: `[1, hkv, MAX_VERIFY_TOKENS, head_dim] bf16`
    ///   `cand_kraw`: `[MAX_VERIFY_TOKENS, qsa_hd] bf16`
    attn_cand_k: []qs.Tensor = &.{},
    attn_cand_v: []qs.Tensor = &.{},
    attn_cand_kraw: []qs.Tensor = &.{},

    /// PLE concatenated conv input `[1, ple_state_len + MAX_VERIFY_TOKENS, ple_c_tot] bf16`
    /// (live conv history followed by candidate tokens' PLE projections; commit slices
    /// `[k_commit .. k_commit + ple_state_len]` into live `ple_conv_state`).
    ple_conv_cat: ?qs.Tensor = null,

    /// Captured pre-mixer trunk HC stream `[MAX_VERIFY_TOKENS, hc_count * hidden_size] bf16`
    /// consumed by the active drafter during `commitSpeculativeRound`.
    verify_h_stream: qs.Tensor = undefined,
    has_verify_h_stream: bool = false,

    /// Captured DFlash2 target-layer trunk features `[MAX_VERIFY_TOKENS, hidden_size] bf16` per tap
    /// (`0..dflash2_num_taps-1`), written read-only during `verifyStep` and projected into
    /// `DFlash2SlotState` during `commitSpeculativeRound`.
    dflash2_taps: [MAX_DFLASH2_TAPS]qs.Tensor = undefined,
    dflash2_num_taps: usize = 0,
    dflash2_captured_rows: u32 = 0,
    /// Set after a step for several requests: the rows of this request in the taps of that step. Until the commit.
    dflash2_group_taps: ?[MAX_DFLASH2_TAPS]qs.Tensor = null,
    /// Set after a check step that put the new keys and values of all its requests together: which of the `step_rows`
    /// rows there are those of this request. `attn_cand_*` are old then.
    qsa_group_rows: ?struct { first: u32, step_rows: u32 } = null,
    /// Set after a GDN check for many requests: the next one brings the accepted rows into the state, so the commit
    /// only says how many they are. `gdn_*` are old then.
    gdn_in_rounds: bool = false,

    /// The own tap buffers, for a check step of this request alone.
    pub fn ownTaps(self: *VerifyCaptureState, count: usize) []const qs.Tensor {
        self.dflash2_group_taps = null;
        self.qsa_group_rows = null;
        return self.dflash2_taps[0..count];
    }

    /// The taps of the last check step.
    pub fn checkedTaps(self: *const VerifyCaptureState) []const qs.Tensor {
        return if (self.dflash2_group_taps) |*taps| taps[0..self.dflash2_num_taps] else self.dflash2_taps[0..self.dflash2_num_taps];
    }

    pub fn deinitSlices(self: *VerifyCaptureState, allocator: Allocator) void {
        if (self.gdn_pk.len > 0) allocator.free(self.gdn_pk);
        if (self.gdn_pv.len > 0) allocator.free(self.gdn_pv);
        if (self.gdn_pg.len > 0) allocator.free(self.gdn_pg);
        if (self.gdn_conv_in.len > 0) allocator.free(self.gdn_conv_in);
        if (self.oq4e_gdn_qkv.len > 0) allocator.free(self.oq4e_gdn_qkv);
        if (self.oq4e_gdn_z.len > 0) allocator.free(self.oq4e_gdn_z);
        if (self.oq4e_gdn_b.len > 0) allocator.free(self.oq4e_gdn_b);
        if (self.oq4e_gdn_a.len > 0) allocator.free(self.oq4e_gdn_a);
        if (self.attn_cand_k.len > 0) allocator.free(self.attn_cand_k);
        if (self.attn_cand_v.len > 0) allocator.free(self.attn_cand_v);
        if (self.attn_cand_kraw.len > 0) allocator.free(self.attn_cand_kraw);
        self.gdn_pk = &.{};
        self.gdn_pv = &.{};
        self.gdn_pg = &.{};
        self.gdn_conv_in = &.{};
        self.oq4e_gdn_qkv = &.{};
        self.oq4e_gdn_z = &.{};
        self.oq4e_gdn_b = &.{};
        self.oq4e_gdn_a = &.{};
        self.attn_cand_k = &.{};
        self.attn_cand_v = &.{};
        self.attn_cand_kraw = &.{};
        self.active_len = 0;
        self.gdn_full_accept_valid = false;
        self.gdn_replay_valid = false;
        self.dflash2_num_taps = 0;
        self.dflash2_captured_rows = 0;
    }

    pub fn clearActive(self: *VerifyCaptureState) void {
        self.active_len = 0;
        self.active_kv_pos = 0;
        self.active_tokens = @splat(0);
        self.gdn_full_accept_valid = false;
        self.gdn_replay_valid = false;
        self.dflash2_captured_rows = 0;
        self.dflash2_group_taps = null;
        self.qsa_group_rows = null;
        self.gdn_in_rounds = false;
    }

    /// Whether the commit still needs rows that the next step for several requests writes over.
    pub fn holdsGroupRows(self: *const VerifyCaptureState) bool {
        return self.dflash2_group_taps != null or self.qsa_group_rows != null;
    }
};

/// Value snapshot of all scalar cursor fields on `MtpSlotState`.
/// Encode paths (`encodeObserveTrunk`, `encodeMtpCommit`) take `*const MtpSlotState`
/// and return an updated `MtpCursorState` so live MTP cursors are NEVER mutated before
/// `commitAndWait()` succeeds (#67 item 3).
pub const MtpCursorState = struct {
    qsa_nb_cached: u32 = 0,
    qsa_tail_len: u32 = 0,
    head_pos_base: i32 = -1,
    head_seq_offset: u32 = 0,
    last_pos: u32 = 0,
    has_last_stream: bool = false,
    draft_pos0: u32 = 0,
    draft_k0_valid: bool = false,

    pub fn reset(self: *MtpCursorState) void {
        self.* = .{};
    }
};

/// Rows of an MTP observe pass that every plan has scratch for (`drafter_mtp.OBSERVE_ROWS`).
pub const MIN_OBSERVE_ROWS: u32 = 256;

/// Per-slot GPU state owned by the in-checkpoint MTP drafter (supports any draft depth `1..MAX_DRAFT_TOKENS`).
pub const MtpSlotState = struct {
    /// Most rows in one observe pass. The scratch arena must have been planned for it.
    observe_rows: u32 = MIN_OBSERVE_ROWS,
    /// Live MTP head KV caches (`[1, hkv, kv_cap, head_dim] bf16`).
    k_cache: qs.Tensor,
    v_cache: qs.Tensor,
    /// Live MTP head QSA pooled K (`[qsa_pool_blocks, qsa_hd] bf16`) & unpooled raw tail (`[qsa_blk_sz, qsa_hd] bf16`).
    qsa_k_pool: qs.Tensor,
    qsa_k_raw_tail: qs.Tensor,
    qsa_nb_cached: u32 = 0,
    qsa_tail_len: u32 = 0,
    /// Position base (`1` after prompt prefill starting at 0) and number of committed head rows.
    head_pos_base: i32 = -1,
    head_seq_offset: u32 = 0,

    /// Last committed pre-mixer trunk HC stream (`[1, hc_count * hidden_size] bf16`).
    last_stream: qs.Tensor,
    last_pos: u32 = 0,
    has_last_stream: bool = false,

    /// Read-only draft overlay populated during `draftStep` (`0..MAX_DRAFT_TOKENS-1`).
    /// Row 0 holds `(draft_k[0], draft_v[0], draft_kraw[0])` at `draft_pos0 == last_pos + 1`,
    /// which `commitSpeculativeRound` appends directly into live head KV/QSA with zero
    /// redundant MTP forward when `accepted == 0`.
    draft_k: qs.Tensor,
    draft_v: qs.Tensor,
    draft_kraw: qs.Tensor,
    draft_stream: qs.Tensor,
    draft_pos0: u32 = 0,
    draft_k0_valid: bool = false,
    /// Monotonic runtime peak of MTP chained scratch bytes (`high_water - base` across observe,
    /// draft chain, and commit) preserved across `reset()` for `#139` high-water verification.
    chained_scratch_high_water: u64 = 0,

    pub fn recordChainedScratchHighWater(self: *MtpSlotState, used_bytes: u64) void {
        if (used_bytes > self.chained_scratch_high_water) {
            self.chained_scratch_high_water = used_bytes;
        }
    }

    pub fn cursorState(self: *const MtpSlotState) MtpCursorState {
        return .{
            .qsa_nb_cached = self.qsa_nb_cached,
            .qsa_tail_len = self.qsa_tail_len,
            .head_pos_base = self.head_pos_base,
            .head_seq_offset = self.head_seq_offset,
            .last_pos = self.last_pos,
            .has_last_stream = self.has_last_stream,
            .draft_pos0 = self.draft_pos0,
            .draft_k0_valid = self.draft_k0_valid,
        };
    }

    pub fn applyCursorState(self: *MtpSlotState, next: MtpCursorState) void {
        self.qsa_nb_cached = next.qsa_nb_cached;
        self.qsa_tail_len = next.qsa_tail_len;
        self.head_pos_base = next.head_pos_base;
        self.head_seq_offset = next.head_seq_offset;
        self.last_pos = next.last_pos;
        self.has_last_stream = next.has_last_stream;
        self.draft_pos0 = next.draft_pos0;
        self.draft_k0_valid = next.draft_k0_valid;
    }

    pub fn reset(self: *MtpSlotState) void {
        self.applyCursorState(.{});
    }
};

/// Maximum candidate KV slots supported by `turbonax_qsa.encodeDecodePartsTree`
/// (`n_htail + active_len + d_next <= MAX_LAZY_NK_LEN`).
pub const MAX_LAZY_NK_LEN: u32 = 16;
/// Maximum request EOS token IDs staged into `qwen4_mtp_lazy_verdict`.
pub const MAX_LAZY_EOS_IDS: u32 = 64;

/// One bank of double-buffered GPU tensors for sparse oQ4e lazy MTP pre-draft (`D_N`),
/// strictly disjoint from live `MtpSlotState` so discarded drafts require zero rollback.
pub const MtpLazyBank = struct {
    /// `[1, hkv, MAX_LAZY_NK_LEN, hd] bf16` — `[0..active_len)` observe + `[active_len..active_len+d_next)` draft.
    nk: qs.Tensor,
    /// `[1, hkv, MAX_LAZY_NK_LEN, hd] bf16`.
    nv: qs.Tensor,
    /// `[MAX_LAZY_NK_LEN, qsa_hd] bf16`.
    kraw: qs.Tensor,
    /// `[1, hc * h] bf16` — gathered `verify_h_stream[bonus_row]`, copied to `mtp_st.last_stream` on keep.
    last_stream: qs.Tensor,
    /// `[1, hc * h] bf16` — per-step draft stream overlay (`d_idx >= 1`).
    draft_stream: qs.Tensor,
    /// `[MAX_VERIFY_TOKENS] i32` — `[0] = bonus_token`, `[1..1+d_next) = drafted tokens`.
    draft_ids: qs.Tensor,
    /// `[136] i32` — `[0] = bonus_row`, `[64] = abs_pos0` (256B aligned), `[128..136) = verdict meta`.
    ctrl: qs.Tensor,
    /// `[MAX_VERIFY_TOKENS] u32` — per-step tree ancestor bitmasks for `encodeDecodePartsTree`.
    ancb: qs.Tensor,
    /// `[MAX_VERIFY_TOKENS * 64] i32` — per-step `ScoreDecodeExtra` gather IDs (stride 64 i32 = 256B).
    gids: qs.Tensor,
    /// `[MAX_VERIFY_TOKENS * 64] i32` — per-step `ScoreDecodeExtra` valid flags (stride 64 i32 = 256B).
    vflags: qs.Tensor,
    /// `[1] u32` — monotone non-finite flag for the lazy draft chain (`#237` B1 rule).
    draft_nonfinite: qs.Tensor,
    /// `[MAX_LAZY_EOS_IDS] u32` — request EOS IDs staged before opening `D_N`.
    eos_ids: qs.Tensor,
    /// `[MAX_VERIFY_TOKENS] i32` — Round N target verify greedy argmax (shared by host + `D_N`).
    verify_argmax: qs.Tensor,
    /// `[1] u32` — Round N target verify non-finite flag (shared by host + `D_N`).
    verify_nonfinite: qs.Tensor,
    /// `[1, 8] u32` — Round N PLE prior-token history staged before opening `V_N`.
    ple_prev_hist: qs.Tensor,
    /// `[MAX_VERIFY_TOKENS, 64] f32` — GPU argmax partial values.
    part_val: qs.Tensor,
    /// `[MAX_VERIFY_TOKENS, 64] i32` — GPU argmax partial indices.
    part_idx: qs.Tensor,
    /// `[8] u32` — identity token indices `0..topk-1` for `encodeMoeM1Cursor`.
    moe_id_toks: qs.Tensor,
};

/// Double-buffered per-slot GPU buffers for pipelined 1-round-ahead lazy MTP pre-draft.
pub const MtpLazyBuffers = struct {
    banks: [2]MtpLazyBank,
};

/// Packed linear/tree verification round owned by `quickdraft.BatchDraftPool`.
pub const PackedRound = struct {
    round: u32,
    tree: quickdraft.TreeDraft,
    tokens_u32: [MAX_VERIFY_TOKENS]u32 = @splat(0),
    parents: [MAX_VERIFY_TOKENS]i16 = @splat(spec_tree.ROOT_PARENT),
    positions: [MAX_VERIFY_TOKENS]i32 = @splat(0),
    len: usize = 0,

    pub fn toSpecTree(self: *const PackedRound) spec_tree.TreeError!spec_tree.SpecTree {
        return spec_tree.SpecTree.fromNodes(self.tokens_u32[0..self.len], self.parents[0..self.len]);
    }
};

/// Verified greedy round outcome produced directly by `quickdraft.verifyGreedyWithOptions`.
pub const VerifiedRound = struct {
    raw: quickdraft.VerifyResult,
    /// Number of draft tokens accepted (`0..draft_tokens.len`).
    accepted: u32,
    /// Number of trunk KV/GDN/PLE/drafter rows to commit atomically (`accepted + 1`).
    k_commit: u32,
    /// Guaranteed bonus/correction token sampled from the target at `terminal_node`.
    bonus_token: u32,
    /// Whether `quickdraft` stopped on an EOS token.
    stopped_on_eos: bool,
    /// Accepted tree node indices in root-to-leaf order (`accepted_path[0] == 0`, length `k_commit`).
    accepted_path: [MAX_VERIFY_TOKENS]u32 = @splat(0),
    /// Tokens along the accepted path (`tokens[accepted_path[0..k_commit]]`, matching `commitSpeculativeRound`).
    committed_tokens: [MAX_VERIFY_TOKENS]u32 = @splat(0),
    /// Emitted tokens for this round (`draft[0..accepted] ++ [bonus_token]`, or truncated on EOS).
    emitted: [MAX_VERIFY_TOKENS]u32 = @splat(0),
    emitted_len: usize = 0,

    pub fn initZeroDraft(root_tok: u32, bonus_tok: u32, stopped_on_eos: bool) VerifiedRound {
        var vr: VerifiedRound = .{
            .raw = std.mem.zeroes(quickdraft.VerifyResult),
            .accepted = 0,
            .k_commit = 1,
            .bonus_token = bonus_tok,
            .stopped_on_eos = stopped_on_eos,
            .emitted_len = 1,
        };
        vr.committed_tokens[0] = root_tok;
        vr.accepted_path[0] = 0;
        vr.emitted[0] = bonus_tok;
        return vr;
    }

    pub fn acceptedPathSlice(self: *const VerifiedRound) []const u32 {
        return self.accepted_path[0..self.k_commit];
    }

    pub fn isSequentialPrefix(self: *const VerifiedRound) bool {
        for (0..self.k_commit) |i| {
            if (self.accepted_path[i] != @as(u32, @intCast(i))) return false;
        }
        return true;
    }
};

/// Per-request speculative decoding session powered directly by `quickdraft`:
/// heap-pinned so attached `MtpController` / `DFlash2Controller` pointers stored in
/// `BatchDraftPool` never move or dangle for the lifetime of the session.
pub const QuickDraftSession = struct {
    allocator: Allocator,
    pool: *quickdraft.BatchDraftPool,
    ctrl: union(enum) {
        mtp: quickdraft.MtpController,
        dflash2: quickdraft.DFlash2Controller,
    },
    handle: quickdraft.Handle,
    tracker: quickdraft.AcceptanceTracker,
    kind: DrafterKind,

    pub fn createMtp(
        allocator: Allocator,
        initial_kv_pos: u32,
        max_new_tokens: u32,
        anchor_token: u32,
        max_draft_tokens: u32,
    ) quickdraft.DrafterError!*QuickDraftSession {
        const clamped_heads: u16 = @intCast(@max(@as(u32, 1), @min(max_draft_tokens, MAX_DRAFT_TOKENS)));
        const self = allocator.create(QuickDraftSession) catch return quickdraft.DrafterError.OutOfMemory;
        errdefer allocator.destroy(self);

        const pool = try quickdraft.BatchDraftPool.create(allocator, 1);
        errdefer pool.destroy();

        self.* = .{
            .allocator = allocator,
            .pool = pool,
            .ctrl = .{
                .mtp = try quickdraft.MtpController.init(.{
                    .num_heads = clamped_heads,
                    .top_k = 1,
                    .max_nodes = clamped_heads + 1,
                    .min_branch_prob = 0.0,
                    .log_prob_threshold = -1e9,
                    .preorder_flatten = false,
                }),
            },
            .handle = undefined,
            .tracker = quickdraft.AcceptanceTracker.init(0.2),
            .kind = .mtp,
        };
        try self.ctrl.mtp.attach(pool);
        errdefer self.ctrl.mtp.deinit();

        self.handle = try pool.registerSlot(
            initial_kv_pos,
            max_new_tokens,
            @intCast(anchor_token),
            .mtp,
        );
        return self;
    }

    pub fn createDFlash2(
        allocator: Allocator,
        initial_kv_pos: u32,
        max_new_tokens: u32,
        anchor_token: u32,
        cfg: quickdraft.DFlash2Config,
    ) quickdraft.DrafterError!*QuickDraftSession {
        const self = allocator.create(QuickDraftSession) catch return quickdraft.DrafterError.OutOfMemory;
        errdefer allocator.destroy(self);

        const pool = try quickdraft.BatchDraftPool.create(allocator, 1);
        errdefer pool.destroy();

        self.* = .{
            .allocator = allocator,
            .pool = pool,
            .ctrl = .{
                .dflash2 = try quickdraft.DFlash2Controller.init(cfg),
            },
            .handle = undefined,
            .tracker = quickdraft.AcceptanceTracker.init(0.2),
            .kind = .dflash2,
        };
        try self.ctrl.dflash2.attach(pool);
        errdefer self.ctrl.dflash2.deinit();

        self.handle = try pool.registerSlot(
            initial_kv_pos,
            max_new_tokens,
            @intCast(anchor_token),
            .dflash2,
        );
        return self;
    }

    pub fn destroy(self: *QuickDraftSession) void {
        const alloc = self.allocator;
        _ = self.pool.removeSlot(self.handle) catch {};
        switch (self.ctrl) {
            .mtp => |*c| c.deinit(),
            .dflash2 => |*c| c.deinit(),
        }
        self.pool.destroy();
        alloc.destroy(self);
    }

    /// Builds a DFlash2 diffusion input block `[anchor, mask, ...]` and logical RoPE
    /// positions `[kv_pos, kv_pos + 1, ...]` via `quickdraft.DFlash2Controller.buildMaskBlock`.
    pub fn buildDFlash2MaskBlock(
        self: *QuickDraftSession,
        anchor_token: u32,
        requested_width: u16,
        out_tokens: []u32,
        out_positions: []i32,
    ) quickdraft.DrafterError!u16 {
        if (self.ctrl != .dflash2) return quickdraft.DrafterError.InvalidState;
        if (out_tokens.len < requested_width or out_positions.len < requested_width) {
            return quickdraft.DrafterError.BufferTooSmall;
        }
        var tok_i32: [quickdraft.MAX_TREE_NODES]i32 = @splat(0);
        const w = try self.ctrl.dflash2.buildMaskBlock(
            self.handle,
            @intCast(anchor_token),
            requested_width,
            tok_i32[0..requested_width],
            out_positions[0..requested_width],
        );
        for (0..w) |i| out_tokens[i] = @intCast(tok_i32[i]);
        return w;
    }

    /// Expands `[root_token, draft_tokens...]` into a linear `quickdraft.TreeDraft` via
    /// the active controller (`.mtp` or `.dflash2`) and packs it through `BatchDraftPool.packTrees`.
    pub fn packLinearRound(
        self: *QuickDraftSession,
        root_token: u32,
        draft_tokens: []const u32,
    ) !PackedRound {
        if (draft_tokens.len == 0 or draft_tokens.len > MAX_DRAFT_TOKENS) return error.InvalidShape;
        var d_i32: [MAX_DRAFT_TOKENS]i32 = @splat(0);
        var d_probs: [MAX_DRAFT_TOKENS]f32 = @splat(1.0);
        for (draft_tokens, 0..) |t, i| d_i32[i] = @intCast(t);

        var tree = quickdraft.TreeDraft.initRoot(@intCast(root_token));
        switch (self.ctrl) {
            .mtp => |*c| try c.expandSequential(
                @intCast(root_token),
                d_i32[0..draft_tokens.len],
                d_probs[0..draft_tokens.len],
                &tree,
            ),
            .dflash2 => |*c| try c.buildDraftTreeFromCandidates(
                @intCast(root_token),
                draft_tokens.len,
                1,
                d_i32[0..draft_tokens.len],
                d_probs[0..draft_tokens.len],
                null,
                @intCast(draft_tokens.len + 1),
                &tree,
            ),
        }
        return self.packPreparedTree(&tree);
    }

    /// Expands DFlash2 selector candidates (linear `top_k == 1` or best-first lattice tree
    /// `top_k > 1` with optional pairwise `edge_scores`) via `DFlash2Controller.buildDraftTreeFromCandidates`
    /// and packs the resulting preorder-flattened `TreeDraft` through `BatchDraftPool.packTrees`.
    pub fn packDFlash2Candidates(
        self: *QuickDraftSession,
        root_token: u32,
        draft_steps: usize,
        top_k: usize,
        cand_tokens: []const u32,
        cand_probs: []const f32,
        edge_scores: ?[]const f32,
        max_nodes: u16,
    ) !PackedRound {
        if (self.ctrl != .dflash2) return quickdraft.DrafterError.InvalidState;
        const need = draft_steps * top_k;
        if (cand_tokens.len < need or cand_probs.len < need or max_nodes > MAX_VERIFY_TOKENS) {
            return quickdraft.DrafterError.InvalidShape;
        }
        const tok_i32 = try self.allocator.alloc(i32, need);
        defer self.allocator.free(tok_i32);
        for (0..need) |i| tok_i32[i] = @intCast(cand_tokens[i]);

        var tree = quickdraft.TreeDraft.initRoot(@intCast(root_token));
        try self.ctrl.dflash2.buildDraftTreeFromCandidates(
            @intCast(root_token),
            draft_steps,
            top_k,
            tok_i32,
            cand_probs[0..need],
            edge_scores,
            max_nodes,
            &tree,
        );
        return self.packPreparedTree(&tree);
    }

    /// Packs any already-constructed `quickdraft.TreeDraft` (linear or branching, from MTP or
    /// DFlash2 `buildBestFirstTreeEv`) through `BatchDraftPool.packTrees`.
    pub fn packTreeRound(self: *QuickDraftSession, tree: *const quickdraft.TreeDraft) !PackedRound {
        return self.packPreparedTree(tree);
    }

    fn packPreparedTree(self: *QuickDraftSession, tree: *const quickdraft.TreeDraft) !PackedRound {
        if (tree.len == 0 or tree.len > MAX_VERIFY_TOKENS) return error.InvalidShape;
        const handles = [_]quickdraft.Handle{self.handle};
        const trees = [_]*const quickdraft.TreeDraft{tree};
        var tok_i32: [MAX_VERIFY_TOKENS]i32 = @splat(0);
        var pos_i32: [MAX_VERIFY_TOKENS]i32 = @splat(0);
        var par_i32: [MAX_VERIFY_TOKENS]i32 = @splat(-1);
        var out_slots: [1]quickdraft.PackedSlot = undefined;
        const batch = try self.pool.packTrees(
            &handles,
            &trees,
            false,
            tok_i32[0..tree.len],
            pos_i32[0..tree.len],
            par_i32[0..tree.len],
            &out_slots,
        );

        var out: PackedRound = .{
            .round = batch.slots[0].round,
            .tree = tree.*,
            .len = tree.len,
        };
        for (0..tree.len) |i| {
            out.tokens_u32[i] = @intCast(tok_i32[i]);
            out.parents[i] = @intCast(par_i32[i]);
            out.positions[i] = pos_i32[i];
        }
        return out;
    }

    /// Aborts a packed round back to `.ready` if the GPU verify forward fails before commit.
    pub fn abortRound(self: *QuickDraftSession, round: u32) void {
        self.pool.abort(self.handle, round) catch {};
    }

    /// Evaluates exact greedy verification through `quickdraft.verifyGreedyWithOptions`
    /// with EOS termination and remaining output token budget enforcement.
    pub fn verifyGreedy(
        _: *const QuickDraftSession,
        packed_round: *const PackedRound,
        target_argmax: []const u32,
        end_tokens: []const i32,
        max_emit_tokens: ?usize,
    ) quickdraft.VerifyError!VerifiedRound {
        if (packed_round.len == 0 or packed_round.len > MAX_VERIFY_TOKENS) return quickdraft.VerifyError.InvalidShape;
        return verifyTreeGreedyCore(
            &packed_round.tree,
            packed_round.tokens_u32[0..packed_round.len],
            target_argmax,
            end_tokens,
            max_emit_tokens,
        );
    }

    /// Commits a verified round inside `quickdraft.BatchDraftPool` (`packed(round) -> ready|finished`)
    /// and updates `quickdraft.AcceptanceTracker`.
    pub fn commitRound(
        self: *QuickDraftSession,
        round: u32,
        verified: *const VerifiedRound,
        drafted_len: usize,
    ) quickdraft.DrafterError!quickdraft.SlotKvOp {
        const kv_op = try self.pool.commitSingleSlot(self.handle, round, &verified.raw);
        self.tracker.observeRound(self.handle, drafted_len, verified.accepted);
        return kv_op;
    }

    /// Advances `BatchDraftPool` and its attached controller (`MtpController` / `DFlash2Controller`)
    /// by one plain decoded token (`n_draft == 0` fallback) so `kv_pos`, `emitted_total`,
    /// `anchor_token`, and DFlash2's sliding window stay synchronized with the trunk KV cache.
    pub fn advancePlainStep(
        self: *QuickDraftSession,
        root_token: u32,
        next_token: u32,
        end_tokens: []const i32,
        max_emit_tokens: ?usize,
    ) !quickdraft.SlotKvOp {
        const tree = quickdraft.TreeDraft.initRoot(@intCast(root_token));
        const pr = try self.packPreparedTree(&tree);
        errdefer self.abortRound(pr.round);
        const vr = try self.verifyGreedy(&pr, &.{next_token}, end_tokens, max_emit_tokens);
        return self.commitRound(pr.round, &vr, 0);
    }
};

test "spec_decode: QuickDraftSession drives quickdraft BatchDraftPool + MtpController + verifyGreedyWithOptions across 0..7 accepted" {
    const testing = std.testing;
    const alloc = testing.allocator;

    // Depth 2: 0, 1, 2 accepted + abort recovery
    {
        const sess = try QuickDraftSession.createMtp(alloc, 16, 32, 100, 2);
        defer sess.destroy();

        // 0 accepted
        const r0 = try sess.packLinearRound(100, &.{ 10, 20 });
        try testing.expectEqual(@as(usize, 3), r0.len);
        try testing.expectEqualSlices(u32, &.{ 100, 10, 20 }, r0.tokens_u32[0..r0.len]);
        const v0 = try sess.verifyGreedy(&r0, &.{ 99, 20, 30 }, &.{}, 32);
        try testing.expectEqual(@as(u32, 0), v0.accepted);
        try testing.expectEqual(@as(u32, 1), v0.k_commit);
        try testing.expectEqual(@as(u32, 99), v0.bonus_token);
        try testing.expectEqualSlices(u32, &.{99}, v0.emitted[0..v0.emitted_len]);
        const op0 = try sess.commitRound(r0.round, &v0, 2);
        try testing.expectEqual(@as(u32, 17), op0.kv_new_pos);

        // 1 accepted
        const r1 = try sess.packLinearRound(99, &.{ 10, 20 });
        const v1 = try sess.verifyGreedy(&r1, &.{ 10, 88, 30 }, &.{}, 31);
        try testing.expectEqual(@as(u32, 1), v1.accepted);
        try testing.expectEqual(@as(u32, 2), v1.k_commit);
        try testing.expectEqual(@as(u32, 88), v1.bonus_token);
        try testing.expectEqualSlices(u32, &.{ 10, 88 }, v1.emitted[0..v1.emitted_len]);
        const op1 = try sess.commitRound(r1.round, &v1, 2);
        try testing.expectEqual(@as(u32, 19), op1.kv_new_pos);

        // Abort recovery (simulated GPU verify failure before commit)
        const r_abort = try sess.packLinearRound(88, &.{ 10, 20 });
        sess.abortRound(r_abort.round);

        // 2 accepted
        const r2 = try sess.packLinearRound(88, &.{ 10, 20 });
        const v2 = try sess.verifyGreedy(&r2, &.{ 10, 20, 30 }, &.{}, 29);
        try testing.expectEqual(@as(u32, 2), v2.accepted);
        try testing.expectEqual(@as(u32, 3), v2.k_commit);
        try testing.expectEqual(@as(u32, 30), v2.bonus_token);
        try testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, v2.emitted[0..v2.emitted_len]);
        const op2 = try sess.commitRound(r2.round, &v2, 2);
        try testing.expectEqual(@as(u32, 22), op2.kv_new_pos);
        try testing.expect(!v2.raw.kv_compact_needed);
    }

    // Depth 7 (MAX_VERIFY_TOKENS = 8): 5 accepted, 7 accepted, and EOS stop mid-chain
    {
        const sess = try QuickDraftSession.createMtp(alloc, 32, 64, 5, 7);
        defer sess.destroy();

        const r5 = try sess.packLinearRound(5, &.{ 1, 2, 3, 4, 5, 6, 7 });
        const v5 = try sess.verifyGreedy(&r5, &.{ 1, 2, 3, 4, 5, 99, 7, 8 }, &.{}, 64);
        try testing.expectEqual(@as(u32, 5), v5.accepted);
        try testing.expectEqual(@as(u32, 6), v5.k_commit);
        try testing.expectEqual(@as(u32, 99), v5.bonus_token);
        _ = try sess.commitRound(r5.round, &v5, 7);

        const r7 = try sess.packLinearRound(99, &.{ 1, 2, 3, 4, 5, 6, 7 });
        const v7 = try sess.verifyGreedy(&r7, &.{ 1, 2, 3, 4, 5, 6, 7, 42 }, &.{}, 58);
        try testing.expectEqual(@as(u32, 7), v7.accepted);
        try testing.expectEqual(@as(u32, 8), v7.k_commit);
        try testing.expectEqual(@as(u32, 42), v7.bonus_token);
        _ = try sess.commitRound(r7.round, &v7, 7);

        // EOS on draft[1] stops cleanly without accepting past EOS
        const reos = try sess.packLinearRound(42, &.{ 11, 248046, 13 });
        const veos = try sess.verifyGreedy(&reos, &.{ 11, 248046, 13, 14 }, &.{248046}, 50);
        try testing.expect(veos.stopped_on_eos);
        try testing.expectEqual(@as(u32, 1), veos.accepted);
        try testing.expectEqual(@as(u32, 248046), veos.bonus_token);
    }
}

/// Whether `token` ends the text. A request has one list of end tokens, and every stop on the host is decided on it:
/// here, or in `quickdraft` for a round of drafts.
pub fn isEndToken(end_tokens: []const i32, token: u32) bool {
    const t = std.math.cast(i32, token) orelse return false;
    return std.mem.indexOfScalar(i32, end_tokens, t) != null;
}

/// Single private helper converting the host `u32` argmax slice into `quickdraft.verifyGreedyWithOptions`
/// and building `VerifiedRound`, shared by `QuickDraftSession.verifyGreedy` and `verifyLinearGreedy`.
fn verifyTreeGreedyCore(
    tree: *const quickdraft.TreeDraft,
    node_tokens_u32: []const u32,
    target_argmax: []const u32,
    end_tokens: []const i32,
    max_emit_tokens: ?usize,
) quickdraft.VerifyError!VerifiedRound {
    const m_len = node_tokens_u32.len;
    if (m_len == 0 or m_len > MAX_VERIFY_TOKENS or target_argmax.len < m_len) {
        return quickdraft.VerifyError.InvalidShape;
    }

    var tgt_i32: [MAX_VERIFY_TOKENS]i32 = @splat(0);
    for (0..m_len) |i| tgt_i32[i] = @intCast(target_argmax[i]);

    const vr = try quickdraft.verifyGreedyWithOptions(
        tree,
        tgt_i32[0..m_len],
        .{
            .eos_tokens = end_tokens,
            .max_emit_tokens = max_emit_tokens,
        },
    );
    var out: VerifiedRound = .{
        .raw = vr,
        .accepted = @intCast(vr.draftAcceptedCount()),
        .k_commit = @intCast(vr.kvCommitLen()),
        .bonus_token = @intCast(vr.bonus_token),
        .stopped_on_eos = vr.stopped_on_eos,
        .emitted_len = vr.emitted_len,
    };
    for (vr.acceptedNodes(), 0..) |node_idx, i| {
        out.accepted_path[i] = node_idx;
        out.committed_tokens[i] = node_tokens_u32[node_idx];
    }
    for (0..vr.emitted_len) |i| {
        out.emitted[i] = @intCast(vr.emitted_tokens[i]);
    }
    return out;
}

/// Single-owner stateless linear greedy verification wrapping `quickdraft.verifyGreedyWithOptions`.
/// Used by `MetalExecutor` (to check host vs GPU verdict agreement before keeping a lazy draft)
/// and tests, ensuring one owner for the greedy accept/EOS/bonus rule.
pub fn verifyLinearGreedy(
    root_token: u32,
    draft_tokens: []const u32,
    target_argmax: []const u32,
    end_tokens: []const i32,
) quickdraft.VerifyError!VerifiedRound {
    return verifyLinearGreedyUpTo(root_token, draft_tokens, target_argmax, end_tokens, null);
}

/// `verifyLinearGreedy` for a request that may give `max_emit_tokens` more tokens.
pub fn verifyLinearGreedyUpTo(
    root_token: u32,
    draft_tokens: []const u32,
    target_argmax: []const u32,
    end_tokens: []const i32,
    max_emit_tokens: ?usize,
) quickdraft.VerifyError!VerifiedRound {
    const m_len: usize = 1 + draft_tokens.len;
    if (draft_tokens.len == 0 or m_len > MAX_VERIFY_TOKENS or target_argmax.len < m_len) {
        return quickdraft.VerifyError.InvalidShape;
    }
    var d_i32: [MAX_DRAFT_TOKENS]i32 = @splat(0);
    var node_u32: [MAX_VERIFY_TOKENS]u32 = @splat(0);
    node_u32[0] = root_token;
    for (draft_tokens, 0..) |t, i| {
        d_i32[i] = @intCast(t);
        node_u32[1 + i] = t;
    }
    const tree = quickdraft.TreeDraft.fromLinearDraft(@intCast(root_token), d_i32[0..draft_tokens.len]) catch
        return quickdraft.VerifyError.InvalidShape;
    return verifyTreeGreedyCore(&tree, node_u32[0..m_len], target_argmax, end_tokens, max_emit_tokens);
}

test "spec_decode: DFlash2TapSpec capturesLayer honors layer_shift (+1 default vs 0)" {
    const testing = std.testing;
    var tap: DFlash2TapSpec = .{
        .num_taps = 5,
        .layer_shift = 1,
        .mode = .attn_mix,
        .max_rows = 2048,
    };
    const targets = [_]u32{ 19, 23, 27, 31, 35 };
    for (targets, 0..) |t, i| tap.target_layer_ids[i] = t;

    // Default shift=+1 (matching served plugin): [19,23,27,31,35] -> [20,24,28,32,36]
    try testing.expectEqual(@as(?usize, null), tap.capturesLayer(19));
    try testing.expectEqual(@as(?usize, 0), tap.capturesLayer(20));
    try testing.expectEqual(@as(?usize, 1), tap.capturesLayer(24));
    try testing.expectEqual(@as(?usize, 2), tap.capturesLayer(28));
    try testing.expectEqual(@as(?usize, 3), tap.capturesLayer(32));
    try testing.expectEqual(@as(?usize, 4), tap.capturesLayer(36));
    try testing.expectEqual(@as(?usize, null), tap.capturesLayer(35));

    // shift=0: exact layer IDs
    tap.layer_shift = 0;
    try testing.expectEqual(@as(?usize, 0), tap.capturesLayer(19));
    try testing.expectEqual(@as(?usize, null), tap.capturesLayer(20));
    try testing.expectEqual(@as(?usize, 4), tap.capturesLayer(35));
}

test "spec_decode: QuickDraftSession drives quickdraft DFlash2Controller (mask block, linear & tree verify, sliding-window eviction)" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const sess = try QuickDraftSession.createDFlash2(alloc, 12, 64, 500, .{
        .block_size = 8,
        .mask_token_id = 248077,
        .sliding_window = 16,
        .is_causal = false,
        .selector_top_k = 2,
        .max_tree_nodes = 8,
    });
    defer sess.destroy();

    // 1. Mask block construction: [anchor, mask x 7] at positions [12..19].
    var blk_toks: [8]u32 = @splat(0);
    var blk_pos: [8]i32 = @splat(0);
    const w = try sess.buildDFlash2MaskBlock(500, 8, &blk_toks, &blk_pos);
    try testing.expectEqual(@as(u16, 8), w);
    try testing.expectEqual(@as(u32, 500), blk_toks[0]);
    for (1..8) |i| {
        try testing.expectEqual(@as(u32, 248077), blk_toks[i]);
        try testing.expectEqual(@as(i32, @intCast(12 + i)), blk_pos[i]);
    }

    // 2. Linear chain verify (5 accepted, k_commit=6): cond_window grows from 12 -> 18, evicting 2 tokens.
    const r_lin = try sess.packLinearRound(500, &.{ 10, 20, 30, 40, 50, 60, 70 });
    try testing.expectEqual(@as(usize, 8), r_lin.len);
    const v_lin = try sess.verifyGreedy(&r_lin, &.{ 10, 20, 30, 40, 50, 999, 70, 80 }, &.{}, 64);
    try testing.expectEqual(@as(u32, 5), v_lin.accepted);
    try testing.expectEqual(@as(u32, 6), v_lin.k_commit);
    try testing.expectEqual(@as(u32, 999), v_lin.bonus_token);
    const op_lin = try sess.commitRound(r_lin.round, &v_lin, 7);
    try testing.expectEqual(@as(u32, 18), op_lin.kv_new_pos);
    try testing.expectEqual(@as(u32, 2), op_lin.cond_evicted_this_round);
    try testing.expectEqual(@as(u32, 2), op_lin.cond_window_start);
    try testing.expectEqual(@as(u32, 16), op_lin.cond_window_len);

    // 3. Best-first lattice tree (`top_k=2`, 3 draft steps, pairwise edge scores, `max_nodes=8`) + abort safety.
    const cand_toks = [_]u32{
        101, 102,
        201, 202,
        301, 302,
    };
    const cand_probs = [_]f32{
        0.65, 0.30,
        0.70, 0.25,
        0.80, 0.15,
    };
    const edges = [_]f32{
        0.4, 0.1, 0.2, 0.3,
        0.5, 0.0, 0.1, 0.2,
    };
    const r_abort = try sess.packDFlash2Candidates(999, 3, 2, &cand_toks, &cand_probs, &edges, 8);
    sess.abortRound(r_abort.round);

    const r_tree = try sess.packDFlash2Candidates(999, 3, 2, &cand_toks, &cand_probs, &edges, 8);
    try testing.expect(r_tree.len >= 4 and r_tree.len <= 8);
    try testing.expectEqual(@as(u32, 999), r_tree.tokens_u32[0]);
    var tgt: [MAX_VERIFY_TOKENS]u32 = @splat(777);
    for (1..r_tree.len) |ni| {
        const p: usize = @intCast(r_tree.tree.nodes[ni].parent.?);
        if (tgt[p] == 777) tgt[p] = r_tree.tokens_u32[ni];
    }
    const v_tree = try sess.verifyGreedy(&r_tree, tgt[0..r_tree.len], &.{}, 50);
    try testing.expect(v_tree.accepted >= 1);
    const op_tree = try sess.commitRound(r_tree.round, &v_tree, r_tree.len - 1);
    try testing.expectEqual(@as(u32, 18 + v_tree.k_commit), op_tree.kv_new_pos);
    try testing.expectEqual(@as(u32, 16), op_tree.cond_window_len);
}

test "spec_decode: #33 advancePlainStep keeps MTP and DFlash2 QuickDraftSession synced across n_draft == 0 fallbacks" {
    const testing = std.testing;
    const alloc = testing.allocator;

    // 1. MTP session: n_draft == 0 plain fallback followed by normal linear round.
    {
        const sess = try QuickDraftSession.createMtp(alloc, 10, 6, 100, 2);
        defer sess.destroy();

        const op_plain = try sess.advancePlainStep(100, 200, &.{999}, 6);
        try testing.expectEqual(@as(u32, 11), op_plain.kv_new_pos);
        try testing.expectEqual(@as(u16, 0), op_plain.accepted_drafts);
        try testing.expectEqual(@as(u16, 1), op_plain.emitted_len);
        const st1 = sess.pool.slotState(sess.handle).?;
        try testing.expectEqual(@as(u32, 11), st1.kv_pos);
        try testing.expectEqual(@as(u32, 1), st1.emitted_total);
        try testing.expectEqual(@as(i32, 200), st1.anchor_token);
        try testing.expectEqual(quickdraft.SlotState.ready, st1.state);

        const r_next = try sess.packLinearRound(200, &.{ 201, 202 });
        try testing.expectEqual(@as(i32, 11), r_next.positions[0]);
        const v_next = try sess.verifyGreedy(&r_next, &.{ 201, 202, 203 }, &.{999}, 5);
        const op_next = try sess.commitRound(r_next.round, &v_next, 2);
        try testing.expectEqual(@as(u32, 14), op_next.kv_new_pos);

        // Plain fallback hitting EOS transitions slot cleanly to .finished.
        const op_eos = try sess.advancePlainStep(203, 999, &.{999}, 2);
        try testing.expect(op_eos.finished);
        try testing.expectEqual(quickdraft.SlotState.finished, sess.pool.slotState(sess.handle).?.state);
    }

    // 2. DFlash2 session: n_draft == 0 plain fallback advances kv_pos, anchor, and sliding cond window.
    {
        const sess = try QuickDraftSession.createDFlash2(alloc, 15, 8, 500, .{
            .block_size = 8,
            .mask_token_id = 248077,
            .sliding_window = 16,
            .is_causal = false,
            .selector_top_k = 2,
            .max_tree_nodes = 8,
        });
        defer sess.destroy();

        const op_p1 = try sess.advancePlainStep(500, 501, &.{}, 8);
        try testing.expectEqual(@as(u32, 16), op_p1.kv_new_pos);
        try testing.expectEqual(@as(u32, 16), op_p1.cond_window_len);
        try testing.expectEqual(@as(u32, 0), op_p1.cond_evicted_this_round);

        const op_p2 = try sess.advancePlainStep(501, 502, &.{}, 7);
        try testing.expectEqual(@as(u32, 17), op_p2.kv_new_pos);
        try testing.expectEqual(@as(u32, 16), op_p2.cond_window_len);
        try testing.expectEqual(@as(u32, 1), op_p2.cond_evicted_this_round);

        // Subsequent tree round packs at exact kv_pos=17 and anchor=502 without InvalidState.
        var qd_tree = quickdraft.TreeDraft.initRoot(502);
        _ = try qd_tree.addChild(0, 503, 0.9);
        const r_tree = try sess.packTreeRound(&qd_tree);
        try testing.expectEqual(@as(i32, 17), r_tree.positions[0]);
        const v_tree = try sess.verifyGreedy(&r_tree, &.{ 503, 504 }, &.{}, 6);
        const op_tree = try sess.commitRound(r_tree.round, &v_tree, 1);
        try testing.expectEqual(@as(u32, 19), op_tree.kv_new_pos);
        try testing.expectEqual(@as(u32, 2), op_tree.cond_evicted_this_round);
    }
}

test "spec_decode: verifyGreedy honors EOS tokens past index 64 with zero truncation" {
    const testing = std.testing;
    const alloc = testing.allocator;

    var eos_100: [100]i32 = undefined;
    for (0..100) |i| eos_100[i] = @intCast(1000 + i);
    const target_eos: u32 = 1075; // index >= 64
    try testing.expect(isEndToken(&eos_100, target_eos));
    try testing.expect(!isEndToken(&eos_100, 999));
    try testing.expect(!isEndToken(&.{-1}, std.math.maxInt(u32)));

    const sess = try QuickDraftSession.createMtp(alloc, 10, 16, 10, 3);
    defer sess.destroy();
    const r = try sess.packLinearRound(10, &.{ 20, target_eos, 30 });
    const v = try sess.verifyGreedy(&r, &.{ 20, target_eos, 30, 40 }, &eos_100, 16);
    try testing.expect(v.stopped_on_eos);
    try testing.expectEqual(@as(u32, 1), v.accepted);
    try testing.expectEqual(target_eos, v.bonus_token);
    try testing.expectEqualSlices(u32, &.{ 20, target_eos }, v.emitted[0..v.emitted_len]);

    const v_lin = try verifyLinearGreedy(10, &.{ 20, target_eos, 30 }, &.{ 20, target_eos, 30, 40 }, &eos_100);
    try testing.expect(v_lin.stopped_on_eos);
    try testing.expectEqual(@as(u32, 1), v_lin.accepted);
    try testing.expectEqual(target_eos, v_lin.bonus_token);
}
