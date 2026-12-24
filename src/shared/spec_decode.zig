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
//!   3. `draftStep` and `verifyStep` are strictly READ-ONLY on live GPU slot state (GDN,
//!      Full-Attention KV/QSA, PLE, and drafter state).
//!   4. ONE single-owner `commitSpeculativeRound(slot, accepted, verified_tokens)` moves
//!      ALL 4 GPU subsystems atomically in one CommandBuffer — zero per-subsystem rewind.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
pub const quickdraft = @import("quickdraft");

pub const MAX_VERIFY_TOKENS: u32 = 8;
pub const MAX_DRAFT_TOKENS: u32 = MAX_VERIFY_TOKENS - 1;
pub const DrafterKind = quickdraft.DrafterKind;

/// Read-only capture buffers written during `verifyStep` (`2..MAX_VERIFY_TOKENS` rows)
/// and consumed exclusively by `commitSpeculativeRound`.
pub const VerifyCaptureState = struct {
    max_verify: u32 = MAX_VERIFY_TOKENS,
    active_len: u32 = 0,
    active_kv_pos: u32 = 0,
    active_tokens: [MAX_VERIFY_TOKENS]u32 = @splat(0),

    /// True iff `verifyStep` wrote full-accept final GDN states directly into
    /// `slot.gdn_states_alt` / `slot.gdn_conv_states_alt` (via `encodeVerify1Disp`),
    /// allowing `k_commit == active_len` to commit GDN via a zero-cost ping-pong flip.
    gdn_full_accept_valid: bool = false,

    /// Per-GDN-layer replay prework written by `encodeVerify1Disp`:
    ///   `pk`: `[MAX_VERIFY_TOKENS, hk(16), dk(128)] f32`
    ///   `pv`: `[MAX_VERIFY_TOKENS, hv(32), dv(128)] f32`
    ///   `pg`: `[MAX_VERIFY_TOKENS, hv(32), 2] f32`
    ///   `conv_in`: `[3 + MAX_VERIFY_TOKENS, qkv_dim(8192)] bf16`
    gdn_pk: []qs.Tensor = &.{},
    gdn_pv: []qs.Tensor = &.{},
    gdn_pg: []qs.Tensor = &.{},
    gdn_conv_in: []qs.Tensor = &.{},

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

    pub fn deinitSlices(self: *VerifyCaptureState, allocator: Allocator) void {
        if (self.gdn_pk.len > 0) allocator.free(self.gdn_pk);
        if (self.gdn_pv.len > 0) allocator.free(self.gdn_pv);
        if (self.gdn_pg.len > 0) allocator.free(self.gdn_pg);
        if (self.gdn_conv_in.len > 0) allocator.free(self.gdn_conv_in);
        if (self.attn_cand_k.len > 0) allocator.free(self.attn_cand_k);
        if (self.attn_cand_v.len > 0) allocator.free(self.attn_cand_v);
        if (self.attn_cand_kraw.len > 0) allocator.free(self.attn_cand_kraw);
        self.gdn_pk = &.{};
        self.gdn_pv = &.{};
        self.gdn_pg = &.{};
        self.gdn_conv_in = &.{};
        self.attn_cand_k = &.{};
        self.attn_cand_v = &.{};
        self.attn_cand_kraw = &.{};
        self.active_len = 0;
        self.gdn_full_accept_valid = false;
    }

    pub fn clearActive(self: *VerifyCaptureState) void {
        self.active_len = 0;
        self.active_kv_pos = 0;
        self.active_tokens = @splat(0);
        self.gdn_full_accept_valid = false;
    }
};

/// Per-slot GPU state owned by the in-checkpoint MTP drafter (supports any draft depth `1..MAX_DRAFT_TOKENS`).
pub const MtpSlotState = struct {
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

    pub fn reset(self: *MtpSlotState) void {
        self.qsa_nb_cached = 0;
        self.qsa_tail_len = 0;
        self.head_pos_base = -1;
        self.head_seq_offset = 0;
        self.last_pos = 0;
        self.has_last_stream = false;
        self.draft_pos0 = 0;
        self.draft_k0_valid = false;
    }
};

/// Packed linear/tree verification round owned by `quickdraft.BatchDraftPool`.
pub const PackedRound = struct {
    round: u32,
    tree: quickdraft.TreeDraft,
    tokens_u32: [MAX_VERIFY_TOKENS]u32 = @splat(0),
    positions: [MAX_VERIFY_TOKENS]i32 = @splat(0),
    len: usize = 0,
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
    /// Emitted tokens for this round (`draft[0..accepted] ++ [bonus_token]`, or truncated on EOS).
    emitted: [MAX_VERIFY_TOKENS]u32 = @splat(0),
    emitted_len: usize = 0,
};

/// Per-request speculative decoding session powered directly by `quickdraft`:
/// heap-pinned so `mtp_ctrl.attach(pool)` always holds a stable `&self.mtp_ctrl` pointer
/// (never a dangling stack address across return-by-value!).
pub const QuickDraftSession = struct {
    allocator: Allocator,
    pool: *quickdraft.BatchDraftPool,
    mtp_ctrl: quickdraft.MtpController,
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

        const mtp_ctrl = try quickdraft.MtpController.init(.{
            .num_heads = clamped_heads,
            .top_k = 1,
            .max_nodes = clamped_heads + 1,
            .min_branch_prob = 0.0,
            .log_prob_threshold = -1e9,
            .preorder_flatten = false,
        });
        self.* = .{
            .allocator = allocator,
            .pool = pool,
            .mtp_ctrl = mtp_ctrl,
            .handle = undefined,
            .tracker = quickdraft.AcceptanceTracker.init(0.2),
            .kind = .mtp,
        };
        try self.mtp_ctrl.attach(pool);
        errdefer self.mtp_ctrl.deinit();

        self.handle = try pool.registerSlot(
            initial_kv_pos,
            max_new_tokens,
            @intCast(anchor_token),
            .mtp,
        );
        return self;
    }

    pub fn destroy(self: *QuickDraftSession) void {
        _ = self.pool.removeSlot(self.handle) catch {};
        self.mtp_ctrl.deinit();
        self.pool.destroy();
        self.allocator.destroy(self);
    }

    /// Expands `[root_token, draft_tokens...]` into a `quickdraft.TreeDraft` via
    /// `MtpController.expandSequential` and packs it through `BatchDraftPool.packTrees`
    /// (`ready -> packed(round)`).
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
        try self.mtp_ctrl.expandSequential(
            @intCast(root_token),
            d_i32[0..draft_tokens.len],
            d_probs[0..draft_tokens.len],
            &tree,
        );

        const handles = [_]quickdraft.Handle{self.handle};
        const trees = [_]*const quickdraft.TreeDraft{&tree};
        var tok_i32: [MAX_VERIFY_TOKENS]i32 = @splat(0);
        var pos_i32: [MAX_VERIFY_TOKENS]i32 = @splat(0);
        var par_i32: [MAX_VERIFY_TOKENS]i32 = @splat(-1);
        const batch = try self.pool.packTrees(
            &handles,
            &trees,
            false,
            tok_i32[0..tree.len],
            pos_i32[0..tree.len],
            par_i32[0..tree.len],
        );

        var out: PackedRound = .{
            .round = batch.slot_rounds[0],
            .tree = tree,
            .len = tree.len,
        };
        for (0..tree.len) |i| {
            out.tokens_u32[i] = @intCast(tok_i32[i]);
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
        eos_tokens: []const u32,
        max_emit_tokens: ?usize,
    ) quickdraft.VerifyError!VerifiedRound {
        if (packed_round.len == 0 or packed_round.len > MAX_VERIFY_TOKENS) return quickdraft.VerifyError.InvalidShape;
        if (target_argmax.len < packed_round.len) return quickdraft.VerifyError.InvalidShape;

        var tgt_i32: [MAX_VERIFY_TOKENS]i32 = @splat(0);
        for (0..packed_round.len) |i| tgt_i32[i] = @intCast(target_argmax[i]);

        var eos_buf: [64]i32 = @splat(0);
        const n_eos = @min(eos_tokens.len, eos_buf.len);
        for (0..n_eos) |i| eos_buf[i] = @intCast(eos_tokens[i]);

        const vr = try quickdraft.verifyGreedyWithOptions(
            &packed_round.tree,
            tgt_i32[0..packed_round.len],
            .{
                .eos_tokens = eos_buf[0..n_eos],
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
        for (0..vr.emitted_len) |i| {
            out.emitted[i] = @intCast(vr.emitted_tokens[i]);
        }
        return out;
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
