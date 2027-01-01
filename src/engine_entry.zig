// SPDX-License-Identifier: Apache-2.0
//! Standalone `qs_engine_plugin_init_v2` C-ABI v2 Engine Entry Point for `libqwen4.dylib` (#896).
//!
//! Binary-compatible with `quicksilver/packages/quickengine/include/quickengine.h` (ABI v2,
//! verified via comptime 64-bit size assertions). Wraps `vtable.vtable` (`QsModelVtable` v3) in an
//! own-thread serving loop (`Threading.own_thread`) so `qsrv --engine qwen4` loads `libqwen4.dylib`
//! via copy-out `qs_engine_plugin_init_v2` with zero MLX dependency and zero plugin pointers
//! crossing the C ABI.

const std = @import("std");
const qe_abi = @import("quickengine_abi");
const engine_abi = qe_abi.engine_abi;
const ModelSlot = qe_abi.ModelSlot;
const lifecycle = @import("qslifecycle");
const quickbatch = @import("quickbatch");
const quickcache = @import("quickcache");
const route_mod = @import("route.zig");
const routes_mod = @import("routes/root.zig");

comptime {
    // Pin `route.MAX_CONCURRENT_LIMIT` to `quickbatch.MAX_BATCH_SIZE` so `route.zig` stays
    // dependency-free for `served_capture` / `qwen4-aot-metallib` without drifting.
    std.debug.assert(route_mod.MAX_CONCURRENT_LIMIT == quickbatch.MAX_BATCH_SIZE);
}
const vtable_mod = @import("vtable.zig");
const spec_decode = @import("shared/spec_decode.zig");
const spec_tree = @import("shared/spec_tree.zig");
const suppress = @import("shared/suppress.zig");
const gpu_token_ids = @import("shared/gpu_token_ids.zig");
const pack_fs = @import("shared/pack_fs.zig");
const ple_storage = @import("shared/ple_storage.zig");
const step_kernels = @import("shared/step_kernels.zig");
const step_lists = @import("shared/step_lists.zig");
const group_drafts_mod = @import("shared/group_drafts.zig");
const GroupDrafts = group_drafts_mod.GroupDrafts;

pub const engine_abi_version = engine_abi.version;
pub const no_token = engine_abi.no_token;
pub const MAX_TOP_LOGPROBS = engine_abi.MAX_TOP_LOGPROBS;
pub const MAX_SPEC_MODE_BYTES = engine_abi.MAX_SPEC_MODE_BYTES;
pub const MAX_TELEMETRY_JSON_BYTES = engine_abi.MAX_TELEMETRY_JSON_BYTES;
pub const MAX_EVENT_TOKENS = engine_abi.MAX_EVENT_TOKENS;
pub const MAX_FINISH_DETAILS_BYTES = engine_abi.MAX_FINISH_DETAILS_BYTES;
pub const MAX_INFO_STARTUP_BYTES = engine_abi.MAX_INFO_STARTUP_BYTES;
/// Initial capacity pre-reserved for the thread-safe submission inbox (grows dynamically;
/// waiting requests are never rejected by a fixed cap, only by memory/budget via `quickbatch`).
pub const INITIAL_INBOX_CAP: usize = 64;
/// Context ceiling above which concurrent prefill keeps full `prefill_chunk` instead of 2K interleaving
/// until long-context QSA/KV concurrent prefill work lands (`quicksilver-ai/qwen4#415`).
pub const LONG_CONTEXT_INTERLEAVE_GUARD: u32 = 262_144;
pub const MAX_TOOL_GATE_OPENER: usize = 256;
/// The longest `eos` list of a request. Every other list that a request copies is shorter than the context.
pub const MAX_REQUEST_EOS: usize = 1024;

pub const Span = engine_abi.Span;
pub const Str = engine_abi.Str;
pub const Verdict = engine_abi.Verdict;
pub const LogMsg = engine_abi.LogMsg;
pub const Progress = engine_abi.Progress;
pub const Report = engine_abi.Report;
pub const Host = engine_abi.Host;
pub const Open = engine_abi.Open;
pub const CacheHint = engine_abi.CacheHint;
pub const Memory = engine_abi.Memory;
pub const encodeStrTrunc = engine_abi.encodeStrTrunc;

pub const Caps = engine_abi.Caps;
pub const Threading = engine_abi.Threading;
pub const GrammarKind = engine_abi.GrammarKind;
pub const MediaKind = engine_abi.MediaKind;
pub const EventKind = engine_abi.EventKind;
pub const Reason = engine_abi.Reason;
pub const Action = engine_abi.Action;
pub const Info = engine_abi.Info;
pub const Bias = engine_abi.Bias;
pub const Sampling = engine_abi.Sampling;
pub const Grammar = engine_abi.Grammar;
pub const Think = engine_abi.Think;
pub const ToolGate = engine_abi.ToolGate;
pub const Media = engine_abi.Media;
pub const Request = engine_abi.Request;
pub const Logprob = engine_abi.Logprob;
pub const Stats = engine_abi.Stats;
pub const Event = engine_abi.Event;
pub const Sink = engine_abi.Sink;
pub const Status = engine_abi.Status;
pub const Bill = engine_abi.Bill;
pub const Engine = engine_abi.Engine;

// ── Own-Thread Serving Runtime Wrapping `vtable.vtable` ──────────────────────

const io = std.Io.Threaded.global_single_threaded.io();

fn nowNs() u64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

fn msSince(t0: u64) f32 {
    return @as(f32, @floatFromInt(nowNs() -| t0)) / 1.0e6;
}

const QueuedReq = struct {
    id: u64,
    /// Non-zero monotonic scheduler ID (`>= 1`) mapped 1-to-1 to `id` (allows client `id == 0`).
    sched_id: u64 = 0,
    sink: Sink,
    prompt: []u32,
    prompt_i32: []i32 = &.{},
    /// Every token that ends the text, from `endTokenList`. It is built once, at submit; every place that decides a
    /// stop reads this list, and none keeps a copy.
    end_tokens: []const i32,
    tool_gate_opener: []u32 = &.{},
    tool_gate_think_end: u32 = no_token,
    max_tokens: u32,
    logprobs: u8 = 0,
    prompt_logprobs: bool = false,
    no_drafts: bool = false,
    background: bool = false,
    sampling: Sampling,
    cache: CacheHint,
    cancelled: std.atomic.Value(bool) = .init(false),
    owns_allocations: bool = true,
};

const PendingMtpDraft = struct {
    tokens: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0),
    len: u32 = 0,
    root_token: u32 = 0,
    /// The time of the commit that made these drafts, a part of their round.
    commit_ms: f32 = 0,
};

const PendingMtpVerified = struct {
    tokens: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0),
    verify_argmax: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
    len: u32 = 0,
    root_token: u32 = 0,
};

const SoloSpecState = struct {
    qd_sess: *spec_decode.QuickDraftSession,
    round_sess_opt: ?spec_decode.quickdraft.RoundSession = null,
    drafter_kind: spec_decode.DrafterKind,
    has_df2_tree: bool,
    cur_root: u32,
    acc_hist: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
    depth_hist: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
    tot_draft_ns: u64 = 0,
    tot_verify_ns: u64 = 0,
    tot_verify_gpu_ms: f64 = 0,
    tot_verify_cpu_ns: u64 = 0,
    tot_vis_rows: u64 = 0,
    tot_chain_ns: u64 = 0,
    tot_commit_ns: u64 = 0,
    fused_commit_draft_rounds: u64 = 0,
    fused_mtp_verify_consumed_rounds: u64 = 0,
    copy_rounds: u64 = 0,
    df2_1sync_rounds: u64 = 0,
    spec_rounds: u64 = 0,
    trace_rounds: bool = false,
    forced_toks: std.ArrayList(u32) = .empty,
    tf_idx: usize = 0,
    is_pure_greedy: bool = false,
    use_chained_greedy: bool = false,
    use_selector_tree: bool = false,
    is_stochastic_spec: bool = false,
    use_gpu_topk_spec: bool = false,
    ple_wait_before: u64 = 0,
    lazy_before: @TypeOf(vtable_mod.mtpLazyStats(@as(*anyopaque, undefined))) = .{ .built = 0, .kept = 0, .boundary_refused = 0 },
    next_tree_opt: ?spec_tree.SpecTree = null,
    next_mtp_draft_opt: ?PendingMtpDraft = null,
    next_mtp_verified_opt: ?PendingMtpVerified = null,
    next_rs_plan_opt: ?spec_decode.quickdraft.RoundPlan = null,

    fn deinit(self: *SoloSpecState, alloc: std.mem.Allocator) void {
        self.forced_toks.deinit(alloc);
        if (self.round_sess_opt) |*rs| rs.deinit();
        self.qd_sess.destroy();
    }
};

const SpecRoundStatus = union(enum) {
    continued,
    finished: Reason,
    failed: Verdict,
};

const ActiveLane = struct {
    active: bool = false,
    req: *QueuedReq = undefined,
    slot_handle: quickbatch.Handle = quickbatch.Handle.invalid,
    seq: quickcache.SeqHandle = quickcache.SeqHandle.invalid,
    gpu_slot: u32 = 0,
    cached: u32 = 0,
    eff_cache: CacheHint = .{},
    stats: Stats = .{},
    ple_before: ple_storage.PleCacheStats = .{},
    t_pf_start: u64 = 0,
    t_dec_start: u64 = 0,
    prefill_done: bool = false,
    kv_pos: u32 = 0,
    emitted: u32 = 0,
    next_tok: u32 = 0,
    /// The first token, if the last prompt step already picked it on the GPU.
    gpu_first_tok: ?u32 = null,
    req_seed: u64 = 0,
    tg_state: ToolGateState = .{},
    prompt_logprobs_active: bool = false,
    dump_active: bool = false,
    dump_start_size: u64 = 0,
    dump_complete: bool = false,
    dump_rolled_back: bool = false,
    dump_saw_final_row: bool = false,
    dump_last_buf: ?[]f32 = null,
    use_spec: bool = false,
    spec_active: bool = false,
    /// The drafter follows this request, so that it can draft in a group. Once off, it stays off until the end.
    /// Whether it really can is `vtable.mayDraft`.
    keeps_rings: bool = false,
    /// The drafts after `next_tok` for the next round of a group. They hold while `kv_pos` is `drafts_at`.
    drafts: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0),
    draft_count: u32 = 0,
    drafts_at: u32 = 0,
    /// True when the drafts currently stored at `drafts_at` came from prompt/history copy lookup (zero GPU draft).
    drafts_from_copy: bool = false,
    /// Per-lane 4-gram suffix index for group copy drafts (`quickdraft.SuffixIndex`, lazily flushed off TTFT).
    copy_lookup: ?spec_decode.quickdraft.SuffixIndex = null,
    /// Exact `kv_pos` reflected in `copy_lookup` (`copy_lookup_kv == kv_pos` invariant prevents double-append or drift).
    copy_lookup_kv: u32 = 0,
    /// Number of group verify rounds that used prompt/history copy drafts on this lane.
    group_copy_rounds: u64 = 0,
    /// Rounds in a group that drafts, by the rows that each request was asked for.
    group_rounds: [GROUP_ROWS + 1]u32 = @splat(0),
    has_df2_tree: bool = false,
    spec_drafter_kind: spec_decode.DrafterKind = .mtp,
    df2_win: usize = 0,
    solo_spec: ?SoloSpecState = null,
    can_pipe_plain: bool = false,
    pipe_inflight: u32 = 0,
    plain_dec_gpu_ns: u64 = 0,
    plain_sample_cpu_ns: u64 = 0,
    plain_steps: u64 = 0,
    plain_pipelined_steps: u64 = 0,
    plain_discarded_steps: u64 = 0,
    plain_decode_tokens: u32 = 0,
    batched_decode_tokens: u32 = 0,
    decode_steps_by_batch: [BatchSizes.COUNT]u32 = @splat(0),
    batch_gpu_ms_sum: [BatchSizes.COUNT]f64 = @splat(0.0),
    batch_host_ms_sum: [BatchSizes.COUNT]f64 = @splat(0.0),
    cpu_sample_steps: u32 = 0,
    draft_steps: u32 = 0,
    spec_disabled_concurrency: bool = false,
    max_batch_seen: u32 = 1,
    logged_ple_summary: bool = false,
    /// True while this lane is included in an async submitted batched decode CB.
    in_flight_batch: bool = false,
    /// Deferred finish recorded by `flushPendingEmits`; executed exclusively by `sweepFinishedLanes`.
    pending_finish: ?PendingFinish = null,
    /// Per-request prefill chunk sizes logged next to `decode_steps=` for adaptive prompt-piece tracing.
    prefill_chunks: [16]u32 = @splat(0),
    prefill_chunk_count: u8 = 0,
    prefill_chunk_overflow: u32 = 0,
};

const PendingFinish = struct {
    reason: Reason,
    verdict: Verdict = Verdict.ok,
    keep_turn: bool = false,
    already_ended_in_sched: bool = false,
};

/// The places of the statistics by the number of requests in a step: one for each number up to 16, then one for 17 to 32,
/// 33 to 64 and so on.
const BatchSizes = struct {
    const SINGLE = 16;
    const COUNT = of(step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS) + 1;

    fn of(requests: usize) usize {
        if (requests <= SINGLE) return requests;
        return SINGLE + @as(usize, std.math.log2_int_ceil(usize, requests)) - std.math.log2_int(usize, SINGLE);
    }

    fn print(buf: []u8, place: usize) []const u8 {
        if (place <= SINGLE) return std.fmt.bufPrint(buf, "{d}", .{place}) catch unreachable;
        const below = @as(usize, SINGLE) << @intCast(place - SINGLE - 1);
        return std.fmt.bufPrint(buf, "{d}-{d}", .{ below + 1, 2 * below }) catch unreachable;
    }
};

/// The most rows, and so the most tokens, of a request in one round of a group.
const GROUP_ROWS = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS;

/// A round of a group whose requests can all draft.
const DraftRound = struct {
    requests: u32,
    /// What each request is asked for: its next token and `rows - 1` drafts.
    rows: u32,
    /// The time from the choice of `rows` until the step: the commits of the last round and the drafts of this one.
    lead_ns: u64 = 0,
};

const PendingEmit = struct {
    lane_idx: u32,
    req: *QueuedReq,
    toks: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
    n_toks: u32 = 0,
    has_lp: bool = false,
    lp: Logprob = undefined,
    finish_reason: ?Reason = null,
    finish_verdict: Verdict = Verdict.ok,
    keep_turn: bool = false,
    already_ended_in_sched: bool = false,
};

/// The end tokens of a request, then those of the model that it does not name itself. `submit` has checked the
/// request's. A model's that does not fit `i32` is left out: no step can produce it.
fn endTokenList(allocator: std.mem.Allocator, own: []const u32, model: []const u32) error{OutOfMemory}![]const i32 {
    var list = try std.ArrayList(i32).initCapacity(allocator, own.len + model.len);
    errdefer list.deinit(allocator);
    for (own) |t| list.appendAssumeCapacity(@intCast(t));
    for (model) |t| {
        const id = std.math.cast(i32, t) orelse continue;
        if (!spec_decode.isEndToken(list.items, t)) list.appendAssumeCapacity(id);
    }
    return list.toOwnedSlice(allocator);
}

/// Per-request decode-time `Request.tool_gate` state machine (#87).
/// Forces `opener[0..opener.len]` starting at token 0 when `think_end == no_token`,
/// or immediately after `think_end` is emitted when `think_end != no_token`.
/// Host callers must pass `think_end == no_token` whenever thinking is disabled or
/// `</think>` already appears in the prompt; otherwise `think_end` will not be emitted
/// during decode and the gate will never trigger.
/// Zero-cost when `opener.len == 0`.
pub const ToolGateState = struct {
    opener: []const u32 = &.{},
    think_end: u32 = no_token,
    index: usize = 0,
    triggered: bool = false,

    pub const SpecVerdictEffect = enum { none, armed, truncated };

    pub fn init(opener: []const u32, think_end: u32) ToolGateState {
        return .{
            .opener = opener,
            .think_end = think_end,
            .index = 0,
            .triggered = opener.len > 0 and think_end == no_token,
        };
    }

    pub inline fn isForcing(self: *const ToolGateState) bool {
        return self.triggered and self.index < self.opener.len;
    }

    pub inline fn waitingForThinkEnd(self: *const ToolGateState) bool {
        return self.opener.len > 0 and !self.triggered and self.think_end != no_token;
    }

    /// Returns the next forced opener token when forcing; otherwise returns `sampled`
    /// and arms the opener for the next decode step if `sampled == think_end`.
    pub fn apply(self: *ToolGateState, sampled: u32) u32 {
        if (self.isForcing()) {
            const tok = self.opener[self.index];
            self.index += 1;
            return tok;
        }
        if (self.waitingForThinkEnd() and sampled == self.think_end) {
            self.triggered = true;
        }
        return sampled;
    }

    /// Scans `verdict.emitted[0..emit_cnt]` for `think_end` when waiting for `think_end`.
    /// If `think_end` occurs before the end of the round, truncates `verdict` (and `verdict.raw`,
    /// including `terminal_node` and `kv_compact_needed`) immediately after `think_end` BEFORE
    /// `commitSpeculativeTree` and `qd_sess.commitRound` so KV cache and drafter state never
    /// advance past `think_end`. Arms `triggered = true`.
    pub fn applyToSpeculativeVerdict(
        self: *ToolGateState,
        verdict: *spec_decode.VerifiedRound,
        emit_cnt: usize,
    ) SpecVerdictEffect {
        if (!self.waitingForThinkEnd()) return .none;
        const limit = @min(emit_cnt, verdict.emitted_len);
        for (0..limit) |k| {
            if (verdict.emitted[k] == self.think_end) {
                const keep: usize = k + 1;
                var effect: SpecVerdictEffect = .armed;
                if (keep < verdict.emitted_len) {
                    const k_commit: u32 = @intCast(keep);
                    const bonus: u32 = verdict.emitted[k];
                    verdict.accepted = k_commit - 1;
                    verdict.k_commit = k_commit;
                    verdict.bonus_token = bonus;
                    verdict.stopped_on_eos = false;
                    verdict.emitted_len = keep;
                    verdict.raw.accepted_nodes_len = keep;
                    verdict.raw.emitted_len = keep;
                    verdict.raw.terminal_node = verdict.raw.accepted_nodes[keep - 1];
                    verdict.raw.kv_compact_needed = !verdict.isSequentialPrefix();
                    verdict.raw.bonus_token = @intCast(bonus);
                    verdict.raw.stopped_on_eos = false;
                    effect = .truncated;
                }
                self.triggered = true;
                return effect;
            }
        }
        return .none;
    }
};

/// Held from an open until the end of its close (quicksilver#1627).
var g_model_slot: ModelSlot = .{};

const PendingGroupCommitItem = struct {
    sidx: u32 = 0,
    gpu_slot: u32 = 0,
    accepted: u32 = 0,
    k_commit: u32 = 0,
    verified_tokens: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
    accepted_path: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0),
};

/// A request of a group step whose drafts the target has checked.
const CheckedDrafts = struct { sidx: u32, verdict: spec_decode.VerifiedRound, emit_cnt: u32, finish: ?Reason };

/// Host lists for the drafts of several requests, with one entry for each.
const DraftLists = struct {
    sidx: []u32,
    slots: []u32,
    anchors: []u32,
    drafts: [][spec_decode.MAX_DRAFT_TOKENS]u32,
    lens: []u32,
};

pub const Qwen4EngineRuntime = struct {
    allocator: std.mem.Allocator,
    model_handle: *anyopaque,
    model_info: vtable_mod.QsModelInfo,
    model_suppress_mask: ?[]const bool = null,
    internal_max_draft_tokens: u32 = 0,
    internal_max_copy_draft_tokens: u32 = 0,
    host: Host,
    caps: Caps,

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    inbox_submit: std.ArrayListUnmanaged(*QueuedReq) = .empty,
    /// All currently live requests (in `inbox_submit`, `Scheduler.pending`, or `lanes`), guarded by `mu`
    /// so duplicate-ID detection, `cancel`, `refuseNewWork`, and `status` are race-free.
    live_reqs: std.ArrayListUnmanaged(*QueuedReq) = .empty,
    next_sched_id: u64 = 1,
    closing: bool = false,
    trim_pending: bool = false,
    trim_done: bool = false,
    trim_freed_bytes: u64 = 0,
    running_cnt: u32 = 0,
    waiting_cnt: u32 = 0,
    decode_tps: f64 = 0.0,
    prefill_tps: f64 = 0.0,
    worker: std.Thread = undefined,
    worker_tid: std.atomic.Value(u64) = .init(0),
    gate: lifecycle.KillableRef = .{},
    /// Only `EngineHandles` changes these two.
    worker_finishes_close: bool = false,
    handle: ?lifecycle.Handle = null,

    /// Worker-owned scheduling & per-slot execution state (`quickbatch.Scheduler` borrows `Engine.ledger`).
    scheduler: ?quickbatch.Scheduler = null,
    scheduler_faulted: bool = false,
    has_pool_blocks: bool = false,
    /// Monotonic counter bumped under `mu` whenever `cancel()` marks a live (pending/active)
    /// request cancelled so `workerMain` wakes even when `active_lane_count == 0` (W1).
    cancel_epoch: u64 = 0,
    seen_cancel_epoch: u64 = 0,
    pending_reqs: std.AutoHashMapUnmanaged(u64, *QueuedReq) = .empty,
    /// Dynamically sized to `effective_conc` (memory-fitted `num_pages`, up to 65,534 under ABI 6).
    lanes: []ActiveLane = &.{},
    active_lane_count: u32 = 0,
    /// Batched F32 logits staging: a row for each request of the largest step, never `effective_conc * vocab`.
    batch_logits_flat: []f32 = &.{},
    /// Pre-allocated per-step arrays sized to `effective_conc` (zero per-step allocations).
    step_slot_indices: []u32 = &.{},
    step_gpu_slots: []u32 = &.{},
    step_input_toks: []u32 = &.{},
    admitted_buf: []quickbatch.Handle = &.{},
    drain_scratch: std.ArrayListUnmanaged(*QueuedReq) = .empty,
    cancel_id_scratch: std.ArrayListUnmanaged(u64) = .empty,
    /// The `GroupLists` and `DraftLists` of the group that runs. Each group starts with an empty one.
    group_work: std.heap.ArenaAllocator = .init(std.heap.smp_allocator),
    /// Submit-before-stream staged tokens/finish events flushed while the next GPU batch runs. As many as the largest
    /// step has requests.
    pending_emits: []PendingEmit = &.{},
    pending_emit_count: usize = 0,
    group_drafts: GroupDrafts = .{},
    /// The next round, chosen at the end of the last one.
    next_round: ?DraftRound = null,
    /// Round `N-1` GPU commits deferred so Round `N` fuses Commit + Draft + Verify into 1 CB / 1 wait.
    /// A part of `group_commits`.
    pending_group_commit: ?[]const PendingGroupCommitItem = null,
    /// As many as `pending_emits`.
    group_commits: []PendingGroupCommitItem = &.{},
    /// The next three are only for `flushPendingGroupCommit`.
    group_commit_specs: []vtable_mod.GroupCommitSpec = &.{},
    group_commit_lanes: []u32 = &.{},
    group_commit_refused: []?Verdict = &.{},
    /// `concurrentDemand` at the start of the step that runs. Between steps there is no limit.
    step_demand: u32 = std.math.maxInt(u32),
    /// Logs batched-draft fallback to per-lane drafting at most once per engine lifetime (N4).
    batched_draft_fallback_logged: bool = false,
    /// Cached once at `initScheduler` to avoid per-step `getenv` (N4).
    cached_use_plugin_table: bool = true,
    cached_ragged_pad: bool = true,
    cached_plugin_widths: [group_drafts_mod.PluginGroupDepths.NUM_BUCKETS]u32 = .{ 4, 4, 4, 4, 4, 4, 4, 2 },

    sampler_scratch: SamplerScratch = .{},
    prompt_logits_dump_path: ?[]u8 = null,
    dump_poisoned: bool = false,
    copy_trace: bool = false,
    last_fused_commit_draft_rounds: std.atomic.Value(u64) = .init(0),
    last_fused_mtp_verify_consumed_rounds: std.atomic.Value(u64) = .init(0),
    last_copy_rounds: std.atomic.Value(u64) = .init(0),
    last_df2_1sync_rounds: std.atomic.Value(u64) = .init(0),
    disable_df2_1sync_for_test: std.atomic.Value(bool) = .init(false),
    last_plain_pipelined_steps: std.atomic.Value(u64) = .init(0),
    last_plain_discarded_steps: std.atomic.Value(u64) = .init(0),
    batched_decode_steps: std.atomic.Value(u64) = .init(0),
    batched_cpu_sample_steps: std.atomic.Value(u64) = .init(0),
    max_observed_batch_size: std.atomic.Value(u32) = .init(0),
    spec_disabled_concurrency_count: std.atomic.Value(u64) = .init(0),
    decode_steps_by_batch: [BatchSizes.COUNT]std.atomic.Value(u64) = @splat(.init(0)),
    finished_rec_ring: [16]FinishedReqRecord = @splat(.{}),
    finished_rec_pos: usize = 0,
    test_before_commit_hook: ?TestBeforeCommitHook = null,
    test_before_commit_ctx: ?*anyopaque = null,
    test_drafts_hook: ?TestDraftsHook = null,
    test_drafts_ctx: *anyopaque = undefined,
    test_prefill_all_logits_hook: ?TestPrefillAllLogitsHook = null,
    test_prefill_all_logits_ctx: ?*anyopaque = null,
    test_leave_gdn_rounds_hook: ?TestLeaveGdnRoundsHook = null,
    test_leave_gdn_rounds_ctx: ?*anyopaque = null,
    test_group_call_hook: ?TestGroupCallHook = null,
    test_group_call_ctx: *anyopaque = undefined,
    test_idle_hook: ?TestIdleHook = null,
    test_idle_hook_ctx: ?*anyopaque = null,
    test_idle_hook_done: bool = false,
    test_idle_hook_ran: bool = false,
    test_idle_waiters: u32 = 0,

    /// Changes the drafts of request `req_id` for a round of a group. Its answer has `emitted` tokens so far.
    pub const TestDraftsHook = *const fn (ctx: *anyopaque, req_id: u64, emitted: u32, drafts: []u32) void;
    pub const TestBeforeCommitHook = *const fn (ctx: ?*anyopaque, req_id: u64) void;
    pub const TestPrefillAllLogitsHook = *const fn (
        ctx: ?*anyopaque,
        tokens: []const u32,
        row_sink: vtable_mod.PromptLogitsSink,
    ) Verdict;
    pub const TestLeaveGdnRoundsHook = *const fn (
        ctx: ?*anyopaque,
        gpu_slots: []const u32,
    ) Verdict;
    /// A call for several requests: a step, a step that also commits the last round and drafts, or a commit.
    pub const GroupCall = enum { step, commit_and_step, commit };
    /// Runs on the engine's thread just before a call for the requests in `slots`. It may damage one of them.
    pub const TestGroupCallHook = *const fn (ctx: *anyopaque, call: GroupCall, model: *anyopaque, slots: []const u32) void;

    fn beforeGroupCall(self: *Qwen4EngineRuntime, call: GroupCall, slots: []const u32) void {
        if (comptime !@import("builtin").is_test) return;
        const hook = self.test_group_call_hook orelse return;
        if (vtable_mod.hasMetalGpu(self.model_handle)) hook(self.test_group_call_ctx, call, self.model_handle, slots);
    }

    fn mapDumpOpenError(err: anyerror) Verdict {
        return switch (err) {
            error.FileNotEmpty => Verdict.refuse(.failed, "prompt_logits_dump path already exists and is non-empty"),
            error.ModeTooWide => Verdict.refuse(.failed, "prompt_logits_dump path permissions exceed 0600"),
            error.IsSymlink => Verdict.refuse(.failed, "prompt_logits_dump path refuses symlink"),
            error.NotRegular => Verdict.refuse(.failed, "prompt_logits_dump path must be a regular file"),
            else => Verdict.refuse(.failed, "failed to open prompt_logits_dump path"),
        };
    }

    pub fn validateDumpPathAtOpen(alloc: std.mem.Allocator, path: []const u8) Verdict {
        pack_fs.validatePromptLogitsDumpPath(alloc, path) catch |err| return mapDumpOpenError(err);
        return Verdict.ok;
    }

    fn rollbackDumpFile(self: *Qwen4EngineRuntime, start_size: u64) void {
        const dp = self.prompt_logits_dump_path orelse return;
        pack_fs.truncatePromptLogitsDump(self.allocator, dp, start_size) catch |err| {
            self.dump_poisoned = true;
            var msg_buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(
                &msg_buf,
                "prompt_logits_dump rollback truncate failed ({s}); refusing further dump requests",
                .{@errorName(err)},
            ) catch "prompt_logits_dump rollback truncate failed; refusing further dump requests";
            const lm = LogMsg.from(2, msg);
            self.host.log(self.host.ctx, &lm);
        };
    }

    pub const SamplerCand = struct {
        tok: u32,
        logit: f32,
        weight: f64,
    };

    pub const SamplerScratch = struct {
        cands: std.ArrayList(SamplerCand) = .empty,
        weights: std.ArrayList(f64) = .empty,

        pub fn deinit(self: *SamplerScratch, allocator: std.mem.Allocator) void {
            self.cands.deinit(allocator);
            self.weights.deinit(allocator);
        }
    };

    /// Without room for the note, the line stays as it is: `conc=` shows the number, and the log has the note too.
    pub fn formatConcurrencyClampStartup(base: []const u8, requested_conc: u32, effective_conc: u32) [MAX_INFO_STARTUP_BYTES]u8 {
        if (requested_conc <= effective_conc) return encodeStrTrunc(MAX_INFO_STARTUP_BYTES, base);
        var buf: [MAX_INFO_STARTUP_BYTES]u8 = undefined;
        const combined = if (effective_conc == 1)
            std.fmt.bufPrint(
                &buf,
                "{s} (requested max_concurrent={d}: this engine runs 1 request at a time and queues waiting requests)",
                .{ base, requested_conc },
            ) catch std.fmt.bufPrint(&buf, "{s} (requested conc={d} -> 1)", .{ base, requested_conc }) catch base
        else
            std.fmt.bufPrint(
                &buf,
                "{s} (requested max_concurrent={d}: fitted to {d} by memory)",
                .{ base, requested_conc, effective_conc },
            ) catch std.fmt.bufPrint(&buf, "{s} (requested conc={d} -> {d})", .{ base, requested_conc, effective_conc }) catch base;
        return encodeStrTrunc(MAX_INFO_STARTUP_BYTES, combined);
    }

    pub fn buildSchedulerConfig(
        effective_conc: u32,
        prefill_chunk: u32,
        internal_max_draft: u32,
        ledger_cfg: quickcache.LedgerConfig,
        memory_budget_bytes: u64,
        interleave: route_mod.PrefillInterleave,
    ) quickbatch.SchedulerConfig {
        const eff_chunk: u32 = @max(prefill_chunk, 1);
        const interleave_chunk: u32 = if (interleave == .burst or ledger_cfg.page_size > LONG_CONTEXT_INTERLEAVE_GUARD)
            eff_chunk
        else
            @min(eff_chunk, 2048);
        return .{
            .max_batch_size = @intCast(effective_conc),
            .max_draft_tokens = @intCast(internal_max_draft),
            .batch_spec_max_slots = 1,
            .decode_share_bps = 2500,
            .total_kv_pages = ledger_cfg.num_pages,
            .page_size = ledger_cfg.page_size,
            .max_prefill_chunk_tokens = eff_chunk,
            .interleave_prefill_chunk_tokens = interleave_chunk,
            .interleave_decode_rounds = 1,
            .max_interleave_decode_rounds = 8,
            .interleave_min_pause_ms = 150,
            .interleave_max_pause_ms = 1000,
            .bytes_per_page = ledger_cfg.bytes_per_page,
            .memory_budget_bytes = memory_budget_bytes,
            .state_kinds = ledger_cfg.state_kinds,
        };
    }

    /// The only place that reports a prompt step. The report gives running answers their share of the time; without it
    /// they get one decode step. `burst` gives the share only inside a prompt, not between two prompts. Its pieces
    /// have one fixed size, so the scheduler does not need the time for their size.
    fn recordPromptStep(sched: *quickbatch.Scheduler, interleave: route_mod.PrefillInterleave, plan: *const quickbatch.StepPlan, tokens: u32, elapsed_ns: u64) void {
        if (tokens == 0) return;
        if (interleave == .burst) {
            for (plan.slice()) |item| {
                if (item.flags & quickbatch.scheduler.STEP_ITEM_FLAG_LAST_PREFILL_CHUNK == 0) break;
            } else return;
        }
        sched.recordStepDuration(.prefill_chunk, tokens, elapsed_ns);
    }

    fn setSchedulerReadyPlaces(self: *Qwen4EngineRuntime, places: u32, site: []const u8) void {
        const sched = if (self.scheduler) |*s| s else return;
        sched.setReadyPlaces(places) catch |err| {
            self.scheduler_faulted = true;
            var msg_buf: [192]u8 = undefined;
            const msg = std.fmt.bufPrint(&msg_buf, "qwen4 setReadyPlaces({d}) failed at {s}: {s}", .{ places, site, @errorName(err) }) catch "qwen4 setReadyPlaces failed";
            const lm = LogMsg.from(2, msg);
            self.host.log(self.host.ctx, &lm);
        };
    }

    /// Host lists of one group of `stepBatchedDecodePlan`, with one entry for each request.
    const GroupLists = struct {
        sidx: []u32,
        gpu: []u32,
        tok: []u32,
        samplings: []Sampling,
        logprobs: []u32,
        rows: []u32,
        orig_w: []u32,
        first: []u32,
        /// A copied draft can be longer than `GROUP_ROWS`.
        row_toks: [][spec_decode.MAX_VERIFY_TOKENS]u32,
        trees: []spec_tree.SpecTree,
        tk_vals: [][MAX_GPU_TOPK]f32,
        tk_ids: [][MAX_GPU_TOPK]i32,
        checked: []CheckedDrafts,
        commits: []vtable_mod.GroupCommitSpec,
        /// The lanes of `commits`.
        commit_lanes: []u32,
        next_copy_filled: []bool,
        /// Why a request cannot take part in the last call.
        refused: []?Verdict,
    };

    /// `group_requests`: the most requests of a step.
    fn ensureLaneStorage(self: *Qwen4EngineRuntime, effective_conc: u32, group_requests: u32) error{OutOfMemory}!void {
        const cap: usize = @max(@as(usize, effective_conc), 1);
        if (self.lanes.len >= cap) return;
        const lanes = try self.allocator.alloc(ActiveLane, cap);
        errdefer self.allocator.free(lanes);
        @memset(lanes, .{});
        const s_idx = try self.allocator.alloc(u32, cap);
        errdefer self.allocator.free(s_idx);
        const g_idx = try self.allocator.alloc(u32, cap);
        errdefer self.allocator.free(g_idx);
        const i_tok = try self.allocator.alloc(u32, cap);
        errdefer self.allocator.free(i_tok);
        const adm = try self.allocator.alloc(quickbatch.Handle, cap);
        errdefer self.allocator.free(adm);
        const in_group = @min(cap, group_requests);
        const emits = try self.allocator.alloc(PendingEmit, in_group);
        errdefer self.allocator.free(emits);
        const commits = try self.allocator.alloc(PendingGroupCommitItem, in_group);
        errdefer self.allocator.free(commits);
        const specs = try self.allocator.alloc(vtable_mod.GroupCommitSpec, in_group);
        errdefer self.allocator.free(specs);
        const commit_lanes = try self.allocator.alloc(u32, in_group);
        errdefer self.allocator.free(commit_lanes);
        const refused = try self.allocator.alloc(?Verdict, in_group);

        self.allocator.free(self.pending_emits);
        self.allocator.free(self.group_commits);
        self.allocator.free(self.group_commit_specs);
        self.allocator.free(self.group_commit_lanes);
        self.allocator.free(self.group_commit_refused);
        self.pending_emits = emits;
        self.group_commits = commits;
        self.group_commit_specs = specs;
        self.group_commit_lanes = commit_lanes;
        self.group_commit_refused = refused;
        if (self.lanes.len > 0) self.allocator.free(self.lanes);
        if (self.step_slot_indices.len > 0) self.allocator.free(self.step_slot_indices);
        if (self.step_gpu_slots.len > 0) self.allocator.free(self.step_gpu_slots);
        if (self.step_input_toks.len > 0) self.allocator.free(self.step_input_toks);
        if (self.admitted_buf.len > 0) self.allocator.free(self.admitted_buf);
        self.lanes = lanes;
        self.step_slot_indices = s_idx;
        self.step_gpu_slots = g_idx;
        self.step_input_toks = i_tok;
        self.admitted_buf = adm;
    }

    fn freeLaneStorage(self: *Qwen4EngineRuntime) void {
        if (self.lanes.len > 0) {
            self.allocator.free(self.lanes);
            self.lanes = &.{};
        }
        if (self.step_slot_indices.len > 0) {
            self.allocator.free(self.step_slot_indices);
            self.step_slot_indices = &.{};
        }
        if (self.step_gpu_slots.len > 0) {
            self.allocator.free(self.step_gpu_slots);
            self.step_gpu_slots = &.{};
        }
        if (self.step_input_toks.len > 0) {
            self.allocator.free(self.step_input_toks);
            self.step_input_toks = &.{};
        }
        if (self.admitted_buf.len > 0) {
            self.allocator.free(self.admitted_buf);
            self.admitted_buf = &.{};
        }
        self.allocator.free(self.pending_emits);
        self.pending_emits = &.{};
        self.allocator.free(self.group_commits);
        self.group_commits = &.{};
        self.allocator.free(self.group_commit_specs);
        self.group_commit_specs = &.{};
        self.allocator.free(self.group_commit_lanes);
        self.group_commit_lanes = &.{};
        self.allocator.free(self.group_commit_refused);
        self.group_commit_refused = &.{};
        _ = self.group_work.reset(.free_all);
        self.drain_scratch.deinit(self.allocator);
        self.drain_scratch = .empty;
        self.cancel_id_scratch.deinit(self.allocator);
        self.cancel_id_scratch = .empty;
    }

    /// Single wake owner for every `self.mu`-protected state transition that `workerMain`,
    /// `cTrim`, or `runIdleHookForTest` may wait on. Caller MUST hold `self.mu`.
    fn wakeWorkerLocked(self: *Qwen4EngineRuntime) void {
        self.cond.broadcast(io);
    }

    fn wakeWorkerFromPool(raw: ?*anyopaque) void {
        const ptr = raw orelse return;
        const self: *Qwen4EngineRuntime = @ptrCast(@alignCast(ptr));
        self.mu.lockUncancelable(io);
        self.wakeWorkerLocked();
        self.mu.unlock(io);
    }

    pub fn initScheduler(self: *Qwen4EngineRuntime) quickbatch.scheduler.Error!void {
        if (self.scheduler != null) return;
        const ledger = vtable_mod.ledgerPtr(self.model_handle);
        const effective_conc: u32 = @max(self.model_info.max_concurrent, 1);
        self.ensureLaneStorage(effective_conc, vtable_mod.groupRequests(self.model_handle)) catch return error.OutOfMemory;
        errdefer self.freeLaneStorage();
        const mem_budget: u64 = if (vtable_mod.memoryContract(self.model_handle)) |c|
            c.memory_budget_bytes
        else
            quickbatch.MEMORY_BUDGET_NOT_SET;
        const cfg = buildSchedulerConfig(
            effective_conc,
            self.model_info.prefill_chunk_size,
            self.internal_max_draft_tokens,
            ledger.config(),
            mem_budget,
            vtable_mod.prefillInterleave(self.model_handle),
        );
        self.scheduler = try quickbatch.Scheduler.initWithLedger(self.allocator, cfg, ledger);
        self.has_pool_blocks = vtable_mod.hasExtraPoolBlocks(self.model_handle);
        const pack_family = vtable_mod.groupPackFamily(self.model_handle);
        self.cached_use_plugin_table = !group_drafts_mod.PluginGroupDepths.autoPlannerEnabled();
        self.cached_ragged_pad = group_drafts_mod.PluginGroupDepths.raggedPadEnabled();
        self.cached_plugin_widths = group_drafts_mod.PluginGroupDepths.loadConfiguredWidths(pack_family);
        self.group_drafts = .{
            .max_requests = vtable_mod.groupDraftRequests(self.model_handle),
            .max_group_rows = vtable_mod.groupRows(self.model_handle),
            .draft_group_max_rows = vtable_mod.draftStepRows(self.model_handle),
            .pack_family = pack_family,
            .use_plugin_table = self.cached_use_plugin_table,
            .cached_widths = self.cached_plugin_widths,
        };
        if (self.has_pool_blocks) {
            self.setSchedulerReadyPlaces(vtable_mod.readyPlacesCount(self.model_handle), "initScheduler");
        }
    }

    pub fn deinitSchedulerOwned(self: *Qwen4EngineRuntime) void {
        if (self.scheduler) |*s| {
            s.deinit();
            self.scheduler = null;
        }
        self.pending_reqs.deinit(self.allocator);
        self.pending_reqs = .empty;
        self.freeLaneStorage();
    }

    /// Why a loaded drafter never drafts, or null if it does.
    fn draftsOffReason(kind: spec_decode.DrafterKind, selector_tree: bool, cached_ple: bool, round_times: bool) ?[]const u8 {
        if (selector_tree) return null;
        if (kind == .mtp and !round_times) return "qwen4: drafts are off, because timing the MTP rounds failed";
        if (kind == .dflash2 and cached_ple) return "qwen4: drafts are off, because a DFlash2 drafter without a selector needs ple_mode=resident";
        return null;
    }

    fn open(o: *const Open, out_info: *Info, out_verdict: *Verdict) ?*Qwen4EngineRuntime {
        if (!g_model_slot.claim()) {
            out_verdict.* = Verdict.refuse(.failed, ModelSlot.refusal);
            return null;
        }
        return openInSlot(o, out_info, out_verdict) orelse {
            g_model_slot.release();
            return null;
        };
    }

    fn openInSlot(o: *const Open, out_info: *Info, out_verdict: *Verdict) ?*Qwen4EngineRuntime {
        const alloc = std.heap.smp_allocator;
        const requested_conc = o.max_concurrent;
        var minfo: vtable_mod.QsModelInfo = .{};
        const mh = vtable_mod.openForServe(o, &minfo, out_verdict) orelse return null;
        const effective_conc: u32 = @max(minfo.max_concurrent, 1);

        var parsed_opts = route_mod.parseOptionsJson(alloc, o.options_json.slice()) catch {
            vtable_mod.vtable.close.?(mh);
            out_verdict.* = Verdict.refuse(.failed, "invalid options_json");
            return null;
        };
        const dump_path_opt = parsed_opts.prompt_logits_dump;
        parsed_opts.prompt_logits_dump = null;
        const copy_trace_enabled = parsed_opts.copy_trace;
        parsed_opts.deinit(alloc);

        if (dump_path_opt) |dp| {
            if (!vtable_mod.supportsPromptLogprobs(mh)) {
                const is_cuda_batched = vtable_mod.supportsCudaBatchedServe(mh);
                alloc.free(dp);
                vtable_mod.vtable.close.?(mh);
                out_verdict.* = if (is_cuda_batched)
                    Verdict.refuse(.unsupported, "qwen4: prompt_logits_dump is unsupported on batched cuda (max_concurrent > 1); open with max_concurrent=1")
                else
                    Verdict.refuse(.unsupported, "qwen4: prompt_logits_dump requires GPU all-rows prefill");
                return null;
            }
            const dv = validateDumpPathAtOpen(alloc, dp);
            if (!dv.isOk()) {
                alloc.free(dp);
                vtable_mod.vtable.close.?(mh);
                out_verdict.* = dv;
                return null;
            }
        }

        const rt = alloc.create(Qwen4EngineRuntime) catch {
            if (dump_path_opt) |dp| alloc.free(dp);
            vtable_mod.vtable.close.?(mh);
            out_verdict.* = Verdict.refuse(.failed, "out of memory");
            return null;
        };
        const internal_max_draft = vtable_mod.internalMaxDraftTokens(mh);
        const internal_max_copy_draft = vtable_mod.internalMaxCopyDraftTokens(mh);
        // Calibrate the MTP RoundLadder once during engine open (on idle slot 0, before serving
        // traffic) so request #1 incurs zero TTFT calibration latency.
        if (internal_max_draft > 0 and
            (vtable_mod.activeDrafterKind(mh) orelse .mtp) == .mtp and
            !vtable_mod.usesDFlash2SelectorTree(mh) and
            vtable_mod.usesMtpRoundSession(mh))
        {
            vtable_mod.calibrateMtpRounds(mh, 0);
        }
        if (internal_max_draft > 0 and vtable_mod.usesMtpRoundSession(mh)) {
            if (vtable_mod.activeDrafterKind(mh)) |kind| {
                if (draftsOffReason(kind, vtable_mod.usesDFlash2SelectorTree(mh), vtable_mod.usesCachedPle(mh), vtable_mod.mtpRoundLadderAt(mh, 0) != null)) |why| {
                    const log_msg = LogMsg.from(1, why);
                    o.host.log(o.host.ctx, &log_msg);
                }
            }
        }
        const caps: Caps = .{
            .logprobs = true,
            .tool_gate = true,
            .batches = effective_conc > 1,
            .drafts = internal_max_draft > 0,
            .prefix_cache = minfo.hasPrefixCache(),
            .owns_tokenizer = minfo.ownsTokenizer(),
            .owns_template = minfo.ownsTemplate(),
            .prompt_logprobs = vtable_mod.supportsPromptLogprobs(mh),
        };
        const group_cap: u32 = @min(effective_conc, vtable_mod.groupRequests(mh));
        const batch_logits_flat: []f32 = if (effective_conc > 1 and minfo.vocab_size > 0 and vtable_mod.hasMetalGpu(mh))
            alloc.alloc(f32, @as(usize, group_cap) * @as(usize, minfo.vocab_size)) catch {
                if (dump_path_opt) |dp| alloc.free(dp);
                vtable_mod.vtable.close.?(mh);
                alloc.destroy(rt);
                out_verdict.* = Verdict.refuse(.failed, "out of memory");
                return null;
            }
        else
            &.{};
        rt.* = .{
            .allocator = alloc,
            .model_handle = mh,
            .model_info = minfo,
            .model_suppress_mask = vtable_mod.modelSuppressMask(mh),
            .internal_max_draft_tokens = internal_max_draft,
            .internal_max_copy_draft_tokens = internal_max_copy_draft,
            .host = o.host.*,
            .caps = caps,
            .batch_logits_flat = batch_logits_flat,
            .prompt_logits_dump_path = dump_path_opt,
            .copy_trace = copy_trace_enabled,
        };
        rt.inbox_submit.ensureTotalCapacity(alloc, INITIAL_INBOX_CAP) catch {
            rt.freeLaneStorage();
            if (rt.batch_logits_flat.len > 0) alloc.free(rt.batch_logits_flat);
            if (rt.prompt_logits_dump_path) |dp| alloc.free(dp);
            vtable_mod.vtable.close.?(mh);
            alloc.destroy(rt);
            out_verdict.* = Verdict.refuse(.failed, "out of memory");
            return null;
        };
        rt.initScheduler() catch {
            rt.freeLaneStorage();
            if (rt.batch_logits_flat.len > 0) alloc.free(rt.batch_logits_flat);
            if (rt.prompt_logits_dump_path) |dp| alloc.free(dp);
            rt.inbox_submit.deinit(alloc);
            vtable_mod.vtable.close.?(mh);
            alloc.destroy(rt);
            out_verdict.* = Verdict.refuse(.failed, "failed to initialize quickbatch scheduler");
            return null;
        };
        const ledger = vtable_mod.ledgerPtr(mh);
        ledger.releaseOwnerForHandoff() catch {
            rt.deinitSchedulerOwned();
            rt.freeLaneStorage();
            if (rt.batch_logits_flat.len > 0) alloc.free(rt.batch_logits_flat);
            if (rt.prompt_logits_dump_path) |dp| alloc.free(dp);
            rt.inbox_submit.deinit(alloc);
            vtable_mod.vtable.close.?(mh);
            alloc.destroy(rt);
            out_verdict.* = Verdict.refuse(.failed, "failed to hand off ledger ownership to worker");
            return null;
        };
        rt.worker = std.Thread.spawn(.{}, workerEntry, .{rt}) catch {
            ledger.claimOwnerThread() catch {};
            rt.deinitSchedulerOwned();
            rt.freeLaneStorage();
            if (rt.batch_logits_flat.len > 0) alloc.free(rt.batch_logits_flat);
            if (rt.prompt_logits_dump_path) |dp| alloc.free(dp);
            rt.inbox_submit.deinit(alloc);
            vtable_mod.vtable.close.?(mh);
            alloc.destroy(rt);
            out_verdict.* = Verdict.refuse(.failed, "failed to spawn qwen4 worker thread");
            return null;
        };

        var startup_bytes = minfo.startup;
        if (requested_conc > effective_conc) {
            var warn_buf: [MAX_INFO_STARTUP_BYTES]u8 = undefined;
            const warn_msg = if (effective_conc == 1)
                std.fmt.bufPrint(
                    &warn_buf,
                    "qwen4: requested max_concurrent={d}; this engine runs 1 request at a time and queues waiting requests",
                    .{requested_conc},
                ) catch "qwen4: this engine runs 1 request at a time and queues waiting requests"
            else
                std.fmt.bufPrint(
                    &warn_buf,
                    "qwen4: requested max_concurrent={d}; fitted to {d} by memory",
                    .{ requested_conc, effective_conc },
                ) catch "qwen4: requested max_concurrent fitted by memory";
            const log_msg = LogMsg.from(1, warn_msg);
            o.host.log(o.host.ctx, &log_msg);
            startup_bytes = formatConcurrencyClampStartup(std.mem.sliceTo(&minfo.startup, 0), requested_conc, effective_conc);
        }

        out_info.* = .{
            .size = @sizeOf(Info),
            .vocab_size = minfo.vocab_size,
            .caps = caps,
            .threading = .own_thread,
            .context_window = minfo.context_window,
            .max_concurrent = effective_conc,
            .embedding_dims = minfo.embedding_dims,
            .name = minfo.name,
            .version = minfo.version,
            .startup = startup_bytes,
        };
        out_info.setEos(minfo.eosSlice());
        out_verdict.* = Verdict.ok;
        return rt;
    }

    fn hasActiveIdLocked(self: *const Qwen4EngineRuntime, id: u64) bool {
        for (self.live_reqs.items) |req| {
            if (req.id == id) return true;
        }
        return false;
    }

    fn removeLiveReqLocked(self: *Qwen4EngineRuntime, req: *QueuedReq) void {
        for (self.live_reqs.items, 0..) |r, idx| {
            if (r == req) {
                _ = self.live_reqs.swapRemove(idx);
                if (self.test_idle_waiters > 0 and self.live_reqs.items.len == 0 and self.active_lane_count == 0) {
                    self.wakeWorkerLocked();
                }
                return;
            }
        }
    }

    /// The worker sends the `finished` event of every request, also of those that still wait.
    pub fn refuseNewWork(self: *Qwen4EngineRuntime) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.closing = true;
        for (self.live_reqs.items) |req| req.cancelled.store(true, .release);
        self.wakeWorkerLocked();
    }

    pub fn onWorker(self: *const Qwen4EngineRuntime) bool {
        return self.worker_tid.load(.acquire) == std.Thread.getCurrentId();
    }

    pub fn destroy(self: *Qwen4EngineRuntime) void {
        const ledger = vtable_mod.ledgerPtr(self.model_handle);
        ledger.claimOwnerThread() catch {};
        self.deinitSchedulerOwned();
        self.freeLaneStorage();
        vtable_mod.vtable.close.?(self.model_handle);
        if (self.batch_logits_flat.len > 0) self.allocator.free(self.batch_logits_flat);
        if (self.prompt_logits_dump_path) |dp| self.allocator.free(dp);
        self.sampler_scratch.deinit(self.allocator);
        self.inbox_submit.deinit(self.allocator);
        self.live_reqs.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    fn submit(self: *Qwen4EngineRuntime, id: u64, r: *const Request, sink: Sink) Verdict {
        const sv = r.sampling.validate();
        if (!sv.isOk()) return sv;

        if (r.prompt.len > 0 and r.prompt.ptr == null) return Verdict.refuse(.unsupported, "prompt has non-zero len with null ptr");
        if (r.eos.len > 0 and r.eos.ptr == null) return Verdict.refuse(.unsupported, "eos has non-zero len with null ptr");
        if (r.eos.len > MAX_REQUEST_EOS) return Verdict.refuse(.too_large, std.fmt.comptimePrint("eos has more than {d} tokens", .{MAX_REQUEST_EOS}));
        if (r.media.len > 0 and r.media.ptr == null) return Verdict.refuse(.unsupported, "media has non-zero len with null ptr");
        if (r.media.len > 0) return Verdict.refuse(.unsupported, "multimodal media is not declared");
        if (r.options_json.len > 0 and r.options_json.ptr == null) return Verdict.refuse(.unsupported, "options_json has non-zero len with null ptr");
        if (r.options_json.len > 0) {
            const opts_trim = std.mem.trim(u8, r.options_json.slice(), " \t\r\n");
            if (opts_trim.len > 0 and !std.mem.eql(u8, opts_trim, "{}")) {
                return Verdict.refuse(.unsupported, "per-request options_json is not supported");
            }
        }
        if (engine_abi.refusal(self.caps, engine_abi.needs(r))) |v| return v;

        const p_slice = r.prompt.slice();
        if (p_slice.len == 0) return Verdict.refuse(.unsupported, "empty prompt is not supported");
        if (p_slice.len >= self.model_info.context_window) return Verdict.refuse(.too_large, "prompt exceeds or fills context_window");
        if (@as(u64, p_slice.len) + @as(u64, r.max_tokens) > @as(u64, self.model_info.context_window)) {
            return Verdict.refuse(.too_large, "prompt + max_tokens exceeds context_window");
        }
        for (p_slice) |pt| {
            if (pt > std.math.maxInt(i32)) {
                return Verdict.refuse(.unsupported, "prompt token out of i32 range");
            }
        }
        for (r.eos.slice()) |et| {
            if ((self.model_info.vocab_size > 0 and et >= self.model_info.vocab_size) or et > std.math.maxInt(i32)) {
                return Verdict.refuse(.unsupported, "eos token out of vocab range");
            }
        }

        var opener_src: []const u32 = &.{};
        var think_end: u32 = no_token;
        if (r.tool_gate) |tg| {
            if (tg.size < @sizeOf(ToolGate)) {
                return Verdict.refuse(.unsupported, "tool_gate struct size is smaller than ToolGate");
            }
            if (tg.names.len > 0) {
                return Verdict.refuse(.unsupported, "tool_gate names is not supported by qwen4; encode named function in opener");
            }
            if (tg.opener.len == 0 or tg.opener.ptr == null) {
                return Verdict.refuse(.unsupported, "tool_gate opener must be non-empty");
            }
            if (tg.opener.len > MAX_TOOL_GATE_OPENER) {
                return Verdict.refuse(.unsupported, "tool_gate opener exceeds maximum length");
            }
            if (tg.opener.len > r.max_tokens) {
                return Verdict.refuse(.unsupported, "tool_gate opener exceeds max_tokens");
            }
            opener_src = tg.opener.slice();
            const req_eos = r.eos.slice();
            const model_eos = self.model_info.eosSlice();
            for (opener_src) |tid| {
                if (self.model_info.vocab_size > 0 and tid >= self.model_info.vocab_size) {
                    return Verdict.refuse(.unsupported, "tool_gate opener token out of vocab range");
                }
                if (sliceContainsU32(req_eos, tid) or sliceContainsU32(model_eos, tid)) {
                    return Verdict.refuse(.unsupported, "tool_gate opener must not contain an EOS token");
                }
            }
            if (self.model_info.vocab_size > 0 and tg.think_end != no_token and tg.think_end >= self.model_info.vocab_size) {
                return Verdict.refuse(.unsupported, "tool_gate think_end token out of vocab range");
            }
            think_end = tg.think_end;
        }

        const req = self.allocator.create(QueuedReq) catch return Verdict.refuse(.failed, "out of memory");
        const prompt_dup = self.allocator.dupe(u32, p_slice) catch {
            self.allocator.destroy(req);
            return Verdict.refuse(.failed, "out of memory");
        };
        const prompt_i32 = self.allocator.alloc(i32, p_slice.len) catch {
            self.allocator.free(prompt_dup);
            self.allocator.destroy(req);
            return Verdict.refuse(.failed, "out of memory");
        };
        for (p_slice, 0..) |pt, pi| prompt_i32[pi] = @intCast(pt);
        const end_tokens = endTokenList(self.allocator, r.eos.slice(), self.model_info.eosSlice()) catch {
            self.allocator.free(prompt_i32);
            self.allocator.free(prompt_dup);
            self.allocator.destroy(req);
            return Verdict.refuse(.failed, "out of memory");
        };
        const opener_dup: []u32 = if (opener_src.len > 0)
            self.allocator.dupe(u32, opener_src) catch {
                self.allocator.free(end_tokens);
                self.allocator.free(prompt_i32);
                self.allocator.free(prompt_dup);
                self.allocator.destroy(req);
                return Verdict.refuse(.failed, "out of memory");
            }
        else
            &.{};
        req.* = .{
            .id = id,
            .sink = sink,
            .prompt = prompt_dup,
            .prompt_i32 = prompt_i32,
            .end_tokens = end_tokens,
            .tool_gate_opener = opener_dup,
            .tool_gate_think_end = think_end,
            .max_tokens = r.max_tokens,
            .logprobs = r.logprobs,
            .prompt_logprobs = r.prompt_logprobs,
            .no_drafts = r.no_drafts,
            .background = r.background,
            .sampling = r.sampling,
            .cache = r.cache,
        };

        var reject_v: ?Verdict = null;
        {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            if (self.closing) {
                reject_v = Verdict.refuse(.busy, "engine is closing");
            } else if (self.hasActiveIdLocked(id)) {
                reject_v = Verdict.refuse(.unsupported, "duplicate active request id");
            } else {
                const sid = self.next_sched_id;
                req.sched_id = sid;
                self.live_reqs.ensureUnusedCapacity(self.allocator, 1) catch {
                    reject_v = Verdict.refuse(.failed, "out of memory");
                };
                if (reject_v == null) {
                    self.inbox_submit.append(self.allocator, req) catch {
                        reject_v = Verdict.refuse(.failed, "out of memory");
                    };
                }
                if (reject_v == null) {
                    self.live_reqs.appendAssumeCapacity(req);
                    self.next_sched_id = sid +% 1;
                    if (self.next_sched_id == 0) self.next_sched_id = 1;
                    self.wakeWorkerLocked();
                }
            }
        }
        if (reject_v) |rv| {
            self.freeReq(req);
            return rv;
        }
        return Verdict.ok;
    }

    pub fn cancel(self: *Qwen4EngineRuntime, id: u64) void {
        var removed: ?*QueuedReq = null;
        self.mu.lockUncancelable(io);
        var matched_live = false;
        for (self.live_reqs.items) |req| {
            if (req.id == id) {
                req.cancelled.store(true, .release);
                matched_live = true;
            }
        }
        for (self.inbox_submit.items, 0..) |req, idx| {
            if (req.id == id) {
                removed = self.inbox_submit.orderedRemove(idx);
                self.removeLiveReqLocked(removed.?);
                break;
            }
        }
        if (matched_live and removed == null) self.cancel_epoch +%= 1;
        self.wakeWorkerLocked();
        self.mu.unlock(io);

        if (removed) |req| {
            const zero_stats: Stats = .{};
            emitFinished(req.sink, req.id, .cancelled, &zero_stats, Verdict.ok);
            self.freeReq(req);
        }
    }

    fn status(self: *Qwen4EngineRuntime, out: *Status) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        out.* = .{
            .size = @sizeOf(Status),
            .running = self.running_cnt,
            .waiting = @intCast(self.inbox_submit.items.len + @as(usize, self.waiting_cnt)),
            .decode_tps = self.decode_tps,
            .prefill_tps = self.prefill_tps,
        };
    }

    fn freeReq(self: *Qwen4EngineRuntime, req: *QueuedReq) void {
        if (!req.owns_allocations) return;
        self.allocator.free(req.prompt);
        if (req.prompt_i32.len > 0) self.allocator.free(req.prompt_i32);
        self.allocator.free(req.end_tokens);
        if (req.tool_gate_opener.len > 0) self.allocator.free(req.tool_gate_opener);
        self.allocator.destroy(req);
    }

    /// Exact log-softmax logprob + top-K logprobs matching `quickengine/src/sampler.zig:computeLogprob`.
    /// `top_buf` holds up to `min(req.logprobs, MAX_TOP_LOGPROBS)` top entries sorted descending by `(logprob, -token_id)`.
    fn computeLogprob(raw_logits: []const f32, token: u32, top_buf: []Bias) Logprob {
        if (raw_logits.len == 0 or token >= raw_logits.len) {
            return .{ .token = token, .logprob = -std.math.inf(f32) };
        }
        var max_v: f32 = -std.math.inf(f32);
        for (raw_logits) |v| {
            if (!std.math.isNan(v) and v > max_v) max_v = v;
        }
        if (!std.math.isFinite(max_v)) {
            return .{ .token = token, .logprob = -std.math.inf(f32) };
        }
        var sum: f64 = 0.0;
        for (raw_logits) |v| {
            if (!std.math.isNan(v)) {
                sum += @exp(@as(f64, v) - @as(f64, max_v));
            }
        }
        const lse: f32 = max_v + @as(f32, @floatCast(@log(sum)));

        const cap = @min(top_buf.len, MAX_TOP_LOGPROBS);
        var n: usize = 0;
        if (cap > 0) {
            for (raw_logits, 0..) |v, i| {
                const x: f32 = if (std.math.isNan(v)) -std.math.inf(f32) else v;
                const tok_id: u32 = @intCast(i);
                if (n == cap) {
                    const last = top_buf[n - 1];
                    if (x < last.bias or (x == last.bias and tok_id > last.token)) continue;
                }
                var j: usize = if (n < cap) n else n - 1;
                if (n < cap) n += 1;
                while (j > 0) : (j -= 1) {
                    const prev = top_buf[j - 1];
                    const beats = (x > prev.bias) or (x == prev.bias and tok_id < prev.token);
                    if (!beats) break;
                    top_buf[j] = prev;
                }
                top_buf[j] = .{ .token = tok_id, .bias = x };
            }
            for (top_buf[0..n]) |*t| {
                t.bias -= lse;
            }
        }

        const tok_v = raw_logits[token];
        const tok_lp = if (std.math.isNan(tok_v)) -std.math.inf(f32) else tok_v - lse;
        var lp: Logprob = .{
            .token = token,
            .logprob = tok_lp,
        };
        lp.setTop(top_buf[0..n]);
        return lp;
    }

    fn computeLogprobFromRow(logits_opt: ?[]const f32, token: u32, top_buf: []Bias) Logprob {
        const raw = logits_opt orelse return .{ .token = token, .logprob = -std.math.inf(f32) };
        return computeLogprob(raw, token, top_buf);
    }

    fn shouldStopBeforeEmit(_: *const Qwen4EngineRuntime, req: *const QueuedReq, tok: u32) bool {
        return spec_decode.isEndToken(req.end_tokens, tok);
    }

    fn noSamplingPenalties(sampling: Sampling) bool {
        return sampling.repeat_penalty == 1.0 and
            sampling.frequency_penalty == 0.0 and
            sampling.presence_penalty == 0.0 and
            sampling.logit_bias.len == 0;
    }

    /// Pure route/mode gate for stochastic speculative verification (`temperature >= 0.01`, no penalties):
    /// - Requires a Metal GPU route (`supports_gpu_topk_tree == true`; keeps `rdna_gguf` greedy-only so
    ///   AMD requests never enter Metal-only `verifySpeculativeTreeLogits`).
    /// - DFlash2 (`has_df2_tree == true`) supports both GPU Top-K and full-vocab stochastic verify.
    /// - Linear MTP (`has_df2_tree == false`) drafts stochastically only when GPU Top-K is active
    ///   (`1 <= top_k <= 64`, e.g. card `top_k = 20`), keeping unmeasured full-vocab requests plain.
    pub fn supportsStochasticSpec(
        supports_gpu_topk_tree: bool,
        has_df2_tree: bool,
        sampling: Sampling,
        vocab_size: u32,
    ) bool {
        if (!supports_gpu_topk_tree) return false;
        if (has_df2_tree) return true;
        return usesGpuTopK(sampling, vocab_size);
    }

    pub fn shouldUseSpec(
        no_drafts: bool,
        prompt_logprobs: bool,
        caps_drafts: bool,
        internal_max_draft_tokens: u32,
        supports_stochastic_spec: bool,
        sampling: Sampling,
        logprobs: u32,
    ) bool {
        return !no_drafts and
            !prompt_logprobs and
            caps_drafts and
            internal_max_draft_tokens > 0 and
            noSamplingPenalties(sampling) and
            std.math.isFinite(sampling.temperature) and
            (lifecycle.isGreedyTemperature(sampling.temperature) or supports_stochastic_spec) and
            logprobs == 0;
    }

    fn isPureGreedy(sampling: Sampling) bool {
        return lifecycle.isGreedyTemperature(sampling.temperature) and noSamplingPenalties(sampling);
    }

    /// Position-keyed target uniform `u in [0, 1)` determined strictly by `(request_seed, emitted_pos)`.
    /// Shared across plain decode (prefill, solo, batched, spec-plain) and stochastic linear-MTP
    /// verification so one seed draws the exact same target token at every emitted position
    /// regardless of draft width, ladder timings, engine restarts, or drafts on/off.
    pub fn targetDrawUniform(request_seed: u64, emitted_pos: u64) f64 {
        const rng = Philox4x32.init(request_seed, emitted_pos, 0);
        return @floatCast(rng.uniformF32(0));
    }

    /// Exact Salmon et al. (2011) Philox-4x32-10 counter-based PRNG (matches quickdraft ABI v3).
    const Philox4x32 = struct {
        const M0: u32 = 0xD2511F53;
        const M1: u32 = 0xCD9E8D57;
        const W0: u32 = 0x9E3779B9;
        const W1: u32 = 0xBB67AE85;

        key: [2]u32,
        base_ctr: [2]u32,
        stream_id: u32 = 0,

        fn init(request_seed: u64, round_id: u64, stream_id: u32) Philox4x32 {
            return .{
                .key = .{ @truncate(request_seed), @truncate(request_seed >> 32) },
                .base_ctr = .{ @truncate(round_id), @truncate(round_id >> 32) },
                .stream_id = stream_id,
            };
        }

        inline fn mulHiLo(a: u32, b: u32) struct { hi: u32, lo: u32 } {
            const prod: u64 = @as(u64, a) * @as(u64, b);
            return .{ .hi = @truncate(prod >> 32), .lo = @truncate(prod) };
        }

        fn block(self: Philox4x32, sub_counter: u32) [4]u32 {
            var ctr = [4]u32{ self.base_ctr[0], self.base_ctr[1], sub_counter, self.stream_id };
            var k = self.key;
            var r: usize = 0;
            while (r < 10) : (r += 1) {
                const p0 = mulHiLo(M0, ctr[0]);
                const p1 = mulHiLo(M1, ctr[2]);
                ctr = .{ p1.hi ^ ctr[1] ^ k[0], p1.lo, p0.hi ^ ctr[3] ^ k[1], p0.lo };
                k[0] +%= W0;
                k[1] +%= W1;
            }
            return ctr;
        }

        fn uniformF32(self: Philox4x32, draw_index: u32) f32 {
            const word = self.block(draw_index >> 2)[draw_index & 3];
            return @as(f32, @floatFromInt(word >> 8)) * (1.0 / 16777216.0);
        }
    };

    /// Exact filtered per-row target distribution shared by `sampleNextTokenSliceWithScratch`
    /// and lazy stochastic tree verification (`verifyTreeStochasticLazy`), ensuring identical
    /// `temperature`, `top_k`, `top_p`, `min_p` (via `quickengine.sampler.keepCount`), and tie-breaking semantics.
    const FilteredRowDist = union(enum) {
        greedy: u32,
        sparse: struct {
            items: []const SamplerCand,
            total_w: f64,
        },
        unfiltered: struct {
            logits: []const f32,
            max_v: f32,
            temp: f64,
            total_w: f64,
            best_i: u32,
            masks: suppress.SuppressMaskPair = .{},
        },

        fn probOf(self: *const FilteredRowDist, tok: u32) f64 {
            switch (self.*) {
                .greedy => |best| return if (tok == best) 1.0 else 0.0,
                .sparse => |sp| {
                    if (sp.total_w <= 0.0) return 0.0;
                    for (sp.items) |c| {
                        if (c.tok == tok) return c.weight / sp.total_w;
                    }
                    return 0.0;
                },
                .unfiltered => |uf| {
                    if (uf.total_w <= 0.0 or tok >= uf.logits.len) return 0.0;
                    if (uf.masks.isSuppressed(tok)) return 0.0;
                    const v = uf.logits[tok];
                    if (std.math.isNan(v) or !std.math.isFinite(v)) return 0.0;
                    const scaled = (@as(f64, v) - @as(f64, uf.max_v)) / uf.temp;
                    if (scaled <= -80.0) return 0.0;
                    return @exp(scaled) / uf.total_w;
                },
            }
        }

        fn sampleResidual(self: *const FilteredRowDist, rejected: []const u32, rem_mass: f64, u_01: f64) u32 {
            switch (self.*) {
                .greedy => |best| return best,
                .sparse => |sp| {
                    if (sp.items.len == 0) return 0;
                    const eff_sum = sp.total_w * rem_mass;
                    if (eff_sum <= 1e-12) {
                        // All mass exhausted by floating-point rounding: pick first non-rejected item.
                        for (sp.items) |c| {
                            if (!sliceContainsU32(rejected, c.tok)) return c.tok;
                        }
                        return sp.items[0].tok;
                    }
                    const target = u_01 * eff_sum;
                    var acc: f64 = 0.0;
                    var last_valid: u32 = sp.items[0].tok;
                    for (sp.items) |c| {
                        if (sliceContainsU32(rejected, c.tok)) continue;
                        last_valid = c.tok;
                        acc += c.weight;
                        if (acc >= target) return c.tok;
                    }
                    return last_valid;
                },
                .unfiltered => |uf| {
                    const eff_sum = uf.total_w * rem_mass;
                    if (eff_sum <= 1e-12) return uf.best_i;
                    const target = u_01 * eff_sum;
                    var acc: f64 = 0.0;
                    var last_valid: u32 = uf.best_i;
                    for (uf.logits, 0..) |v, i| {
                        const ti: u32 = @intCast(i);
                        if (uf.masks.isSuppressed(ti)) continue;
                        if (sliceContainsU32(rejected, ti)) continue;
                        if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
                        const scaled = (@as(f64, v) - @as(f64, uf.max_v)) / uf.temp;
                        if (scaled > -80.0) {
                            last_valid = ti;
                            acc += @exp(scaled);
                            if (acc >= target) return ti;
                        }
                    }
                    return last_valid;
                },
            }
        }
    };

    fn sliceContainsU32(hay: []const u32, needle: u32) bool {
        for (hay) |x| if (x == needle) return true;
        return false;
    }

    fn buildFilteredRowDist(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        raw_logits: []const f32,
        sampling: Sampling,
    ) FilteredRowDist {
        return buildFilteredRowDistWithMasks(allocator, scratch, raw_logits, sampling, .{});
    }

    pub fn buildFilteredRowDistWithMasks(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        raw_logits: []const f32,
        sampling: Sampling,
        masks: suppress.SuppressMaskPair,
    ) FilteredRowDist {
        const n = raw_logits.len;
        if (n == 0) return .{ .greedy = 0 };

        // Find argmax (skipping suppressed tokens and NaNs, tie-breaking to lowest token id;
        // `+inf` wins as in mlx-serve/quickengine).
        var max_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (raw_logits, 0..) |v, i| {
            const ti: u32 = @intCast(i);
            if (masks.isSuppressed(ti)) continue;
            if (!std.math.isNan(v) and v > max_v) {
                max_v = v;
                best_i = ti;
            }
        }
        if (max_v == -std.math.inf(f32)) return .{ .greedy = 0 };

        // Greedy path when `isGreedySampling` holds or max logit is `+inf`.
        if (isGreedySampling(sampling) or std.math.isPositiveInf(max_v)) {
            return .{ .greedy = best_i };
        }

        const temp: f64 = @as(f64, sampling.temperature);
        const has_top_k = sampling.top_k > 0 and sampling.top_k < n;
        const has_top_p = sampling.top_p > 0.0 and sampling.top_p < 1.0;
        const has_min_p = sampling.min_p > 0.0 and sampling.min_p < 1.0;

        // Fast zero-allocation streaming softmax when no top_k / top_p / min_p filter is active.
        if (!has_top_k and !has_top_p and !has_min_p) {
            var sum: f64 = 0.0;
            for (raw_logits, 0..) |v, i| {
                if (masks.isSuppressed(@intCast(i))) continue;
                if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
                const scaled = (@as(f64, v) - @as(f64, max_v)) / temp;
                if (scaled > -80.0) sum += @exp(scaled);
            }
            if (sum <= 0.0) return .{ .greedy = best_i };
            return .{ .unfiltered = .{
                .logits = raw_logits,
                .max_v = max_v,
                .temp = temp,
                .total_w = sum,
                .best_i = best_i,
                .masks = masks,
            } };
        }

        // Filtered sampling (`top_k`, then `top_p`, then `min_p` via `quickengine.sampler.keepCount`)
        // reusing `scratch.cands` and `scratch.weights` (zero per-token heap allocation after warmup).
        // Mirrors `quickengine/src/sampler.zig:buildDistribution`:
        // - `tail_cut` skips underflowed tails `< -80.0` only when `!has_top_k`.
        // - When both `top_k` and `top_p` are active, nothing above `tail_cut` is dropped before
        //   top-K selection so `top_p` sees the full top-K weight denominator.
        // - Otherwise, tokens strictly below `@log(min_p) - 1e-9` can be omitted from `cands` while
        //   still counting toward `full_total_w` for `top_p`.
        const tail_cut: f64 = if (has_top_k) -std.math.inf(f64) else -80.0;
        const collect_cut: f64 = if (has_min_p and !(has_top_k and has_top_p))
            @max(tail_cut, @log(@as(f64, sampling.min_p)) - 1e-9)
        else
            tail_cut;
        const fast_cut: f64 = @max(collect_cut, -10.0);

        scratch.cands.clearRetainingCapacity();
        scratch.cands.ensureTotalCapacityPrecise(allocator, raw_logits.len) catch return .{ .greedy = best_i };
        var full_total_w: f64 = 0.0;
        var high_w: f64 = 0.0;

        for (raw_logits, 0..) |v, i| {
            const ti: u32 = @intCast(i);
            if (masks.isSuppressed(ti)) continue;
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            const scaled = (@as(f64, v) - @as(f64, max_v)) / temp;
            const is_best = ti == best_i;
            if (scaled < tail_cut and !is_best) continue;
            const w = @exp(scaled);
            full_total_w += w;
            if (scaled >= fast_cut or is_best) {
                scratch.cands.appendAssumeCapacity(.{
                    .tok = ti,
                    .logit = v,
                    .weight = w,
                });
                high_w += w;
            }
        }

        const k_lim: usize = if (has_top_k) @as(usize, @intCast(sampling.top_k)) else 0;
        const fast_tier_complete = (collect_cut >= fast_cut) or
            (has_top_k and scratch.cands.items.len >= k_lim) or
            (!has_top_k and has_top_p and high_w >= (@as(f64, sampling.top_p) + 1e-9) * full_total_w);

        if (!fast_tier_complete) {
            scratch.cands.clearRetainingCapacity();
            for (raw_logits, 0..) |v, i| {
                const ti: u32 = @intCast(i);
                if (masks.isSuppressed(ti)) continue;
                if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
                const scaled = (@as(f64, v) - @as(f64, max_v)) / temp;
                const is_best = ti == best_i;
                if (scaled < collect_cut and !is_best) continue;
                scratch.cands.appendAssumeCapacity(.{
                    .tok = ti,
                    .logit = v,
                    .weight = @exp(scaled),
                });
            }
        }
        if (scratch.cands.items.len <= 1) return .{ .greedy = best_i };

        var keep: usize = scratch.cands.items.len;
        if (has_top_k) {
            keep = @min(keep, k_lim);
            if (keep == 0) return .{ .greedy = best_i };
            if (scratch.cands.items.len > keep) {
                selectTopK(scratch.cands.items, keep);
            }
            std.mem.sort(SamplerCand, scratch.cands.items[0..keep], {}, candBetter);
        } else {
            std.mem.sort(SamplerCand, scratch.cands.items, {}, candBetter);
        }

        scratch.weights.clearRetainingCapacity();
        scratch.weights.ensureTotalCapacity(allocator, keep) catch return .{ .greedy = best_i };
        var kept_total_w: f64 = 0.0;
        for (scratch.cands.items[0..keep]) |c| {
            scratch.weights.appendAssumeCapacity(c.weight);
            kept_total_w += c.weight;
        }
        const total_w: f64 = if (has_top_k) kept_total_w else full_total_w;
        if (total_w <= 0.0) return .{ .greedy = scratch.cands.items[0].tok };

        const final_keep = qe_abi.sampler.keepCount(
            scratch.weights.items,
            total_w,
            if (has_top_p) sampling.top_p else 1.0,
            if (has_min_p) sampling.min_p else 0.0,
        );
        var sample_sum: f64 = 0.0;
        for (scratch.weights.items[0..final_keep]) |w| sample_sum += w;
        if (sample_sum <= 0.0) return .{ .greedy = scratch.cands.items[0].tok };
        return .{ .sparse = .{ .items = scratch.cands.items[0..final_keep], .total_w = sample_sum } };
    }

    const MAX_GPU_TOPK: u32 = 64;

    fn isGreedySampling(sampling: Sampling) bool {
        if (lifecycle.isGreedyTemperature(sampling.temperature) or sampling.top_k == 1 or sampling.min_p >= 1.0) return true;
        return !std.math.isFinite(1.0 / sampling.temperature);
    }

    fn usesGpuTopK(sampling: Sampling, vocab_size: u32) bool {
        return !isGreedySampling(sampling) and
            sampling.top_k >= 1 and
            sampling.top_k <= MAX_GPU_TOPK and
            sampling.top_k < vocab_size and
            noSamplingPenalties(sampling);
    }

    /// True when a CUDA request can be sampled directly on GPU (`sampler_greedy_cluster`,
    /// `sampler_sort` for `top_k <= 32`, or `sampler_one_block` for `top_k <= 64`) with zero
    /// `[248320]` D2H logits copy.
    fn canUseCudaGpuSampler(sampling: Sampling, logprobs: u32) bool {
        if (logprobs != 0 or !noSamplingPenalties(sampling)) return false;
        if (isGreedySampling(sampling)) return true;
        return sampling.temperature > 0.0 and
            sampling.top_k >= 1 and
            sampling.top_k <= MAX_GPU_TOPK and
            sampling.min_p < 1.0;
    }

    const SpecVerdictMode = enum {
        cpu_mtp_stochastic,
        cpu_tree_stochastic,
        pre_sampled_target,
    };

    /// Selects how `stepOneSpecRound` turns target verification output into an accept/reject verdict.
    /// CUDA (`is_cuda_exec`) already runs exact lossless GPU sampling inside `runCudaSpeculativeRound`
    /// and writes the sampled target tokens into `eval_target` (leaving `stoch_v_logits` empty), so it
    /// must verify against `eval_target` directly instead of re-sampling from empty host logits.
    fn selectSpecVerdictMode(is_stochastic_spec: bool, is_cuda_exec: bool, drafter_kind: spec_decode.DrafterKind) SpecVerdictMode {
        if (!is_stochastic_spec or is_cuda_exec) return .pre_sampled_target;
        return if (drafter_kind == .mtp) .cpu_mtp_stochastic else .cpu_tree_stochastic;
    }

    /// The CUDA executor picks the tokens of `req` on the GPU.
    fn samplesOnCuda(self: *const Qwen4EngineRuntime, req: *const QueuedReq) bool {
        return vtable_mod.usesCudaExecutor(self.model_handle) and canUseCudaGpuSampler(req.sampling, req.logprobs);
    }

    fn makeCudaSamplerSpec(sampling: Sampling, seed: u64) vtable_mod.CudaSamplerSpec {
        const greedy = isGreedySampling(sampling);
        return .{
            .temperature = if (greedy) 0.0 else sampling.temperature,
            .top_p = sampling.top_p,
            .top_k = sampling.top_k,
            .min_p = sampling.min_p,
            .seed = seed,
            .greedy = greedy,
        };
    }

    /// Single-owner plain-decode GPU Top-K / argmax selector (`k_req in 1..64`):
    /// - Returns `1` for greedy decode (routes through `decodeStepTopK(..., k_req=1)` in the
    ///   final command buffer so neither `verifyFiniteLogits` nor CPU argmax scans `V` logits).
    /// - Returns `sampling.top_k` for stochastic GPU Top-K (`1 <= top_k <= 64`).
    /// - Returns `null` when `logprobs > 0`, any penalty/logit_bias is active, `vocab_size == 0`,
    ///   or stochastic sampling needs full-vocab softmax (`top_k == 0` or `top_k > 64`).
    pub fn gpuTopKRequest(sampling: Sampling, logprobs: u32, vocab_size: u32) ?u32 {
        if (logprobs != 0 or vocab_size == 0 or !noSamplingPenalties(sampling)) return null;
        if (isGreedySampling(sampling)) return 1;
        if (usesGpuTopK(sampling, vocab_size)) return sampling.top_k;
        return null;
    }

    /// True when a single batched-decode lane can use the `k = 1` GPU greedy fast path.
    pub fn isBatchedGreedyEligible(sampling: Sampling, logprobs: u32) bool {
        return logprobs == 0 and isGreedySampling(sampling) and noSamplingPenalties(sampling);
    }

    /// Single-owner batched GPU Top-K width (`submitBatchDecodeTopK`, `k_req in 1..64`):
    /// returns `max(gpuTopKRequest(lane))` when every lane in the group is GPU Top-K eligible,
    /// or `null` if any lane requires full-vocab CPU logits (`logprobs > 0`, penalties, `top_k == 0`,
    /// or `top_k > 64`).
    pub fn batchedGpuTopKWidth(samplings: []const Sampling, logprobs: []const u32, vocab_size: u32) ?u32 {
        if (samplings.len == 0 or samplings.len != logprobs.len) return null;
        var max_k: u32 = 0;
        for (samplings, logprobs) |s, lp| {
            const lane_k = gpuTopKRequest(s, lp, vocab_size) orelse return null;
            if (lane_k > max_k) max_k = lane_k;
        }
        return if (max_k > 0 and max_k <= MAX_GPU_TOPK) max_k else null;
    }

    /// True when request sampling/logprob parameters allow 1-token-ahead plain greedy pipelining
    /// (`qwen4#3`): greedy only, zero logprobs, zero penalties/logit_bias. Non-greedy sampling,
    /// penalties, logit bias, and logprobs fall back to today's synchronous path.
    pub fn shouldPipelinePlainGreedy(sampling: Sampling, logprobs: u32, vocab_size: u32) bool {
        return logprobs == 0 and vocab_size > 0 and noSamplingPenalties(sampling) and isGreedySampling(sampling);
    }

    /// Exact filtered per-row target distribution built directly from GPU-sorted Top-K pairs
    /// (`k_req in 1..64`, `k_req < vocab_size`). Uses identical `f64` math, summation order,
    /// and `quickengine.sampler.keepCount` (`top_p` then `min_p`) to `buildFilteredRowDist`,
    /// guaranteeing 0-ULP bit-equal token selection on all finite logits.
    pub fn buildFilteredRowDistFromTopK(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        vals: []const f32,
        ids: []const i32,
        sampling: Sampling,
    ) FilteredRowDist {
        return buildFilteredRowDistFromTopKWithMasks(allocator, scratch, vals, ids, sampling, .{});
    }

    pub fn buildFilteredRowDistFromTopKWithMasks(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        vals: []const f32,
        ids: []const i32,
        sampling: Sampling,
        masks: suppress.SuppressMaskPair,
    ) FilteredRowDist {
        const k = @min(vals.len, ids.len);
        if (k == 0) return .{ .greedy = 0 };

        // Locate the highest-scoring non-suppressed candidate in the sorted top-K list.
        var first_valid: ?usize = null;
        for (0..k) |idx| {
            const raw_id = ids[idx];
            if (raw_id < 0 or raw_id == gpu_token_ids.EMPTY_TOPK_SLOT) break;
            const tok: u32 = @intCast(raw_id);
            if (masks.isSuppressed(tok)) continue;
            const v = vals[idx];
            if (std.math.isNan(v) or v == -std.math.inf(f32)) continue;
            first_valid = idx;
            break;
        }
        const fv = first_valid orelse return .{ .greedy = 0 };
        const max_v = vals[fv];
        const best_i: u32 = @intCast(ids[fv]);
        if (isGreedySampling(sampling) or std.math.isPositiveInf(max_v)) {
            return .{ .greedy = best_i };
        }

        const temp: f64 = @as(f64, sampling.temperature);
        const has_top_p = sampling.top_p > 0.0 and sampling.top_p < 1.0;
        const has_min_p = sampling.min_p > 0.0 and sampling.min_p < 1.0;

        scratch.cands.clearRetainingCapacity();
        for (fv..k) |idx| {
            const raw_id = ids[idx];
            if (raw_id < 0 or raw_id == gpu_token_ids.EMPTY_TOPK_SLOT) break;
            const tok: u32 = @intCast(raw_id);
            if (masks.isSuppressed(tok)) continue;
            const v = vals[idx];
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            const scaled = (@as(f64, v) - @as(f64, max_v)) / temp;
            scratch.cands.append(allocator, .{
                .tok = tok,
                .logit = v,
                .weight = @exp(scaled),
            }) catch return .{ .greedy = best_i };
        }
        if (scratch.cands.items.len <= 1) return .{ .greedy = best_i };

        const keep_k: usize = @min(scratch.cands.items.len, @as(usize, @intCast(sampling.top_k)));
        if (keep_k == 0) return .{ .greedy = best_i };

        scratch.weights.clearRetainingCapacity();
        scratch.weights.ensureTotalCapacity(allocator, keep_k) catch return .{ .greedy = best_i };
        var total_w: f64 = 0.0;
        for (scratch.cands.items[0..keep_k]) |c| {
            scratch.weights.appendAssumeCapacity(c.weight);
            total_w += c.weight;
        }
        if (total_w <= 0.0) return .{ .greedy = scratch.cands.items[0].tok };

        const final_keep = qe_abi.sampler.keepCount(
            scratch.weights.items,
            total_w,
            if (has_top_p) sampling.top_p else 1.0,
            if (has_min_p) sampling.min_p else 0.0,
        );
        var sample_sum: f64 = 0.0;
        for (scratch.weights.items[0..final_keep]) |w| sample_sum += w;
        if (sample_sum <= 0.0) return .{ .greedy = scratch.cands.items[0].tok };
        return .{ .sparse = .{ .items = scratch.cands.items[0..final_keep], .total_w = sample_sum } };
    }

    pub fn sampleNextTokenTopKWithScratch(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        vals: []const f32,
        ids: []const i32,
        sampling: Sampling,
        rng: *std.Random.DefaultPrng,
    ) u32 {
        return sampleNextTokenTopKWithMasks(allocator, scratch, vals, ids, sampling, .{}, rng);
    }

    pub fn sampleNextTokenTopKWithMasks(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        vals: []const f32,
        ids: []const i32,
        sampling: Sampling,
        masks: suppress.SuppressMaskPair,
        rng: *std.Random.DefaultPrng,
    ) u32 {
        return sampleNextTokenTopKWithUniform(allocator, scratch, vals, ids, sampling, masks, rng.random().float(f64));
    }

    pub fn sampleNextTokenTopKWithUniform(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        vals: []const f32,
        ids: []const i32,
        sampling: Sampling,
        masks: suppress.SuppressMaskPair,
        u: f64,
    ) u32 {
        const dist = buildFilteredRowDistFromTopKWithMasks(allocator, scratch, vals, ids, sampling, masks);
        return dist.sampleResidual(&.{}, 1.0, u);
    }

    /// Lazily draws one target token per visited row along `packed_round` using
    /// `targetDrawUniform(request_seed, emitted_base + depth)` over the exact same filtered
    /// distribution as plain decode (unvisited branch rows are never touched).
    /// Callers pass the filled `eval_target_out[0..packed_round.len]` straight to
    /// `quickdraft.verifyGreedyWithOptions` (`qd_sess.verifyGreedy`) as the single accept path.
    pub fn drawTargetTokensLazyFromSourceWithMasks(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        packed_round: *const spec_decode.PackedRound,
        source: RowLogitSource,
        sampling: Sampling,
        masks: suppress.SuppressMaskPair,
        request_seed: u64,
        emitted_base: u64,
        end_tokens: []const i32,
        max_emit_tokens: ?usize,
        eval_target_out: []u32,
    ) usize {
        const n: usize = packed_round.len;
        if (n == 0 or eval_target_out.len < n) return 0;
        if (max_emit_tokens) |cap| {
            if (cap == 0) return 0;
        }
        const max_draft_accepts: usize = if (max_emit_tokens) |cap|
            cap - 1
        else
            spec_decode.MAX_VERIFY_TOKENS - 1;

        var cur: u16 = 0;
        var depth: usize = 0;
        var visited: usize = 0;
        while (true) {
            const dist = switch (source) {
                .full => |rows| blk_f: {
                    const raw_slice: []const f32 = rows[cur] orelse &.{};
                    break :blk_f buildFilteredRowDistWithMasks(allocator, scratch, raw_slice, sampling, masks);
                },
                .topk => |tk| blk_t: {
                    const base = @as(usize, cur) * tk.k;
                    break :blk_t buildFilteredRowDistFromTopKWithMasks(
                        allocator,
                        scratch,
                        tk.vals[base .. base + tk.k],
                        tk.ids[base .. base + tk.k],
                        sampling,
                        masks,
                    );
                },
            };
            const u_pos = targetDrawUniform(request_seed, emitted_base + depth);
            const target_tok = dist.sampleResidual(&.{}, 1.0, u_pos);
            eval_target_out[cur] = target_tok;
            visited += 1;

            if (depth >= max_draft_accepts or spec_decode.isEndToken(end_tokens, target_tok)) break;

            var matched_child: ?u16 = null;
            for (@as(usize, cur) + 1..n) |ci| {
                const node = packed_round.tree.nodes[ci];
                if (node.parent == cur and @as(u32, @intCast(node.token_id)) == target_tok) {
                    matched_child = @intCast(ci);
                    break;
                }
            }
            if (matched_child) |child| {
                cur = child;
                depth += 1;
            } else {
                break;
            }
        }
        return visited;
    }

    pub const RowLogitSource = union(enum) {
        full: []const ?[]const f32,
        topk: struct {
            k: usize,
            vals: []const f32,
            ids: []const i32,
        },
    };

    /// Exact unbiased lazy tree-walk speculative verifier (Leviathan 2023 / SpecInfer Alg. 1
    /// for `.point_mass` deterministic DFlash2 candidate trees, matching `quickdraft` ABI v3
    /// `verifyStochasticFullVocab(..., .point_mass, ...)`).
    /// Lazily builds `FilteredRowDist` ONLY for visited nodes along the accepted path;
    /// rejected branches are never filtered. Zero per-rejection vocab rescaling.
    pub fn verifyTreeStochasticLazy(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        packed_round: *const spec_decode.PackedRound,
        row_logits: []const ?[]const f32,
        sampling: Sampling,
        request_seed: u64,
        end_tokens: []const i32,
        max_emit_tokens: ?usize,
        bias_mutant_delta: f64,
    ) spec_decode.VerifiedRound {
        return verifyTreeStochasticLazyFromSource(
            allocator,
            scratch,
            packed_round,
            .{ .full = row_logits },
            sampling,
            request_seed,
            end_tokens,
            max_emit_tokens,
            bias_mutant_delta,
        );
    }

    pub fn verifyTreeStochasticLazyFromSource(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        packed_round: *const spec_decode.PackedRound,
        source: RowLogitSource,
        sampling: Sampling,
        request_seed: u64,
        end_tokens: []const i32,
        max_emit_tokens: ?usize,
        bias_mutant_delta: f64,
    ) spec_decode.VerifiedRound {
        return verifyTreeStochasticLazyFromSourceWithMasks(
            allocator,
            scratch,
            packed_round,
            source,
            sampling,
            .{},
            request_seed,
            end_tokens,
            max_emit_tokens,
            bias_mutant_delta,
        );
    }

    pub fn verifyTreeStochasticLazyFromSourceWithMasks(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        packed_round: *const spec_decode.PackedRound,
        source: RowLogitSource,
        sampling: Sampling,
        masks: suppress.SuppressMaskPair,
        request_seed: u64,
        end_tokens: []const i32,
        max_emit_tokens: ?usize,
        bias_mutant_delta: f64,
    ) spec_decode.VerifiedRound {
        var raw: spec_decode.quickdraft.VerifyResult = .{};
        raw.accepted_nodes[0] = 0;
        raw.accepted_nodes_len = 1;

        const n: usize = packed_round.len;
        const max_draft_accepts: usize = if (max_emit_tokens) |cap|
            (if (cap == 0) 0 else cap - 1)
        else
            spec_decode.MAX_VERIFY_TOKENS - 1;

        const rng = Philox4x32.init(request_seed, packed_round.round, 0);
        var draw_idx: u32 = 0;
        var cur: u16 = 0;

        if (max_emit_tokens == null or max_emit_tokens.? > 0) {
            while (true) {
                const dist = switch (source) {
                    .full => |rows| blk_f: {
                        const raw_slice: []const f32 = rows[cur] orelse &.{};
                        break :blk_f buildFilteredRowDistWithMasks(allocator, scratch, raw_slice, sampling, masks);
                    },
                    .topk => |tk| blk_t: {
                        const base = @as(usize, cur) * tk.k;
                        break :blk_t buildFilteredRowDistFromTopKWithMasks(
                            allocator,
                            scratch,
                            tk.vals[base .. base + tk.k],
                            tk.ids[base .. base + tk.k],
                            sampling,
                            masks,
                        );
                    },
                };

                var rejected: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
                var n_rej: usize = 0;
                var rem_mass: f64 = 1.0;
                var accepted_child: ?u16 = null;

                if (raw.emitted_len < max_draft_accepts) {
                    for (@as(usize, cur) + 1..n) |ci| {
                        const node = packed_round.tree.nodes[ci];
                        if (node.parent != cur) continue;
                        const tok_u: u32 = @intCast(node.token_id);
                        const p_base = if (sliceContainsU32(rejected[0..n_rej], tok_u)) 0.0 else dist.probOf(tok_u);
                        var p_tok: f64 = if (rem_mass > 1e-12) @min(1.0, p_base / rem_mass) else 0.0;
                        if (bias_mutant_delta != 0.0) {
                            p_tok = std.math.clamp(p_tok + bias_mutant_delta, 0.0, 1.0);
                        }
                        const u_acc: f64 = @floatCast(rng.uniformF32(draw_idx));
                        draw_idx +%= 1;

                        if (u_acc < p_tok) {
                            accepted_child = @intCast(ci);
                            break;
                        }
                        rem_mass = @max(0.0, rem_mass - p_base);
                        if (n_rej < rejected.len) {
                            rejected[n_rej] = tok_u;
                            n_rej += 1;
                        }
                    }
                }

                if (accepted_child) |child| {
                    const tok_u: u32 = @intCast(packed_round.tree.nodes[child].token_id);
                    if (spec_decode.isEndToken(end_tokens, tok_u)) {
                        raw.bonus_token = @intCast(tok_u);
                        raw.emitted_tokens[raw.emitted_len] = @intCast(tok_u);
                        raw.emitted_len += 1;
                        raw.stopped_on_eos = true;
                        break;
                    }
                    raw.emitted_tokens[raw.emitted_len] = @intCast(tok_u);
                    raw.emitted_len += 1;
                    raw.accepted_nodes[raw.accepted_nodes_len] = child;
                    raw.accepted_nodes_len += 1;
                    cur = child;
                } else {
                    const u_res: f64 = @floatCast(rng.uniformF32(draw_idx));
                    draw_idx +%= 1;
                    const bonus = dist.sampleResidual(rejected[0..n_rej], rem_mass, u_res);
                    raw.bonus_token = @intCast(bonus);
                    raw.emitted_tokens[raw.emitted_len] = @intCast(bonus);
                    raw.emitted_len += 1;
                    raw.stopped_on_eos = spec_decode.isEndToken(end_tokens, bonus);
                    break;
                }
            }
        }

        raw.terminal_node = cur;
        var compact_needed = false;
        for (raw.acceptedNodes(), 0..) |node_idx, i| {
            if (node_idx != i) {
                compact_needed = true;
                break;
            }
        }
        raw.kv_compact_needed = compact_needed;

        var out: spec_decode.VerifiedRound = .{
            .raw = raw,
            .accepted = @intCast(raw.draftAcceptedCount()),
            .k_commit = @intCast(raw.kvCommitLen()),
            .bonus_token = @intCast(raw.bonus_token),
            .stopped_on_eos = raw.stopped_on_eos,
            .emitted_len = raw.emitted_len,
        };
        for (raw.acceptedNodes(), 0..) |node_idx, i| {
            out.accepted_path[i] = node_idx;
            out.committed_tokens[i] = packed_round.tokens_u32[node_idx];
        }
        for (0..raw.emitted_len) |i| {
            out.emitted[i] = @intCast(raw.emitted_tokens[i]);
        }
        return out;
    }

    fn candBetter(_: void, a: SamplerCand, b: SamplerCand) bool {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.tok < b.tok;
    }

    /// In-place `O(N)` expected-time selection placing the exact top `k` candidates
    /// (by `candBetter`: logit desc, token id asc) into `items[0..k]` without sorting the tail.
    fn selectTopK(items: []SamplerCand, k: usize) void {
        if (k == 0 or k >= items.len) return;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (hi - lo > 1) {
            const mid = lo + (hi - lo) / 2;
            const last = hi - 1;
            // Median-of-3 pivot placed at `last`.
            if (candBetter({}, items[mid], items[lo])) std.mem.swap(SamplerCand, &items[lo], &items[mid]);
            if (candBetter({}, items[last], items[lo])) std.mem.swap(SamplerCand, &items[lo], &items[last]);
            if (candBetter({}, items[mid], items[last])) std.mem.swap(SamplerCand, &items[mid], &items[last]);
            const pivot = items[last];

            var store: usize = lo;
            var j: usize = lo;
            while (j < last) : (j += 1) {
                if (candBetter({}, items[j], pivot)) {
                    std.mem.swap(SamplerCand, &items[store], &items[j]);
                    store += 1;
                }
            }
            std.mem.swap(SamplerCand, &items[store], &items[last]);
            if (store == k) {
                return;
            } else if (store < k) {
                lo = store + 1;
            } else {
                hi = store;
            }
        }
    }

    fn sampleNextTokenAtPos(
        self: *Qwen4EngineRuntime,
        logits_opt: ?[]const f32,
        sampling: Sampling,
        request_seed: u64,
        emitted_pos: u64,
    ) u32 {
        const raw = logits_opt orelse return 0;
        if (raw.len == 0) return 0;
        return sampleNextTokenSliceWithUniform(
            self.allocator,
            &self.sampler_scratch,
            raw,
            sampling,
            .{ .model = self.model_suppress_mask },
            targetDrawUniform(request_seed, emitted_pos),
        );
    }

    fn sampleNextToken(
        self: *Qwen4EngineRuntime,
        logits_opt: ?[]const f32,
        sampling: Sampling,
        rng: *std.Random.DefaultPrng,
    ) u32 {
        const raw = logits_opt orelse return 0;
        if (raw.len == 0) return 0;
        return sampleNextTokenSliceWithMasks(
            self.allocator,
            &self.sampler_scratch,
            raw,
            sampling,
            .{ .model = self.model_suppress_mask },
            rng,
        );
    }

    fn emitFinished(sink: Sink, id: u64, reason: Reason, stats: *const Stats, verdict: Verdict) void {
        const ev: Event = .{
            .kind = .finished,
            .reason = reason,
            .has_stats = 1,
            .stats = stats.*,
            .verdict = verdict,
        };
        _ = sink.event(sink.ctx, id, &ev);
    }

    fn emitTokens(sink: Sink, id: u64, toks: []const u32, lps: []const Logprob) Action {
        var off: usize = 0;
        while (off < toks.len) {
            const n = @min(toks.len - off, MAX_EVENT_TOKENS);
            var ev: Event = .{ .kind = .tokens };
            ev.setTokens(toks[off .. off + n]);
            if (lps.len >= off + n) {
                ev.setLogprobs(lps[off .. off + n]);
            }
            const act = sink.event(sink.ctx, id, &ev);
            if (act == .stop) return .stop;
            off += n;
        }
        return .go;
    }

    fn sampleNextTokenSlice(
        allocator: std.mem.Allocator,
        raw_logits: []const f32,
        sampling: Sampling,
        rng: *std.Random.DefaultPrng,
    ) u32 {
        var scratch: SamplerScratch = .{};
        defer scratch.deinit(allocator);
        return sampleNextTokenSliceWithMasks(allocator, &scratch, raw_logits, sampling, .{}, rng);
    }

    pub fn sampleNextTokenSliceWithScratch(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        raw_logits: []const f32,
        sampling: Sampling,
        rng: *std.Random.DefaultPrng,
    ) u32 {
        return sampleNextTokenSliceWithMasks(allocator, scratch, raw_logits, sampling, .{}, rng);
    }

    pub fn sampleNextTokenSliceWithMasks(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        raw_logits: []const f32,
        sampling: Sampling,
        masks: suppress.SuppressMaskPair,
        rng: *std.Random.DefaultPrng,
    ) u32 {
        return sampleNextTokenSliceWithUniform(allocator, scratch, raw_logits, sampling, masks, rng.random().float(f64));
    }

    pub fn sampleNextTokenSliceWithUniform(
        allocator: std.mem.Allocator,
        scratch: *SamplerScratch,
        raw_logits: []const f32,
        sampling: Sampling,
        masks: suppress.SuppressMaskPair,
        u: f64,
    ) u32 {
        const dist = buildFilteredRowDistWithMasks(allocator, scratch, raw_logits, sampling, masks);
        return dist.sampleResidual(&.{}, 1.0, u);
    }

    /// Remaining tokens that may still be generated without exceeding either `max_tokens` or
    /// `context_window` (`kv_pos` is the number of tokens already committed in the KV cache).
    pub fn stepTokenBudget(emitted: u32, max_tokens: u32, kv_pos: u32, context_window: u32) u32 {
        return @min(max_tokens -| emitted, context_window -| kv_pos);
    }

    /// Maximum draft tokens for the next speculative round so `kv_pos + 1 + d_lim <= context_window`
    /// and `emitted + 1 + d_lim <= max_tokens`.
    pub fn nextSpecDraftLimit(emitted: u32, max_tokens: u32, kv_pos: u32, context_window: u32, max_draft: u32) u32 {
        const rem = stepTokenBudget(emitted, max_tokens, kv_pos, context_window);
        if (rem <= 1) return 0;
        return @min(max_draft, @min(spec_decode.MAX_DRAFT_TOKENS, rem - 1));
    }

    /// The longest draft at `kv_pos`: the drafter's limit, cut where plain decode changes to sparse attention (#84).
    fn maxDraftAt(self: *const Qwen4EngineRuntime, kv_pos: u32) u32 {
        return @min(self.internal_max_draft_tokens, vtable_mod.maxDraftAt(self.model_handle, kv_pos));
    }

    /// Formats one diagnostic prompt-copy trace line containing strictly numeric metrics
    /// (zero token IDs, zero decoded text). Emitted only when engine option `copy_trace=true`.
    pub fn formatCopyTraceLine(
        buf: []u8,
        round: u64,
        suffix: u32,
        drafted: u32,
        accepted: u32,
        streak: bool,
        copy_ms: f32,
    ) []const u8 {
        return std.fmt.bufPrint(
            buf,
            "qwen4[copy_trace]: round={d} suffix={d} drafted={d} accepted={d} streak={d} copy_ms={d:.2}\n",
            .{ round, suffix, drafted, accepted, @intFromBool(streak), copy_ms },
        ) catch "";
    }

    /// Computes `.copy -> .draft` transition billing: subtracts steady-state drafted round ms from
    /// the fused cold lazy-bootstrap CB latency so any bootstrap excess is attributed to the `.copy`
    /// round rather than polluting `observeMtpRound(drafts[k])`.
    pub fn computeCopyTransitionMs(copy_verify_ns: u64, fused_cm_ms: f32, steady_draft_ms: ?f32) f32 {
        const base_ms: f32 = if (steady_draft_ms) |sd|
            (if (std.math.isFinite(sd) and sd > 0) sd else fused_cm_ms)
        else
            fused_cm_ms;
        const boot_extra_ms: f32 = @max(@as(f32, 0.0), fused_cm_ms - base_ms);
        return (@as(f32, @floatFromInt(copy_verify_ns)) / 1.0e6) + boot_extra_ms;
    }

    /// The longest `.copy` draft at `kv_pos`: verify's decoupled copy cap, cut where plain decode
    /// changes to sparse attention (#84).
    fn maxCopyDraftAt(self: *const Qwen4EngineRuntime, kv_pos: u32) u32 {
        const cap = @max(self.internal_max_draft_tokens, self.internal_max_copy_draft_tokens);
        return @min(cap, vtable_mod.maxDraftAt(self.model_handle, kv_pos));
    }

    /// Plans the next MTP round with the round times that hold at its position.
    fn planMtpRound(self: *const Qwen4EngineRuntime, rs: *spec_decode.quickdraft.RoundSession) spec_decode.quickdraft.RoundPlan {
        if (rs.policy == .controlled) {
            if (vtable_mod.mtpRoundLadderAt(self.model_handle, rs.pos)) |ladder| rs.policy.controlled.ladder = ladder;
        }
        return rs.planRound() catch .plain;
    }

    /// Single-owner speculative verify dispatch across `.copy`, DFlash2 tree, fused-draft linear MTP,
    /// and standalone linear MTP rounds: greedy runs argmax verify, stochastic runs GPU Top-K (when
    /// eligible, e.g. card `top_k=20`) or full F32 logits verify.
    fn verifySpeculativeTreeForMode(
        self: *Qwen4EngineRuntime,
        slot: u32,
        tree: *const spec_tree.SpecTree,
        is_stochastic_spec: bool,
        use_gpu_topk_spec: bool,
        top_k: u32,
        target_argmax: []u32,
        stoch_v_logits: []?[]const f32,
        stoch_topk_vals: []f32,
        stoch_topk_ids: []i32,
    ) Verdict {
        if (use_gpu_topk_spec) {
            return vtable_mod.verifySpeculativeTreeTopK(
                self.model_handle,
                slot,
                tree,
                top_k,
                stoch_topk_vals,
                stoch_topk_ids,
            );
        }
        if (is_stochastic_spec) {
            return vtable_mod.verifySpeculativeTreeLogits(
                self.model_handle,
                slot,
                tree,
                stoch_v_logits,
            );
        }
        return vtable_mod.verifySpeculativeTree(
            self.model_handle,
            slot,
            tree,
            target_argmax,
        );
    }

    const SpecFallbackOutcome = union(enum) {
        continued: u32,
        stopped: Reason,
        failed: Verdict,
    };

    /// Single-owner speculative plain-step fallback (`n_draft == 0`, `RoundSession` `.plain`/`.copy`,
    /// post-cap plain decode, or forced `tool_gate` opener tokens): runs one `decodeStepSlice`,
    /// keeps `kv_pos`, `qd_sess`, and `round_sess_opt` synchronized, and emits the resulting token
    /// (or stops on EOS/sink).
    fn runSpecPlainFallback(
        self: *Qwen4EngineRuntime,
        req: *const QueuedReq,
        slot: u32,
        qd_sess: *spec_decode.QuickDraftSession,
        round_sess_opt: *?spec_decode.quickdraft.RoundSession,
        cur_root: u32,
        rem: u32,
        forced_tok: ?u32,
        req_seed: u64,
        stats: *Stats,
        kv_pos: *u32,
        emitted: *u32,
        clear_pending_plan: bool,
    ) SpecFallbackOutcome {
        if (clear_pending_plan) {
            if (round_sess_opt.*) |*rs| rs.clearPendingPlan();
        }
        if (req.cancelled.load(.acquire)) {
            if (!clear_pending_plan) {
                if (round_sess_opt.*) |*rs| rs.clearPendingPlan();
            }
            return .{ .stopped = .cancelled };
        }
        stats.rounds += 1;
        var d_logits: ?[]const f32 = null;
        var tk_vals: [MAX_GPU_TOPK]f32 = undefined;
        var tk_ids: [MAX_GPU_TOPK]i32 = undefined;
        var cuda_tok: u32 = 0;
        const on_cuda_gpu = self.samplesOnCuda(req);
        // As in plain decode: when GPU Top-K handles `k_req` (`1` for greedy, `<= 64` for card),
        // read only Top-K instead of transferring full logits to the host.
        const topk_req = if (!on_cuda_gpu and vtable_mod.supportsGpuTopK(self.model_handle))
            gpuTopKRequest(req.sampling, req.logprobs, self.model_info.vocab_size)
        else
            null;
        const t_plain0 = nowNs();
        const dv = if (on_cuda_gpu)
            vtable_mod.decodeStepCudaSampled(self.model_handle, slot, cur_root, makeCudaSamplerSpec(req.sampling, req_seed), &cuda_tok)
        else if (topk_req) |k_req|
            vtable_mod.decodeStepTopK(self.model_handle, slot, cur_root, k_req, tk_vals[0..k_req], tk_ids[0..k_req])
        else
            vtable_mod.decodeStepSlice(self.model_handle, slot, cur_root, &d_logits);
        if (!dv.isOk()) {
            if (!clear_pending_plan) {
                if (round_sess_opt.*) |*rs| rs.clearPendingPlan();
            }
            return .{ .failed = dv };
        }
        kv_pos.* += 1;
        if (req.cancelled.load(.acquire)) {
            if (!clear_pending_plan) {
                if (round_sess_opt.*) |*rs| rs.clearPendingPlan();
            }
            return .{ .stopped = .cancelled };
        }
        const t1: u32 = forced_tok orelse if (on_cuda_gpu) cuda_tok else if (topk_req) |k_req|
            (if (k_req == 1) @intCast(tk_ids[0]) else sampleNextTokenTopKWithUniform(
                self.allocator,
                &self.sampler_scratch,
                tk_vals[0..k_req],
                tk_ids[0..k_req],
                req.sampling,
                .{ .model = self.model_suppress_mask },
                targetDrawUniform(req_seed, emitted.*),
            ))
        else
            self.sampleNextTokenAtPos(d_logits, req.sampling, req_seed, emitted.*);
        if (round_sess_opt.* != null and forced_tok == null) {
            vtable_mod.observeMtpRound(self.model_handle, kv_pos.* - 1, 0, msSince(t_plain0));
        }
        _ = qd_sess.advancePlainStep(cur_root, t1, req.end_tokens, rem) catch {
            if (!clear_pending_plan) {
                if (round_sess_opt.*) |*rs| rs.clearPendingPlan();
            }
            return .{ .failed = Verdict.refuse(.failed, "quickdraft advancePlainStep failed") };
        };
        if (round_sess_opt.*) |*rs| _ = rs.commitPlain(@intCast(t1), req.end_tokens) catch {};
        if (self.shouldStopBeforeEmit(req, t1)) {
            return .{ .stopped = .stop };
        }
        const ta1 = [_]u32{t1};
        const act = emitTokens(req.sink, req.id, &ta1, &.{});
        emitted.* += 1;
        if (act == .stop) {
            return .{ .stopped = if (req.cancelled.load(.acquire)) .cancelled else .stop };
        }
        return .{ .continued = t1 };
    }

    fn initSoloSpecState(self: *Qwen4EngineRuntime, lane: *ActiveLane) Verdict {
        const req = lane.req;
        const drafter_kind = vtable_mod.activeDrafterKind(self.model_handle) orelse .mtp;
        lane.stats.spec_mode = encodeStrTrunc(MAX_SPEC_MODE_BYTES, if (drafter_kind == .dflash2) "dflash2" else "mtp");

        const is_pure_greedy = isPureGreedy(req.sampling);
        const use_chained_greedy = is_pure_greedy and !vtable_mod.usesCachedPle(self.model_handle);
        const use_selector_tree = noSamplingPenalties(req.sampling) and lane.has_df2_tree;
        const is_stochastic_spec = noSamplingPenalties(req.sampling) and !is_pure_greedy;
        const use_gpu_topk_spec = is_stochastic_spec and vtable_mod.supportsGpuTopKTree(self.model_handle) and usesGpuTopK(req.sampling, self.model_info.vocab_size);

        const mtp_ladder_opt: ?spec_decode.quickdraft.RoundLadder = if (drafter_kind == .mtp and !lane.has_df2_tree)
            vtable_mod.mtpRoundLadderAt(self.model_handle, @intCast(req.prompt.len))
        else
            null;

        const qd_sess = blk_qd: {
            if (drafter_kind == .dflash2) {
                if (vtable_mod.dflash2QuickDraftConfig(self.model_handle)) |df2_qd_cfg| {
                    break :blk_qd spec_decode.QuickDraftSession.createDFlash2(
                        self.allocator,
                        @intCast(req.prompt.len),
                        req.max_tokens -| lane.emitted,
                        lane.next_tok,
                        df2_qd_cfg,
                    ) catch return Verdict.refuse(.failed, "quickdraft dflash2 session init failed");
                }
            }
            const mtp_pool_cap = @max(self.internal_max_draft_tokens, self.internal_max_copy_draft_tokens);
            break :blk_qd spec_decode.QuickDraftSession.createMtp(
                self.allocator,
                @intCast(req.prompt.len),
                req.max_tokens -| lane.emitted,
                lane.next_tok,
                mtp_pool_cap,
            ) catch return Verdict.refuse(.failed, "quickdraft session init failed");
        };

        const use_round_session = drafter_kind == .mtp and !lane.has_df2_tree and vtable_mod.usesMtpRoundSession(self.model_handle);
        const effective_copy_max = @max(self.internal_max_draft_tokens, self.internal_max_copy_draft_tokens);
        const round_sess_opt: ?spec_decode.quickdraft.RoundSession = if (use_round_session)
            spec_decode.quickdraft.RoundSession.init(self.allocator, .{
                .prompt_len = @intCast(req.prompt.len),
                .max_tokens = req.max_tokens,
                .context_window = self.model_info.context_window,
                .raw_block = self.internal_max_draft_tokens + 1,
                .first_token = @intCast(lane.next_tok),
                .eos_tokens = req.end_tokens,
                .sampling = .{
                    .temperature = req.sampling.temperature,
                    .top_k = req.sampling.top_k,
                    .penalized = !noSamplingPenalties(req.sampling),
                    .logprobs_n = req.logprobs,
                },
                .ladder = mtp_ladder_opt,
                .every_round = false,
                .depth_bounds = .{
                    .min = 1,
                    .max = 0,
                },
                .copy_rule = .mtp_lookup,
                .copy_min_suffix = spec_decode.quickdraft.lookup.STRONG_SUFFIX,
                .copy_max_drafts = effective_copy_max,
                .prompt_tokens = req.prompt,
                .defer_prompt_index = true,
            }) catch null
        else
            null;

        const trace_rounds = blk_tr: {
            const raw = std.c.getenv("MLX_SERVE_QWEN4_MTP_ROUND_TRACE") orelse break :blk_tr false;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk_tr s.len > 0 and !std.mem.eql(u8, s, "0");
        };
        var forced_toks: std.ArrayList(u32) = .empty;
        if (std.c.getenv("MLX_SERVE_QWEN4_MTP_FORCE_FILE")) |fraw| {
            const fpath = std.mem.trim(u8, std.mem.span(fraw), " \t\r\n");
            if (fpath.len > 0) {
                if (pack_fs.readOperatorFile(self.allocator, fpath, 1024 * 1024)) |fbytes| {
                    defer self.allocator.free(fbytes);
                    var it = std.mem.tokenizeAny(u8, fbytes, " \t\r\n,");
                    while (it.next()) |tok_s| {
                        if (std.fmt.parseInt(u32, tok_s, 10)) |tid| {
                            forced_toks.append(self.allocator, tid) catch break;
                        } else |_| {}
                    }
                } else |_| {}
            }
        }
        var cur_root = lane.next_tok;
        if (forced_toks.items.len > 0) {
            if (trace_rounds) {
                std.debug.print("qwen4[mtp_tf_init]: prefill_tok={d} forced0={d} n_forced={d}\n", .{ lane.next_tok, forced_toks.items[0], forced_toks.items.len });
            }
            cur_root = forced_toks.items[0];
        }
        lane.solo_spec = .{
            .qd_sess = qd_sess,
            .round_sess_opt = round_sess_opt,
            .drafter_kind = drafter_kind,
            .has_df2_tree = lane.has_df2_tree,
            .cur_root = cur_root,
            .trace_rounds = trace_rounds,
            .forced_toks = forced_toks,
            .is_pure_greedy = is_pure_greedy,
            .use_chained_greedy = use_chained_greedy,
            .use_selector_tree = use_selector_tree,
            .is_stochastic_spec = is_stochastic_spec,
            .use_gpu_topk_spec = use_gpu_topk_spec,
            .ple_wait_before = vtable_mod.pleCacheStats(self.model_handle).wait_ns,
            .lazy_before = vtable_mod.mtpLazyStats(self.model_handle),
        };
        return Verdict.ok;
    }

    fn stepOneSpecRound(self: *Qwen4EngineRuntime, lane: *ActiveLane) SpecRoundStatus {
        if (!vtable_mod.verifyGpuSlotSeq(self.model_handle, lane.gpu_slot, lane.seq)) {
            return .{ .failed = Verdict.refuse(.failed, "gpu slot / ledger seq mismatch") };
        }
        const sp = &lane.solo_spec.?;
        const req = lane.req;
        const slot = lane.gpu_slot;
        const ctx_win = self.model_info.context_window;
        const qd_sess = sp.qd_sess;
        const drafter_kind = sp.drafter_kind;
        const has_df2_tree = sp.has_df2_tree;
        const use_chained_greedy = sp.use_chained_greedy;
        const use_selector_tree = sp.use_selector_tree;
        const is_stochastic_spec = sp.is_stochastic_spec;
        const use_gpu_topk_spec = sp.use_gpu_topk_spec;
        const trace_rounds = sp.trace_rounds;
        const forced_toks = &sp.forced_toks;
        const req_seed = lane.req_seed;
        const is_cuda_exec = vtable_mod.usesCudaExecutor(self.model_handle);
        const cuda_fast_sample = self.samplesOnCuda(req);
        _ = has_df2_tree;

        var stats = lane.stats;
        var tg_state = lane.tg_state;
        var kv_pos = lane.kv_pos;
        var emitted = lane.emitted;
        var round_sess_opt = sp.round_sess_opt;
        var cur_root = sp.cur_root;
        var acc_hist = sp.acc_hist;
        var depth_hist = sp.depth_hist;
        var tot_draft_ns = sp.tot_draft_ns;
        var tot_verify_ns = sp.tot_verify_ns;
        var tot_verify_gpu_ms = sp.tot_verify_gpu_ms;
        var tot_verify_cpu_ns = sp.tot_verify_cpu_ns;
        var tot_vis_rows = sp.tot_vis_rows;
        var tot_chain_ns = sp.tot_chain_ns;
        var tot_commit_ns = sp.tot_commit_ns;
        var fused_commit_draft_rounds = sp.fused_commit_draft_rounds;
        var fused_mtp_verify_consumed_rounds = sp.fused_mtp_verify_consumed_rounds;
        var copy_rounds = sp.copy_rounds;
        var df2_1sync_rounds = sp.df2_1sync_rounds;
        var spec_rounds = sp.spec_rounds;
        var tf_idx = sp.tf_idx;
        var next_tree_opt = sp.next_tree_opt;
        var next_mtp_draft_opt = sp.next_mtp_draft_opt;
        var next_mtp_verified_opt = sp.next_mtp_verified_opt;
        var next_rs_plan_opt = sp.next_rs_plan_opt;

        defer {
            lane.stats = stats;
            lane.tg_state = tg_state;
            lane.kv_pos = kv_pos;
            lane.emitted = emitted;
            lane.next_tok = cur_root;
            sp.round_sess_opt = round_sess_opt;
            sp.cur_root = cur_root;
            sp.acc_hist = acc_hist;
            sp.depth_hist = depth_hist;
            sp.tot_draft_ns = tot_draft_ns;
            sp.tot_verify_ns = tot_verify_ns;
            sp.tot_verify_gpu_ms = tot_verify_gpu_ms;
            sp.tot_verify_cpu_ns = tot_verify_cpu_ns;
            sp.tot_vis_rows = tot_vis_rows;
            sp.tot_chain_ns = tot_chain_ns;
            sp.tot_commit_ns = tot_commit_ns;
            sp.fused_commit_draft_rounds = fused_commit_draft_rounds;
            sp.fused_mtp_verify_consumed_rounds = fused_mtp_verify_consumed_rounds;
            sp.copy_rounds = copy_rounds;
            sp.df2_1sync_rounds = df2_1sync_rounds;
            sp.spec_rounds = spec_rounds;
            sp.tf_idx = tf_idx;
            sp.next_tree_opt = next_tree_opt;
            sp.next_mtp_draft_opt = next_mtp_draft_opt;
            sp.next_mtp_verified_opt = next_mtp_verified_opt;
            sp.next_rs_plan_opt = next_rs_plan_opt;
        }

        var finish_reason: Reason = .length;
        var ran_once: bool = false;
        while (emitted < req.max_tokens) {
            if (ran_once) return .continued;
            ran_once = true;
            if (req.cancelled.load(.acquire)) {
                next_tree_opt = null;
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                next_rs_plan_opt = null;
                finish_reason = .cancelled;
                break;
            }
            const rem = stepTokenBudget(emitted, req.max_tokens, kv_pos, ctx_win);
            if (rem == 0) {
                next_tree_opt = null;
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                next_rs_plan_opt = null;
                finish_reason = .length;
                break;
            }
            if (tg_state.isForcing()) {
                // Pause speculative drafting ONLY while actively forcing the few opener tokens;
                // advance trunk KV + quickdraft state through the single-owner plain step and
                // resume full speculation immediately after the last opener token.
                next_tree_opt = null;
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                const had_pre_plan = next_rs_plan_opt != null;
                next_rs_plan_opt = null;
                const forced_t = tg_state.apply(0);
                switch (self.runSpecPlainFallback(req, slot, qd_sess, &round_sess_opt, cur_root, rem, forced_t, req_seed, &stats, &kv_pos, &emitted, had_pre_plan)) {
                    .continued => |t1| {
                        cur_root = t1;
                        continue;
                    },
                    .stopped => |r_stop| {
                        finish_reason = r_stop;
                        break;
                    },
                    .failed => |fv| {
                        return .{ .failed = fv };
                    },
                }
            }
            if (rem <= 1) {
                // Final single token: plain decode_step (never draft past max_tokens or context_window).
                next_tree_opt = null;
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                next_rs_plan_opt = null;
                stats.rounds += 1;
                var d_logits: ?[]const f32 = null;
                var tk_vals: [MAX_GPU_TOPK]f32 = undefined;
                var tk_ids: [MAX_GPU_TOPK]i32 = undefined;
                var last_cuda_tok: u32 = 0;
                const topk_req = if (!cuda_fast_sample and vtable_mod.supportsGpuTopK(self.model_handle))
                    gpuTopKRequest(req.sampling, req.logprobs, self.model_info.vocab_size)
                else
                    null;
                const dv = if (cuda_fast_sample)
                    vtable_mod.decodeStepCudaSampled(self.model_handle, slot, cur_root, makeCudaSamplerSpec(req.sampling, req_seed), &last_cuda_tok)
                else if (topk_req) |k_req|
                    vtable_mod.decodeStepTopK(self.model_handle, slot, cur_root, k_req, tk_vals[0..k_req], tk_ids[0..k_req])
                else
                    vtable_mod.decodeStepSlice(self.model_handle, slot, cur_root, &d_logits);
                if (!dv.isOk()) {
                    return .{ .failed = dv };
                }
                kv_pos += 1;
                if (req.cancelled.load(.acquire)) {
                    finish_reason = .cancelled;
                    break;
                }
                const sampled_last: u32 = if (cuda_fast_sample) last_cuda_tok else if (topk_req) |k_req|
                    (if (k_req == 1) @intCast(tk_ids[0]) else sampleNextTokenTopKWithUniform(
                        self.allocator,
                        &self.sampler_scratch,
                        tk_vals[0..k_req],
                        tk_ids[0..k_req],
                        req.sampling,
                        .{ .model = self.model_suppress_mask },
                        targetDrawUniform(req_seed, emitted),
                    ))
                else
                    self.sampleNextTokenAtPos(d_logits, req.sampling, req_seed, emitted);
                const last_t = tg_state.apply(sampled_last);
                if (self.shouldStopBeforeEmit(req, last_t)) {
                    finish_reason = .stop;
                    break;
                }
                const ta_one = [_]u32{last_t};
                if (emitTokens(req.sink, req.id, &ta_one, &.{}) == .stop) {
                    finish_reason = if (req.cancelled.load(.acquire)) .cancelled else .stop;
                }
                emitted += 1;
                break;
            }

            // Drafter-agnostic speculative round (`2..MAX_VERIFY_TOKENS` rows) coordinated by `quickdraft`.
            var rs_plan_opt: ?spec_decode.quickdraft.RoundPlan = null;
            var is_copy_round = false;
            var copy_n_draft: u32 = 0;
            var copy_suffix_len: u32 = 0;
            var copy_draft_buf: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0);
            var d_lim: u32 = nextSpecDraftLimit(emitted, req.max_tokens, kv_pos, ctx_win, self.maxDraftAt(kv_pos));
            const copy_d_lim: u32 = nextSpecDraftLimit(emitted, req.max_tokens, kv_pos, ctx_win, self.maxCopyDraftAt(kv_pos));
            if (round_sess_opt) |*rs| {
                const rplan = if (next_rs_plan_opt) |pre_plan| blk_pre: {
                    next_rs_plan_opt = null;
                    break :blk_pre pre_plan;
                } else self.planMtpRound(rs);
                switch (rplan) {
                    .plain => {
                        next_mtp_draft_opt = null;
                        next_mtp_verified_opt = null;
                        switch (self.runSpecPlainFallback(req, slot, qd_sess, &round_sess_opt, cur_root, rem, null, req_seed, &stats, &kv_pos, &emitted, false)) {
                            .continued => |t1| {
                                _ = tg_state.apply(t1);
                                cur_root = t1;
                                continue;
                            },
                            .stopped => |r_stop| {
                                finish_reason = r_stop;
                                break;
                            },
                            .failed => |fv| {
                                return .{ .failed = fv };
                            },
                        }
                    },
                    .draft => |dr| {
                        rs_plan_opt = rplan;
                        d_lim = @min(d_lim, dr.cap);
                    },
                    .copy => |cp| {
                        next_mtp_draft_opt = null;
                        next_mtp_verified_opt = null;
                        const tree_drafts: u32 = @intCast(cp.tree.len -| 1);
                        const clamped: u32 = @min(@min(cp.drafts, tree_drafts), @min(copy_d_lim, spec_decode.MAX_DRAFT_TOKENS));
                        var copy_ok = (clamped > 0 and cp.tree.nodes[0].token_id == @as(i32, @intCast(cur_root)));
                        if (copy_ok) {
                            for (0..clamped) |ci| {
                                const tok_i = cp.tree.nodes[1 + ci].token_id;
                                if (tok_i < 0) {
                                    copy_ok = false;
                                    break;
                                }
                                copy_draft_buf[ci] = @intCast(tok_i);
                            }
                        }
                        if (!copy_ok) {
                            switch (self.runSpecPlainFallback(req, slot, qd_sess, &round_sess_opt, cur_root, rem, null, req_seed, &stats, &kv_pos, &emitted, true)) {
                                .continued => |t1| {
                                    _ = tg_state.apply(t1);
                                    cur_root = t1;
                                    continue;
                                },
                                .stopped => |r_stop| {
                                    finish_reason = r_stop;
                                    break;
                                },
                                .failed => |fv| {
                                    return .{ .failed = fv };
                                },
                            }
                        }
                        rs_plan_opt = rplan;
                        is_copy_round = true;
                        copy_n_draft = clamped;
                        copy_suffix_len = cp.suffix;
                    },
                }
            }
            var draft_buf: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0);
            var target_argmax: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
            var n_draft: u32 = 0;
            var packed_round: spec_decode.PackedRound = undefined;
            var cur_tree: spec_tree.SpecTree = undefined;
            var has_cur_tree = false;
            var stoch_v_logits: [spec_decode.MAX_VERIFY_TOKENS]?[]const f32 = @splat(null);
            var stoch_topk_vals: [spec_decode.MAX_VERIFY_TOKENS * MAX_GPU_TOPK]f32 = undefined;
            var stoch_topk_ids: [spec_decode.MAX_VERIFY_TOKENS * MAX_GPU_TOPK]i32 = undefined;
            var copy_verify_ns: u64 = 0;
            var df2_1sync_res_opt: ?vtable_mod.VerifyCommitAndDraftTreeResult = null;

            if (is_copy_round) {
                // Zero-draft-cost prompt-lookup `.copy` verify path: packs the linear
                // suffix-copied continuation directly into `verifySpeculativeTree`
                // (skipping MTP draft completely!) and advances all 4 subsystems +
                // MTP state + `RoundSession.CopyStats` atomically at commit.
                n_draft = copy_n_draft;
                @memcpy(draft_buf[0..n_draft], copy_draft_buf[0..n_draft]);
                cur_tree = spec_tree.SpecTree.fromLinearChain(cur_root, draft_buf[0..n_draft]) catch {
                    if (round_sess_opt) |*rs| rs.clearPendingPlan();
                    return .{ .failed = Verdict.refuse(.failed, "copy round SpecTree build failed") };
                };
                has_cur_tree = true;
                packed_round = qd_sess.packLinearRound(cur_root, draft_buf[0..n_draft]) catch {
                    if (round_sess_opt) |*rs| rs.clearPendingPlan();
                    return .{ .failed = Verdict.refuse(.failed, "quickdraft packLinearRound failed") };
                };
                if (packed_round.len != 1 + n_draft) {
                    if (round_sess_opt) |*rs| rs.clearPendingPlan();
                    qd_sess.abortRound(packed_round.round);
                    return .{ .failed = Verdict.refuse(.failed, "quickdraft copy packLinearRound truncated") };
                }
                const t_vr0 = nowNs();
                const vv = self.verifySpeculativeTreeForMode(
                    slot,
                    &cur_tree,
                    is_stochastic_spec,
                    use_gpu_topk_spec,
                    req.sampling.top_k,
                    &target_argmax,
                    &stoch_v_logits,
                    &stoch_topk_vals,
                    &stoch_topk_ids,
                );
                const vr_dt = nowNs() -| t_vr0;
                copy_verify_ns = vr_dt;
                tot_verify_ns += vr_dt;
                if (!vv.isOk()) {
                    if (round_sess_opt) |*rs| rs.clearPendingPlan();
                    qd_sess.abortRound(packed_round.round);
                    return .{ .failed = vv };
                }
                tot_verify_gpu_ms += vtable_mod.lastStepGpuMs(self.model_handle);
                if (req.cancelled.load(.acquire)) {
                    if (round_sess_opt) |*rs| rs.clearPendingPlan();
                    qd_sess.abortRound(packed_round.round);
                    finish_reason = .cancelled;
                    break;
                }
                copy_rounds += 1;
            } else if (use_selector_tree) {
                // Branching-tree DFlash2 selector path:
                // Round 0 runs standalone `draftSpeculativeTree`; Round N+1 consumes the tree
                // already drafted inside Round N's fused commit+draft or 1-sync round.
                if (next_tree_opt) |nt| {
                    cur_tree = nt;
                    next_tree_opt = null;
                } else {
                    const t_dr0 = nowNs();
                    const dr_v = vtable_mod.draftSpeculativeTree(
                        self.model_handle,
                        slot,
                        cur_root,
                        d_lim,
                        req.end_tokens,
                        &cur_tree,
                    );
                    tot_draft_ns += nowNs() -| t_dr0;
                    if (!dr_v.isOk()) {
                        return .{ .failed = dr_v };
                    }
                    if (req.cancelled.load(.acquire)) {
                        finish_reason = .cancelled;
                        break;
                    }
                }
                has_cur_tree = true;
                n_draft = @intCast(cur_tree.len -| 1);
                if (n_draft == 0) {
                    switch (self.runSpecPlainFallback(req, slot, qd_sess, &round_sess_opt, cur_root, rem, null, req_seed, &stats, &kv_pos, &emitted, true)) {
                        .continued => |t1| {
                            _ = tg_state.apply(t1);
                            cur_root = t1;
                            continue;
                        },
                        .stopped => |r_stop| {
                            finish_reason = r_stop;
                            break;
                        },
                        .failed => |fv| {
                            return .{ .failed = fv };
                        },
                    }
                }
                for (0..@min(@as(usize, n_draft), draft_buf.len)) |di| {
                    draft_buf[di] = cur_tree.tokens[1 + di];
                }
                const qd_tree = cur_tree.toQuickDraftTree();
                packed_round = qd_sess.packTreeRound(&qd_tree) catch {
                    return .{ .failed = Verdict.refuse(.failed, "quickdraft packTreeRound failed") };
                };
                const has_before_commit_hook: bool = if (comptime @import("builtin").is_test) blk_hk: {
                    self.mu.lockUncancelable(io);
                    const hk = self.test_before_commit_hook != null;
                    self.mu.unlock(io);
                    break :blk_hk hk;
                } else false;
                const host_has_model_mask = self.model_suppress_mask != null;
                const can_df2_1sync =
                    !is_stochastic_spec and
                    !use_gpu_topk_spec and
                    forced_toks.items.len == 0 and
                    !tg_state.isForcing() and
                    !has_before_commit_hook and
                    !req.cancelled.load(.acquire) and
                    !self.disable_df2_1sync_for_test.load(.acquire) and
                    vtable_mod.supportsVerifyCommitAndDraftNextTree(
                        self.model_handle,
                        slot,
                        &cur_tree,
                        req.end_tokens.len,
                        host_has_model_mask,
                    );
                if (can_df2_1sync) {
                    const max_possible_kv: u32 = kv_pos + @as(u32, cur_tree.len);
                    const df2_cap = vtable_mod.dflash2DraftCount(self.model_handle);
                    const min_next_d_lim = nextSpecDraftLimit(
                        emitted + @as(u32, cur_tree.len),
                        req.max_tokens,
                        max_possible_kv,
                        ctx_win,
                        self.maxDraftAt(max_possible_kv),
                    );
                    const next_max_draft_1sync: u32 = if (df2_cap > 0 and
                        min_next_d_lim >= df2_cap and
                        self.maxDraftAt(kv_pos + 1) == self.maxDraftAt(max_possible_kv))
                        df2_cap
                    else
                        0;
                    const think_end_arg: u32 = if (tg_state.waitingForThinkEnd()) tg_state.think_end else no_token;
                    var vcd_res: vtable_mod.VerifyCommitAndDraftTreeResult = undefined;
                    const t_vr0 = nowNs();
                    const vv = vtable_mod.verifyCommitAndDraftNextTree(
                        self.model_handle,
                        slot,
                        &cur_tree,
                        req.end_tokens,
                        rem,
                        req.max_tokens - emitted,
                        think_end_arg,
                        next_max_draft_1sync,
                        host_has_model_mask,
                        &vcd_res,
                    );
                    const vr_dt = nowNs() -| t_vr0;
                    tot_verify_ns += vr_dt;
                    tot_verify_gpu_ms += vtable_mod.lastStepGpuMs(self.model_handle);
                    if (!vv.isOk()) {
                        qd_sess.abortRound(packed_round.round);
                        return .{ .failed = vv };
                    }
                    @memcpy(target_argmax[0..packed_round.len], vcd_res.verify_argmax[0..packed_round.len]);
                    df2_1sync_res_opt = vcd_res;
                } else {
                    const t_vr0 = nowNs();
                    const vv = self.verifySpeculativeTreeForMode(
                        slot,
                        &cur_tree,
                        is_stochastic_spec,
                        use_gpu_topk_spec,
                        req.sampling.top_k,
                        &target_argmax,
                        &stoch_v_logits,
                        &stoch_topk_vals,
                        &stoch_topk_ids,
                    );
                    const vr_dt = nowNs() -| t_vr0;
                    tot_verify_ns += vr_dt;
                    tot_verify_gpu_ms += vtable_mod.lastStepGpuMs(self.model_handle);
                    if (!vv.isOk()) {
                        qd_sess.abortRound(packed_round.round);
                        return .{ .failed = vv };
                    }
                    if (req.cancelled.load(.acquire)) {
                        qd_sess.abortRound(packed_round.round);
                        finish_reason = .cancelled;
                        break;
                    }
                }
            } else if (!is_stochastic_spec and
                next_mtp_verified_opt != null and
                next_mtp_verified_opt.?.root_token == cur_root and
                next_mtp_verified_opt.?.len > 0 and
                next_mtp_verified_opt.?.len <= d_lim)
            {
                // Round N+1 greedy MTP 1-sync path: BOTH draft AND read-only target verify
                // already completed inside Round N's fused `commitAndDraftVerifyNextMtp` StepScope.
                const pre = next_mtp_verified_opt.?;
                next_mtp_verified_opt = null;
                next_mtp_draft_opt = null;
                fused_mtp_verify_consumed_rounds += 1;
                n_draft = pre.len;
                @memcpy(draft_buf[0..n_draft], pre.tokens[0..n_draft]);
                @memcpy(target_argmax[0 .. 1 + n_draft], pre.verify_argmax[0 .. 1 + n_draft]);
                packed_round = qd_sess.packLinearRound(cur_root, draft_buf[0..n_draft]) catch {
                    return .{ .failed = Verdict.refuse(.failed, "quickdraft packTrees failed") };
                };
            } else if (next_mtp_draft_opt != null and next_mtp_draft_opt.?.root_token == cur_root and next_mtp_draft_opt.?.len > 0) {
                // Round N+1 MTP linear path: consumes the draft chain already produced inside
                // Round N's fused `commitAndDraftNextMtp` CB and runs verify ONLY (zero draft CB!).
                const pre_draft = next_mtp_draft_opt.?;
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                n_draft = @min(pre_draft.len, d_lim);
                if (n_draft == 0) {
                    switch (self.runSpecPlainFallback(req, slot, qd_sess, &round_sess_opt, cur_root, rem, null, req_seed, &stats, &kv_pos, &emitted, true)) {
                        .continued => |t1| {
                            _ = tg_state.apply(t1);
                            cur_root = t1;
                            continue;
                        },
                        .stopped => |r_stop| {
                            finish_reason = r_stop;
                            break;
                        },
                        .failed => |fv| {
                            return .{ .failed = fv };
                        },
                    }
                }
                @memcpy(draft_buf[0..n_draft], pre_draft.tokens[0..n_draft]);
                packed_round = qd_sess.packLinearRound(cur_root, draft_buf[0..n_draft]) catch {
                    return .{ .failed = Verdict.refuse(.failed, "quickdraft packTrees failed") };
                };
                cur_tree = spec_tree.SpecTree.fromLinearChain(cur_root, draft_buf[0..n_draft]) catch {
                    qd_sess.abortRound(packed_round.round);
                    return .{ .failed = Verdict.refuse(.failed, "SpecTree.fromLinearChain failed") };
                };
                has_cur_tree = true;
                const t_vr0 = nowNs();
                const vv = self.verifySpeculativeTreeForMode(
                    slot,
                    &cur_tree,
                    is_stochastic_spec,
                    use_gpu_topk_spec,
                    req.sampling.top_k,
                    &target_argmax,
                    &stoch_v_logits,
                    &stoch_topk_vals,
                    &stoch_topk_ids,
                );
                tot_verify_ns += nowNs() -| t_vr0;
                if (!vv.isOk()) {
                    qd_sess.abortRound(packed_round.round);
                    return .{ .failed = vv };
                }
                tot_verify_gpu_ms += vtable_mod.lastStepGpuMs(self.model_handle);
                if (n_draft == pre_draft.len) {
                    vtable_mod.observeMtpRound(self.model_handle, kv_pos, n_draft, pre_draft.commit_ms + msSince(t_vr0));
                }
                if (req.cancelled.load(.acquire)) {
                    qd_sess.abortRound(packed_round.round);
                    finish_reason = .cancelled;
                    break;
                }
            } else if (is_cuda_exec or use_chained_greedy) {
                // D3: 1-CB chained GPU-argmax (or CUDA lossless GPU stochastic) draft -> verify -> finite check.
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                const t_ch0 = nowNs();
                const ch_v = if (is_cuda_exec)
                    vtable_mod.runCudaSpeculativeRound(
                        self.model_handle,
                        slot,
                        cur_root,
                        d_lim,
                        if (isGreedySampling(req.sampling)) null else makeCudaSamplerSpec(req.sampling, req_seed),
                        &draft_buf,
                        &target_argmax,
                        &n_draft,
                    )
                else
                    vtable_mod.runGreedySpeculativeRound(
                        self.model_handle,
                        slot,
                        cur_root,
                        d_lim,
                        &draft_buf,
                        &target_argmax,
                        &n_draft,
                    );
                const ch_dt = nowNs() -| t_ch0;
                tot_chain_ns += ch_dt;
                tot_verify_ns += ch_dt;
                if (!ch_v.isOk()) {
                    return .{ .failed = ch_v };
                }
                if (req.cancelled.load(.acquire)) {
                    finish_reason = .cancelled;
                    break;
                }
                if (n_draft == 0) {
                    switch (self.runSpecPlainFallback(req, slot, qd_sess, &round_sess_opt, cur_root, rem, null, req_seed, &stats, &kv_pos, &emitted, true)) {
                        .continued => |t1| {
                            _ = tg_state.apply(t1);
                            cur_root = t1;
                            continue;
                        },
                        .stopped => |r_stop| {
                            finish_reason = r_stop;
                            break;
                        },
                        .failed => |fv| {
                            return .{ .failed = fv };
                        },
                    }
                }
                packed_round = qd_sess.packLinearRound(cur_root, draft_buf[0..n_draft]) catch {
                    return .{ .failed = Verdict.refuse(.failed, "quickdraft packTrees failed") };
                };
            } else {
                const t_dr0 = nowNs();
                const dr_v = vtable_mod.draftLinearStep(self.model_handle, slot, cur_root, d_lim, &draft_buf, null, &n_draft);
                tot_draft_ns += nowNs() -| t_dr0;
                if (!dr_v.isOk()) {
                    return .{ .failed = dr_v };
                }
                if (req.cancelled.load(.acquire)) {
                    finish_reason = .cancelled;
                    break;
                }
                if (n_draft == 0) {
                    switch (self.runSpecPlainFallback(req, slot, qd_sess, &round_sess_opt, cur_root, rem, null, req_seed, &stats, &kv_pos, &emitted, true)) {
                        .continued => |t1| {
                            _ = tg_state.apply(t1);
                            cur_root = t1;
                            continue;
                        },
                        .stopped => |r_stop| {
                            finish_reason = r_stop;
                            break;
                        },
                        .failed => |fv| {
                            return .{ .failed = fv };
                        },
                    }
                }

                packed_round = qd_sess.packLinearRound(cur_root, draft_buf[0..n_draft]) catch {
                    return .{ .failed = Verdict.refuse(.failed, "quickdraft packTrees failed") };
                };

                cur_tree = spec_tree.SpecTree.fromLinearChain(cur_root, draft_buf[0..n_draft]) catch {
                    qd_sess.abortRound(packed_round.round);
                    return .{ .failed = Verdict.refuse(.failed, "SpecTree.fromLinearChain failed") };
                };
                has_cur_tree = true;
                const t_vr0 = nowNs();
                const vv = self.verifySpeculativeTreeForMode(
                    slot,
                    &cur_tree,
                    is_stochastic_spec,
                    use_gpu_topk_spec,
                    req.sampling.top_k,
                    &target_argmax,
                    &stoch_v_logits,
                    &stoch_topk_vals,
                    &stoch_topk_ids,
                );
                tot_verify_ns += nowNs() -| t_vr0;
                if (!vv.isOk()) {
                    qd_sess.abortRound(packed_round.round);
                    return .{ .failed = vv };
                }
                tot_verify_gpu_ms += vtable_mod.lastStepGpuMs(self.model_handle);
                if (req.cancelled.load(.acquire)) {
                    qd_sess.abortRound(packed_round.round);
                    finish_reason = .cancelled;
                    break;
                }
            }
            var eval_target = target_argmax;
            if (forced_toks.items.len > 0) {
                // Teacher-forced oracle: evaluate our drafter against the exact reference completion!
                if (has_cur_tree) {
                    for (0..packed_round.len) |vi| {
                        const depth: usize = cur_tree.depths[vi];
                        var path_ok = true;
                        var walk: i16 = @intCast(vi);
                        while (walk >= 0) {
                            const wu: usize = @intCast(walk);
                            const fpos = tf_idx + @as(usize, cur_tree.depths[wu]);
                            if (fpos >= forced_toks.items.len or cur_tree.tokens[wu] != forced_toks.items[fpos]) {
                                path_ok = false;
                                break;
                            }
                            walk = cur_tree.parents[wu];
                        }
                        const fi = tf_idx + 1 + depth;
                        if (path_ok and fi < forced_toks.items.len) {
                            eval_target[vi] = forced_toks.items[fi];
                        }
                    }
                } else {
                    for (0..packed_round.len) |vi| {
                        const fi = tf_idx + 1 + vi;
                        if (fi < forced_toks.items.len) {
                            eval_target[vi] = forced_toks.items[fi];
                        }
                    }
                }
            }
            var verdict = switch (selectSpecVerdictMode(is_stochastic_spec, is_cuda_exec, drafter_kind)) {
                .cpu_mtp_stochastic => blk_td: {
                    const t_sv0 = nowNs();
                    const src: RowLogitSource = if (use_gpu_topk_spec) .{
                        .topk = .{
                            .k = @intCast(req.sampling.top_k),
                            .vals = stoch_topk_vals[0 .. packed_round.len * @as(usize, req.sampling.top_k)],
                            .ids = stoch_topk_ids[0 .. packed_round.len * @as(usize, req.sampling.top_k)],
                        },
                    } else .{
                        .full = stoch_v_logits[0..packed_round.len],
                    };
                    if (forced_toks.items.len == 0) {
                        const vis = drawTargetTokensLazyFromSourceWithMasks(
                            self.allocator,
                            &self.sampler_scratch,
                            &packed_round,
                            src,
                            req.sampling,
                            .{ .model = self.model_suppress_mask },
                            req_seed,
                            emitted,
                            req.end_tokens,
                            rem,
                            eval_target[0..packed_round.len],
                        );
                        tot_vis_rows += vis;
                    }
                    const v = qd_sess.verifyGreedy(&packed_round, eval_target[0..packed_round.len], req.end_tokens, rem) catch {
                        qd_sess.abortRound(packed_round.round);
                        return .{ .failed = Verdict.refuse(.failed, "quickdraft verifyGreedyWithOptions failed") };
                    };
                    const sv_dt = nowNs() -| t_sv0;
                    tot_verify_ns += sv_dt;
                    tot_verify_cpu_ns += sv_dt;
                    break :blk_td v;
                },
                .cpu_tree_stochastic => blk_sv: {
                    const t_sv0 = nowNs();
                    const src: RowLogitSource = if (use_gpu_topk_spec) .{
                        .topk = .{
                            .k = @intCast(req.sampling.top_k),
                            .vals = stoch_topk_vals[0 .. packed_round.len * @as(usize, req.sampling.top_k)],
                            .ids = stoch_topk_ids[0 .. packed_round.len * @as(usize, req.sampling.top_k)],
                        },
                    } else .{
                        .full = stoch_v_logits[0..packed_round.len],
                    };
                    const v = verifyTreeStochasticLazyFromSourceWithMasks(
                        self.allocator,
                        &self.sampler_scratch,
                        &packed_round,
                        src,
                        req.sampling,
                        .{ .model = self.model_suppress_mask },
                        req_seed,
                        req.end_tokens,
                        rem,
                        0.0,
                    );
                    const sv_dt = nowNs() -| t_sv0;
                    tot_verify_ns += sv_dt;
                    tot_verify_cpu_ns += sv_dt;
                    tot_vis_rows += v.k_commit;
                    break :blk_sv v;
                },
                .pre_sampled_target => blk_gv: {
                    const t_gv0 = nowNs();
                    const v = qd_sess.verifyGreedy(&packed_round, eval_target[0..packed_round.len], req.end_tokens, rem) catch {
                        qd_sess.abortRound(packed_round.round);
                        return .{ .failed = Verdict.refuse(.failed, "quickdraft verifyGreedyWithOptions failed") };
                    };
                    tot_verify_cpu_ns += nowNs() -| t_gv0;
                    break :blk_gv v;
                },
            };
            if (trace_rounds) {
                if (packed_round.len > 3 or (has_cur_tree and !cur_tree.isLinearChain())) {
                    var p_buf: [128]u8 = undefined;
                    var d_buf: [256]u8 = undefined;
                    var t_buf: [256]u8 = undefined;
                    var path_buf: [128]u8 = undefined;
                    std.debug.print(
                        "qwen4[spec_round]: r={d} pos={d} w={d} root={d} p=[{s}] d=[{s}] t=[{s}] path=[{s}] acc={d}\n",
                        .{
                            spec_rounds,
                            @as(usize, req.prompt.len) + tf_idx,
                            packed_round.len,
                            cur_root,
                            fmtSliceI16(&p_buf, packed_round.parents[0..packed_round.len]),
                            fmtSliceU32(&d_buf, packed_round.tokens_u32[1..packed_round.len]),
                            fmtSliceU32(&t_buf, target_argmax[0..packed_round.len]),
                            fmtSliceU32(&path_buf, verdict.acceptedPathSlice()),
                            verdict.accepted,
                        },
                    );
                } else {
                    std.debug.print(
                        "qwen4[mtp_round]: r={d} pos={d} root={d} d=[{d},{d}] t=[{d},{d},{d}] ref=[{d},{d},{d}] acc={d}\n",
                        .{
                            spec_rounds,
                            @as(usize, req.prompt.len) + tf_idx,
                            cur_root,
                            draft_buf[0],
                            if (n_draft > 1) draft_buf[1] else 0,
                            target_argmax[0],
                            if (packed_round.len > 1) target_argmax[1] else 0,
                            if (packed_round.len > 2) target_argmax[2] else 0,
                            eval_target[0],
                            if (packed_round.len > 1) eval_target[1] else 0,
                            if (packed_round.len > 2) eval_target[2] else 0,
                            verdict.accepted,
                        },
                    );
                }
            }
            // If waiting for `think_end`, check emitted tokens and truncate BEFORE commit
            // so KV cache and drafter state stop cleanly at `think_end` and force the opener next.
            var tg_effect: ToolGateState.SpecVerdictEffect = .none;
            if (tg_state.waitingForThinkEnd()) {
                const pre_emit_cnt: usize = if (verdict.stopped_on_eos)
                    (if (verdict.emitted_len > 0) verdict.emitted_len - 1 else 0)
                else
                    @min(verdict.emitted_len, @as(usize, req.max_tokens - emitted));
                tg_effect = tg_state.applyToSpeculativeVerdict(&verdict, pre_emit_cnt);
            }
            tf_idx += verdict.k_commit;

            // Never emit EOS tokens (matching `quickengine` and `mlx-serve`).
            const emit_cnt: usize = if (verdict.stopped_on_eos)
                (if (verdict.emitted_len > 0) verdict.emitted_len - 1 else 0)
            else
                @min(verdict.emitted_len, @as(usize, req.max_tokens - emitted));

            const next_root = verdict.bonus_token;
            const next_kv_pos: u32 = kv_pos + verdict.k_commit;
            const next_emitted: u32 = emitted + @as(u32, @intCast(emit_cnt));
            const next_d_lim: u32 = nextSpecDraftLimit(
                next_emitted,
                req.max_tokens,
                next_kv_pos,
                ctx_win,
                self.maxDraftAt(next_kv_pos),
            );
            const will_continue_tree = use_selector_tree and
                !verdict.stopped_on_eos and
                !tg_state.isForcing() and
                next_d_lim > 0 and
                !req.cancelled.load(.acquire) and
                forced_toks.items.len == 0;
            const can_fuse_mtp = (drafter_kind == .mtp) and
                !use_selector_tree and
                vtable_mod.supportsFusedMtpCommitDraft(self.model_handle) and
                !verdict.stopped_on_eos and
                !tg_state.isForcing() and
                next_d_lim > 0 and
                !req.cancelled.load(.acquire) and
                forced_toks.items.len == 0;

            if (comptime @import("builtin").is_test) {
                self.mu.lockUncancelable(io);
                const hook = self.test_before_commit_hook;
                const hctx = self.test_before_commit_ctx;
                self.mu.unlock(io);
                if (hook) |fn_ptr| fn_ptr(hctx, req.id);
            }
            if (df2_1sync_res_opt == null and req.cancelled.load(.acquire)) {
                if (round_sess_opt) |*rs| rs.clearPendingPlan();
                qd_sess.abortRound(packed_round.round);
                next_tree_opt = null;
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                next_rs_plan_opt = null;
                finish_reason = .cancelled;
                break;
            }

            // When fusing Round N+1 MTP draft into Round N's commit CB, commit Round N in
            // `RoundSession` and plan Round N+1 up front so we draft the exact authoritative
            // width (or 0 if `RoundSession` chooses `.plain`/`.copy` or `next_d_lim == 0`).
            var rs_committed_early = false;
            var next_mtp_cap: u32 = 0;
            if (can_fuse_mtp) {
                if (round_sess_opt) |*rs| {
                    if (rs_plan_opt) |*rplan| {
                        var acc_i32: [spec_decode.MAX_DRAFT_TOKENS]i32 = @splat(0);
                        const n_acc: usize = @min(@as(usize, verdict.accepted), acc_i32.len);
                        for (0..n_acc) |ai| acc_i32[ai] = @intCast(verdict.committed_tokens[1 + ai]);
                        _ = rs.commitSpec(rplan, acc_i32[0..n_acc], @intCast(verdict.bonus_token), n_draft, req.end_tokens) catch {
                            rs.clearPendingPlan();
                        };
                        rs_committed_early = true;
                    }
                    const pre_plan = self.planMtpRound(rs);
                    next_rs_plan_opt = pre_plan;
                    next_mtp_cap = switch (pre_plan) {
                        .draft => |dr| @min(next_d_lim, dr.cap),
                        .plain, .copy => 0,
                    };
                } else {
                    next_mtp_cap = next_d_lim;
                }
            }

            // Commit GPU 4 subsystems atomically first (fusing Round N+1 DFlash2 tree, or
            // consuming an already-committed 1-sync greedy DFlash2 result, or 1-sync greedy
            // MTP draft+verify, or sampled/cached-PLE MTP draft), then commit
            // `quickdraft.BatchDraftPool`.
            var copy_round_ms: f32 = 0.0;
            const t_cm0 = nowNs();
            const cv = if (df2_1sync_res_opt) |vcd| blk_cm: {
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                const gpu_cpu_ok =
                    vcd.k_commit == verdict.k_commit and
                    vcd.bonus_token == verdict.bonus_token and
                    vcd.stopped_on_eos == verdict.stopped_on_eos and
                    vcd.emitted_len == verdict.emitted_len and
                    std.mem.eql(u32, verdict.acceptedPathSlice(), vcd.accepted_path[0..vcd.k_commit]);
                if (!gpu_cpu_ok) {
                    next_tree_opt = null;
                    break :blk_cm Verdict.refuse(.failed, "df2 1sync gpu/cpu verdict mismatch");
                }
                df2_1sync_rounds += 1;
                if (will_continue_tree) {
                    if (vcd.next_tree) |nt| {
                        if (nt.len >= 2 and nt.len - 1 <= next_d_lim) {
                            next_tree_opt = nt;
                            fused_commit_draft_rounds += 1;
                        } else {
                            next_tree_opt = null;
                        }
                    } else {
                        next_tree_opt = null;
                    }
                } else {
                    next_tree_opt = null;
                }
                break :blk_cm Verdict.ok;
            } else if (will_continue_tree) blk_cm: {
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                var next_tree: spec_tree.SpecTree = undefined;
                const v = vtable_mod.commitAndDraftNextTree(
                    self.model_handle,
                    slot,
                    verdict.accepted,
                    verdict.committed_tokens[0..verdict.k_commit],
                    verdict.acceptedPathSlice(),
                    next_root,
                    next_d_lim,
                    req.end_tokens,
                    &next_tree,
                );
                if (v.isOk()) {
                    next_tree_opt = next_tree;
                    fused_commit_draft_rounds += 1;
                }
                break :blk_cm v;
            } else if (next_mtp_cap > 0 and use_chained_greedy) blk_cm: {
                next_tree_opt = null;
                next_mtp_draft_opt = null;
                var next_mtp_buf: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0);
                var next_ver_buf: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
                var next_mtp_n: u32 = 0;
                const allow_lazy_predraft = (next_emitted + 1 < req.max_tokens);
                const v = vtable_mod.commitAndDraftVerifyNextMtpLazy(
                    self.model_handle,
                    slot,
                    verdict.accepted,
                    verdict.committed_tokens[0..verdict.k_commit],
                    verdict.acceptedPathSlice(),
                    next_root,
                    next_mtp_cap,
                    req.end_tokens,
                    allow_lazy_predraft,
                    next_mtp_buf[0..next_mtp_cap],
                    next_ver_buf[0 .. 1 + next_mtp_cap],
                    &next_mtp_n,
                );
                const cm_ms = msSince(t_cm0);
                if (v.isOk() and next_mtp_n > 0) {
                    if (is_copy_round) {
                        // Fix (A1 + A2): `.copy -> .draft` runs cold lazy bootstrap
                        // (`pending_mtp_lazy == null`). Never pollute `drafts[next_mtp_n]`
                        // with bootstrap latency; attribute excess above steady `drafts[next_mtp_n]`
                        // to this `.copy` round via `observeMtpCopyRound`.
                        const steady_ms: ?f32 = if (vtable_mod.mtpRoundLadderAt(self.model_handle, next_kv_pos)) |lad|
                            lad.drafts[next_mtp_n]
                        else
                            null;
                        copy_round_ms = computeCopyTransitionMs(copy_verify_ns, cm_ms, steady_ms);
                        if (round_sess_opt != null and forced_toks.items.len == 0 and n_draft > 0) {
                            vtable_mod.observeMtpCopyRound(self.model_handle, kv_pos, n_draft, copy_round_ms);
                        }
                    } else {
                        vtable_mod.observeMtpRound(self.model_handle, next_kv_pos, next_mtp_n, cm_ms);
                    }
                    next_mtp_verified_opt = .{
                        .tokens = next_mtp_buf,
                        .verify_argmax = next_ver_buf,
                        .len = next_mtp_n,
                        .root_token = next_root,
                    };
                    fused_commit_draft_rounds += 1;
                } else {
                    if (is_copy_round and v.isOk()) {
                        copy_round_ms = (@as(f32, @floatFromInt(copy_verify_ns)) / 1.0e6) + cm_ms;
                        if (round_sess_opt != null and forced_toks.items.len == 0 and n_draft > 0) {
                            vtable_mod.observeMtpCopyRound(self.model_handle, kv_pos, n_draft, copy_round_ms);
                        }
                    }
                    next_mtp_verified_opt = null;
                }
                break :blk_cm v;
            } else if (next_mtp_cap > 0) blk_cm: {
                next_tree_opt = null;
                next_mtp_verified_opt = null;
                var next_mtp_buf: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0);
                var next_mtp_n: u32 = 0;
                const v = vtable_mod.commitAndDraftNextMtp(
                    self.model_handle,
                    slot,
                    verdict.accepted,
                    verdict.committed_tokens[0..verdict.k_commit],
                    verdict.acceptedPathSlice(),
                    next_root,
                    next_mtp_cap,
                    next_mtp_buf[0..next_mtp_cap],
                    &next_mtp_n,
                );
                if (is_copy_round and v.isOk()) {
                    // With drafts the commit counts for the next round (`commit_ms`), as for rounds with drafts.
                    copy_round_ms = @as(f32, @floatFromInt(copy_verify_ns)) / 1.0e6;
                    if (next_mtp_n == 0) copy_round_ms += msSince(t_cm0);
                    if (round_sess_opt != null and forced_toks.items.len == 0 and n_draft > 0) {
                        vtable_mod.observeMtpCopyRound(self.model_handle, kv_pos, n_draft, copy_round_ms);
                    }
                }
                if (v.isOk() and next_mtp_n > 0) {
                    next_mtp_draft_opt = .{
                        .tokens = next_mtp_buf,
                        .len = next_mtp_n,
                        .root_token = next_root,
                        .commit_ms = msSince(t_cm0),
                    };
                    fused_commit_draft_rounds += 1;
                } else {
                    next_mtp_draft_opt = null;
                }
                break :blk_cm v;
            } else blk_cm: {
                next_tree_opt = null;
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                const v = vtable_mod.commitSpeculativeTree(
                    self.model_handle,
                    slot,
                    verdict.accepted,
                    verdict.committed_tokens[0..verdict.k_commit],
                    verdict.acceptedPathSlice(),
                );
                if (is_copy_round and v.isOk()) {
                    const copy_cm_ns = nowNs() -| t_cm0;
                    copy_round_ms = @as(f32, @floatFromInt(copy_verify_ns + copy_cm_ns)) / 1.0e6;
                    if (round_sess_opt != null and forced_toks.items.len == 0 and n_draft > 0) {
                        vtable_mod.observeMtpCopyRound(self.model_handle, kv_pos, n_draft, copy_round_ms);
                    }
                }
                break :blk_cm v;
            };
            tot_commit_ns += nowNs() -| t_cm0;
            if (!cv.isOk()) {
                next_tree_opt = null;
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                next_rs_plan_opt = null;
                qd_sess.abortRound(packed_round.round);
                return .{ .failed = cv };
            }
            kv_pos = next_kv_pos;
            const effective_drafted: u32 = if (tg_effect == .truncated) verdict.accepted else n_draft;
            _ = qd_sess.commitRound(packed_round.round, &verdict, effective_drafted) catch {
                return .{ .failed = Verdict.refuse(.failed, "quickdraft commitSingleSlot failed") };
            };
            if (!rs_committed_early) {
                if (round_sess_opt) |*rs| {
                    if (rs_plan_opt) |*rplan| {
                        var acc_i32: [spec_decode.MAX_DRAFT_TOKENS]i32 = @splat(0);
                        const n_acc: usize = @min(@as(usize, verdict.accepted), acc_i32.len);
                        for (0..n_acc) |ai| acc_i32[ai] = @intCast(verdict.committed_tokens[1 + ai]);
                        _ = rs.commitSpec(rplan, acc_i32[0..n_acc], @intCast(verdict.bonus_token), n_draft, req.end_tokens) catch {
                            rs.clearPendingPlan();
                        };
                    }
                }
            }

            stats.rounds += 1;
            spec_rounds += 1;
            if (self.copy_trace and is_copy_round) {
                var trace_buf: [160]u8 = undefined;
                const line = formatCopyTraceLine(
                    &trace_buf,
                    stats.rounds,
                    copy_suffix_len,
                    n_draft,
                    verdict.accepted,
                    n_draft > 0 and verdict.accepted == n_draft,
                    copy_round_ms,
                );
                if (line.len > 0) std.debug.print("{s}", .{line});
            }
            stats.drafted += effective_drafted;
            stats.accepted += verdict.accepted;
            acc_hist[@min(verdict.accepted, spec_decode.MAX_VERIFY_TOKENS - 1)] += 1;
            depth_hist[@min(n_draft, spec_decode.MAX_VERIFY_TOKENS - 1)] += 1;

            if (df2_1sync_res_opt != null and req.cancelled.load(.acquire)) {
                next_tree_opt = null;
                finish_reason = .cancelled;
                break;
            }

            if (emit_cnt > 0) {
                const act = emitTokens(req.sink, req.id, verdict.emitted[0..emit_cnt], &.{});
                emitted += @intCast(emit_cnt);
                if (act == .stop) {
                    next_tree_opt = null;
                    next_mtp_draft_opt = null;
                    next_mtp_verified_opt = null;
                    next_rs_plan_opt = null;
                    finish_reason = if (req.cancelled.load(.acquire)) .cancelled else .stop;
                    break;
                }
            }
            if (verdict.stopped_on_eos) {
                next_tree_opt = null;
                next_mtp_draft_opt = null;
                next_mtp_verified_opt = null;
                next_rs_plan_opt = null;
                finish_reason = .stop;
                break;
            }
            cur_root = next_root;
        }
        return .{ .finished = finish_reason };
    }

    fn flushSoloSpecSummary(self: *Qwen4EngineRuntime, lane: *ActiveLane) void {
        const sp = if (lane.solo_spec) |*s| s else return;
        self.last_fused_commit_draft_rounds.store(sp.fused_commit_draft_rounds, .release);
        self.last_fused_mtp_verify_consumed_rounds.store(sp.fused_mtp_verify_consumed_rounds, .release);
        self.last_copy_rounds.store(sp.copy_rounds, .release);
        self.last_df2_1sync_rounds.store(sp.df2_1sync_rounds, .release);
        if (lane.stats.drafted > 0) {
            const hit_pct = 100.0 * @as(f64, @floatFromInt(lane.stats.accepted)) / @as(f64, @floatFromInt(lane.stats.drafted));
            const denom: f64 = @floatFromInt(@max(sp.spec_rounds, 1));
            const avg_draft_ms = @as(f64, @floatFromInt(sp.tot_draft_ns)) / 1.0e6 / denom;
            const avg_verify_ms = @as(f64, @floatFromInt(sp.tot_verify_ns)) / 1.0e6 / denom;
            const avg_ver_gpu_ms = sp.tot_verify_gpu_ms / denom;
            const avg_ver_cpu_ms = @as(f64, @floatFromInt(sp.tot_verify_cpu_ns)) / 1.0e6 / denom;
            const avg_vis_rows = @as(f64, @floatFromInt(sp.tot_vis_rows)) / denom;
            const avg_chain_ms = @as(f64, @floatFromInt(sp.tot_chain_ns)) / 1.0e6 / denom;
            const avg_commit_ms = @as(f64, @floatFromInt(sp.tot_commit_ns)) / 1.0e6 / denom;
            const ple_now = vtable_mod.pleCacheStats(self.model_handle);
            const lazy_now = vtable_mod.mtpLazyStats(self.model_handle);
            const req_lazy_built = lazy_now.built -| sp.lazy_before.built;
            const req_lazy_kept = lazy_now.kept -| sp.lazy_before.kept;
            const req_lazy_refused = lazy_now.boundary_refused -| sp.lazy_before.boundary_refused;
            const req_lazy_pct: f64 = if (req_lazy_built > 0)
                100.0 * @as(f64, @floatFromInt(req_lazy_kept)) / @as(f64, @floatFromInt(req_lazy_built))
            else
                0.0;
            const plain_pipe_now = self.last_plain_pipelined_steps.load(.acquire);
            sp.depth_hist[0] = @intCast(lane.stats.rounds -| sp.spec_rounds);
            var depth_buf: [128]u8 = undefined;
            const depth_s = std.fmt.bufPrint(
                &depth_buf,
                "{d},{d},{d},{d},{d},{d},{d},{d}",
                .{ sp.depth_hist[0], sp.depth_hist[1], sp.depth_hist[2], sp.depth_hist[3], sp.depth_hist[4], sp.depth_hist[5], sp.depth_hist[6], sp.depth_hist[7] },
            ) catch "";
            std.debug.print(
                "qwen4[spec_summary]: mode={s} rounds={d} copy_rounds={d} plain_pipelined_steps={d} drafted={d} accepted={d} hit_pct={d:.2} avg_draft_ms={d:.2} avg_verify_ms={d:.2} avg_ver_gpu_ms={d:.2} avg_ver_cpu_ms={d:.2} avg_vis_rows={d:.2} avg_chain_ms={d:.2} avg_commit_ms={d:.2} fused_cd={d} avg_round_ms={d:.2} acc_hist=[{d},{d},{d},{d},{d},{d},{d},{d}] ple_hits={d} ple_misses={d} avg_ple_wait_ms={d:.2} depth_hist=[{s}] lazy_built={d} lazy_kept={d} lazy_kept_pct={d:.1} lazy_refused={d}\n",
                .{
                    lane.stats.specModeSlice(),
                    lane.stats.rounds,
                    sp.copy_rounds,
                    plain_pipe_now,
                    lane.stats.drafted,
                    lane.stats.accepted,
                    hit_pct,
                    avg_draft_ms,
                    avg_verify_ms,
                    avg_ver_gpu_ms,
                    avg_ver_cpu_ms,
                    avg_vis_rows,
                    avg_chain_ms,
                    avg_commit_ms,
                    sp.fused_commit_draft_rounds,
                    avg_draft_ms + avg_verify_ms + avg_commit_ms,
                    sp.acc_hist[0],
                    sp.acc_hist[1],
                    sp.acc_hist[2],
                    sp.acc_hist[3],
                    sp.acc_hist[4],
                    sp.acc_hist[5],
                    sp.acc_hist[6],
                    sp.acc_hist[7],
                    ple_now.hits -| lane.ple_before.hits,
                    ple_now.misses -| lane.ple_before.misses,
                    @as(f64, @floatFromInt(ple_now.wait_ns -| sp.ple_wait_before)) / 1.0e6 / denom,
                    depth_s,
                    req_lazy_built,
                    req_lazy_kept,
                    req_lazy_pct,
                    req_lazy_refused,
                },
            );
            lane.logged_ple_summary = true;
            if (sp.round_sess_opt != null) {
                if (vtable_mod.mtpRoundLadderAt(self.model_handle, lane.kv_pos)) |ladder| {
                    const c = &ladder.copies;
                    const d = &ladder.drafts;
                    std.debug.print(
                        "qwen4[round_ms]: kv_pos={d} plain={d:.2} copy=[{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2}] draft=[{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2}] block={d}\n",
                        .{ lane.kv_pos, ladder.plain, c[1], c[2], c[3], c[4], c[5], c[6], c[7], d[1], d[2], d[3], d[4], d[5], d[6], d[7], ladder.block },
                    );
                }
            }
        }
    }

    fn effectiveActiveSlots(self: *const Qwen4EngineRuntime) u32 {
        const sched_active: u32 = if (self.scheduler) |*s| @intCast(s.activeSlotCount()) else 0;
        return @max(self.active_lane_count, sched_active);
    }

    fn inboxSubmitCount(self: *Qwen4EngineRuntime) usize {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.inbox_submit.items.len;
    }

    fn syncStatusCounts(self: *Qwen4EngineRuntime) void {
        const pending_n: u32 = if (self.scheduler) |*s| @intCast(s.pendingCount()) else 0;
        const active_n: u32 = self.effectiveActiveSlots();
        self.mu.lockUncancelable(io);
        self.running_cnt = active_n;
        self.waiting_cnt = pending_n;
        self.mu.unlock(io);
    }

    fn verdictFromSchedError(err: quickbatch.scheduler.Error) Verdict {
        return switch (err) {
            error.OutOfMemory => Verdict.refuse(.failed, "out of memory"),
            error.OutOfKvPages, error.RefusedMemory => Verdict.refuse(.busy, "no free qwen4 slots"),
            error.DuplicateRequestId => Verdict.refuse(.unsupported, "duplicate active request id"),
            else => Verdict.named(.failed, @errorName(err)),
        };
    }

    fn canReqUseSpec(self: *const Qwen4EngineRuntime, req: *const QueuedReq) bool {
        const has_df2_tree = vtable_mod.usesDFlash2SelectorTree(self.model_handle);
        const supports_stoch = supportsStochasticSpec(
            vtable_mod.supportsGpuTopKTree(self.model_handle),
            has_df2_tree,
            req.sampling,
            self.model_info.vocab_size,
        ) or self.samplesOnCuda(req);
        return shouldUseSpec(
            req.no_drafts,
            req.prompt_logprobs,
            self.caps.drafts,
            self.internal_max_draft_tokens,
            supports_stoch,
            req.sampling,
            req.logprobs,
        );
    }

    /// Pop queued submissions from the thread-safe inbox and register them with `quickbatch.Scheduler`.
    fn drainInbox(self: *Qwen4EngineRuntime) void {
        self.drain_scratch.clearRetainingCapacity();
        {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            if (self.inbox_submit.items.len > 0) {
                self.drain_scratch.ensureTotalCapacity(self.allocator, self.inbox_submit.items.len) catch {};
                const take = @min(self.inbox_submit.items.len, self.drain_scratch.capacity);
                if (take > 0) {
                    self.drain_scratch.appendSliceAssumeCapacity(self.inbox_submit.items[0..take]);
                    const rem = self.inbox_submit.items.len - take;
                    if (rem > 0) {
                        std.mem.copyForwards(*QueuedReq, self.inbox_submit.items[0..rem], self.inbox_submit.items[take..]);
                    }
                    self.inbox_submit.items.len = rem;
                    self.waiting_cnt += @intCast(take);
                }
            }
        }
        const sched = &self.scheduler.?;
        for (self.drain_scratch.items) |req| {
            if (req.cancelled.load(.acquire)) {
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .cancelled, &zero_stats, Verdict.ok);
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
                continue;
            }
            const use_spec = self.canReqUseSpec(req);
            sched.submit(.{
                .request_id = req.sched_id,
                .prompt_tokens = req.prompt_i32,
                .max_new_tokens = @max(req.max_tokens, 1),
                .priority = if (req.background) .background else .normal,
                .exclusive = req.prompt_logprobs,
                .skip_prefix_cache = true,
                .speculative_enabled = use_spec,
            }) catch |err| {
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .failed, &zero_stats, verdictFromSchedError(err));
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
                continue;
            };
            self.pending_reqs.put(self.allocator, req.sched_id, req) catch {
                self.cancelSchedLogged(req.sched_id, "drainInbox.pending_reqs.put");
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .failed, &zero_stats, Verdict.refuse(.failed, "out of memory"));
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
                continue;
            };
        }

        // Sweep cancelled pending requests in Scheduler before planning.
        self.cancel_id_scratch.clearRetainingCapacity();
        var it = self.pending_reqs.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.*.cancelled.load(.acquire)) {
                self.cancel_id_scratch.append(self.allocator, entry.key_ptr.*) catch break;
            }
        }
        for (self.cancel_id_scratch.items) |sid| {
            if (self.pending_reqs.fetchRemove(sid)) |kv| {
                const req = kv.value;
                self.cancelSchedLogged(sid, "drainInbox.pending_cancel");
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .cancelled, &zero_stats, Verdict.ok);
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
            }
        }

        self.syncStatusCounts();
    }

    /// Cancels `sched_id` in `quickbatch.Scheduler`; logs and faults closed on unexpected error
    /// (other than benign `RequestNotFound`) so an orphaned slot can never spin the worker.
    fn cancelSchedLogged(self: *Qwen4EngineRuntime, sched_id: u64, site: []const u8) void {
        const sched = if (self.scheduler) |*s| s else return;
        _ = sched.cancel(sched_id) catch |err| {
            if (err == error.RequestNotFound) return;
            self.scheduler_faulted = true;
            var msg_buf: [192]u8 = undefined;
            const msg = std.fmt.bufPrint(&msg_buf, "qwen4 scheduler cancel failed at {s} (sched_id={d}): {s}", .{ site, sched_id, @errorName(err) }) catch "qwen4 scheduler cancel failed";
            const lm = LogMsg.from(2, msg);
            self.host.log(self.host.ctx, &lm);
        };
    }

    /// Fails closed on every active lane, every scheduler-pending request, and any queued inbox
    /// request so `workerMain` never spins or strands clients after a scheduler fault.
    fn failAllActiveAndPending(self: *Qwen4EngineRuntime, fv: Verdict) void {
        self.scheduler_faulted = true;
        for (self.lanes, 0..) |*lane, idx| {
            if (lane.active) self.finishLane(@intCast(idx), .failed, fv, false, false);
        }
        var it = self.pending_reqs.iterator();
        while (it.next()) |entry| {
            const req = entry.value_ptr.*;
            self.cancelSchedLogged(req.sched_id, "failAllActiveAndPending");
            const zero_stats: Stats = .{};
            emitFinished(req.sink, req.id, .failed, &zero_stats, fv);
            self.mu.lockUncancelable(io);
            self.removeLiveReqLocked(req);
            self.mu.unlock(io);
            self.freeReq(req);
        }
        self.pending_reqs.clearRetainingCapacity();

        var batch: [64]*QueuedReq = undefined;
        while (true) {
            var count: usize = 0;
            {
                self.mu.lockUncancelable(io);
                defer self.mu.unlock(io);
                while (self.inbox_submit.items.len > 0 and count < batch.len) {
                    batch[count] = self.inbox_submit.orderedRemove(0);
                    count += 1;
                }
            }
            if (count == 0) break;
            for (batch[0..count]) |req| {
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .failed, &zero_stats, fv);
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
            }
        }
        self.syncStatusCounts();
    }

    /// Number of requests that can actually execute concurrently in this engine:
    /// `min(active + pending + inbox, max_batch_size)`. On an `N = 1` server (`max_batch_size == 1`),
    /// queued requests wait behind the running one and NEVER disable solo drafting or pipelining.
    ///
    /// Within a step it never goes up: a request that arrives during the step counts from the next one on. Otherwise one
    /// part of a step acts for one request and a later part for two, and the text can be wrong (#460).
    fn concurrentDemand(self: *Qwen4EngineRuntime) u32 {
        const sched = &self.scheduler.?;
        const max_b: u32 = @max(@as(u32, sched.cfg.max_batch_size), 1);
        const want: u32 = self.effectiveActiveSlots() +| @as(u32, @intCast(sched.pendingCount())) +| @as(u32, @intCast(self.inboxSubmitCount()));
        return @min(want, max_b, self.step_demand);
    }

    /// Finishes one healthy in-flight plain-greedy step on `lane` WITHOUT discarding/poisoning
    /// `plain_pipe_discarded` so the lane can cleanly enter `N >= 2` batched decode.
    fn finishSoloPlainInflight(self: *Qwen4EngineRuntime, lane_idx: u32) void {
        const lane = &self.lanes[lane_idx];
        const req = lane.req;
        const ctx_win = self.model_info.context_window;
        while (lane.active and lane.pipe_inflight > 0) {
            if (req.cancelled.load(.acquire)) {
                self.finishLane(lane_idx, .cancelled, Verdict.ok, false, false);
                return;
            }
            if (!vtable_mod.verifyGpuSlotSeq(self.model_handle, lane.gpu_slot, lane.seq)) {
                self.finishLane(lane_idx, .failed, Verdict.refuse(.failed, "gpu slot / ledger seq mismatch"), false, false);
                return;
            }
            const input_tok = lane.next_tok;
            const t_dg0 = nowNs();
            var raw_tok: u32 = 0;
            const fv = vtable_mod.finishPlainGreedyStep(self.model_handle, lane.gpu_slot, &raw_tok);
            lane.plain_dec_gpu_ns += nowNs() -| t_dg0;
            if (!fv.isOk()) {
                if (lane.pipe_inflight > 1) lane.plain_discarded_steps += lane.pipe_inflight - 1;
                lane.pipe_inflight = 0;
                self.finishLane(lane_idx, .failed, fv, false, false);
                return;
            }
            const tm = vtable_mod.lastStepTimingMs(self.model_handle);
            lane.pipe_inflight -= 1;
            lane.kv_pos += 1;
            lane.plain_steps += 1;
            lane.plain_pipelined_steps += 1;
            lane.plain_decode_tokens += 1;
            lane.decode_steps_by_batch[1] += 1;
            lane.batch_gpu_ms_sum[1] += tm.gpu_ms;
            lane.batch_host_ms_sum[1] += tm.host_ms;
            _ = self.decode_steps_by_batch[1].fetchAdd(1, .monotonic);
            lane.stats.rounds += 1;
            const applied_tok = lane.tg_state.apply(raw_tok);
            if (applied_tok != raw_tok and lane.pipe_inflight > 0) {
                vtable_mod.discardPlainGreedyPending(self.model_handle, lane.gpu_slot);
                lane.plain_discarded_steps += lane.pipe_inflight;
                lane.pipe_inflight = 0;
            }
            const done_eos = self.shouldStopBeforeEmit(req, applied_tok);
            var finish_reason: ?Reason = if (done_eos) .stop else null;
            if (!done_eos) {
                const tok_arr = [_]u32{applied_tok};
                const act = emitTokens(req.sink, req.id, &tok_arr, &.{});
                lane.emitted += 1;
                if (act == .stop) {
                    finish_reason = if (req.cancelled.load(.acquire)) .cancelled else .stop;
                } else if (lane.emitted >= req.max_tokens or lane.kv_pos >= ctx_win) {
                    finish_reason = .length;
                }
            }
            lane.next_tok = applied_tok;
            const committed = [_]i32{@intCast(input_tok)};
            const is_done = finish_reason != null;
            _ = self.scheduler.?.commitDecode(lane.slot_handle, &committed, is_done, 0) catch |err| {
                self.finishLane(lane_idx, .failed, verdictFromSchedError(err), false, false);
                return;
            };
            if (finish_reason) |rsn| {
                self.finishLane(lane_idx, rsn, Verdict.ok, rsn == .stop or rsn == .length, true);
                return;
            }
        }
    }

    /// Single owner for shared 1x drafter ownership transfers across the entire engine.
    fn syncDrafterOwner(self: *Qwen4EngineRuntime, desired_owner: ?u32) void {
        if (vtable_mod.drafterOwner(self.model_handle) != desired_owner) {
            vtable_mod.setDrafterOwner(self.model_handle, desired_owner) catch |err| {
                // The owner only changes between steps, so this is a fault of the engine.
                std.log.err("qwen4 setDrafterOwner failed: {s}", .{@errorName(err)});
                self.scheduler_faulted = true;
            };
        }
    }

    /// Whether the requests can draft together: not more than the limit want to run, and every one here can draft. One
    /// that still reads its prompt has no complete rings yet.
    fn requestsKeepDrafting(self: *Qwen4EngineRuntime) bool {
        if (self.group_drafts.max_requests < 2 or self.concurrentDemand() > self.group_drafts.max_requests) return false;
        for (self.lanes) |*lane| {
            if (!lane.active) continue;
            if (!lane.keeps_rings) return false;
            if (lane.prefill_done and !vtable_mod.mayDraft(self.model_handle, lane.gpu_slot)) return false;
        }
        return true;
    }

    /// The drafter follows this request no more, and no step does work for it.
    fn stopRings(self: *Qwen4EngineRuntime, lane: *ActiveLane) void {
        if (!lane.keeps_rings) return;
        lane.keeps_rings = false;
        if (!lane.spec_active) vtable_mod.setSlotDFlash2TapEnabled(self.model_handle, lane.gpu_slot, false);
    }

    /// `setDrafterOwner(null)` empties the rings of place 0, so not while its request drafts in a group.
    fn releaseDrafter(self: *Qwen4EngineRuntime) void {
        for (self.lanes) |*lane| {
            if (lane.active and lane.keeps_rings and lane.gpu_slot == 0) return;
        }
        self.syncDrafterOwner(null);
    }

    /// Ensures solo-only speculative / pipelined state is cleanly detached before `N >= 2` execution. Requests that can
    /// draft together keep their rings; if one cannot, all stop for good.
    fn ensureConcurrencyState(self: *Qwen4EngineRuntime) void {
        // 0 also when the block worker found no memory for the captures.
        self.group_drafts.max_requests = vtable_mod.groupDraftRequests(self.model_handle);
        self.group_drafts.max_group_rows = vtable_mod.groupRows(self.model_handle);
        self.group_drafts.draft_group_max_rows = vtable_mod.draftStepRows(self.model_handle);
        self.group_drafts.pack_family = vtable_mod.groupPackFamily(self.model_handle);
        self.group_drafts.use_plugin_table = self.cached_use_plugin_table;
        self.group_drafts.cached_widths = self.cached_plugin_widths;
        if (self.concurrentDemand() < 2) {
            self.flushPendingGroupCommit();
            // What is left of a group decodes without drafts, so its steps do no work for the drafter.
            for (self.lanes) |*lane| {
                if (lane.active and !lane.spec_active) self.stopRings(lane);
            }
            return;
        }
        const keep = self.requestsKeepDrafting();
        if (!keep) {
            self.flushPendingGroupCommit();
            self.next_round = null;
        }

        vtable_mod.drainPendingPlePrefetch(self.model_handle);
        for (self.lanes, 0..) |*lane, idx| {
            if (!lane.active) continue;
            if (lane.pipe_inflight > 0) {
                self.finishSoloPlainInflight(@intCast(idx));
                if (!lane.active) continue;
            }
            if (lane.solo_spec) |*sp| {
                self.flushSoloSpecSummary(lane);
                lane.next_tok = sp.cur_root;
                sp.deinit(self.allocator);
                lane.solo_spec = null;
            }
            if (keep) {
                lane.spec_active = false;
            } else if (lane.spec_active or lane.keeps_rings) {
                lane.spec_active = false;
                lane.keeps_rings = false;
                lane.spec_disabled_concurrency = true;
                _ = self.spec_disabled_concurrency_count.fetchAdd(1, .monotonic);
                if (lane.stats.drafted == 0) {
                    lane.stats.spec_mode = encodeStrTrunc(MAX_SPEC_MODE_BYTES, "none");
                }
                vtable_mod.setSlotDFlash2TapEnabled(self.model_handle, lane.gpu_slot, false);
                vtable_mod.setSlotMtpObserveEnabled(self.model_handle, lane.gpu_slot, false);
            }
            lane.can_pipe_plain = false;
        }
        vtable_mod.discardPendingMtpLazyAll(self.model_handle);
        self.releaseDrafter();
    }

    /// Attaches a newly admitted `Scheduler` slot to a physical GPU slot and initializes its `ActiveLane`.
    /// Returns `true` if `planNextStep()` must be re-invoked (e.g. `#80` cached prefix advanced `prefilled_tokens`,
    /// or the request cancelled/failed during attachment).
    fn attachLane(
        self: *Qwen4EngineRuntime,
        slot_handle: quickbatch.Handle,
        seq: quickcache.SeqHandle,
        req: *QueuedReq,
    ) bool {
        const sched = &self.scheduler.?;
        if (req.cancelled.load(.acquire)) {
            self.cancelSchedLogged(req.sched_id, "attachLane.cancelled");
            const zero_stats: Stats = .{};
            emitFinished(req.sink, req.id, .cancelled, &zero_stats, Verdict.ok);
            self.mu.lockUncancelable(io);
            self.removeLiveReqLocked(req);
            self.mu.unlock(io);
            self.freeReq(req);
            self.syncStatusCounts();
            return true;
        }

        var eff_cache = req.cache;
        if (req.prompt_logprobs) {
            eff_cache.cold = true;
            eff_cache.keep = false;
        }
        const is_solo_admit = (self.active_lane_count == 0 and sched.activeSlotCount() == 1 and self.concurrentDemand() <= 1);
        var use_spec = is_solo_admit and self.canReqUseSpec(req);
        // The next `ensureConcurrencyState` looks at the other requests.
        const keeps_rings = self.group_drafts.max_requests >= 2 and
            self.concurrentDemand() <= self.group_drafts.max_requests and
            isPureGreedy(req.sampling) and self.canReqUseSpec(req);
        if (use_spec) {
            // M2: Solo drafter stays on Block 0 (slot 0) only; pre-bind only if kept turn is on slot 0.
            if (vtable_mod.keptTurnSlot(self.model_handle)) |kept_slot| {
                self.syncDrafterOwner(if (kept_slot == 0) 0 else null);
            }
        } else if (!keeps_rings) {
            self.releaseDrafter();
        }

        var gpu_slot: u32 = 0;
        var cached: u32 = 0;
        const attach_v = vtable_mod.attachSchedulerSeq(
            self.model_handle,
            seq,
            req.prompt,
            &eff_cache,
            is_solo_admit,
            &gpu_slot,
            &cached,
        );
        if (!attach_v.isOk()) {
            self.cancelSchedLogged(req.sched_id, "attachLane.attach_failed");
            const zero_stats: Stats = .{};
            emitFinished(req.sink, req.id, .failed, &zero_stats, attach_v);
            self.mu.lockUncancelable(io);
            self.removeLiveReqLocked(req);
            self.mu.unlock(io);
            self.freeReq(req);
            self.syncStatusCounts();
            return true;
        }

        if (req.prompt_logprobs and cached != 0) {
            self.cancelSchedLogged(req.sched_id, "attachLane.prompt_logprobs_cached");
            vtable_mod.detachSchedulerSeq(self.model_handle, gpu_slot, false, false);
            const zero_stats: Stats = .{};
            emitFinished(req.sink, req.id, .failed, &zero_stats, Verdict.refuse(.failed, "prompt_logprobs requires uncached prefill"));
            self.mu.lockUncancelable(io);
            self.removeLiveReqLocked(req);
            self.mu.unlock(io);
            self.freeReq(req);
            self.syncStatusCounts();
            return true;
        }

        const prompt_logprobs_active = req.prompt_logprobs;
        const dump_active = (self.prompt_logits_dump_path != null and req.prompt_logprobs);
        var dump_start_size: u64 = 0;
        var dump_last_buf: ?[]f32 = null;
        if (dump_active) {
            if (self.dump_poisoned) {
                self.cancelSchedLogged(req.sched_id, "attachLane.dump_poisoned");
                vtable_mod.detachSchedulerSeq(self.model_handle, gpu_slot, false, false);
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .failed, &zero_stats, Verdict.refuse(.failed, "prompt_logits_dump poisoned by prior rollback failure"));
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
                self.syncStatusCounts();
                return true;
            }
            dump_start_size = pack_fs.promptLogitsDumpSize(self.allocator, self.prompt_logits_dump_path.?) catch {
                self.cancelSchedLogged(req.sched_id, "attachLane.dump_size");
                vtable_mod.detachSchedulerSeq(self.model_handle, gpu_slot, false, false);
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .failed, &zero_stats, Verdict.refuse(.failed, "failed inspecting prompt logits dump file"));
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
                self.syncStatusCounts();
                return true;
            };
        }
        if (prompt_logprobs_active) {
            dump_last_buf = self.allocator.alloc(f32, @intCast(self.model_info.vocab_size)) catch {
                self.cancelSchedLogged(req.sched_id, "attachLane.dump_oom");
                vtable_mod.detachSchedulerSeq(self.model_handle, gpu_slot, false, false);
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .failed, &zero_stats, Verdict.refuse(.failed, "out of memory"));
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
                self.syncStatusCounts();
                return true;
            };
        }

        // M2: Solo drafter never leaves Block 0 (slot 0); if a kept turn lived in an extra block,
        // keep KV/GDN turn reuse but do not bind the single solo drafter to block k >= 1.
        if (use_spec and gpu_slot != 0) {
            use_spec = false;
            self.syncDrafterOwner(null);
        }
        const has_df2_tree = vtable_mod.usesDFlash2SelectorTree(self.model_handle);
        const spec_drafter_kind = if (use_spec) (vtable_mod.activeDrafterKind(self.model_handle) orelse .mtp) else .mtp;
        if (use_spec) {
            self.syncDrafterOwner(0);
            self.last_fused_commit_draft_rounds.store(0, .release);
            self.last_fused_mtp_verify_consumed_rounds.store(0, .release);
            self.last_copy_rounds.store(0, .release);
            self.last_df2_1sync_rounds.store(0, .release);
        } else if (self.active_lane_count == 0) {
            self.last_plain_pipelined_steps.store(0, .release);
            self.last_plain_discarded_steps.store(0, .release);
        }
        const df2_win: usize = vtable_mod.dflash2KeepRows(self.model_handle, gpu_slot);
        vtable_mod.setSlotDFlash2TapEnabled(self.model_handle, gpu_slot, use_spec or keeps_rings);
        vtable_mod.setSlotMtpObserveEnabled(self.model_handle, gpu_slot, use_spec and spec_drafter_kind == .mtp);

        const lane = &self.lanes[seq.slot];
        lane.* = .{
            .active = true,
            .req = req,
            .slot_handle = slot_handle,
            .seq = seq,
            .gpu_slot = gpu_slot,
            .cached = cached,
            .eff_cache = eff_cache,
            .ple_before = vtable_mod.pleCacheStats(self.model_handle),
            .t_pf_start = nowNs(),
            .req_seed = if (req.sampling.seeded) req.sampling.seed else req.id ^ nowNs(),
            .kv_pos = cached,
            .prompt_logprobs_active = prompt_logprobs_active,
            .dump_active = dump_active,
            .dump_start_size = dump_start_size,
            .dump_last_buf = dump_last_buf,
            .use_spec = use_spec,
            .spec_active = use_spec,
            .keeps_rings = keeps_rings,
            .has_df2_tree = has_df2_tree,
            .spec_drafter_kind = spec_drafter_kind,
            .df2_win = df2_win,
        };
        self.active_lane_count += 1;
        self.syncStatusCounts();

        if (cached > 0) {
            // Inform Scheduler of the restored `#80` prefix (already bound+completed in Ledger by
            // `attachSchedulerSeq`) and replan so the next StepPlan starts at `token_offset = cached`.
            sched.commitPrefill(slot_handle, cached, 0) catch |err| {
                self.finishLane(seq.slot, .failed, verdictFromSchedError(err), false, false);
                return true;
            };
            return true;
        }
        return false;
    }

    fn callLeaveGdnRounds(self: *Qwen4EngineRuntime, gpu_slots: []const u32) Verdict {
        if (comptime @import("builtin").is_test) {
            if (self.test_leave_gdn_rounds_hook) |hook| {
                return hook(self.test_leave_gdn_rounds_ctx, gpu_slots);
            }
        }
        return vtable_mod.leaveGdnRounds(self.model_handle, gpu_slots);
    }

    fn ensureLeftGdnRounds(self: *Qwen4EngineRuntime, gpu_slots: []const u32) bool {
        if (gpu_slots.len == 0) return true;
        const has_hook = if (comptime @import("builtin").is_test) self.test_leave_gdn_rounds_hook != null else false;
        if (!has_hook and !vtable_mod.supportsGdnRounds(self.model_handle)) return true;
        const v = self.callLeaveGdnRounds(gpu_slots);
        if (v.isOk()) return true;
        self.flushAndSweep();
        for (gpu_slots) |gs| {
            for (self.lanes, 0..) |*lane, sidx| {
                if (lane.active and lane.gpu_slot == gs) {
                    self.finishLane(@intCast(sidx), .failed, v, false, false);
                    break;
                }
            }
        }
        return false;
    }

    /// Mirrors a deferred Round `N-1` GPU+Ledger commit into `quickbatch.Scheduler` once the GPU
    /// CommandBuffer has completed (`slot_pool.appendDecodedTokens` requires `Ledger.seqLen == expected_new`).
    fn commitDeferredSchedDecode(self: *Qwen4EngineRuntime, pgc: []const PendingGroupCommitItem) void {
        const sched = if (self.scheduler) |*s| s else return;
        for (pgc) |*it| {
            if (it.sidx >= self.lanes.len or !self.lanes[it.sidx].active) continue;
            var tokens_i32: [spec_decode.MAX_VERIFY_TOKENS]i32 = undefined;
            for (it.verified_tokens[0..it.k_commit], tokens_i32[0..it.k_commit]) |t, *o| o.* = @intCast(t);
            _ = sched.commitDecode(self.lanes[it.sidx].slot_handle, tokens_i32[0..it.k_commit], false, 0) catch |err| {
                self.finishLane(it.sidx, .failed, verdictFromSchedError(err), false, false);
                continue;
            };
        }
    }

    /// Flushes any deferred Round `N-1` group GPU commit before leaving the 1-wait steady-state loop
    /// (finish, cancel, new admission, prefill, solo, plain, top-k, or shutdown).
    fn flushPendingGroupCommit(self: *Qwen4EngineRuntime) void {
        const pgc = self.pending_group_commit orelse return;
        self.pending_group_commit = null;
        if (pgc.len == 0) return;
        const specs = self.group_commit_specs;
        const lanes = self.group_commit_lanes;
        // Each round after the first has at least one request less.
        while (true) {
            var cnt: usize = 0;
            for (pgc) |*it| {
                if (it.sidx >= self.lanes.len or !self.lanes[it.sidx].active) continue;
                specs[cnt] = .{
                    .slot = it.gpu_slot,
                    .accepted = it.accepted,
                    .verified_tokens = it.verified_tokens[0..it.k_commit],
                    .accepted_path = it.accepted_path[0..it.k_commit],
                };
                lanes[cnt] = it.sidx;
                cnt += 1;
            }
            if (cnt == 0) return;
            const refused = self.group_commit_refused[0..cnt];
            self.beforeGroupCall(.commit, &.{specs[0].slot});
            const cv = vtable_mod.commitAndDraftGroupGreedy(self.model_handle, specs[0..cnt], &.{}, &.{}, 1, &.{}, &.{}, refused);
            if (cv.isOk()) {
                self.commitDeferredSchedDecode(pgc);
                return;
            }
            if (self.endRefused(lanes[0..cnt], refused)) continue;
            // The call names nobody and has changed nothing. So each commits alone, and only one that cannot ends.
            std.log.warn("qwen4: no commit for {d} requests together ({s}), each commits alone", .{ cnt, cv.whySlice() });
            for (lanes[0..cnt], 0..) |sidx, i| {
                if (!self.lanes[sidx].active) continue;
                const why = refused[i..][0..1];
                const v = vtable_mod.commitAndDraftGroupGreedy(self.model_handle, specs[i..][0..1], &.{}, &.{}, 1, &.{}, &.{}, why);
                if (v.isOk()) continue;
                why[0] = why[0] orelse v;
                _ = self.endRefused(&.{sidx}, why);
            }
            self.commitDeferredSchedDecode(pgc);
            return;
        }
    }

    fn finishLane(
        self: *Qwen4EngineRuntime,
        slot_idx: u32,
        reason: Reason,
        verdict: Verdict,
        keep_slot_cache: bool,
        already_ended_in_sched: bool,
    ) void {
        self.flushPendingGroupCommit();
        const lane = &self.lanes[slot_idx];
        if (!lane.active) return;
        const req = lane.req;
        const gpu_slot = lane.gpu_slot;
        const eff_cache = lane.eff_cache;

        if (lane.pipe_inflight > 0) {
            vtable_mod.discardPlainGreedyPending(self.model_handle, gpu_slot);
            lane.plain_discarded_steps += lane.pipe_inflight;
            lane.pipe_inflight = 0;
        }
        if (lane.plain_pipelined_steps > 0 or lane.plain_discarded_steps > 0) {
            self.last_plain_pipelined_steps.store(lane.plain_pipelined_steps, .release);
            self.last_plain_discarded_steps.store(lane.plain_discarded_steps, .release);
        }
        if (lane.solo_spec != null) {
            self.flushSoloSpecSummary(lane);
            vtable_mod.discardPendingMtpLazyForSlot(self.model_handle, gpu_slot);
            lane.solo_spec.?.deinit(self.allocator);
            lane.solo_spec = null;
        }
        if (lane.copy_lookup) |*cl| {
            cl.deinit();
            lane.copy_lookup = null;
            lane.copy_lookup_kv = 0;
        }
        if (lane.plain_steps > 0 and !isGreedySampling(req.sampling)) {
            const d_s: f64 = @floatFromInt(lane.plain_steps);
            const ag = @as(f64, @floatFromInt(lane.plain_dec_gpu_ns)) / 1.0e6 / d_s;
            const ac = @as(f64, @floatFromInt(lane.plain_sample_cpu_ns)) / 1.0e6 / d_s;
            const ple_now = vtable_mod.pleCacheStats(self.model_handle);
            std.debug.print(
                "qwen4[plain_sample_summary]: steps={d} plain_pipelined_steps={d} avg_gpu_ms={d:.3} avg_cpu_ms={d:.3} avg_tot_ms={d:.3} ple_hits={d} ple_misses={d}\n",
                .{ lane.plain_steps, lane.plain_pipelined_steps, ag, ac, ag + ac, ple_now.hits -| lane.ple_before.hits, ple_now.misses -| lane.ple_before.misses },
            );
            lane.logged_ple_summary = true;
        }
        if (lane.t_dec_start > 0) {
            lane.stats.decode_ns = nowNs() -| lane.t_dec_start;
            if (lane.emitted > 1 and lane.stats.decode_ns > 0) {
                const dtps = @as(f64, @floatFromInt(lane.emitted - 1)) * 1e9 / @as(f64, @floatFromInt(lane.stats.decode_ns));
                self.mu.lockUncancelable(io);
                self.decode_tps = dtps;
                self.mu.unlock(io);
            }
        }
        if (!lane.logged_ple_summary and vtable_mod.usesCachedPle(self.model_handle)) {
            const ple_now = vtable_mod.pleCacheStats(self.model_handle);
            const dh = ple_now.hits -| lane.ple_before.hits;
            const dm = ple_now.misses -| lane.ple_before.misses;
            if (dh + dm > 0) {
                std.debug.print(
                    "qwen4[req_summary]: req={d} prompt={d} gen={d} prefill_ms={d:.2} decode_ms={d:.2} copy_rounds={d} plain_pipelined_steps={d} ple_hits={d} ple_misses={d}\n",
                    .{
                        req.id,
                        req.prompt.len,
                        lane.emitted,
                        @as(f64, @floatFromInt(lane.stats.prefill_ns)) / 1.0e6,
                        @as(f64, @floatFromInt(lane.stats.decode_ns)) / 1.0e6,
                        self.last_copy_rounds.load(.acquire),
                        self.last_plain_pipelined_steps.load(.acquire),
                        dh,
                        dm,
                    },
                );
            }
        }
        if (lane.dump_active and !lane.dump_complete and !lane.dump_rolled_back) {
            self.rollbackDumpFile(lane.dump_start_size);
            lane.dump_rolled_back = true;
        }
        if (lane.dump_last_buf) |b| {
            self.allocator.free(b);
            lane.dump_last_buf = null;
        }

        if (lane.spec_disabled_concurrency and lane.stats.drafted == 0) {
            lane.stats.spec_mode = encodeStrTrunc(MAX_SPEC_MODE_BYTES, "none");
        }
        const drafts_skipped = vtable_mod.draftsSkippedNotOwner(self.model_handle);
        const cpu_sample_steps = self.batched_cpu_sample_steps.load(.acquire);
        {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            self.finished_rec_ring[self.finished_rec_pos % self.finished_rec_ring.len] = .{
                .valid = true,
                .req_id = req.id,
                .plain_pipelined_steps = lane.plain_pipelined_steps,
                .draft_steps = lane.draft_steps,
                .spec_disabled_conc = lane.spec_disabled_concurrency,
                .group_rounds = lane.group_rounds,
                .group_copy_rounds = lane.group_copy_rounds,
            };
            self.finished_rec_pos +%= 1;
        }

        // Emit `.finished` BEFORE resetting the GPU slot or logging summary so callers never wait.
        emitFinished(req.sink, req.id, reason, &lane.stats, verdict);

        if (lane.emitted > 0 or lane.spec_disabled_concurrency or drafts_skipped > 0) {
            // Room for all sizes: a size has at most 7 characters, a count 10, and a mean time 10 below 1e7 ms.
            var hist_buf: [BatchSizes.COUNT * 19]u8 = undefined;
            var hist_len: usize = 0;
            var ms_buf: [BatchSizes.COUNT * 30]u8 = undefined;
            var ms_len: usize = 0;
            for (1..BatchSizes.COUNT) |bs| {
                const cnt = lane.decode_steps_by_batch[bs];
                if (cnt == 0) continue;
                var size_buf: [16]u8 = undefined;
                const size = BatchSizes.print(&size_buf, bs);
                const sep: []const u8 = if (hist_len == 0) "" else ",";
                const piece = std.fmt.bufPrint(hist_buf[hist_len..], "{s}{s}:{d}", .{ sep, size, cnt }) catch break;
                hist_len += piece.len;
                const ms_sep: []const u8 = if (ms_len == 0) "" else ",";
                const denom: f64 = @floatFromInt(cnt);
                const ms_piece = std.fmt.bufPrint(ms_buf[ms_len..], "{s}{s}:{d:.2}/{d:.2}", .{
                    ms_sep,
                    size,
                    lane.batch_gpu_ms_sum[bs] / denom,
                    lane.batch_host_ms_sum[bs] / denom,
                }) catch break;
                ms_len += ms_piece.len;
            }
            const hist_str: []const u8 = if (hist_len > 0) hist_buf[0..hist_len] else "none";
            const ms_str: []const u8 = if (ms_len > 0) ms_buf[0..ms_len] else "none";
            var pbuf: [192]u8 = undefined;
            var plen: usize = 0;
            const p_cnt: usize = lane.prefill_chunk_count;
            for (lane.prefill_chunks[0..p_cnt], 0..) |csz, ci| {
                const s = std.fmt.bufPrint(pbuf[plen..], "{s}{d}", .{ if (ci == 0) "" else ",", csz }) catch break;
                plen += s.len;
            }
            if (lane.prefill_chunk_overflow > 0) {
                const s = std.fmt.bufPrint(pbuf[plen..], ",+{d}", .{lane.prefill_chunk_overflow}) catch "";
                plen += s.len;
            }
            var gbuf: [64]u8 = undefined;
            var glen: usize = 0;
            for (lane.group_rounds[1..], 1..) |cnt, w| {
                if (cnt == 0) continue;
                const s = std.fmt.bufPrint(gbuf[glen..], "{s}{d}:{d}", .{ if (glen == 0) "" else ",", w, cnt }) catch break;
                glen += s.len;
            }
            std.debug.print(
                "qwen4[conc_summary]: req={d} gen={d} decode_steps={s} prefill_chunks=[{s}] batch_ms={s} cpu_sample_steps={d} draft_steps={d} plain_tokens={d} batched_tokens={d} drafted={d} accepted={d} spec_mode={s} spec_disabled_conc={} max_batch={d} engine_batched_steps={d} engine_batched_cpu_sample_steps={d} engine_drafts_skipped_not_owner={d} group_draft_rounds={s}\n",
                .{
                    req.id,
                    lane.emitted,
                    hist_str,
                    pbuf[0..plen],
                    ms_str,
                    lane.cpu_sample_steps,
                    lane.draft_steps,
                    lane.plain_decode_tokens,
                    lane.batched_decode_tokens,
                    lane.stats.drafted,
                    lane.stats.accepted,
                    std.mem.sliceTo(&lane.stats.spec_mode, 0),
                    lane.spec_disabled_concurrency,
                    lane.max_batch_seen,
                    self.batched_decode_steps.load(.acquire),
                    cpu_sample_steps,
                    drafts_skipped,
                    if (glen > 0) gbuf[0..glen] else "none",
                },
            );
        }

        if (!already_ended_in_sched) {
            self.cancelSchedLogged(req.sched_id, "finishLane");
        }
        var usable = (reason == .stop or reason == .length);
        var keep_turn = keep_slot_cache and eff_cache.keep;
        const has_leave_hook = if (comptime @import("builtin").is_test) self.test_leave_gdn_rounds_hook != null else false;
        if (keep_turn and usable and (has_leave_hook or vtable_mod.supportsGdnRounds(self.model_handle))) {
            if (!self.callLeaveGdnRounds(&.{gpu_slot}).isOk()) {
                keep_turn = false;
                usable = false;
            }
        }
        vtable_mod.detachSchedulerSeq(self.model_handle, gpu_slot, keep_turn, usable);
        if (!keep_turn and vtable_mod.drafterOwner(self.model_handle) == gpu_slot) {
            self.syncDrafterOwner(null);
        }
        if (self.has_pool_blocks) vtable_mod.onRequestEnded(self.model_handle);

        lane.active = false;
        self.mu.lockUncancelable(io);
        self.active_lane_count -|= 1;
        self.removeLiveReqLocked(req);
        self.running_cnt = self.effectiveActiveSlots();
        self.waiting_cnt = if (self.scheduler) |*s| @intCast(s.pendingCount()) else 0;
        self.mu.unlock(io);
        self.freeReq(req);
    }

    fn onPrefillComplete(self: *Qwen4EngineRuntime, slot_idx: u32, last_logits: ?[]const f32) void {
        const lane = &self.lanes[slot_idx];
        const req = lane.req;
        vtable_mod.drainPendingPlePrefetch(self.model_handle);
        // The partner can have left during this prompt. The step ahead needs the drafter off.
        if (!lane.spec_active and self.concurrentDemand() <= 1) self.stopRings(lane);
        vtable_mod.setSlotDFlash2TapEnabled(self.model_handle, lane.gpu_slot, lane.spec_active or lane.keeps_rings);
        const t_pf_end = nowNs();
        lane.stats.prefill_ns = t_pf_end -| lane.t_pf_start;
        if (lane.stats.prefill_ns > 0) {
            const ptps = @as(f64, @floatFromInt(req.prompt.len)) * 1e9 / @as(f64, @floatFromInt(lane.stats.prefill_ns));
            self.mu.lockUncancelable(io);
            self.prefill_tps = ptps;
            self.mu.unlock(io);
        }

        if (req.cancelled.load(.acquire)) {
            self.finishLane(slot_idx, .cancelled, Verdict.ok, false, false);
            return;
        }

        const pf_ev: Event = .{
            .kind = .prefilled,
            .cached = lane.cached,
            .prompt_tokens = @intCast(req.prompt.len),
        };
        if (req.sink.event(req.sink.ctx, req.id, &pf_ev) == .stop) {
            const rsn: Reason = if (req.cancelled.load(.acquire)) .cancelled else .stop;
            self.finishLane(slot_idx, rsn, Verdict.ok, rsn == .stop, false);
            return;
        }

        if (req.max_tokens == 0) {
            self.finishLane(slot_idx, .length, Verdict.ok, true, false);
            return;
        }

        const req_seed: u64 = if (lane.gpu_first_tok != null) lane.req_seed else if (req.sampling.seeded) req.sampling.seed else (req.id ^ t_pf_end);
        lane.req_seed = req_seed;
        lane.tg_state = ToolGateState.init(req.tool_gate_opener, req.tool_gate_think_end);
        const first_tok = lane.tg_state.apply(lane.gpu_first_tok orelse self.sampleNextTokenAtPos(last_logits, req.sampling, req_seed, 0));
        lane.t_dec_start = nowNs();
        lane.prefill_done = true;

        if (!lane.spec_active) lane.stats.rounds += 1;
        if (req.cancelled.load(.acquire)) {
            self.finishLane(slot_idx, .cancelled, Verdict.ok, false, false);
            return;
        }
        if (self.shouldStopBeforeEmit(req, first_tok)) {
            self.finishLane(slot_idx, .stop, Verdict.ok, true, false);
            return;
        }

        var top_buf: [MAX_TOP_LOGPROBS]Bias = undefined;
        var lp_arr: [1]Logprob = undefined;
        const lp_slice: []const Logprob = if (req.logprobs > 0) blk_lp: {
            const top_k = @min(@as(usize, req.logprobs), MAX_TOP_LOGPROBS);
            lp_arr[0] = computeLogprobFromRow(last_logits, first_tok, top_buf[0..top_k]);
            break :blk_lp &lp_arr;
        } else &.{};
        const tok_arr = [_]u32{first_tok};
        const act = emitTokens(req.sink, req.id, &tok_arr, lp_slice);
        lane.emitted += 1;
        lane.next_tok = first_tok;

        if (act == .stop) {
            const rsn: Reason = if (req.cancelled.load(.acquire)) .cancelled else .stop;
            self.finishLane(slot_idx, rsn, Verdict.ok, rsn == .stop, false);
            return;
        }
        if (lane.emitted >= req.max_tokens or lane.kv_pos >= self.model_info.context_window) {
            self.finishLane(slot_idx, .length, Verdict.ok, true, false);
            return;
        }

        const host_has_model_mask = self.model_suppress_mask != null;
        const solo_now = (self.concurrentDemand() <= 1);
        if (lane.spec_active and solo_now) {
            const sv = self.initSoloSpecState(lane);
            if (!sv.isOk()) {
                self.finishLane(slot_idx, .failed, sv, false, false);
                return;
            }
        } else {
            lane.spec_active = false;
            lane.can_pipe_plain = solo_now and
                shouldPipelinePlainGreedy(req.sampling, req.logprobs, self.model_info.vocab_size) and
                vtable_mod.supportsPlainGreedyPipeline(self.model_handle, lane.gpu_slot, host_has_model_mask);
        }
    }

    fn stepPrefillItem(self: *Qwen4EngineRuntime, item: quickbatch.StepItem) u32 {
        const sched = &self.scheduler.?;
        const seq = sched.slot_pool.seqHandle(item.slot_handle) catch return 0;
        const lane = &self.lanes[seq.slot];
        if (!lane.active) return 0;
        const req = lane.req;
        if (req.cancelled.load(.acquire)) {
            self.finishLane(seq.slot, .cancelled, Verdict.ok, false, false);
            return 0;
        }
        if (!vtable_mod.verifyGpuSlotSeq(self.model_handle, lane.gpu_slot, lane.seq)) {
            self.finishLane(seq.slot, .failed, Verdict.refuse(.failed, "gpu slot / ledger seq mismatch"), false, false);
            return 0;
        }

        const pos: usize = lane.kv_pos;
        const rem_prompt: usize = req.prompt.len -| pos;
        if (rem_prompt == 0) return 0;

        const is_solo = (self.concurrentDemand() <= 1);
        const chunk_sz: usize = @max(@as(usize, self.model_info.prefill_chunk_size), 1);
        const max_step: usize = if (is_solo and !lane.prompt_logprobs_active)
            @min(@as(usize, item.token_count), @as(usize, route_mod.rowsInChunk(@intCast(pos), @intCast(chunk_sz))))
        else
            @as(usize, item.token_count);
        const step_len: usize = @min(@max(max_step, 1), rem_prompt);
        const end: usize = pos + step_len;
        const is_last = (end == req.prompt.len);

        var last_logits: ?[]const f32 = null;
        if (lane.prompt_logprobs_active) {
            const vocab_u: usize = @intCast(self.model_info.vocab_size);
            const ChunkAllRowsCtx = struct {
                allocator: std.mem.Allocator,
                dump_path: ?[]const u8,
                vocab: usize,
                prompt: []const u32,
                chunk_pos: usize,
                req_id: u64,
                sink: Sink,
                cached: u32,
                top_k: usize,
                last_buf: []f32,
                saw_last_row: bool = false,
                write_failed: bool = false,
                sink_stopped: bool = false,

                fn emitBatch(c: *@This(), batch: []const Logprob) bool {
                    if (batch.len == 0) return true;
                    var ev: Event = .{
                        .kind = .prefilled,
                        .cached = c.cached,
                        .prompt_tokens = 0,
                    };
                    ev.setLogprobs(batch);
                    if (c.sink.event(c.sink.ctx, c.req_id, &ev) == .stop) {
                        c.sink_stopped = true;
                        return false;
                    }
                    return true;
                }

                fn onRows(raw: *anyopaque, row_start: usize, n_rows: usize, logits_f32: []const f32) anyerror!void {
                    const c: *@This() = @ptrCast(@alignCast(raw));
                    if (logits_f32.len != n_rows * c.vocab) return error.InvalidShape;
                    const global_start = c.chunk_pos + row_start;
                    const global_end = global_start + n_rows;
                    const dump_limit = c.prompt.len -| 1;
                    const dump_end = @min(global_end, dump_limit);
                    const n_dump: usize = if (dump_end > global_start) dump_end - global_start else 0;
                    if (n_dump > 0) {
                        if (c.dump_path) |dp| {
                            pack_fs.appendPromptLogitsDumpRows(
                                c.allocator,
                                dp,
                                @intCast(n_dump),
                                @intCast(c.vocab),
                                logits_f32[0 .. n_dump * c.vocab],
                            ) catch |err| {
                                c.write_failed = true;
                                return err;
                            };
                        }
                        var top_buf: [MAX_TOP_LOGPROBS]Bias = undefined;
                        var batch: [MAX_EVENT_TOKENS]Logprob = undefined;
                        var batch_len: usize = 0;
                        for (0..n_dump) |r| {
                            const row_slice = logits_f32[r * c.vocab .. (r + 1) * c.vocab];
                            const target_tok = c.prompt[global_start + r + 1];
                            batch[batch_len] = computeLogprob(row_slice, target_tok, top_buf[0..c.top_k]);
                            batch_len += 1;
                            if (batch_len == MAX_EVENT_TOKENS) {
                                if (!c.emitBatch(batch[0..batch_len])) return error.SinkStopped;
                                batch_len = 0;
                            }
                        }
                        if (batch_len > 0) {
                            if (!c.emitBatch(batch[0..batch_len])) return error.SinkStopped;
                        }
                    }
                    if (global_end == c.prompt.len and n_rows > 0) {
                        const off = (n_rows - 1) * c.vocab;
                        @memcpy(c.last_buf, logits_f32[off .. off + c.vocab]);
                        c.saw_last_row = true;
                    }
                }
            };
            var chunk_ctx: ChunkAllRowsCtx = .{
                .allocator = self.allocator,
                .dump_path = if (lane.dump_active) self.prompt_logits_dump_path.? else null,
                .vocab = vocab_u,
                .prompt = req.prompt,
                .chunk_pos = pos,
                .req_id = req.id,
                .sink = req.sink,
                .cached = lane.cached,
                .top_k = @min(@as(usize, req.logprobs), MAX_TOP_LOGPROBS),
                .last_buf = lane.dump_last_buf.?,
            };
            const row_sink: vtable_mod.PromptLogitsSink = .{
                .ctx = @ptrCast(&chunk_ctx),
                .on_rows = ChunkAllRowsCtx.onRows,
            };
            const pf_v = if (self.test_prefill_all_logits_hook) |hook| blk_hk: {
                const hv = hook(self.test_prefill_all_logits_ctx, req.prompt[pos..end], row_sink);
                if (hv.isOk()) {
                    // Test hook bypasses `vtable.prefillAllLogitsSlice`; mirror its Ledger commit.
                    const ledger = vtable_mod.ledgerPtr(self.model_handle);
                    const b_items = [_]quickcache.BindItem{.{
                        .seq = seq,
                        .append = @intCast(step_len),
                        .tokens = req.prompt_i32[pos..end],
                    }};
                    if (ledger.bind(1, &b_items, .{})) |lease| {
                        ledger.complete(lease, .ok) catch {};
                    } else |_| {}
                }
                break :blk_hk hv;
            } else vtable_mod.prefillAllLogitsSlice(self.model_handle, lane.gpu_slot, req.prompt[pos..end], row_sink);
            if (chunk_ctx.sink_stopped) {
                const rsn: Reason = if (req.cancelled.load(.acquire)) .cancelled else .stop;
                self.finishLane(seq.slot, rsn, Verdict.ok, rsn == .stop, false);
                return 0;
            }
            if (!pf_v.isOk()) {
                const err_v = if (chunk_ctx.write_failed)
                    Verdict.refuse(.failed, "failed writing prompt logits dump")
                else
                    pf_v;
                self.finishLane(seq.slot, .failed, err_v, false, false);
                return 0;
            }
            if (chunk_ctx.saw_last_row) lane.dump_saw_final_row = true;
            if (is_last) {
                if (!lane.dump_saw_final_row) {
                    const missing = if (lane.dump_active)
                        Verdict.refuse(.failed, "prompt_logits_dump prefill missing final row")
                    else
                        Verdict.refuse(.failed, "prompt_logprobs prefill missing final row");
                    self.finishLane(seq.slot, .failed, missing, false, false);
                    return 0;
                }
                if (lane.dump_active) lane.dump_complete = true;
                last_logits = lane.dump_last_buf.?;
            }
        } else {
            const rem_after_chunk = req.prompt.len - end;
            if ((lane.spec_active or lane.keeps_rings) and lane.df2_win > 0) {
                vtable_mod.setSlotDFlash2TapEnabled(self.model_handle, lane.gpu_slot, rem_after_chunk < lane.df2_win);
            }
            const next_end = @min(end + chunk_sz, req.prompt.len);
            // The step after this one can belong to another request, so only a request alone names its next tokens.
            const lookahead: vtable_mod.PrefillLookahead = .{
                .next_tokens = if (is_solo and !is_last) req.prompt[end..next_end] else &.{},
                .rem_after_chunk = rem_after_chunk,
                .next_emit_logits = !is_last and (next_end == req.prompt.len),
            };
            const on_cuda = self.samplesOnCuda(req);
            var cuda_tok: u32 = 0;
            const pf_v = if (on_cuda)
                vtable_mod.prefillSliceAtCudaFast(
                    self.model_handle,
                    lane.gpu_slot,
                    req.prompt[pos..end],
                    null,
                    is_last,
                    if (isGreedySampling(req.sampling)) null else makeCudaSamplerSpec(req.sampling, lane.req_seed),
                    &cuda_tok,
                )
            else
                vtable_mod.prefillSliceAt(
                    self.model_handle,
                    lane.gpu_slot,
                    req.prompt[pos..end],
                    null,
                    is_last,
                    lookahead,
                    &last_logits,
                );
            if (!pf_v.isOk()) {
                self.finishLane(seq.slot, .failed, pf_v, false, false);
                return 0;
            }
            if (on_cuda and is_last) lane.gpu_first_tok = cuda_tok;
        }

        lane.kv_pos = @intCast(end);
        sched.commitPrefill(lane.slot_handle, @intCast(step_len), 0) catch |err| {
            self.finishLane(seq.slot, .failed, verdictFromSchedError(err), false, false);
            return 0;
        };
        // T1: log the committed `step_len` AFTER success, not the planned `item.token_count`.
        if (step_len > 0) {
            if (lane.prefill_chunk_count < lane.prefill_chunks.len) {
                lane.prefill_chunks[lane.prefill_chunk_count] = @intCast(step_len);
                lane.prefill_chunk_count += 1;
            } else {
                lane.prefill_chunk_overflow += 1;
            }
        }
        if (is_last) {
            self.onPrefillComplete(seq.slot, last_logits);
        }
        return @intCast(step_len);
    }

    fn stepSoloPlainDecode(self: *Qwen4EngineRuntime, slot_idx: u32) void {
        self.flushPendingGroupCommit();
        const lane = &self.lanes[slot_idx];
        const req = lane.req;
        const ctx_win = self.model_info.context_window;
        if (req.cancelled.load(.acquire)) {
            self.finishLane(slot_idx, .cancelled, Verdict.ok, false, false);
            return;
        }
        if (lane.emitted >= req.max_tokens or lane.kv_pos >= ctx_win) {
            self.finishLane(slot_idx, .length, Verdict.ok, true, false);
            return;
        }
        if (!self.ensureLeftGdnRounds(&.{lane.gpu_slot})) return;
        if (!vtable_mod.verifyGpuSlotSeq(self.model_handle, lane.gpu_slot, lane.seq)) {
            self.finishLane(slot_idx, .failed, Verdict.refuse(.failed, "gpu slot / ledger seq mismatch"), false, false);
            return;
        }

        const input_tok = lane.next_tok;
        const host_has_model_mask = self.model_suppress_mask != null;
        var cur_logits: ?[]const f32 = null;
        var new_tok: u32 = 0;

        if (lane.pipe_inflight > 0 or (lane.can_pipe_plain and !lane.tg_state.isForcing())) {
            const t_dg0 = nowNs();
            if (lane.pipe_inflight == 0) {
                const sv0 = vtable_mod.submitPlainGreedyFirst(self.model_handle, lane.gpu_slot, input_tok, host_has_model_mask);
                if (!sv0.isOk()) {
                    self.finishLane(slot_idx, .failed, sv0, false, false);
                    return;
                }
                lane.pipe_inflight = 1;
            }
            const rem_after_cur = stepTokenBudget(lane.emitted + 1, req.max_tokens, lane.kv_pos + 1, ctx_win);
            if (lane.pipe_inflight == 1 and rem_after_cur > 0 and !lane.tg_state.isForcing()) {
                const sv1 = vtable_mod.submitPlainGreedyNext(self.model_handle, lane.gpu_slot, host_has_model_mask);
                if (!sv1.isOk()) {
                    self.finishLane(slot_idx, .failed, sv1, false, false);
                    return;
                }
                lane.pipe_inflight = 2;
            }
            var raw_tok: u32 = 0;
            const fv = vtable_mod.finishPlainGreedyStep(self.model_handle, lane.gpu_slot, &raw_tok);
            lane.plain_dec_gpu_ns += nowNs() -| t_dg0;
            if (!fv.isOk()) {
                if (lane.pipe_inflight > 1) lane.plain_discarded_steps += lane.pipe_inflight - 1;
                lane.pipe_inflight = 0;
                self.finishLane(slot_idx, .failed, fv, false, false);
                return;
            }
            lane.pipe_inflight -= 1;
            lane.kv_pos += 1;
            lane.plain_steps += 1;
            lane.plain_pipelined_steps += 1;
            const applied_tok = lane.tg_state.apply(raw_tok);
            if (applied_tok != raw_tok and lane.pipe_inflight > 0) {
                vtable_mod.discardPlainGreedyPending(self.model_handle, lane.gpu_slot);
                lane.plain_discarded_steps += lane.pipe_inflight;
                lane.pipe_inflight = 0;
            }
            new_tok = applied_tok;
        } else if (self.samplesOnCuda(req)) {
            var cuda_tok: u32 = 0;
            const t_dg0 = nowNs();
            const dv = vtable_mod.decodeStepCudaSampled(self.model_handle, lane.gpu_slot, input_tok, makeCudaSamplerSpec(req.sampling, lane.req_seed), &cuda_tok);
            lane.plain_dec_gpu_ns += nowNs() -| t_dg0;
            if (!dv.isOk()) {
                self.finishLane(slot_idx, .failed, dv, false, false);
                return;
            }
            lane.kv_pos += 1;
            new_tok = lane.tg_state.apply(cuda_tok);
            lane.plain_steps += 1;
        } else {
            const topk_req = if (vtable_mod.supportsGpuTopK(self.model_handle))
                gpuTopKRequest(req.sampling, req.logprobs, self.model_info.vocab_size)
            else
                null;
            if (topk_req) |k_req| {
                var tk_vals: [MAX_GPU_TOPK]f32 = undefined;
                var tk_ids: [MAX_GPU_TOPK]i32 = undefined;
                const t_dg0 = nowNs();
                const dv = vtable_mod.decodeStepTopK(
                    self.model_handle,
                    lane.gpu_slot,
                    input_tok,
                    k_req,
                    tk_vals[0..k_req],
                    tk_ids[0..k_req],
                );
                lane.plain_dec_gpu_ns += nowNs() -| t_dg0;
                if (!dv.isOk()) {
                    self.finishLane(slot_idx, .failed, dv, false, false);
                    return;
                }
                lane.kv_pos += 1;
                const t_sc0 = nowNs();
                new_tok = lane.tg_state.apply(sampleNextTokenTopKWithUniform(
                    self.allocator,
                    &self.sampler_scratch,
                    tk_vals[0..k_req],
                    tk_ids[0..k_req],
                    req.sampling,
                    .{ .model = self.model_suppress_mask },
                    targetDrawUniform(lane.req_seed, lane.emitted),
                ));
                lane.plain_sample_cpu_ns += nowNs() -| t_sc0;
                lane.plain_steps += 1;
            } else {
                const t_dg0 = nowNs();
                const dv = vtable_mod.decodeStepSlice(
                    self.model_handle,
                    lane.gpu_slot,
                    input_tok,
                    &cur_logits,
                );
                lane.plain_dec_gpu_ns += nowNs() -| t_dg0;
                if (!dv.isOk()) {
                    self.finishLane(slot_idx, .failed, dv, false, false);
                    return;
                }
                lane.kv_pos += 1;
                const t_sc0 = nowNs();
                new_tok = lane.tg_state.apply(self.sampleNextTokenAtPos(cur_logits, req.sampling, lane.req_seed, lane.emitted));
                lane.plain_sample_cpu_ns += nowNs() -| t_sc0;
                lane.plain_steps += 1;
                lane.cpu_sample_steps += 1;
            }
        }

        const tm = vtable_mod.lastStepTimingMs(self.model_handle);
        lane.stats.rounds += 1;
        lane.plain_decode_tokens += 1;
        lane.decode_steps_by_batch[1] += 1;
        lane.batch_gpu_ms_sum[1] += tm.gpu_ms;
        lane.batch_host_ms_sum[1] += tm.host_ms;
        _ = self.decode_steps_by_batch[1].fetchAdd(1, .monotonic);
        lane.next_tok = new_tok;
        var finish_reason: ?Reason = null;
        if (req.cancelled.load(.acquire)) {
            finish_reason = .cancelled;
        } else if (self.shouldStopBeforeEmit(req, new_tok)) {
            finish_reason = .stop;
        } else {
            var top_buf: [MAX_TOP_LOGPROBS]Bias = undefined;
            var lp_arr: [1]Logprob = undefined;
            const lp_slice: []const Logprob = if (req.logprobs > 0) blk_lp: {
                const top_k = @min(@as(usize, req.logprobs), MAX_TOP_LOGPROBS);
                lp_arr[0] = computeLogprobFromRow(cur_logits, new_tok, top_buf[0..top_k]);
                break :blk_lp &lp_arr;
            } else &.{};
            const tok_arr = [_]u32{new_tok};
            const act = emitTokens(req.sink, req.id, &tok_arr, lp_slice);
            lane.emitted += 1;
            if (act == .stop) {
                finish_reason = if (req.cancelled.load(.acquire)) .cancelled else .stop;
            } else if (lane.emitted >= req.max_tokens or lane.kv_pos >= ctx_win) {
                finish_reason = .length;
            }
        }

        const committed = [_]i32{@intCast(input_tok)};
        const is_done = finish_reason != null;
        _ = self.scheduler.?.commitDecode(lane.slot_handle, &committed, is_done, 0) catch |err| {
            self.finishLane(slot_idx, .failed, verdictFromSchedError(err), false, false);
            return;
        };
        if (finish_reason) |rsn| {
            self.finishLane(slot_idx, rsn, Verdict.ok, rsn == .stop or rsn == .length, true);
        }
    }

    fn stepSoloDecodeLane(self: *Qwen4EngineRuntime, slot_idx: u32) void {
        self.flushPendingGroupCommit();
        const lane = &self.lanes[slot_idx];
        if (!lane.active) return;
        if (!self.ensureLeftGdnRounds(&.{lane.gpu_slot})) return;
        if (!vtable_mod.verifyGpuSlotSeq(self.model_handle, lane.gpu_slot, lane.seq)) {
            self.finishLane(slot_idx, .failed, Verdict.refuse(.failed, "gpu slot / ledger seq mismatch"), false, false);
            return;
        }
        if (lane.solo_spec != null) {
            const kv_before = lane.kv_pos;
            const drafted_before = lane.stats.drafted;
            const res = self.stepOneSpecRound(lane);
            const kv_after = lane.kv_pos;
            const tm = vtable_mod.lastStepTimingMs(self.model_handle);
            lane.decode_steps_by_batch[1] += 1;
            lane.batch_gpu_ms_sum[1] += tm.gpu_ms;
            lane.batch_host_ms_sum[1] += tm.host_ms;
            _ = self.decode_steps_by_batch[1].fetchAdd(1, .monotonic);
            if (lane.stats.drafted > drafted_before) lane.draft_steps += 1;
            const sched = &self.scheduler.?;
            const ledger = vtable_mod.ledgerPtr(self.model_handle);

            switch (res) {
                .failed => |fv| {
                    self.finishLane(slot_idx, .failed, fv, false, false);
                    return;
                },
                .continued => {
                    if (kv_after > kv_before) {
                        const ltoks = ledger.seqTokens(lane.seq) catch {
                            self.finishLane(slot_idx, .failed, Verdict.refuse(.failed, "ledger seqTokens failed"), false, false);
                            return;
                        };
                        var cbuf: [spec_decode.MAX_VERIFY_TOKENS]i32 = undefined;
                        const k: usize = kv_after - kv_before;
                        @memcpy(cbuf[0..k], ltoks[kv_before..kv_after]);
                        _ = sched.commitDecode(lane.slot_handle, cbuf[0..k], false, 0) catch |err| {
                            self.finishLane(slot_idx, .failed, verdictFromSchedError(err), false, false);
                            return;
                        };
                    }
                },
                .finished => |rsn| {
                    if (kv_after > kv_before) {
                        const ltoks = ledger.seqTokens(lane.seq) catch {
                            self.finishLane(slot_idx, .failed, Verdict.refuse(.failed, "ledger seqTokens failed"), false, false);
                            return;
                        };
                        var cbuf: [spec_decode.MAX_VERIFY_TOKENS]i32 = undefined;
                        const k: usize = kv_after - kv_before;
                        @memcpy(cbuf[0..k], ltoks[kv_before..kv_after]);
                        _ = sched.commitDecode(lane.slot_handle, cbuf[0..k], true, 0) catch |err| {
                            self.finishLane(slot_idx, .failed, verdictFromSchedError(err), false, false);
                            return;
                        };
                        self.finishLane(slot_idx, rsn, Verdict.ok, rsn == .stop or rsn == .length, true);
                    } else {
                        self.finishLane(slot_idx, rsn, Verdict.ok, rsn == .stop or rsn == .length, false);
                    }
                },
            }
            return;
        }
        self.stepSoloPlainDecode(slot_idx);
    }

    /// Streams staged tokens from the previous batched decode group/step to the HTTP server.
    /// NEVER calls `finishLane`: records `lane.pending_finish` for `sweepFinishedLanes()`.
    /// Bare calls are permitted ONLY while a group CB is in flight (`in_flight_batch == true`),
    /// followed unconditionally by `sweepFinishedLanes()` once `in_flight_batch` clears.
    fn flushPendingEmits(self: *Qwen4EngineRuntime) void {
        const cnt = self.pending_emit_count;
        if (cnt == 0) return;
        self.pending_emit_count = 0;

        for (self.pending_emits[0..cnt]) |pe| {
            const lane = &self.lanes[pe.lane_idx];
            if (!lane.active or lane.req != pe.req) continue;
            var stop_from_sink = false;
            if (pe.n_toks > 0) {
                var lp_arr: [1]Logprob = undefined;
                const lp_slice: []const Logprob = if (pe.has_lp) blk_lp: {
                    lp_arr[0] = pe.lp;
                    break :blk_lp &lp_arr;
                } else &.{};
                const act = emitTokens(pe.req.sink, pe.req.id, pe.toks[0..pe.n_toks], lp_slice);
                if (act == .stop) stop_from_sink = true;
            }
            if (stop_from_sink) {
                const rsn: Reason = if (pe.req.cancelled.load(.acquire)) .cancelled else .stop;
                lane.pending_finish = .{
                    .reason = rsn,
                    .verdict = Verdict.ok,
                    .keep_turn = (rsn == .stop) and !lane.in_flight_batch,
                    .already_ended_in_sched = pe.already_ended_in_sched,
                };
            } else if (pe.finish_reason) |rsn| {
                lane.pending_finish = .{
                    .reason = rsn,
                    .verdict = pe.finish_verdict,
                    .keep_turn = pe.keep_turn,
                    .already_ended_in_sched = pe.already_ended_in_sched,
                };
            }
        }
    }

    /// Single finish owner for deferred, streamed, and cancelled lanes (`R1`).
    /// Never tears down a lane while `in_flight_batch == true`.
    fn sweepFinishedLanes(self: *Qwen4EngineRuntime) void {
        for (self.lanes, 0..) |*lane, idx| {
            if (!lane.active or lane.in_flight_batch) continue;
            if (lane.pending_finish) |pf| {
                lane.pending_finish = null;
                const rsn: Reason = if (pf.reason == .stop and lane.req.cancelled.load(.acquire)) .cancelled else pf.reason;
                const keep: bool = if (rsn == .cancelled) false else pf.keep_turn;
                self.finishLane(@intCast(idx), rsn, pf.verdict, keep, pf.already_ended_in_sched);
            } else if (lane.req.cancelled.load(.acquire)) {
                self.finishLane(@intCast(idx), .cancelled, Verdict.ok, false, false);
            }
        }
    }

    /// Structural non-inflight flush: streams staged tokens and immediately finishes every
    /// lane that stopped, completed, or cancelled so callers only ever see live lanes (`R1`).
    fn flushAndSweep(self: *Qwen4EngineRuntime) void {
        self.flushPendingEmits();
        self.sweepFinishedLanes();
    }

    fn activeOf(self: *const Qwen4EngineRuntime, lanes: []const u32) u32 {
        var n: u32 = 0;
        for (lanes) |sidx| n += @intFromBool(self.lanes[sidx].active);
        return n;
    }

    /// The drafts of `lane` for its next step, if they are for the token that comes next.
    fn readyDrafts(lane: *const ActiveLane) []const u32 {
        return if (lane.drafts_at == lane.kv_pos) lane.drafts[0..lane.draft_count] else &.{};
    }

    /// How many drafts may follow the next token of `lane`: none before a forced token, and none after the end of the
    /// answer or of the context.
    fn draftRoom(self: *const Qwen4EngineRuntime, lane: *const ActiveLane) u32 {
        if (lane.tg_state.isForcing()) return 0;
        return nextSpecDraftLimit(lane.emitted, lane.req.max_tokens, lane.kv_pos, self.model_info.context_window, self.maxDraftAt(lane.kv_pos));
    }

    /// Lazily builds or catches up `lane.copy_lookup` from `ltoks[0..lane.kv_pos]` (the ledger's
    /// single source of truth) when a lane enters a group step. Solo requests never call this.
    fn ensureLaneCopyLookupFromTokens(self: *Qwen4EngineRuntime, lane: *ActiveLane, ltoks: []const i32) void {
        if (self.group_drafts.max_requests < 2 or !lane.keeps_rings) return;
        const target_kv = lane.kv_pos;
        if (target_kv < spec_decode.quickdraft.lookup.NGRAM) return;
        if (lane.copy_lookup != null and lane.copy_lookup_kv == target_kv) return;
        if (ltoks.len < target_kv) return;
        if (lane.copy_lookup) |*cl| {
            if (lane.copy_lookup_kv > target_kv) {
                cl.deinit();
                lane.copy_lookup = null;
                lane.copy_lookup_kv = 0;
            }
        }
        if (lane.copy_lookup) |*idx| {
            idx.extendI32(ltoks[lane.copy_lookup_kv..target_kv]) catch {
                idx.deinit();
                lane.copy_lookup = null;
                lane.copy_lookup_kv = 0;
                return;
            };
            lane.copy_lookup_kv = target_kv;
            return;
        }
        var idx = spec_decode.quickdraft.SuffixIndex.init(self.allocator);
        idx.extendI32(ltoks[0..target_kv]) catch {
            idx.deinit();
            return;
        };
        lane.copy_lookup = idx;
        lane.copy_lookup_kv = target_kv;
    }

    /// Lazily populates or catches up `lane.copy_lookup` from `ledger.seqTokens(lane.seq)` when
    /// entering a group step so solo requests never allocate, copy, or hash a suffix index.
    fn ensureLaneCopyLookup(self: *Qwen4EngineRuntime, lane: *ActiveLane) void {
        if (self.group_drafts.max_requests < 2 or !lane.keeps_rings) return;
        if (lane.kv_pos < spec_decode.quickdraft.lookup.NGRAM) return;
        if (lane.copy_lookup != null and lane.copy_lookup_kv == lane.kv_pos) return;
        const ledger = vtable_mod.ledgerPtr(self.model_handle);
        const ltoks = ledger.seqTokens(lane.seq) catch return;
        self.ensureLaneCopyLookupFromTokens(lane, ltoks);
    }

    /// Idempotently appends committed tokens into `lane.copy_lookup`, enforcing `copy_lookup_kv == new_kv`.
    /// On OOM or any cursor mismatch, cleanly drops the optional index (fail-open to normal DFlash2 drafting).
    fn recordLaneCopyTokens(self: *Qwen4EngineRuntime, lane: *ActiveLane, toks: []const u32, new_kv: u32) void {
        _ = self;
        if (lane.copy_lookup) |*idx| {
            if (new_kv <= lane.copy_lookup_kv) return;
            if (lane.copy_lookup_kv + @as(u32, @intCast(toks.len)) != new_kv) {
                idx.deinit();
                lane.copy_lookup = null;
                lane.copy_lookup_kv = 0;
                return;
            }
            idx.extend(toks) catch {
                idx.deinit();
                lane.copy_lookup = null;
                lane.copy_lookup_kv = 0;
                return;
            };
            lane.copy_lookup_kv = new_kv;
        }
    }

    /// Attempts to populate `lane.drafts` from a strong (`>= STRONG_SUFFIX`) 4-gram match in
    /// `lane.copy_lookup` at `(next_tok, next_kv)`. Returns the number of copy drafts stored (`0` if none).
    /// Truncates after the first stop token (`e5746bb3:mtp.zig:23928-23932`).
    fn tryFillCopyDraftForLane(
        self: *Qwen4EngineRuntime,
        lane: *ActiveLane,
        next_tok: u32,
        next_kv: u32,
        room: u32,
        max_copy_d: u32,
    ) u32 {
        if (room == 0 or max_copy_d == 0) return 0;
        const idx = if (lane.copy_lookup) |*cl| cl else return 0;
        if (lane.copy_lookup_kv != next_kv) return 0;
        const lane_cap: u32 = @min(@min(max_copy_d, room), @as(u32, @intCast(lane.drafts.len)));
        if (lane_cap == 0) return 0;
        const m_opt = idx.matchBestFlush(next_tok, lane_cap) catch {
            idx.deinit();
            lane.copy_lookup = null;
            lane.copy_lookup_kv = 0;
            return 0;
        };
        const m = m_opt orelse return 0;
        if (m.suffix < spec_decode.quickdraft.lookup.STRONG_SUFFIX or m.draft.len == 0) return 0;
        const take: usize = @min(m.draft.len, lane_cap);
        var produced: u32 = 0;
        for (m.draft[0..take]) |tok| {
            lane.drafts[produced] = tok;
            produced += 1;
            if (self.shouldStopBeforeEmit(lane.req, tok)) break;
        }
        if (produced == 0) return 0;
        lane.draft_count = produced;
        lane.drafts_at = next_kv;
        lane.drafts_from_copy = true;
        return produced;
    }

    /// Populates zero-GPU-cost copy drafts on any lane in `lanes` that has a `STRONG_SUFFIX`
    /// prompt/history continuation, respecting `groupMaxCopyW(target_w)` and `groupMaxRows()`.
    fn tryFillCopyDraftsForGroup(self: *Qwen4EngineRuntime, lanes: []const u32, target_w: u32) usize {
        if (target_w < 2 or self.test_drafts_hook != null) return 0;
        const max_copy_w = group_drafts_mod.PluginGroupDepths.groupMaxCopyW(target_w);
        const max_copy_d: u32 = max_copy_w -| 1;
        if (max_copy_d == 0) return 0;
        const base_rows: u32 = @as(u32, @intCast(lanes.len)) * target_w;
        var slack_rows: u32 = self.draftGroupMaxRows() -| base_rows;
        var filled: usize = 0;
        for (lanes) |sidx| {
            const lane = &self.lanes[sidx];
            if (!lane.active or readyDrafts(lane).len > 0) continue;
            self.ensureLaneCopyLookup(lane);
            const room = self.draftRoom(lane);
            const lane_max_d: u32 = @min(max_copy_d, (target_w -| 1) + slack_rows);
            const produced = self.tryFillCopyDraftForLane(lane, lane.next_tok, lane.kv_pos, room, lane_max_d);
            if (produced > 0) {
                if (1 + produced > target_w) slack_rows -|= (1 + produced) - target_w;
                filled += 1;
            }
        }
        return filled;
    }

    /// The best line of the tree. The drafter makes its whole tree also for few rows: a small one can fork early, and its
    /// line is then shorter than asked for.
    fn keepDrafts(self: *const Qwen4EngineRuntime, lane: *ActiveLane, tree: *const spec_tree.SpecTree) void {
        const max_d: usize = @min(@as(usize, GROUP_ROWS - 1), lane.drafts.len);
        const line = tree.bestLine(max_d);
        lane.draft_count = @intCast(line.len - 1);
        @memcpy(lane.drafts[0..lane.draft_count], line.tokens[1..line.len]);
        lane.drafts_at = lane.kv_pos;
        lane.drafts_from_copy = false;
        if (comptime @import("builtin").is_test) if (self.test_drafts_hook) |hook| {
            lane.draft_count = @min(self.draftRoom(lane), @as(u32, @intCast(max_d)));
            hook(self.test_drafts_ctx, lane.req.id, lane.emitted, lane.drafts[0..lane.draft_count]);
        };
    }

    /// Makes the drafts that `lanes` do not have yet. When `>= 2` active lanes need drafts on
    /// Metal (and no test draft hook is active), batches them into ONE `draftGroupGreedy` CB (`turbonax #380`).
    fn draftForGroup(self: *Qwen4EngineRuntime, lanes: []const u32, target_w: u32) void {
        const use_batch_draft = vtable_mod.hasMetalGpu(self.model_handle) and self.test_drafts_hook == null;
        if (use_batch_draft and target_w >= 2) batch: {
            const lists = step_lists.alloc(DraftLists, self.group_work.allocator(), lanes.len) catch {
                std.log.warn("qwen4: no memory for the drafts of {d} requests in one step, each drafts alone", .{lanes.len});
                break :batch;
            };
            const b_sidx = lists.sidx;
            const b_slots = lists.slots;
            const b_anchors = lists.anchors;
            var b_cnt: usize = 0;
            for (lanes) |sidx| {
                const lane = &self.lanes[sidx];
                if (!lane.active or readyDrafts(lane).len > 0) continue;
                const room = self.draftRoom(lane);
                if (room == 0) continue;
                if (self.fitsInGroupStep(b_cnt + 1, target_w)) {
                    b_sidx[b_cnt] = sidx;
                    b_slots[b_cnt] = lane.gpu_slot;
                    b_anchors[b_cnt] = lane.next_tok;
                    b_cnt += 1;
                }
            }
            if (b_cnt >= 2) {
                const out_drafts = lists.drafts;
                const out_lens = lists.lens;
                @memset(out_lens, 0);
                const bv = vtable_mod.draftGroupGreedy(
                    self.model_handle,
                    b_slots[0..b_cnt],
                    b_anchors[0..b_cnt],
                    target_w,
                    out_drafts[0..b_cnt],
                    out_lens[0..b_cnt],
                );
                if (bv.isOk()) {
                    for (0..b_cnt) |bi| {
                        const lane = &self.lanes[b_sidx[bi]];
                        const room = self.draftRoom(lane);
                        const take = @min(@min(out_lens[bi], room), @as(u32, @intCast(lane.drafts.len)));
                        var produced: u32 = 0;
                        for (0..take) |tj| {
                            const tok = out_drafts[bi][tj];
                            lane.drafts[produced] = tok;
                            produced += 1;
                            if (self.shouldStopBeforeEmit(lane.req, tok)) break;
                        }
                        lane.draft_count = produced;
                        lane.drafts_at = lane.kv_pos;
                        lane.drafts_from_copy = false;
                    }
                } else if (!self.batched_draft_fallback_logged) {
                    self.batched_draft_fallback_logged = true;
                    std.log.warn("qwen4: batched group draft failed ({s}), falling back to per-lane drafting", .{bv.whySlice()});
                }
            }
        }
        for (lanes) |sidx| {
            const lane = &self.lanes[sidx];
            if (!lane.active or readyDrafts(lane).len > 0) continue;
            const room = self.draftRoom(lane);
            if (room == 0) continue;
            var tree: spec_tree.SpecTree = undefined;
            const v = vtable_mod.draftSpeculativeTree(self.model_handle, lane.gpu_slot, lane.next_tok, room, lane.req.end_tokens, &tree);
            if (!v.isOk()) {
                self.flushAndSweep();
                if (lane.active) self.finishLane(sidx, .failed, v, false, false);
                continue;
            }
            self.keepDrafts(lane, &tree);
        }
    }

    /// Clamps a lane's ready draft count so the entire group step never exceeds `draftGroupMaxRows()`,
    /// letting copy drafts consume only available slack above `g_len * ask` and truncating excess
    /// copy drafts instead of failing the group with `InvalidShape` (B3).
    fn clampLaneStepDrafts(
        is_copy: bool,
        ready_len: usize,
        ask: u32,
        room: u32,
        max_copy_d: u32,
        copy_slack: *u32,
        rem_draft_budget: *u32,
    ) u32 {
        const base_d: u32 = ask -| 1;
        const cap_d: u32 = if (is_copy) blk_c: {
            const allowed_d = @min(max_copy_d, base_d + copy_slack.*);
            const want = @min(@as(u32, @intCast(ready_len)), @min(allowed_d, room));
            const clamped = @min(want, rem_draft_budget.*);
            if (clamped > base_d) copy_slack.* -|= clamped - base_d;
            break :blk_c clamped;
        } else @min(@as(u32, @intCast(ready_len)), @min(@min(base_d, room), rem_draft_budget.*));
        rem_draft_budget.* -|= cap_d;
        return cap_d;
    }

    /// Single-owner maximum rows in one plain batched decode step WITHOUT drafts (`MetalExecutor.groupRows()`).
    fn groupMaxRows(self: *const Qwen4EngineRuntime) u32 {
        return self.group_drafts.max_group_rows;
    }

    /// Single-owner maximum rows in one batched verify step WITH drafts (`MetalExecutor.draftStepRows`).
    fn draftGroupMaxRows(self: *const Qwen4EngineRuntime) u32 {
        return self.group_drafts.activeDraftMaxRows();
    }

    /// Requests that fit in one batched step when each request brings `ask` rows.
    fn groupCapForStep(self: *const Qwen4EngineRuntime, ask: u32) u32 {
        if (ask > 1) return @max(self.draftGroupMaxRows() / ask, 1);
        return step_kernels.BatchGroupPolicy.maxGroupRows(self.groupMaxRows(), @intCast(self.lanes.len));
    }

    /// True when `n_lanes` requests each carrying `rows_per_lane` rows fit inside the active step limit.
    fn fitsInGroupStep(self: *const Qwen4EngineRuntime, n_lanes: usize, rows_per_lane: u32) bool {
        const cap = if (rows_per_lane > 1) self.draftGroupMaxRows() else self.groupMaxRows();
        return @as(u64, n_lanes) * @as(u64, rows_per_lane) <= @as(u64, cap);
    }

    /// The round of `lanes`, with its drafts made (unless `defer_draft` is true for 1-wait fused
    /// Commit+Draft+Verify), or null if they take a plain step that the planner does not see.
    fn chooseDraftRound(self: *Qwen4EngineRuntime, lanes: []const u32) ?DraftRound {
        const chosen = self.next_round;
        self.next_round = null;
        if (!vtable_mod.groupDraftsReady(self.model_handle)) return null;
        for (lanes) |sidx| {
            const lane = &self.lanes[sidx];
            if (!lane.keeps_rings or !vtable_mod.mayDraft(self.model_handle, lane.gpu_slot)) return null;
        }
        const n: u32 = @intCast(lanes.len);
        if (self.group_drafts.maxRowsPerRequest(n) < 2) return null;
        return if (chosen) |c| (if (c.requests == n) c else .{ .requests = n, .rows = self.group_drafts.rows(n) }) else .{ .requests = n, .rows = self.group_drafts.rows(n) };
    }

    fn canUseFused1WaitGroup(self: *Qwen4EngineRuntime, lanes: []const u32, ask: u32) bool {
        if (ask < 2 or lanes.len < 2 or self.test_drafts_hook != null) return false;
        if (!vtable_mod.supportsFusedGroupDraftVerify(self.model_handle)) return false;
        if (!self.fitsInGroupStep(lanes.len, ask)) return false;
        const ctx_win = self.model_info.context_window;
        for (lanes) |sidx| {
            const lane = &self.lanes[sidx];
            if (!lane.active) return false;
            if (!isBatchedGreedyEligible(lane.req.sampling, lane.req.logprobs)) return false;
            if (readyDrafts(lane).len > 0) return false;
            if (self.draftRoom(lane) < ask - 1) return false;
            if (lane.kv_pos + ask > ctx_win) return false;
        }
        return true;
    }

    fn pendingCommitMatches(self: *const Qwen4EngineRuntime, gpu_slots: []const u32) bool {
        const pgc = self.pending_group_commit orelse return false;
        if (pgc.len != gpu_slots.len) return false;
        for (pgc) |it| {
            var found = false;
            for (gpu_slots) |gsl| if (gsl == it.gpu_slot) {
                found = true;
                break;
            };
            if (!found) return false;
        }
        return true;
    }

    /// Commits what `verdict` accepted, with the drafts for the next round in the same step if `drafts_next`, and leaves
    /// the tokens for the client. `finish`: the answer ends with this round.
    fn commitDrafts(
        self: *Qwen4EngineRuntime,
        sidx: u32,
        verdict: *const spec_decode.VerifiedRound,
        emit_cnt: u32,
        finish: ?Reason,
        drafts_next: bool,
    ) void {
        const lane = &self.lanes[sidx];
        const committed = verdict.committed_tokens[0..verdict.k_commit];
        lane.kv_pos += verdict.k_commit;
        lane.emitted += emit_cnt;
        lane.next_tok = verdict.bonus_token;
        self.recordLaneCopyTokens(lane, committed, lane.kv_pos);
        const room = if (drafts_next and finish == null) self.draftRoom(lane) else 0;
        var tree: spec_tree.SpecTree = undefined;
        const v = if (room > 0)
            vtable_mod.commitAndDraftNextTree(self.model_handle, lane.gpu_slot, verdict.accepted, committed, verdict.acceptedPathSlice(), lane.next_tok, room, lane.req.end_tokens, &tree)
        else
            vtable_mod.commitSpeculative(self.model_handle, lane.gpu_slot, verdict.accepted, committed);
        if (!v.isOk()) {
            self.finishLane(sidx, .failed, v, false, false);
            return;
        }
        if (room > 0) self.keepDrafts(lane, &tree);

        var tokens: [spec_decode.MAX_VERIFY_TOKENS]i32 = undefined;
        for (committed, tokens[0..committed.len]) |t, *o| o.* = @intCast(t);
        _ = self.scheduler.?.commitDecode(lane.slot_handle, tokens[0..committed.len], finish != null, 0) catch |err| {
            self.finishLane(sidx, .failed, verdictFromSchedError(err), false, false);
            return;
        };
        var pe: PendingEmit = .{
            .lane_idx = sidx,
            .req = lane.req,
            .n_toks = emit_cnt,
            .finish_reason = finish,
            .keep_turn = finish != null,
            .already_ended_in_sched = finish != null,
        };
        @memcpy(pe.toks[0..emit_cnt], verdict.emitted[0..emit_cnt]);
        self.pending_emits[self.pending_emit_count] = pe;
        self.pending_emit_count += 1;
    }

    /// The lists of a group of `requests`, and those for the drafts of its next round. The lists of the last group end.
    fn startGroup(self: *Qwen4EngineRuntime, requests: usize) error{OutOfMemory}!struct { GroupLists, DraftLists } {
        _ = self.group_work.reset(.retain_capacity);
        const work = self.group_work.allocator();
        return .{ try step_lists.alloc(GroupLists, work, requests), try step_lists.alloc(DraftLists, work, requests) };
    }

    /// After a call for the requests of `lanes` was refused: ends those that could not take part. For the others nothing
    /// has changed, so they go on with the next step. False: none of them is to blame.
    fn endRefused(self: *Qwen4EngineRuntime, lanes: []const u32, refused: []const ?Verdict) bool {
        var any = false;
        for (lanes, refused) |sidx, why| {
            const verdict = why orelse continue;
            if (!any) self.flushAndSweep();
            any = true;
            if (self.lanes[sidx].active) self.finishLane(sidx, .failed, verdict, false, false);
        }
        return any;
    }

    /// One step for each request on its own, where no step for all of them is possible.
    fn stepEachAlone(self: *Qwen4EngineRuntime, lanes: []const u32) void {
        self.flushAndSweep();
        for (lanes) |sidx| {
            if (!self.lanes[sidx].active) continue;
            self.lanes[sidx].can_pipe_plain = false;
            self.stepSoloPlainDecode(sidx);
        }
    }

    fn stepBatchedDecodePlan(self: *Qwen4EngineRuntime, plan: *const quickbatch.StepPlan) void {
        const sched = &self.scheduler.?;
        const ctx_win = self.model_info.context_window;

        const slot_indices = self.step_slot_indices;
        const gpu_slots = self.step_gpu_slots;
        const input_toks = self.step_input_toks;
        var batch_n: usize = 0;

        for (plan.slice()) |item| {
            const seq = sched.slot_pool.seqHandle(item.slot_handle) catch continue;
            if (seq.slot >= self.lanes.len) continue;
            const lane = &self.lanes[seq.slot];
            if (!lane.active) continue;
            if (lane.req.cancelled.load(.acquire) or lane.pending_finish != null) {
                self.flushAndSweep();
                continue;
            }
            if (lane.emitted >= lane.req.max_tokens or lane.kv_pos >= ctx_win) {
                self.flushAndSweep();
                if (lane.active) self.finishLane(seq.slot, .length, Verdict.ok, true, false);
                continue;
            }
            if (batch_n >= slot_indices.len) break;
            if (!vtable_mod.verifyGpuSlotSeq(self.model_handle, lane.gpu_slot, lane.seq)) {
                self.flushAndSweep();
                if (lane.active) self.finishLane(seq.slot, .failed, Verdict.refuse(.failed, "gpu slot / ledger seq mismatch"), false, false);
                continue;
            }
            const ready_v = vtable_mod.checkSlotDecodeReady(self.model_handle, lane.gpu_slot);
            if (!ready_v.isOk()) {
                self.flushAndSweep();
                if (lane.active) self.finishLane(seq.slot, .failed, ready_v, false, false);
                continue;
            }
            slot_indices[batch_n] = seq.slot;
            gpu_slots[batch_n] = lane.gpu_slot;
            input_toks[batch_n] = lane.next_tok;
            batch_n += 1;
        }
        if (batch_n == 0) {
            self.flushAndSweep();
            return;
        }

        // Single decoder interleaved with an active prefilling slot: flush & sweep then solo step.
        if (batch_n == 1) {
            self.next_round = null;
            self.flushPendingGroupCommit();
            self.flushAndSweep();
            const sidx = slot_indices[0];
            if (!self.lanes[sidx].active) return;
            self.lanes[sidx].can_pipe_plain = false;
            self.stepSoloPlainDecode(sidx);
            return;
        }

        // Split active decode rows into balanced micro-batch groups of `<= G` rows (`groupCapForStep`),
        // keeping every request's greedy text 0-ULP bit-identical to solo `M = 1` at any `N`.
        // Each group is submitted asynchronously BEFORE streaming the prior group/step's tokens
        // (`submit-before-stream` pipelining).
        // If all of them can draft, each brings `ask` rows, and fewer of them fit in a group.
        var round = self.chooseDraftRound(slot_indices[0..batch_n]);
        const ask: u32 = if (round) |r| r.rows else 1;
        const group_cap: u32 = self.groupCapForStep(ask);
        const g_cnt: u32 = step_kernels.BatchGroupPolicy.groupCount(@intCast(batch_n), group_cap);
        if (ask > 1 and g_cnt == 1) {
            _ = self.tryFillCopyDraftsForGroup(slot_indices[0..batch_n], ask);
        }
        const use_fused_1wait = g_cnt == 1 and self.canUseFused1WaitGroup(slot_indices[0..batch_n], ask);
        if (!use_fused_1wait) {
            self.flushPendingGroupCommit();
            if (round) |*r| if (r.rows > 1) {
                const t0 = nowNs();
                _ = self.tryFillCopyDraftsForGroup(slot_indices[0..batch_n], r.rows);
                self.draftForGroup(slot_indices[0..batch_n], r.rows);
                r.lead_ns += nowNs() -| t0;
            };
        } else if (self.pending_group_commit != null and !self.pendingCommitMatches(gpu_slots[0..batch_n])) {
            self.flushPendingGroupCommit();
        }
        var round_ns: u64 = if (round) |r| r.lead_ns else 0;
        var round_tokens: u32 = 0;
        var cut_short = false;
        const vocab: usize = @intCast(self.model_info.vocab_size);
        const has_gpu = vtable_mod.hasMetalGpu(self.model_handle);

        for (0..g_cnt) |gi| {
            const rg = step_kernels.BatchGroupPolicy.groupRange(@intCast(batch_n), group_cap, @intCast(gi));
            const lists, const next_drafts = self.startGroup(rg.end - rg.start) catch {
                cut_short = true;
                std.log.warn("qwen4: no memory for the lists of {d} requests in one step, each steps alone", .{rg.end - rg.start});
                self.stepEachAlone(slot_indices[rg.start..rg.end]);
                continue;
            };
            // Keep only lanes still active after the preceding group's `sweepFinishedLanes()`.
            var g_len: usize = 0;
            for (slot_indices[rg.start..rg.end], gpu_slots[rg.start..rg.end], input_toks[rg.start..rg.end]) |sidx, gsl, tok| {
                if (!self.lanes[sidx].active) continue;
                lists.sidx[g_len] = sidx;
                lists.gpu[g_len] = gsl;
                lists.tok[g_len] = tok;
                g_len += 1;
            }
            const g_sidx = lists.sidx[0..g_len];
            const g_gpu = lists.gpu[0..g_len];
            const g_tok = lists.tok[0..g_len];
            const t_group0 = nowNs();
            if (g_len < rg.end - rg.start) cut_short = true;
            if (g_len == 0) continue;

            if (g_len == 1 or !has_gpu) {
                cut_short = true;
                self.stepEachAlone(g_sidx);
                continue;
            }

            const BatchMode = union(enum) {
                greedy,
                topk: u32,
                full_logits,
            };
            var all_greedy = true;
            const group_samplings = lists.samplings;
            const group_logprobs = lists.logprobs;
            for (g_sidx, 0..) |sidx, bi| {
                const req = self.lanes[sidx].req;
                group_samplings[bi] = req.sampling;
                group_logprobs[bi] = req.logprobs;
                if (all_greedy and !isBatchedGreedyEligible(req.sampling, req.logprobs)) {
                    all_greedy = false;
                }
            }
            const batch_mode: BatchMode = if (all_greedy)
                .greedy
            else if (vtable_mod.supportsGpuTopK(self.model_handle)) blk_tk: {
                if (batchedGpuTopKWidth(group_samplings[0..g_len], group_logprobs[0..g_len], self.model_info.vocab_size)) |k_req| {
                    break :blk_tk .{ .topk = k_req };
                }
                break :blk_tk .full_logits;
            } else .full_logits;

            if (batch_mode == .full_logits) {
                const need = g_len * vocab;
                if (self.batch_logits_flat.len < need) {
                    cut_short = true;
                    std.log.warn("qwen4: no room for the logits of {d} requests in one step, each steps alone", .{g_len});
                    self.stepEachAlone(g_sidx);
                    continue;
                }
            }

            // The next token of each request, and its drafts after it.
            // Ragged chains right-pad with dummy token 0 (`rightPadRaggedTrees`, `e5746bb3:mtp.zig:27333`)
            // while `orig_w[bi]` clamps acceptance via `effectiveAcceptCap` so padded rows are never accepted.
            const rows = lists.rows;
            const orig_w = lists.orig_w;
            const first = lists.first;
            const row_toks: []u32 = @ptrCast(lists.row_toks);
            const pad_trees = lists.trees;
            var max_orig_w: u32 = 1;
            var can_ragged_pad = batch_mode == .greedy and ask > 1 and g_len >= 2 and self.cached_ragged_pad;
            const step_cap: u32 = self.draftGroupMaxRows();
            const base_step_rows: u32 = @as(u32, @intCast(g_len)) * ask;
            var copy_slack: u32 = step_cap -| base_step_rows;
            const max_copy_d: u32 = group_drafts_mod.PluginGroupDepths.groupMaxCopyW(ask) -| 1;
            var rem_draft_budget: u32 = step_cap -| @as(u32, @intCast(g_len));
            for (g_sidx, g_tok, 0..) |sidx, tok, bi| {
                const lane = &self.lanes[sidx];
                var drafts: []const u32 = &.{};
                if (batch_mode == .greedy and ask > 1) {
                    const room = self.draftRoom(lane);
                    if (room < ask - 1) cut_short = true;
                    drafts = readyDrafts(lane);
                    const cap_d = clampLaneStepDrafts(lane.drafts_from_copy, drafts.len, ask, room, max_copy_d, &copy_slack, &rem_draft_budget);
                    drafts = drafts[0..cap_d];
                }
                const w: u32 = @intCast(1 + drafts.len);
                orig_w[bi] = w;
                if (w > max_orig_w) max_orig_w = w;
                pad_trees[bi] = spec_tree.SpecTree.fromLinearChain(tok, drafts) catch unreachable;
            }
            if (can_ragged_pad) {
                if (max_orig_w <= 1 or max_orig_w > group_drafts_mod.PluginGroupDepths.MAX_RAGGED_PAD_WIDTH or
                    !self.fitsInGroupStep(g_len, max_orig_w))
                {
                    can_ragged_pad = false;
                } else {
                    for (g_sidx) |sidx| {
                        const kv_pos = self.lanes[sidx].kv_pos;
                        if (kv_pos + max_orig_w > ctx_win or max_orig_w - 1 > self.maxDraftAt(kv_pos)) {
                            can_ragged_pad = false;
                            break;
                        }
                    }
                }
            }
            if (can_ragged_pad) {
                _ = group_drafts_mod.rightPadRaggedTrees(pad_trees[0..g_len], orig_w[0..g_len], true);
            }
            var total: u32 = 0;
            for (0..g_len) |bi| {
                const w: u32 = pad_trees[bi].len;
                first[bi] = total;
                rows[bi] = w;
                @memcpy(row_toks[total..][0..w], pad_trees[bi].tokens[0..w]);
                total += w;
            }

            // Enter `#376` shared GDN rounds for drafting groups (`eff_max_w in 2..4`, where 1-wait
            // fused rounds carry `ask` rows even though host `rows[]` is still 1 before GPU draft);
            // leave before non-drafting / top-k / wide copy steps (`> 4` rows) so GDN state stays current.
            var max_row_w: u32 = 1;
            for (rows[0..g_len]) |rw| if (rw > max_row_w) {
                max_row_w = rw;
            };
            const eff_max_w: u32 = if (use_fused_1wait and batch_mode == .greedy) ask else max_row_w;
            var entered_gdn_rounds = false;
            if (has_gpu and batch_mode == .greedy and eff_max_w >= 2 and eff_max_w <= 4 and vtable_mod.supportsGdnRounds(self.model_handle)) {
                if (vtable_mod.enterGdnRounds(self.model_handle, g_gpu).isOk()) {
                    entered_gdn_rounds = true;
                } else {
                    if (!self.ensureLeftGdnRounds(g_gpu)) continue;
                }
            } else {
                if (!self.ensureLeftGdnRounds(g_gpu)) continue;
            }

            // 1. Submit group `gi` asynchronously to Metal BEFORE flushing prior tokens.
            var lease: vtable_mod.BatchDecodeLease = undefined;
            var fused_used = false;
            var saved_pgc: ?[]const PendingGroupCommitItem = null;
            const refused = lists.refused[0..g_len];
            const sub_v = if (use_fused_1wait and batch_mode == .greedy) blk_f1w: {
                const c_specs = lists.commits;
                var c_cnt: usize = 0;
                if (self.pending_group_commit) |pgc| {
                    saved_pgc = pgc;
                    self.pending_group_commit = null;
                    for (pgc) |*it| {
                        c_specs[c_cnt] = .{
                            .slot = it.gpu_slot,
                            .accepted = it.accepted,
                            .verified_tokens = it.verified_tokens[0..it.k_commit],
                            .accepted_path = it.accepted_path[0..it.k_commit],
                        };
                        c_cnt += 1;
                    }
                }
                self.beforeGroupCall(.commit_and_step, g_gpu);
                const fv = vtable_mod.submitCommitDraftAndVerifyGroupGreedy(
                    self.model_handle,
                    c_specs[0..c_cnt],
                    g_gpu,
                    g_tok,
                    ask,
                    refused,
                    &lease,
                );
                if (fv.isOk()) {
                    fused_used = true;
                    total = 0;
                    for (0..g_len) |bi| {
                        first[bi] = total;
                        rows[bi] = ask;
                        orig_w[bi] = ask;
                        total += ask;
                    }
                } else if (saved_pgc) |pgc| {
                    self.pending_group_commit = pgc;
                    self.flushPendingGroupCommit();
                }
                break :blk_f1w fv;
            } else blk_step: {
                self.beforeGroupCall(.step, g_gpu);
                break :blk_step switch (batch_mode) {
                    .greedy => vtable_mod.submitGroupGreedy(self.model_handle, g_gpu, row_toks[0..total], rows[0..g_len], refused, &lease),
                    .topk => |k_req| vtable_mod.submitBatchDecodeTopK(self.model_handle, g_gpu, g_tok, k_req, refused, &lease),
                    .full_logits => vtable_mod.submitBatchDecode(self.model_handle, g_gpu, g_tok, refused, &lease),
                };
            };
            if (!sub_v.isOk()) {
                cut_short = true;
                if (!self.endRefused(g_sidx, refused)) {
                    std.log.warn("qwen4: no step for {d} requests together ({s}), each steps alone", .{ g_len, sub_v.whySlice() });
                    self.stepEachAlone(g_sidx);
                }
                continue;
            }
            for (g_sidx) |sidx| self.lanes[sidx].in_flight_batch = true;

            // 2. Stream previous group/step's tokens while group `gi` runs on the GPU!
            //    This is the ONLY bare `flushPendingEmits()` call; `sweepFinishedLanes()` runs
            //    unconditionally right after `in_flight_batch` clears below.
            self.flushPendingEmits();

            // 3. Await group `gi` completion on GPU, clear `in_flight_batch`, then sweep.
            const tk_vals: []f32 = @ptrCast(lists.tk_vals);
            const tk_ids: []i32 = @ptrCast(lists.tk_ids);
            var outcome: vtable_mod.BatchDecodeOutcome = undefined;
            const fin_v = switch (batch_mode) {
                .greedy => vtable_mod.finishBatchDecodeGreedy(self.model_handle, lease, &outcome),
                .topk => |k_req| vtable_mod.finishBatchDecodeTopK(
                    self.model_handle,
                    lease,
                    tk_vals[0 .. g_len * @as(usize, k_req)],
                    tk_ids[0 .. g_len * @as(usize, k_req)],
                    &outcome,
                ),
                .full_logits => vtable_mod.finishBatchDecode(self.model_handle, lease, self.batch_logits_flat[0 .. g_len * vocab], &outcome),
            };
            for (g_sidx) |sidx| self.lanes[sidx].in_flight_batch = false;
            self.sweepFinishedLanes();

            if (!fin_v.isOk()) {
                // Fail-closed GPU CB error: end ALL remaining active requests in this group.
                for (g_sidx) |sidx| {
                    if (self.lanes[sidx].active) self.finishLane(sidx, .failed, fin_v, false, false);
                }
                continue;
            }
            if (fused_used) {
                if (saved_pgc) |pgc| self.commitDeferredSchedDecode(pgc);
                if (outcome.draft_aborted) {
                    // `#237 B1`: Round N-1 commits already finalized cleanly; retry Round N cleanly.
                    continue;
                }
                @memcpy(row_toks[0..total], outcome.draft_tokens[0..total]);
            }

            // 4. Process per-request results: isolate any non-finite row, stage healthy tokens
            //    for submit-before-stream overlap with the next group/step.
            const tm = vtable_mod.lastStepTimingMs(self.model_handle);
            const g_len_u32: u32 = @intCast(g_len);
            const hist_bucket = BatchSizes.of(g_len);
            _ = self.batched_decode_steps.fetchAdd(1, .monotonic);
            _ = self.decode_steps_by_batch[hist_bucket].fetchAdd(1, .monotonic);
            _ = self.max_observed_batch_size.fetchMax(g_len_u32, .monotonic);
            if (batch_mode == .full_logits) _ = self.batched_cpu_sample_steps.fetchAdd(1, .monotonic);

            var any_finish_staged = false;
            const checked = lists.checked;
            var n_checked: usize = 0;
            for (g_sidx, g_tok, 0..) |sidx, in_tok, bi| {
                const lane = &self.lanes[sidx];
                // Already torn down by `sweepFinishedLanes()` if sink stopped or client cancelled during CB.
                if (!lane.active) {
                    cut_short = true;
                    continue;
                }
                const req = lane.req;

                // Per-request non-finite isolation: end ONLY this request; healthy peers continue.
                if (!outcome.row_finite[bi]) {
                    cut_short = true;
                    self.finishLane(sidx, .failed, Verdict.named(.failed, "NonFiniteLogits"), false, false);
                    continue;
                }

                lane.stats.rounds += 1;
                lane.max_batch_seen = @max(lane.max_batch_seen, g_len_u32);
                lane.decode_steps_by_batch[hist_bucket] += 1;
                lane.batch_gpu_ms_sum[hist_bucket] += tm.gpu_ms;
                lane.batch_host_ms_sum[hist_bucket] += tm.host_ms;
                if (round != null) lane.group_rounds[ask] += 1;

                if (rows[bi] > 1) {
                    const used_copy_draft = lane.drafts_at == lane.kv_pos and lane.drafts_from_copy;
                    if (req.cancelled.load(.acquire)) {
                        cut_short = true;
                        self.finishLane(sidx, .cancelled, Verdict.ok, false, false);
                        continue;
                    }
                    const n_draft = group_drafts_mod.effectiveAcceptCap(orig_w[bi], rows[bi] - 1);
                    const left = req.max_tokens - lane.emitted;
                    var verdict: spec_decode.VerifiedRound = if (n_draft > 0)
                        spec_decode.verifyLinearGreedyUpTo(
                            in_tok,
                            row_toks[first[bi] + 1 ..][0..n_draft],
                            outcome.out_tokens[first[bi]..][0 .. 1 + n_draft],
                            req.end_tokens,
                            left,
                        ) catch |err| {
                            cut_short = true;
                            self.finishLane(sidx, .failed, Verdict.named(.failed, @errorName(err)), false, false);
                            continue;
                        }
                    else blk_zero_draft: {
                        // Right-padded 1-row lane (`orig_w == 1`): never inspect dummy pad tokens;
                        // apply tool gate directly so both `waitingForThinkEnd` and `isForcing` match plain decode.
                        const tok0 = lane.tg_state.apply(outcome.out_tokens[first[bi]]);
                        const is_eos = self.shouldStopBeforeEmit(req, tok0);
                        break :blk_zero_draft spec_decode.VerifiedRound.initZeroDraft(in_tok, tok0, is_eos);
                    };
                    // The end token is not for the client.
                    const before_gate = @min(verdict.emitted_len - @intFromBool(verdict.stopped_on_eos), left);
                    const cut = if (n_draft > 0) lane.tg_state.applyToSpeculativeVerdict(&verdict, before_gate) == .truncated else false;
                    const emit_cnt: u32 = @intCast(@min(verdict.emitted_len - @intFromBool(verdict.stopped_on_eos), left));
                    const finish: ?Reason = if (verdict.stopped_on_eos)
                        .stop
                    else if (lane.emitted + emit_cnt >= req.max_tokens or lane.kv_pos + verdict.k_commit >= ctx_win)
                        .length
                    else
                        null;
                    lane.batched_decode_tokens += verdict.k_commit;
                    lane.draft_steps += 1;
                    if (used_copy_draft and n_draft > 0) lane.group_copy_rounds += 1;
                    lane.stats.drafted += if (cut) verdict.accepted else n_draft;
                    lane.stats.accepted += verdict.accepted;
                    lane.stats.spec_mode = encodeStrTrunc(MAX_SPEC_MODE_BYTES, "dflash2");
                    round_tokens += emit_cnt;
                    if (finish != null) any_finish_staged = true;
                    checked[n_checked] = .{ .sidx = sidx, .verdict = verdict, .emit_cnt = emit_cnt, .finish = finish };
                    n_checked += 1;
                    continue;
                }

                lane.kv_pos += 1;
                self.recordLaneCopyTokens(lane, &.{in_tok}, lane.kv_pos);
                lane.plain_decode_tokens += 1;
                lane.batched_decode_tokens += 1;
                round_tokens += 1;
                var top_buf: [MAX_TOP_LOGPROBS]Bias = undefined;
                var has_lp = false;
                var lp_val: Logprob = undefined;
                const new_tok: u32 = switch (batch_mode) {
                    .greedy => lane.tg_state.apply(outcome.out_tokens[first[bi]]),
                    .topk => |k_req| blk_tk_samp: {
                        const k_us: usize = @intCast(k_req);
                        const base = bi * k_us;
                        break :blk_tk_samp lane.tg_state.apply(sampleNextTokenTopKWithUniform(
                            self.allocator,
                            &self.sampler_scratch,
                            tk_vals[base .. base + k_us],
                            tk_ids[base .. base + k_us],
                            req.sampling,
                            .{ .model = self.model_suppress_mask },
                            targetDrawUniform(lane.req_seed, lane.emitted),
                        ));
                    },
                    .full_logits => blk_samp: {
                        lane.cpu_sample_steps += 1;
                        const row: []const f32 = self.batch_logits_flat[bi * vocab .. (bi + 1) * vocab];
                        const sampled = lane.tg_state.apply(self.sampleNextTokenAtPos(row, req.sampling, lane.req_seed, lane.emitted));
                        if (req.logprobs > 0) {
                            const top_k = @min(@as(usize, req.logprobs), MAX_TOP_LOGPROBS);
                            lp_val = computeLogprobFromRow(row, sampled, top_buf[0..top_k]);
                            has_lp = true;
                        }
                        break :blk_samp sampled;
                    },
                };
                lane.next_tok = new_tok;

                var finish_reason: ?Reason = null;
                var emit_tok = false;
                if (req.cancelled.load(.acquire)) {
                    finish_reason = .cancelled;
                } else if (self.shouldStopBeforeEmit(req, new_tok)) {
                    finish_reason = .stop;
                } else {
                    emit_tok = true;
                    lane.emitted += 1;
                    if (lane.emitted >= req.max_tokens or lane.kv_pos >= ctx_win) {
                        finish_reason = .length;
                    }
                }

                const committed = [_]i32{@intCast(in_tok)};
                const is_done = finish_reason != null;
                _ = sched.commitDecode(lane.slot_handle, &committed, is_done, 0) catch |err| {
                    self.finishLane(sidx, .failed, verdictFromSchedError(err), false, false);
                    continue;
                };

                if (is_done) any_finish_staged = true;
                self.pending_emits[self.pending_emit_count] = .{
                    .lane_idx = sidx,
                    .req = req,
                    .toks = .{new_tok} ++ @as([spec_decode.MAX_VERIFY_TOKENS - 1]u32, @splat(0)),
                    .n_toks = @intFromBool(emit_tok),
                    .has_lp = has_lp,
                    .lp = lp_val,
                    .finish_reason = finish_reason,
                    .finish_verdict = Verdict.ok,
                    .keep_turn = if (finish_reason) |rsn| (rsn == .stop or rsn == .length) else false,
                    .already_ended_in_sched = is_done,
                };
                self.pending_emit_count += 1;
            }
            round_ns += nowNs() -| t_group0;

            // 5. The planner gets the time and tokens of this round before it chooses the next one: it tries a number
            //    of rows until it has a result. So the commits below count for the next round, with the drafts for it.
            if (any_finish_staged) cut_short = true;
            var next: ?DraftRound = null;
            if (round) |r| if (gi + 1 == g_cnt) {
                self.group_drafts.record(.{
                    .requests = r.requests,
                    .asked = ask,
                    .ms = @as(f32, @floatFromInt(round_ns)) / 1.0e6,
                    .tokens = round_tokens,
                    .cut_short = cut_short,
                });
                // Without one of its requests, the group chooses again before its next step.
                if (self.activeOf(slot_indices[0..batch_n]) == r.requests and !any_finish_staged) {
                    next = .{ .requests = r.requests, .rows = self.group_drafts.rows(r.requests) };
                }
            };
            const t_commit0 = nowNs();
            const drafts_next = if (next) |nx| nx.rows > 1 else false;
            const next_w: u32 = if (next) |nx| nx.rows else 1;
            // Record committed tokens into each checked lane's copy index up front (idempotent via
            // `copy_lookup_kv`) so both 1-wait deferral and `commitAndDraftGroupGreedy` can skip GPU
            // drafting whenever a lane has a `STRONG_SUFFIX` copy match for Round N+1.
            const next_copy_filled = lists.next_copy_filled;
            @memset(next_copy_filled, false);
            var any_next_copy = false;
            if (drafts_next and self.test_drafts_hook == null) {
                const max_copy_w = group_drafts_mod.PluginGroupDepths.groupMaxCopyW(next_w);
                const next_max_copy_d: u32 = max_copy_w -| 1;
                const base_rows: u32 = @as(u32, @intCast(n_checked)) * next_w;
                var slack_rows: u32 = self.draftGroupMaxRows() -| base_rows;
                for (checked[0..n_checked], 0..) |*c, ci| {
                    const lane = &self.lanes[c.sidx];
                    if (c.finish != null or !lane.active) continue;
                    self.ensureLaneCopyLookup(lane);
                    const committed = c.verdict.committed_tokens[0..c.verdict.k_commit];
                    const next_kv = lane.kv_pos + c.verdict.k_commit;
                    self.recordLaneCopyTokens(lane, committed, next_kv);
                    const next_em = lane.emitted + c.emit_cnt;
                    const room = if (lane.tg_state.isForcing()) 0 else nextSpecDraftLimit(next_em, lane.req.max_tokens, next_kv, ctx_win, self.maxDraftAt(next_kv));
                    const lane_max_d: u32 = @min(next_max_copy_d, (next_w -| 1) + slack_rows);
                    const produced = self.tryFillCopyDraftForLane(lane, c.verdict.bonus_token, next_kv, room, lane_max_d);
                    if (produced > 0) {
                        if (1 + produced > next_w) slack_rows -|= (1 + produced) - next_w;
                        next_copy_filled[ci] = true;
                        any_next_copy = true;
                    }
                }
            }
            // Defer Round N's GPU commit into Round N+1's single Commit+Draft+Verify CB whenever
            // Round N stayed inside the `<= 4`-row GDN-rounds regime (`eff_max_w in 2..4`, including
            // immediate 1-wait re-entry after a `<= 4`-row copy round or boundary crossing) and no
            // lane has a copy match for Round N+1. Wide copy rounds (`eff_max_w > 4`) commit here
            // first so `enterGdnRounds` copies post-commit conv state cleanly on Round N+1.
            const gdn_defer_ok = entered_gdn_rounds or !vtable_mod.supportsGdnRounds(self.model_handle);
            var can_defer_commit = (fused_used or (has_gpu and batch_mode == .greedy and eff_max_w >= 2 and eff_max_w <= 4 and vtable_mod.supportsFusedGroupDraftVerify(self.model_handle))) and
                g_cnt == 1 and self.test_drafts_hook == null and gdn_defer_ok and
                drafts_next and !any_next_copy and !any_finish_staged and !cut_short and
                n_checked == g_len and g_len >= 2 and next_w <= GROUP_ROWS and
                self.fitsInGroupStep(g_len, next_w);
            if (can_defer_commit) {
                for (checked[0..n_checked]) |*c| {
                    const lane = &self.lanes[c.sidx];
                    if (c.finish != null or !lane.active) {
                        can_defer_commit = false;
                        break;
                    }
                    const next_kv = lane.kv_pos + c.verdict.k_commit;
                    const next_em = lane.emitted + c.emit_cnt;
                    const room = if (lane.tg_state.isForcing()) 0 else nextSpecDraftLimit(next_em, lane.req.max_tokens, next_kv, ctx_win, self.maxDraftAt(next_kv));
                    if (room < next_w - 1 or next_kv + next_w > ctx_win) {
                        can_defer_commit = false;
                        break;
                    }
                }
            }
            if (can_defer_commit) {
                const pgc = self.group_commits[0..n_checked];
                for (checked[0..n_checked], pgc) |*c, *it| {
                    const lane = &self.lanes[c.sidx];
                    const committed = c.verdict.committed_tokens[0..c.verdict.k_commit];
                    lane.kv_pos += c.verdict.k_commit;
                    lane.emitted += c.emit_cnt;
                    lane.next_tok = c.verdict.bonus_token;
                    lane.draft_count = 0;
                    lane.drafts_from_copy = false;
                    self.recordLaneCopyTokens(lane, committed, lane.kv_pos);
                    var pe: PendingEmit = .{
                        .lane_idx = c.sidx,
                        .req = lane.req,
                        .n_toks = c.emit_cnt,
                        .finish_reason = null,
                        .keep_turn = false,
                        .already_ended_in_sched = false,
                    };
                    @memcpy(pe.toks[0..c.emit_cnt], c.verdict.emitted[0..c.emit_cnt]);
                    self.pending_emits[self.pending_emit_count] = pe;
                    self.pending_emit_count += 1;

                    it.* = .{
                        .sidx = c.sidx,
                        .gpu_slot = lane.gpu_slot,
                        .accepted = c.verdict.accepted,
                        .k_commit = c.verdict.k_commit,
                    };
                    @memcpy(it.verified_tokens[0..c.verdict.k_commit], committed);
                    @memcpy(it.accepted_path[0..c.verdict.k_commit], c.verdict.acceptedPathSlice());
                }
                self.pending_group_commit = pgc;
                if (next) |*nx| nx.lead_ns = nowNs() -| t_commit0;
                self.next_round = next;
                continue;
            }
            // Every request commits before the next group step: batch all checked slots + next-round
            // drafts (for non-copy lanes only) into ONE CB (`commitAndDraftGroupGreedy`) when `n_checked >= 2` on Metal.
            var did_batch_commit = false;
            if (n_checked >= 2 and has_gpu and self.test_drafts_hook == null) {
                const c_specs = lists.commits;
                const d_sidx = next_drafts.sidx;
                const d_slots = next_drafts.slots;
                const d_anchors = next_drafts.anchors;
                var d_cnt: usize = 0;
                for (checked[0..n_checked], 0..) |*c, ci| {
                    const lane = &self.lanes[c.sidx];
                    c_specs[ci] = .{
                        .slot = lane.gpu_slot,
                        .accepted = c.verdict.accepted,
                        .verified_tokens = c.verdict.committed_tokens[0..c.verdict.k_commit],
                        .accepted_path = c.verdict.acceptedPathSlice(),
                    };
                    lists.commit_lanes[ci] = c.sidx;
                    if (drafts_next and c.finish == null and !next_copy_filled[ci]) {
                        const next_kv = lane.kv_pos + c.verdict.k_commit;
                        const next_em = lane.emitted + c.emit_cnt;
                        const room = if (lane.tg_state.isForcing()) 0 else nextSpecDraftLimit(next_em, lane.req.max_tokens, next_kv, ctx_win, self.maxDraftAt(next_kv));
                        if (room > 0 and self.fitsInGroupStep(d_cnt + 1, next_w)) {
                            d_sidx[d_cnt] = c.sidx;
                            d_slots[d_cnt] = lane.gpu_slot;
                            d_anchors[d_cnt] = c.verdict.bonus_token;
                            d_cnt += 1;
                        }
                    }
                }
                const run_batch_draft = drafts_next and d_cnt >= 2 and next_w >= 2;
                const out_drafts = next_drafts.drafts;
                const out_lens = next_drafts.lens;
                @memset(out_lens, 0);
                self.beforeGroupCall(.commit, g_gpu);
                const cv = vtable_mod.commitAndDraftGroupGreedy(
                    self.model_handle,
                    c_specs[0..n_checked],
                    if (run_batch_draft) d_slots[0..d_cnt] else &.{},
                    if (run_batch_draft) d_anchors[0..d_cnt] else &.{},
                    if (run_batch_draft) next_w else 1,
                    out_drafts[0..d_cnt],
                    out_lens[0..d_cnt],
                    lists.refused[0..n_checked],
                );
                if (!cv.isOk()) {
                    _ = self.endRefused(lists.commit_lanes[0..n_checked], lists.refused[0..n_checked]);
                } else {
                    did_batch_commit = true;
                    for (checked[0..n_checked]) |*c| {
                        const lane = &self.lanes[c.sidx];
                        const committed = c.verdict.committed_tokens[0..c.verdict.k_commit];
                        lane.kv_pos += c.verdict.k_commit;
                        lane.emitted += c.emit_cnt;
                        lane.next_tok = c.verdict.bonus_token;
                        self.recordLaneCopyTokens(lane, committed, lane.kv_pos);
                        var tokens_i32: [spec_decode.MAX_VERIFY_TOKENS]i32 = undefined;
                        for (committed, tokens_i32[0..committed.len]) |t, *o| o.* = @intCast(t);
                        _ = sched.commitDecode(lane.slot_handle, tokens_i32[0..committed.len], c.finish != null, 0) catch |err| {
                            self.finishLane(c.sidx, .failed, verdictFromSchedError(err), false, false);
                            continue;
                        };
                        var pe: PendingEmit = .{
                            .lane_idx = c.sidx,
                            .req = lane.req,
                            .n_toks = c.emit_cnt,
                            .finish_reason = c.finish,
                            .keep_turn = c.finish != null,
                            .already_ended_in_sched = c.finish != null,
                        };
                        @memcpy(pe.toks[0..c.emit_cnt], c.verdict.emitted[0..c.emit_cnt]);
                        self.pending_emits[self.pending_emit_count] = pe;
                        self.pending_emit_count += 1;
                    }
                    if (run_batch_draft) {
                        for (0..d_cnt) |di| {
                            const lane = &self.lanes[d_sidx[di]];
                            if (!lane.active) continue;
                            const room = self.draftRoom(lane);
                            const take = @min(@min(out_lens[di], room), @as(u32, @intCast(lane.drafts.len)));
                            var produced: u32 = 0;
                            for (0..take) |tj| {
                                const tok = out_drafts[di][tj];
                                lane.drafts[produced] = tok;
                                produced += 1;
                                if (self.shouldStopBeforeEmit(lane.req, tok)) break;
                            }
                            lane.draft_count = produced;
                            lane.drafts_at = lane.kv_pos;
                            lane.drafts_from_copy = false;
                        }
                    }
                }
            }
            if (!did_batch_commit) {
                for (checked[0..n_checked], 0..) |*c, ci| if (self.lanes[c.sidx].active) self.commitDrafts(c.sidx, &c.verdict, c.emit_cnt, c.finish, drafts_next and !next_copy_filled[ci]);
            }
            if (drafts_next) {
                _ = self.tryFillCopyDraftsForGroup(slot_indices[0..batch_n], next_w);
                self.draftForGroup(slot_indices[0..batch_n], next_w);
            }
            if (next) |*nx| nx.lead_ns = nowNs() -| t_commit0;
            if (round != null and gi + 1 < g_cnt) round_ns += nowNs() -| t_commit0;
            self.next_round = next;
            // If the last group staged a finish whose slot is already ended in `Scheduler`,
            // flush & sweep now so no stale active lane crosses into the next `planNextStep()`.
            if (gi + 1 == g_cnt and any_finish_staged) {
                self.flushAndSweep();
            }
        }
    }

    /// Executes one scheduler step. Returns `true` if work was performed (or replan is needed),
    /// `false` if the scheduler is completely idle.
    pub fn stepOnce(self: *Qwen4EngineRuntime) bool {
        if (self.scheduler == null) {
            self.drain_scratch.clearRetainingCapacity();
            {
                self.mu.lockUncancelable(io);
                defer self.mu.unlock(io);
                if (!self.closing) return false;
                if (self.inbox_submit.items.len > 0) {
                    self.drain_scratch.ensureTotalCapacity(self.allocator, self.inbox_submit.items.len) catch {};
                    const take = @min(self.inbox_submit.items.len, self.drain_scratch.capacity);
                    if (take > 0) {
                        self.drain_scratch.appendSliceAssumeCapacity(self.inbox_submit.items[0..take]);
                        const rem = self.inbox_submit.items.len - take;
                        if (rem > 0) {
                            std.mem.copyForwards(*QueuedReq, self.inbox_submit.items[0..rem], self.inbox_submit.items[take..]);
                        }
                        self.inbox_submit.items.len = rem;
                    }
                }
            }
            for (self.drain_scratch.items) |req| {
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .cancelled, &zero_stats, Verdict.ok);
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
            }
            return self.drain_scratch.items.len > 0;
        }
        if (self.scheduler_faulted) {
            self.flushAndSweep();
            self.failAllActiveAndPending(Verdict.refuse(.failed, "qwen4 scheduler faulted"));
            return false;
        }
        self.drainInbox();
        self.sweepFinishedLanes();
        self.step_demand = self.concurrentDemand();
        defer self.step_demand = std.math.maxInt(u32);
        self.ensureConcurrencyState();

        const sched = &self.scheduler.?;
        // Single-thread step-boundary pool block publication + non-stalling off-step build trigger.
        // S1: skip completely when no extra pool blocks exist (`max_concurrent == 1` / Block 0 only).
        if (self.has_pool_blocks) {
            if (vtable_mod.pollPoolBlockReady(self.model_handle)) |new_ready| {
                self.setSchedulerReadyPlaces(new_ready, "stepOnce.publish");
                if (self.scheduler_faulted) {
                    self.flushAndSweep();
                    self.failAllActiveAndPending(Verdict.refuse(.failed, "qwen4 scheduler setReadyPlaces failed"));
                    return false;
                }
            }
            _ = vtable_mod.requestPoolBlockIfNeeded(
                self.model_handle,
                sched.pendingCount(),
                wakeWorkerFromPool,
                @ptrCast(self),
            );
        }

        const plan = sched.planNextStep() catch |err| {
            self.flushAndSweep();
            // Fail closed on unexpected Scheduler OOM/error: finish BOTH active and pending clients
            // so workerMain never spins and no client hangs waiting for `.finished`.
            self.failAllActiveAndPending(verdictFromSchedError(err));
            return false;
        };

        if (plan.stepKind() == .idle) {
            self.flushPendingGroupCommit();
            self.flushAndSweep();
            self.syncStatusCounts();
            return false;
        }

        // Attach EVERY newly admitted slot in `sched.slot_pool.activeSlots()` (not just
        // `plan.slice()`) so admitted-but-unplanned slots are tracked by `lanes`, `status()`,
        // and solo/concurrent transition guards.
        var need_replan = false;
        const active_slice = sched.slot_pool.activeSlots();
        const n_admitted = @min(active_slice.len, self.admitted_buf.len);
        @memcpy(self.admitted_buf[0..n_admitted], active_slice[0..n_admitted]);
        for (self.admitted_buf[0..n_admitted]) |sh| {
            const sl = sched.slot_pool.getConst(sh) catch continue;
            const seq = sl.seq;
            if (seq.slot < self.lanes.len and !self.lanes[seq.slot].active) {
                if (self.pending_reqs.fetchRemove(sl.request_id)) |kv| {
                    self.flushPendingGroupCommit();
                    self.flushAndSweep();
                    if (self.attachLane(sh, seq, kv.value)) {
                        need_replan = true;
                    }
                }
            }
        }
        if (need_replan) return true;

        // Re-check concurrency transition if admission just brought active count >= 2.
        self.ensureConcurrencyState();

        switch (plan.stepKind()) {
            .idle => {
                self.flushPendingGroupCommit();
                self.flushAndSweep();
                return false;
            },
            .prefill_chunk => {
                // T1: flush pending emits BEFORE starting `t_step0` so HTTP streaming time never
                // pollutes `quickbatch`'s prompt-piece rate estimator.
                self.flushPendingGroupCommit();
                self.flushAndSweep();
                const t_step0 = nowNs();
                var committed_tokens: u32 = 0;
                for (plan.slice()) |item| {
                    committed_tokens +|= self.stepPrefillItem(item);
                }
                recordPromptStep(sched, vtable_mod.prefillInterleave(self.model_handle), &plan, committed_tokens, nowNs() -| t_step0);
            },
            .decode_batch => {
                if (comptime @import("builtin").is_test) if (test_before_mode_check) |h| h.run(h.ctx);
                const is_solo_decode = (plan.item_count == 1 and self.concurrentDemand() <= 1);
                if (is_solo_decode) {
                    self.flushPendingGroupCommit();
                    self.flushAndSweep();
                    const t_step0 = nowNs();
                    const seq = sched.slot_pool.seqHandle(plan.items[0].slot_handle) catch {
                        self.syncStatusCounts();
                        return true;
                    };
                    if (seq.slot < self.lanes.len and self.lanes[seq.slot].active) {
                        self.stepSoloDecodeLane(seq.slot);
                        sched.recordStepDuration(.decode_batch, plan.total_tokens, nowNs() -| t_step0);
                    }
                } else {
                    const t_step0 = nowNs();
                    self.stepBatchedDecodePlan(&plan);
                    sched.recordStepDuration(.decode_batch, plan.total_tokens, nowNs() -| t_step0);
                }
            },
        }
        self.syncStatusCounts();
        return true;
    }

    /// Host-test helper: submits `req` directly through `quickbatch.Scheduler` and drives `stepOnce`
    /// to completion on the calling thread (no worker thread required).
    fn runSingleReqForTest(self: *Qwen4EngineRuntime, req: *QueuedReq) !void {
        if (self.scheduler == null) try self.initScheduler();
        req.owns_allocations = false;
        if (req.prompt_i32.len == 0 and req.prompt.len > 0) {
            const p_i32 = try self.allocator.alloc(i32, req.prompt.len);
            for (req.prompt, 0..) |t, i| p_i32[i] = @intCast(t);
            req.prompt_i32 = p_i32;
        }
        defer if (req.prompt_i32.len > 0) {
            self.allocator.free(req.prompt_i32);
            req.prompt_i32 = &.{};
        };
        const sid = self.next_sched_id;
        req.sched_id = sid;
        self.next_sched_id = sid +% 1;
        if (self.next_sched_id == 0) self.next_sched_id = 1;
        try self.live_reqs.append(self.allocator, req);
        try self.inbox_submit.append(self.allocator, req);
        while (self.stepOnce()) {}
    }

    fn workerEntry(self: *Qwen4EngineRuntime) void {
        self.workerMain();
        EngineHandles.workerEnded(self);
    }

    const ActiveCudaReq = struct {
        req: *QueuedReq,
        seq: u64,
        slot: u32,
        kv_pos: u32,
        emitted: u32,
        pending_tok: u32,
        seed: u64,
        decode_t0_ns: u64,
        stats: Stats,
        tool_gate: ToolGateState,
        rng: std.Random.DefaultPrng,
        finish_reason: Reason = .length,
        verdict: Verdict = Verdict.ok,
        done: bool = false,
    };

    /// Ends the life of a request that `runCudaBatchedWorker` admitted, after its finish event.
    fn retireCudaReq(self: *Qwen4EngineRuntime, req: *QueuedReq) void {
        self.mu.lockUncancelable(io);
        self.removeLiveReqLocked(req);
        self.running_cnt -= 1;
        self.mu.unlock(io);
        self.freeReq(req);
    }

    fn ensureLogitsBatchBuf(allocator: std.mem.Allocator, buf: *[]f32, need_floats: usize) bool {
        if (buf.*.len >= need_floats) return true;
        const grown = allocator.realloc(buf.*, need_floats) catch return false;
        buf.* = grown;
        return true;
    }

    fn runCudaBatchedWorker(self: *Qwen4EngineRuntime) void {
        const max_conc: usize = @min(@as(usize, self.model_info.max_concurrent), routes_mod.cuda.MAX_CONCURRENT_SLOTS);
        const chunk_sz: usize = @max(@as(usize, self.model_info.prefill_chunk_size), 1);
        const ctx_win: u32 = self.model_info.context_window;
        const vocab_u: usize = @as(usize, self.model_info.vocab_size);

        var active: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]ActiveCudaReq = undefined;
        var active_len: usize = 0;

        // Lazily allocated full-logits staging only if a batched request asks for temperature > 0 or logprobs.
        var logits_batch_buf: []f32 = &.{};
        defer if (logits_batch_buf.len > 0) self.allocator.free(logits_batch_buf);

        while (true) {
            // 1. Admit waiting requests whenever free slots exist; also serve trunk-worker control
            // jobs (`trim_pending`, `test_idle_hook`, `closing`) so callers never hang while idle.
            var admitted: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]*QueuedReq = undefined;
            var n_admit: usize = 0;
            {
                self.mu.lockUncancelable(io);
                while (active_len == 0 and
                    self.inbox_submit.items.len == 0 and
                    !self.trim_pending and
                    self.test_idle_hook == null and
                    !self.closing)
                {
                    if (self.test_idle_waiters > 0 and self.live_reqs.items.len == 0) {
                        self.wakeWorkerLocked();
                    }
                    self.cond.waitUncancelable(io, &self.mu);
                }
                if (self.trim_pending) {
                    const can_trim = active_len == 0 and self.live_reqs.items.len == 0;
                    self.mu.unlock(io);
                    const freed: u64 = if (can_trim) vtable_mod.trimLastTurn(self.model_handle) else 0;
                    self.mu.lockUncancelable(io);
                    self.trim_pending = false;
                    self.trim_freed_bytes = freed;
                    self.trim_done = true;
                    self.wakeWorkerLocked();
                    self.mu.unlock(io);
                    continue;
                }
                if (self.test_idle_hook) |idle_hook| {
                    const idle_ctx = self.test_idle_hook_ctx.?;
                    self.test_idle_hook = null;
                    self.test_idle_hook_ctx = null;
                    const is_idle = active_len == 0 and self.inbox_submit.items.len == 0 and self.live_reqs.items.len == 0;
                    if (is_idle and !self.closing) {
                        self.mu.unlock(io);
                        idle_hook(idle_ctx, self.model_handle);
                        self.mu.lockUncancelable(io);
                        self.test_idle_hook_ran = true;
                    } else {
                        self.test_idle_hook_ran = false;
                    }
                    self.test_idle_hook_done = true;
                    self.wakeWorkerLocked();
                    self.mu.unlock(io);
                    continue;
                }
                if (active_len == 0 and self.inbox_submit.items.len == 0 and self.closing) {
                    self.mu.unlock(io);
                    return;
                }
                while (active_len + n_admit < max_conc and self.inbox_submit.items.len > 0) {
                    admitted[n_admit] = self.inbox_submit.orderedRemove(0);
                    self.running_cnt += 1;
                    n_admit += 1;
                }
                self.mu.unlock(io);
            }

            // 2. Prefill each newly admitted request into its own isolated CUDA slot.
            for (admitted[0..n_admit]) |req| {
                var stats: Stats = .{};
                if (req.cancelled.load(.acquire)) {
                    emitFinished(req.sink, req.id, .cancelled, &stats, Verdict.ok);
                    self.retireCudaReq(req);
                    continue;
                }
                if (req.prompt_logprobs) {
                    emitFinished(req.sink, req.id, .failed, &stats, Verdict.refuse(.unsupported, "qwen4 cuda batched worker does not support prompt_logprobs"));
                    self.retireCudaReq(req);
                    continue;
                }

                var seq: u64 = 0;
                var cached: u32 = 0;
                var eff_cache = req.cache;
                const alloc_v = vtable_mod.vtable.alloc_slot.?(
                    self.model_handle,
                    req.id,
                    Span(u32).of(req.prompt),
                    &eff_cache,
                    &seq,
                    &cached,
                );
                if (!alloc_v.isOk()) {
                    emitFinished(req.sink, req.id, .failed, &stats, alloc_v);
                    self.retireCudaReq(req);
                    continue;
                }
                const slot: u32 = @intCast(seq);

                const t_pf0 = nowNs();
                const req_seed: u64 = if (req.sampling.seeded) req.sampling.seed else (req.id ^ t_pf0);
                const use_cuda_fast_pf = canUseCudaGpuSampler(req.sampling, req.logprobs);
                var pos: usize = 0;
                var last_logits: ?[]const f32 = null;
                var pf_cuda_tok: u32 = 0;
                var pf_failed: ?Verdict = null;
                var pf_cancelled = false;
                while (pos < req.prompt.len) {
                    if (req.cancelled.load(.acquire)) {
                        pf_cancelled = true;
                        break;
                    }
                    const end = @min(pos + chunk_sz, req.prompt.len);
                    const is_last = (end == req.prompt.len);
                    var row_opt: ?[]const f32 = null;
                    const pf_v = if (use_cuda_fast_pf)
                        vtable_mod.prefillSliceAtCudaFast(
                            self.model_handle,
                            slot,
                            req.prompt[pos..end],
                            @intCast(pos),
                            is_last,
                            if (is_last and !isGreedySampling(req.sampling)) makeCudaSamplerSpec(req.sampling, req_seed) else null,
                            &pf_cuda_tok,
                        )
                    else
                        vtable_mod.prefillSliceAt(
                            self.model_handle,
                            slot,
                            req.prompt[pos..end],
                            @intCast(pos),
                            is_last,
                            null,
                            &row_opt,
                        );
                    if (!pf_v.isOk()) {
                        pf_failed = pf_v;
                        break;
                    }
                    if (is_last) last_logits = row_opt;
                    pos = end;
                }
                const t_pf1 = nowNs();
                stats.prefill_ns = t_pf1 -| t_pf0;
                if (stats.prefill_ns > 0) {
                    const ptps = @as(f64, @floatFromInt(req.prompt.len)) * 1e9 / @as(f64, @floatFromInt(stats.prefill_ns));
                    self.mu.lockUncancelable(io);
                    self.prefill_tps = ptps;
                    self.mu.unlock(io);
                }

                if (pf_cancelled or pf_failed != null) {
                    vtable_mod.vtable.free_slot.?(self.model_handle, seq, 0, eff_cache.key);
                    emitFinished(req.sink, req.id, if (pf_cancelled) .cancelled else .failed, &stats, pf_failed orelse Verdict.ok);
                    self.retireCudaReq(req);
                    continue;
                }

                var rng = std.Random.DefaultPrng.init(req_seed);
                var tg_state = ToolGateState.init(req.tool_gate_opener, req.tool_gate_think_end);
                const tok0 = tg_state.apply(if (use_cuda_fast_pf) pf_cuda_tok else self.sampleNextToken(last_logits, req.sampling, &rng));

                if (req.max_tokens == 0 or self.shouldStopBeforeEmit(req, tok0)) {
                    const reason: Reason = if (req.max_tokens == 0) .length else .stop;
                    vtable_mod.vtable.free_slot.?(self.model_handle, seq, 0, eff_cache.key);
                    emitFinished(req.sink, req.id, reason, &stats, Verdict.ok);
                    self.retireCudaReq(req);
                    continue;
                }

                var top_buf: [MAX_TOP_LOGPROBS]Bias = undefined;
                var lp_arr: [1]Logprob = undefined;
                var lps_slice: []const Logprob = &.{};
                if (req.logprobs > 0) {
                    if (last_logits) |raw| {
                        const k_top = @min(@as(usize, req.logprobs), MAX_TOP_LOGPROBS);
                        lp_arr[0] = computeLogprob(raw, tok0, top_buf[0..k_top]);
                        lps_slice = lp_arr[0..1];
                    }
                }
                const emit_act = emitTokens(req.sink, req.id, &.{tok0}, lps_slice);
                const kv_pos0: u32 = @intCast(req.prompt.len);
                if (emit_act == .stop or 1 >= req.max_tokens or kv_pos0 >= ctx_win) {
                    const reason: Reason = if (emit_act == .stop) .cancelled else .length;
                    vtable_mod.vtable.free_slot.?(self.model_handle, seq, 0, eff_cache.key);
                    emitFinished(req.sink, req.id, reason, &stats, Verdict.ok);
                    self.retireCudaReq(req);
                    continue;
                }

                active[active_len] = .{
                    .req = req,
                    .seq = seq,
                    .slot = slot,
                    .kv_pos = kv_pos0,
                    .emitted = 1,
                    .pending_tok = tok0,
                    .seed = req_seed,
                    .decode_t0_ns = nowNs(),
                    .stats = stats,
                    .tool_gate = tg_state,
                    .rng = rng,
                };
                active_len += 1;
            }

            if (active_len == 0) continue;

            // 3. Step active requests (labeled so OOM or step errors always fall through to Step 4 retire).
            step_active: {
                //    - Solo B=1 on slot 0 with synced MTP -> full CUDA Graph + MTP speculative round
                //      (automatically re-enabled when concurrent load drains back to B=1).
                //    - Multi-slot B=1..16 (including lone survivors on slot != 0 and mixed cap-0 / no_drafts /
                //      tool-forcing peers) -> batched MTP verify round when any eligible slot wants drafts
                //      (with cap-0 slots riding along via `catchupSlot` so MTP stays synced).
                //    - Note: if a concurrent peer requires full host logits (`logprobs > 0` or unsupported GPU
                //      sampling), the batch runs through `cDecodeStep` which clears `mtp_synced` on the active
                //      slots in that step (outputs stay exact; newly admitted requests after it finishes draft
                //      normally). Otherwise single-token segmented batch graphs run when no slot wants drafts.
                const solo_spec_ok = blk_spec: {
                    if (active_len != 1) break :blk_spec false;
                    const a = &active[0];
                    if (a.slot != 0) break :blk_spec false;
                    if (!vtable_mod.canRunCudaSpeculativeSlot(self.model_handle, a.slot)) break :blk_spec false;
                    if (a.req.no_drafts or !canUseCudaGpuSampler(a.req.sampling, a.req.logprobs)) break :blk_spec false;
                    if (a.tool_gate.isForcing()) break :blk_spec false;
                    const d_lim = nextSpecDraftLimit(a.emitted, a.req.max_tokens, a.kv_pos, ctx_win, self.internal_max_draft_tokens);
                    break :blk_spec d_lim > 0;
                };

                if (solo_spec_ok) {
                    const a = &active[0];
                    if (a.req.cancelled.load(.acquire)) {
                        a.finish_reason = .cancelled;
                        a.done = true;
                    } else {
                        const d_lim = nextSpecDraftLimit(a.emitted, a.req.max_tokens, a.kv_pos, ctx_win, self.internal_max_draft_tokens);
                        var draft_buf: [spec_decode.MAX_DRAFT_TOKENS]u32 = undefined;
                        var verify_buf: [spec_decode.MAX_DRAFT_TOKENS + 1]u32 = undefined;
                        var n_draft: u32 = 0;
                        const solo_sp_opt: ?vtable_mod.CudaSamplerSpec = if (isGreedySampling(a.req.sampling))
                            null
                        else
                            makeCudaSamplerSpec(a.req.sampling, a.seed);
                        const rv = vtable_mod.runCudaSpeculativeRound(
                            self.model_handle,
                            a.slot,
                            a.pending_tok,
                            d_lim,
                            solo_sp_opt,
                            draft_buf[0..d_lim],
                            verify_buf[0 .. d_lim + 1],
                            &n_draft,
                        );
                        if (!rv.isOk()) {
                            a.finish_reason = .failed;
                            a.verdict = rv;
                            a.done = true;
                        } else if (n_draft == 0) {
                            // Fallback single token step
                            var out_one: [1]u32 = undefined;
                            const dv = if (solo_sp_opt) |sp|
                                vtable_mod.decodeStepBatchSampledCuda(self.model_handle, &.{a.slot}, &.{a.pending_tok}, &.{sp}, &out_one)
                            else
                                vtable_mod.decodeStepBatchTop1Cuda(self.model_handle, &.{a.slot}, &.{a.pending_tok}, &out_one);
                            if (!dv.isOk()) {
                                a.finish_reason = .failed;
                                a.verdict = dv;
                                a.done = true;
                            } else {
                                a.kv_pos += 1;
                                a.stats.rounds += 1;
                                const tok = a.tool_gate.apply(out_one[0]);
                                if (self.shouldStopBeforeEmit(a.req, tok)) {
                                    a.finish_reason = .stop;
                                    a.done = true;
                                } else {
                                    const act = emitTokens(a.req.sink, a.req.id, &.{tok}, &.{});
                                    a.emitted += 1;
                                    a.pending_tok = tok;
                                    if (act == .stop) {
                                        a.finish_reason = .cancelled;
                                        a.done = true;
                                    } else if (a.emitted >= a.req.max_tokens or a.kv_pos >= ctx_win) {
                                        a.finish_reason = .length;
                                        a.done = true;
                                    }
                                }
                            }
                        } else {
                            a.stats.spec_mode = encodeStrTrunc(MAX_SPEC_MODE_BYTES, "mtp");
                            a.stats.rounds += 1;
                            a.stats.drafted += n_draft;
                            var accepted: u32 = 0;
                            var emit_buf: [spec_decode.MAX_DRAFT_TOKENS + 1]u32 = undefined;
                            var emit_len: usize = 0;
                            var hit_eos = false;
                            var hit_think_end = false;
                            while (accepted < n_draft) : (accepted += 1) {
                                const vtok = verify_buf[accepted];
                                if (self.shouldStopBeforeEmit(a.req, vtok)) {
                                    hit_eos = true;
                                    break;
                                }
                                emit_buf[emit_len] = vtok;
                                emit_len += 1;
                                if (a.tool_gate.waitingForThinkEnd() and vtok == a.tool_gate.think_end) {
                                    a.tool_gate.triggered = true;
                                    hit_think_end = true;
                                    break;
                                }
                                if (vtok != draft_buf[accepted]) break;
                                if (a.emitted + @as(u32, @intCast(emit_len)) >= a.req.max_tokens) break;
                            }
                            if (!hit_eos and !hit_think_end and accepted == n_draft and a.emitted + @as(u32, @intCast(emit_len)) < a.req.max_tokens) {
                                const bonus = verify_buf[n_draft];
                                if (self.shouldStopBeforeEmit(a.req, bonus)) {
                                    hit_eos = true;
                                } else {
                                    emit_buf[emit_len] = bonus;
                                    emit_len += 1;
                                    if (a.tool_gate.waitingForThinkEnd() and bonus == a.tool_gate.think_end) {
                                        a.tool_gate.triggered = true;
                                    }
                                }
                            }
                            const commit_acc: u32 = if (emit_len > 0) @intCast(emit_len - 1) else 0;
                            a.stats.accepted += @min(commit_acc, n_draft);
                            var ver_toks: [spec_decode.MAX_DRAFT_TOKENS + 1]u32 = undefined;
                            ver_toks[0] = a.pending_tok;
                            for (0..commit_acc) |di| ver_toks[1 + di] = draft_buf[di];
                            const cv = vtable_mod.commitSpeculative(self.model_handle, a.slot, commit_acc, ver_toks[0 .. commit_acc + 1]);
                            if (!cv.isOk()) {
                                a.finish_reason = .failed;
                                a.verdict = cv;
                                a.done = true;
                            } else {
                                a.kv_pos += commit_acc + 1;
                                if (emit_len > 0) {
                                    const act = emitTokens(a.req.sink, a.req.id, emit_buf[0..emit_len], &.{});
                                    a.emitted += @intCast(emit_len);
                                    a.pending_tok = emit_buf[emit_len - 1];
                                    if (act == .stop) {
                                        a.finish_reason = .cancelled;
                                        a.done = true;
                                    }
                                }
                                if (!a.done) {
                                    if (hit_eos) {
                                        a.finish_reason = .stop;
                                        a.done = true;
                                    } else if (a.emitted >= a.req.max_tokens or a.kv_pos >= ctx_win) {
                                        a.finish_reason = .length;
                                        a.done = true;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Multi-slot batched step (`S = 1..16`, including lone survivors on `slot != 0` and
                    // mixed cap-0 / no_drafts / tool-forcing peers).
                    // First retire any already-cancelled slots so they never downgrade active peers.
                    var step_indices: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]usize = undefined;
                    var step_len: usize = 0;
                    for (active[0..active_len], 0..) |*a, idx| {
                        if (a.req.cancelled.load(.acquire)) {
                            a.finish_reason = .cancelled;
                            a.done = true;
                            continue;
                        }
                        step_indices[step_len] = idx;
                        step_len += 1;
                    }
                    if (step_len == 0) break :step_active;

                    var need_full_logits = false;
                    var any_gpu_sampled = false;
                    var any_want_draft = false;
                    var any_tool_forcing_synced = false;
                    var slot_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = undefined;
                    var seq_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u64 = undefined;
                    var in_tok_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = undefined;
                    var dlim_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = @splat(0);
                    var sp_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]vtable_mod.CudaSamplerSpec = undefined;
                    for (step_indices[0..step_len], 0..) |idx, i| {
                        const a = &active[idx];
                        slot_buf[i] = a.slot;
                        seq_buf[i] = a.seq;
                        in_tok_buf[i] = a.pending_tok;
                        if (!canUseCudaGpuSampler(a.req.sampling, a.req.logprobs)) {
                            need_full_logits = true;
                        } else {
                            sp_buf[i] = makeCudaSamplerSpec(a.req.sampling, a.seed);
                            if (!sp_buf[i].greedy) any_gpu_sampled = true;
                        }
                        const d_lim = nextSpecDraftLimit(a.emitted, a.req.max_tokens, a.kv_pos, ctx_win, self.internal_max_draft_tokens);
                        const slot_synced = vtable_mod.canRunCudaSpeculativeSlot(self.model_handle, a.slot);
                        if (!a.req.no_drafts and !a.tool_gate.isForcing() and d_lim > 0 and slot_synced) {
                            dlim_buf[i] = d_lim;
                            any_want_draft = true;
                        } else {
                            dlim_buf[i] = 0;
                            if (!a.req.no_drafts and a.tool_gate.isForcing() and slot_synced) {
                                any_tool_forcing_synced = true;
                            }
                        }
                    }
                    const batch_mtp_ok = !need_full_logits and
                        vtable_mod.canRunCudaBatchedSpeculative(self.model_handle) and
                        (any_want_draft or any_tool_forcing_synced);

                    if (batch_mtp_ok) {
                        var n_draft_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = @splat(0);
                        var draft_toks_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS][spec_decode.MAX_DRAFT_TOKENS]u32 = undefined;
                        var verify_toks_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS][spec_decode.MAX_VERIFY_TOKENS]u32 = undefined;
                        const rv = vtable_mod.runCudaBatchedSpeculativeRound(
                            self.model_handle,
                            slot_buf[0..step_len],
                            in_tok_buf[0..step_len],
                            dlim_buf[0..step_len],
                            if (any_gpu_sampled) sp_buf[0..step_len] else null,
                            n_draft_buf[0..step_len],
                            draft_toks_buf[0..step_len],
                            verify_toks_buf[0..step_len],
                        );
                        if (!rv.isOk()) {
                            for (step_indices[0..step_len]) |idx| {
                                active[idx].finish_reason = .failed;
                                active[idx].verdict = rv;
                                active[idx].done = true;
                            }
                        } else {
                            var acc_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = @splat(0);
                            var forced_tok_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = @splat(-1);
                            var emit_lens: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]usize = @splat(0);
                            var emit_bufs: [routes_mod.cuda.MAX_CONCURRENT_SLOTS][spec_decode.MAX_VERIFY_TOKENS]u32 = undefined;
                            var hit_eos_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]bool = @splat(false);

                            for (step_indices[0..step_len], 0..) |idx, i| {
                                const a = &active[idx];
                                const n_draft = n_draft_buf[i];
                                a.stats.rounds += 1;
                                if (n_draft == 0) {
                                    // Cap-0 slot (last token, `no_drafts`, or `tool_gate.isForcing()`):
                                    // keep MTP ring synced without falsely recording `spec_mode = "mtp"`.
                                    const raw_tok = verify_toks_buf[i][0];
                                    const tok = a.tool_gate.apply(raw_tok);
                                    if (tok != raw_tok) forced_tok_buf[i] = @intCast(tok);
                                    if (self.shouldStopBeforeEmit(a.req, tok)) {
                                        hit_eos_buf[i] = true;
                                        emit_lens[i] = 0;
                                    } else {
                                        emit_bufs[i][0] = tok;
                                        emit_lens[i] = 1;
                                        if (a.tool_gate.waitingForThinkEnd() and tok == a.tool_gate.think_end) {
                                            a.tool_gate.triggered = true;
                                        }
                                    }
                                    acc_buf[i] = 0;
                                    continue;
                                }
                                a.stats.spec_mode = encodeStrTrunc(MAX_SPEC_MODE_BYTES, "mtp");
                                a.stats.drafted += n_draft;

                                var emit_len: usize = 0;
                                var accepted: u32 = 0;
                                var hit_eos = false;
                                var hit_think_end = false;
                                while (accepted < n_draft) : (accepted += 1) {
                                    const vtok = verify_toks_buf[i][accepted];
                                    if (self.shouldStopBeforeEmit(a.req, vtok)) {
                                        hit_eos = true;
                                        break;
                                    }
                                    emit_bufs[i][emit_len] = vtok;
                                    emit_len += 1;
                                    if (a.tool_gate.waitingForThinkEnd() and vtok == a.tool_gate.think_end) {
                                        a.tool_gate.triggered = true;
                                        hit_think_end = true;
                                        break;
                                    }
                                    if (vtok != draft_toks_buf[i][accepted]) break;
                                    if (a.emitted + @as(u32, @intCast(emit_len)) >= a.req.max_tokens) break;
                                }
                                if (!hit_eos and !hit_think_end and accepted == n_draft and a.emitted + @as(u32, @intCast(emit_len)) < a.req.max_tokens) {
                                    const bonus = verify_toks_buf[i][n_draft];
                                    if (self.shouldStopBeforeEmit(a.req, bonus)) {
                                        hit_eos = true;
                                    } else {
                                        emit_bufs[i][emit_len] = bonus;
                                        emit_len += 1;
                                        if (a.tool_gate.waitingForThinkEnd() and bonus == a.tool_gate.think_end) {
                                            a.tool_gate.triggered = true;
                                        }
                                    }
                                }
                                const commit_acc: u32 = if (emit_len > 0) @intCast(emit_len - 1) else 0;
                                acc_buf[i] = @min(commit_acc, n_draft);
                                emit_lens[i] = emit_len;
                                hit_eos_buf[i] = hit_eos;
                                a.stats.accepted += acc_buf[i];
                            }

                            const cv = vtable_mod.commitCudaBatchedSpeculative(
                                self.model_handle,
                                slot_buf[0..step_len],
                                acc_buf[0..step_len],
                                forced_tok_buf[0..step_len],
                            );
                            if (!cv.isOk()) {
                                for (step_indices[0..step_len]) |idx| {
                                    active[idx].finish_reason = .failed;
                                    active[idx].verdict = cv;
                                    active[idx].done = true;
                                }
                            } else {
                                for (step_indices[0..step_len], 0..) |idx, i| {
                                    const a = &active[idx];
                                    a.kv_pos += acc_buf[i] + 1;
                                    if (a.req.cancelled.load(.acquire)) {
                                        a.finish_reason = .cancelled;
                                        a.done = true;
                                        continue;
                                    }
                                    if (emit_lens[i] > 0) {
                                        const act = emitTokens(a.req.sink, a.req.id, emit_bufs[i][0..emit_lens[i]], &.{});
                                        a.emitted += @intCast(emit_lens[i]);
                                        a.pending_tok = emit_bufs[i][emit_lens[i] - 1];
                                        if (act == .stop) {
                                            a.finish_reason = .cancelled;
                                            a.done = true;
                                        }
                                    }
                                    if (!a.done) {
                                        if (hit_eos_buf[i]) {
                                            a.finish_reason = .stop;
                                            a.done = true;
                                        } else if (a.emitted >= a.req.max_tokens or a.kv_pos >= ctx_win) {
                                            a.finish_reason = .length;
                                            a.done = true;
                                        }
                                    }
                                }
                            }
                        }
                    } else if (!need_full_logits) {
                        var next_tok_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = undefined;
                        const dv = if (any_gpu_sampled)
                            vtable_mod.decodeStepBatchSampledCuda(
                                self.model_handle,
                                slot_buf[0..step_len],
                                in_tok_buf[0..step_len],
                                sp_buf[0..step_len],
                                next_tok_buf[0..step_len],
                            )
                        else
                            vtable_mod.decodeStepBatchTop1Cuda(
                                self.model_handle,
                                slot_buf[0..step_len],
                                in_tok_buf[0..step_len],
                                next_tok_buf[0..step_len],
                            );
                        if (!dv.isOk()) {
                            for (step_indices[0..step_len]) |idx| {
                                active[idx].finish_reason = .failed;
                                active[idx].verdict = dv;
                                active[idx].done = true;
                            }
                        } else {
                            for (step_indices[0..step_len], 0..) |idx, i| {
                                const a = &active[idx];
                                a.kv_pos += 1;
                                a.stats.rounds += 1;
                                if (a.req.cancelled.load(.acquire)) {
                                    a.finish_reason = .cancelled;
                                    a.done = true;
                                    continue;
                                }
                                const tok = a.tool_gate.apply(next_tok_buf[i]);
                                if (self.shouldStopBeforeEmit(a.req, tok)) {
                                    a.finish_reason = .stop;
                                    a.done = true;
                                    continue;
                                }
                                const act = emitTokens(a.req.sink, a.req.id, &.{tok}, &.{});
                                a.emitted += 1;
                                a.pending_tok = tok;
                                if (act == .stop) {
                                    a.finish_reason = .cancelled;
                                    a.done = true;
                                } else if (a.emitted >= a.req.max_tokens or a.kv_pos >= ctx_win) {
                                    a.finish_reason = .length;
                                    a.done = true;
                                }
                            }
                        }
                    } else {
                        const need_floats = step_len * vocab_u;
                        if (!ensureLogitsBatchBuf(self.allocator, &logits_batch_buf, need_floats)) {
                            for (step_indices[0..step_len]) |idx| {
                                active[idx].finish_reason = .failed;
                                active[idx].verdict = Verdict.refuse(.failed, "out of memory");
                                active[idx].done = true;
                            }
                            break :step_active;
                        }
                        var out_len: usize = 0;
                        const dv = vtable_mod.vtable.decode_step.?(
                            self.model_handle,
                            Span(u64).of(seq_buf[0..step_len]),
                            Span(u32).of(in_tok_buf[0..step_len]),
                            logits_batch_buf.ptr,
                            logits_batch_buf.len,
                            &out_len,
                        );
                        if (!dv.isOk()) {
                            for (step_indices[0..step_len]) |idx| {
                                active[idx].finish_reason = .failed;
                                active[idx].verdict = dv;
                                active[idx].done = true;
                            }
                        } else {
                            for (step_indices[0..step_len], 0..) |idx, i| {
                                const a = &active[idx];
                                a.kv_pos += 1;
                                a.stats.rounds += 1;
                                if (a.req.cancelled.load(.acquire)) {
                                    a.finish_reason = .cancelled;
                                    a.done = true;
                                    continue;
                                }
                                const row = logits_batch_buf[i * vocab_u .. (i + 1) * vocab_u];
                                const tok = a.tool_gate.apply(self.sampleNextToken(row, a.req.sampling, &a.rng));
                                if (self.shouldStopBeforeEmit(a.req, tok)) {
                                    a.finish_reason = .stop;
                                    a.done = true;
                                    continue;
                                }
                                var top_buf: [MAX_TOP_LOGPROBS]Bias = undefined;
                                var lp_arr: [1]Logprob = undefined;
                                var lps_slice: []const Logprob = &.{};
                                if (a.req.logprobs > 0) {
                                    const k_top = @min(@as(usize, a.req.logprobs), MAX_TOP_LOGPROBS);
                                    lp_arr[0] = computeLogprob(row, tok, top_buf[0..k_top]);
                                    lps_slice = lp_arr[0..1];
                                }
                                const act = emitTokens(a.req.sink, a.req.id, &.{tok}, lps_slice);
                                a.emitted += 1;
                                a.pending_tok = tok;
                                if (act == .stop) {
                                    a.finish_reason = .cancelled;
                                    a.done = true;
                                } else if (a.emitted >= a.req.max_tokens or a.kv_pos >= ctx_win) {
                                    a.finish_reason = .length;
                                    a.done = true;
                                }
                            }
                        }
                    }
                }
            } // step_active

            // 4. Retire completed/cancelled slots cleanly without disturbing active peers.
            var write_idx: usize = 0;
            for (0..active_len) |i| {
                const a = &active[i];
                if (a.done or a.req.cancelled.load(.acquire)) {
                    if (!a.done) a.finish_reason = .cancelled;
                    a.stats.decode_ns = nowNs() -| a.decode_t0_ns;
                    if (a.emitted > 1 and a.stats.decode_ns > 0) {
                        const dtps = @as(f64, @floatFromInt(a.emitted - 1)) * 1e9 / @as(f64, @floatFromInt(a.stats.decode_ns));
                        self.mu.lockUncancelable(io);
                        self.decode_tps = dtps;
                        self.mu.unlock(io);
                    }
                    vtable_mod.vtable.free_slot.?(self.model_handle, a.seq, 0, a.req.cache.key);
                    emitFinished(a.req.sink, a.req.id, a.finish_reason, &a.stats, a.verdict);
                    self.retireCudaReq(a.req);
                } else {
                    if (write_idx != i) active[write_idx] = a.*;
                    write_idx += 1;
                }
            }
            active_len = write_idx;
        }
    }

    fn workerMain(self: *Qwen4EngineRuntime) void {
        self.worker_tid.store(@intCast(std.Thread.getCurrentId()), .release);
        const has_sched = self.scheduler != null;
        if (has_sched) vtable_mod.ledgerPtr(self.model_handle).claimOwnerThread() catch {};
        defer {
            self.flushAndSweep();
            // Drain every active/pending/inbox request with `.cancelled` before releasing Ledger ownership.
            for (self.lanes, 0..) |*lane, idx| {
                if (lane.active) self.finishLane(@intCast(idx), .cancelled, Verdict.ok, false, false);
            }
            var it = self.pending_reqs.iterator();
            while (it.next()) |entry| {
                const req = entry.value_ptr.*;
                self.cancelSchedLogged(req.sched_id, "workerMain.shutdown");
                const zero_stats: Stats = .{};
                emitFinished(req.sink, req.id, .cancelled, &zero_stats, Verdict.ok);
                self.mu.lockUncancelable(io);
                self.removeLiveReqLocked(req);
                self.mu.unlock(io);
                self.freeReq(req);
            }
            self.pending_reqs.clearRetainingCapacity();
            self.deinitSchedulerOwned();
            if (has_sched) vtable_mod.ledgerPtr(self.model_handle).releaseOwnerForHandoff() catch {};
            self.mu.lockUncancelable(io);
            if (self.trim_pending) {
                self.trim_pending = false;
                self.trim_done = true;
                self.trim_freed_bytes = 0;
            }
            if (self.test_idle_hook != null) {
                self.test_idle_hook = null;
                self.test_idle_hook_ctx = null;
                self.test_idle_hook_done = true;
                self.test_idle_hook_ran = false;
            }
            self.wakeWorkerLocked();
            self.mu.unlock(io);
        }

        // The batched CUDA verify graphs draft in every slot. `Scheduler` plans drafts for one slot only,
        // so with more than one slot the CUDA executor keeps its own loop.
        if (has_sched and vtable_mod.supportsCudaBatchedServe(self.model_handle)) return self.runCudaBatchedWorker();

        while (true) {
            if (self.stepOnce()) continue;
            self.mu.lockUncancelable(io);
            // `stepOnce()` just returned `false` (scheduler idle); sleep until any new submit,
            // cancel, pool-block publish, trim, idle hook, or close arrives. `done` below still
            // requires `pendingCount() == 0` so closing always drains Scheduler-pending requests.
            while (self.inbox_submit.items.len == 0 and
                self.active_lane_count == 0 and
                self.cancel_epoch == self.seen_cancel_epoch and
                self.test_idle_hook == null and
                !self.closing and
                !self.trim_pending)
            {
                if (self.scheduler != null and self.has_pool_blocks) {
                    if (vtable_mod.pollPoolBlockReady(self.model_handle)) |new_ready| {
                        self.setSchedulerReadyPlaces(new_ready, "workerMain.publish");
                        break;
                    }
                }
                if (self.test_idle_waiters > 0 and self.live_reqs.items.len == 0) {
                    self.wakeWorkerLocked();
                }
                self.cond.waitUncancelable(io, &self.mu);
            }
            self.seen_cancel_epoch = self.cancel_epoch;
            if (self.trim_pending) {
                const can_trim = self.live_reqs.items.len == 0 and self.active_lane_count == 0;
                self.mu.unlock(io);
                var freed: u64 = 0;
                if (can_trim) {
                    // Lower `ready_places` BEFORE freeing empty extra blocks (`fix-1` 1798702726682-0).
                    if (self.has_pool_blocks) self.setSchedulerReadyPlaces(1, "workerMain.trim_pre");
                    const tb = vtable_mod.trimEmptyExtraBlocks(self.model_handle);
                    if (self.has_pool_blocks) self.setSchedulerReadyPlaces(tb.ready_places, "workerMain.trim_post");
                    freed = tb.freed_bytes + vtable_mod.trimLastTurn(self.model_handle);
                }
                self.mu.lockUncancelable(io);
                self.trim_pending = false;
                self.trim_freed_bytes = freed;
                self.trim_done = true;
                self.wakeWorkerLocked();
                self.mu.unlock(io);
                continue;
            }
            if (self.test_idle_hook) |idle_hook| {
                const idle_ctx = self.test_idle_hook_ctx.?;
                self.test_idle_hook = null;
                self.test_idle_hook_ctx = null;
                const is_idle = self.inbox_submit.items.len == 0 and
                    self.active_lane_count == 0 and
                    self.live_reqs.items.len == 0 and
                    (self.scheduler_faulted or (if (self.scheduler) |*s| s.pendingCount() == 0 else true));
                if (is_idle and !self.closing) {
                    self.mu.unlock(io);
                    idle_hook(idle_ctx, self.model_handle);
                    self.mu.lockUncancelable(io);
                    self.test_idle_hook_ran = true;
                } else {
                    self.test_idle_hook_ran = false;
                }
                self.test_idle_hook_done = true;
                self.wakeWorkerLocked();
                self.mu.unlock(io);
                continue;
            }
            const done = self.closing and
                self.inbox_submit.items.len == 0 and
                self.active_lane_count == 0 and
                (self.scheduler_faulted or (if (self.scheduler) |*s| s.pendingCount() == 0 else true));
            self.mu.unlock(io);
            if (done) return;
        }
    }
};

fn fmtSliceU32(buf: []u8, vals: []const u32) []const u8 {
    var pos: usize = 0;
    for (vals, 0..) |v, i| {
        const s = if (i == 0)
            (std.fmt.bufPrint(buf[pos..], "{d}", .{v}) catch break)
        else
            (std.fmt.bufPrint(buf[pos..], ",{d}", .{v}) catch break);
        pos += s.len;
    }
    return buf[0..pos];
}

fn fmtSliceI16(buf: []u8, vals: []const i16) []const u8 {
    var pos: usize = 0;
    for (vals, 0..) |v, i| {
        const s = if (i == 0)
            (std.fmt.bufPrint(buf[pos..], "{d}", .{v}) catch break)
        else
            (std.fmt.bufPrint(buf[pos..], ",{d}", .{v}) catch break);
        pos += s.len;
    }
    return buf[0..pos];
}

const EngineHandles = qe_abi.EngineHandles(Qwen4EngineRuntime, &g_model_slot, io);

fn cProbe(model_dir: Str, config_json: Str, out: *Verdict) callconv(.c) bool {
    return vtable_mod.vtable.probe.?(model_dir, config_json, out);
}

fn cLoadBytes(o: *const Open, bytes: *u64) callconv(.c) Verdict {
    return vtable_mod.loadBytesForServe(o, bytes);
}

/// Test-only hook invoked inside a speculative round right after verify and right before
/// the pre-commit cancellation gate (`builtin.is_test` only).
pub fn setTestBeforeCommitHook(
    handle: *anyopaque,
    hook: ?Qwen4EngineRuntime.TestBeforeCommitHook,
    ctx: ?*anyopaque,
) void {
    const rt = EngineHandles.acquireLive(handle) orelse return;
    defer EngineHandles.releaseLive(rt);
    rt.mu.lockUncancelable(io);
    defer rt.mu.unlock(io);
    rt.test_before_commit_hook = hook;
    rt.test_before_commit_ctx = ctx;
}

pub const TestStepHook = struct { ctx: *anyopaque, run: *const fn (*anyopaque) void };
/// Test-only: runs on the engine's thread in a decode step, after `ensureConcurrencyState` and before the engine looks
/// again how many requests want to run. Set it while no request runs.
pub var test_before_mode_check: ?TestStepHook = null;

/// Test-only: groups that draft always ask for `rows` rows. Set it while no request runs.
pub fn setGroupRowsForTest(handle: *anyopaque, rows: u32) void {
    const rt = EngineHandles.acquireLive(handle) orelse return;
    defer EngineHandles.releaseLive(rt);
    rt.mu.lockUncancelable(io);
    defer rt.mu.unlock(io);
    rt.group_drafts.fixed = rows;
}

/// Test-only: `hook` changes the drafts of requests that draft in a group. Set it while no request runs.
pub fn setDraftsHookForTest(handle: *anyopaque, hook: Qwen4EngineRuntime.TestDraftsHook, ctx: *anyopaque) void {
    const rt = EngineHandles.acquireLive(handle) orelse return;
    defer EngineHandles.releaseLive(rt);
    rt.mu.lockUncancelable(io);
    defer rt.mu.unlock(io);
    rt.test_drafts_ctx = ctx;
    rt.test_drafts_hook = hook;
}

/// Test-only: `hook` runs before each call for several requests. Set it while no request runs; null takes it away.
pub fn setGroupCallHookForTest(handle: *anyopaque, hook: ?Qwen4EngineRuntime.TestGroupCallHook, ctx: *anyopaque) void {
    const rt = EngineHandles.acquireLive(handle) orelse return;
    defer EngineHandles.releaseLive(rt);
    rt.mu.lockUncancelable(io);
    defer rt.mu.unlock(io);
    rt.test_group_call_ctx = ctx;
    rt.test_group_call_hook = hook;
}

/// Returns the `fused_commit_draft_rounds` count recorded by the most recent request on `handle`.
pub fn lastFusedCommitDraftRoundsForTest(handle: *anyopaque) u64 {
    const rt = EngineHandles.acquireLive(handle) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.last_fused_commit_draft_rounds.load(.acquire);
}

/// Returns the count of 1-sync `commitAndDraftVerifyNextMtp` rounds consumed by the most recent
/// request on `handle` (incremented only inside the `next_mtp_verified_opt` consume branch).
pub fn lastFusedMtpVerifyConsumedRoundsForTest(handle: *anyopaque) u64 {
    const rt = EngineHandles.acquireLive(handle) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.last_fused_mtp_verify_consumed_rounds.load(.acquire);
}

/// Returns cumulative sparse lazy MTP pre-draft counters recorded on `handle`.
pub fn mtpLazyStatsForTest(handle: *anyopaque) @import("metal_executor.zig").MetalExecutor.MtpLazyStats {
    const rt = EngineHandles.acquireLive(handle) orelse return .{};
    defer EngineHandles.releaseLive(rt);
    return vtable_mod.mtpLazyStats(rt.model_handle);
}

/// Returns the count of `.copy` prompt-lookup rounds executed by the most recent request.
pub fn lastCopyRoundsForTest(handle: *anyopaque) u64 {
    const rt = EngineHandles.acquireLive(handle) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.last_copy_rounds.load(.acquire);
}

/// Returns the count of 1-sync greedy DFlash2 rounds executed by the most recent request.
pub fn lastDf21SyncRoundsForTest(handle: *anyopaque) u64 {
    const rt = EngineHandles.acquireLive(handle) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.last_df2_1sync_rounds.load(.acquire);
}

/// Test-only toggle to disable the 1-sync DFlash2 path for exact 1-sync vs 2-sync A/B parity tests.
pub fn setDisableDf21SyncForTest(handle: *anyopaque, disable: bool) void {
    const rt = EngineHandles.acquireLive(handle) orelse return;
    defer EngineHandles.releaseLive(rt);
    rt.disable_df2_1sync_for_test.store(disable, .release);
}

/// Returns the count of pipelined 1-token-ahead plain greedy steps executed by the most recent request.
pub fn lastPlainPipelinedStepsForTest(handle: *anyopaque) u64 {
    const rt = EngineHandles.acquireLive(handle) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.last_plain_pipelined_steps.load(.acquire);
}

/// Returns the count of discarded in-flight plain-greedy `t + 1` steps on the most recent request.
pub fn lastPlainDiscardedStepsForTest(handle: *anyopaque) u64 {
    const rt = EngineHandles.acquireLive(handle) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.last_plain_discarded_steps.load(.acquire);
}

pub const FinishedReqRecord = struct {
    valid: bool = false,
    req_id: u64 = 0,
    plain_pipelined_steps: u64 = 0,
    draft_steps: u32 = 0,
    spec_disabled_conc: bool = false,
    group_rounds: [GROUP_ROWS + 1]u32 = @splat(0),
    group_copy_rounds: u64 = 0,
};

/// Returns per-request finished pipelining/drafting record for `req_id` (most recent 16 requests).
pub fn finishedReqRecordForTest(handle: *anyopaque, req_id: u64) ?FinishedReqRecord {
    const rt = EngineHandles.acquireLive(handle) orelse return null;
    defer EngineHandles.releaseLive(rt);
    rt.mu.lockUncancelable(io);
    defer rt.mu.unlock(io);
    for (rt.finished_rec_ring) |rec| {
        if (rec.valid and rec.req_id == req_id) return rec;
    }
    return null;
}

pub const ConcurrencyTelemetry = struct {
    batched_decode_steps: u64 = 0,
    batched_cpu_sample_steps: u64 = 0,
    max_observed_batch_size: u32 = 0,
    spec_disabled_concurrency_count: u64 = 0,
    /// One entry for each number of requests up to 16, then one for 17 to 32, 33 to 64, 65 to 128 and 129 to 256.
    decode_steps_by_batch: [BatchSizes.COUNT]u64 = @splat(0),
};

/// Test-only helper: poisons the physical GPU slot currently bound to active request `req_id`
/// so multi-stream per-slot failure isolation can be tested on live GPU batches.
pub fn poisonActiveRequestSlotForTest(handle: *anyopaque, req_id: u64) bool {
    const rt = EngineHandles.acquireLive(handle) orelse return false;
    defer EngineHandles.releaseLive(rt);
    for (rt.lanes) |*lane| {
        if (lane.active and lane.req.id == req_id) {
            vtable_mod.poisonSlotForTest(rt.model_handle, lane.gpu_slot) catch return false;
            return true;
        }
    }
    return false;
}

/// Returns multi-stream batch execution counters for testing and verification.
pub fn concurrencyTelemetryForTest(handle: *anyopaque) ConcurrencyTelemetry {
    const rt = EngineHandles.acquireLive(handle) orelse return .{};
    defer EngineHandles.releaseLive(rt);
    var hist: [BatchSizes.COUNT]u64 = @splat(0);
    for (&hist, &rt.decode_steps_by_batch) |*n, *steps| n.* = steps.load(.acquire);
    return .{
        .batched_decode_steps = rt.batched_decode_steps.load(.acquire),
        .batched_cpu_sample_steps = rt.batched_cpu_sample_steps.load(.acquire),
        .max_observed_batch_size = rt.max_observed_batch_size.load(.acquire),
        .spec_disabled_concurrency_count = rt.spec_disabled_concurrency_count.load(.acquire),
        .decode_steps_by_batch = hist,
    };
}

fn cContextFor(o: *const Open, out: *u32) callconv(.c) Verdict {
    if (vtable_mod.vtable.context_for) |cf| return cf(o, out);
    out.* = if (o.context > 0) o.context else 8192;
    return Verdict.ok;
}

fn cOpen(o: *const Open, info: *Info, out: *Verdict) callconv(.c) ?*anyopaque {
    const rt = Qwen4EngineRuntime.open(o, info, out) orelse return null;
    return EngineHandles.register(rt) catch {
        EngineHandles.closeUnregistered(rt);
        out.* = Verdict.refuse(.failed, "out of memory");
        return null;
    };
}

fn cClose(e: *anyopaque) callconv(.c) void {
    EngineHandles.closeHandle(e);
}

/// Test-only hook invoked on the engine's worker thread when the engine is idle.
pub const TestIdleHook = *const fn (ctx: *anyopaque, model_handle: *anyopaque) void;

/// Runs `hook(ctx, model_handle)` synchronously on the engine's worker thread (the `Ledger` owner
/// thread) ONLY when no lane is active and no request is live/pending; refuses (returns `false`)
/// immediately otherwise, without weakening `Ledger.enforce_owner_thread`.
pub fn runIdleHookForTest(handle: *anyopaque, hook: TestIdleHook, ctx: *anyopaque) bool {
    return runIdleHookWithTimeout(handle, hook, ctx, 0);
}

/// Like `runIdleHookForTest`, but waits on the runtime condition variable up to `timeout_ns` for
/// any just-finished request's worker cleanup (`finishLane`) to drop `active_lane_count` and
/// `live_reqs` to zero before running `hook` on the worker thread. Returns `false` on timeout or
/// close (so a stuck engine still fails loudly).
pub fn runIdleHookWaitForTest(handle: *anyopaque, hook: TestIdleHook, ctx: *anyopaque, timeout_ns: u64) bool {
    return runIdleHookWithTimeout(handle, hook, ctx, timeout_ns);
}

fn runIdleHookWithTimeout(handle: *anyopaque, hook: TestIdleHook, ctx: *anyopaque, timeout_ns: u64) bool {
    const rt = EngineHandles.acquireLive(handle) orelse return false;
    defer EngineHandles.releaseLive(rt);
    rt.mu.lockUncancelable(io);
    defer rt.mu.unlock(io);
    if (rt.closing) return false;
    if (rt.onWorker()) {
        if (rt.test_idle_hook != null or rt.inbox_submit.items.len != 0 or rt.active_lane_count != 0 or rt.live_reqs.items.len != 0) return false;
        if (!rt.scheduler_faulted) {
            if (rt.scheduler) |*s| {
                if (s.pendingCount() != 0) return false;
            }
        }
        rt.mu.unlock(io);
        defer rt.mu.lockUncancelable(io);
        hook(ctx, rt.model_handle);
        return true;
    }
    if (timeout_ns == 0) {
        if (rt.test_idle_hook != null or rt.inbox_submit.items.len != 0 or rt.active_lane_count != 0 or rt.live_reqs.items.len != 0) return false;
    } else {
        const deadline = std.Io.Timeout.toDeadline(.{ .duration = .{
            .raw = .fromNanoseconds(@intCast(timeout_ns)),
            .clock = .awake,
        } }, io);
        rt.test_idle_waiters += 1;
        defer rt.test_idle_waiters -= 1;
        while (!rt.closing and (rt.test_idle_hook != null or rt.inbox_submit.items.len != 0 or rt.active_lane_count != 0 or rt.live_reqs.items.len != 0)) {
            rt.cond.waitTimeout(io, &rt.mu, deadline) catch return false;
        }
        if (rt.closing) return false;
    }
    rt.test_idle_hook = hook;
    rt.test_idle_hook_ctx = ctx;
    rt.test_idle_hook_done = false;
    rt.test_idle_hook_ran = false;
    rt.wakeWorkerLocked();
    while (!rt.test_idle_hook_done and !rt.closing) {
        rt.cond.waitUncancelable(io, &rt.mu);
    }
    return rt.test_idle_hook_ran;
}

/// The model of an open engine, for a test that reads its state in an event of a running request.
pub fn modelForTest(e: *anyopaque) ?*anyopaque {
    const rt = EngineHandles.acquireLive(e) orelse return null;
    defer EngineHandles.releaseLive(rt);
    return rt.model_handle;
}

/// Test-only helper returning planned vs observed runtime peak of MTP chained scratch (`#139` B3).
pub fn mtpChainedScratchStatsForTest(e: *anyopaque) ?vtable_mod.MtpChainedScratchStats {
    const rt = EngineHandles.acquireLive(e) orelse return null;
    defer EngineHandles.releaseLive(rt);
    return vtable_mod.mtpChainedScratchStatsForTest(rt.model_handle);
}

fn cSubmit(e: *anyopaque, id: u64, r: *const Request, sink: Sink) callconv(.c) Verdict {
    const rt = EngineHandles.acquireLive(e) orelse return Verdict.refuse(.failed, "the engine is closed");
    defer EngineHandles.releaseLive(rt);
    return rt.submit(id, r, sink);
}

fn cCancel(e: *anyopaque, id: u64) callconv(.c) void {
    EngineHandles.cancel(e, id);
}

fn cStatus(e: *anyopaque, out: *Status) callconv(.c) void {
    const rt = EngineHandles.acquireLive(e) orelse {
        out.* = .{};
        return;
    };
    defer EngineHandles.releaseLive(rt);
    rt.status(out);
}

fn cMemory(e: *anyopaque, out: *Memory) callconv(.c) void {
    const rt = EngineHandles.acquireLive(e) orelse {
        out.* = .{};
        return;
    };
    defer EngineHandles.releaseLive(rt);
    vtable_mod.vtable.memory_stats.?(rt.model_handle, out);
}

fn cReportJson(e: *anyopaque, what: Report, out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
    const rt = EngineHandles.acquireLive(e) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    if (vtable_mod.vtable.report_json) |rj| {
        return rj(rt.model_handle, what, out_buf, cap);
    }
    return 0;
}

/// Frees the copy of the last conversation (#80). While a request runs it frees nothing and returns 0,
/// because that request may use the copy. 0 can also mean that there was nothing to free. So after a 0, a host
/// that needs the memory asks again when `status` shows no running request.
fn cTrim(e: *anyopaque, _: u64) callconv(.c) u64 {
    const rt = EngineHandles.acquireLive(e) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    // The worker takes a request only under this lock.
    rt.mu.lockUncancelable(io);
    defer rt.mu.unlock(io);
    if (rt.live_reqs.items.len > 0 or rt.closing or rt.onWorker()) return 0;
    rt.trim_pending = true;
    rt.trim_done = false;
    rt.trim_freed_bytes = 0;
    rt.wakeWorkerLocked();
    while (!rt.trim_done and !rt.closing) {
        rt.cond.waitUncancelable(io, &rt.mu);
    }
    return rt.trim_freed_bytes;
}

pub fn makeQwen4EngineTable() Engine {
    return .{
        .size = @sizeOf(Engine),
        .version = engine_abi_version,
        .probe = cProbe,
        .load_bytes = cLoadBytes,
        .open = cOpen,
        .close = cClose,
        .submit = cSubmit,
        .cancel = cCancel,
        .step = null, // own_thread engine
        .status = cStatus,
        .memory = cMemory,
        .report_json = cReportJson,
        .trim = cTrim,
        .media_rows = null,
        .embed = null,
        .decide = null,
        .tokenize = null,
        .token_bytes = null,
        .chat_template = null,
        .render = null,
        .context_for = cContextFor,
    };
}

/// Copy-out Quicksilver Engine ABI v2 initializer loaded by `qsrv --engine qwen4` (#896).
pub export fn qs_engine_plugin_init_v2(
    out_table: ?*Engine,
    cap: u32,
    out_written: ?*u32,
) callconv(.c) c_int {
    const written = out_written orelse return -1;
    written.* = 0;
    const dst = out_table orelse return -1;
    if (cap < @sizeOf(Engine)) return -1;
    dst.* = makeQwen4EngineTable();
    written.* = @sizeOf(Engine);
    return 0;
}

/// Copy-out Quicksilver engine option schema (`quicksilver#1656`, `qwen4#58`).
/// Pure metadata copy-out from `route.ENGINE_OPTIONS`: never opens a model, touches weights,
/// or initializes GPU state.
pub export fn qs_engine_options_schema_v1(out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
    return route_mod.options_schema.copyOutOptionsSchemaJson(&route_mod.ENGINE_OPTIONS, out_buf, cap);
}

/// Convenience helper for in-process Zig tests reading the copy-out Engine v2 table.
pub fn loadEngineV2() Engine {
    var out: Engine = undefined;
    var written: u32 = 0;
    const rc = qs_engine_plugin_init_v2(&out, @sizeOf(Engine), &written);
    std.debug.assert(rc == 0 and written == @sizeOf(Engine));
    return out;
}

test "engine_entry: qs_engine_plugin_init_v2 copies out table, probes Qwen4, and refuses non-Qwen4" {
    var eng: Engine = undefined;
    var written: u32 = 0;
    try std.testing.expectEqual(@as(c_int, -1), qs_engine_plugin_init_v2(&eng, @sizeOf(Engine) - 8, &written));
    try std.testing.expectEqual(@as(u32, 0), written);
    try std.testing.expectEqual(@as(c_int, 0), qs_engine_plugin_init_v2(&eng, @sizeOf(Engine), &written));
    try std.testing.expectEqual(@as(u32, @sizeOf(Engine)), written);
    try std.testing.expectEqual(@as(u32, engine_abi_version), eng.version);
    try std.testing.expectEqual(@as(u32, @sizeOf(Engine)), eng.size);

    const q4_cfg =
        \\{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":48,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"num_experts":256,"num_experts_per_tok":8,"vocab_size":248320,
        \\"hc_count":4,"hc_lowrank":64,"full_attention_interval":4}
    ;
    var v: Verdict = .{};
    try std.testing.expect(eng.probe.?(Str.of("/tmp/q4"), Str.of(q4_cfg), &v));
    try std.testing.expect(v.isOk());

    var v2: Verdict = .{};
    try std.testing.expect(!eng.probe.?(Str.of("/tmp/llama"), Str.of("{\"model_type\":\"llama\"}"), &v2));
    try std.testing.expectEqual(Verdict.Code.unsupported, v2.code);
}

test "engine_entry: qs_engine_options_schema_v1 exports schema:1 copy-out and open() refuses invalid options" {
    const os = route_mod.options_schema;
    const alloc = std.testing.allocator;

    // 1. Two-call copy-out contract without opening any model or touching GPU state.
    const needed = qs_engine_options_schema_v1(null, 0);
    try std.testing.expect(needed > 0 and needed <= os.MAX_OPTIONS_SCHEMA_BYTES);

    // Undersized buffer must not be written to, while returning the exact needed byte count.
    var small_buf: [16]u8 = @splat(0xAA);
    try std.testing.expectEqual(needed, qs_engine_options_schema_v1(&small_buf, small_buf.len));
    for (small_buf) |b| try std.testing.expectEqual(@as(u8, 0xAA), b);

    const json = try alloc.alloc(u8, needed);
    defer alloc.free(json);
    try std.testing.expectEqual(needed, qs_engine_options_schema_v1(json.ptr, json.len));

    // 2. Host parser accepts the exported schema:1 JSON and sees every declared option.
    var diag: os.OptionsDiagnostic = .{};
    var schema = try os.parseOptionsSchemaJson(alloc, json, &diag);
    defer schema.deinit();
    try std.testing.expect(!schema.newer_format);
    try std.testing.expectEqual(route_mod.ENGINE_OPTIONS.len, schema.options.len);

    const route_opt = schema.find("route") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.choice, route_opt.kind);
    try std.testing.expectEqualStrings("\"auto\"", route_opt.default_json);
    try std.testing.expectEqual(@as(usize, 5), route_opt.choices.len);
    try std.testing.expectEqualStrings("cuda", route_opt.choices[4]);

    const chunk_opt = schema.find("prefill_chunk") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.integer, chunk_opt.kind);
    try std.testing.expectEqualStrings("0", chunk_opt.default_json);
    try std.testing.expectEqual(@as(?i64, 0), chunk_opt.min_int);
    try std.testing.expectEqual(@as(?i64, std.math.maxInt(u32)), chunk_opt.max_int);

    const router_opt = schema.find("prefill_router") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.choice, router_opt.kind);
    try std.testing.expectEqualStrings("\"bf16\"", router_opt.default_json);
    try std.testing.expectEqual(@as(usize, 2), router_opt.choices.len);
    try std.testing.expectEqualStrings("bf16", router_opt.choices[0]);
    try std.testing.expectEqualStrings("int8", router_opt.choices[1]);
    try std.testing.expectEqual(@as(usize, 1), router_opt.applies_to.len);
    try std.testing.expectEqualStrings("hint8", router_opt.applies_to[0]);

    const ple_opt = schema.find("ple_mode") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.choice, ple_opt.kind);
    try std.testing.expectEqualStrings("\"auto\"", ple_opt.default_json);
    try std.testing.expectEqual(@as(usize, 3), ple_opt.choices.len);

    const cache_opt = schema.find("ple_cache_mb") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.integer, cache_opt.kind);
    try std.testing.expectEqualStrings("256", cache_opt.default_json);
    try std.testing.expectEqual(@as(?i64, 0), cache_opt.min_int);

    const draft_opt = schema.find("draft_model") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.path, draft_opt.kind);
    try std.testing.expectEqualStrings("\"\"", draft_opt.default_json);
    try std.testing.expectEqual(@as(usize, 2), draft_opt.applies_to.len);
    try std.testing.expectEqualStrings("hint8", draft_opt.applies_to[0]);
    try std.testing.expectEqualStrings("rdna_gguf", draft_opt.applies_to[1]);

    const dw_opt = schema.find("drafter_window") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.integer, dw_opt.kind);
    try std.testing.expectEqualStrings("0", dw_opt.default_json);
    try std.testing.expectEqual(@as(?i64, 0), dw_opt.min_int);
    try std.testing.expectEqual(@as(?i64, std.math.maxInt(u32)), dw_opt.max_int);
    try std.testing.expectEqual(@as(usize, 0), dw_opt.applies_to.len);

    const dump_opt = schema.find("prompt_logits_dump") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.path, dump_opt.kind);
    try std.testing.expectEqualStrings("\"\"", dump_opt.default_json);
    try std.testing.expectEqual(@as(usize, 0), dump_opt.applies_to.len);

    const copy_trace_opt = schema.find("copy_trace") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.boolean, copy_trace_opt.kind);
    try std.testing.expectEqualStrings("false", copy_trace_opt.default_json);
    try std.testing.expectEqual(@as(usize, 0), copy_trace_opt.applies_to.len);

    const pp_opt = schema.find("prefill_precision") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.choice, pp_opt.kind);
    try std.testing.expectEqualStrings("\"auto\"", pp_opt.default_json);
    try std.testing.expectEqual(@as(usize, 3), pp_opt.choices.len);

    const kv_opt = schema.find("kv_cache") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.choice, kv_opt.kind);
    try std.testing.expectEqualStrings("\"auto\"", kv_opt.default_json);
    try std.testing.expectEqual(@as(usize, 2), kv_opt.choices.len);
    try std.testing.expectEqualStrings("auto", kv_opt.choices[0]);
    try std.testing.expectEqualStrings("bf16", kv_opt.choices[1]);

    const dp_opt = schema.find("decode_precision") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(os.OptionKind.choice, dp_opt.kind);
    try std.testing.expectEqualStrings("\"auto\"", dp_opt.default_json);
    try std.testing.expectEqual(@as(usize, 4), dp_opt.choices.len);

    // 3. Host-side validateOptionsJson agrees with direct open() refusal on unknown key, wrong type, invalid choice.
    try os.validateOptionsJson(alloc, &schema, "{\"route\":\"oq4e\",\"prefill_chunk\":2048,\"prefill_router\":\"int8\",\"draft_model\":\"../df2\",\"drafter_window\":512,\"prompt_logits_dump\":\"/tmp/kld.bin\",\"copy_trace\":true}", &diag);
    try std.testing.expectError(error.InvalidOptions, os.validateOptionsJson(alloc, &schema, "{\"bad_flag\":1}", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "bad_flag") != null);
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "prefill_chunk") != null);

    const eng = loadEngineV2();
    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var host_ctx: u8 = 0;
    const host: Host = .{
        .ctx = &host_ctx,
        .log = NoopHost.log,
        .wake = NoopHost.wake,
    };
    const open_300: [300]u8 = @splat('[');
    const close_300: [300]u8 = @splat(']');
    const bad_cases = [_]struct { json: []const u8, expect_key: []const u8, expect_allowed: []const u8, code: Verdict.Code = .unsupported }{
        .{ .json = "{\"unknown_knob\":true}", .expect_key = "unknown_knob", .expect_allowed = "prefill_chunk" },
        .{ .json = "{\"route\":\"invalid_route\"}", .expect_key = "route", .expect_allowed = "hint8" },
        .{ .json = "{\"prefill_chunk\":\"not_an_int\"}", .expect_key = "prefill_chunk", .expect_allowed = "at least 0" },
        .{ .json = "{\"prefill_router\":\"fp16\"}", .expect_key = "prefill_router", .expect_allowed = "bf16" },
        .{ .json = "{\"ple_mode\":\"mmap\"}", .expect_key = "ple_mode", .expect_allowed = "resident" },
        .{ .json = "{\"ple_cache_mb\":-1}", .expect_key = "ple_cache_mb", .expect_allowed = "at least 0" },
        .{ .json = "{\"draft_model\":123}", .expect_key = "draft_model", .expect_allowed = "path string" },
        .{ .json = "{\"drafter_window\":-1}", .expect_key = "drafter_window", .expect_allowed = "at least 0" },
        .{ .json = "{\"drafter_window\":\"512\"}", .expect_key = "drafter_window", .expect_allowed = "at least 0" },
        .{ .json = "{\"prompt_logits_dump\":\"\"}", .expect_key = "prompt_logits_dump", .expect_allowed = "non-empty" },
        .{ .json = "{\"copy_trace\":\"true\"}", .expect_key = "copy_trace", .expect_allowed = "true or false" },
        .{ .json = "{\"prefill_chunk\":[[1]]}", .expect_key = "prefill_chunk", .expect_allowed = "at least 0" },
        // #105: the refusal writes the value back, so a deep one must not end the process.
        .{ .json = "{\"prefill_chunk\":" ++ open_300 ++ "1" ++ close_300 ++ "}", .expect_key = "engine options", .expect_allowed = "nesting depth", .code = .failed },
    };
    for (bad_cases) |tc| {
        const o: Open = .{
            .model_dir = Str.of("/nonexistent/should-fail-before-weights"),
            .model_type = .{},
            .config_json = .{},
            .context = 1024,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = Str.of(tc.json),
            .host = &host,
        };
        var info: Info = undefined;
        var v: Verdict = .{};
        try std.testing.expectEqual(@as(?*anyopaque, null), eng.open.?(&o, &info, &v));
        try std.testing.expectEqual(tc.code, v.code);
        try std.testing.expect(std.mem.indexOf(u8, v.whySlice(), tc.expect_key) != null);
        try std.testing.expect(std.mem.indexOf(u8, v.whySlice(), tc.expect_allowed) != null);
    }
}

test "engine_entry: EOS token stops generation before emitting .tokens (matches quickengine/mlx-serve completion_tokens)" {
    var model_eos = [_]u32{ 248046, 248044 };
    var minfo: vtable_mod.QsModelInfo = .{};
    minfo.setEos(&model_eos);
    var dummy_rt: Qwen4EngineRuntime = .{
        .allocator = std.testing.allocator,
        .model_handle = undefined,
        .model_info = minfo,
        .host = undefined,
        .caps = .{},
    };
    var dummy_req: QueuedReq = .{
        .id = 1,
        .sink = undefined,
        .prompt = &.{},
        .end_tokens = &.{ 248046, 248044 },
        .max_tokens = 16,
        .sampling = .{},
        .cache = .{},
    };

    // Simulate decoding sequence ["Paris" (12345), <|im_end|> (248046)]:
    // Only non-EOS tokens may be emitted; EOS stops BEFORE emit so completion_tokens == 1 (not 2).
    const seq = [_]u32{ 12345, 248046 };
    var emitted: u32 = 0;
    var finish_reason: Reason = .length;
    for (seq) |tok| {
        if (dummy_rt.shouldStopBeforeEmit(&dummy_req, tok)) {
            finish_reason = .stop;
            break;
        }
        emitted += 1;
    }
    try std.testing.expectEqual(@as(u32, 1), emitted);
    try std.testing.expectEqual(Reason.stop, finish_reason);

    // Immediate EOS on step 0 emits 0 tokens and stops cleanly.
    try std.testing.expect(dummy_rt.shouldStopBeforeEmit(&dummy_req, 248046));
    try std.testing.expect(dummy_rt.shouldStopBeforeEmit(&dummy_req, 248044));
    try std.testing.expect(!dummy_rt.shouldStopBeforeEmit(&dummy_req, 12345));
}

test "engine_entry: computeLogprob returns exact log-softmax top-K logprobs matching quickengine" {
    const logits = [_]f32{ -1.5, 4.25, 11.75, 11.50, 0.0, 9.0 };
    var top_buf: [2]Bias = undefined;
    const lp = Qwen4EngineRuntime.computeLogprob(&logits, 2, &top_buf);
    try std.testing.expectEqual(@as(u32, 2), lp.token);
    const top = lp.topSlice();
    try std.testing.expectEqual(@as(usize, 2), top.len);
    try std.testing.expectEqual(@as(u32, 2), top[0].token);
    try std.testing.expectEqual(@as(u32, 3), top[1].token);
    // Logprob gap equals raw logit gap (`11.75 - 11.50 = 0.25`) and chosen logprob matches top[0].
    try std.testing.expectApproxEqAbs(lp.logprob, top[0].bias, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), top[0].bias - top[1].bias, 1e-5);
    try std.testing.expect(lp.logprob < 0.0);
}

test "engine_entry: sampleNextToken enforces top_k, min_p, top_p, and NaN safety when temperature > 0" {
    const logits = [_]f32{ -10.0, 10.0, 9.5, 5.0, std.math.nan(f32), 0.0 };
    var rng = std.Random.DefaultPrng.init(0x5eed1234);

    // top_k == 1 always selects the argmax (token 1), even at high temperature.
    for (0..64) |_| {
        const tok = Qwen4EngineRuntime.sampleNextTokenSlice(
            std.testing.allocator,
            &logits,
            .{ .temperature = 2.0, .top_k = 1 },
            &rng,
        );
        try std.testing.expectEqual(@as(u32, 1), tok);
    }

    // top_k == 2 restricts strictly to {1, 2} and hits both across samples.
    var seen_1 = false;
    var seen_2 = false;
    for (0..128) |_| {
        const tok = Qwen4EngineRuntime.sampleNextTokenSlice(
            std.testing.allocator,
            &logits,
            .{ .temperature = 1.0, .top_k = 2 },
            &rng,
        );
        try std.testing.expect(tok == 1 or tok == 2);
        if (tok == 1) seen_1 = true;
        if (tok == 2) seen_2 = true;
    }
    try std.testing.expect(seen_1 and seen_2);

    // min_p == 0.8 keeps only token 1 (`exp(-0.5) = 0.606 < 0.8`).
    for (0..64) |_| {
        const tok = Qwen4EngineRuntime.sampleNextTokenSlice(
            std.testing.allocator,
            &logits,
            .{ .temperature = 1.0, .min_p = 0.8 },
            &rng,
        );
        try std.testing.expectEqual(@as(u32, 1), tok);
    }

    // top_p == 0.5 keeps only token 1 (whose softmax mass > 0.62 > 0.5); top_p == 0.99 allows {1, 2} but never 0/3/4/5.
    for (0..64) |_| {
        const tok = Qwen4EngineRuntime.sampleNextTokenSlice(
            std.testing.allocator,
            &logits,
            .{ .temperature = 1.0, .top_p = 0.5 },
            &rng,
        );
        try std.testing.expectEqual(@as(u32, 1), tok);
    }
    for (0..128) |_| {
        const tok = Qwen4EngineRuntime.sampleNextTokenSlice(
            std.testing.allocator,
            &logits,
            .{ .temperature = 1.0, .top_p = 0.95 },
            &rng,
        );
        try std.testing.expect(tok == 1 or tok == 2);
    }

    // Blocking review #1: min_p == 1.0 returns argmax even at temperature = 2.0 (matches mlx-serve / mlx-lm).
    for (0..64) |_| {
        const tok = Qwen4EngineRuntime.sampleNextTokenSlice(
            std.testing.allocator,
            &logits,
            .{ .temperature = 2.0, .min_p = 1.0 },
            &rng,
        );
        try std.testing.expectEqual(@as(u32, 1), tok);
    }

    // Non-blocking review #8: +inf logits return the lowest-id +inf token (both greedy and T > 0);
    // all-NaN / all--inf bail to token 0.
    const pos_inf_logits = [_]f32{ 5.0, std.math.inf(f32), 100.0, std.math.inf(f32) };
    try std.testing.expectEqual(@as(u32, 1), Qwen4EngineRuntime.sampleNextTokenSlice(std.testing.allocator, &pos_inf_logits, .{ .temperature = 0.0 }, &rng));
    try std.testing.expectEqual(@as(u32, 1), Qwen4EngineRuntime.sampleNextTokenSlice(std.testing.allocator, &pos_inf_logits, .{ .temperature = 2.0, .top_p = 0.9 }, &rng));
    const all_bad = [_]f32{ std.math.nan(f32), -std.math.inf(f32) };
    try std.testing.expectEqual(@as(u32, 0), Qwen4EngineRuntime.sampleNextTokenSlice(std.testing.allocator, &all_bad, .{ .temperature = 1.0 }, &rng));

    // Non-blocking review #9: reusable SamplerScratch + fast two-tier top_p & O(N) top_k QuickSelect
    // match a brute-force full-sort reference token-for-token across peaked & flat distributions.
    var scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var big_logits: [2048]f32 = undefined;
    var gen = std.Random.DefaultPrng.init(0x70991234);
    for (&big_logits, 0..) |*v, idx| {
        // Peaked distribution: top 16 within [12, 15], rest spread down to -20.
        v.* = if (idx < 16) 12.0 + gen.random().float(f32) * 3.0 else -20.0 + gen.random().float(f32) * 20.0;
    }
    var flat_logits: [2048]f32 = undefined;
    for (&flat_logits) |*v| v.* = -0.2 + gen.random().float(f32) * 0.4;

    // Every token of the flat row is a candidate, and the buffer still has at most one entry for each token (#176).
    _ = Qwen4EngineRuntime.sampleNextTokenSliceWithScratch(std.testing.allocator, &scratch, &flat_logits, .{ .temperature = 1.0, .top_p = 0.99 }, &rng);
    try std.testing.expectEqual(flat_logits.len, scratch.cands.capacity);

    const bruteForce = struct {
        fn sample(alloc: std.mem.Allocator, raw: []const f32, s: Sampling, r: *std.Random.DefaultPrng) !u32 {
            var max_v: f32 = -std.math.inf(f32);
            var best_i: u32 = 0;
            for (raw, 0..) |v, i| if (!std.math.isNan(v) and v > max_v) {
                max_v = v;
                best_i = @intCast(i);
            };
            const temp = @as(f64, s.temperature);
            const tail_cut: f64 = if (s.top_k > 0 and s.top_k < raw.len) -std.math.inf(f64) else -80.0;
            var cs: std.ArrayList(Qwen4EngineRuntime.SamplerCand) = .empty;
            defer cs.deinit(alloc);
            for (raw, 0..) |v, i| {
                const sc = (@as(f64, v) - @as(f64, max_v)) / temp;
                if (sc < tail_cut and @as(u32, @intCast(i)) != best_i) continue;
                try cs.append(alloc, .{ .tok = @intCast(i), .logit = v, .weight = @exp(sc) });
            }
            std.mem.sort(Qwen4EngineRuntime.SamplerCand, cs.items, {}, Qwen4EngineRuntime.candBetter);
            var keep: usize = cs.items.len;
            if (s.top_k > 0 and s.top_k < raw.len) keep = @min(keep, @as(usize, @intCast(s.top_k)));
            var ws: std.ArrayList(f64) = .empty;
            defer ws.deinit(alloc);
            var tot: f64 = 0.0;
            for (cs.items[0..keep]) |c| {
                try ws.append(alloc, c.weight);
                tot += c.weight;
            }
            keep = qe_abi.sampler.keepCount(
                ws.items,
                tot,
                if (s.top_p > 0.0 and s.top_p < 1.0) s.top_p else 1.0,
                if (s.min_p > 0.0 and s.min_p < 1.0) s.min_p else 0.0,
            );
            var ssum: f64 = 0.0;
            for (ws.items[0..keep]) |w| ssum += w;
            const tgt = r.random().float(f64) * ssum;
            var acc: f64 = 0.0;
            for (cs.items[0..keep]) |c| {
                acc += c.weight;
                if (acc >= tgt) return c.tok;
            }
            return cs.items[keep - 1].tok;
        }
    }.sample;

    const cfgs = [_]Sampling{
        .{ .temperature = 1.0, .top_p = 0.95 },
        .{ .temperature = 1.0, .top_k = 20 },
        .{ .temperature = 1.0, .top_k = 40, .top_p = 0.9, .min_p = 0.02 },
    };
    for ([_][]const f32{ &big_logits, &flat_logits }) |arr| {
        for (cfgs) |cfg| {
            var r_fast = std.Random.DefaultPrng.init(0xc0ffee01);
            var r_ref = std.Random.DefaultPrng.init(0xc0ffee01);
            for (0..64) |_| {
                const got = Qwen4EngineRuntime.sampleNextTokenSliceWithScratch(std.testing.allocator, &scratch, arr, cfg, &r_fast);
                const exp = try bruteForce(std.testing.allocator, arr, cfg, &r_ref);
                try std.testing.expectEqual(exp, got);
            }
        }
    }
}

test "engine_entry (quicksilver#2237): top_p counts tokens that min_p drops, plain and DFlash2" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer scratch.deinit(alloc);

    // Exact #2237 distribution: probabilities 0.5, 0.3, 0.15, 0.05 (plus a negligible 5th token so
    // top_k=4 < n exercises both the top_k full-vocab and GPU Top-K paths).
    const row4 = [_]f32{ @log(@as(f32, 0.5)), @log(@as(f32, 0.3)), @log(@as(f32, 0.15)), @log(@as(f32, 0.05)) };
    const row5 = [_]f32{ row4[0], row4[1], row4[2], row4[3], -100.0 };
    const topk_ids = [_]i32{ 0, 1, 2, 3 };

    const Case = struct { top_p: f32, min_p: f32, keep: usize };
    const cases = [_]Case{
        // #2237: both top_p and min_p set -> keeps 3 tokens {0, 1, 2}, NOT 2.
        .{ .top_p = 0.82, .min_p = 0.2, .keep = 3 },
        // Only top_p set (unchanged): keeps 3 tokens {0, 1, 2}.
        .{ .top_p = 0.82, .min_p = 0.0, .keep = 3 },
        // Only min_p set (unchanged): 0.2 keeps 3 tokens {0, 1, 2}; 0.4 keeps 2 tokens {0, 1}.
        .{ .top_p = 1.0, .min_p = 0.2, .keep = 3 },
        .{ .top_p = 1.0, .min_p = 0.4, .keep = 2 },
        // Additional combined cases matching quickengine's #2237 test.
        .{ .top_p = 0.7, .min_p = 0.2, .keep = 2 },
        .{ .top_p = 0.99, .min_p = 0.2, .keep = 3 },
    };

    for (cases) |c| {
        // 1. Plain full-vocab without top_k (row4) and with top_k=4 (row5).
        for ([_]struct { logits: []const f32, top_k: u32 }{
            .{ .logits = &row4, .top_k = 0 },
            .{ .logits = &row5, .top_k = 4 },
        }) |arm| {
            const cfg: Sampling = .{ .temperature = 1.0, .top_k = arm.top_k, .top_p = c.top_p, .min_p = c.min_p };
            const dist = Qwen4EngineRuntime.buildFilteredRowDist(alloc, &scratch, arm.logits, cfg);
            try testing.expect(dist == .sparse);
            try testing.expectEqual(c.keep, dist.sparse.items.len);
            for (0..4) |t| {
                const p = dist.probOf(@intCast(t));
                if (t < c.keep) {
                    try testing.expect(p > 0.0);
                } else {
                    try testing.expectEqual(@as(f64, 0.0), p);
                }
            }
        }

        // 2. Plain GPU Top-K path (top_k=4).
        const topk_cfg: Sampling = .{ .temperature = 1.0, .top_k = 4, .top_p = c.top_p, .min_p = c.min_p };
        const topk_dist = Qwen4EngineRuntime.buildFilteredRowDistFromTopK(alloc, &scratch, &row4, &topk_ids, topk_cfg);
        try testing.expect(topk_dist == .sparse);
        try testing.expectEqual(c.keep, topk_dist.sparse.items.len);
    }

    // top_k=2 cuts before top_p: 0.5 / (0.5 + 0.3) = 0.625 >= 0.6 -> keeps 1 token.
    {
        const cut_cfg: Sampling = .{ .temperature = 1.0, .top_k = 2, .top_p = 0.6, .min_p = 0.2 };
        const d_full = Qwen4EngineRuntime.buildFilteredRowDist(alloc, &scratch, &row4, cut_cfg);
        try testing.expect(d_full == .sparse);
        try testing.expectEqual(@as(usize, 1), d_full.sparse.items.len);
        const d_topk = Qwen4EngineRuntime.buildFilteredRowDistFromTopK(alloc, &scratch, row4[0..2], topk_ids[0..2], cut_cfg);
        try testing.expect(d_topk == .sparse);
        try testing.expectEqual(@as(usize, 1), d_topk.sparse.items.len);
    }

    // 3. End-to-end sampling without DFlash2 (plain full + plain Top-K) and WITH DFlash2
    //    (verifyTreeStochasticLazy full + Top-K) on the #2237 example: token 2 (p=0.15/0.95)
    //    MUST be drawn/accepted, while token 3 (p=0.0) is NEVER drawn/accepted.
    const both_cfg_full: Sampling = .{ .temperature = 1.0, .top_k = 0, .top_p = 0.82, .min_p = 0.2 };
    const both_cfg_topk: Sampling = .{ .temperature = 1.0, .top_k = 4, .top_p = 0.82, .min_p = 0.2 };
    {
        var rng_full = std.Random.DefaultPrng.init(0x2237_0001);
        var rng_topk = std.Random.DefaultPrng.init(0x2237_0002);
        var saw_2_full = false;
        var saw_2_topk = false;
        for (0..256) |_| {
            const tf = Qwen4EngineRuntime.sampleNextTokenSliceWithScratch(alloc, &scratch, &row4, both_cfg_full, &rng_full);
            try testing.expect(tf <= 2);
            if (tf == 2) saw_2_full = true;

            const tk = Qwen4EngineRuntime.sampleNextTokenTopKWithScratch(alloc, &scratch, &row4, &topk_ids, both_cfg_topk, &rng_topk);
            try testing.expect(tk <= 2);
            if (tk == 2) saw_2_topk = true;
        }
        try testing.expect(saw_2_full);
        try testing.expect(saw_2_topk);
    }

    // DFlash2 lazy tree verify: root(0) -> draft child token 2. Under the old min_p-first bug,
    // token 2 had prob 0.0 and was never accepted; with keepCount it is accepted with p = 0.15/0.95.
    var pr: spec_decode.PackedRound = .{ .round = 1, .tree = .{}, .len = 2 };
    pr.tree.len = 2;
    pr.tree.nodes[0] = .{ .token_id = 0, .parent = null, .depth = 0 };
    pr.tree.nodes[1] = .{ .token_id = 2, .parent = 0, .depth = 1 };
    pr.tokens_u32[0] = 0;
    pr.tokens_u32[1] = 2;

    const full_views = [_]?[]const f32{ &row4, &row4 };
    const topk_vals_2rows = [_]f32{ row4[0], row4[1], row4[2], row4[3], row4[0], row4[1], row4[2], row4[3] };
    const topk_ids_2rows = [_]i32{ 0, 1, 2, 3, 0, 1, 2, 3 };
    const topk_src: Qwen4EngineRuntime.RowLogitSource = .{ .topk = .{
        .k = 4,
        .vals = &topk_vals_2rows,
        .ids = &topk_ids_2rows,
    } };

    // Check #2237 (both), top_p-only, and min_p-only through DFlash2 verify.
    for ([_]struct { cfg_full: Sampling, cfg_topk: Sampling, expect_accept_2: bool }{
        .{ .cfg_full = both_cfg_full, .cfg_topk = both_cfg_topk, .expect_accept_2 = true },
        .{ .cfg_full = .{ .temperature = 1.0, .top_p = 0.82, .min_p = 0.0 }, .cfg_topk = .{ .temperature = 1.0, .top_k = 4, .top_p = 0.82, .min_p = 0.0 }, .expect_accept_2 = true },
        .{ .cfg_full = .{ .temperature = 1.0, .top_p = 1.0, .min_p = 0.2 }, .cfg_topk = .{ .temperature = 1.0, .top_k = 4, .top_p = 1.0, .min_p = 0.2 }, .expect_accept_2 = true },
        .{ .cfg_full = .{ .temperature = 1.0, .top_p = 1.0, .min_p = 0.4 }, .cfg_topk = .{ .temperature = 1.0, .top_k = 4, .top_p = 1.0, .min_p = 0.4 }, .expect_accept_2 = false },
    }) |arm| {
        var accepted_full: usize = 0;
        var accepted_topk: usize = 0;
        for (1..257) |ri| {
            pr.round = @intCast(ri);
            const vf = Qwen4EngineRuntime.verifyTreeStochasticLazy(alloc, &scratch, &pr, &full_views, arm.cfg_full, 0x2237_beef, &.{}, null, 0.0);
            try testing.expect(vf.raw.emitted_tokens[0] <= 2);
            if (vf.raw.emitted_tokens[0] == 2) accepted_full += 1;

            const vt = Qwen4EngineRuntime.verifyTreeStochasticLazyFromSource(alloc, &scratch, &pr, topk_src, arm.cfg_topk, 0x2237_beef, &.{}, null, 0.0);
            try testing.expect(vt.raw.emitted_tokens[0] <= 2);
            if (vt.raw.emitted_tokens[0] == 2) accepted_topk += 1;
        }
        if (arm.expect_accept_2) {
            try testing.expect(accepted_full > 0);
            try testing.expectEqual(accepted_full, accepted_topk);
        } else {
            try testing.expectEqual(@as(usize, 0), accepted_full);
            try testing.expectEqual(@as(usize, 0), accepted_topk);
        }
    }
}

test "engine_entry (quicksilver#2237): full-vocab and GPU Top-K filters match quickengine sampler across randomized + border grid" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var q4_scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer q4_scratch.deinit(alloc);
    var topk_scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer topk_scratch.deinit(alloc);
    var qe_scratch: qe_abi.sampler.SamplerScratch = .{};
    defer qe_scratch.deinit(alloc);

    const N = 96;
    const Fixture = struct {
        name: []const u8,
        logits: [N]f32,
    };

    var fixtures: [6]Fixture = undefined;

    // 1. Randomized peaked + heavy sub-fast-cut tail (<-10, <-20, <-50).
    {
        var prng = std.Random.DefaultPrng.init(0x2237_a001);
        fixtures[0].name = "rand_peaked_heavy_tail";
        for (&fixtures[0].logits, 0..) |*v, i| {
            v.* = if (i < 6)
                8.0 + prng.random().float(f32) * 3.0
            else if (i < 24)
                -2.0 + prng.random().float(f32) * 6.0
            else if (i < 64)
                -10.5 - prng.random().float(f32) * 8.0
            else
                -25.0 - prng.random().float(f32) * 45.0;
        }
    }

    // 2. Randomized spread distribution.
    {
        var prng = std.Random.DefaultPrng.init(0x2237_a002);
        fixtures[1].name = "rand_spread";
        for (&fixtures[1].logits) |*v| {
            v.* = -3.0 + prng.random().float(f32) * 6.0;
        }
    }

    // 3. Exact ties across top_k, top_p, and min_p borders + tail below cut.
    {
        fixtures[2].name = "ties_and_tail";
        for (&fixtures[2].logits, 0..) |*v, i| {
            v.* = if (i < 3)
                5.0
            else if (i < 8)
                5.0 + @log(@as(f32, 0.2))
            else if (i < 16)
                5.0 + @log(@as(f32, 0.05))
            else if (i < 48)
                -6.0
            else
                -60.0;
        }
    }

    // 4. Cumulative sum right at top_p = 0.5 and 0.82, plus tail below collect_cut.
    {
        fixtures[3].name = "exact_top_p_borders";
        // Top 4 weights sum to 2.0 (probs 0.5, 0.3, 0.15, 0.05) -> cum(1)=0.5, cum(2)=0.8, cum(3)=0.95;
        // remaining 92 tokens sit deep in the tail below -10 and -40.
        fixtures[3].logits[0] = @log(@as(f32, 0.5));
        fixtures[3].logits[1] = @log(@as(f32, 0.3));
        fixtures[3].logits[2] = @log(@as(f32, 0.15));
        fixtures[3].logits[3] = @log(@as(f32, 0.05));
        for (4..N) |i| {
            fixtures[3].logits[i] = if (i < 40) -11.5 else -50.0;
        }
    }

    // 5. Weights right at min_p = 0.2 and 0.05 (exact and +/- 1 ULP neighbors) + tail below -10.
    {
        fixtures[4].name = "exact_min_p_borders";
        const l02: f32 = @log(@as(f32, 0.2));
        const l005: f32 = @log(@as(f32, 0.05));
        fixtures[4].logits[0] = 0.0;
        fixtures[4].logits[1] = std.math.nextAfter(f32, l02, std.math.inf(f32));
        fixtures[4].logits[2] = l02;
        fixtures[4].logits[3] = std.math.nextAfter(f32, l02, -std.math.inf(f32));
        fixtures[4].logits[4] = std.math.nextAfter(f32, l005, std.math.inf(f32));
        fixtures[4].logits[5] = l005;
        fixtures[4].logits[6] = std.math.nextAfter(f32, l005, -std.math.inf(f32));
        for (7..N) |i| {
            fixtures[4].logits[i] = -10.01 - @as(f32, @floatFromInt(i - 7)) * 0.5;
        }
    }

    // 6. Mass right around the fast_cut (-10.0) early-exit boundary (forces fast_tier fallback vs hit).
    {
        fixtures[5].name = "fast_cut_tail_mass";
        fixtures[5].logits[0] = 0.0;
        fixtures[5].logits[1] = -9.99;
        for (2..N) |i| {
            fixtures[5].logits[i] = -10.01;
        }
    }

    const top_ks = [_]u32{ 0, 1, 4, 64 };
    const top_ps = [_]f32{ 1.0, 0.82, 0.5 };
    const min_ps = [_]f32{ 0.0, 0.05, 0.2 };
    const temps = [_]f32{ 1.0, 0.7 };

    for (fixtures) |fx| {
        // Pre-sort all N tokens descending with lowest-ID tie break (identical to GPU Top-K output).
        var sorted_all: [N]Qwen4EngineRuntime.SamplerCand = undefined;
        for (fx.logits, 0..) |v, i| {
            sorted_all[i] = .{ .tok = @intCast(i), .logit = v, .weight = 0.0 };
        }
        std.mem.sort(Qwen4EngineRuntime.SamplerCand, &sorted_all, {}, Qwen4EngineRuntime.candBetter);
        var topk_vals: [N]f32 = undefined;
        var topk_ids: [N]i32 = undefined;
        for (sorted_all, 0..) |c, i| {
            topk_vals[i] = c.logit;
            topk_ids[i] = @intCast(c.tok);
        }

        for (temps) |temp| {
            for (top_ks) |tk| {
                for (top_ps) |tp| {
                    for (min_ps) |mp| {
                        const cfg: Sampling = .{
                            .temperature = temp,
                            .top_k = tk,
                            .top_p = tp,
                            .min_p = mp,
                        };
                        errdefer std.debug.print(
                            "mismatch fixture={s} T={d} top_k={d} top_p={d} min_p={d}\n",
                            .{ fx.name, temp, tk, tp, mp },
                        );

                        const q4_full = Qwen4EngineRuntime.buildFilteredRowDist(alloc, &q4_scratch, &fx.logits, cfg);

                        // Unfiltered cell (top_k=0, top_p=1.0, min_p=0.0): compare against exact f64 softmax.
                        if (tk == 0 and tp >= 1.0 and mp <= 0.0) {
                            try testing.expect(q4_full == .unfiltered);
                            const max_v = sorted_all[0].logit;
                            var sum: f64 = 0.0;
                            for (fx.logits) |v| {
                                const sd = (@as(f64, v) - @as(f64, max_v)) / @as(f64, temp);
                                if (sd > -80.0) sum += @exp(sd);
                            }
                            for (fx.logits, 0..) |v, i| {
                                const sd = (@as(f64, v) - @as(f64, max_v)) / @as(f64, temp);
                                const want_p = if (sd > -80.0) @exp(sd) / sum else 0.0;
                                try testing.expectApproxEqAbs(want_p, q4_full.probOf(@intCast(i)), 1e-12);
                            }
                            continue;
                        }

                        // All filtered cells: invoke quickengine's own sampler to populate qe_scratch.
                        var qe_rng = qe_abi.sampler.Philox4x32.init(0x2237);
                        _ = try qe_abi.sampler.sample(alloc, &fx.logits, cfg, &qe_rng, &qe_scratch);
                        const qe_cands = qe_scratch.candidates.items;
                        const qe_probs = qe_scratch.probs.items;
                        try testing.expectEqual(qe_cands.len, qe_probs.len);
                        try testing.expect(qe_cands.len >= 1);

                        // Verify full-vocab path matches quickengine's kept set & probabilities.
                        switch (q4_full) {
                            .greedy => |best| {
                                try testing.expectEqual(@as(usize, 1), qe_cands.len);
                                try testing.expectEqual(qe_cands[0].token, best);
                                try testing.expectApproxEqAbs(@as(f64, 1.0), qe_probs[0], 1e-12);
                            },
                            .sparse => |sp| {
                                try testing.expectEqual(qe_cands.len, sp.items.len);
                                for (qe_cands, qe_probs, sp.items) |qc, qp, sc| {
                                    try testing.expectEqual(qc.token, sc.tok);
                                    try testing.expectApproxEqAbs(qp, sc.weight / sp.total_w, 1e-12);
                                }
                            },
                            .unfiltered => return error.TestUnexpectedResult,
                        }

                        // Verify GPU Top-K path matches quickengine AND full-vocab for every top_k > 0.
                        if (tk > 0) {
                            const k_slice: usize = @intCast(tk);
                            const q4_topk = Qwen4EngineRuntime.buildFilteredRowDistFromTopK(
                                alloc,
                                &topk_scratch,
                                topk_vals[0..k_slice],
                                topk_ids[0..k_slice],
                                cfg,
                            );
                            switch (q4_topk) {
                                .greedy => |best| {
                                    try testing.expectEqual(@as(usize, 1), qe_cands.len);
                                    try testing.expectEqual(qe_cands[0].token, best);
                                },
                                .sparse => |sp| {
                                    try testing.expectEqual(qe_cands.len, sp.items.len);
                                    for (qe_cands, qe_probs, sp.items) |qc, qp, sc| {
                                        try testing.expectEqual(qc.token, sc.tok);
                                        try testing.expectApproxEqAbs(qp, sc.weight / sp.total_w, 1e-12);
                                    }
                                },
                                .unfiltered => return error.TestUnexpectedResult,
                            }
                            for (0..N) |tok| {
                                try testing.expectApproxEqAbs(q4_full.probOf(@intCast(tok)), q4_topk.probOf(@intCast(tok)), 1e-15);
                            }
                        }
                    }
                }
            }
        }
    }
}

test "engine_entry (#2252): greedy temperature floor matches qslifecycle.isGreedyTemperature across sampler and MTP use_spec" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const logits = [_]f32{ 1.0, 0.999 };
    const topk_vals = [_]f32{ 1.0, 0.999 };
    const topk_ids = [_]i32{ 0, 1 };

    // 1. T = 0.005 (< 0.01) is greedy: argmax (token 0) for every seed on full-vocab and Top-K paths.
    const cfg_below: Sampling = .{ .temperature = 0.005 };
    const cfg_below_topk: Sampling = .{ .temperature = 0.005, .top_k = 2 };
    var topk_scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer topk_scratch.deinit(alloc);
    for (0..64) |seed| {
        var rng = std.Random.DefaultPrng.init(@intCast(seed + 1));
        const tok_full = Qwen4EngineRuntime.sampleNextTokenSlice(alloc, &logits, cfg_below, &rng);
        try testing.expectEqual(@as(u32, 0), tok_full);
        const dist_topk = Qwen4EngineRuntime.buildFilteredRowDistFromTopK(alloc, &topk_scratch, &topk_vals, &topk_ids, cfg_below_topk);
        switch (dist_topk) {
            .greedy => |best| try testing.expectEqual(@as(u32, 0), best),
            else => return error.TestUnexpectedResult,
        }
    }

    // 2. T = 0.01 is at/above the floor: still samples stochastically (both tokens drawn across seeds).
    const cfg_at: Sampling = .{ .temperature = 0.01 };
    var seen0 = false;
    var seen1 = false;
    for (0..64) |seed| {
        var rng = std.Random.DefaultPrng.init(@intCast(seed + 1));
        const tok = Qwen4EngineRuntime.sampleNextTokenSlice(alloc, &logits, cfg_at, &rng);
        if (tok == 0) seen0 = true else if (tok == 1) seen1 = true;
    }
    try testing.expect(seen0 and seen1);

    // 3. Predicates and MTP-capable request drafting gate (`use_spec` with `has_df2_tree == false`).
    try testing.expect(Qwen4EngineRuntime.isPureGreedy(cfg_below));
    try testing.expect(!Qwen4EngineRuntime.isPureGreedy(cfg_at));
    try testing.expect(Qwen4EngineRuntime.isGreedySampling(cfg_below));
    try testing.expect(!Qwen4EngineRuntime.isGreedySampling(cfg_at));
    try testing.expect(!Qwen4EngineRuntime.usesGpuTopK(.{ .temperature = 0.005, .top_k = 4 }, 1024));
    try testing.expectEqual(@as(?u32, 1), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.005, .top_k = 4 }, 0, 1024));
    try testing.expectEqual(@as(?u32, 4), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.01, .top_k = 4 }, 0, 1024));
    const card_k20: Sampling = .{ .temperature = 0.7, .top_k = 20, .top_p = 0.8, .min_p = 0.05 };
    const full_vocab_k0: Sampling = .{ .temperature = 0.7, .top_k = 0, .top_p = 0.9 };
    const wide_k65: Sampling = .{ .temperature = 0.7, .top_k = 65, .top_p = 0.9 };
    const metal_mtp_card = Qwen4EngineRuntime.supportsStochasticSpec(true, false, card_k20, 248320);
    const metal_mtp_full = Qwen4EngineRuntime.supportsStochasticSpec(true, false, full_vocab_k0, 248320);
    const metal_mtp_wide = Qwen4EngineRuntime.supportsStochasticSpec(true, false, wide_k65, 248320);
    const metal_df2_full = Qwen4EngineRuntime.supportsStochasticSpec(true, true, full_vocab_k0, 248320);
    const rdna_mtp_card = Qwen4EngineRuntime.supportsStochasticSpec(false, false, card_k20, 248320);

    try testing.expect(metal_mtp_card);
    try testing.expect(!metal_mtp_full);
    try testing.expect(!metal_mtp_wide);
    try testing.expect(metal_df2_full);
    try testing.expect(!rdna_mtp_card);

    // Greedy works on both Metal and AMD (`rdna_gguf`); card MTP works only on Metal GPU Top-K;
    // AMD (`rdna_gguf`) card and unmeasured full-vocab linear MTP stay plain.
    try testing.expect(Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, false, cfg_below, 0));
    try testing.expect(Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, metal_mtp_card, card_k20, 0));
    try testing.expect(!Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, rdna_mtp_card, card_k20, 0));
    try testing.expect(!Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, metal_mtp_full, full_vocab_k0, 0));
    try testing.expect(!Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, metal_mtp_wide, wide_k65, 0));
    try testing.expect(Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, metal_df2_full, full_vocab_k0, 0));
    try testing.expect(!Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, false, cfg_at, 0));
    try testing.expect(!Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, true, .{ .temperature = std.math.nan(f32) }, 0));
    try testing.expect(!Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, true, .{ .temperature = 0.7, .top_k = 20, .repeat_penalty = 1.1 }, 0));
    try testing.expect(!Qwen4EngineRuntime.shouldUseSpec(false, false, true, 4, true, card_k20, 1));
    try testing.expect(!Qwen4EngineRuntime.shouldUseSpec(true, false, true, 4, true, card_k20, 0));
}

test "engine_entry: verifyTreeStochasticLazy is unbiased across T=0.7/top_p=0.9/top_k=4, T=1.0 unfiltered, and flat dist; biased mutant fails" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer scratch.deinit(alloc);

    // Branching 4-node tree: root(0)->child1(tok=1), root(0)->child2(tok=2), child1->grandchild(tok=3).
    var pr: spec_decode.PackedRound = .{
        .round = 1,
        .tree = .{},
        .len = 4,
    };
    pr.tree.len = 4;
    pr.tree.nodes[0] = .{ .token_id = 0, .parent = null, .depth = 0 };
    pr.tree.nodes[1] = .{ .token_id = 1, .parent = 0, .depth = 1 };
    pr.tree.nodes[2] = .{ .token_id = 2, .parent = 0, .depth = 1 };
    pr.tree.nodes[3] = .{ .token_id = 3, .parent = 1, .depth = 2 };
    pr.tokens_u32[0] = 0;
    pr.tokens_u32[1] = 1;
    pr.tokens_u32[2] = 2;
    pr.tokens_u32[3] = 3;

    const Case = struct {
        logits: [8]f32,
        sampling: Sampling,
    };
    const cases = [_]Case{
        // Filtered T=0.7, top_p=0.9, top_k=4
        .{ .logits = .{ 0.1, 2.2, 1.8, 1.1, 0.7, -0.5, -1.2, -2.0 }, .sampling = .{ .temperature = 0.7, .top_p = 0.9, .top_k = 4 } },
        // Unfiltered T=1.0
        .{ .logits = .{ 0.4, 1.5, 1.2, 0.9, 0.5, 0.2, -0.1, -0.4 }, .sampling = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0 } },
        // Very flat distribution
        .{ .logits = .{ 0.00, 0.03, 0.02, 0.01, -0.01, -0.02, -0.03, 0.00 }, .sampling = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0 } },
    };

    const n_draws: usize = 20000;
    for (cases) |c| {
        const dist = Qwen4EngineRuntime.buildFilteredRowDist(alloc, &scratch, &c.logits, c.sampling);
        var exp_p: [8]f64 = @splat(0.0);
        for (0..8) |t| exp_p[t] = dist.probOf(@intCast(t));

        const views = [_]?[]const f32{
            &c.logits,
            &c.logits,
            &c.logits,
            &c.logits,
        };

        var counts_unbiased: [8]u64 = @splat(0);
        var counts_mutant: [8]u64 = @splat(0);
        for (1..n_draws + 1) |ri| {
            pr.round = @intCast(ri);
            const v_ok = Qwen4EngineRuntime.verifyTreeStochasticLazy(
                alloc,
                &scratch,
                &pr,
                &views,
                c.sampling,
                0x5eed1234,
                &.{},
                16,
                0.0,
            );
            counts_unbiased[v_ok.emitted[0]] += 1;

            const v_mut = Qwen4EngineRuntime.verifyTreeStochasticLazy(
                alloc,
                &scratch,
                &pr,
                &views,
                c.sampling,
                0x5eed1234,
                &.{},
                16,
                0.20,
            );
            counts_mutant[v_mut.emitted[0]] += 1;
        }

        // Exact TVD + Pearson chi-squared check for unbiased verifier vs exact target distribution.
        var tvd_ok: f64 = 0.0;
        var tvd_mut: f64 = 0.0;
        var chi2_ok: f64 = 0.0;
        for (0..8) |t| {
            const obs_ok = @as(f64, @floatFromInt(counts_unbiased[t])) / @as(f64, @floatFromInt(n_draws));
            const obs_mut = @as(f64, @floatFromInt(counts_mutant[t])) / @as(f64, @floatFromInt(n_draws));
            tvd_ok += 0.5 * @abs(obs_ok - exp_p[t]);
            tvd_mut += 0.5 * @abs(obs_mut - exp_p[t]);
            if (exp_p[t] > 1e-6) {
                const exp_cnt = exp_p[t] * @as(f64, @floatFromInt(n_draws));
                const diff = @as(f64, @floatFromInt(counts_unbiased[t])) - exp_cnt;
                chi2_ok += (diff * diff) / exp_cnt;
            } else {
                try testing.expectEqual(@as(u64, 0), counts_unbiased[t]);
            }
        }
        try testing.expect(tvd_ok < 0.015);
        try testing.expect(chi2_ok < 30.0); // df <= 7, p > 1e-4
        // Negative mutant MUST deviate strongly from the exact target distribution.
        try testing.expect(tvd_mut > 0.05);
    }
}

test "engine_entry: verifyTreeStochasticLazy is deterministic per seed and never touches rejected branch rows" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer scratch.deinit(alloc);

    var pr: spec_decode.PackedRound = .{ .round = 7, .tree = .{}, .len = 3 };
    pr.tree.len = 3;
    pr.tree.nodes[0] = .{ .token_id = 0, .parent = null, .depth = 0 };
    pr.tree.nodes[1] = .{ .token_id = 1, .parent = 0, .depth = 1 };
    pr.tree.nodes[2] = .{ .token_id = 2, .parent = 0, .depth = 1 };
    pr.tokens_u32[0] = 0;
    pr.tokens_u32[1] = 1;
    pr.tokens_u32[2] = 2;

    // Root puts 100% probability on token 3 (neither child 1 nor child 2 can ever be accepted).
    const root_logits = [_]f32{ -100.0, -100.0, -100.0, 20.0 };
    // Poison/null views on nodes 1 & 2: must NEVER be dereferenced because root rejects both children.
    const views = [_]?[]const f32{
        &root_logits,
        null,
        null,
    };
    const samp: Sampling = .{ .temperature = 0.7, .top_p = 0.9, .top_k = 20, .seed = 1234, .seeded = true };
    const v1 = Qwen4EngineRuntime.verifyTreeStochasticLazy(alloc, &scratch, &pr, &views, samp, 1234, &.{}, 16, 0.0);
    const v2 = Qwen4EngineRuntime.verifyTreeStochasticLazy(alloc, &scratch, &pr, &views, samp, 1234, &.{}, 16, 0.0);
    try testing.expectEqual(@as(u32, 0), v1.accepted);
    try testing.expectEqual(@as(u32, 3), v1.bonus_token);
    try testing.expectEqual(v1.accepted, v2.accepted);
    try testing.expectEqual(v1.bonus_token, v2.bonus_token);
    try testing.expectEqualSlices(u32, v1.emitted[0..v1.emitted_len], v2.emitted[0..v2.emitted_len]);
}

test "engine_entry: [review-fix] cancel and close signal a running request popped from queue (N1)" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const DummySink = struct {
        fn event(_: *anyopaque, _: u64, _: *const Event) callconv(.c) Action {
            return .go;
        }
    };
    var dummy_ctx: u8 = 0;
    var dummy_handle: u8 = 0;
    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = @ptrCast(&dummy_handle),
        .model_info = .{},
        .host = .{
            .ctx = @ptrCast(&dummy_ctx),
            .log = DummyHost.log,
            .wake = DummyHost.wake,
        },
        .caps = .{},
    };
    defer {
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
    }

    var running_req: QueuedReq = .{
        .id = 42,
        .sink = .{ .ctx = @ptrCast(&dummy_ctx), .event = DummySink.event },
        .prompt = &.{},
        .end_tokens = &.{},
        .max_tokens = 16,
        .sampling = .{},
        .cache = .{},
        .owns_allocations = false,
    };
    var queued_req: QueuedReq = .{
        .id = 99,
        .sink = .{ .ctx = @ptrCast(&dummy_ctx), .event = DummySink.event },
        .prompt = &.{},
        .end_tokens = &.{},
        .max_tokens = 16,
        .sampling = .{},
        .cache = .{},
        .owns_allocations = false,
    };
    try rt.inbox_submit.append(alloc, &queued_req);
    try rt.live_reqs.append(alloc, &queued_req);
    try rt.live_reqs.append(alloc, &running_req);

    // Simulate workerMain having popped `running_req` out of `inbox_submit` into an active lane.
    rt.running_cnt = 1;

    // Cancelling the running request ID must flip its atomic flag (and leave unrelated queued req intact).
    rt.cancel(42);
    try testing.expect(running_req.cancelled.load(.acquire));
    try testing.expect(!queued_req.cancelled.load(.acquire));

    // Verify a decode loop observing `cancelled` stops within 1 round after `rt.cancel(42)`.
    running_req.cancelled.store(false, .release);
    var rounds_executed: u32 = 0;
    var finish_reason: Reason = .length;
    var step: u32 = 0;
    while (step < running_req.max_tokens) : (step += 1) {
        if (running_req.cancelled.load(.acquire)) {
            finish_reason = .cancelled;
            break;
        }
        rounds_executed += 1;
        if (rounds_executed == 1) rt.cancel(42);
    }
    try testing.expectEqual(@as(u32, 1), rounds_executed);
    try testing.expectEqual(Reason.cancelled, finish_reason);

    // Close cancellation path must cancel BOTH running and queued requests.
    running_req.cancelled.store(false, .release);
    rt.refuseNewWork();
    try testing.expect(running_req.cancelled.load(.acquire));
    try testing.expect(queued_req.cancelled.load(.acquire));
}

test "engine_entry: red-first suppress mask blocks reserved & padding rows and combines with host mask on every host path" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer scratch.deinit(alloc);

    // Small invented 24-token vocabulary:
    //   12 = reserved special, 14 = media placeholder, 20..23 = padding rows,
    //   3 = host-disallowed (constrained output), 5 = jointly allowed valid token, 6 = 2nd valid token.
    var model_mask: [24]bool = @splat(false);
    model_mask[12] = true;
    model_mask[14] = true;
    for (20..24) |p| model_mask[p] = true;

    var host_mask: [24]bool = @splat(false);
    host_mask[3] = true;

    var logits: [24]f32 = @splat(-20.0);
    logits[12] = 100.0; // reserved special gets highest score
    logits[23] = 99.0; // padding row gets 2nd highest score
    logits[3] = 98.0; // host constrained-out token gets 3rd highest score
    logits[5] = 4.0; // valid allowed token
    logits[6] = 3.5; // 2nd valid allowed token

    var rng = std.Random.DefaultPrng.init(0x19a5c0de);

    // 1. Red-first baseline: WITHOUT masks, reserved token 12 wins greedy & sampled.
    try testing.expectEqual(@as(u32, 12), Qwen4EngineRuntime.sampleNextTokenSliceWithMasks(
        alloc,
        &scratch,
        &logits,
        .{ .temperature = 0.0 },
        .{},
        &rng,
    ));

    // 2. Model mask alone blocks reserved (12) and padding (23) -> host-disallowed token 3 wins.
    const model_only: suppress.SuppressMaskPair = .{ .model = &model_mask };
    try testing.expectEqual(@as(u32, 3), Qwen4EngineRuntime.sampleNextTokenSliceWithMasks(
        alloc,
        &scratch,
        &logits,
        .{ .temperature = 0.0 },
        model_only,
        &rng,
    ));

    // 3. Combined (model || host) blocks 12, 23, AND 3 -> ONLY {5, 6} can ever emerge across ALL host modes!
    const combined: suppress.SuppressMaskPair = .{ .model = &model_mask, .host = &host_mask };
    try testing.expectEqual(@as(u32, 5), Qwen4EngineRuntime.sampleNextTokenSliceWithMasks(
        alloc,
        &scratch,
        &logits,
        .{ .temperature = 0.0 },
        combined,
        &rng,
    ));
    const sampled_cfgs = [_]Sampling{
        .{ .temperature = 2.0 }, // unfiltered high-T
        .{ .temperature = 2.0, .top_k = 4 },
        .{ .temperature = 2.0, .top_p = 0.99 },
        .{ .temperature = 2.0, .top_k = 8, .top_p = 0.95, .min_p = 0.01 },
    };
    for (sampled_cfgs) |scfg| {
        for (0..128) |_| {
            const tok = Qwen4EngineRuntime.sampleNextTokenSliceWithMasks(alloc, &scratch, &logits, scfg, combined, &rng);
            try testing.expect(!model_mask[tok] and !host_mask[tok]);
            try testing.expect(tok == 5 or tok == 6);
        }
    }

    // 4. Host TopK sampler (`sampleNextTokenTopKWithMasks`): even if raw top-K input contains
    //    reserved/padding/host-disallowed tokens at the front, NONE of them may be selected.
    const tk_vals = [_]f32{ 100.0, 99.0, 98.0, 4.0, 3.5 };
    const tk_ids = [_]i32{ 12, 23, 3, 5, 6 };
    try testing.expectEqual(@as(u32, 12), Qwen4EngineRuntime.sampleNextTokenTopKWithMasks(
        alloc,
        &scratch,
        &tk_vals,
        &tk_ids,
        .{ .temperature = 0.0 },
        .{},
        &rng,
    ));
    for (0..128) |_| {
        const tok = Qwen4EngineRuntime.sampleNextTokenTopKWithMasks(
            alloc,
            &scratch,
            &tk_vals,
            &tk_ids,
            .{ .temperature = 2.0, .top_k = 5, .top_p = 0.99 },
            combined,
            &rng,
        );
        try testing.expect(!model_mask[tok] and !host_mask[tok]);
        try testing.expect(tok == 5 or tok == 6);
    }

    // 5. Stochastic speculative tree verify (`.full` AND `.topk`): drafted reserved/padding/host-disallowed
    //    children MUST have prob 0 (never accepted!) and bonus token MUST be jointly allowed ({5, 6}).
    var pr: spec_decode.PackedRound = .{ .round = 1, .tree = .{}, .len = 4 };
    pr.tree.len = 4;
    pr.tree.nodes[0] = .{ .token_id = 1, .parent = null, .depth = 0 };
    pr.tree.nodes[1] = .{ .token_id = 12, .parent = 0, .depth = 1 }; // reserved
    pr.tree.nodes[2] = .{ .token_id = 23, .parent = 0, .depth = 1 }; // padding
    pr.tree.nodes[3] = .{ .token_id = 3, .parent = 0, .depth = 1 }; // host-disallowed
    pr.tokens_u32[0] = 1;
    pr.tokens_u32[1] = 12;
    pr.tokens_u32[2] = 23;
    pr.tokens_u32[3] = 3;

    const full_views = [_]?[]const f32{
        &logits,
        &logits,
        &logits,
        &logits,
    };
    const tk_rows_v = [_]f32{
        100.0, 99.0, 98.0, 4.0, 3.5,
        100.0, 99.0, 98.0, 4.0, 3.5,
        100.0, 99.0, 98.0, 4.0, 3.5,
        100.0, 99.0, 98.0, 4.0, 3.5,
    };
    const tk_rows_i = [_]i32{
        12, 23, 3, 5, 6,
        12, 23, 3, 5, 6,
        12, 23, 3, 5, 6,
        12, 23, 3, 5, 6,
    };

    // Red-first: without masks, a suppressed reserved (12) or padding (23) child is accepted immediately.
    const vr_red = Qwen4EngineRuntime.verifyTreeStochasticLazyFromSourceWithMasks(
        alloc,
        &scratch,
        &pr,
        .{ .full = &full_views },
        .{ .temperature = 1.0 },
        .{},
        0x5eed,
        &.{},
        8,
        0.0,
    );
    try testing.expect(model_mask[vr_red.emitted[0]]);

    for (1..65) |ri| {
        pr.round = @intCast(ri);
        const vf = Qwen4EngineRuntime.verifyTreeStochasticLazyFromSourceWithMasks(
            alloc,
            &scratch,
            &pr,
            .{ .full = &full_views },
            .{ .temperature = 2.0 },
            combined,
            0x5eed,
            &.{},
            8,
            0.0,
        );
        try testing.expectEqual(@as(u32, 0), vf.accepted);
        try testing.expect(vf.bonus_token == 5 or vf.bonus_token == 6);

        const vt = Qwen4EngineRuntime.verifyTreeStochasticLazyFromSourceWithMasks(
            alloc,
            &scratch,
            &pr,
            .{ .topk = .{ .k = 5, .vals = &tk_rows_v, .ids = &tk_rows_i } },
            .{ .temperature = 2.0, .top_k = 5 },
            combined,
            0x5eed,
            &.{},
            8,
            0.0,
        );
        try testing.expectEqual(@as(u32, 0), vt.accepted);
        try testing.expect(vt.bonus_token == 5 or vt.bonus_token == 6);
    }

    // 6. Raw logits MUST stay untouched for `computeLogprob` (never mutated in-place).
    var top_buf: [2]Bias = undefined;
    const lp = Qwen4EngineRuntime.computeLogprob(&logits, 5, &top_buf);
    try testing.expectEqual(@as(u32, 12), lp.topSlice()[0].token);
    try testing.expectEqual(@as(f32, 100.0), logits[12]);

    // 7. Runtime `sampleNextToken` wiring MUST apply `rt.model_suppress_mask`.
    var dummy_rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = undefined,
        .model_info = .{},
        .model_suppress_mask = &model_mask,
        .host = undefined,
        .caps = .{},
    };
    defer dummy_rt.sampler_scratch.deinit(alloc);
    const rt_tok = dummy_rt.sampleNextToken(&logits, .{ .temperature = 0.0 }, &rng);
    try testing.expectEqual(@as(u32, 3), rt_tok);
}

test "engine_entry: #33 subnormal positive temperature never injects NaN in full or top-K samplers" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer scratch.deinit(alloc);

    // Tied argmax (tokens 1 and 2 both == 5.0) + distinct runner-ups so `0.0 * (+inf) = NaN`
    // corrupts both `probOf` and `sampleResidual` if `1.0 / temperature` overflows to `+inf`.
    const logits = [_]f32{ 1.0, 5.0, 5.0, 2.0, 0.0 };
    const tk_vals = [_]f32{ 5.0, 5.0, 2.0, 1.0 };
    const tk_ids = [_]i32{ 1, 2, 3, 0 };

    const subnormal_temps = [_]f32{ 1e-40, std.math.floatTrueMin(f32), 2.0e-39 };
    const cfgs = [_]Sampling{
        .{ .temperature = 1e-40 }, // unfiltered
        .{ .temperature = 1e-40, .top_k = 3 },
        .{ .temperature = 1e-40, .top_p = 0.9 },
        .{ .temperature = 1e-40, .top_k = 4, .top_p = 0.9, .min_p = 0.05 },
    };

    for (subnormal_temps) |temp| {
        for (cfgs) |base_cfg| {
            var cfg = base_cfg;
            cfg.temperature = temp;

            const dist_full = Qwen4EngineRuntime.buildFilteredRowDist(alloc, &scratch, &logits, cfg);
            const p1 = dist_full.probOf(1);
            try testing.expect(std.math.isFinite(p1));
            try testing.expectEqual(@as(f64, 1.0), p1);
            try testing.expectEqual(@as(f64, 0.0), dist_full.probOf(2));
            try testing.expectEqual(@as(u32, 1), dist_full.sampleResidual(&.{}, 1.0, 0.5));

            var rng = std.Random.DefaultPrng.init(0x33a1);
            try testing.expectEqual(@as(u32, 1), Qwen4EngineRuntime.sampleNextTokenSliceWithScratch(alloc, &scratch, &logits, cfg, &rng));

            if (cfg.top_k > 0) {
                const dist_tk = Qwen4EngineRuntime.buildFilteredRowDistFromTopK(alloc, &scratch, &tk_vals, &tk_ids, cfg);
                const p1_tk = dist_tk.probOf(1);
                try testing.expect(std.math.isFinite(p1_tk));
                try testing.expectEqual(@as(f64, 1.0), p1_tk);
                try testing.expectEqual(@as(u32, 1), dist_tk.sampleResidual(&.{}, 1.0, 0.5));
                try testing.expectEqual(@as(u32, 1), Qwen4EngineRuntime.sampleNextTokenTopKWithScratch(alloc, &scratch, &tk_vals, &tk_ids, cfg, &rng));
            }
        }
    }

    // Stochastic speculative tree verify (both full and top-K) with subnormal temperature must stay finite and greedy.
    var pr: spec_decode.PackedRound = .{ .round = 1, .tree = .{}, .len = 2 };
    pr.tree.len = 2;
    pr.tree.nodes[0] = .{ .token_id = 0, .parent = null, .depth = 0 };
    pr.tree.nodes[1] = .{ .token_id = 1, .parent = 0, .depth = 1 };
    pr.tokens_u32[0] = 0;
    pr.tokens_u32[1] = 1;
    const views = [_]?[]const f32{ &logits, &logits };
    const sub_cfg: Sampling = .{ .temperature = 1e-40, .top_k = 3, .top_p = 0.9, .min_p = 0.05 };
    const vf = Qwen4EngineRuntime.verifyTreeStochasticLazyFromSourceWithMasks(
        alloc,
        &scratch,
        &pr,
        .{ .full = &views },
        sub_cfg,
        .{},
        0x33,
        &.{},
        8,
        0.0,
    );
    try testing.expectEqual(@as(u32, 1), vf.accepted);
    try testing.expectEqual(@as(u32, 1), vf.bonus_token);

    const tk_rows_v = [_]f32{ 5.0, 5.0, 2.0, 5.0, 5.0, 2.0 };
    const tk_rows_i = [_]i32{ 1, 2, 3, 1, 2, 3 };
    const vt = Qwen4EngineRuntime.verifyTreeStochasticLazyFromSourceWithMasks(
        alloc,
        &scratch,
        &pr,
        .{ .topk = .{ .k = 3, .vals = &tk_rows_v, .ids = &tk_rows_i } },
        sub_cfg,
        .{},
        0x33,
        &.{},
        8,
        0.0,
    );
    try testing.expectEqual(@as(u32, 1), vt.accepted);
    try testing.expectEqual(@as(u32, 1), vt.bonus_token);
}

test "engine_entry: #33 submit validates context bounds, Caps.penalties, sampling.validate, and options_json" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const DummySink = struct {
        fn event(_: *anyopaque, _: u64, _: *const Event) callconv(.c) Action {
            return .go;
        }
    };
    var dummy_ctx: u8 = 0;
    var dummy_handle: u8 = 0;
    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = @ptrCast(&dummy_handle),
        .model_info = .{ .context_window = 16, .vocab_size = 100 },
        .host = .{
            .ctx = @ptrCast(&dummy_ctx),
            .log = DummyHost.log,
            .wake = DummyHost.wake,
        },
        .caps = .{ .logprobs = true },
    };
    defer {
        for (rt.inbox_submit.items) |q| rt.freeReq(q);
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
    }

    const sink: Sink = .{ .ctx = @ptrCast(&dummy_ctx), .event = DummySink.event };
    const p16: [16]u32 = @splat(1);
    const p12: [12]u32 = @splat(1);

    // 1. prompt.len == context_window must be refused with .too_large.
    const v_eq = rt.submit(1, &.{ .prompt = Span(u32).of(&p16), .max_tokens = 1 }, sink);
    try testing.expectEqual(Verdict.Code.too_large, v_eq.code);

    // 2. prompt.len + max_tokens > context_window must be refused with .too_large.
    const v_sum = rt.submit(2, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 5 }, sink);
    try testing.expectEqual(Verdict.Code.too_large, v_sum.code);

    // 3. Caps.penalties not declared -> repeat/frequency/presence penalties refused with .unsupported.
    const v_rp = rt.submit(3, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 2, .sampling = .{ .repeat_penalty = 1.1 } }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_rp.code);
    const v_fp = rt.submit(4, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 2, .sampling = .{ .frequency_penalty = 0.2 } }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_fp.code);
    const v_pp = rt.submit(5, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 2, .sampling = .{ .presence_penalty = 0.2 } }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_pp.code);
    // The same for logit_bias: no request can bring back a token that the suppression mask blocks (#334).
    const bias = [_]engine_abi.Bias{.{ .token = 5, .bias = 100.0 }};
    const v_lb = rt.submit(13, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 2, .sampling = .{ .temperature = 0.0, .logit_bias = Span(engine_abi.Bias).of(&bias) } }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_lb.code);

    // 4. Invalid sampling parameters refused via sampling.validate().
    const v_neg_t = rt.submit(6, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 2, .sampling = .{ .temperature = -0.5 } }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_neg_t.code);
    const v_nan_t = rt.submit(7, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 2, .sampling = .{ .temperature = std.math.nan(f32) } }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_nan_t.code);
    const v_bad_p = rt.submit(8, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 2, .sampling = .{ .top_p = 0.0 } }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_bad_p.code);
    const v_bad_minp = rt.submit(9, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 2, .sampling = .{ .min_p = 1.5 } }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_bad_minp.code);

    // 5. Non-empty per-request options_json refused with .unsupported; "" and "{}" accepted.
    const v_opts = rt.submit(10, &.{
        .prompt = Span(u32).of(&p12),
        .max_tokens = 2,
        .options_json = Str.of("{\"detect_repetition_loop\":true}"),
    }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_opts.code);

    // 6. EOS token IDs >= vocab_size or >= 2^31 are refused with .unsupported; valid EOS < vocab_size is accepted.
    const bad_eos_vocab = [_]u32{100};
    const v_eos_vocab = rt.submit(11, &.{ .prompt = Span(u32).of(&p12), .eos = Span(u32).of(&bad_eos_vocab), .max_tokens = 2 }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_eos_vocab.code);
    const bad_eos_hi = [_]u32{0x8000_0000};
    const v_eos_hi = rt.submit(12, &.{ .prompt = Span(u32).of(&p12), .eos = Span(u32).of(&bad_eos_hi), .max_tokens = 2 }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_eos_hi.code);

    // 7. Valid boundary: prompt.len + max_tokens == context_window with empty / "{}" options_json and valid EOS is accepted.
    const ok_eos = [_]u32{99};
    const v_ok1 = rt.submit(13, &.{ .prompt = Span(u32).of(&p12), .eos = Span(u32).of(&ok_eos), .max_tokens = 4, .options_json = Str.of("") }, sink);
    try testing.expect(v_ok1.isOk());
    const v_ok2 = rt.submit(14, &.{ .prompt = Span(u32).of(&p12), .max_tokens = 4, .options_json = Str.of(" {} ") }, sink);
    try testing.expect(v_ok2.isOk());
    try testing.expectEqual(@as(usize, 2), rt.inbox_submit.items.len);
}

test "engine_entry: a drafter that never drafts gives a reason for the log" {
    const testing = std.testing;
    const reason = Qwen4EngineRuntime.draftsOffReason;
    const none: ?[]const u8 = null;
    for ([_]bool{ false, true }) |cached| {
        try testing.expectEqual(none, reason(.mtp, false, cached, true));
        try testing.expect(std.mem.indexOf(u8, reason(.mtp, false, cached, false).?, "timing") != null);
        try testing.expectEqual(none, reason(.dflash2, true, cached, false));
    }
    try testing.expectEqual(none, reason(.dflash2, false, false, false));
    try testing.expect(std.mem.indexOf(u8, reason(.dflash2, false, true, false).?, "ple_mode=resident") != null);
}

test "engine_entry: #33 stepTokenBudget and nextSpecDraftLimit stop cleanly at context_window" {
    const testing = std.testing;
    // At kv_pos == context_window, both remaining budget and draft limit must be 0.
    try testing.expectEqual(@as(u32, 0), Qwen4EngineRuntime.stepTokenBudget(1, 8, 16, 16));
    try testing.expectEqual(@as(u32, 0), Qwen4EngineRuntime.nextSpecDraftLimit(1, 8, 16, 16, 7));

    // At kv_pos == context_window - 1, exactly 1 plain decode step remains and 0 drafts may be proposed.
    try testing.expectEqual(@as(u32, 1), Qwen4EngineRuntime.stepTokenBudget(1, 8, 15, 16));
    try testing.expectEqual(@as(u32, 0), Qwen4EngineRuntime.nextSpecDraftLimit(1, 8, 15, 16, 7));

    // At kv_pos == context_window - 3 with max_tokens still large, at most 2 draft tokens fit (kv_pos + 1 + 2 == 16).
    try testing.expectEqual(@as(u32, 3), Qwen4EngineRuntime.stepTokenBudget(1, 10, 13, 16));
    try testing.expectEqual(@as(u32, 2), Qwen4EngineRuntime.nextSpecDraftLimit(1, 10, 13, 16, 7));

    // When max_tokens is tighter than context_window, max_tokens caps both.
    try testing.expectEqual(@as(u32, 2), Qwen4EngineRuntime.stepTokenBudget(6, 8, 10, 64));
    try testing.expectEqual(@as(u32, 1), Qwen4EngineRuntime.nextSpecDraftLimit(6, 8, 10, 64, 7));
}

test "engine_entry: a queued request holds every end token, its own and the model's" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const Dummy = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
        fn onEvent(_: *anyopaque, _: u64, _: *const Event) callconv(.c) Action {
            return .go;
        }
    };
    var dummy: u8 = 0;
    const model_eos = [_]u32{ 900, 901 };
    var minfo: vtable_mod.QsModelInfo = .{ .context_window = 32, .vocab_size = 1000 };
    minfo.setEos(&model_eos);
    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = @ptrCast(&dummy),
        .model_info = minfo,
        .host = .{ .ctx = @ptrCast(&dummy), .log = Dummy.log, .wake = Dummy.wake },
        .caps = .{},
    };
    defer {
        for (rt.inbox_submit.items) |q| rt.freeReq(q);
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
    }

    // More than 64, the length of a list that drafting once had for itself.
    var own: [70]u32 = undefined;
    for (&own, 100..) |*t, id| t.* = @intCast(id);
    own[69] = model_eos[0]; // named by both: once in the list
    const prompt = [_]u32{ 1, 2, 3 };
    const v = rt.submit(1, &.{ .prompt = Span(u32).of(&prompt), .eos = Span(u32).of(&own), .max_tokens = 2 }, .{ .ctx = @ptrCast(&dummy), .event = Dummy.onEvent });
    try testing.expect(v.isOk());
    const req = rt.inbox_submit.items[0];
    try testing.expectEqual(@as(usize, 71), req.end_tokens.len);
    for (own ++ model_eos) |t| try testing.expect(rt.shouldStopBeforeEmit(req, t));
    try testing.expect(!rt.shouldStopBeforeEmit(req, 5));

    const long: [MAX_REQUEST_EOS + 1]u32 = @splat(7);
    const at_limit = rt.submit(2, &.{ .prompt = Span(u32).of(&prompt), .eos = Span(u32).of(long[0..MAX_REQUEST_EOS]), .max_tokens = 2 }, .{ .ctx = @ptrCast(&dummy), .event = Dummy.onEvent });
    try testing.expect(at_limit.isOk());
    const above = rt.submit(3, &.{ .prompt = Span(u32).of(&prompt), .eos = Span(u32).of(&long), .max_tokens = 2 }, .{ .ctx = @ptrCast(&dummy), .event = Dummy.onEvent });
    try testing.expectEqual(Verdict.Code.too_large, above.code);
    try testing.expectEqual(@as(usize, 2), rt.inbox_submit.items.len);
}

test "engine_entry: #34 bounded queue (max 16 -> busy), duplicate id refusal, and immediate queued cancel" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const Rec = struct {
        finished: u32 = 0,
        last_id: u64 = 0,
        last_reason: Reason = .length,
        fn onEvent(ctx_ptr: *anyopaque, id: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (ev.kind == .finished) {
                self.finished += 1;
                self.last_id = id;
                self.last_reason = ev.reason;
            }
            return .go;
        }
    };
    var dummy_ctx: u8 = 0;
    var dummy_handle: u8 = 0;
    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = @ptrCast(&dummy_handle),
        .model_info = .{ .context_window = 32 },
        .host = .{
            .ctx = @ptrCast(&dummy_ctx),
            .log = DummyHost.log,
            .wake = DummyHost.wake,
        },
        .caps = .{ .logprobs = true },
    };
    defer {
        for (rt.inbox_submit.items) |q| rt.freeReq(q);
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
        rt.drain_scratch.deinit(alloc);
        rt.cancel_id_scratch.deinit(alloc);
    }

    var rec: Rec = .{};
    const sink: Sink = .{ .ctx = @ptrCast(&rec), .event = Rec.onEvent };
    const prompt = [_]u32{ 1, 2, 3, 4 };

    // 1. Unlimited waiting queue: submitting > 16 entries (e.g. 24) succeeds with zero fixed-16 cap.
    for (1..25) |i| {
        const v = rt.submit(@intCast(i), &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 2 }, sink);
        try testing.expect(v.isOk());
    }
    try testing.expectEqual(@as(usize, 24), rt.inbox_submit.items.len);

    // Duplicate active id is still refused.
    const v_dup = rt.submit(5, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 2 }, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_dup.code);

    // 2. Cancelling a queued request removes it immediately and delivers .finished(.cancelled)
    //    exactly once without waiting for any running request.
    rt.cancel(5);
    try testing.expectEqual(@as(u32, 1), rec.finished);
    try testing.expectEqual(@as(u64, 5), rec.last_id);
    try testing.expectEqual(Reason.cancelled, rec.last_reason);
    try testing.expectEqual(@as(usize, 23), rt.inbox_submit.items.len);

    // Second cancel of the same id is an idempotent no-op (no double-emit / double-free).
    rt.cancel(5);
    try testing.expectEqual(@as(u32, 1), rec.finished);

    // Freed id allows submitting a new request immediately.
    const v_after = rt.submit(25, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 2 }, sink);
    try testing.expect(v_after.isOk());
    try testing.expectEqual(@as(usize, 24), rt.inbox_submit.items.len);

    // 3. After a close has begun, the worker sends .finished(.cancelled) for every waiting item and ends.
    rt.refuseNewWork();
    try testing.expectEqual(@as(u32, 1), rec.finished);
    rt.workerMain();
    try testing.expectEqual(@as(usize, 0), rt.inbox_submit.items.len);
    try testing.expectEqual(@as(u32, 25), rec.finished);
    try testing.expectEqual(Reason.cancelled, rec.last_reason);

    // Submitting while closing is refused with .busy.
    const v_closing = rt.submit(26, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 2 }, sink);
    try testing.expectEqual(Verdict.Code.busy, v_closing.code);

    // 4. Startup line clearly explains clamping when requested > effective.
    const s1 = Qwen4EngineRuntime.formatConcurrencyClampStartup("qwen4 conc=1", 1, 1);
    try testing.expectEqualStrings("qwen4 conc=1", std.mem.sliceTo(&s1, 0));
    const s4 = Qwen4EngineRuntime.formatConcurrencyClampStartup("qwen4 conc=1", 4, 1);
    const s4_slice = std.mem.sliceTo(&s4, 0);
    try testing.expect(std.mem.indexOf(u8, s4_slice, "max_concurrent=4") != null);
    try testing.expect(std.mem.indexOf(u8, s4_slice, "1 request at a time") != null);
    try testing.expect(std.mem.indexOf(u8, s4_slice, "queues waiting requests") != null);
    const s20 = Qwen4EngineRuntime.formatConcurrencyClampStartup("qwen4 conc=16", 20, 16);
    const s20_slice = std.mem.sliceTo(&s20, 0);
    try testing.expect(std.mem.indexOf(u8, s20_slice, "max_concurrent=20") != null);
    try testing.expect(std.mem.indexOf(u8, s20_slice, "fitted to 16 by memory") != null);
    // A line without room for the note keeps all its fields.
    const full: [MAX_INFO_STARTUP_BYTES - 1]u8 = @splat('x');
    for ([_]u32{ 1, 16 }) |effective| {
        const s_full = Qwen4EngineRuntime.formatConcurrencyClampStartup(&full, 20, effective);
        try testing.expectEqualStrings(&full, std.mem.sliceTo(&s_full, 0));
    }
}

test "engine_entry: prompt_logits_dump open validation, multi-chunk MSLGT001 parity, and error/cancel rollback" {
    const testing = std.testing;
    const alloc = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer alloc.free(dir_path);

    // 1. Open validation: creates 0600 file, allows existing empty 0600, refuses non-empty, wide mode, symlink.
    {
        const p_new = try std.fmt.allocPrint(alloc, "{s}/new_dump.bin", .{dir_path});
        defer alloc.free(p_new);
        try testing.expect(Qwen4EngineRuntime.validateDumpPathAtOpen(alloc, p_new).isOk());
        // Existing empty 0600 file is accepted (matches harness `: > "$DUMP"`).
        try testing.expect(Qwen4EngineRuntime.validateDumpPathAtOpen(alloc, p_new).isOk());

        // Non-empty 0600 file is refused.
        try tmp.dir.writeFile(io, .{ .sub_path = "nonempty.bin", .data = "abc" });
        const p_ne = try std.fmt.allocPrint(alloc, "{s}/nonempty.bin", .{dir_path});
        defer alloc.free(p_ne);
        const p_ne_z = try alloc.dupeSentinel(u8, p_ne, 0);
        defer alloc.free(p_ne_z);
        _ = std.c.chmod(p_ne_z.ptr, 0o600);
        const v_ne = Qwen4EngineRuntime.validateDumpPathAtOpen(alloc, p_ne);
        try testing.expect(!v_ne.isOk());
        try testing.expect(std.mem.indexOf(u8, v_ne.whySlice(), "non-empty") != null);

        // Empty 0644 file is refused (mode wider than 0600).
        try tmp.dir.writeFile(io, .{ .sub_path = "wide.bin", .data = "" });
        const p_wide = try std.fmt.allocPrint(alloc, "{s}/wide.bin", .{dir_path});
        defer alloc.free(p_wide);
        const p_wide_z = try alloc.dupeSentinel(u8, p_wide, 0);
        defer alloc.free(p_wide_z);
        _ = std.c.chmod(p_wide_z.ptr, 0o644);
        const v_wide = Qwen4EngineRuntime.validateDumpPathAtOpen(alloc, p_wide);
        try testing.expect(!v_wide.isOk());
        try testing.expect(std.mem.indexOf(u8, v_wide.whySlice(), "0600") != null);

        // Symlink leaf is refused.
        try tmp.dir.symLink(io, "new_dump.bin", "link_dump.bin", .{});
        const p_link = try std.fmt.allocPrint(alloc, "{s}/link_dump.bin", .{dir_path});
        defer alloc.free(p_link);
        const v_link = Qwen4EngineRuntime.validateDumpPathAtOpen(alloc, p_link);
        try testing.expect(!v_link.isOk());
        try testing.expect(std.mem.indexOf(u8, v_link.whySlice(), "symlink") != null);
    }

    // 2. End-to-end multi-chunk dump + last-token sampling + mid-request failure & cancel rollback.
    const vocab: usize = 16;
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":16,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn progress(_: *anyopaque, _: Progress, _: i64) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{
        .ctx = @ptrCast(&dummy_ctx),
        .log = DummyHost.log,
        .progress = DummyHost.progress,
        .wake = DummyHost.wake,
    };
    const open_req: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 64,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = Str.of(""),
        .options_json = Str.of("{\"route\":\"hint8\",\"prefill_chunk\":4}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var open_v: Verdict = .{};
    const mh = vtable_mod.vtable.open.?(&open_req, &minfo, &open_v) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);

    const dump_path = try std.fmt.allocPrint(alloc, "{s}/kld_run.bin", .{dir_path});
    defer alloc.free(dump_path);
    try testing.expect(Qwen4EngineRuntime.validateDumpPathAtOpen(alloc, dump_path).isOk());

    const MockPrefill = struct {
        fail_on_call: ?u32 = null,
        cancel_req_on_call: ?u32 = null,
        cancel_target: ?*QueuedReq = null,
        calls: u32 = 0,
        prefix_len: usize = 0,
        prefix_buf: [64]u32 = @splat(0),

        fn fillRow(prefix: []const u32, dst: []f32) void {
            var h: u64 = 0xfeedfacecafebeef;
            for (prefix) |t| {
                h ^= @as(u64, t) +% 0x9e3779b97f4a7c15;
                h *%= 0x100000001b3;
            }
            for (0..vocab) |v| {
                const x: i32 = @as(i32, @intCast((h ^ (@as(u64, v) *% 17)) & 0xff)) - 128;
                dst[v] = @as(f32, @floatFromInt(x)) / 16.0;
            }
            // Deterministic argmax = token 3 (non-EOS).
            dst[3] = 24.0;
        }

        fn hook(raw_ctx: ?*anyopaque, tokens: []const u32, row_sink: vtable_mod.PromptLogitsSink) Verdict {
            const st: *@This() = @ptrCast(@alignCast(raw_ctx.?));
            const call_idx = st.calls;
            st.calls += 1;
            if (st.fail_on_call) |fc| {
                if (call_idx == fc) return Verdict.refuse(.failed, "injected chunk failure");
            }
            var flat: [4 * vocab]f32 = undefined;
            for (tokens, 0..) |t, i| {
                st.prefix_buf[st.prefix_len] = t;
                st.prefix_len += 1;
                fillRow(st.prefix_buf[0..st.prefix_len], flat[i * vocab .. (i + 1) * vocab]);
            }
            // Stream in 2-row sub-tiles to exercise multi-tile streaming within a chunk.
            var r: usize = 0;
            while (r < tokens.len) {
                const step = @min(@as(usize, 2), tokens.len - r);
                row_sink.on_rows(row_sink.ctx, r, step, flat[r * vocab .. (r + step) * vocab]) catch {
                    return Verdict.refuse(.failed, "sink failed");
                };
                r += step;
            }
            if (st.cancel_req_on_call) |cc| {
                if (call_idx == cc) {
                    if (st.cancel_target) |target| target.cancelled.store(true, .release);
                }
            }
            return Verdict.ok;
        }
    };

    const Rec = struct {
        toks: [8]u32 = @splat(0),
        n_toks: usize = 0,
        last_reason: Reason = .stop,
        last_verdict: Verdict = .{},
        finished: u32 = 0,

        fn onEvent(raw: *anyopaque, _: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev.kind) {
                .tokens => {
                    for (ev.tokensSlice()) |t| {
                        if (self.n_toks < self.toks.len) {
                            self.toks[self.n_toks] = t;
                            self.n_toks += 1;
                        }
                    }
                },
                .finished => {
                    self.finished += 1;
                    self.last_reason = ev.reason;
                    self.last_verdict = ev.verdict;
                },
                else => {},
            }
            return .go;
        }
    };

    var mock: MockPrefill = .{};
    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = mh,
        .model_info = minfo,
        .host = host,
        .caps = .{ .logprobs = true, .prompt_logprobs = true },
        .prompt_logits_dump_path = try alloc.dupe(u8, dump_path),
        .test_prefill_all_logits_hook = MockPrefill.hook,
        .test_prefill_all_logits_ctx = @ptrCast(&mock),
    };
    defer {
        rt.deinitSchedulerOwned();
        if (rt.prompt_logits_dump_path) |dp| alloc.free(dp);
        rt.sampler_scratch.deinit(alloc);
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
    }

    // 2a. Successful 6-token prompt across chunk_size=4 -> 5 rows dumped bit-for-bit + token 3 sampled.
    const prompt1 = [_]u32{ 2, 5, 1, 9, 4, 7 };
    var rec1: Rec = .{};
    var q1: QueuedReq = .{
        .id = 1,
        .sink = .{ .ctx = @ptrCast(&rec1), .event = Rec.onEvent },
        .prompt = @constCast(&prompt1),
        .end_tokens = &.{},
        .max_tokens = 1,
        .logprobs = 1,
        .prompt_logprobs = true,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{},
    };
    try rt.runSingleReqForTest(&q1);
    try testing.expectEqual(@as(u32, 1), rec1.finished);
    try testing.expectEqual(Reason.length, rec1.last_reason);
    try testing.expectEqual(@as(usize, 1), rec1.n_toks);
    try testing.expectEqual(@as(u32, 3), rec1.toks[0]);

    const wm_after_1 = try pack_fs.promptLogitsDumpSize(alloc, dump_path);
    try testing.expect(wm_after_1 > 0);
    {
        var loaded = try pack_fs.readPromptLogitsDumpAlloc(alloc, dump_path, 1024 * 1024);
        defer loaded.deinit(alloc);
        try testing.expectEqual(@as(u32, prompt1.len - 1), loaded.rows);
        try testing.expectEqual(@as(u32, vocab), loaded.vocab);
        var exp: [vocab]f32 = undefined;
        for (0..prompt1.len - 1) |pos| {
            MockPrefill.fillRow(prompt1[0 .. pos + 1], &exp);
            const got = loaded.logits[pos * vocab .. (pos + 1) * vocab];
            for (got, exp) |g, w| {
                try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
            }
        }
    }

    // 2b. Request 2 writes chunk 0 (4 rows) then fails on chunk 1 -> rolls back to wm_after_1.
    mock = .{ .fail_on_call = 1 };
    var rec2: Rec = .{};
    var q2: QueuedReq = .{
        .id = 2,
        .sink = .{ .ctx = @ptrCast(&rec2), .event = Rec.onEvent },
        .prompt = @constCast(&prompt1),
        .end_tokens = &.{},
        .max_tokens = 1,
        .logprobs = 1,
        .prompt_logprobs = true,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{},
    };
    try rt.runSingleReqForTest(&q2);
    try testing.expectEqual(@as(u32, 1), rec2.finished);
    try testing.expectEqual(Reason.failed, rec2.last_reason);
    try testing.expectEqual(wm_after_1, try pack_fs.promptLogitsDumpSize(alloc, dump_path));

    // 2c. Request 3 writes chunk 0 then is cancelled before chunk 1 -> rolls back to wm_after_1.
    var rec3: Rec = .{};
    var q3: QueuedReq = .{
        .id = 3,
        .sink = .{ .ctx = @ptrCast(&rec3), .event = Rec.onEvent },
        .prompt = @constCast(&prompt1),
        .end_tokens = &.{},
        .max_tokens = 1,
        .logprobs = 1,
        .prompt_logprobs = true,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{},
    };
    mock = .{ .cancel_req_on_call = 0, .cancel_target = &q3 };
    try rt.runSingleReqForTest(&q3);
    try testing.expectEqual(@as(u32, 1), rec3.finished);
    try testing.expectEqual(Reason.cancelled, rec3.last_reason);
    try testing.expectEqual(wm_after_1, try pack_fs.promptLogitsDumpSize(alloc, dump_path));

    // 2d. Cancel AFTER prefill completes (e.g., stop-sequence match during decode) KEEPS its complete prompt record.
    const StopAfterPrefillSink = struct {
        target: *QueuedReq,
        finished: u32 = 0,
        last_reason: Reason = .stop,

        fn onEvent(raw: *anyopaque, _: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev.kind) {
                .tokens => {
                    self.target.cancelled.store(true, .release);
                    return .stop;
                },
                .finished => {
                    self.finished += 1;
                    self.last_reason = ev.reason;
                },
                else => {},
            }
            return .go;
        }
    };
    var q4: QueuedReq = .{
        .id = 4,
        .sink = undefined,
        .prompt = @constCast(&prompt1),
        .end_tokens = &.{},
        .max_tokens = 4,
        .logprobs = 1,
        .prompt_logprobs = true,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{},
    };
    var rec4: StopAfterPrefillSink = .{ .target = &q4 };
    q4.sink = .{ .ctx = @ptrCast(&rec4), .event = StopAfterPrefillSink.onEvent };
    mock = .{};
    try rt.runSingleReqForTest(&q4);
    try testing.expectEqual(@as(u32, 1), rec4.finished);
    try testing.expectEqual(Reason.cancelled, rec4.last_reason);
    {
        var loaded_kept = try pack_fs.readPromptLogitsDumpAlloc(alloc, dump_path, 1024 * 1024);
        defer loaded_kept.deinit(alloc);
        try testing.expectEqual(@as(u32, 10), loaded_kept.rows);
    }

    // Release `rt`'s scheduler before `s_rt` attaches a fresh scheduler to the same `Ledger` (#2311).
    rt.deinitSchedulerOwned();

    // 2e. Multi-row striped emission (8 + 8 + 3 matching RDNA MAX_DECODE_BATCH=8 on 19-token prompt):
    //     dumps exact 18 MSLGT001 rows bit-for-bit and captures final row 18 for sampling.
    {
        const p_stripe = try std.fmt.allocPrint(alloc, "{s}/striped_dump.bin", .{dir_path});
        defer alloc.free(p_stripe);
        try testing.expect(Qwen4EngineRuntime.validateDumpPathAtOpen(alloc, p_stripe).isOk());

        const StripedMock = struct {
            fn hook(raw: ?*anyopaque, tokens: []const u32, row_sink: vtable_mod.PromptLogitsSink) Verdict {
                _ = raw;
                var buf: [8 * vocab]f32 = undefined;
                var r0: usize = 0;
                while (r0 < tokens.len) {
                    const batch: usize = @min(@as(usize, 8), tokens.len - r0);
                    for (0..batch) |b| {
                        const row_idx = r0 + b;
                        for (0..vocab) |v| {
                            buf[b * vocab + v] = @as(f32, @floatFromInt(row_idx * 100 + v)) * 0.25;
                        }
                        if (row_idx == tokens.len - 1) buf[b * vocab + 11] = 999.0;
                    }
                    row_sink.on_rows(row_sink.ctx, r0, batch, buf[0 .. batch * vocab]) catch {
                        return Verdict.refuse(.failed, "stripe sink failed");
                    };
                    r0 += batch;
                }
                return Verdict.ok;
            }
        };

        var s_minfo = minfo;
        s_minfo.prefill_chunk_size = 512;
        var s_dummy: u8 = 0;
        var s_rt: Qwen4EngineRuntime = .{
            .allocator = alloc,
            .model_handle = mh,
            .model_info = s_minfo,
            .host = host,
            .caps = .{ .logprobs = true, .prompt_logprobs = true },
            .prompt_logits_dump_path = try alloc.dupe(u8, p_stripe),
            .test_prefill_all_logits_hook = StripedMock.hook,
            .test_prefill_all_logits_ctx = @ptrCast(&s_dummy),
        };
        defer {
            s_rt.deinitSchedulerOwned();
            if (s_rt.prompt_logits_dump_path) |dp| alloc.free(dp);
            s_rt.sampler_scratch.deinit(alloc);
            s_rt.inbox_submit.deinit(alloc);
            s_rt.live_reqs.deinit(alloc);
        }

        const prompt19 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4 };
        var rec_s: Rec = .{};
        var q_s: QueuedReq = .{
            .id = 5,
            .sink = .{ .ctx = @ptrCast(&rec_s), .event = Rec.onEvent },
            .prompt = @constCast(&prompt19),
            .end_tokens = &.{},
            .max_tokens = 1,
            .logprobs = 1,
            .prompt_logprobs = true,
            .sampling = .{ .temperature = 0.0 },
            .cache = .{},
        };
        try s_rt.runSingleReqForTest(&q_s);
        try testing.expectEqual(@as(u32, 1), rec_s.finished);
        try testing.expectEqual(Reason.length, rec_s.last_reason);
        try testing.expectEqual(@as(usize, 1), rec_s.n_toks);
        try testing.expectEqual(@as(u32, 11), rec_s.toks[0]);

        var loaded_s = try pack_fs.readPromptLogitsDumpAlloc(alloc, p_stripe, 1024 * 1024);
        defer loaded_s.deinit(alloc);
        try testing.expectEqual(@as(u32, prompt19.len - 1), loaded_s.rows);
        try testing.expectEqual(@as(u32, vocab), loaded_s.vocab);
        for (0..prompt19.len - 1) |row_idx| {
            for (0..vocab) |v| {
                const want: f32 = @as(f32, @floatFromInt(row_idx * 100 + v)) * 0.25;
                const got = loaded_s.logits[row_idx * vocab + v];
                try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
    }
}

test "engine_entry: #18 gpuTopKRequest routes plain greedy to k=1 and keeps logprobs/penalties on CPU" {
    const testing = std.testing;
    const vocab: u32 = 248320;

    // 1. Greedy variants route through GPU Top-K with k=1.
    try testing.expectEqual(@as(?u32, 1), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.0 }, 0, vocab));
    try testing.expectEqual(@as(?u32, 1), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = -1.0 }, 0, vocab));
    try testing.expectEqual(@as(?u32, 1), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 1e-40, .top_k = 20 }, 0, vocab));
    try testing.expectEqual(@as(?u32, 1), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.8, .top_k = 1 }, 0, vocab));
    try testing.expectEqual(@as(?u32, 1), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.8, .top_k = 20, .min_p = 1.0 }, 0, vocab));
    try testing.expectEqual(@as(?u32, 1), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.0 }, 0, 1));

    // 2. Stochastic Top-K (1..64) routes with exact k.
    try testing.expectEqual(@as(?u32, 20), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.7, .top_k = 20, .min_p = 0.05 }, 0, vocab));
    try testing.expectEqual(@as(?u32, 64), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.7, .top_k = 64 }, 0, vocab));

    // 3. Logprobs > 0 always stays on full-vocab CPU path (both greedy and stochastic).
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.0 }, 1, vocab));
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.7, .top_k = 20 }, 5, vocab));

    // 4. Penalties and logit_bias stay on full-vocab CPU path.
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.0, .repeat_penalty = 1.1 }, 0, vocab));
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.0, .frequency_penalty = 0.2 }, 0, vocab));
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.0, .presence_penalty = 0.2 }, 0, vocab));
    const bias = [_]engine_abi.Bias{.{ .token = 7, .bias = -2.0 }};
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.gpuTopKRequest(.{
        .temperature = 0.0,
        .logit_bias = Span(engine_abi.Bias).of(&bias),
    }, 0, vocab));

    // 5. Unfiltered / wide top_k stochastic sampling and empty vocab stay on full-vocab CPU path.
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.7, .top_k = 0 }, 0, vocab));
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.7, .top_k = 65 }, 0, vocab));
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.gpuTopKRequest(.{ .temperature = 0.0 }, 0, 0));

    // 6. Batched GPU Top-K selector (`batchedGpuTopKWidth` + `isBatchedGreedyEligible`, #449).
    try testing.expect(Qwen4EngineRuntime.isBatchedGreedyEligible(.{ .temperature = 0.0 }, 0));
    try testing.expect(Qwen4EngineRuntime.isBatchedGreedyEligible(.{ .temperature = 0.7, .top_k = 1 }, 0));
    try testing.expect(Qwen4EngineRuntime.isBatchedGreedyEligible(.{ .temperature = 0.7, .top_k = 20, .min_p = 1.0 }, 0));
    try testing.expect(!Qwen4EngineRuntime.isBatchedGreedyEligible(.{ .temperature = 0.7, .top_k = 20, .min_p = 0.05 }, 0));
    try testing.expect(!Qwen4EngineRuntime.isBatchedGreedyEligible(.{ .temperature = 0.0 }, 1));
    const card20: Sampling = .{ .temperature = 0.7, .top_k = 20, .top_p = 0.8, .min_p = 0.05 };
    const card8: Sampling = .{ .temperature = 0.7, .top_k = 8, .top_p = 0.9 };
    const greedy: Sampling = .{ .temperature = 0.0 };
    try testing.expectEqual(@as(?u32, 20), Qwen4EngineRuntime.batchedGpuTopKWidth(&.{ card20, card8 }, &.{ 0, 0 }, vocab));
    try testing.expectEqual(@as(?u32, 20), Qwen4EngineRuntime.batchedGpuTopKWidth(&.{ greedy, card20 }, &.{ 0, 0 }, vocab));
    try testing.expectEqual(@as(?u32, 1), Qwen4EngineRuntime.batchedGpuTopKWidth(&.{ greedy, greedy }, &.{ 0, 0 }, vocab));
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.batchedGpuTopKWidth(&.{ card20, .{ .temperature = 0.7, .top_k = 0 } }, &.{ 0, 0 }, vocab));
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.batchedGpuTopKWidth(&.{ card20, .{ .temperature = 0.7, .top_k = 65 } }, &.{ 0, 0 }, vocab));
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.batchedGpuTopKWidth(&.{ card20, card20 }, &.{ 0, 1 }, vocab));
    try testing.expectEqual(@as(?u32, null), Qwen4EngineRuntime.batchedGpuTopKWidth(&.{ card20, .{ .temperature = 0.7, .top_k = 20, .repeat_penalty = 1.1 } }, &.{ 0, 0 }, vocab));
}

test "engine_entry: #3 shouldPipelinePlainGreedy accepts greedy only and falls back on sampled/logprobs/penalties" {
    const testing = std.testing;
    const vocab: u32 = 248320;

    try testing.expect(Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = 0.0 }, 0, vocab));
    try testing.expect(Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = -1.0 }, 0, vocab));
    try testing.expect(Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = 0.8, .top_k = 1 }, 0, vocab));
    try testing.expect(Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = 0.8, .top_k = 20, .min_p = 1.0 }, 0, vocab));

    // Sampled, logprobs, penalties, logit_bias, and empty vocab fall back to today's synchronous path.
    try testing.expect(!Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = 0.7, .top_k = 20, .top_p = 0.95 }, 0, vocab));
    try testing.expect(!Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = 0.0 }, 1, vocab));
    try testing.expect(!Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = 0.0, .repeat_penalty = 1.1 }, 0, vocab));
    try testing.expect(!Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = 0.0, .frequency_penalty = 0.2 }, 0, vocab));
    try testing.expect(!Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = 0.0, .presence_penalty = 0.2 }, 0, vocab));
    const bias = [_]engine_abi.Bias{.{ .token = 7, .bias = -2.0 }};
    try testing.expect(!Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{
        .temperature = 0.0,
        .logit_bias = Span(engine_abi.Bias).of(&bias),
    }, 0, vocab));
    try testing.expect(!Qwen4EngineRuntime.shouldPipelinePlainGreedy(.{ .temperature = 0.0 }, 0, 0));
}

test "engine_entry (#87): ToolGateState forces opener at token 0 and after think_end, truncates speculative verdict cleanly, and validates submit" {
    const testing = std.testing;
    const alloc = testing.allocator;

    // 1. Immediate forcing (`think_end == no_token`): forces opener[0..len] then passes through.
    {
        const opener = [_]u32{ 10, 11, 12 };
        var tg = ToolGateState.init(&opener, no_token);
        try testing.expect(tg.isForcing());
        try testing.expect(!tg.waitingForThinkEnd());
        try testing.expectEqual(@as(u32, 10), tg.apply(99));
        try testing.expectEqual(@as(u32, 11), tg.apply(98));
        try testing.expectEqual(@as(u32, 12), tg.apply(97));
        try testing.expect(!tg.isForcing());
        try testing.expectEqual(@as(u32, 42), tg.apply(42));
    }

    // 2. Deferred forcing (`think_end != no_token`): passes through until `think_end` is emitted,
    //    then forces opener[0..len] immediately on the next steps and releases afterward.
    {
        const opener = [_]u32{ 20, 21 };
        var tg = ToolGateState.init(&opener, 4);
        try testing.expect(!tg.isForcing());
        try testing.expect(tg.waitingForThinkEnd());
        try testing.expectEqual(@as(u32, 7), tg.apply(7));
        try testing.expect(!tg.isForcing());
        try testing.expectEqual(@as(u32, 4), tg.apply(4)); // emits think_end, arms opener
        try testing.expect(tg.isForcing());
        try testing.expect(!tg.waitingForThinkEnd());
        try testing.expectEqual(@as(u32, 20), tg.apply(55));
        try testing.expectEqual(@as(u32, 21), tg.apply(56));
        try testing.expect(!tg.isForcing());
        try testing.expectEqual(@as(u32, 88), tg.apply(88));
    }

    // 3. Speculative lifecycle (`QuickDraftSession`): mid-batch `think_end` truncates verdict BEFORE
    //    `commitRound`, forces opener via `advancePlainStep`, and resumes speculation immediately after.
    {
        const opener = [_]u32{ 20, 21 };
        var tg = ToolGateState.init(&opener, 4);

        const qd_sess = try spec_decode.QuickDraftSession.createMtp(alloc, 8, 32, 5, 3);
        defer qd_sess.destroy();

        // Round 1: root=5, linear drafts=[6, 4(think_end), 7], target accepts all -> emitted=[6, 4, 7, 8].
        const tree1 = try spec_tree.SpecTree.fromNodes(&.{ 5, 6, 4, 7 }, &.{ spec_tree.ROOT_PARENT, 0, 1, 2 });
        const qd_tree1 = tree1.toQuickDraftTree();
        const pr1 = try qd_sess.packTreeRound(&qd_tree1);
        var v1 = try qd_sess.verifyGreedy(&pr1, &.{ 6, 4, 7, 8 }, &.{}, 32);
        try testing.expectEqual(@as(usize, 4), v1.emitted_len);

        // `think_end` (4) is at index 1 -> truncate to emitted=[6, 4], k_commit=2, accepted=1, bonus=4.
        try testing.expectEqual(ToolGateState.SpecVerdictEffect.truncated, tg.applyToSpeculativeVerdict(&v1, v1.emitted_len));
        try testing.expectEqual(@as(usize, 2), v1.emitted_len);
        try testing.expectEqual(@as(u32, 1), v1.accepted);
        try testing.expectEqual(@as(u32, 2), v1.k_commit);
        try testing.expectEqual(@as(u32, 4), v1.bonus_token);
        try testing.expectEqual(@as(usize, 2), v1.raw.accepted_nodes_len);
        try testing.expectEqual(@as(usize, 2), v1.raw.emitted_len);
        try testing.expectEqual(@as(u16, 1), v1.raw.terminal_node);
        try testing.expect(!v1.raw.kv_compact_needed);
        try testing.expect(tg.isForcing());

        _ = try qd_sess.commitRound(pr1.round, &v1, 3);

        // Pause speculation while forcing opener tokens 20, 21 via `advancePlainStep`.
        var cur_root: u32 = v1.bonus_token; // 4
        var rem: u32 = 30;
        var forced_emitted: [2]u32 = undefined;
        var fi: usize = 0;
        while (tg.isForcing()) : (fi += 1) {
            const ft = tg.apply(0);
            _ = try qd_sess.advancePlainStep(cur_root, ft, &.{}, rem);
            forced_emitted[fi] = ft;
            cur_root = ft;
            rem -= 1;
        }
        try testing.expectEqualSlices(u32, &opener, &forced_emitted);
        try testing.expect(!tg.isForcing());
        try testing.expectEqual(@as(u32, 21), cur_root);

        // Speculative drafting immediately resumes after the final opener token!
        const tree2 = try spec_tree.SpecTree.fromNodes(&.{ 21, 30, 31 }, &.{ spec_tree.ROOT_PARENT, 0, 1 });
        const qd_tree2 = tree2.toQuickDraftTree();
        const pr2 = try qd_sess.packTreeRound(&qd_tree2);
        const v2 = try qd_sess.verifyGreedy(&pr2, &.{ 30, 31, 32 }, &.{}, rem);
        try testing.expectEqual(@as(u32, 2), v2.accepted);
        try testing.expectEqual(@as(usize, 3), v2.emitted_len);
        _ = try qd_sess.commitRound(pr2.round, &v2, 2);
    }

    // 4. `submit` validation & leak-free deep-copy of `Request.tool_gate`.
    {
        const DummyHost = struct {
            fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
            fn wake(_: *anyopaque) callconv(.c) void {}
        };
        const Rec = struct {
            fn onEvent(_: *anyopaque, _: u64, _: *const Event) callconv(.c) Action {
                return .go;
            }
        };
        var dummy_ctx: u8 = 0;
        var dummy_handle: u8 = 0;
        var rt: Qwen4EngineRuntime = .{
            .allocator = alloc,
            .model_handle = @ptrCast(&dummy_handle),
            .model_info = .{ .context_window = 64, .vocab_size = 100 },
            .host = .{
                .ctx = @ptrCast(&dummy_ctx),
                .log = DummyHost.log,
                .wake = DummyHost.wake,
            },
            .caps = .{ .logprobs = true, .tool_gate = true },
        };
        defer {
            for (rt.inbox_submit.items) |q| rt.freeReq(q);
            rt.inbox_submit.deinit(alloc);
            rt.live_reqs.deinit(alloc);
        }

        var rec: Rec = .{};
        const sink: Sink = .{ .ctx = @ptrCast(&rec), .event = Rec.onEvent };
        const prompt = [_]u32{ 1, 2, 3 };

        // Empty opener refused.
        const empty_tg: ToolGate = .{ .opener = .{}, .names = .{}, .think_end = no_token };
        try testing.expectEqual(
            Verdict.Code.unsupported,
            rt.submit(1, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 4, .tool_gate = &empty_tg }, sink).code,
        );

        // Non-empty `names` refused fail-closed (`qwen4` has no tokenizer; host encodes named fn in opener).
        const valid_opener = [_]u32{ 10, 11 };
        const fn_names = [_]Str{Str.of("get_weather")};
        const names_tg: ToolGate = .{ .opener = Span(u32).of(&valid_opener), .names = Span(Str).of(&fn_names), .think_end = no_token };
        const names_v = rt.submit(2, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 4, .tool_gate = &names_tg }, sink);
        try testing.expectEqual(Verdict.Code.unsupported, names_v.code);
        try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&names_v.why, 0), "names") != null);

        // Undersized ToolGate struct size refused.
        const small_tg: ToolGate = .{ .size = @sizeOf(ToolGate) - 1, .opener = Span(u32).of(&valid_opener), .names = .{}, .think_end = no_token };
        try testing.expectEqual(
            Verdict.Code.unsupported,
            rt.submit(3, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 4, .tool_gate = &small_tg }, sink).code,
        );

        // max_tokens < opener.len refused.
        const short_tg: ToolGate = .{ .opener = Span(u32).of(&valid_opener), .names = .{}, .think_end = no_token };
        try testing.expectEqual(
            Verdict.Code.unsupported,
            rt.submit(4, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 1, .tool_gate = &short_tg }, sink).code,
        );

        // Opener containing an EOS id refused.
        const req_eos = [_]u32{11};
        try testing.expectEqual(
            Verdict.Code.unsupported,
            rt.submit(5, &.{ .prompt = Span(u32).of(&prompt), .eos = Span(u32).of(&req_eos), .max_tokens = 4, .tool_gate = &short_tg }, sink).code,
        );

        // Out-of-vocab opener token refused.
        const oob_opener = [_]u32{ 10, 100 };
        const oob_tg: ToolGate = .{ .opener = Span(u32).of(&oob_opener), .names = .{}, .think_end = no_token };
        try testing.expectEqual(
            Verdict.Code.unsupported,
            rt.submit(6, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 4, .tool_gate = &oob_tg }, sink).code,
        );

        // Out-of-vocab think_end refused.
        const oob_te_tg: ToolGate = .{ .opener = Span(u32).of(&valid_opener), .names = .{}, .think_end = 100 };
        try testing.expectEqual(
            Verdict.Code.unsupported,
            rt.submit(7, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 4, .tool_gate = &oob_te_tg }, sink).code,
        );

        // Valid tool_gate is accepted, deep-copied, and freed cleanly.
        const good_tg: ToolGate = .{ .opener = Span(u32).of(&valid_opener), .names = .{}, .think_end = 4 };
        try testing.expect(rt.submit(8, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 4, .tool_gate = &good_tg }, sink).isOk());
        try testing.expectEqual(@as(usize, 1), rt.inbox_submit.items.len);
        try testing.expectEqualSlices(u32, &valid_opener, rt.inbox_submit.items[0].tool_gate_opener);
        try testing.expectEqual(@as(u32, 4), rt.inbox_submit.items[0].tool_gate_think_end);
    }
}

test "engine_entry: close blocks while a live reader holds KillableRef and drains cleanly on release (3eff3b084)" {
    const testing = std.testing;
    const test_io = std.Io.Threaded.global_single_threaded.io();
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(test_io, .{ .sub_path = "config.json", .data = cfg_json });
    const dir_path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer testing.allocator.free(dir_path);

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const vtable_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: vtable_mod.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const open_req: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 1024,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };

    // 1. Deterministic reader-inside-close test on EngineHandles + Qwen4EngineRuntime.gate.
    for (0..8) |_| {
        var info: Info = .{};
        var ov: Verdict = .{};
        const h = cOpen(&open_req, &info, &ov) orelse return error.TestUnexpectedResult;
        try testing.expect(ov.isOk());

        // Hold a live reader inside the handle gate before close starts.
        const rt = EngineHandles.acquireLive(h) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(u32, 1), rt.gate.readerCount());

        var close_done: std.atomic.Value(bool) = .init(false);
        const closer = try std.Thread.spawn(.{}, struct {
            fn run(handle: *anyopaque, done: *std.atomic.Value(bool)) void {
                cClose(handle);
                done.store(true, .release);
            }
        }.run, .{ h, &close_done });

        // Wait until closer has set CLOSING and parked in waitDrained().
        while (!rt.gate.isClosing()) std.atomic.spinLoopHint();
        try testing.expectEqual(@as(u32, 1), rt.gate.readerCount());
        // New readers must be refused immediately while closing, and close must remain blocked.
        try testing.expect(EngineHandles.acquireLive(h) == null);
        try testing.expect(!close_done.load(.acquire));

        // Final reader exits via releaseLive -> process-lifetime bucket wakes waitDrained without
        // touching `rt` after fetchSub(1) (3eff3b084), allowing closer to destroy `rt`.
        EngineHandles.releaseLive(rt);
        closer.join();
        try testing.expect(close_done.load(.acquire));
        try testing.expect(EngineHandles.acquireLive(h) == null);
    }

    // 2. Immediate page-unmap stress on qwen4's unified qslifecycle.KillableRef (3eff3b084 UAF).
    const Shared = struct {
        target: std.atomic.Value(?*lifecycle.KillableRef) = .init(null),
        stop: std.atomic.Value(bool) = .init(false),
        released: std.atomic.Value(usize) = .init(0),
    };
    var shared: Shared = .{};
    const worker = try std.Thread.spawn(.{}, struct {
        fn run(s: *Shared) void {
            while (true) {
                if (s.target.swap(null, .acq_rel)) |r| {
                    r.release(io);
                    _ = s.released.fetchAdd(1, .release);
                    continue;
                }
                if (s.stop.load(.acquire)) return;
                std.atomic.spinLoopHint();
            }
        }
    }.run, .{&shared});
    defer {
        shared.stop.store(true, .release);
        worker.join();
    }

    const iters: usize = 1000;
    for (0..iters) |i| {
        const ref = try std.heap.page_allocator.create(lifecycle.KillableRef);
        ref.* = .{};
        try testing.expect(ref.tryAcquire());
        try testing.expect(ref.beginClose());
        shared.target.store(ref, .release);
        ref.waitDrained(io);
        std.heap.page_allocator.destroy(ref);
        while (shared.released.load(.acquire) < i + 1) std.atomic.spinLoopHint();
    }
    try testing.expectEqual(iters, shared.released.load(.acquire));
}

test "engine_entry: copy_trace format prints strictly numeric fields (no IDs or text) and transition billing attributes bootstrap excess" {
    const testing = std.testing;

    // Default option is off.
    const default_opts: route_mod.EngineOptions = .{};
    try testing.expect(!default_opts.copy_trace);

    // Format check: exact prefix, fixed keys, and strictly numeric values (digits and '.' only).
    var buf1: [160]u8 = undefined;
    const line1 = Qwen4EngineRuntime.formatCopyTraceLine(&buf1, 42, 16, 7, 7, true, 12.84);
    try testing.expectEqualStrings(
        "qwen4[copy_trace]: round=42 suffix=16 drafted=7 accepted=7 streak=1 copy_ms=12.84\n",
        line1,
    );
    var buf0: [160]u8 = undefined;
    const line0 = Qwen4EngineRuntime.formatCopyTraceLine(&buf0, 9, 8, 4, 1, false, 10.25);
    try testing.expectEqualStrings(
        "qwen4[copy_trace]: round=9 suffix=8 drafted=4 accepted=1 streak=0 copy_ms=10.25\n",
        line0,
    );

    const expected_keys = [_][]const u8{ "round", "suffix", "drafted", "accepted", "streak", "copy_ms" };
    for ([_][]const u8{ line1, line0 }) |ln| {
        try testing.expect(std.mem.startsWith(u8, ln, "qwen4[copy_trace]: "));
        try testing.expect(std.mem.endsWith(u8, ln, "\n"));
        const body = ln["qwen4[copy_trace]: ".len .. ln.len - 1];
        var tok_it = std.mem.splitScalar(u8, body, ' ');
        var idx: usize = 0;
        while (tok_it.next()) |kv| : (idx += 1) {
            try testing.expect(idx < expected_keys.len);
            const eq = std.mem.indexOfScalar(u8, kv, '=') orelse return error.TestUnexpectedResult;
            try testing.expectEqualStrings(expected_keys[idx], kv[0..eq]);
            const val = kv[eq + 1 ..];
            try testing.expect(val.len > 0);
            for (val) |ch| {
                try testing.expect((ch >= '0' and ch <= '9') or ch == '.');
            }
        }
        try testing.expectEqual(expected_keys.len, idx);
    }

    // Fix (A1 + A2): `.copy -> .draft` cold bootstrap excess (`15.2 - 12.0 = 3.2 ms`) is billed
    // onto `copy_verify_ns` (`10.5 ms`) -> `13.7 ms`; negative excess clamps at `0.0`.
    try testing.expectApproxEqAbs(
        @as(f32, 13.7),
        Qwen4EngineRuntime.computeCopyTransitionMs(10_500_000, 15.2, 12.0),
        1e-3,
    );
    try testing.expectApproxEqAbs(
        @as(f32, 10.5),
        Qwen4EngineRuntime.computeCopyTransitionMs(10_500_000, 11.4, 12.0),
        1e-3,
    );
    try testing.expectApproxEqAbs(
        @as(f32, 10.5),
        Qwen4EngineRuntime.computeCopyTransitionMs(10_500_000, 15.2, null),
        1e-3,
    );
}

test "engine_entry: openInSlot uses single resolveRoute owner and clamps hint8 with stray basalt file and cuda text to max_concurrent=1" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    // HINT8 config containing extraneous "cuda" text: single-owner PackFormat + resolveRoute
    // must stay on .hint8 with max_concurrent=1 (never tricked by substring matching).
    const cfg_json =
        \\{"model_type":"qwen4_moe","note":"cuda",
        \\"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512},
        \\"hint4l_quant":{"expert_format":"hint8","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn progress(_: *anyopaque, _: Progress, _: i64) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{
        .ctx = @ptrCast(&dummy_ctx),
        .log = DummyHost.log,
        .progress = DummyHost.progress,
        .wake = DummyHost.wake,
    };
    const open_req: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 64,
        .max_concurrent = 20,
        .memory_budget = 0,
        .settings_json = Str.of(""),
        .options_json = Str.of("{\"route\":\"auto\"}"),
        .host = &host,
    };

    var info: Info = undefined;
    var verdict: Verdict = .{};
    const rt = Qwen4EngineRuntime.openInSlot(&open_req, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer {
        rt.refuseNewWork();
        rt.worker.join();
        rt.destroy();
    }

    try testing.expect(verdict.isOk());
    // No fixed 16 cap: requested max_concurrent=20 is accepted directly.
    try testing.expectEqual(@as(u32, 20), info.max_concurrent);
    try testing.expect(info.caps.batches);

    // Default `max_concurrent = 0` keeps single-slot serving (`max_concurrent = 1`, `caps.batches = false`).
    var def_req = open_req;
    def_req.max_concurrent = 0;
    var def_info: Info = undefined;
    var def_verdict: Verdict = .{};
    const def_rt = Qwen4EngineRuntime.openInSlot(&def_req, &def_info, &def_verdict) orelse return error.TestUnexpectedResult;
    defer {
        def_rt.refuseNewWork();
        def_rt.worker.join();
        def_rt.destroy();
    }
    try testing.expect(def_verdict.isOk());
    try testing.expectEqual(@as(u32, 1), def_info.max_concurrent);
    try testing.expect(!def_info.caps.batches);

    // load_bytes uses the same route owner and backend resolution: gets past route resolution
    // and fails only because the temporary directory has no weight shards (not .unsupported).
    var est_bytes: u64 = 0;
    const lbv = cLoadBytes(&open_req, &est_bytes);
    try testing.expectEqual(Verdict.Code.failed, lbv.code);
    try testing.expect(std.mem.indexOf(u8, lbv.whySlice(), "no weights") != null);

    // On a CUDA device without an oQ4e row, BOTH openInSlot and cLoadBytes refuse
    // through the same single-owner resolveRoute with .unsupported naming backend cuda.
    const gpu_device = @import("shared/gpu_device.zig");
    gpu_device.host_test_machine = .{ .gpu = .{ .backend = .cuda }, .macos = "27.2" };
    defer gpu_device.host_test_machine = null;

    const oq4e_cfg_json =
        \\{"model_type":"qwen4_moe",
        \\"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512},
        \\"quantization":{"group_size":64,"bits":4}}
    ;
    var tmp_oq4e = testing.tmpDir(.{});
    defer tmp_oq4e.cleanup();
    const oq4e_dir_path = try tmp_oq4e.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(oq4e_dir_path);
    try tmp_oq4e.dir.writeFile(io, .{ .sub_path = "config.json", .data = oq4e_cfg_json });
    var oq4e_req = open_req;
    oq4e_req.model_dir = Str.of(oq4e_dir_path);
    oq4e_req.config_json = Str.of(oq4e_cfg_json);

    var cuda_verdict: Verdict = .{};
    try testing.expect(Qwen4EngineRuntime.openInSlot(&oq4e_req, &info, &cuda_verdict) == null);
    try testing.expectEqual(Verdict.Code.unsupported, cuda_verdict.code);
    try testing.expect(std.mem.indexOf(u8, cuda_verdict.whySlice(), "backend cuda") != null);

    const cuda_lbv = cLoadBytes(&oq4e_req, &est_bytes);
    try testing.expectEqual(Verdict.Code.unsupported, cuda_lbv.code);
    try testing.expect(std.mem.indexOf(u8, cuda_lbv.whySlice(), "backend cuda") != null);

    // Adding a corrupt `.basalt` file into the directory fails closed via `pack_config`
    // rather than silently switching routes or opening a broken CUDA pack.
    gpu_device.host_test_machine = null;
    try tmp.dir.writeFile(io, .{ .sub_path = "stray.basalt", .data = "not-a-cuda-route" });
    var corrupt_verdict: Verdict = .{};
    try testing.expect(Qwen4EngineRuntime.openInSlot(&open_req, &info, &corrupt_verdict) == null);
    try testing.expect(std.mem.indexOf(u8, corrupt_verdict.whySlice(), "basalt") != null);
}

test "engine_entry (#352 B2): host-test cuda open without live CUDA GPU clamps max_concurrent=1 and caps.batches=false" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const cfg_json =
        \\{"model_type":"qwen4_moe","basalt_nvfp4":true,
        \\"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn progress(_: *anyopaque, _: Progress, _: i64) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{
        .ctx = @ptrCast(&dummy_ctx),
        .log = DummyHost.log,
        .progress = DummyHost.progress,
        .wake = DummyHost.wake,
    };
    const open_req: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 64,
        .max_concurrent = 8,
        .memory_budget = 0,
        .settings_json = Str.of(""),
        .options_json = Str.of("{\"route\":\"auto\"}"),
        .host = &host,
    };

    var info: Info = undefined;
    var verdict: Verdict = .{};
    const rt = Qwen4EngineRuntime.openInSlot(&open_req, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer cClose(@ptrCast(rt));

    try testing.expect(verdict.isOk());
    // Host-test CPU fallback has no live CUDA GPU bound (`cuda_gpu == null`), so openForServe
    // must clamp advertised concurrency to 1 and `caps.batches = false`.
    try testing.expectEqual(@as(u32, 1), info.max_concurrent);
    try testing.expect(!info.caps.batches);
}

test "engine_entry (#352 B1): ensureLogitsBatchBuf OOM fails cleanly without mutating buffer so Step 4 retires active requests" {
    const testing = std.testing;
    var buf: []f32 = &.{};
    try testing.expect(!Qwen4EngineRuntime.ensureLogitsBatchBuf(testing.failing_allocator, &buf, 248320));
    try testing.expectEqual(@as(usize, 0), buf.len);

    // Succeeds with real allocator and preserves slice on subsequent smaller/equal calls.
    try testing.expect(Qwen4EngineRuntime.ensureLogitsBatchBuf(testing.allocator, &buf, 64));
    defer testing.allocator.free(buf);
    try testing.expectEqual(@as(usize, 64), buf.len);
    const prev_ptr = buf.ptr;
    try testing.expect(Qwen4EngineRuntime.ensureLogitsBatchBuf(testing.failing_allocator, &buf, 32));
    try testing.expectEqual(prev_ptr, buf.ptr);
}

test "engine_entry (#415 PR 2): buildSchedulerConfig pins interleave bounds, spec_max_slots=1, and 256K long-context guard" {
    const testing = std.testing;
    const lcfg_128k: quickcache.LedgerConfig = .{
        .max_slots = 16,
        .num_pages = 16,
        .page_size = 131_072,
        .bytes_per_page = 64 * 1024 * 1024,
        .state_kinds = .hybrid,
        .contiguous_mode = true,
        .enforce_owner_thread = true,
    };
    const budget_128k: u64 = 16 * lcfg_128k.bytes_per_page;
    const sc_128k = Qwen4EngineRuntime.buildSchedulerConfig(16, 18_432, 7, lcfg_128k, budget_128k, .balanced);
    try testing.expectEqual(@as(u16, 16), sc_128k.max_batch_size);
    try testing.expectEqual(@as(u16, 1), sc_128k.batch_spec_max_slots);
    try testing.expectEqual(@as(u32, 18_432), sc_128k.max_prefill_chunk_tokens);
    try testing.expectEqual(@as(u32, 2048), sc_128k.interleave_prefill_chunk_tokens);
    try testing.expect(sc_128k.interleave_decode_rounds <= sc_128k.max_interleave_decode_rounds);
    try testing.expectEqual(budget_128k, sc_128k.memory_budget_bytes);

    // Context > 256K (`LONG_CONTEXT_INTERLEAVE_GUARD`): keep full prefill chunk (no 2K split).
    var lcfg_512k = lcfg_128k;
    lcfg_512k.page_size = 524_288;
    const sc_512k = Qwen4EngineRuntime.buildSchedulerConfig(16, 18_432, 7, lcfg_512k, quickbatch.MEMORY_BUDGET_NOT_SET, .balanced);
    try testing.expectEqual(@as(u32, 18_432), sc_512k.interleave_prefill_chunk_tokens);
}

test "engine_entry (prefill_interleave): burst runs one decode step between prompts and up to eight inside a long one" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const chunk: u32 = 18_432;
    const lcfg: quickcache.LedgerConfig = .{
        .max_slots = 16,
        .num_pages = 16,
        .page_size = 131_072,
        .bytes_per_page = 64 * 1024 * 1024,
        .state_kinds = .hybrid,
        .contiguous_mode = true,
        .enforce_owner_thread = true,
    };
    const long_prompt: [40_000]i32 = @splat(2);
    const Case = struct {
        mode: route_mod.PrefillInterleave,
        prompt_len: u32,
        /// Tokens of each prompt step and the decode steps after it.
        steps: []const [2]u32,
    };
    const cases = [_]Case{
        .{ .mode = .burst, .prompt_len = 16_384, .steps = &.{ .{ 16_384, 1 }, .{ 16_384, 1 }, .{ 16_384, 1 } } },
        .{ .mode = .burst, .prompt_len = 40_000, .steps = &.{ .{ chunk, 8 }, .{ chunk, 8 }, .{ 3_136, 1 }, .{ chunk, 8 }, .{ chunk, 8 }, .{ 3_136, 1 }, .{ chunk, 8 }, .{ chunk, 8 }, .{ 3_136, 1 } } },
        .{ .mode = .balanced, .prompt_len = 2_048, .steps = &.{ .{ 2_048, 2 }, .{ 4_096, 4 } } },
    };
    for (cases) |case| {
        const cfg = Qwen4EngineRuntime.buildSchedulerConfig(16, chunk, 7, lcfg, quickbatch.MEMORY_BUDGET_NOT_SET, case.mode);
        var sched = try quickbatch.Scheduler.init(alloc, cfg);
        defer sched.deinit();

        try sched.submit(.{ .request_id = 1, .prompt_tokens = long_prompt[0..64], .max_new_tokens = 1_000 });
        const first = try sched.planNextStep();
        try sched.commitPrefill(first.items[0].slot_handle, 64, 0);
        const alone = try sched.planNextStep();
        _ = try sched.commitDecode(alone.items[0].slot_handle, &.{7}, false, 0);

        for (2..5) |id| try sched.submit(.{ .request_id = id, .prompt_tokens = long_prompt[0..case.prompt_len], .max_new_tokens = 1_000 });
        for (case.steps) |expected| {
            const plan = try sched.planNextStep();
            try testing.expectEqual(quickbatch.StepKind.prefill_chunk, plan.stepKind());
            try testing.expectEqual(expected[0], plan.total_tokens);
            for (plan.slice()) |it| try sched.commitPrefill(it.slot_handle, it.token_count, 0);
            Qwen4EngineRuntime.recordPromptStep(&sched, case.mode, &plan, plan.total_tokens, @as(u64, plan.total_tokens) * 50 * std.time.ns_per_us);

            // The last prompt step has no prompt behind it, so decode goes on without an end.
            if (sched.slot_pool.prefilling_count == 0) break;
            for (0..expected[1]) |_| {
                const decode = try sched.planNextStep();
                try testing.expectEqual(quickbatch.StepKind.decode_batch, decode.stepKind());
                for (decode.slice()) |it| _ = try sched.commitDecode(it.slot_handle, &.{8}, false, 0);
                sched.recordStepDuration(.decode_batch, decode.total_tokens, 20 * std.time.ns_per_ms);
            }
        }
        try testing.expectEqual(@as(usize, 0), sched.slot_pool.prefilling_count);
    }
}

test "engine_entry (#415 PR 2): quickbatch + Ledger admission (N=1..16), id=0, max_tokens=0, background priority, exclusive dump, cancel matrix, and zero leaked slots" {
    const testing = std.testing;
    const alloc = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const vocab: u32 = 32;
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":32,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"eos_token_id":30},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const dump_path = try std.fmt.allocPrint(alloc, "{s}/excl_dump.bin", .{dir_path});
    defer alloc.free(dump_path);
    try testing.expect(Qwen4EngineRuntime.validateDumpPathAtOpen(alloc, dump_path).isOk());

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const open_args: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 64,
        .max_concurrent = 16,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"hint8\",\"prefill_chunk\":4}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var mv: Verdict = .{};
    const mh = vtable_mod.openForServe(&open_args, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);
    try testing.expect(mv.isOk());
    try testing.expectEqual(@as(u32, 16), minfo.max_concurrent);

    const HookCtx = struct {
        calls: u32 = 0,
        fn onPrefill(raw: ?*anyopaque, tokens: []const u32, row_sink: vtable_mod.PromptLogitsSink) Verdict {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.calls += 1;
            var buf: [4 * vocab]f32 = @splat(-10.0);
            for (0..tokens.len) |r| {
                buf[r * vocab + 5] = 5.0; // argmax = 5
            }
            row_sink.on_rows(row_sink.ctx, 0, tokens.len, buf[0 .. tokens.len * vocab]) catch {
                return Verdict.refuse(.failed, "sink write failed");
            };
            return Verdict.ok;
        }
    };
    const Rec = struct {
        finished: u32 = 0,
        last_reason: Reason = .failed,
        last_id: u64 = 999,
        emitted_tokens: u32 = 0,
        fn onEvent(raw: *anyopaque, id: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev.kind) {
                .tokens => self.emitted_tokens += @intCast(ev.tokens.len),
                .finished => {
                    self.finished += 1;
                    self.last_reason = ev.reason;
                    self.last_id = id;
                },
                else => {},
            }
            return .go;
        }
    };

    var rt_minfo = minfo;
    rt_minfo.prefill_chunk_size = 4;
    var hook_ctx: HookCtx = .{};
    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = mh,
        .model_info = rt_minfo,
        .host = host,
        .caps = .{ .logprobs = true, .batches = true, .prompt_logprobs = true },
        .prompt_logits_dump_path = try alloc.dupe(u8, dump_path),
        .test_prefill_all_logits_hook = HookCtx.onPrefill,
        .test_prefill_all_logits_ctx = @ptrCast(&hook_ctx),
    };
    try rt.initScheduler();
    defer {
        rt.deinitSchedulerOwned();
        if (rt.prompt_logits_dump_path) |dp| alloc.free(dp);
        rt.sampler_scratch.deinit(alloc);
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
    }

    const ledger = vtable_mod.ledgerPtr(mh);
    const prompt6 = [_]u32{ 1, 2, 3, 4, 5, 6 };

    // 1. Client `id == 0` and `max_tokens == 0` succeed cleanly with zero leaked Ledger slots/pages.
    {
        var rec0: Rec = .{};
        const sink0: Sink = .{ .ctx = @ptrCast(&rec0), .event = Rec.onEvent };
        try testing.expect(rt.submit(0, &.{
            .prompt = Span(u32).of(&prompt6),
            .max_tokens = 0,
            .prompt_logprobs = true,
            .sampling = .{ .temperature = 0.0 },
        }, sink0).isOk());
        while (rt.stepOnce()) {}
        try testing.expectEqual(@as(u32, 1), rec0.finished);
        try testing.expectEqual(@as(u64, 0), rec0.last_id);
        try testing.expectEqual(Reason.length, rec0.last_reason);
        try testing.expectEqual(@as(u32, 0), rec0.emitted_tokens);
        const st = ledger.statsAtomic();
        try testing.expectEqual(@as(u32, 0), st.live_slots + st.failed_slots + st.ending_slots);
        try testing.expectEqual(st.num_pages, st.free_pages);
    }

    // 2. Concurrent `N = 16` admission + priority mapping (`Request.background -> Priority.background`)
    //    + cancel mid-prefill & pending cancel -> every request receives `.finished`, 0 leaked slots/pages.
    {
        var recs: [16]Rec = @splat(.{});
        for (0..16) |i| {
            const sink_i: Sink = .{ .ctx = @ptrCast(&recs[i]), .event = Rec.onEvent };
            try testing.expect(rt.submit(@intCast(100 + i), &.{
                .prompt = Span(u32).of(&prompt6),
                .max_tokens = 1,
                .background = (i < 8),
                .sampling = .{ .temperature = 0.0 },
            }, sink_i).isOk());
        }
        // Drain inbox into Scheduler and inspect priority mapping directly.
        rt.drainInbox();
        const sched = &rt.scheduler.?;
        try testing.expectEqual(@as(usize, 16), sched.pendingCount());

        const tokens_before_failed = sched.prompt_tokens;
        const ns_before_failed = sched.prompt_ns;
        // Cancel half while pending in Scheduler; let remaining step through admission (config-only
        // prefill refuses `.unsupported`, which must fail cleanly and free every Ledger slot!).
        for (0..8) |i| rt.cancel(@intCast(100 + i));
        while (rt.stepOnce()) {}
        // Failed/cancelled 0-token prefill steps must NOT pollute `recordStepDuration`.
        try testing.expectEqual(tokens_before_failed, sched.prompt_tokens);
        try testing.expectEqual(ns_before_failed, sched.prompt_ns);

        for (0..8) |i| {
            try testing.expectEqual(@as(u32, 1), recs[i].finished);
            try testing.expectEqual(Reason.cancelled, recs[i].last_reason);
        }
        for (8..16) |i| {
            try testing.expectEqual(@as(u32, 1), recs[i].finished);
            try testing.expectEqual(Reason.failed, recs[i].last_reason);
        }
        const st = ledger.statsAtomic();
        try testing.expectEqual(@as(u32, 0), st.live_slots + st.failed_slots + st.ending_slots);
        try testing.expectEqual(st.num_pages, st.free_pages);
    }

    // 3. Exclusive `prompt_logits_dump` request does not interleave with a concurrent normal request,
    //    and registers zero checkpoint handles in `Ledger.recurrent_checkpoints`.
    {
        var rec_excl: Rec = .{};
        var rec_norm: Rec = .{};
        try testing.expect(rt.submit(201, &.{
            .prompt = Span(u32).of(&prompt6),
            .max_tokens = 1,
            .prompt_logprobs = true,
            .sampling = .{ .temperature = 0.0 },
        }, .{ .ctx = @ptrCast(&rec_excl), .event = Rec.onEvent }).isOk());
        try testing.expect(rt.submit(202, &.{
            .prompt = Span(u32).of(&prompt6),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0.0 },
        }, .{ .ctx = @ptrCast(&rec_norm), .event = Rec.onEvent }).isOk());

        // First step runs chunk 0 (4/6 tokens) of exclusive dump request 201 alone (`active_lane_count == 1`).
        try testing.expect(rt.stepOnce());
        try testing.expectEqual(@as(u32, 1), rt.active_lane_count);
        // While any request is live, `cTrim` refusal invariant holds (`live_reqs.items.len > 0`).
        try testing.expect(rt.live_reqs.items.len > 0);
        // While exclusive request is active, zero recurrent checkpoints are registered in Ledger.
        for (rt.lanes) |ln| {
            if (ln.active) {
                try testing.expectEqual(@as(u64, 0), try ledger.seqRecurrentHandle(ln.seq));
            }
        }
        // Finish both requests cleanly.
        while (rt.stepOnce()) {}
        try testing.expectEqual(@as(usize, 0), rt.live_reqs.items.len);
        try testing.expectEqual(@as(u32, 1), rec_excl.finished);
        try testing.expectEqual(Reason.length, rec_excl.last_reason);
        try testing.expectEqual(@as(u32, 1), rec_norm.finished);
        const st = ledger.statsAtomic();
        try testing.expectEqual(@as(u32, 0), st.live_slots + st.failed_slots + st.ending_slots);
        try testing.expectEqual(st.num_pages, st.free_pages);
    }

    // 4. Bug-hunt regression: `poisonSlot` at `cur_len == context_window` still fails closed.
    {
        var sl_u64: u64 = 0;
        var cached_u32: u32 = 0;
        const hint: CacheHint = .{};
        try testing.expect(vtable_mod.vtable.alloc_slot.?(mh, 1, Span(u32).of(&prompt6), &hint, &sl_u64, &cached_u32).isOk());
        defer vtable_mod.vtable.free_slot.?(mh, sl_u64, 0, 0);
        const s0: u32 = @intCast(sl_u64);
        try testing.expectEqual(@as(u32, 64), try vtable_mod.advanceSlotForTest(mh, s0, 64));
        try vtable_mod.poisonSlotForTest(mh, s0);
        try testing.expect(!vtable_mod.slotPositionSnapshotForTest(mh, s0).usable);
        try testing.expectEqual(Verdict.Code.failed, vtable_mod.vtable.rewind_slot.?(mh, sl_u64, 64).code);
        try testing.expect(vtable_mod.vtable.rewind_slot.?(mh, sl_u64, 0).isOk());
        try testing.expect(vtable_mod.slotPositionSnapshotForTest(mh, s0).usable);
    }
}

test "engine_entry (#415 PR 2): FailingAllocator OOM sweep on initScheduler and submit leaves zero leaks" {
    const testing = std.testing;
    const alloc = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":32,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"eos_token_id":30},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const DummySink = struct {
        fn onEvent(_: *anyopaque, _: u64, _: *const Event) callconv(.c) Action {
            return .go;
        }
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const sink: Sink = .{ .ctx = @ptrCast(&dummy_ctx), .event = DummySink.onEvent };
    const open_args: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 64,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var mv: Verdict = .{};
    const mh = vtable_mod.openForServe(&open_args, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);
    try testing.expect(mv.isOk());

    const prompt = [_]u32{ 1, 2, 3, 4 };
    for (0..12) |fail_idx| {
        var fa = testing.FailingAllocator.init(alloc, .{ .fail_index = fail_idx });
        const fa_alloc = fa.allocator();
        var rt: Qwen4EngineRuntime = .{
            .allocator = fa_alloc,
            .model_handle = mh,
            .model_info = minfo,
            .host = host,
            .caps = .{ .logprobs = true, .batches = true },
        };
        defer {
            rt.deinitSchedulerOwned();
            for (rt.inbox_submit.items) |q| rt.freeReq(q);
            rt.inbox_submit.deinit(fa_alloc);
            rt.live_reqs.deinit(fa_alloc);
        }
        rt.initScheduler() catch |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        const sv = rt.submit(1, &.{ .prompt = Span(u32).of(&prompt), .max_tokens = 2 }, sink);
        if (!sv.isOk()) {
            try testing.expectEqual(Verdict.Code.failed, sv.code);
        }
    }
}

test "engine_entry (PR A1): ABI 7 setReadyPlaces, N=100 (>64) slots, and 256K (>4 GiB page) Ledger+Scheduler" {
    const testing = std.testing;
    const alloc = testing.allocator;

    // 1. N=100 (> old 64 cap) slots with ready-place gating: only `ready_places` admit, rest wait.
    {
        const ledger_cfg: quickcache.LedgerConfig = .{
            .num_pages = 100,
            .page_size = 16384,
            .bytes_per_page = 389 * 1024 * 1024,
            .max_slots = 100,
            .state_kinds = .hybrid,
        };
        var ledger = try quickcache.Ledger.init(alloc, ledger_cfg);
        defer ledger.deinit();

        const sched_cfg = Qwen4EngineRuntime.buildSchedulerConfig(
            100,
            18432,
            0,
            ledger.config(),
            @as(u64, 100) * ledger_cfg.bytes_per_page,
            .balanced,
        );
        try testing.expectEqual(@as(u16, 100), sched_cfg.max_batch_size);
        try testing.expectEqual(@as(u32, 2048), sched_cfg.interleave_prefill_chunk_tokens);
        try testing.expectEqual(@as(u32, 150), sched_cfg.interleave_min_pause_ms);
        try testing.expectEqual(@as(u32, 1000), sched_cfg.interleave_max_pause_ms);

        var sched = try quickbatch.Scheduler.initWithLedger(alloc, sched_cfg, &ledger);
        defer sched.deinit();
        try sched.setReadyPlaces(1);

        const prompt = [_]i32{ 1, 2, 3, 4 };
        for (0..100) |i| {
            try sched.submit(.{
                .request_id = @intCast(i + 1),
                .prompt_tokens = &prompt,
                .max_new_tokens = 4,
                .skip_prefix_cache = true,
            });
        }

        // With `ready_places = 1`, only 1 slot admits while 99 stay queued.
        const p1 = try sched.planNextStep();
        try testing.expectEqual(quickbatch.StepKind.prefill_chunk, p1.stepKind());
        try testing.expectEqual(@as(usize, 1), sched.slot_pool.activeSlots().len);
        try testing.expectEqual(@as(usize, 99), sched.pendingCount());

        // Raising `ready_places = 100` admits all 100 slots (> old 64 cap) on the next plan!
        try sched.setReadyPlaces(100);
        const p2 = try sched.planNextStep();
        try testing.expectEqual(quickbatch.StepKind.prefill_chunk, p2.stepKind());
        try testing.expectEqual(@as(usize, 100), sched.slot_pool.activeSlots().len);
        try testing.expectEqual(@as(usize, 0), sched.pendingCount());

        // Clean up active slots before deinit.
        for (0..100) |i| _ = sched.cancel(@intCast(i + 1)) catch {};
    }

    // 2. 256K context with > 4 GiB per-place page (`5 GiB` > u32 max) opens Ledger + Scheduler cleanly.
    {
        const five_gib: u64 = 5 * 1024 * 1024 * 1024;
        const ledger_cfg: quickcache.LedgerConfig = .{
            .num_pages = 32,
            .page_size = 262144,
            .bytes_per_page = five_gib,
            .max_slots = 32,
            .state_kinds = .hybrid,
        };
        var ledger = try quickcache.Ledger.init(alloc, ledger_cfg);
        defer ledger.deinit();

        const sched_cfg = Qwen4EngineRuntime.buildSchedulerConfig(
            32,
            18432,
            0,
            ledger.config(),
            @as(u64, 32) * five_gib,
            .balanced,
        );
        var sched = try quickbatch.Scheduler.initWithLedger(alloc, sched_cfg, &ledger);
        defer sched.deinit();
        try sched.setReadyPlaces(1);
    }
}

test "engine_entry (#428 review #1 & #3): N=1 queued demand preserves solo mode and planNextStep OOM finishes active+pending without spin" {
    const testing = std.testing;
    const alloc = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io_t = std.Io.Threaded.global_single_threaded.io();
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":32,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"eos_token_id":30},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io_t, .{ .sub_path = "config.json", .data = cfg_json });
    const dir_path = try tmp.dir.realPathFileAlloc(io_t, ".", alloc);
    defer alloc.free(dir_path);

    const HostNoop = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const TrackSink = struct {
        finished: bool = false,
        reason: Reason = .stop,
        verdict: Verdict = Verdict.ok,
        fn onEvent(raw: *anyopaque, _: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev.kind == .finished) {
                self.finished = true;
                self.reason = ev.reason;
                self.verdict = ev.verdict;
            }
            return .go;
        }
    };
    var dummy: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy), .log = HostNoop.log, .wake = HostNoop.wake };
    const open_args: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 64,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var mv: Verdict = .{};
    const mh = vtable_mod.openForServe(&open_args, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);
    try testing.expect(mv.isOk());

    // Part A (Review #1): with max_concurrent=1, an ACTIVE solo lane (`spec_active=true`, `can_pipe_plain=true`)
    // MUST keep both flags intact when a second request is queued in `pending` (`spec_disabled_conc == false`).
    // On pre-fix 30bade5c (`total_want = 1 + 1 >= 2`), `ensureConcurrencyState` flipped both flags to `false`
    // and incremented `spec_disabled_concurrency_count` to 1.
    {
        var rt: Qwen4EngineRuntime = .{
            .allocator = alloc,
            .model_handle = mh,
            .model_info = minfo,
            .host = host,
            .caps = .{ .logprobs = true, .batches = true },
        };
        defer {
            rt.lanes[0].active = false;
            rt.active_lane_count = 0;
            rt.failAllActiveAndPending(Verdict.ok);
            rt.deinitSchedulerOwned();
            rt.pending_reqs.deinit(alloc);
            rt.inbox_submit.deinit(alloc);
            rt.live_reqs.deinit(alloc);
        }
        try rt.initScheduler();
        var s1: TrackSink = .{};
        var s2: TrackSink = .{};
        const p = [_]u32{ 1, 2, 3, 4 };
        try testing.expect(rt.submit(1, &.{ .prompt = Span(u32).of(&p), .max_tokens = 4 }, .{ .ctx = @ptrCast(&s1), .event = TrackSink.onEvent }).isOk());
        try testing.expect(rt.submit(2, &.{ .prompt = Span(u32).of(&p), .max_tokens = 4 }, .{ .ctx = @ptrCast(&s2), .event = TrackSink.onEvent }).isOk());
        rt.drainInbox();
        // Mark lane 0 as an active solo speculative+pipelined lane while req 2 waits in Scheduler.pending.
        rt.lanes[0].active = true;
        rt.lanes[0].req = rt.live_reqs.items[0];
        rt.lanes[0].gpu_slot = 0;
        rt.lanes[0].spec_active = true;
        rt.lanes[0].can_pipe_plain = true;
        rt.active_lane_count = 1;
        try testing.expectEqual(@as(usize, 2), rt.scheduler.?.pendingCount());
        try testing.expectEqual(@as(u32, 1), rt.concurrentDemand());
        rt.ensureConcurrencyState();
        try testing.expect(rt.lanes[0].spec_active);
        try testing.expect(rt.lanes[0].can_pipe_plain);
        try testing.expect(!rt.lanes[0].spec_disabled_concurrency);
        try testing.expectEqual(@as(u64, 0), rt.spec_disabled_concurrency_count.load(.acquire));
    }

    // Part B (Review #3): planNextStep OOM fails BOTH active and pending requests without spinning.
    {
        var fa = testing.FailingAllocator.init(alloc, .{ .fail_index = std.math.maxInt(usize) });
        const ledger = vtable_mod.ledgerPtr(mh);
        const scfg = Qwen4EngineRuntime.buildSchedulerConfig(1, 512, 0, ledger.config(), quickbatch.MEMORY_BUDGET_NOT_SET, .balanced);
        var rt: Qwen4EngineRuntime = .{
            .allocator = alloc,
            .model_handle = mh,
            .model_info = minfo,
            .host = host,
            .caps = .{ .logprobs = true, .batches = true },
        };
        defer {
            rt.deinitSchedulerOwned();
            rt.pending_reqs.deinit(alloc);
            rt.inbox_submit.deinit(alloc);
            rt.live_reqs.deinit(alloc);
        }
        try rt.ensureLaneStorage(1, vtable_mod.groupRequests(mh));
        rt.scheduler = try quickbatch.Scheduler.initWithLedger(fa.allocator(), scfg, ledger);

        var s1: TrackSink = .{};
        var s2: TrackSink = .{};
        const p = [_]u32{ 1, 2, 3, 4 };
        try testing.expect(rt.submit(10, &.{ .prompt = Span(u32).of(&p), .max_tokens = 4 }, .{ .ctx = @ptrCast(&s1), .event = TrackSink.onEvent }).isOk());
        try testing.expect(rt.submit(11, &.{ .prompt = Span(u32).of(&p), .max_tokens = 4 }, .{ .ctx = @ptrCast(&s2), .event = TrackSink.onEvent }).isOk());
        rt.drainInbox();
        try testing.expectEqual(@as(usize, 2), rt.pending_reqs.count());

        // Arm the FailingAllocator right before planNextStep so Scheduler allocation fails with OOM.
        fa.fail_index = fa.alloc_index;
        const more = rt.stepOnce();
        try testing.expect(!more);
        try testing.expect(rt.scheduler_faulted);
        try testing.expectEqual(@as(usize, 0), rt.pending_reqs.count());
        try testing.expectEqual(@as(u32, 0), rt.active_lane_count);
        try testing.expect(s1.finished);
        try testing.expectEqual(Reason.failed, s1.reason);
        try testing.expect(s2.finished);
        try testing.expectEqual(Reason.failed, s2.reason);
        // Subsequent stepOnce() stays false (no worker spin).
        try testing.expect(!rt.stepOnce());
    }

    // Part C (#428 group 40): runIdleHookForTest runs on the worker (Ledger owner) when idle and refuses when busy.
    {
        var open_req = open_args;
        var einfo: Info = undefined;
        var ev: Verdict = .{};
        const rt = Qwen4EngineRuntime.open(&open_req, &einfo, &ev) orelse return error.TestUnexpectedResult;
        const handle = try EngineHandles.register(rt);
        defer EngineHandles.closeHandle(handle);

        const Hook = struct {
            ran_on_worker: bool = false,
            fn run(ctx_ptr: *anyopaque, model_h: *anyopaque) void {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                const seq = vtable_mod.ledgerPtr(model_h).open() catch return;
                _ = vtable_mod.ledgerPtr(model_h).end(seq, 0, null) catch {};
                self.ran_on_worker = true;
            }
        };
        var h: Hook = .{};
        try testing.expect(runIdleHookForTest(handle, Hook.run, @ptrCast(&h)));
        try testing.expect(h.ran_on_worker);

        // When a lane is active, runIdleHookForTest refuses immediately and runIdleHookWaitForTest times out.
        h.ran_on_worker = false;
        rt.mu.lockUncancelable(io);
        rt.active_lane_count = 1;
        rt.mu.unlock(io);
        try testing.expect(!runIdleHookForTest(handle, Hook.run, @ptrCast(&h)));
        try testing.expect(!h.ran_on_worker);
        try testing.expect(!runIdleHookWaitForTest(handle, Hook.run, @ptrCast(&h), 20 * std.time.ns_per_ms));
        try testing.expect(!h.ran_on_worker);

        // When the lane finishes and wakes condvar while runIdleHookWaitForTest is waiting, it runs on the worker.
        const Clearer = struct {
            r: *Qwen4EngineRuntime,
            fn run(self: @This()) void {
                self.r.mu.lockUncancelable(io);
                while (self.r.test_idle_waiters == 0 and !self.r.closing) {
                    self.r.mu.unlock(io);
                    std.Thread.yield() catch {};
                    self.r.mu.lockUncancelable(io);
                }
                self.r.active_lane_count = 0;
                self.r.cond.broadcast(io);
                self.r.mu.unlock(io);
            }
        };
        const t = try std.Thread.spawn(.{}, Clearer.run, .{Clearer{ .r = rt }});
        defer t.join();
        try testing.expect(runIdleHookWaitForTest(handle, Hook.run, @ptrCast(&h), 5 * std.time.ns_per_s));
        try testing.expect(h.ran_on_worker);
    }
}

test "engine_entry: linear MTP stochastic verify preserves exact target distribution (full + Top-K) and is bit-deterministic per seed" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var scratch: Qwen4EngineRuntime.SamplerScratch = .{};
    defer scratch.deinit(alloc);

    // 4-node linear MTP chain: root(0) -> d1(tok=1) -> d2(tok=2) -> d3(tok=0).
    var pr: spec_decode.PackedRound = .{
        .round = 7,
        .tree = .{},
        .len = 4,
    };
    pr.tree.len = 4;
    pr.tree.nodes[0] = .{ .token_id = 0, .parent = null, .depth = 0 };
    pr.tree.nodes[1] = .{ .token_id = 1, .parent = 0, .depth = 1 };
    pr.tree.nodes[2] = .{ .token_id = 2, .parent = 1, .depth = 2 };
    pr.tree.nodes[3] = .{ .token_id = 0, .parent = 2, .depth = 3 };
    pr.tokens_u32[0] = 0;
    pr.tokens_u32[1] = 1;
    pr.tokens_u32[2] = 2;
    pr.tokens_u32[3] = 0;

    // 6-token toy vocab; card sampling (T=0.7, top_k=4, top_p=0.8, min_p=0.05) and unfiltered (T=1.0).
    const rows = [4][6]f32{
        .{ 0.8, 1.35, 1.05, 0.25, -0.4, -1.2 },
        .{ 0.5, 0.9, 1.45, 0.65, -0.3, -1.0 },
        .{ 1.25, 0.7, 0.4, 0.95, 0.1, -0.8 },
        .{ 0.6, 1.1, 0.9, 0.8, 0.2, -0.5 },
    };
    const full_views = [4]?[]const f32{ &rows[0], &rows[1], &rows[2], &rows[3] };

    // Build exact sorted Top-4 arrays matching GPU `verifySpeculativeTreeTopK`.
    const k_top: usize = 4;
    var tk_vals: [4 * k_top]f32 = undefined;
    var tk_ids: [4 * k_top]i32 = undefined;
    for (0..4) |r| {
        var order = [6]usize{ 0, 1, 2, 3, 4, 5 };
        for (0..6) |i| {
            for (i + 1..6) |j| {
                if (rows[r][order[j]] > rows[r][order[i]]) {
                    const tmp = order[i];
                    order[i] = order[j];
                    order[j] = tmp;
                }
            }
        }
        for (0..k_top) |ki| {
            tk_vals[r * k_top + ki] = rows[r][order[ki]];
            tk_ids[r * k_top + ki] = @intCast(order[ki]);
        }
    }

    const card_samp: Sampling = .{ .temperature = 0.7, .top_k = k_top, .top_p = 0.8, .min_p = 0.05, .seeded = true, .seed = 1234 };
    const unfilt_samp: Sampling = .{ .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0, .seeded = true, .seed = 4321 };

    // 1. Position-keyed target draw + `quickdraft.verifyGreedyWithOptions`: deterministic per seed,
    //    0-ULP full vs Top-K parity, and bit-identical across plain (drafts off), width-1, and width-3.
    const topk_src: Qwen4EngineRuntime.RowLogitSource = .{ .topk = .{ .k = k_top, .vals = &tk_vals, .ids = &tk_ids } };
    const full_src: Qwen4EngineRuntime.RowLogitSource = .{ .full = &full_views };
    for (0..64) |si| {
        const seed: u64 = 1234 + @as(u64, si);
        var tgt_f: [4]u32 = @splat(0);
        var tgt_t: [4]u32 = @splat(0);
        const vis_f = Qwen4EngineRuntime.drawTargetTokensLazyFromSourceWithMasks(alloc, &scratch, &pr, full_src, card_samp, .{}, seed, 1, &.{}, 32, &tgt_f);
        const vis_t = Qwen4EngineRuntime.drawTargetTokensLazyFromSourceWithMasks(alloc, &scratch, &pr, topk_src, card_samp, .{}, seed, 1, &.{}, 32, &tgt_t);
        try testing.expectEqual(vis_f, vis_t);
        const vf = try spec_decode.quickdraft.verifyGreedyWithOptions(&pr.tree, &.{ @intCast(tgt_f[0]), @intCast(tgt_f[1]), @intCast(tgt_f[2]), @intCast(tgt_f[3]) }, .{ .eos_tokens = &.{}, .max_emit_tokens = 32 });
        const vt = try spec_decode.quickdraft.verifyGreedyWithOptions(&pr.tree, &.{ @intCast(tgt_t[0]), @intCast(tgt_t[1]), @intCast(tgt_t[2]), @intCast(tgt_t[3]) }, .{ .eos_tokens = &.{}, .max_emit_tokens = 32 });
        try testing.expectEqual(vis_f, vf.kvCommitLen());
        try testing.expectEqual(vf.draftAcceptedCount(), vt.draftAcceptedCount());
        try testing.expectEqual(vf.bonus_token, vt.bonus_token);
        try testing.expectEqualSlices(i32, vf.emitted_tokens[0..vf.emitted_len], vt.emitted_tokens[0..vt.emitted_len]);

        // Plain position-keyed draw at pos 1..emitted_len matches emitted tokens bit-for-bit!
        for (0..vf.emitted_len) |ei| {
            const plain_tok = Qwen4EngineRuntime.sampleNextTokenSliceWithUniform(
                alloc,
                &scratch,
                &rows[ei],
                card_samp,
                .{},
                Qwen4EngineRuntime.targetDrawUniform(seed, 1 + ei),
            );
            try testing.expectEqual(plain_tok, @as(u32, @intCast(vf.emitted_tokens[ei])));
        }
    }

    // 2. Multi-step sequence invariance: plain (no drafts), fixed width-1, fixed width-3, and
    //    alternating width (1, 3, 2, ...) over a 16-step deterministic model produce 4 identical texts.
    {
        const seq_len: usize = 16;
        const seq_seed: u64 = 0x51a7_c0de;
        const modelRow = struct {
            fn at(pos: usize) [6]f32 {
                var r: [6]f32 = undefined;
                for (0..6) |t| {
                    const phase: f32 = @floatFromInt((pos * 7 + t * 13) % 11);
                    r[t] = (phase - 5.0) * 0.25;
                }
                return r;
            }
        }.at;

        var plain_seq: [seq_len]u32 = undefined;
        for (0..seq_len) |p| {
            const r = modelRow(p);
            plain_seq[p] = Qwen4EngineRuntime.sampleNextTokenSliceWithUniform(
                alloc,
                &scratch,
                &r,
                card_samp,
                .{},
                Qwen4EngineRuntime.targetDrawUniform(seq_seed, p),
            );
        }

        const schedules = [_][]const usize{
            &.{1},
            &.{3},
            &.{ 1, 3, 2, 1, 2, 3 },
        };
        for (schedules) |sched| {
            var got_seq: [seq_len]u32 = undefined;
            var pos: usize = 0;
            var round_i: usize = 0;
            while (pos < seq_len) : (round_i += 1) {
                const rem = seq_len - pos;
                const d_cnt: usize = @min(sched[round_i % sched.len], rem - 1);
                const w: usize = 1 + d_cnt;
                var r_pr: spec_decode.PackedRound = .{
                    .round = @intCast(round_i + 1),
                    .len = w,
                    .tree = .{},
                    .tokens_u32 = @splat(0),
                    .parents = @splat(-1),
                };
                r_pr.tree.len = @intCast(w);
                r_pr.tree.nodes[0] = .{ .token_id = 0, .parent = null, .depth = 0 };
                var row_bufs: [4][6]f32 = undefined;
                var row_views: [4]?[]const f32 = @splat(null);
                row_bufs[0] = modelRow(pos);
                row_views[0] = &row_bufs[0];
                for (1..w) |di| {
                    // Arbitrary draft tokens (mix of high/low probability) to exercise accept & reject.
                    const draft_tok: u32 = @intCast((pos + di * 2) % 6);
                    r_pr.tree.nodes[di] = .{ .token_id = @intCast(draft_tok), .parent = @intCast(di - 1), .depth = @intCast(di) };
                    r_pr.tokens_u32[di] = draft_tok;
                    row_bufs[di] = modelRow(pos + di);
                    row_views[di] = &row_bufs[di];
                }
                var eval_t: [4]u32 = @splat(0);
                _ = Qwen4EngineRuntime.drawTargetTokensLazyFromSourceWithMasks(
                    alloc,
                    &scratch,
                    &r_pr,
                    .{ .full = row_views[0..w] },
                    card_samp,
                    .{},
                    seq_seed,
                    pos,
                    &.{},
                    rem,
                    eval_t[0..w],
                );
                var tgt_i32: [4]i32 = @splat(0);
                for (0..w) |i| tgt_i32[i] = @intCast(eval_t[i]);
                const vr = try spec_decode.quickdraft.verifyGreedyWithOptions(&r_pr.tree, tgt_i32[0..w], .{ .eos_tokens = &.{}, .max_emit_tokens = rem });
                for (0..vr.emitted_len) |ei| {
                    got_seq[pos + ei] = @intCast(vr.emitted_tokens[ei]);
                }
                pos += vr.emitted_len;
            }
            try testing.expectEqualSlices(u32, &plain_seq, &got_seq);
        }
    }

    // 3. Unbiased target distribution & exact acceptance probability `P(accept d) = p(d)` across 20,000 seeds.
    const N_TRIALS: usize = 20_000;
    const arms = [_]Sampling{ card_samp, unfilt_samp };
    for (arms) |samp| {
        const exact_dist = Qwen4EngineRuntime.buildFilteredRowDistWithMasks(alloc, &scratch, &rows[0], samp, .{});
        var p_exact: [6]f64 = @splat(0.0);
        for (0..6) |t| p_exact[t] = exact_dist.probOf(@intCast(t));

        var counts_ok: [6]usize = @splat(0);
        var acc_count: usize = 0;
        for (0..N_TRIALS) |ti| {
            const seed: u64 = 0x51a7_0000 + @as(u64, ti);
            var eval_t: [4]u32 = @splat(0);
            _ = Qwen4EngineRuntime.drawTargetTokensLazyFromSourceWithMasks(alloc, &scratch, &pr, full_src, samp, .{}, seed, 0, &.{}, 32, &eval_t);
            const vr = try spec_decode.quickdraft.verifyGreedyWithOptions(&pr.tree, &.{ @intCast(eval_t[0]), @intCast(eval_t[1]), @intCast(eval_t[2]), @intCast(eval_t[3]) }, .{ .eos_tokens = &.{}, .max_emit_tokens = 32 });
            counts_ok[@intCast(vr.emitted_tokens[0])] += 1;
            if (vr.draftAcceptedCount() >= 1) acc_count += 1;
        }
        var max_err_ok: f64 = 0.0;
        for (0..6) |t| {
            const e_ok = @abs(@as(f64, @floatFromInt(counts_ok[t])) / @as(f64, N_TRIALS) - p_exact[t]);
            if (e_ok > max_err_ok) max_err_ok = e_ok;
        }
        try testing.expect(max_err_ok < 0.015);
        // Draft 1 is token 1 (`pr.tree.nodes[1].token_id == 1`); acceptance rate MUST match `p_exact[1]`.
        const acc_rate = @as(f64, @floatFromInt(acc_count)) / @as(f64, N_TRIALS);
        try testing.expect(@abs(acc_rate - p_exact[1]) < 0.015);
    }

    // 4. Laziness: rejected branch row = `null` is never touched (`visited == 1` when root rejects).
    {
        var tree_pr: spec_decode.PackedRound = .{
            .round = 1,
            .len = 3,
            .tree = .{},
            .tokens_u32 = @splat(0),
            .parents = @splat(-1),
        };
        tree_pr.tree.len = 3;
        tree_pr.tree.nodes[0] = .{ .token_id = 0, .parent = null, .depth = 0 };
        tree_pr.tree.nodes[1] = .{ .token_id = 5, .parent = 0, .depth = 1 }; // token 5 has prob 0 under top_k=4
        tree_pr.tree.nodes[2] = .{ .token_id = 4, .parent = 0, .depth = 1 }; // token 4 has prob 0 under top_k=4
        const sparse_views = [3]?[]const f32{ &rows[0], null, null };
        var eval_t: [3]u32 = @splat(0);
        const vis = Qwen4EngineRuntime.drawTargetTokensLazyFromSourceWithMasks(alloc, &scratch, &tree_pr, .{ .full = &sparse_views }, card_samp, .{}, 1234, 0, &.{}, 32, &eval_t);
        try testing.expectEqual(@as(usize, 1), vis);
    }
}

test "engine_entry (#434 review W1, W2, S1, T1): pending cancel wakes worker, setReadyPlaces fails closed, N=1 skips pool snapshots, prefill_chunks logs committed step_len and t_step0 excludes flush" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const io_t = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":32,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"eos_token_id":30},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io_t, .{ .sub_path = "config.json", .data = cfg_json });
    const dir_path = try tmp.dir.realPathFileAlloc(io_t, ".", alloc);
    defer alloc.free(dir_path);

    const LogCapture = struct {
        count: std.atomic.Value(u32) = .init(0),
        fn log(raw: *anyopaque, _: *const LogMsg) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.count.fetchAdd(1, .acq_rel);
        }
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const WaitSink = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: Reason = .failed,
        sleep_ms_on_tok: u32 = 0,
        fn onEvent(raw: *anyopaque, _: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const ev_io = std.Io.Threaded.global_single_threaded.io();
            if (ev.kind == .tokens and self.sleep_ms_on_tok > 0) {
                std.Io.sleep(ev_io, .fromMilliseconds(self.sleep_ms_on_tok), .awake) catch {};
            }
            if (ev.kind == .finished) {
                self.mu.lockUncancelable(ev_io);
                self.done = true;
                self.reason = ev.reason;
                self.cond.broadcast(ev_io);
                self.mu.unlock(ev_io);
            }
            return .go;
        }
        fn isDone(self: *@This()) bool {
            const ev_io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(ev_io);
            defer self.mu.unlock(ev_io);
            return self.done;
        }
    };

    var log_cap: LogCapture = .{};
    const host: Host = .{ .ctx = @ptrCast(&log_cap), .log = LogCapture.log, .wake = LogCapture.wake };
    const open_args: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 512,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"hint8\",\"prefill_chunk\":64}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var mv: Verdict = .{};
    const mh = vtable_mod.openForServe(&open_args, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);
    try testing.expect(mv.isOk());

    // S1: With no extra pool blocks, pollPoolBlockReady and requestPoolBlockIfNeeded do NOT bump snapshots.
    {
        try testing.expect(!vtable_mod.hasExtraPoolBlocks(mh));
        const seq_before = vtable_mod.debugMemSnapSeq(mh);
        try testing.expectEqual(@as(?u32, null), vtable_mod.pollPoolBlockReady(mh));
        try testing.expect(!vtable_mod.requestPoolBlockIfNeeded(mh, 4, null, null));
        try testing.expectEqual(seq_before, vtable_mod.debugMemSnapSeq(mh));
    }

    // W2: setSchedulerReadyPlaces(> max_batch_size) fails closed (`scheduler_faulted = true`) and logs.
    {
        var rt: Qwen4EngineRuntime = .{
            .allocator = alloc,
            .model_handle = mh,
            .model_info = minfo,
            .host = host,
            .caps = .{ .logprobs = true, .batches = true },
        };
        defer {
            rt.failAllActiveAndPending(Verdict.ok);
            rt.deinitSchedulerOwned();
            rt.pending_reqs.deinit(alloc);
            rt.inbox_submit.deinit(alloc);
            rt.live_reqs.deinit(alloc);
        }
        try rt.initScheduler();
        const logs_before = log_cap.count.load(.acquire);
        rt.setSchedulerReadyPlaces(rt.scheduler.?.cfg.max_batch_size + 1, "test.w2");
        try testing.expect(rt.scheduler_faulted);
        try testing.expect(log_cap.count.load(.acquire) > logs_before);
        var s: WaitSink = .{};
        const p = [_]u32{ 1, 2, 3, 4 };
        try testing.expect(rt.submit(201, &.{ .prompt = Span(u32).of(&p), .max_tokens = 2 }, .{ .ctx = @ptrCast(&s), .event = WaitSink.onEvent }).isOk());
        try testing.expect(!rt.stepOnce());
        try testing.expect(s.isDone());
        try testing.expectEqual(Reason.failed, s.reason);
    }

    // W1: Request pending in Scheduler with 0 active lanes (worker sleeping on `cond`): cancel() MUST
    // wake the worker and deliver `.finished(.cancelled)` with no subsequent submit.
    {
        var rt: Qwen4EngineRuntime = .{
            .allocator = alloc,
            .model_handle = mh,
            .model_info = minfo,
            .host = host,
            .caps = .{ .logprobs = true, .batches = true },
        };
        try rt.initScheduler();
        // Hold ready_places at 0 so the submitted request stays pending in Scheduler with 0 active lanes.
        rt.setSchedulerReadyPlaces(0, "test.w1_gate");
        try testing.expect(!rt.scheduler_faulted);
        // Release Ledger ownership to the worker thread, just like `cOpen`.
        try vtable_mod.ledgerPtr(mh).releaseOwnerForHandoff();
        const worker = try std.Thread.spawn(.{}, Qwen4EngineRuntime.workerMain, .{&rt});
        defer {
            rt.mu.lockUncancelable(io_t);
            rt.closing = true;
            rt.cond.broadcast(io_t);
            rt.mu.unlock(io_t);
            worker.join();
            vtable_mod.ledgerPtr(mh).claimOwnerThread() catch {};
            rt.inbox_submit.deinit(alloc);
            rt.live_reqs.deinit(alloc);
        }

        var s: WaitSink = .{};
        const p = [_]u32{ 1, 2, 3, 4 };
        try testing.expect(rt.submit(301, &.{ .prompt = Span(u32).of(&p), .max_tokens = 4 }, .{ .ctx = @ptrCast(&s), .event = WaitSink.onEvent }).isOk());
        // Wait until the worker drains the inbox into Scheduler's pending queue and goes to sleep.
        var waited_pending = false;
        for (0..200) |_| {
            var st: Status = .{};
            rt.status(&st);
            if (st.running == 0 and st.waiting == 1) {
                rt.mu.lockUncancelable(io_t);
                const inbox_empty = (rt.inbox_submit.items.len == 0);
                rt.mu.unlock(io_t);
                if (inbox_empty) {
                    waited_pending = true;
                    break;
                }
            }
            std.Io.sleep(io_t, .fromMilliseconds(2), .awake) catch {};
        }
        try testing.expect(waited_pending);
        // Give worker 10 ms to settle into `cond.waitUncancelable` with `active_lane_count == 0`.
        std.Io.sleep(io_t, .fromMilliseconds(10), .awake) catch {};

        // Cancel the pending request with NO further submit: worker MUST wake and finish it!
        rt.cancel(301);
        for (0..250) |_| {
            if (s.isDone()) break;
            std.Io.sleep(io_t, .fromMilliseconds(2), .awake) catch {};
        }
        try testing.expect(s.isDone());
        try testing.expectEqual(Reason.cancelled, s.reason);
    }

    // T1: (a) failed prefill logs 0 chunks, committed multi-chunk prefill logs committed `step_len`
    //     summing to exact prompt length; (b) `t_step0` in `.prefill_chunk` excludes flush streaming time.
    {
        const dump_path = try std.fmt.allocPrint(alloc, "{s}/t1_dump.bin", .{dir_path});
        defer alloc.free(dump_path);
        try testing.expect(Qwen4EngineRuntime.validateDumpPathAtOpen(alloc, dump_path).isOk());

        const MockPf = struct {
            vocab: usize,
            fn hook(raw: ?*anyopaque, toks: []const u32, row_sink: vtable_mod.PromptLogitsSink) Verdict {
                const self: *@This() = @ptrCast(@alignCast(raw.?));
                var buf: [64 * 32]f32 = @splat(0.0);
                const n = toks.len * self.vocab;
                row_sink.on_rows(row_sink.ctx, 0, toks.len, buf[0..n]) catch return Verdict.refuse(.failed, "sink failed");
                return Verdict.ok;
            }
        };
        var mock_pf: MockPf = .{ .vocab = @intCast(minfo.vocab_size) };

        var rt: Qwen4EngineRuntime = .{
            .allocator = alloc,
            .model_handle = mh,
            .model_info = minfo,
            .host = host,
            .caps = .{ .logprobs = true, .batches = true, .prompt_logprobs = true },
            .prompt_logits_dump_path = dump_path,
            .test_prefill_all_logits_hook = MockPf.hook,
            .test_prefill_all_logits_ctx = @ptrCast(&mock_pf),
        };
        defer {
            rt.failAllActiveAndPending(Verdict.ok);
            rt.deinitSchedulerOwned();
            rt.pending_reqs.deinit(alloc);
            rt.inbox_submit.deinit(alloc);
            rt.live_reqs.deinit(alloc);
        }
        try rt.initScheduler();
        rt.model_info.prefill_chunk_size = 64;
        rt.scheduler.?.cfg.max_prefill_chunk_tokens = 64;

        // First: a failing prefill (no dump -> config-only `prefillSliceAt` returns `.unsupported`)
        // MUST record 0 entries in `lane.prefill_chunks` (T1: only record AFTER commit succeeds).
        {
            var s_fail: WaitSink = .{};
            const p_fail = [_]u32{ 1, 2, 3, 4 };
            try testing.expect(rt.submit(400, &.{ .prompt = Span(u32).of(&p_fail), .max_tokens = 2 }, .{ .ctx = @ptrCast(&s_fail), .event = WaitSink.onEvent }).isOk());
            _ = rt.stepOnce();
            try testing.expect(s_fail.isDone());
            try testing.expectEqual(Reason.failed, s_fail.reason);
            for (rt.lanes) |*l| try testing.expectEqual(@as(u8, 0), l.prefill_chunk_count);
        }

        // Next: multi-chunk 80-token prefill (`64 + 16`) with a 25 ms slow-sink pending emit
        // flushed right before chunk 1 (`16` tokens).
        var prompt_80: [80]u32 = undefined;
        for (&prompt_80, 0..) |*t, i| t.* = @intCast((i % 20) + 1);
        var s_pf: WaitSink = .{};
        try testing.expect(rt.submit(401, &.{
            .prompt = Span(u32).of(&prompt_80),
            .max_tokens = 2,
            .prompt_logprobs = true,
        }, .{ .ctx = @ptrCast(&s_pf), .event = WaitSink.onEvent }).isOk());

        var slow_sink: WaitSink = .{ .sleep_ms_on_tok = 25 };
        var dummy_req: QueuedReq = .{
            .id = 999,
            .sched_id = 999,
            .prompt = &.{},
            .prompt_i32 = &.{},
            .end_tokens = &.{},
            .max_tokens = 1,
            .sampling = .{},
            .logprobs = 0,
            .background = false,
            .no_drafts = true,
            .prompt_logprobs = false,
            .cache = .{},
            .tool_gate_opener = &.{},
            .tool_gate_think_end = no_token,
            .sink = .{ .ctx = @ptrCast(&slow_sink), .event = WaitSink.onEvent },
            .owns_allocations = false,
        };
        // Step 1: admit + attach lane and commit chunk 0 (`64` tokens).
        try testing.expect(rt.stepOnce());
        try testing.expectEqual(@as(u32, 1), rt.active_lane_count);
        var lane_idx: usize = 0;
        for (rt.lanes, 0..) |*l, idx| {
            if (l.active) {
                lane_idx = idx;
                break;
            }
        }
        try testing.expectEqual(@as(u8, 1), rt.lanes[lane_idx].prefill_chunk_count);
        try testing.expectEqual(@as(u32, 64), rt.lanes[lane_idx].prefill_chunks[0]);

        // Stage a 25 ms slow-sink token emit right before chunk 1 (`16` tokens) so `.prefill_chunk`
        // flushes it BEFORE starting `t_step0`.
        const other_idx: usize = if (lane_idx == 0) 1 else 0;
        rt.lanes[other_idx].active = true;
        rt.lanes[other_idx].req = &dummy_req;
        rt.pending_emits[0] = .{
            .lane_idx = @intCast(other_idx),
            .req = &dummy_req,
            .toks = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .n_toks = 1,
            .has_lp = false,
            .lp = undefined,
            .finish_reason = null,
            .finish_verdict = Verdict.ok,
            .keep_turn = false,
            .already_ended_in_sched = false,
        };
        rt.pending_emit_count = 1;
        rt.scheduler.?.decode_budget_ns = 0;
        try testing.expect(rt.stepOnce());
        rt.lanes[other_idx].active = false;
        // Pending emit was flushed, and `decode_budget_ns` MUST NOT include the 25 ms sink sleep!
        try testing.expectEqual(@as(usize, 0), rt.pending_emit_count);
        try testing.expect(rt.scheduler.?.decode_budget_ns < 15 * std.time.ns_per_ms);
        // Total committed chunks across lane equal exact prompt length 80 (`64 + 16`).
        const l0 = &rt.lanes[lane_idx];
        try testing.expectEqual(@as(u8, 2), l0.prefill_chunk_count);
        try testing.expectEqual(@as(u32, 64), l0.prefill_chunks[0]);
        try testing.expectEqual(@as(u32, 16), l0.prefill_chunks[1]);
    }
}

test "R1 lane-finish-owner: 1-lane fallback UAF, last-token sink stop, solo path stop, and in-flight deferral" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const io_t = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":32,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"eos_token_id":30},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io_t, .{ .sub_path = "config.json", .data = cfg_json });
    const dir_path = try tmp.dir.realPathFileAlloc(io_t, ".", alloc);
    defer alloc.free(dir_path);

    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const StopSink = struct {
        stop_after_toks: u32 = 1,
        tok_count: u32 = 0,
        done: bool = false,
        reason: Reason = .failed,
        fn onEvent(raw: *anyopaque, _: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev.kind) {
                .tokens => {
                    self.tok_count += @intCast(ev.tokensSlice().len);
                    if (self.tok_count >= self.stop_after_toks) return .stop;
                },
                .finished => {
                    self.done = true;
                    self.reason = ev.reason;
                },
                else => {},
            }
            return .go;
        }
    };

    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = NoopHost.log, .wake = NoopHost.wake };
    const open_args: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 512,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"hint8\",\"prefill_chunk\":64}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var mv: Verdict = .{};
    const mh = vtable_mod.openForServe(&open_args, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);
    try testing.expect(mv.isOk());

    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = mh,
        .model_info = minfo,
        .host = host,
        .caps = .{ .logprobs = true, .batches = true, .prompt_logprobs = true },
    };
    defer {
        rt.failAllActiveAndPending(Verdict.ok);
        rt.deinitSchedulerOwned();
        rt.pending_reqs.deinit(alloc);
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
    }
    try rt.initScheduler();

    const admitToDecode = struct {
        fn run(r: *Qwen4EngineRuntime, req_id: u64, sink: *StopSink) !u32 {
            const p = [_]u32{ 1, 2, 3, 4 };
            try testing.expect(r.submit(req_id, &.{
                .prompt = Span(u32).of(&p),
                .max_tokens = 4,
            }, .{ .ctx = @ptrCast(sink), .event = StopSink.onEvent }).isOk());
            r.drainInbox();
            const sched = &r.scheduler.?;
            _ = try sched.planNextStep();
            for (sched.slot_pool.activeSlots()) |sh| {
                const sl = sched.slot_pool.getConst(sh) catch continue;
                const seq = sl.seq;
                if (seq.slot < r.lanes.len and !r.lanes[seq.slot].active) {
                    if (r.pending_reqs.fetchRemove(sl.request_id)) |kv| {
                        _ = r.attachLane(sh, seq, kv.value);
                    }
                }
            }
            for (r.lanes, 0..) |*l, idx| {
                if (l.active and l.req.id == req_id) {
                    const p_i32 = [_]i32{ 1, 2, 3, 4 };
                    const ledger = vtable_mod.ledgerPtr(r.model_handle);
                    const bind_items = [_]quickcache.BindItem{.{ .seq = l.seq, .append = p.len, .tokens = &p_i32 }};
                    const lease = try ledger.bind(1, &bind_items, .{});
                    _ = try ledger.complete(lease, .ok);
                    try sched.commitPrefill(l.slot_handle, p.len, 0);
                    l.kv_pos = p.len;
                    l.prefill_done = true;
                    l.emitted = 1;
                    l.next_tok = 5;
                    return @intCast(idx);
                }
            }
            return error.TestUnexpectedResult;
        }
    }.run;

    // 1. 1-lane fallback UAF (`batch_n == 1` in `stepBatchedDecodePlan`): staged token sink
    //    returns `.stop` -> `flushAndSweep()` finishes & frees `lane.req`, and `stepBatchedDecodePlan`
    //    skips `stepSoloPlainDecode` instead of dereferencing freed `lane.req`.
    {
        var s: StopSink = .{ .stop_after_toks = 1 };
        const lidx = try admitToDecode(&rt, 1001, &s);
        try testing.expect(!s.done);
        rt.pending_emits[0] = .{
            .lane_idx = lidx,
            .req = rt.lanes[lidx].req,
            .toks = .{ 7, 0, 0, 0, 0, 0, 0, 0 },
            .n_toks = 1,
        };
        rt.pending_emit_count = 1;
        const plan = try rt.scheduler.?.planNextStep();
        try testing.expectEqual(quickbatch.StepKind.decode_batch, plan.stepKind());
        try testing.expectEqual(@as(u32, 1), plan.item_count);
        rt.stepBatchedDecodePlan(&plan);
        try testing.expect(s.done);
        try testing.expectEqual(Reason.stop, s.reason);
        try testing.expectEqual(@as(u32, 1), s.tok_count);
        try testing.expectEqual(@as(u32, 0), rt.active_lane_count);
    }

    // 1b. Second 1-lane fallback (`g_len == 1 or !has_gpu` in `stepBatchedDecodePlan`): two
    //     active lanes, lane A has staged token whose sink returns `.stop` -> lane A finishes
    //     cleanly with `.stop` and is skipped without UAF while lane B proceeds.
    {
        var sa: StopSink = .{ .stop_after_toks = 1 };
        var sb: StopSink = .{ .stop_after_toks = 99 };
        const la = try admitToDecode(&rt, 1002, &sa);
        const lb = try admitToDecode(&rt, 1003, &sb);
        try testing.expect(la != lb);
        rt.pending_emits[0] = .{
            .lane_idx = la,
            .req = rt.lanes[la].req,
            .toks = .{ 8, 0, 0, 0, 0, 0, 0, 0 },
            .n_toks = 1,
        };
        rt.pending_emit_count = 1;
        const plan = try rt.scheduler.?.planNextStep();
        try testing.expectEqual(quickbatch.StepKind.decode_batch, plan.stepKind());
        try testing.expectEqual(@as(u32, 2), plan.item_count);
        rt.stepBatchedDecodePlan(&plan);
        try testing.expect(sa.done);
        try testing.expectEqual(Reason.stop, sa.reason);
        try testing.expectEqual(@as(u32, 1), sa.tok_count);
        // Lane B runs `stepSoloPlainDecode` on config-only handle (`.unsupported` -> `.failed`),
        // proving Lane A was cleanly skipped without UAF and both lanes tore down cleanly.
        try testing.expect(sb.done);
        try testing.expectEqual(@as(u32, 0), rt.active_lane_count);
    }

    // 1c. No memory for the lists of a group: its requests end, and the next ones run.
    {
        var sa: StopSink = .{};
        var sb: StopSink = .{};
        _ = try admitToDecode(&rt, 1008, &sa);
        _ = try admitToDecode(&rt, 1009, &sb);
        var fa = testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
        const work = rt.group_work;
        rt.group_work = .init(fa.allocator());
        defer rt.group_work = work;
        const plan = try rt.scheduler.?.planNextStep();
        try testing.expectEqual(@as(u32, 2), plan.item_count);
        rt.stepBatchedDecodePlan(&plan);
        for ([_]*StopSink{ &sa, &sb }) |s| {
            try testing.expect(s.done);
            try testing.expectEqual(Reason.failed, s.reason);
            try testing.expectEqual(@as(u32, 0), s.tok_count);
        }
        try testing.expectEqual(@as(u32, 0), rt.active_lane_count);
    }

    // 2. Last-token sink `.stop` overrides staged `.length` (and `.cancelled` overrides both).
    {
        var s_stop: StopSink = .{ .stop_after_toks = 1 };
        const lidx = try admitToDecode(&rt, 1004, &s_stop);
        rt.pending_emits[0] = .{
            .lane_idx = lidx,
            .req = rt.lanes[lidx].req,
            .toks = .{ 9, 0, 0, 0, 0, 0, 0, 0 },
            .n_toks = 1,
            .finish_reason = .length,
            .keep_turn = true,
            .already_ended_in_sched = false,
        };
        rt.pending_emit_count = 1;
        rt.flushAndSweep();
        try testing.expect(s_stop.done);
        try testing.expectEqual(Reason.stop, s_stop.reason);
        try testing.expectEqual(@as(u32, 1), s_stop.tok_count);
        try testing.expectEqual(@as(u32, 0), rt.active_lane_count);

        var s_cancel: StopSink = .{ .stop_after_toks = 1 };
        const lidx2 = try admitToDecode(&rt, 1005, &s_cancel);
        rt.lanes[lidx2].req.cancelled.store(true, .release);
        rt.pending_emits[0] = .{
            .lane_idx = lidx2,
            .req = rt.lanes[lidx2].req,
            .toks = .{ 10, 0, 0, 0, 0, 0, 0, 0 },
            .n_toks = 1,
            .finish_reason = .length,
            .keep_turn = true,
            .already_ended_in_sched = false,
        };
        rt.pending_emit_count = 1;
        rt.flushAndSweep();
        try testing.expect(s_cancel.done);
        try testing.expectEqual(Reason.cancelled, s_cancel.reason);
        try testing.expectEqual(@as(u32, 0), rt.active_lane_count);
    }

    // 3. Solo path after staged `.stop` (`stepOnce()` -> `.decode_batch` -> `is_solo_decode`):
    //    must end with `.stop` and emit 0 further tokens (fails if solo path flushes without sweeping).
    {
        var s_solo: StopSink = .{ .stop_after_toks = 1 };
        const lidx = try admitToDecode(&rt, 1006, &s_solo);
        rt.pending_emits[0] = .{
            .lane_idx = lidx,
            .req = rt.lanes[lidx].req,
            .toks = .{ 11, 0, 0, 0, 0, 0, 0, 0 },
            .n_toks = 1,
        };
        rt.pending_emit_count = 1;
        try testing.expect(rt.stepOnce());
        try testing.expect(s_solo.done);
        try testing.expectEqual(Reason.stop, s_solo.reason);
        try testing.expectEqual(@as(u32, 1), s_solo.tok_count);
        try testing.expectEqual(@as(u32, 0), rt.active_lane_count);
    }

    // 4. In-flight CB deferral: bare `flushPendingEmits` never finishes an `in_flight_batch` lane;
    //    `sweepFinishedLanes` skips it until `in_flight_batch = false`, then finishes cleanly.
    {
        var s_inf: StopSink = .{ .stop_after_toks = 1 };
        const lidx = try admitToDecode(&rt, 1007, &s_inf);
        rt.lanes[lidx].in_flight_batch = true;
        rt.pending_emits[0] = .{
            .lane_idx = lidx,
            .req = rt.lanes[lidx].req,
            .toks = .{ 12, 0, 0, 0, 0, 0, 0, 0 },
            .n_toks = 1,
        };
        rt.pending_emit_count = 1;
        rt.flushPendingEmits();
        try testing.expect(rt.lanes[lidx].active);
        try testing.expect(!s_inf.done);
        try testing.expect(rt.lanes[lidx].pending_finish != null);
        try testing.expectEqual(Reason.stop, rt.lanes[lidx].pending_finish.?.reason);
        try testing.expect(!rt.lanes[lidx].pending_finish.?.keep_turn);
        rt.sweepFinishedLanes();
        try testing.expect(rt.lanes[lidx].active);
        try testing.expect(!s_inf.done);
        rt.lanes[lidx].in_flight_batch = false;
        rt.sweepFinishedLanes();
        try testing.expect(s_inf.done);
        try testing.expectEqual(Reason.stop, s_inf.reason);
        try testing.expectEqual(@as(u32, 1), s_inf.tok_count);
        try testing.expectEqual(@as(u32, 0), rt.active_lane_count);
    }
}

test "engine_entry (#434 hang guard): bounded open-queue-cancel-close loop never stalls" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const io_t = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":32,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"eos_token_id":30},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io_t, .{ .sub_path = "config.json", .data = cfg_json });
    const dir_path = try tmp.dir.realPathFileAlloc(io_t, ".", alloc);
    defer alloc.free(dir_path);

    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const CountSink = struct {
        finish_count: std.atomic.Value(u32) = .init(0),
        reason: std.atomic.Value(u32) = .init(0),
        fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (ev.kind == .finished) {
                self.reason.store(@backingInt(ev.reason), .release);
                _ = self.finish_count.fetchAdd(1, .acq_rel);
            }
            return .go;
        }
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = NoopHost.log, .wake = NoopHost.wake };

    const open_req: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 512,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"hint8\",\"prefill_chunk\":64}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var mv: Verdict = .{};
    const mh = vtable_mod.openForServe(&open_req, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);
    try testing.expect(mv.isOk());

    const prompt = [_]u32{ 1, 3, 5, 7 };

    // 16 iterations of: start single-stream worker -> fill queue with 20 requests (>16) while
    // ready_places=0 (sleeping worker) or 1 -> cancel half -> refuseNewWork() -> join() under a
    // strict 2,000 ms wall-clock bound per iteration (never hangs, zero lost wake-ups).
    for (0..16) |iter| {
        const t0 = nowNs();
        var rt: Qwen4EngineRuntime = .{
            .allocator = alloc,
            .model_handle = mh,
            .model_info = minfo,
            .host = host,
            .caps = .{ .logprobs = true },
        };
        try rt.initScheduler();
        // Alternate sleeping-worker pending queue (ready_places=0) and active single-stream (1).
        if (iter % 2 == 0) {
            rt.setSchedulerReadyPlaces(0, "test.hang_guard");
            try testing.expect(!rt.scheduler_faulted);
        }
        try vtable_mod.ledgerPtr(mh).releaseOwnerForHandoff();
        const worker = try std.Thread.spawn(.{}, Qwen4EngineRuntime.workerMain, .{&rt});
        defer {
            rt.refuseNewWork();
            worker.join();
            vtable_mod.ledgerPtr(mh).claimOwnerThread() catch {};
            rt.inbox_submit.deinit(alloc);
            rt.live_reqs.deinit(alloc);
        }

        const N_Q: usize = 20;
        var sinks: [N_Q]CountSink = @splat(.{});
        for (0..N_Q) |qi| {
            const rid: u64 = @intCast(iter * 100 + qi + 1);
            const sv = rt.submit(rid, &.{
                .prompt = Span(u32).of(&prompt),
                .max_tokens = 2,
                .no_drafts = true,
            }, .{ .ctx = @ptrCast(&sinks[qi]), .event = CountSink.onEvent });
            try testing.expect(sv.isOk());
        }
        if (iter % 2 == 0) {
            // Wait until worker drains inbox into Scheduler pending queue and sleeps on `cond`.
            var drained = false;
            for (0..200) |_| {
                rt.mu.lockUncancelable(io_t);
                const empty = (rt.inbox_submit.items.len == 0);
                rt.mu.unlock(io_t);
                if (empty) {
                    drained = true;
                    break;
                }
                std.Io.sleep(io_t, .fromMilliseconds(1), .awake) catch {};
            }
            try testing.expect(drained);
            std.Io.sleep(io_t, .fromMilliseconds(2), .awake) catch {};
        }
        // Cancel every even-indexed request explicitly; odd-indexed ones must drain on close.
        for (0..N_Q) |qi| {
            if (qi % 2 == 0) rt.cancel(@intCast(iter * 100 + qi + 1));
        }

        // Bounded close: refuseNewWork() MUST wake worker and drain every pending/queued request.
        rt.refuseNewWork();
        var done_all = false;
        for (0..400) |_| {
            var finished_n: usize = 0;
            for (&sinks) |*sk| {
                if (sk.finish_count.load(.acquire) >= 1) finished_n += 1;
            }
            if (finished_n == N_Q) {
                done_all = true;
                break;
            }
            std.Io.sleep(io_t, .fromMilliseconds(5), .awake) catch {};
        }
        try testing.expect(done_all);
        for (&sinks) |*sk| {
            try testing.expectEqual(@as(u32, 1), sk.finish_count.load(.acquire));
        }
        const elapsed_ms = (nowNs() -| t0) / std.time.ns_per_ms;
        try testing.expect(elapsed_ms < 2000);
    }
}

test "engine_entry (plugin-port): single-owner groupMaxRows governs planner and all round caps above 16" {
    const testing = std.testing;
    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    var dummy_lanes: [32]ActiveLane = undefined;
    var rt: Qwen4EngineRuntime = .{
        .allocator = testing.allocator,
        .model_handle = undefined,
        .model_info = std.mem.zeroes(vtable_mod.QsModelInfo),
        .host = .{ .ctx = @ptrCast(&dummy_ctx), .log = NoopHost.log, .wake = NoopHost.wake },
        .caps = .{},
        .lanes = &dummy_lanes,
        .group_drafts = .{
            .max_requests = 8,
            .max_group_rows = 32,
            .pack_family = .hint8,
            .use_plugin_table = true,
        },
    };
    // Default two-limit rule (`max_group_rows = 32` plain, `draft_group_max_rows = 16` with drafts):
    // plain decode takes up to 32 requests in one step, while drafting stays <= 16 rows (5->3, 6..8->2, 9+->1).
    try testing.expectEqual(@as(u32, 32), rt.groupMaxRows());
    try testing.expectEqual(@as(u32, 16), rt.draftGroupMaxRows());
    try testing.expectEqual(@as(u32, 32), rt.groupCapForStep(1));
    try testing.expectEqual(@as(u32, 4), rt.groupCapForStep(4));
    try testing.expectEqual(@as(u32, 3), rt.group_drafts.rows(5));
    try testing.expectEqual(@as(u32, 2), rt.group_drafts.rows(6));
    try testing.expectEqual(@as(u32, 2), rt.group_drafts.rows(8));
    try testing.expectEqual(@as(u32, 1), rt.group_drafts.rows(9));
    try testing.expect(rt.fitsInGroupStep(32, 1));
    try testing.expect(rt.fitsInGroupStep(8, 2));
    try testing.expect(!rt.fitsInGroupStep(6, 4));

    // Explicit wide-draft cap (`draft_group_max_rows = 32`) unlocks 6x4 and 8x4 for wide-kernel cells.
    rt.group_drafts.draft_group_max_rows = 32;
    try testing.expectEqual(@as(u32, 4), rt.group_drafts.rows(6));
    try testing.expectEqual(@as(u32, 4), rt.group_drafts.rows(8));
    try testing.expectEqual(@as(u32, 8), rt.groupCapForStep(4));
    try testing.expect(rt.fitsInGroupStep(6, 4));
    try testing.expect(rt.fitsInGroupStep(8, 4));
    try testing.expect(!rt.fitsInGroupStep(9, 4));

    // At 16-row plain ceiling, `activeDraftMaxRows()` clamps even a 32-row draft cap down to 16.
    rt.group_drafts.max_group_rows = 16;
    try testing.expectEqual(@as(u32, 2), rt.group_drafts.rows(6));
    try testing.expectEqual(@as(u32, 2), rt.group_drafts.rows(8));
    try testing.expectEqual(@as(u32, 4), rt.groupCapForStep(4));
    try testing.expectEqual(@as(u32, 16), rt.groupCapForStep(1));
    try testing.expect(!rt.fitsInGroupStep(6, 4));
    try testing.expect(rt.fitsInGroupStep(8, 2));
}

test "engine_entry (plugin-port): group copy drafts match STRONG_SUFFIX, truncate at stop, and obey groupMaxCopyW" {
    const testing = std.testing;
    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    var dummy_lanes: [4]ActiveLane = @splat(.{});
    var rt: Qwen4EngineRuntime = .{
        .allocator = testing.allocator,
        .model_handle = undefined,
        .model_info = std.mem.zeroes(vtable_mod.QsModelInfo),
        .host = .{ .ctx = @ptrCast(&dummy_ctx), .log = NoopHost.log, .wake = NoopHost.wake },
        .caps = .{},
        .lanes = &dummy_lanes,
        .group_drafts = .{
            .max_requests = 4,
            .max_group_rows = 16,
            .pack_family = .hint8,
            .use_plugin_table = true,
        },
    };
    rt.model_info.context_window = 4096;

    // Prompt contains a 20-token span `100..119`, followed by anchor `500` and continuation
    // `[501, 502, 503, 999, 505, 506, 507]` (where `999` is an EOS stop token), then repeats `100..119`.
    var prompt_buf: [48]u32 = undefined;
    for (0..20) |i| prompt_buf[i] = @intCast(100 + i);
    prompt_buf[20] = 500;
    prompt_buf[21] = 501;
    prompt_buf[22] = 502;
    prompt_buf[23] = 503;
    prompt_buf[24] = 999; // stop token
    prompt_buf[25] = 505;
    prompt_buf[26] = 506;
    prompt_buf[27] = 507;
    for (0..20) |i| prompt_buf[28 + i] = @intCast(100 + i);

    const stops = [_]i32{999};
    var req: QueuedReq = .{
        .id = 1,
        .sink = .{ .ctx = @ptrCast(&dummy_ctx), .event = undefined },
        .prompt = &prompt_buf,
        .end_tokens = &stops,
        .max_tokens = 64,
        .sampling = .{},
        .cache = .{},
        .owns_allocations = false,
    };
    dummy_lanes[0] = .{
        .active = true,
        .req = &req,
        .kv_pos = @intCast(prompt_buf.len),
        .next_tok = 500,
        .keeps_rings = true,
    };
    var prompt_i32: [48]i32 = undefined;
    for (prompt_buf, &prompt_i32) |t, *dst| dst.* = @intCast(t);
    rt.ensureLaneCopyLookupFromTokens(&dummy_lanes[0], &prompt_i32);
    defer if (dummy_lanes[0].copy_lookup) |*cl| cl.deinit();
    try testing.expect(dummy_lanes[0].copy_lookup != null);
    try testing.expectEqual(@as(u32, 48), dummy_lanes[0].copy_lookup_kv);

    // 1. Default copy cap (`target_w = 4` -> 3 drafts): fills `[501, 502, 503]` cleanly.
    const n1 = rt.tryFillCopyDraftForLane(&dummy_lanes[0], 500, 48, 7, 3);
    try testing.expectEqual(@as(u32, 3), n1);
    try testing.expect(dummy_lanes[0].drafts_from_copy);
    try testing.expectEqualSlices(u32, &.{ 501, 502, 503 }, dummy_lanes[0].drafts[0..3]);

    // 2. Uncapped copy (`max_copy_d = 7`): truncates right after stop token `999` -> 4 drafts `[501, 502, 503, 999]`.
    dummy_lanes[0].draft_count = 0;
    const n2 = rt.tryFillCopyDraftForLane(&dummy_lanes[0], 500, 48, 7, 7);
    try testing.expectEqual(@as(u32, 4), n2);
    try testing.expectEqualSlices(u32, &.{ 501, 502, 503, 999 }, dummy_lanes[0].drafts[0..4]);

    // 3. Unmatched anchor `777` returns 0 (no copy draft).
    dummy_lanes[0].draft_count = 0;
    try testing.expectEqual(@as(u32, 0), rt.tryFillCopyDraftForLane(&dummy_lanes[0], 777, 48, 7, 7));

    // 4. `recordLaneCopyTokens` is idempotent on duplicate `new_kv` and drops index on gap mismatch.
    rt.recordLaneCopyTokens(&dummy_lanes[0], &.{500}, 49);
    try testing.expectEqual(@as(u32, 49), dummy_lanes[0].copy_lookup_kv);
    rt.recordLaneCopyTokens(&dummy_lanes[0], &.{500}, 49); // duplicate -> no-op
    try testing.expectEqual(@as(u32, 49), dummy_lanes[0].copy_lookup_kv);
    rt.recordLaneCopyTokens(&dummy_lanes[0], &.{501}, 55); // gap mismatch -> fail-open drop
    try testing.expect(dummy_lanes[0].copy_lookup == null);
}

test "engine_entry (#hunt-1231rs item 20): leaveGdnRounds refusal fails only affected slots and leaves peers unchanged" {
    const testing = std.testing;
    const alloc = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":32,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"eos_token_id":30},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const open_args: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 64,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"hint8\",\"prefill_chunk\":4}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var mv: Verdict = .{};
    const mh = vtable_mod.openForServe(&open_args, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);
    try testing.expect(mv.isOk());

    const Rec = struct {
        finished: u32 = 0,
        reason: Reason = .cancelled,
        fn onEvent(raw: *anyopaque, _: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev.kind == .finished) {
                self.finished += 1;
                self.reason = ev.reason;
            }
            return .go;
        }
    };

    const LeaveHook = struct {
        fail_target_len: usize = 2,
        failed_once: bool = false,
        failed_cnt: usize = 0,
        fn onLeave(raw: ?*anyopaque, gpu_slots: []const u32) Verdict {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            if (!self.failed_once and gpu_slots.len == self.fail_target_len) {
                self.failed_once = true;
                self.failed_cnt = gpu_slots.len;
                return Verdict.refuse(.failed, "injected leaveGdnRounds failure");
            }
            return Verdict.ok;
        }
    };

    var rt_minfo = minfo;
    rt_minfo.prefill_chunk_size = 4;
    var leave_hk: LeaveHook = .{};
    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = mh,
        .model_info = rt_minfo,
        .host = host,
        .caps = .{ .logprobs = true, .batches = true, .prompt_logprobs = true },
        .test_leave_gdn_rounds_hook = LeaveHook.onLeave,
        .test_leave_gdn_rounds_ctx = @ptrCast(&leave_hk),
    };
    try rt.initScheduler();
    defer {
        rt.deinitSchedulerOwned();
        rt.sampler_scratch.deinit(alloc);
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
    }

    const prompts = [4][4]u32{
        .{ 1, 2, 3, 4 },
        .{ 5, 6, 7, 8 },
        .{ 9, 10, 11, 12 },
        .{ 13, 14, 15, 16 },
    };

    // Admit all 4 requests through Scheduler + Ledger and attach their lanes without running
    // host-only prefill/decode kernels.
    leave_hk.failed_once = true;
    var recs: [4]Rec = @splat(.{});
    for (0..4) |i| {
        const sink: Sink = .{ .ctx = @ptrCast(&recs[i]), .event = Rec.onEvent };
        try testing.expect(rt.submit(@intCast(200 + i), &.{
            .prompt = Span(u32).of(&prompts[i]),
            .max_tokens = 3,
            .sampling = .{ .temperature = 0.0 },
        }, sink).isOk());
    }
    rt.drainInbox();
    const sched = &rt.scheduler.?;
    const plan = try sched.planNextStep();
    try testing.expect(plan.stepKind() != .idle);
    for (sched.slot_pool.activeSlots()) |sh| {
        const sl = try sched.slot_pool.getConst(sh);
        if (rt.pending_reqs.fetchRemove(sl.request_id)) |kv| {
            _ = rt.attachLane(sh, sl.seq, kv.value);
        }
    }
    var active_sidx: [4]u32 = undefined;
    var active_gpu: [4]u32 = undefined;
    var n_active: usize = 0;
    for (rt.lanes, 0..) |*lane, sidx| {
        if (lane.active) {
            active_sidx[n_active] = @intCast(sidx);
            active_gpu[n_active] = lane.gpu_slot;
            n_active += 1;
        }
    }
    try testing.expectEqual(@as(usize, 4), n_active);
    try testing.expectEqual(@as(u32, 4), rt.active_lane_count);

    // 1. Multi-slot `ensureLeftGdnRounds` failure on 2 slots: fails ONLY those 2 lanes, leaves 2 peers untouched.
    const target_ids = [2]u64{ rt.lanes[active_sidx[0]].req.id, rt.lanes[active_sidx[1]].req.id };
    const peer_ids = [2]u64{ rt.lanes[active_sidx[2]].req.id, rt.lanes[active_sidx[3]].req.id };
    leave_hk = .{ .fail_target_len = 2, .failed_once = false };
    try testing.expect(!rt.ensureLeftGdnRounds(&.{ active_gpu[0], active_gpu[1] }));
    try testing.expect(leave_hk.failed_once);
    try testing.expectEqual(@as(usize, 2), leave_hk.failed_cnt);
    try testing.expectEqual(@as(u32, 2), rt.active_lane_count);
    try testing.expect(!rt.lanes[active_sidx[0]].active);
    try testing.expect(!rt.lanes[active_sidx[1]].active);
    try testing.expect(rt.lanes[active_sidx[2]].active);
    try testing.expect(rt.lanes[active_sidx[3]].active);
    for (target_ids) |rid| {
        const idx: usize = @intCast(rid - 200);
        try testing.expectEqual(@as(u32, 1), recs[idx].finished);
        try testing.expectEqual(Reason.failed, recs[idx].reason);
    }
    for (peer_ids) |rid| {
        const idx: usize = @intCast(rid - 200);
        try testing.expectEqual(@as(u32, 0), recs[idx].finished);
    }

    // 2. Solo decode `leaveGdnRounds` failure on peer 2: fails immediately without touching peer 3.
    const peer2_rec_idx: usize = @intCast(peer_ids[0] - 200);
    const peer3_rec_idx: usize = @intCast(peer_ids[1] - 200);
    leave_hk = .{ .fail_target_len = 1, .failed_once = false };
    rt.stepSoloDecodeLane(active_sidx[2]);
    try testing.expect(leave_hk.failed_once);
    try testing.expectEqual(@as(u32, 1), rt.active_lane_count);
    try testing.expect(!rt.lanes[active_sidx[2]].active);
    try testing.expect(rt.lanes[active_sidx[3]].active);
    try testing.expectEqual(@as(u32, 1), recs[peer2_rec_idx].finished);
    try testing.expectEqual(Reason.failed, recs[peer2_rec_idx].reason);
    try testing.expectEqual(@as(u32, 0), recs[peer3_rec_idx].finished);

    // 3. `finishLane` kept-turn leave failure on peer 3: completes `.length` without recursion and discards turn.
    leave_hk = .{ .fail_target_len = 1, .failed_once = false };
    rt.finishLane(active_sidx[3], .length, Verdict.ok, true, false);
    try testing.expect(leave_hk.failed_once);
    try testing.expectEqual(@as(u32, 0), rt.active_lane_count);
    try testing.expect(!rt.lanes[active_sidx[3]].active);
    try testing.expectEqual(@as(u32, 1), recs[peer3_rec_idx].finished);
    try testing.expectEqual(Reason.length, recs[peer3_rec_idx].reason);

    // 4. Zero leaked Ledger slots or pages after all failures.
    const ledger = vtable_mod.ledgerPtr(mh);
    const st = ledger.statsAtomic();
    try testing.expectEqual(@as(u32, 0), st.live_slots + st.failed_slots + st.ending_slots);
    try testing.expectEqual(st.num_pages, st.free_pages);
}

test "engine_entry: the statistics by batch size have a place for each step, and the log has room for all" {
    const testing = std.testing;
    for (0..17) |n| try testing.expectEqual(n, BatchSizes.of(n));
    for ([_]struct { usize, usize, []const u8 }{
        .{ 1, 1, "1" },         .{ 16, 16, "16" },      .{ 17, 17, "17-32" },    .{ 32, 17, "17-32" },
        .{ 33, 18, "33-64" },   .{ 64, 18, "33-64" },   .{ 65, 19, "65-128" },   .{ 129, 20, "129-256" },
        .{ 256, 20, "129-256" },
    }) |c| {
        try testing.expectEqual(c[1], BatchSizes.of(c[0]));
        var buf: [16]u8 = undefined;
        try testing.expectEqualStrings(c[2], BatchSizes.print(&buf, c[1]));
    }
    try testing.expectEqual(@as(usize, 21), BatchSizes.COUNT);
}

test "engine_entry (#hunt-1231su): solo request never allocates copy_lookup, and late joiner matches from-the-start copies" {
    const testing = std.testing;
    const alloc = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":1024,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"eos_token_id":999},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const GoSink = struct {
        emitted: u32 = 0,
        fn onEvent(raw: *anyopaque, _: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev.kind == .tokens) self.emitted += @intCast(ev.tokens.len);
            return .go;
        }
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const open_args: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 128,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"hint8\",\"prefill_chunk\":16}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var mv: Verdict = .{};
    const mh = vtable_mod.openForServe(&open_args, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);
    try testing.expect(mv.isOk());

    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = mh,
        .model_info = minfo,
        .host = host,
        .caps = .{ .logprobs = true, .batches = true, .prompt_logprobs = true },
        .internal_max_draft_tokens = 7,
        .group_drafts = .{
            .max_requests = 4,
            .max_group_rows = 16,
            .pack_family = .hint8,
            .use_plugin_table = true,
        },
    };
    try rt.initScheduler();
    rt.group_drafts = .{
        .max_requests = 4,
        .max_group_rows = 12,
        .draft_group_max_rows = 12,
        .pack_family = .hint8,
        .use_plugin_table = true,
    };
    defer {
        rt.failAllActiveAndPending(Verdict.ok);
        rt.deinitSchedulerOwned();
        rt.pending_reqs.deinit(alloc);
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
    }

    // 32-token prompt: contains a 10-token phrase `100..109` followed by `[500, 501, 502, 503, 504]`,
    // then padding, then generated tokens add a second repetition of `200..209 -> [600, 601, 602, 603]`
    // and end on `200..209` so the match depends on GENERATED tokens (not only prompt tokens).
    var prompt_u32: [32]u32 = undefined;
    for (0..10) |i| prompt_u32[i] = @intCast(100 + i);
    prompt_u32[10] = 500;
    prompt_u32[11] = 501;
    prompt_u32[12] = 502;
    prompt_u32[13] = 503;
    prompt_u32[14] = 504;
    for (15..32) |i| prompt_u32[i] = @intCast(300 + i);
    var prompt_i32: [32]i32 = undefined;
    for (prompt_u32, &prompt_i32) |t, *dst| dst.* = @intCast(t);

    const gen_u32 = [_]u32{
        200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215,
        600, 601, 602, 603,
        200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215,
    };
    var gen_i32: [gen_u32.len]i32 = undefined;
    for (gen_u32, &gen_i32) |t, *dst| dst.* = @intCast(t);

    const sched = &rt.scheduler.?;
    const ledger = vtable_mod.ledgerPtr(mh);
    const bindTokens = struct {
        fn append(ld: *quickcache.Ledger, seq: quickcache.SeqHandle, toks: []const i32) !void {
            const items = [_]quickcache.BindItem{.{ .seq = seq, .append = @intCast(toks.len), .tokens = toks }};
            const lease = try ld.bind(1, &items, .{});
            try ld.complete(lease, .ok);
        }
    }.append;

    var sinks: [3]GoSink = @splat(.{});
    var sidx_of: [3]u32 = undefined;
    for (0..3) |i| {
        const req_id: u64 = 500 + i;
        try testing.expect(rt.submit(req_id, &.{
            .prompt = Span(u32).of(&prompt_u32),
            .max_tokens = 64,
            .sampling = .{ .temperature = 0.0 },
        }, .{ .ctx = @ptrCast(&sinks[i]), .event = GoSink.onEvent }).isOk());
        rt.drainInbox();
        _ = try sched.planNextStep();
        for (sched.slot_pool.activeSlots()) |sh| {
            const sl = try sched.slot_pool.getConst(sh);
            if (rt.pending_reqs.fetchRemove(sl.request_id)) |kv| {
                _ = rt.attachLane(sh, sl.seq, kv.value);
            }
        }
        var found: ?u32 = null;
        for (rt.lanes, 0..) |*l, idx| {
            if (l.active and l.req.id == req_id) {
                found = @intCast(idx);
                break;
            }
        }
        sidx_of[i] = found orelse return error.TestUnexpectedResult;
    }

    // 1. Solo prefill completion: `onPrefillComplete` must NOT allocate `copy_lookup` even when
    //    `group_drafts.max_requests >= 2` and `keeps_rings == true`.
    var logits_buf: [1024]f32 = @splat(0.0);
    logits_buf[200] = 10.0;
    for (sidx_of, 0..) |si, i| {
        const lane = &rt.lanes[si];
        lane.keeps_rings = true;
        if (i == 1) lane.spec_active = true;
        try bindTokens(ledger, lane.seq, &prompt_i32);
        try sched.commitPrefill(lane.slot_handle, prompt_u32.len, 0);
        lane.kv_pos = prompt_u32.len;
        rt.onPrefillComplete(si, &logits_buf);
        try testing.expect(lane.prefill_done);
        try testing.expect(lane.copy_lookup == null);
        try testing.expectEqual(@as(u32, 0), lane.copy_lookup_kv);
    }

    // 2. Lane 0 ("from-the-start") enters a group right after prefill; Lane 2 enters a group then
    //    goes solo for the generated tokens; Lane 1 stays solo the whole time (`copy_lookup == null`).
    const l0 = &rt.lanes[sidx_of[0]];
    const l1 = &rt.lanes[sidx_of[1]];
    const l2 = &rt.lanes[sidx_of[2]];
    rt.ensureLaneCopyLookup(l0);
    rt.ensureLaneCopyLookup(l2);
    try testing.expect(l0.copy_lookup != null);
    try testing.expect(l1.copy_lookup == null);
    try testing.expect(l2.copy_lookup != null);

    // Advance all three lanes through the exact same generated tokens in the ledger:
    // - Lane 0 records each token as an active group member.
    // - Lane 1 runs solo (`copy_lookup` must remain `null` after every solo token).
    // - Lane 2 runs solo without updating `copy_lookup` (`copy_lookup_kv` stays at 32).
    for (gen_u32, gen_i32) |tu, ti| {
        try bindTokens(ledger, l0.seq, &.{ti});
        l0.kv_pos += 1;
        rt.recordLaneCopyTokens(l0, &.{tu}, l0.kv_pos);

        try bindTokens(ledger, l1.seq, &.{ti});
        l1.kv_pos += 1;
        try testing.expect(l1.copy_lookup == null);
        try testing.expectEqual(@as(u32, 0), l1.copy_lookup_kv);

        try bindTokens(ledger, l2.seq, &.{ti});
        l2.kv_pos += 1;
    }
    try testing.expect(l1.copy_lookup == null);
    try testing.expectEqual(@as(u32, prompt_u32.len), l2.copy_lookup_kv);

    // 3. Now all three lanes sit at `kv_pos = 56` with anchor `600` (which follows `200..209`,
    //    previously followed by `[601, 602, 603]` inside generated tokens). Join them into a group
    //    step and assert Lane 1 (late joiner) and Lane 2 (solo-gap rejoiner) draft bit-identical
    //    copy drafts to Lane 0 (from-the-start).
    for ([_]*ActiveLane{ l0, l1, l2 }) |l| {
        l.next_tok = 600;
        l.draft_count = 0;
        l.drafts_from_copy = false;
    }
    const filled = rt.tryFillCopyDraftsForGroup(&sidx_of, 4);
    try testing.expectEqual(@as(usize, 3), filled);
    for ([_]*ActiveLane{ l0, l1, l2 }) |l| {
        try testing.expect(l.copy_lookup != null);
        try testing.expectEqual(l.kv_pos, l.copy_lookup_kv);
        try testing.expect(l.drafts_from_copy);
        try testing.expectEqual(@as(u32, 3), l.draft_count);
        try testing.expectEqualSlices(u32, &.{ 601, 602, 603 }, l.drafts[0..l.draft_count]);
    }
    try testing.expectEqualSlices(u32, l0.drafts[0..l0.draft_count], l1.drafts[0..l1.draft_count]);
    try testing.expectEqualSlices(u32, l0.drafts[0..l0.draft_count], l2.drafts[0..l2.draft_count]);
}

test "engine_entry (#489 B3): copy drafts respect draftGroupMaxRows under both default and uncapped copy width" {
    const testing = std.testing;
    const prev = group_drafts_mod.PluginGroupDepths.setGroupMaxCopyWOverrideForTest(-1);
    defer _ = group_drafts_mod.PluginGroupDepths.setGroupMaxCopyWOverrideForTest(prev);

    const step_cap: u32 = 16;
    const g_len: u32 = 5;
    const ask: u32 = 3;
    const is_copy = [_]bool{ true, true, false, false, false };
    const ready = [_]usize{ 3, 3, 2, 2, 2 };

    // 1. Default copy width (`groupMaxCopyW(3) == 3`): each lane capped at 3 rows -> total 15 <= 16.
    {
        const max_copy_d: u32 = group_drafts_mod.PluginGroupDepths.groupMaxCopyW(ask) -| 1;
        var copy_slack: u32 = step_cap -| (g_len * ask);
        var rem_budget: u32 = step_cap -| g_len;
        var total_rows: u32 = 0;
        var got_w: [5]u32 = undefined;
        for (is_copy, ready, 0..) |cp, rlen, i| {
            const d = Qwen4EngineRuntime.clampLaneStepDrafts(cp, rlen, ask, 7, max_copy_d, &copy_slack, &rem_budget);
            got_w[i] = 1 + d;
            total_rows += got_w[i];
        }
        try testing.expectEqual(@as(u32, 15), total_rows);
        try testing.expectEqualSlices(u32, &.{ 3, 3, 3, 3, 3 }, &got_w);
    }

    // 2. Uncapped copy width (`MLX_SERVE_QWEN4_GROUP_MAX_COPY_W=0`): 5 requests with ask=3 under 16-row
    //    cap consume the 1 slack row on lane 0 and clamp lane 1 so total is 16 (never 17).
    _ = group_drafts_mod.PluginGroupDepths.setGroupMaxCopyWOverrideForTest(0);
    {
        const max_copy_d: u32 = group_drafts_mod.PluginGroupDepths.groupMaxCopyW(ask) -| 1;
        var copy_slack: u32 = step_cap -| (g_len * ask);
        var rem_budget: u32 = step_cap -| g_len;
        var total_rows: u32 = 0;
        var got_w: [5]u32 = undefined;
        for (is_copy, ready, 0..) |cp, rlen, i| {
            const d = Qwen4EngineRuntime.clampLaneStepDrafts(cp, rlen, ask, 7, max_copy_d, &copy_slack, &rem_budget);
            got_w[i] = 1 + d;
            total_rows += got_w[i];
        }
        try testing.expectEqual(@as(u32, 16), total_rows);
        try testing.expectEqualSlices(u32, &.{ 4, 3, 3, 3, 3 }, &got_w);
        try testing.expectEqual(@as(u32, 0), copy_slack);
        try testing.expectEqual(@as(u32, 0), rem_budget);
    }
}

test "engine_entry (#489 B3/B4): engine drafting cap equals executor draftStepRows across full policy grid" {
    const testing = std.testing;
    const Policy = step_kernels.BatchGroupPolicy;
    const prev = group_drafts_mod.PluginGroupDepths.setGroupMaxCopyWOverrideForTest(0);
    defer _ = group_drafts_mod.PluginGroupDepths.setGroupMaxCopyWOverrideForTest(prev);

    for ([_]u32{ 16, 32 }) |group_rows| {
        for ([_]u32{ 16, 24, 32 }) |raw_draft_rows| {
            const draft_group_rows = @min(raw_draft_rows, group_rows);
            for ([_]u32{ 1, 2, 4, 6, 8, 10, 16, 32 }) |max_conc| {
                for ([_]u32{ 0, 1, 2, 4, 8, 16 }) |draft_reqs| {
                    const exec_cap = Policy.draftStepRows(draft_group_rows, max_conc, draft_reqs);
                    var gd: group_drafts_mod.GroupDrafts = .{
                        .max_requests = @min(max_conc, draft_reqs),
                        .max_group_rows = group_rows,
                        .draft_group_max_rows = exec_cap,
                        .pack_family = .hint8,
                        .use_plugin_table = true,
                        .cached_widths = .{ 4, 4, 4, 4, 4, 4, 4, 2 },
                    };
                    // Single-owner invariant: engine cap == executor draftStepRows.
                    try testing.expectEqual(exec_cap, gd.activeDraftMaxRows());

                    // Even with uncapped 8-row copy matches on every lane, total clamped rows <= exec_cap.
                    const n_max = @min(max_conc, draft_reqs);
                    if (n_max < 2) {
                        try testing.expectEqual(@as(u32, 0), exec_cap);
                        try testing.expectEqual(@as(u32, 1), gd.rows(2));
                        continue;
                    }
                    var n: u32 = 2;
                    while (n <= n_max) : (n += 1) {
                        const ask = gd.rows(n);
                        if (ask < 2) continue;
                        const max_copy_d: u32 = group_drafts_mod.PluginGroupDepths.groupMaxCopyW(ask) -| 1;
                        var copy_slack: u32 = exec_cap -| (n * ask);
                        var rem_budget: u32 = exec_cap -| n;
                        var total: u32 = 0;
                        for (0..n) |_| {
                            const d = Qwen4EngineRuntime.clampLaneStepDrafts(true, 7, ask, 7, max_copy_d, &copy_slack, &rem_budget);
                            total += 1 + d;
                        }
                        try testing.expect(total <= exec_cap);
                    }
                }
            }
        }
    }

    // Exact review reproducer: MAX_COPY_W=0, max_concurrent=4, draft_requests=2, two 8-row copy lanes.
    // Executor draftStepRows(16, 4, 2) == 8; engine clamps total to 8 (never 16).
    const exec_cap = Policy.draftStepRows(16, 4, 2);
    try testing.expectEqual(@as(u32, 8), exec_cap);
    var gd: group_drafts_mod.GroupDrafts = .{
        .max_requests = 2,
        .max_group_rows = 16,
        .draft_group_max_rows = exec_cap,
        .pack_family = .hint8,
        .use_plugin_table = true,
        .cached_widths = .{ 4, 4, 4, 4, 4, 4, 4, 2 },
    };
    const ask = gd.rows(2);
    try testing.expectEqual(@as(u32, 4), ask);
    const max_copy_d: u32 = group_drafts_mod.PluginGroupDepths.groupMaxCopyW(ask) -| 1;
    var copy_slack: u32 = gd.activeDraftMaxRows() -| (2 * ask);
    var rem_budget: u32 = gd.activeDraftMaxRows() -| 2;
    const w0 = 1 + Qwen4EngineRuntime.clampLaneStepDrafts(true, 7, ask, 7, max_copy_d, &copy_slack, &rem_budget);
    const w1 = 1 + Qwen4EngineRuntime.clampLaneStepDrafts(true, 7, ask, 7, max_copy_d, &copy_slack, &rem_budget);
    try testing.expectEqual(@as(u32, 8), w0 + w1);
}

test "engine_entry (#503): prompt_logprobs emits exact chunked .prefilled logprobs without prompt_logits_dump" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const vocab: usize = 16;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer alloc.free(dir_path);
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":16,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn progress(_: *anyopaque, _: Progress, _: i64) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{
        .ctx = @ptrCast(&dummy_ctx),
        .log = DummyHost.log,
        .progress = DummyHost.progress,
        .wake = DummyHost.wake,
    };
    const open_args: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 64,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = Str.of(""),
        .options_json = Str.of("{\"route\":\"hint8\",\"prefill_chunk\":4}"),
        .host = &host,
    };
    var minfo: vtable_mod.QsModelInfo = .{};
    var mv: Verdict = .{};
    const mh = vtable_mod.vtable.open.?(&open_args, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vtable_mod.vtable.close.?(mh);

    const MockPrefill = struct {
        seen_tokens: [64]u32 = @splat(0),
        seen_len: usize = 0,

        fn fillRow(prefix: []const u32, dst: []f32) void {
            var h: u64 = 0x243f6a8885a308d3;
            for (prefix) |t| {
                h ^= @as(u64, t) +% 0x9e3779b97f4a7c15;
                h *%= 0x100000001b3;
            }
            for (0..vocab) |v| {
                const x: i32 = @as(i32, @intCast((h ^ (@as(u64, v) *% 29)) & 0x1ff)) - 256;
                dst[v] = @as(f32, @floatFromInt(x)) / 32.0;
            }
            dst[3] = 20.0;
        }

        fn hook(raw_ctx: ?*anyopaque, tokens: []const u32, row_sink: vtable_mod.PromptLogitsSink) Verdict {
            const st: *@This() = @ptrCast(@alignCast(raw_ctx.?));
            var buf: [64 * vocab]f32 = undefined;
            for (tokens, 0..) |t, i| {
                st.seen_tokens[st.seen_len] = t;
                st.seen_len += 1;
                fillRow(st.seen_tokens[0..st.seen_len], buf[i * vocab .. (i + 1) * vocab]);
            }
            row_sink.on_rows(row_sink.ctx, 0, tokens.len, buf[0 .. tokens.len * vocab]) catch {
                return Verdict.refuse(.failed, "sink error");
            };
            return Verdict.ok;
        }
    };

    const Rec = struct {
        prompt_lps: [32]Logprob = undefined,
        prompt_lps_len: usize = 0,
        terminal_prefill: bool = false,
        finished: u32 = 0,
        last_reason: Reason = .stop,
        stop_after_first_plp: bool = false,

        fn onEvent(raw: *anyopaque, _: u64, ev: *const Event) callconv(.c) Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev.kind) {
                .prefilled => {
                    for (ev.logprobsSlice()) |lp| {
                        self.prompt_lps[self.prompt_lps_len] = lp;
                        self.prompt_lps_len += 1;
                    }
                    if (self.stop_after_first_plp and self.prompt_lps_len > 0) return .stop;
                    if (ev.prompt_tokens > 0) self.terminal_prefill = true;
                },
                .finished => {
                    self.finished += 1;
                    self.last_reason = ev.reason;
                },
                else => {},
            }
            return .go;
        }
    };

    var mock: MockPrefill = .{};
    var rt: Qwen4EngineRuntime = .{
        .allocator = alloc,
        .model_handle = mh,
        .model_info = minfo,
        .host = host,
        .caps = .{ .logprobs = true, .prompt_logprobs = true },
        .prompt_logits_dump_path = null,
        .test_prefill_all_logits_hook = MockPrefill.hook,
        .test_prefill_all_logits_ctx = @ptrCast(&mock),
    };
    defer {
        rt.deinitSchedulerOwned();
        rt.sampler_scratch.deinit(alloc);
        rt.inbox_submit.deinit(alloc);
        rt.live_reqs.deinit(alloc);
    }

    // 1. 20-token prompt (5 chunks of 4) with prompt_logits_dump_path=null
    //    emits 19 exact prompt logprobs + top-2 entries via .prefilled chunks before terminal .prefilled.
    const prompt_20 = [_]u32{ 2, 7, 1, 13, 4, 9, 0, 11, 5, 8, 3, 6, 10, 12, 14, 1, 4, 2, 8, 5 };
    var rec1: Rec = .{};
    var q1: QueuedReq = .{
        .id = 1,
        .sink = .{ .ctx = @ptrCast(&rec1), .event = Rec.onEvent },
        .prompt = @constCast(&prompt_20),
        .end_tokens = &.{},
        .max_tokens = 1,
        .logprobs = 2,
        .prompt_logprobs = true,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{},
    };
    try rt.runSingleReqForTest(&q1);
    try testing.expectEqual(@as(u32, 1), rec1.finished);
    try testing.expectEqual(Reason.length, rec1.last_reason);
    try testing.expect(rec1.terminal_prefill);
    try testing.expectEqual(@as(usize, prompt_20.len - 1), rec1.prompt_lps_len);

    var row_buf: [vocab]f32 = undefined;
    var top_buf: [2]Bias = undefined;
    for (0..prompt_20.len - 1) |pos| {
        MockPrefill.fillRow(prompt_20[0 .. pos + 1], &row_buf);
        const want = Qwen4EngineRuntime.computeLogprob(&row_buf, prompt_20[pos + 1], &top_buf);
        const got = rec1.prompt_lps[pos];
        try testing.expectEqual(want.token, got.token);
        try testing.expectEqual(@as(u32, @bitCast(want.logprob)), @as(u32, @bitCast(got.logprob)));
        try testing.expectEqual(want.top_len, got.top_len);
        for (0..want.top_len) |j| {
            try testing.expectEqual(want.top[j].token, got.top[j].token);
            try testing.expectEqual(@as(u32, @bitCast(want.top[j].bias)), @as(u32, @bitCast(got.top[j].bias)));
        }
    }

    // 2. Sink returning .stop mid-prefill finishes with Reason.stop (not .failed).
    mock = .{};
    var rec2: Rec = .{ .stop_after_first_plp = true };
    var q2: QueuedReq = .{
        .id = 2,
        .sink = .{ .ctx = @ptrCast(&rec2), .event = Rec.onEvent },
        .prompt = @constCast(&prompt_20),
        .end_tokens = &.{},
        .max_tokens = 1,
        .logprobs = 2,
        .prompt_logprobs = true,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{},
    };
    try rt.runSingleReqForTest(&q2);
    try testing.expectEqual(@as(u32, 1), rec2.finished);
    try testing.expectEqual(Reason.stop, rec2.last_reason);
}

test "engine_entry (#456): selectSpecVerdictMode never re-samples CUDA GPU-verified targets from empty host logits" {
    const testing = std.testing;
    // CUDA runs exact lossless GPU sampling inside runCudaSpeculativeRound into eval_target,
    // so both greedy and stochastic rounds must verify directly against eval_target.
    try testing.expectEqual(Qwen4EngineRuntime.SpecVerdictMode.pre_sampled_target, Qwen4EngineRuntime.selectSpecVerdictMode(true, true, .mtp));
    try testing.expectEqual(Qwen4EngineRuntime.SpecVerdictMode.pre_sampled_target, Qwen4EngineRuntime.selectSpecVerdictMode(true, true, .dflash2));
    try testing.expectEqual(Qwen4EngineRuntime.SpecVerdictMode.pre_sampled_target, Qwen4EngineRuntime.selectSpecVerdictMode(false, true, .mtp));

    // Non-CUDA backends keep host stochastic target draws for MTP and tree verification for DFlash2.
    try testing.expectEqual(Qwen4EngineRuntime.SpecVerdictMode.cpu_mtp_stochastic, Qwen4EngineRuntime.selectSpecVerdictMode(true, false, .mtp));
    try testing.expectEqual(Qwen4EngineRuntime.SpecVerdictMode.cpu_tree_stochastic, Qwen4EngineRuntime.selectSpecVerdictMode(true, false, .dflash2));
    try testing.expectEqual(Qwen4EngineRuntime.SpecVerdictMode.pre_sampled_target, Qwen4EngineRuntime.selectSpecVerdictMode(false, false, .mtp));
}

test "engine_entry (#456): batched CUDA worker serves trim and idle hook without hanging and refuses prompt_logits_dump + prompt_logprobs" {
    if (comptime @TypeOf(vtable_mod.FakeCudaTestEnv) == void) return;
    const testing = std.testing;
    const gpa = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var env = try vtable_mod.FakeCudaTestEnv.init(gpa, &tmp, false);
    defer env.deinit(gpa);

    const cuda_cfg =
        \\{"model_type":"qwen4_moe","cuda":true,"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"hc_count":4,"hc_lowrank":256,"max_position_embeddings":32768,"rms_norm_eps":1e-6,"rope_theta":10000000.0}}
    ;
    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };

    const dump_path = try std.fs.path.join(gpa, &.{ env.fixture.dir_path, "cuda-dump.bin" });
    defer gpa.free(dump_path);
    const dump_opts = try std.fmt.allocPrint(gpa, "{{\"route\":\"cuda\",\"prefill_chunk\":64,\"prompt_logits_dump\":\"{s}\"}}", .{dump_path});
    defer gpa.free(dump_opts);

    // 1. Batched CUDA (max_concurrent=2) refuses prompt_logits_dump at open with .unsupported.
    const oa_dump_b2: Open = .{
        .model_dir = Str.of(""),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cuda_cfg),
        .context = 64,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of(dump_opts),
        .host = &host,
    };
    var info: Info = .{};
    var verdict: Verdict = .{};
    try testing.expect(cOpen(&oa_dump_b2, &info, &verdict) == null);
    try testing.expectEqual(Verdict.Code.unsupported, verdict.code);
    try testing.expect(std.mem.indexOf(u8, verdict.whySlice(), "prompt_logits_dump") != null);

    // 2. Single-slot CUDA (max_concurrent=1) accepts prompt_logits_dump and sets caps.prompt_logprobs=true.
    var oa_dump_b1 = oa_dump_b2;
    oa_dump_b1.max_concurrent = 1;
    const e1 = cOpen(&oa_dump_b1, &info, &verdict) orelse return error.TestUnexpectedResult;
    try testing.expect(verdict.isOk());
    try testing.expect(info.caps.prompt_logprobs);
    cClose(e1);

    // 3. Batched CUDA (max_concurrent=2) opens cleanly with runCudaBatchedWorker live,
    //    serves cTrim and runIdleHookWaitForTest without hanging, and refuses prompt_logprobs submit.
    const oa_b2: Open = .{
        .model_dir = Str.of(""),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cuda_cfg),
        .context = 64,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"cuda\",\"prefill_chunk\":64}"),
        .host = &host,
    };
    const e2 = cOpen(&oa_b2, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer cClose(e2);
    try testing.expect(verdict.isOk());
    try testing.expect(info.caps.batches);
    try testing.expect(!info.caps.prompt_logprobs);

    // trim returns immediately instead of hanging in runCudaBatchedWorker.
    try testing.expectEqual(@as(u64, 0), cTrim(e2, 0));

    // idle hook runs on the batched CUDA worker thread and returns true instead of hanging.
    const HookState = struct {
        ran: bool = false,
        fn cb(raw_ctx: *anyopaque, _: *anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(raw_ctx));
            st.ran = true;
        }
    };
    var hs: HookState = .{};
    try testing.expect(runIdleHookWaitForTest(e2, HookState.cb, @ptrCast(&hs), 2 * std.time.ns_per_s));
    try testing.expect(hs.ran);

    // Submitting a prompt_logprobs request to batched CUDA fails closed with .unsupported.
    const DummySink = struct {
        fn onEvent(_: *anyopaque, _: u64, _: *const Event) callconv(.c) Action {
            return .go;
        }
    };
    const p = [_]u32{ 1, 2, 3 };
    const req: Request = .{
        .prompt = Span(u32).of(&p),
        .max_tokens = 4,
        .prompt_logprobs = true,
        .sampling = .{ .temperature = 0.0 },
    };
    const sv = cSubmit(e2, 1, &req, .{ .ctx = @ptrCast(&dummy_ctx), .event = DummySink.onEvent });
    try testing.expectEqual(Verdict.Code.unsupported, sv.code);
}
