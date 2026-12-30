// SPDX-License-Identifier: Apache-2.0
//! Pure C-ABI `QsModelVtable` implementation (`qs_model_vtable_v3`, #896) for `quicksilver-ai/qwen4`.
//!
//! Byte-for-byte ABI compatible with `quicksilver/packages/quickengine/src/model_vtable.zig`
//! and `engine_abi.zig` (ABI v2 / Model ABI v3), with zero MLX dependency, zero plugin pointers
//! crossing the C ABI, and zero GPU work inside `memory_stats` or `probe`.
//! Supports both `routes/hint8` and `routes/oq4e` from one binary.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const qe_abi = @import("quickengine_abi");
const engine_abi = qe_abi.engine_abi;
const model_vtable = qe_abi.model_vtable;
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const engine_mod = @import("engine.zig");
const route_mod = @import("route.zig");
const config_mod = @import("config.zig");
const routes_mod = @import("routes/root.zig");
const memory_plan = @import("memory_plan.zig");
const metal_exec = @import("metal_executor.zig");
const rdna_exec = @import("rdna_executor.zig");
const has_cuda_runtime = @hasDecl(qs.backend.cuda, "GraphLaneSpan");
const cuda_exec = if (has_cuda_runtime) @import("cuda_executor.zig") else struct {
    pub const MAX_VERIFY_T: usize = 8;
};
const cuda_mtp = if (has_cuda_runtime) @import("cuda_mtp.zig") else struct {};
const model_weights = @import("shared/model_weights.zig");
const ple_storage = @import("shared/ple_storage.zig");
const checkpoint_loader = @import("shared/checkpoint_loader.zig");
const gguf_weights = @import("shared/gguf_weights.zig");
const gpu_device = @import("shared/gpu_device.zig");
const pack_config = @import("shared/pack_config.zig");
const pack_fs = @import("shared/pack_fs.zig");
const spec_decode = @import("shared/spec_decode.zig");
const spec_tree = @import("shared/spec_tree.zig");
const turn_state = @import("turn_state.zig");
const TurnSnapshot = @import("quickcache").TurnSnapshot;

pub const model_abi_version = model_vtable.model_abi_version;
pub const qwen4_version = "0.1.0";
pub const qwen4_name = "qwen4";

pub const MAX_VERDICT_WHY_BYTES = engine_abi.MAX_VERDICT_WHY_BYTES;
pub const MAX_LOG_MSG_BYTES = engine_abi.MAX_LOG_MSG_BYTES;
pub const MAX_INFO_NAME_BYTES = engine_abi.MAX_INFO_NAME_BYTES;
pub const MAX_INFO_VERSION_BYTES = engine_abi.MAX_INFO_VERSION_BYTES;
pub const MAX_INFO_STARTUP_BYTES = engine_abi.MAX_INFO_STARTUP_BYTES;
pub const MAX_INFO_EOS = engine_abi.MAX_INFO_EOS;
pub const MAX_MODEL_NAME_BYTES = model_vtable.MAX_MODEL_NAME_BYTES;
pub const MAX_MODEL_VERSION_BYTES = model_vtable.MAX_MODEL_VERSION_BYTES;

pub const encodeStrTrunc = engine_abi.encodeStrTrunc;
pub const Span = engine_abi.Span;
pub const Str = engine_abi.Str;
pub const Verdict = engine_abi.Verdict;
pub const Progress = engine_abi.Progress;
pub const Report = engine_abi.Report;
pub const LogMsg = engine_abi.LogMsg;
pub const Host = engine_abi.Host;
pub const Open = engine_abi.Open;
pub const CacheHint = engine_abi.CacheHint;
pub const Memory = engine_abi.Memory;
pub const QsModelInfo = model_vtable.QsModelInfo;
pub const QsModelVtable = model_vtable.QsModelVtable;

/// Lock-free coherent 3-word atomic snapshot (seqlock over atomic u64 words) matching
/// `quickengine`'s `AtomicTriple` so `cMemoryStats` never races with worker slot mutations.
const AtomicTriple = struct {
    seq: std.atomic.Value(u64) = .init(0),
    w0: std.atomic.Value(u64) = .init(0),
    w1: std.atomic.Value(u64) = .init(0),
    w2: std.atomic.Value(u64) = .init(0),

    fn publish(self: *AtomicTriple, w0: u64, w1: u64, w2: u64) void {
        const v = self.seq.load(.monotonic);
        self.seq.store(v + 1, .release);
        self.w0.store(w0, .release);
        self.w1.store(w1, .release);
        self.w2.store(w2, .release);
        self.seq.store(v + 2, .release);
    }

    fn read(self: *const AtomicTriple) [3]u64 {
        while (true) {
            const v1 = self.seq.load(.acquire);
            if ((v1 & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            const w0 = self.w0.load(.acquire);
            const w1 = self.w1.load(.acquire);
            const w2 = self.w2.load(.acquire);
            const v2 = self.seq.load(.acquire);
            if (v1 == v2) return .{ w0, w1, w2 };
            std.atomic.spinLoopHint();
        }
    }
};

/// Lock-free coherent 4-word atomic snapshot (seqlock over atomic u64 words) for
/// `cReportJson(.metrics)` (`total_calls`, `cmd_bufs`, `drains`, `active_slots`).
const AtomicQuad = struct {
    seq: std.atomic.Value(u64) = .init(0),
    w0: std.atomic.Value(u64) = .init(0),
    w1: std.atomic.Value(u64) = .init(0),
    w2: std.atomic.Value(u64) = .init(0),
    w3: std.atomic.Value(u64) = .init(0),

    fn publish(self: *AtomicQuad, w0: u64, w1: u64, w2: u64, w3: u64) void {
        const v = self.seq.load(.monotonic);
        self.seq.store(v + 1, .release);
        self.w0.store(w0, .release);
        self.w1.store(w1, .release);
        self.w2.store(w2, .release);
        self.w3.store(w3, .release);
        self.seq.store(v + 2, .release);
    }

    fn read(self: *const AtomicQuad) [4]u64 {
        while (true) {
            const v1 = self.seq.load(.acquire);
            if ((v1 & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            const w0 = self.w0.load(.acquire);
            const w1 = self.w1.load(.acquire);
            const w2 = self.w2.load(.acquire);
            const w3 = self.w3.load(.acquire);
            const v2 = self.seq.load(.acquire);
            if (v1 == v2) return .{ w0, w1, w2, w3 };
            std.atomic.spinLoopHint();
        }
    }
};

/// Platform-independent stochastic GPU sampler specification passed from `engine_entry.zig`
/// into CUDA SM120/SM121 (`sampler_sort_kernel` / `sampler_one_block_kernel`).
pub const CudaSamplerSpec = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    min_p: f32 = 0.0,
    seed: u64 = 0,
    greedy: bool = true,
};

fn toCudaSamplerParams(spec: CudaSamplerSpec, counter: u64) cuda_exec.SamplerParams {
    const is_greedy = spec.greedy or spec.temperature <= 0.0 or spec.top_k == 1 or spec.min_p >= 1.0 or !std.math.isFinite(1.0 / spec.temperature);
    return .{
        .top_k = if (spec.top_k > 0) @intCast(@min(spec.top_k, 64)) else 0,
        .top_p = if (spec.top_p > 0.0 and spec.top_p < 1.0) spec.top_p else 1.0,
        .min_p = if (spec.min_p > 0.0 and spec.min_p < 1.0) spec.min_p else 0.0,
        .temperature = if (is_greedy) 0.0 else spec.temperature,
        .min_keep = 1,
        .seed = spec.seed,
        .counter = counter,
        .greedy = is_greedy,
    };
}

/// Multi-slot (`B = 1..16`) CUDA SM120/SM121 runtime wrapper owned by `Handle` when
/// `active_route == .cuda`. Slot 0 owns the proven solo CUDA Graph + MTP speculative
/// fast path; slots `0..max_slots-1` hold strictly isolated GDN/QSA/PLE state and execute
/// together via captured segmented CUDA Graphs (`batch_graphs[B - 1]`).
const CudaSlotMeta = struct {
    pos: u32 = 0,
    prompt_accum: std.ArrayListUnmanaged(i32) = .empty,
    mtp_synced: bool = false,
    dirty: bool = false,
};

const CudaGpu = if (has_cuda_runtime) struct {
    alloc: std.mem.Allocator,
    exec: *cuda_exec.CudaExecutor,
    mtp: ?cuda_mtp.MtpDrafter = null,
    memory: memory_plan.MemoryPlan,
    max_slots: u32,
    slots: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]CudaSlotMeta = @splat(.{}),
    // Slot-0 MTP speculative state (automatically re-enabled when solo on slot 0)
    last_round_root_pos: u32 = 0,
    pending_window_tokens: [cuda_exec.MAX_VERIFY_T]i32 = @splat(0),
    pending_verify_out: [cuda_exec.MAX_VERIFY_T]i32 = @splat(0),
    pending_window_len: usize = 0,
    last_commit_t: usize = 0,
    last_commit_pos: usize = 0,
    last_commit_accepted: usize = 0,
    last_commit_tokens: [cuda_exec.MAX_VERIFY_T]i32 = @splat(0),
    last_draft_probs: [cuda_exec.MAX_VERIFY_T - 1]f32 = @splat(0),
    last_draft_count: usize = 0,
    cum: cuda_mtp.DraftCumAdapt = .{},
    // Multi-slot batched MTP speculative round state (`B = 2..16`)
    batch_slots: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = @splat(0),
    batch_lens: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = @splat(0),
    batch_pos0s: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = @splat(0),
    batch_tokens: [cuda_exec.MAX_WORK_ROWS_BATCH]i32 = @splat(0),
    batch_verify_out: [cuda_exec.MAX_WORK_ROWS_BATCH]i32 = @splat(0),
    batch_draft_probs: [routes_mod.cuda.MAX_CONCURRENT_SLOTS][cuda_exec.MAX_VERIFY_T - 1]f32 = @splat(@splat(0)),
    batch_draft_counts: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]usize = @splat(0),
    batch_n_segs: usize = 0,
    logits_scratch: []f32,

    fn findBasaltFile(alloc: std.mem.Allocator, model_dir: []const u8) !?[]u8 {
        if (model_dir.len == 0) return null;
        var pack = try pack_fs.ModelPack.open(alloc, model_dir);
        defer pack.deinit();
        const names = try pack.listBySuffix(alloc, ".basalt");
        defer pack_fs.freeNames(alloc, names);
        if (names.len == 0) return null;
        return try std.fs.path.join(alloc, &.{ model_dir, names[0] });
    }

    fn probeCubinDirWithManifest(alloc: std.mem.Allocator, candidate: []u8) ?[]u8 {
        var pack = pack_fs.ModelPack.open(alloc, candidate) catch {
            alloc.free(candidate);
            return null;
        };
        defer pack.deinit();
        var sh = pack.openShard("cubin.manifest") catch {
            alloc.free(candidate);
            return null;
        };
        sh.close();
        return candidate;
    }

    fn probeCubinBase(alloc: std.mem.Allocator, base: []const u8, arch_tag: ?[]const u8) !?[]u8 {
        if (arch_tag) |tag| {
            const sub_a = try std.fmt.allocPrint(alloc, "{s}a", .{tag});
            defer alloc.free(sub_a);
            const cand_a = try std.fs.path.join(alloc, &.{ base, sub_a });
            if (probeCubinDirWithManifest(alloc, cand_a)) |found| return found;
            const cand_p = try std.fs.path.join(alloc, &.{ base, tag });
            if (probeCubinDirWithManifest(alloc, cand_p)) |found| return found;
        }
        const cand = try alloc.dupe(u8, base);
        if (probeCubinDirWithManifest(alloc, cand)) |found| return found;
        return null;
    }

    fn resolveCubinDir(alloc: std.mem.Allocator, model_dir: []const u8, arch_tag: ?[]const u8) !?[]u8 {
        if (std.c.getenv("QWEN4_CUDA_CUBIN_DIR")) |env_z| {
            const env_s = std.mem.span(env_z);
            if (env_s.len > 0) {
                if (try probeCubinBase(alloc, env_s, arch_tag)) |found| return found;
                return try alloc.dupe(u8, env_s);
            }
        }
        if (model_dir.len > 0) {
            const candidate = try std.fs.path.join(alloc, &.{ model_dir, "cubin" });
            defer alloc.free(candidate);
            if (try probeCubinBase(alloc, candidate, arch_tag)) |found| return found;
        }
        // Check cubin directories packaged alongside libqwen4.so (for qpk-installed packages).
        if (comptime @import("builtin").os.tag == .linux) {
            const DlInfo = extern struct {
                dli_fname: ?[*:0]const u8 = null,
                dli_fbase: ?*anyopaque = null,
                dli_sname: ?[*:0]const u8 = null,
                dli_saddr: ?*anyopaque = null,
            };
            const dl = struct {
                extern "c" fn dladdr(addr: *const anyopaque, info: *DlInfo) c_int;
            };
            var info: DlInfo = .{};
            if (dl.dladdr(@ptrCast(&vtable), &info) != 0) {
                if (info.dli_fname) |fname_z| {
                    const fname = std.mem.span(fname_z);
                    if (std.fs.path.dirname(fname)) |lib_dir| {
                        const rels = [_][]const []const u8{
                            &.{ lib_dir, "..", "share", "qwen4", "cubin" },
                            &.{ lib_dir, "..", "..", "cubin" },
                            &.{ lib_dir, "..", "cubin" },
                            &.{ lib_dir, "cubin" },
                        };
                        for (rels) |parts| {
                            const base = try std.fs.path.join(alloc, parts);
                            defer alloc.free(base);
                            if (try probeCubinBase(alloc, base, arch_tag)) |found| return found;
                        }
                    }
                }
            }
        }
        return null;
    }

    fn init(
        alloc: std.mem.Allocator,
        basalt_path: []const u8,
        cubin_dir: []const u8,
        cfg: config_mod.Config,
        ctx_win: u32,
        prefill_chunk: u32,
        drafter_window: u32,
        max_concurrent: u32,
        memory_budget: u64,
        refusal_out: ?*model_weights.Refusal,
    ) !CudaGpu {
        const conc: u32 = @max(max_concurrent, 1);
        if (conc > routes_mod.cuda.MAX_CONCURRENT_SLOTS) return error.InvalidConcurrency;

        const exec = try alloc.create(cuda_exec.CudaExecutor);
        errdefer alloc.destroy(exec);
        exec.* = try cuda_exec.CudaExecutor.initWithPlan(
            alloc,
            basalt_path,
            cubin_dir,
            cfg,
            ctx_win,
            prefill_chunk,
            drafter_window,
            conc,
            memory_plan.quickplan.budgetFromOpen(memory_budget),
            refusal_out,
        );
        errdefer exec.deinit();
        try exec.warmPrefillWithChunk(prefill_chunk);
        try exec.warmVerifyWindows();
        if (conc > 1) {
            try exec.warmBatchSizes(conc);
        }

        // Single `has_mtp` owner: derived once by `buildExactGpuSpec` from config + `.basalt`
        // section sizes and stored on `exec.planned_has_mtp` so `load_bytes`, `planCudaMemoryWithSpec`,
        // and `CudaGpu.init` always agree.
        const has_mtp = exec.planned_has_mtp;
        var mtp: ?cuda_mtp.MtpDrafter = null;
        errdefer if (mtp) |*m| m.deinit();
        if (has_mtp) {
            if (conc > 1) try exec.warmVerifyBatchBuckets(conc);
            var m = try cuda_mtp.MtpDrafter.initWithWindow(exec, drafter_window);
            errdefer m.deinit();
            try m.warm();
            mtp = m;
        }
        // Non-circular post-load check (#362 B2): sum EVERY real allocated `.device_local`
        // `qs.Buffer.len` across `CudaExecutor`, `PrefillState`, `CudaVramStreamer`, and
        // `MtpDrafter`, then verify against `exec.memory_plan` and refuse with exact sizes on drift.
        const actual_memory = exec.memory_plan;
        var reserved = actual_memory.count();
        try exec.recordReserved(&reserved);
        if (mtp) |*m| try m.recordReserved(&reserved);
        if (actual_memory.verify(&reserved)) |mm| {
            model_weights.Refusal.setOpt(
                refusal_out,
                "qwen4 cuda post-load memory mismatch on part={s}: planned={d} reserved={d}",
                .{ mm.part, mm.planned, mm.reserved },
            );
            return error.MemoryPlanMismatch;
        }

        const logits_scratch = try alloc.alloc(f32, cfg.vocab_size);
        @memset(logits_scratch, 0);

        return .{
            .alloc = alloc,
            .exec = exec,
            .mtp = mtp,
            .memory = actual_memory,
            .max_slots = conc,
            .logits_scratch = logits_scratch,
        };
    }

    fn deinit(self: *CudaGpu) void {
        for (&self.slots) |*s| s.prompt_accum.deinit(self.alloc);
        self.alloc.free(self.logits_scratch);
        if (self.mtp) |*m| m.deinit();
        self.exec.deinit();
        self.alloc.destroy(self.exec);
    }

    fn resetSlot(self: *CudaGpu, slot: u32) !void {
        if (slot >= self.max_slots) return error.InvalidSlot;
        const sm = &self.slots[slot];
        const had_state = sm.dirty or sm.pos != 0;
        if (had_state) {
            try self.exec.resetSlot(slot);
            sm.dirty = false;
        }
        sm.pos = 0;
        sm.prompt_accum.clearRetainingCapacity();
        sm.mtp_synced = false;
        if (self.mtp) |*m| {
            if (self.max_slots == 1) {
                if (had_state or self.last_commit_t != 0 or self.pending_window_len != 0) {
                    try m.reset();
                }
            } else {
                m.resetSlot(slot);
            }
        }
        if (slot == 0) {
            self.last_round_root_pos = 0;
            self.pending_window_len = 0;
            self.last_commit_t = 0;
            self.last_commit_pos = 0;
            self.last_commit_accepted = 0;
            self.last_draft_count = 0;
            self.cum.reset();
        }
    }

    fn slotPos(self: *const CudaGpu, slot: u32) ?u32 {
        return if (slot < self.max_slots) self.slots[slot].pos else null;
    }

    fn maxDraftTokens(self: *const CudaGpu) u32 {
        return if (self.mtp != null) @as(u32, cuda_exec.MAX_VERIFY_T - 1) else 0;
    }

    fn startupTag(_: *const CudaGpu) []const u8 {
        return "cuda-sm120-graphs";
    }
} else struct {
    memory: memory_plan.MemoryPlan,
    max_slots: u32 = 1,
    slots: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]CudaSlotMeta = @splat(.{}),
    mtp: ?void = null,

    fn findBasaltFile(alloc: std.mem.Allocator, model_dir: []const u8) !?[]u8 {
        if (model_dir.len == 0) return null;
        var pack = try pack_fs.ModelPack.open(alloc, model_dir);
        defer pack.deinit();
        const names = try pack.listBySuffix(alloc, ".basalt");
        defer pack_fs.freeNames(alloc, names);
        if (names.len == 0) return null;
        return try std.fs.path.join(alloc, &.{ model_dir, names[0] });
    }

    fn resolveCubinDir(_: std.mem.Allocator, _: []const u8) !?[]u8 {
        return null;
    }

    fn init(_: std.mem.Allocator, _: []const u8, _: []const u8, _: config_mod.Config, _: u32, _: u32, _: u32, _: u32, _: u64, _: ?*model_weights.Refusal) error{ UnsupportedBackend, MemoryBudgetExceeded, InvalidConcurrency }!@This() {
        return error.UnsupportedBackend;
    }

    fn deinit(_: *@This()) void {}
    fn resetSlot(_: *@This(), _: u32) !void {}
    fn slotPos(self: *const @This(), slot: u32) ?u32 {
        return if (slot < self.max_slots) self.slots[slot].pos else null;
    }
    fn maxDraftTokens(_: *const @This()) u32 {
        return 0;
    }
    fn startupTag(_: *const @This()) []const u8 {
        return "cuda-sm120-graphs";
    }
};

const Handle = struct {
    allocator: std.mem.Allocator,
    engine: engine_mod.Engine,
    gpu: ?metal_exec.MetalExecutor = null,
    rdna_gpu: ?rdna_exec.RdnaExecutor = null,
    cuda_gpu: ?CudaGpu = null,
    mem_snap: AtomicTriple = .{},
    metrics_snap: AtomicQuad = .{},
    /// The last conversation, for its next turn (#80). Only used with `gpu`.
    turn: TurnSnapshot,
    /// The copy that a prompt step of a running request will make.
    pending_capture: ?PendingCapture = null,

    const PendingCapture = struct { slot: u32, handle: u64 };

    fn reusesTurns(self: *const Handle) bool {
        return self.gpu != null and self.engine.prompt_reuse;
    }

    /// Gives the kept slot to a prompt that continues its conversation. Returns the slot and the
    /// number of tokens to skip.
    fn resumeTurn(self: *Handle, req_id: u64, prompt: []const u32, hint: *const CacheHint) ?struct { u32, u32 } {
        const g = if (self.gpu) |*g| g else return null;
        if (hint.cold) {
            self.turn.invalidate();
            return null;
        }
        if (prompt.len <= self.turn.tokens.items.len + turn_state.MIN_NEW_ROWS) return null;
        const hit = self.turn.take(prompt, hint.key) orelse return null;
        const pos = hit.point.token_pos;
        const restored = g.restoreTurn(hit.slot, hit.point.recurrent_handle) catch |err| blk: {
            std.log.warn("qwen4: the last conversation cannot be reused: {s}", .{@errorName(err)});
            break :blk 0;
        };
        if (restored == pos) {
            if (self.engine.allocSlotAt(req_id, hit.slot, pos)) return .{ hit.slot, pos } else |_| {}
        }
        // The slot is still free here, and the miss path resets it.
        self.turn.invalidate();
        return null;
    }

    /// Plans the copy for the next turn. A request without it still runs.
    fn planCapture(self: *Handle, slot: u32, cached: u32, prompt: []const u32, hint: *const CacheHint) void {
        if (!self.reusesTurns() or !hint.keep) return;
        const prompt_len = std.math.cast(u32, prompt.len) orelse return;
        const g = if (self.gpu) |*g| g else return;
        // Without a later place, the copy that this turn started from stays.
        const at = g.turnCopyPoint(cached, prompt_len, TurnSnapshot.capturePoint(prompt_len, hint.history_len)) orelse return;
        self.beginCapture(g, slot, at, prompt, hint.key) catch |err| {
            std.log.warn("qwen4: no copy for the next turn: {s}", .{@errorName(err)});
            self.turn.invalidate();
        };
    }

    fn beginCapture(self: *Handle, g: *metal_exec.MetalExecutor, slot: u32, at: u32, prompt: []const u32, key: u64) !void {
        const handle = try self.turn.beginCapture(slot, key, prompt[0..at]);
        try g.planTurn(slot, at, @intCast(prompt.len), handle);
        self.pending_capture = .{ .slot = slot, .handle = handle };
    }

    /// After a prompt step of `slot`: whether it made the copy.
    fn noteCapture(self: *Handle, slot: u32) void {
        const p = self.pending_capture orelse return;
        if (p.slot != slot or !self.gpu.?.turnCopied(p.handle)) return;
        self.pending_capture = null;
        self.turn.finishCapture(p.handle) catch self.turn.evict(slot);
    }

    /// The PLE mode in use, or the option if no executor holds the weights.
    fn pleModeName(self: *const Handle) []const u8 {
        return if (self.gpu) |*g| g.ple_mode.name() else self.engine.ple_mode.name();
    }

    /// The memory plan of the open executor. Null for a model without weights, which holds no memory of its own.
    fn memoryPlan(self: *const Handle) ?*const memory_plan.MemoryPlan {
        if (self.gpu) |*g| return &g.memory;
        if (self.rdna_gpu) |*r| return &r.memory;
        if (self.cuda_gpu) |*c| return &c.memory;
        return null;
    }

    fn publishSnapshots(self: *Handle) void {
        // All memory is reserved at open. Only the kept turn can go, by `trim`, and come back with the next copy.
        const turn_held = if (self.gpu) |*g| g.turn != null else false;
        const mem: memory_plan.Stats = if (self.memoryPlan()) |plan| plan.stats(turn_held) else .{ .active = 0, .cache = 0, .peak = 0 };
        self.mem_snap.publish(mem.active, mem.cache, mem.peak);
        var active_slots: u64 = 0;
        for (self.engine.slots) |sl| {
            if (sl.in_use) active_slots += 1;
        }

        const total_calls: u64 = self.engine.telemetry.total();
        const cmd_bufs: u64 = if (self.gpu) |*g|
            (if (g.last_receipt) |r| r.command_buffers else 0)
        else if (self.rdna_gpu) |*r|
            (if (r.last_receipt) |rc| rc.cmd_bufs else 0)
        else
            0;
        const drains: u64 = if (self.gpu) |*g|
            (if (g.last_receipt) |r| r.host_sync_drains else 0)
        else if (self.rdna_gpu) |*r|
            (if (r.last_receipt) |rc| rc.host_sync_drains else 0)
        else
            0;
        self.metrics_snap.publish(total_calls, cmd_bufs, drains, active_slots);
    }
};

/// Test-only read access to the loaded `LoadedQwen4Weights` inside an opened vtable handle.
pub fn debugModelWeights(model: *anyopaque) ?*const model_weights.LoadedQwen4Weights {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| &g.weights else null;
}

fn verdictFromOpenError(err: anyerror, refusal: *const model_weights.Refusal) Verdict {
    const detail = refusal.slice();
    const withDetail = struct {
        fn make(code: Verdict.Code, fallback: []const u8, d: []const u8) Verdict {
            return Verdict.named(code, if (d.len > 0) d else fallback);
        }
    }.make;
    return switch (err) {
        error.RoutePackMismatch => withDetail(.unsupported, "qwen4 route does not match model pack format", detail),
        error.UnsupportedModelType => withDetail(.unsupported, "unsupported model_type for qwen4", detail),
        error.UnsupportedPackFormat => withDetail(.unsupported, "unsupported qwen4 pack format", detail),
        error.UnsupportedBackend => withDetail(.unsupported, "qwen4 pack is not supported on this backend", detail),
        error.InvalidRouteValue => withDetail(.unsupported, "invalid options_json value for 'route'", detail),
        error.InvalidPrefillChunkValue => withDetail(.unsupported, "invalid options_json value for 'prefill_chunk'", detail),
        error.InvalidPleModeValue => withDetail(.unsupported, "invalid options_json value for 'ple_mode'", detail),
        error.InvalidPleCacheMbValue => withDetail(.unsupported, "invalid options_json value for 'ple_cache_mb'", detail),
        error.UnsupportedPleModeForRoute => withDetail(.unsupported, "ple_mode='cached' is not supported on route 'rdna_gguf'", detail),
        error.InvalidDraftModelValue => withDetail(.unsupported, "invalid options_json value for 'draft_model'", detail),
        error.InvalidDrafterWindowValue => withDetail(.unsupported, "invalid options_json value for 'drafter_window'", detail),
        error.InvalidPromptLogitsDumpValue => withDetail(.unsupported, "invalid options_json value for 'prompt_logits_dump'", detail),
        error.InvalidCopyTraceValue => withDetail(.unsupported, "invalid options_json value for 'copy_trace'", detail),
        error.InvalidPrefillRouterValue => withDetail(.unsupported, "invalid options_json value for 'prefill_router'", detail),
        error.InvalidPromptReuseValue => withDetail(.unsupported, "invalid options_json value for 'prompt_reuse'", detail),
        error.InvalidPrefillPrecisionValue => withDetail(.unsupported, "invalid options_json value for 'prefill_precision'", detail),
        error.InvalidKvCacheValue => withDetail(.unsupported, "invalid options_json value for 'kv_cache'", detail),
        error.InvalidDecodePrecisionValue => withDetail(.unsupported, "invalid options_json value for 'decode_precision'", detail),
        error.UnsupportedPrecisionCombination => withDetail(.unsupported, "unsupported precision option combination for this qwen4 pack", detail),
        error.UnknownOptionKey => withDetail(.unsupported, "unknown key in options_json", detail),
        error.ContextTooLong => withDetail(.unsupported, std.fmt.comptimePrint("the context is too long: qwen4 supports at most {d} tokens", .{memory_plan.MAX_CONTEXT}), detail),
        error.MemoryBudgetExceeded, error.ArenaOutOfMemory => withDetail(.too_large, "qwen4 memory requirement exceeds memory_budget", detail),
        error.MemoryPlanMismatch => withDetail(.failed, "qwen4 allocated GPU memory does not match the upfront memory plan", detail),
        error.InvalidPack => withDetail(.failed, "qwen4 .basalt pack failed load-time schema/bounds validation", detail),
        error.InvalidCubinManifest => withDetail(.failed, "qwen4 cuda cubin.manifest missing or invalid", detail),
        error.CubinArchMismatch => withDetail(.unsupported, "qwen4 cuda cubins do not match active GPU SM architecture", detail),
        error.UnpinnedCubin => withDetail(.failed, "qwen4 cuda cubin is not pinned in cubin.manifest", detail),
        error.CubinChecksumMismatch => withDetail(.failed, "qwen4 cuda cubin SHA-256 does not match cubin.manifest", detail),
        error.MetalNaxUnavailable, error.NoMetalDevice => withDetail(.unsupported, gpu_device.needs_gpu, detail),
        error.NoGpuDevice => withDetail(.unsupported, "qwen4: no supported GPU device available", detail),
        error.UnsupportedMacos => withDetail(.unsupported, gpu_device.needs_macos, detail),
        error.ModelHasNoWeights => withDetail(.failed, "the model folder has no weights", detail),
        error.MissingPleTable => withDetail(.unsupported, "qwen4 config has PLE layers but no PLE table was found", detail),
        error.UnexpectedPleTensors => withDetail(.unsupported, "qwen4 checkpoint has PLE tensors on a layer that ple_layer_ids does not name", detail),
        error.InvalidPleHashOverride => withDetail(.unsupported, "qwen4 PLE hash override tensor has invalid dtype or length", detail),
        error.PleRowWidthMismatch => withDetail(.unsupported, "qwen4 PLE gather row width does not match PLE table row width", detail),
        error.PleCachePlanMismatch => withDetail(.failed, "qwen4 PLE row cache plan does not match on-disk PLE table layout", detail),
        error.UnsupportedSafetensorsDType => withDetail(.unsupported, "qwen4 checkpoint contains an unsupported safetensors dtype", detail),
        error.UnsupportedRouteWeightDtype => withDetail(.unsupported, "qwen4 checkpoint weight dtype does not match route/config.json quant section", detail),
        error.InvalidConfigValue => withDetail(.unsupported, "config.json or generation_config.json: a value has the wrong type", detail),
        error.MissingRequiredField => withDetail(.unsupported, "config.json: a required value is missing", detail),
        error.InvalidExpertFormat => withDetail(.unsupported, "config.json: hint4l_quant.expert_format must be " ++ config_mod.EXPERT_FORMATS, detail),
        error.InvalidTrunkFormat => withDetail(.unsupported, "config.json: hint4l_quant.trunk_format must be " ++ config_mod.TRUNK_FORMATS, detail),
        error.InvalidHintV2Record => withDetail(.unsupported, "config.json: hint_v2 is missing or contradicts hint4l_quant", detail),
        error.InvalidHint4v2Table => withDetail(.unsupported, "config.json: unsupported or mismatched hint4_v2.table", detail),
        error.InvalidPleNgramQuant => withDetail(.unsupported, "config.json: unsupported or mismatched ple_ngram_quant", detail),
        error.ExpertFormatMismatch => withDetail(.unsupported, "config.json: expert_format contradicts loaded expert tensors", detail),
        error.InvalidLayerGeometry => withDetail(.unsupported, "the model sizes are not supported on this qwen4 route", detail),
        error.InvalidDimensions => withDetail(.unsupported, "qwen4 checkpoint tensor dimensions do not match config", detail),
        error.DimOutOfRange => withDetail(.unsupported, "qwen4 checkpoint tensor dimension is out of range", detail),
        error.UnsupportedLinearLayout => withDetail(.unsupported, "qwen4 checkpoint linear layout is unsupported on this device", detail),
        error.TooManyEndTokens => withDetail(.unsupported, std.fmt.comptimePrint("the model has more than {d} end tokens (eos_token_id or GGUF tokenizer)", .{config_mod.MAX_END_TOKENS}), detail),
        error.TooManyGdnLayers => withDetail(.unsupported, "qwen4 checkpoint exceeds maximum supported GDN layers (128)", detail),
        error.DFlash2DirNotFound => withDetail(.failed, "qwen4 draft_model directory is not readable", detail),
        error.DFlash2ConfigNotFound => withDetail(.failed, "qwen4 draft_model config.json not found", detail),
        error.DFlash2WeightsNotFound => withDetail(.failed, "qwen4 draft_model safetensors weights not found", detail),
        error.InvalidDFlash2Config => withDetail(.failed, "qwen4 draft_model config.json is invalid", detail),
        error.InvalidDFlash2TargetLayers => withDetail(.failed, "qwen4 draft_model target_layer_ids are invalid", detail),
        error.InvalidDFlash2Codebook => withDetail(.failed, "qwen4 draft_model selector codebook is invalid", detail),
        error.UnsupportedDFlash2Geometry => withDetail(.unsupported, "qwen4 DFlash2 drafter geometry is unsupported", detail),
        error.VerifyUnsupported => withDetail(.unsupported, "qwen4 drafter configured on pack that cannot verify", detail),
        error.ConfigFileNotFound => withDetail(.failed, "config.json not found", detail),
        error.ConfigReadFailed => withDetail(.failed, "config.json or generation_config.json exists but cannot be read", detail),
        error.InvalidPleTableDir => withDetail(.unsupported, "config.json: ple_ngram_table.dir must be one plain folder name and ple_ngram_table.repo must be owner/repo", detail),
        error.InvalidPleTableSha256 => withDetail(.unsupported, "config.json: ple_ngram_table.sha256 must be a 64-char hex SHA-256 digest", detail),
        error.PleTableDigestMismatch => withDetail(.unsupported, "PLE table manifest ple_ngram_table.json is missing or its SHA-256 disagrees with config.json", detail),
        error.WeightsUnreadable => withDetail(.failed, "the model weights exist but cannot be read", detail),
        error.WeightFileChanged => withDetail(.failed, "a weight file changed while the model was loading; the log names it", detail),
        error.UnsafeShardName => withDetail(.unsupported, "model.safetensors.index.json names a shard outside the model folder", detail),
        error.TokenizerFileNotFound => withDetail(.failed, "neither tokenizer.json nor tiktoken.model found", detail),
        error.MalformedRanks => withDetail(.failed, "malformed tiktoken.model: each line must be a base64 token and its rank, and the ranks must count up from 0", detail),
        error.MissingPretokenizeRegex => withDetail(.failed, "tiktoken.model needs the split regex 'pretokenize_regex' in tokenizer_config.json", detail),
        error.MissingAddedTokens => withDetail(.failed, "tiktoken.model needs the special tokens 'added_tokens_decoder' in tokenizer_config.json", detail),
        error.InvalidAddedToken => withDetail(.failed, "tokenizer_config.json: each entry of 'added_tokens_decoder' must be a token id with an object", detail),
        error.TokenizerReadFailed, error.TokenizerConfigReadFailed, error.ChatTemplateReadFailed => withDetail(.failed, "failed to read tokenizer/template metadata", detail),
        error.InvalidJson, error.InvalidOptionsJson, error.MalformedConfig, error.InvalidTokenizerJson, error.InvalidTokenizerConfigJson, error.InvalidConfigJson => withDetail(.failed, "malformed json", detail),
        error.ConflictingShardMetadata => withDetail(.unsupported, "conflicting metadata across GGUF shards", detail),
        error.MissingRequiredMetadata => withDetail(.unsupported, "missing required GGUF metadata", detail),
        error.ContradictsTensorShape => withDetail(.unsupported, "GGUF metadata contradicts tensor shape", detail),
        error.IndexOutOfBounds => withDetail(.unsupported, "GGUF metadata index out of bounds", detail),
        error.MetadataOutOfRange => withDetail(.unsupported, "GGUF metadata value out of range", detail),
        error.UnsupportedGgmlType => withDetail(.unsupported, "qwen4 GGUF tensor quantization type is unsupported", detail),
        error.InvalidTensorDims => withDetail(.unsupported, "qwen4 GGUF tensor dimensions are invalid", detail),
        error.UnalignedBlockShape => withDetail(.unsupported, "qwen4 GGUF tensor block shape is unaligned", detail),
        error.IncompleteSplitSet => withDetail(.failed, "incomplete GGUF split set", detail),
        error.DuplicateTensorName => withDetail(.failed, "duplicate tensor name across GGUF shards", detail),
        error.IntegerOverflow => withDetail(.failed, "GGUF tensor offset or size integer overflow", detail),
        error.InvalidAlignment => withDetail(.failed, "invalid GGUF alignment", detail),
        error.TooManyEntries => withDetail(.failed, "GGUF header exceeds maximum entry count", detail),
        error.InvalidGgufValueType => withDetail(.failed, "invalid GGUF metadata value type", detail),
        error.NoGgufFound, error.ShardReadFailed, error.BadMagic, error.UnsupportedVersion, error.TruncatedHeader => withDetail(.failed, @errorName(err), detail),
        else => withDetail(.failed, @errorName(err), detail),
    };
}

fn verdictFromRdnaError(err: anyerror, refusal: *const model_weights.Refusal) Verdict {
    const detail = refusal.slice();
    const withDetail = struct {
        fn make(code: Verdict.Code, fallback: []const u8, d: []const u8) Verdict {
            return Verdict.named(code, if (d.len > 0) d else fallback);
        }
    }.make;
    return switch (err) {
        error.UnsupportedGgmlType => withDetail(.unsupported, "qwen4 GGUF tensor quantization type is unsupported", detail),
        error.InvalidTensorDims => withDetail(.unsupported, "qwen4 GGUF tensor dimensions do not match config (Engram PLE tables unsupported on rdna_gguf)", detail),
        error.BatchTooLarge => withDetail(.unsupported, "qwen4 rdna_gguf max_concurrent exceeds B=8", detail),
        else => verdictFromOpenError(err, refusal),
    };
}

fn cProbe(model_dir: Str, config_json: Str, out: *Verdict) callconv(.c) bool {
    var cfg_diag: pack_config.PackConfigDiag = .{ .emit_logs = false };
    const res = engine_mod.Engine.probePack(std.heap.page_allocator, model_dir.slice(), config_json.slice(), &cfg_diag);
    if (!res.supported) {
        const why = if (cfg_diag.refusal().len > 0) cfg_diag.refusal() else "not a supported qwen4 checkpoint";
        out.* = Verdict.named(.unsupported, why);
        return false;
    }
    out.* = Verdict.ok;
    return true;
}

fn cLoadBytes(o: *const Open, bytes: *u64) callconv(.c) Verdict {
    return loadBytesImpl(o, false, bytes);
}

/// Served `engine_entry` entry point: resolves the route once through `route.resolveRoute` and
/// clamps concurrency to `ActiveRoute.maxConcurrent()` so `load_bytes` and `open` never disagree.
pub fn loadBytesForServe(o: *const Open, bytes: *u64) Verdict {
    return loadBytesImpl(o, true, bytes);
}

/// Single-owner RDNA prefill chunk resolver shared by `load_bytes` and `open`: delegates
/// `prefill_chunk == null` (auto `0`) to `route.selectAutoPrefillChunk` with RDNA's ladder.
fn resolveRdnaPrefillChunk(
    alloc: std.mem.Allocator,
    model_dir: []const u8,
    cfg: config_mod.Config,
    ple_ngram: ?@import("shared/ple_hash.zig").NgramHash,
    ctx_win: u32,
    requested: ?u32,
    conc: u32,
    draft_model: ?[]const u8,
    memory_budget: u64,
) !u32 {
    const base = @min(route_mod.resolvePrefillChunk(requested, ctx_win), routes_mod.rdna.MAX_PREFILL_CHUNK);
    if (requested != null) return base;
    const Probe = struct {
        alloc: std.mem.Allocator,
        model_dir: []const u8,
        cfg: config_mod.Config,
        ple_ngram: ?@import("shared/ple_hash.zig").NgramHash,
        ctx_win: u32,
        conc: u32,
        draft_model: ?[]const u8,
        fn loadBytes(p: @This(), chunk: u32) !u64 {
            return rdna_exec.RdnaExecutor.planLoadBytes(p.alloc, p.model_dir, p.cfg, p.ple_ngram, p.ctx_win, chunk, p.conc, p.draft_model);
        }
    };
    return route_mod.selectAutoPrefillChunk(
        &routes_mod.rdna.PREFILL_CHUNKS,
        base,
        ctx_win,
        routes_mod.rdna.MAX_PREFILL_CHUNK,
        memory_budget,
        Probe{
            .alloc = alloc,
            .model_dir = model_dir,
            .cfg = cfg,
            .ple_ngram = ple_ngram,
            .ctx_win = ctx_win,
            .conc = conc,
            .draft_model = draft_model,
        },
        Probe.loadBytes,
    );
}

const CudaDevicePlanFacts = struct {
    ceiling: ?u64 = null,
    shared_memory: bool = false,
    arch_buf: [16]u8 = @splat(0),
    arch_len: usize = 0,

    fn archTag(self: *const CudaDevicePlanFacts) ?[]const u8 {
        return if (self.arch_len > 0) self.arch_buf[0..self.arch_len] else null;
    }
};

/// Opens a transient CUDA device context (skipped under `QWEN4_HOST_TEST`) so BOTH `load_bytes`
/// and `open` observe the exact same `gpu_device.memoryLimitBytes(dev)` ceiling and
/// `dev.info.has_unified_memory` flag before sizing.
fn resolveCudaDevicePlanFacts(refusal: *model_weights.Refusal) !CudaDevicePlanFacts {
    var facts: CudaDevicePlanFacts = .{};
    if (gpu_device.isHostTestWithoutGpu()) return facts;
    var dev = (try gpu_device.openCudaDevice(refusal)) orelse return facts;
    defer dev.deinit();
    const raw_lim = gpu_device.memoryLimitBytes(dev);
    facts.ceiling = if (raw_lim > 0) raw_lim else null;
    facts.shared_memory = dev.info.has_unified_memory;
    const arch = dev.info.arch_name_buf[0..dev.info.arch_name_len];
    const trimmed = std.mem.trimEnd(u8, arch, "a");
    if (std.mem.startsWith(u8, trimmed, "sm_") and trimmed.len <= facts.arch_buf.len) {
        @memcpy(facts.arch_buf[0..trimmed.len], trimmed);
        facts.arch_len = trimmed.len;
    }
    return facts;
}

fn resolveCudaPlanParams(
    cfg: config_mod.Config,
    sections_opt: ?@import("shared/basalt_pack.zig").SectionBytes,
    ctx_win: u32,
    conc: u32,
    requested_chunk: ?u32,
    requested_drafter_window: ?u32,
    memory_budget: u64,
    refusal: *model_weights.Refusal,
) !struct { chunk: u32, drafter_window: u32, facts: CudaDevicePlanFacts } {
    const eff_win = routes_mod.cuda.resolveDrafterWindow(requested_drafter_window, ctx_win) catch |err| {
        if (err == error.InvalidDrafterWindowValue) {
            var win_buf: [160]u8 = undefined;
            const min_w: u32 = @min(routes_mod.cuda.MTP_MIN_DRAFTER_WINDOW, @max(ctx_win, 1));
            refusal.setFmt("{s}", .{route_mod.formatDrafterWindowTooSmall(&win_buf, requested_drafter_window orelse 0, min_w)});
        }
        return err;
    };
    const facts = try resolveCudaDevicePlanFacts(refusal);
    const chunk = try routes_mod.cuda.chooseAutoPrefillChunkWithDevice(
        cfg,
        sections_opt,
        ctx_win,
        requested_chunk,
        conc,
        cfg.num_nextn_predict_layers > 0,
        eff_win,
        facts.shared_memory,
        memory_plan.quickplan.budgetFromOpen(memory_budget),
        facts.ceiling,
    );
    return .{ .chunk = chunk, .drafter_window = eff_win, .facts = facts };
}

fn loadBytesImpl(o: *const Open, clamp_to_route_max: bool, bytes: *u64) Verdict {
    var refusal: model_weights.Refusal = .{};
    const alloc = std.heap.page_allocator;
    const model_dir = o.model_dir.slice();
    var cfg_diag: pack_config.PackConfigDiag = .{};
    var loaded = pack_config.loadPackConfig(alloc, model_dir, o.config_json.slice(), &cfg_diag) catch |err| {
        if (cfg_diag.refusal().len > 0) refusal.setFmt("{s}", .{cfg_diag.refusal()});
        return verdictFromOpenError(err, &refusal);
    };
    defer loaded.deinit(alloc);
    var cfg = loaded.cfg;
    var opt_diag: route_mod.options_schema.OptionsDiagnostic = .{};
    var opts = route_mod.parseOptionsJsonWithDiag(alloc, o.options_json.slice(), &opt_diag) catch |err| {
        if (opt_diag.message().len > 0) refusal.setFmt("{s}", .{opt_diag.message()});
        return verdictFromOpenError(err, &refusal);
    };
    defer opts.deinit(alloc);
    const backend = gpu_device.probeBackendKind(&refusal) catch |err| {
        return verdictFromOpenError(err, &refusal);
    };
    const active = route_mod.resolveRoute(opts.route, cfg.pack_format, backend) catch |err| {
        refusal.setFmt("{s}", .{route_mod.refusalReason(opts.route, cfg.pack_format, backend)});
        return verdictFromOpenError(err, &refusal);
    };
    cfg.gdn_state_f32 = active.settings().gdn_state_f32;
    var prec_diag: [256]u8 = @splat(0);
    _ = routes_mod.decoder_profile.DecoderProfile.resolveAndValidatePrecision(active, cfg, opts, &prec_diag) catch |err| {
        const msg = std.mem.sliceTo(&prec_diag, 0);
        if (msg.len > 0) refusal.setFmt("{s}", .{msg});
        return verdictFromOpenError(err, &refusal);
    };
    const ple_mode = ple_storage.pleModeForRoute(opts.ple_mode, active) catch |err| {
        return verdictFromOpenError(err, &refusal);
    };
    const ctx_win = memory_plan.contextLength(cfg, o.context) catch |err| {
        return verdictFromOpenError(err, &refusal);
    };
    const req_conc: u32 = if (o.max_concurrent > 0) o.max_concurrent else 1;
    const conc: u32 = if (clamp_to_route_max) @min(req_conc, active.maxConcurrent()) else req_conc;

    if (active == .cuda) {
        _ = routes_mod.validateAndSummarizeRoute(active, cfg) catch |err| {
            return verdictFromOpenError(err, &refusal);
        };
        if (conc > routes_mod.cuda.MAX_CONCURRENT_SLOTS) {
            return Verdict.refuse(.unsupported, "qwen4 cuda max_concurrent exceeds 16");
        }
        const params = resolveCudaPlanParams(cfg, loaded.basalt_sections, ctx_win, conc, opts.prefill_chunk, opts.drafter_window, o.memory_budget, &refusal) catch |err| {
            return verdictFromOpenError(err, &refusal);
        };
        const basalt_path = CudaGpu.findBasaltFile(alloc, model_dir) catch |err| {
            return verdictFromOpenError(err, &refusal);
        };
        if (basalt_path) |bp| {
            defer alloc.free(bp);
            const sections = loaded.basalt_sections orelse {
                return Verdict.refuse(.unsupported, "qwen4 cuda route requires valid basalt pack sections");
            };
            const exact_buf = routes_mod.cuda.buildExactGpuSpec(
                cfg,
                sections,
                cfg.num_nextn_predict_layers > 0,
                ctx_win,
                conc,
                params.chunk,
                params.drafter_window,
            );
            var min_p: memory_plan.MemoryPlan = undefined;
            const planned = routes_mod.cuda.planCudaMemoryWithSpec(
                cfg,
                ctx_win,
                conc,
                exact_buf.has_mtp,
                params.chunk,
                params.drafter_window,
                params.facts.shared_memory,
                memory_plan.quickplan.budgetFromOpen(o.memory_budget),
                params.facts.ceiling,
                null,
                exact_buf.spec(),
                &min_p,
            ) catch |err| switch (err) {
                error.BelowMinSlabs => {
                    bytes.* = min_p.loadBytes();
                    return Verdict.ok;
                },
                else => return verdictFromOpenError(err, &refusal),
            };
            bytes.* = planned.plan.loadBytes();
            return Verdict.ok;
        }
        return sizeUnknown();
    }

    // Single-owner RDNA GGUF byte plan (#69): validate config + GGUF weights and compute exact
    // device weight + slot state + scratch + logits bytes matching `RdnaExecutor.init`.
    if (active == .rdna_gguf) {
        _ = routes_mod.validateAndSummarizeRoute(active, cfg) catch |err| {
            var why: [160]u8 = undefined;
            refusal.setFmt("{s}", .{routes_mod.rdna.unsupportedValue(cfg, &why)});
            return verdictFromRdnaError(err, &refusal);
        };
        _ = rdna_exec.validateConcurrency(conc) catch |err| {
            return verdictFromRdnaError(err, &refusal);
        };
        const has_gguf = model_dir.len > 0 and (gguf_weights.probeGgufWeights(alloc, model_dir) catch |err| {
            return verdictFromOpenError(err, &refusal);
        });
        if (has_gguf) {
            const chunk = resolveRdnaPrefillChunk(alloc, model_dir, cfg, loaded.ple_ngram, ctx_win, opts.prefill_chunk, conc, opts.draft_model, o.memory_budget) catch |err| {
                return verdictFromRdnaError(err, &refusal);
            };
            bytes.* = rdna_exec.RdnaExecutor.planLoadBytesWithDrafterWindow(alloc, model_dir, cfg, loaded.ple_ngram, ctx_win, chunk, conc, opts.draft_model, opts.drafter_window) catch |err| {
                const detail = rdna_exec.lastRefusal();
                if (detail.len > 0) refusal.setFmt("{s}", .{detail});
                return verdictFromRdnaError(err, &refusal);
            };
            return Verdict.ok;
        }
        return sizeUnknown();
    }

    // Single-owner `planOpen` for real checkpoints (P11): query the real device profile + NAX
    // capability (B1) so `load_bytes` and `open` never disagree on servability or arena bytes.
    const has_weights = model_dir.len > 0 and (checkpoint_loader.probeSafetensorsWeights(alloc, model_dir) catch |err| {
        return verdictFromOpenError(err, &refusal);
    });
    if (has_weights) {
        var dev_profile: ?turbonax_nax_bf16.affine_matmul.DeviceProfile = null;
        var device_limit: u64 = 0;
        if (gpu_device.openDefaultDevice(&refusal) catch |err| return verdictFromOpenError(err, &refusal)) |dev_val| {
            var dev = dev_val;
            defer dev.deinit();
            dev_profile = .fromDevice(&dev);
            device_limit = gpu_device.memoryLimitBytes(dev);
        }
        // The caller compares the bytes with its budget, so the budget only steers `ple_mode` auto
        // and the prefill chunk here, as in `open`; it does not refuse the plan.
        const auto_limit: ple_storage.MemoryLimit = .of(o.memory_budget, device_limit);
        var plan = metal_exec.MetalExecutor.planOpenWithDrafterWindow(
            alloc,
            model_dir,
            cfg,
            active,
            ple_mode,
            opts.ple_cache_mb,
            ctx_win,
            opts.prefill_chunk,
            opts.effectivePrefillRouter(),
            opts.prompt_reuse,
            conc,
            0,
            auto_limit.bytes,
            if (loaded.ple_ngram) |*nh| nh else null,
            dev_profile,
            true, // openDefaultDevice refuses a GPU without neural accelerators
            opts.draft_model,
            opts.drafter_window,
            &refusal,
        ) catch |err| {
            return verdictFromOpenError(err, &refusal);
        };
        defer plan.deinit();
        bytes.* = plan.memory.loadBytes();
        return Verdict.ok;
    }

    // A folder without weights. Refuse what `open` refuses, for its own reason.
    _ = routes_mod.validateAndSummarizeRoute(active, cfg) catch |err| {
        return verdictFromOpenError(err, &refusal);
    };
    return sizeUnknown();
}

/// `load_bytes` for a folder without weights: only the weights say how large the model is.
fn sizeUnknown() Verdict {
    return Verdict.refuse(.failed, "the model folder has no weights, so its memory size is unknown");
}

fn cContextFor(o: *const Open, out: *u32) callconv(.c) Verdict {
    var refusal: model_weights.Refusal = .{};
    const alloc = std.heap.page_allocator;
    var cfg_diag: pack_config.PackConfigDiag = .{};
    var loaded = pack_config.loadPackConfig(alloc, o.model_dir.slice(), o.config_json.slice(), &cfg_diag) catch |err| {
        if (cfg_diag.refusal().len > 0) refusal.setFmt("{s}", .{cfg_diag.refusal()});
        return verdictFromOpenError(err, &refusal);
    };
    defer loaded.deinit(alloc);
    out.* = memory_plan.contextLength(loaded.cfg, o.context) catch |err| {
        return verdictFromOpenError(err, &refusal);
    };
    return Verdict.ok;
}

/// Exported C ABI (`qs_model_vtable_v3`) does not yet expose an explicit commit entry point
/// for read-only verify (`cVerifyStep`), so keep `max_draft_tokens = 0` on the C ABI until
/// `QsModelVtable` gains commit support (review N2). `engine_entry.zig` queries internal
/// drafter capacity via `internalMaxDraftTokens`.
fn exportedMaxDraftTokens(_: u32) u32 {
    return 0;
}

pub const SlotPositionSnapshot = struct {
    seq_len: u32,
    usable: bool,
    kv_pos: ?u32,
    gdn_buf_idx: ?[128]u1,
};

/// Test-only helper exposing both logical `(seq_len, usable)` and live GPU `kv_pos` / per-layer
/// `gdn_buf_idx` so refusal & rewind-contract tests can assert zero GPU slot mutation.
pub fn slotPositionSnapshotForTest(model: *anyopaque, slot: u32) SlotPositionSnapshot {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu_kv: ?u32 = if (h.gpu) |*g| g.slot_states[slot].kv_pos else null;
    const gpu_gdn: ?[128]u1 = if (h.gpu) |*g| g.slot_states[slot].gdn_buf_idx else null;
    return .{
        .seq_len = h.engine.slots[slot].seq_len,
        .usable = h.engine.slots[slot].usable,
        .kv_pos = gpu_kv,
        .gdn_buf_idx = gpu_gdn,
    };
}

/// Test-only helper that begins a step on `slot` without committing it, simulating a mid-step
/// failure so tests can verify that only `rewind_slot(0)` or `free_slot` is accepted afterwards.
pub fn poisonSlotForTest(model: *anyopaque, slot: u32) engine_mod.SlotError!void {
    const h: *Handle = @ptrCast(@alignCast(model));
    try h.engine.beginStep(slot, null, 0);
}

/// Test-only helper that advances a config-only slot by `delta` tokens through the single-owner
/// `beginStep` + `commitStep` transition so tests can exercise `rewind_slot` on a non-zero slot.
pub fn advanceSlotForTest(model: *anyopaque, slot: u32, delta: u32) engine_mod.SlotError!u32 {
    const h: *Handle = @ptrCast(@alignCast(model));
    try h.engine.beginStep(slot, null, delta);
    return h.engine.commitStep(slot, delta);
}

fn verdictFromSlotError(err: engine_mod.SlotError) Verdict {
    return switch (err) {
        error.NoFreeSlots => Verdict.refuse(.busy, "no free qwen4 slots"),
        error.InvalidSlot => Verdict.refuse(.failed, "invalid qwen4 slot"),
        error.SlotUnusable => Verdict.refuse(.failed, "qwen4 slot unusable after failed step; rewind to 0 or free_slot"),
        error.PositionMismatch => Verdict.refuse(.failed, "qwen4 prefill pos_offset does not match slot position"),
        error.ContextOverflow => Verdict.refuse(.failed, "qwen4 slot context overflow"),
        error.InvalidRewindLength => Verdict.refuse(.failed, "invalid qwen4 rewind length"),
    };
}

fn executorSlotPos(h: *const Handle, slot: u32) ?u32 {
    if (h.gpu) |*g| return if (slot < g.slot_states.len) g.slot_states[slot].kv_pos else null;
    if (h.rdna_gpu) |*r| return if (slot < r.slots.len) r.slots[slot].pos else null;
    if (h.cuda_gpu) |*c| return c.slotPos(slot);
    return null;
}

/// Test-only helper returning the exact sum of GPU arena capacities allocated by `open` (P11).
pub fn allocatedGpuArenaBytesForTest(model: *anyopaque) ?u64 {
    const h: *Handle = @ptrCast(@alignCast(model));
    const g = h.gpu orelse return null;
    return g.allocatedGpuArenaBytes();
}

/// Test-only helper returning total load-time bytes (GPU arenas and `pleHostBytes`),
/// matching `cLoadBytes` byte-for-byte.
pub fn allocatedLoadBytesForTest(model: *anyopaque) ?u64 {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |g| return g.allocatedLoadBytes();
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*cg| return cg.memory.loadBytes();
    }
    return null;
}

pub const MtpChainedScratchStats = metal_exec.MetalExecutor.MtpChainedScratchStats;

/// Test-only helper returning planned vs observed runtime peak of MTP chained scratch (`#139` B3).
pub fn mtpChainedScratchStatsForTest(model: *anyopaque) ?MtpChainedScratchStats {
    const h: *Handle = @ptrCast(@alignCast(model));
    const g = if (h.gpu) |*gpu| gpu else return null;
    return g.mtpChainedScratchStats();
}

pub fn internalMaxDraftTokens(model: *anyopaque) u32 {
    const h: *Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.maxDraftTokens() else if (h.rdna_gpu) |*r| r.maxDraftTokens() else if (h.cuda_gpu) |*c| c.maxDraftTokens() else 0;
}

/// Pure route/backend predicate for fused in-CB GPU Top-K decode (`decodeStepTopK`).
/// Supported on Metal (`hint8`, `oq4e`) when `has_metal_gpu` is bound AND on AMD RDNA
/// (`rdna_gguf`, via `k_qsa_samp_topk`) when `has_rdna_gpu` is bound.
pub fn supportsGpuTopKFor(has_metal_gpu: bool, has_rdna_gpu: bool, active_route: route_mod.ActiveRoute) bool {
    return (has_metal_gpu and active_route != .rdna_gguf and active_route != .cuda) or (has_rdna_gpu and active_route == .rdna_gguf);
}

/// True when the active route supports fused in-CB GPU Top-K decode (`decodeStepTopK`).
pub fn supportsGpuTopK(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return supportsGpuTopKFor(h.gpu != null, h.rdna_gpu != null, h.engine.active_route) or
        (h.cuda_gpu != null and h.engine.active_route == .cuda);
}

/// Pure route/backend predicate for Metal stochastic speculative tree verify Top-K
/// (`verifySpeculativeTreeTopK`). Never enabled for `.rdna_gguf` or `.cuda` even when a GPU is bound.
pub fn supportsGpuTopKTreeFor(has_metal_gpu: bool, has_rdna_gpu: bool, active_route: route_mod.ActiveRoute) bool {
    _ = has_rdna_gpu;
    return has_metal_gpu and active_route != .rdna_gguf and active_route != .cuda;
}

/// True when the active handle owns a live CUDA SM120/SM121 executor (`.cuda` route).
pub fn usesCudaExecutor(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return h.cuda_gpu != null and h.engine.active_route == .cuda;
}

/// True when the active route supports Metal stochastic speculative tree verify Top-K (`verifySpeculativeTreeTopK`).
pub fn supportsGpuTopKTree(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return supportsGpuTopKTreeFor(h.gpu != null, h.rdna_gpu != null, h.engine.active_route);
}

pub fn usesCachedPle(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.usesCachedPle() else false;
}

pub fn pleCacheStats(model: *anyopaque) ple_storage.PleCacheStats {
    const h: *Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.pleCacheStats() else .{};
}

/// The GPU time of the last step, for the round summary.
pub fn lastStepGpuMs(model: *anyopaque) f64 {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return 0;
    return if (gpu.last_receipt) |r| r.gpu_elapsed_ms else 0;
}

/// Returns true iff this opened handle can emit per-token prefill logits (`runPrefillAllLogits` / `prefillAllLogits`).
pub fn supportsPromptLogprobs(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return h.gpu != null or h.rdna_gpu != null or h.cuda_gpu != null;
}

/// Re-exported callback sink type for diagnostic all-rows prefill.
pub const PromptLogitsSink = routes_mod.forward_dataflow.PromptLogitsSink;

/// Borrowed read-only `[vocab_size]bool` model suppression mask built once at load time
/// (`true` = suppressed reserved/placeholder/padding token). Valid until `close`.
pub fn modelSuppressMask(model: *anyopaque) ?[]const bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return h.engine.suppress_mask;
}

fn assembleHandle(
    comptime EngineT: type,
    comptime GpuT: type,
    comptime HandleT: type,
    alloc: std.mem.Allocator,
    eng_in: EngineT,
    gpu_init_ctx: anytype,
    makeHandle: *const fn (std.mem.Allocator, EngineT, ?GpuT) HandleT,
) !*HandleT {
    var eng = eng_in;
    errdefer eng.close();

    var gpu_opt: ?GpuT = try gpu_init_ctx.init(&eng);
    errdefer if (gpu_opt) |*g| g.deinit();

    const handle = try alloc.create(HandleT);
    handle.* = makeHandle(alloc, eng, gpu_opt);
    return handle;
}

fn makeRealHandle(alloc: std.mem.Allocator, eng: engine_mod.Engine, gpu_opt: ?metal_exec.MetalExecutor) Handle {
    return .{
        .allocator = alloc,
        .engine = eng,
        .gpu = gpu_opt,
        .turn = .init(alloc),
    };
}

fn cOpen(o: *const Open, out_info: *QsModelInfo, out_verdict: *Verdict) callconv(.c) ?*anyopaque {
    const handle = openHandleWithAllocator(std.heap.page_allocator, o, false, out_info, out_verdict) catch return null;
    return @ptrCast(handle);
}

/// Served `engine_entry` entry point: resolves the route once through `route.resolveRoute` and
/// clamps concurrency to `ActiveRoute.maxConcurrent()` without any pre-open route guessing.
pub fn openForServe(o: *const Open, out_info: *QsModelInfo, out_verdict: *Verdict) ?*anyopaque {
    const handle = openHandleWithAllocator(std.heap.page_allocator, o, true, out_info, out_verdict) catch return null;
    return @ptrCast(handle);
}

fn openHandleWithAllocator(alloc: std.mem.Allocator, o: *const Open, clamp_to_route_max: bool, out_info: *QsModelInfo, out_verdict: *Verdict) !*Handle {
    var refusal: model_weights.Refusal = .{};
    if (std.mem.trim(u8, o.settings_json.slice(), " \t\r\n").len > 0) {
        out_verdict.* = Verdict.refuse(.unsupported, "qwen4: reserved settings_json must be empty");
        return error.UnsupportedSettings;
    }
    const conc: u32 = if (o.max_concurrent > 0) o.max_concurrent else 1;

    var opt_diag: route_mod.options_schema.OptionsDiagnostic = .{};
    var parsed_opts = route_mod.parseOptionsJsonWithDiag(alloc, o.options_json.slice(), &opt_diag) catch |err| {
        if (opt_diag.message().len > 0) refusal.setFmt("{s}", .{opt_diag.message()});
        var msg_buf: [256]u8 = undefined;
        const msg = if (opt_diag.message().len > 0)
            std.fmt.bufPrint(&msg_buf, "qwen4 options_json error: {s}", .{opt_diag.message()}) catch "qwen4 invalid options_json"
        else
            std.fmt.bufPrint(&msg_buf, "qwen4 options_json error: {s}", .{@errorName(err)}) catch "qwen4 invalid options_json";
        const log_msg = LogMsg.from(2, msg);
        o.host.log(o.host.ctx, &log_msg);
        out_verdict.* = verdictFromOpenError(err, &refusal);
        return err;
    };
    parsed_opts.deinit(alloc);

    const backend = gpu_device.probeBackendKind(&refusal) catch |err| {
        out_verdict.* = verdictFromOpenError(err, &refusal);
        return err;
    };
    var cfg_diag: pack_config.PackConfigDiag = .{};
    const eng = engine_mod.Engine.openFromDirWithDiag(alloc, .{
        .model_dir = o.model_dir.slice(),
        .host_config_json = o.config_json.slice(),
        .options_json = o.options_json.slice(),
        .context_window = o.context,
        .max_concurrent = conc,
        .backend = backend,
        .clamp_to_route_max_concurrent = clamp_to_route_max,
    }, &cfg_diag) catch |err| {
        if (cfg_diag.refusal().len > 0) refusal.setFmt("{s}", .{cfg_diag.refusal()});
        var msg_buf: [512]u8 = undefined;
        const msg = if (cfg_diag.refusal().len > 0)
            std.fmt.bufPrint(&msg_buf, "qwen4 openFromDir failed: {s}", .{cfg_diag.refusal()}) catch "qwen4 openFromDir failed"
        else
            std.fmt.bufPrint(&msg_buf, "qwen4 openFromDir failed: {s}", .{@errorName(err)}) catch "qwen4 openFromDir failed";
        const log_msg = LogMsg.from(2, msg);
        o.host.log(o.host.ctx, &log_msg);
        out_verdict.* = verdictFromOpenError(err, &refusal);
        return err;
    };
    if (cfg_diag.ignoredLine().len > 0) {
        const log_msg = LogMsg.from(1, cfg_diag.ignoredLine());
        o.host.log(o.host.ctx, &log_msg);
    }
    for (0..@min(cfg_diag.warn_count, cfg_diag.warn_bufs.len)) |wi| {
        const w = cfg_diag.warningAt(wi);
        if (w.len > 0) {
            const log_msg = LogMsg.from(1, w);
            o.host.log(o.host.ctx, &log_msg);
        }
    }

    const GpuInitCtx = struct {
        alloc: std.mem.Allocator,
        o: *const Open,
        out_verdict: *Verdict,
        refusal: *model_weights.Refusal,

        fn init(self: @This(), e: *engine_mod.Engine) !?metal_exec.MetalExecutor {
            if (e.active_route == .rdna_gguf or e.active_route == .cuda) return null;
            const has_weights = checkpoint_loader.probeSafetensorsWeights(self.alloc, self.o.model_dir.slice()) catch |err| {
                self.out_verdict.* = verdictFromOpenError(err, self.refusal);
                return err;
            };
            if (!has_weights) {
                if (gpu_device.isHostTestWithoutGpu()) return null;
                self.out_verdict.* = verdictFromOpenError(error.ModelHasNoWeights, self.refusal);
                return error.ModelHasNoWeights;
            }
            const ple_mut = if (e.ple_ngram) |*p| p else null;
            const gpu = metal_exec.MetalExecutor.initWithDrafterWindow(
                self.alloc,
                self.o.model_dir.slice(),
                e.cfg,
                e.active_route,
                e.ple_mode,
                e.ple_cache_mb,
                e.context_window,
                e.prefill_chunk_requested,
                e.prefill_router,
                e.prompt_reuse,
                @intCast(e.slots.len),
                self.o.memory_budget,
                ple_mut,
                e.suppress_mask,
                e.draft_model,
                e.drafter_window,
                self.refusal,
            ) catch |err| switch (err) {
                error.HostTestWithoutGpu => return null,
                else => {
                    const v = verdictFromOpenError(err, self.refusal);
                    const why = v.whySlice();
                    var msg_buf: [512]u8 = undefined;
                    const msg = std.fmt.bufPrint(&msg_buf, "qwen4 MetalExecutor.init failed (ctx={d}): {s}", .{ e.context_window, why }) catch "qwen4 MetalExecutor.init failed";
                    const log_msg = LogMsg.from(2, msg);
                    self.o.host.log(self.o.host.ctx, &log_msg);
                    switch (err) {
                        error.VerifyUnsupported, error.MetalNaxUnavailable, error.UnsupportedMacos => {},
                        else => std.log.err("{s}", .{msg}),
                    }
                    self.out_verdict.* = v;
                    return err;
                },
            };
            e.prefill_chunk = gpu.prefill_chunk;
            return gpu;
        }
    };

    const handle = assembleHandle(
        engine_mod.Engine,
        metal_exec.MetalExecutor,
        Handle,
        alloc,
        eng,
        GpuInitCtx{ .alloc = alloc, .o = o, .out_verdict = out_verdict, .refusal = &refusal },
        makeRealHandle,
    ) catch |err| {
        if (err == error.OutOfMemory) {
            out_verdict.* = Verdict.refuse(.failed, "out of memory");
        }
        return err;
    };
    errdefer {
        if (handle.cuda_gpu) |*c| c.deinit();
        if (handle.rdna_gpu) |*r| r.deinit();
        if (handle.gpu) |*g| g.deinit();
        handle.engine.close();
        alloc.destroy(handle);
    }
    if (handle.gpu) |*g| if (model_weights.missingMtpLine(&g.weights, handle.engine.cfg)) |line| {
        const log_msg = LogMsg.from(1, line);
        o.host.log(o.host.ctx, &log_msg);
    };

    const has_gguf = handle.engine.active_route == .rdna_gguf and
        (gguf_weights.probeGgufWeights(alloc, o.model_dir.slice()) catch |err| {
            out_verdict.* = verdictFromOpenError(err, &refusal);
            return err;
        });
    if (has_gguf) {
        const rdna_chunk = resolveRdnaPrefillChunk(
            alloc,
            o.model_dir.slice(),
            handle.engine.cfg,
            handle.engine.ple_ngram,
            handle.engine.context_window,
            handle.engine.prefill_chunk_requested,
            @intCast(handle.engine.slots.len),
            handle.engine.draft_model,
            o.memory_budget,
        ) catch |err| {
            const rdna_refusal: model_weights.Refusal = .{};
            out_verdict.* = verdictFromRdnaError(err, &rdna_refusal);
            return err;
        };
        handle.engine.prefill_chunk = rdna_chunk;
        handle.rdna_gpu = rdna_exec.RdnaExecutor.initWithDrafterWindow(
            alloc,
            o.model_dir.slice(),
            handle.engine.cfg,
            handle.engine.ple_ngram,
            handle.engine.active_route,
            handle.engine.context_window,
            rdna_chunk,
            @intCast(handle.engine.slots.len),
            o.memory_budget,
            handle.engine.draft_model,
            handle.engine.drafter_window,
            handle.engine.suppress_mask,
        ) catch |err| switch (err) {
            error.RdnaHsaUnavailable => null,
            else => {
                var msg_buf: [320]u8 = undefined;
                const detail = rdna_exec.lastRefusal();
                const msg = if (detail.len > 0)
                    std.fmt.bufPrint(&msg_buf, "qwen4 RdnaExecutor.init failed: {s}", .{detail}) catch detail
                else
                    std.fmt.bufPrint(&msg_buf, "qwen4 RdnaExecutor.init failed (ctx={d} chunk={d}): {s}", .{ handle.engine.context_window, handle.engine.prefill_chunk, @errorName(err) }) catch "qwen4 RdnaExecutor.init failed";
                const log_msg = LogMsg.from(2, msg);
                o.host.log(o.host.ctx, &log_msg);
                std.log.err("{s}", .{msg});
                var rdna_refusal: model_weights.Refusal = .{};
                if (detail.len > 0) rdna_refusal.setFmt("{s}", .{detail});
                out_verdict.* = if (detail.len > 0 and err != error.MemoryBudgetExceeded and err != error.InvalidDrafterWindowValue)
                    Verdict.named(.failed, detail)
                else
                    verdictFromRdnaError(err, &rdna_refusal);
                return err;
            },
        };
    }
    // `staging` is host memory and not part of `load_bytes`.
    if (handle.memoryPlan()) |plan| std.debug.print("qwen4[memory]: load_bytes={d} {f}\n", .{ plan.loadBytes(), plan.* });

    if (handle.engine.active_route == .cuda) {
        if (handle.engine.slots.len > routes_mod.cuda.MAX_CONCURRENT_SLOTS) {
            out_verdict.* = Verdict.refuse(.unsupported, "qwen4 cuda max_concurrent exceeds 16");
            return error.InvalidConcurrency;
        }
        const eff_win = routes_mod.cuda.resolveDrafterWindow(handle.engine.drafter_window, handle.engine.context_window) catch |err| {
            if (err == error.InvalidDrafterWindowValue) {
                var win_buf: [160]u8 = undefined;
                const min_w: u32 = @min(routes_mod.cuda.MTP_MIN_DRAFTER_WINDOW, @max(handle.engine.context_window, 1));
                refusal.setFmt("{s}", .{route_mod.formatDrafterWindowTooSmall(&win_buf, handle.engine.drafter_window orelse 0, min_w)});
            }
            out_verdict.* = verdictFromOpenError(err, &refusal);
            return err;
        };
        const cuda_facts = resolveCudaDevicePlanFacts(&refusal) catch |err| {
            out_verdict.* = verdictFromOpenError(err, &refusal);
            return err;
        };
        const chosen_chunk = routes_mod.cuda.chooseAutoPrefillChunkWithDevice(
            handle.engine.cfg,
            handle.engine.basalt_sections,
            handle.engine.context_window,
            handle.engine.prefill_chunk_requested,
            @intCast(handle.engine.slots.len),
            handle.engine.cfg.num_nextn_predict_layers > 0,
            eff_win,
            cuda_facts.shared_memory,
            memory_plan.quickplan.budgetFromOpen(o.memory_budget),
            cuda_facts.ceiling,
        ) catch |err| {
            out_verdict.* = verdictFromOpenError(err, &refusal);
            return err;
        };
        handle.engine.prefill_chunk = chosen_chunk;
        const basalt_opt = CudaGpu.findBasaltFile(alloc, o.model_dir.slice()) catch |err| {
            refusal.setFmt("qwen4: failed to inspect .basalt pack in model_dir: {s}", .{@errorName(err)});
            out_verdict.* = verdictFromOpenError(err, &refusal);
            return err;
        };
        if (basalt_opt == null and !gpu_device.isHostTestWithoutGpu()) {
            const msg = "qwen4: no .basalt weight file found in model_dir for route=cuda";
            const log_msg = LogMsg.from(2, msg);
            o.host.log(o.host.ctx, &log_msg);
            out_verdict.* = Verdict.refuse(.failed, msg);
            return error.WeightsUnreadable;
        }
        if (basalt_opt) |bp| {
            defer alloc.free(bp);
            if (!gpu_device.isHostTestWithoutGpu()) {
                if (comptime !has_cuda_runtime) {
                    const msg = "qwen4 cuda requires a quicksilver build with CUDA graph runtime";
                    const log_msg = LogMsg.from(2, msg);
                    o.host.log(o.host.ctx, &log_msg);
                    out_verdict.* = Verdict.refuse(.unsupported, msg);
                    return error.UnsupportedBackend;
                }
                const cubin_opt = CudaGpu.resolveCubinDir(alloc, o.model_dir.slice(), cuda_facts.archTag()) catch |err| {
                    out_verdict.* = verdictFromOpenError(err, &refusal);
                    return err;
                };
                const cd = cubin_opt orelse {
                    const msg = "qwen4 cuda cubin directory not found (set QWEN4_CUDA_CUBIN_DIR or place cubin/ with cubin.manifest in model_dir)";
                    const log_msg = LogMsg.from(2, msg);
                    o.host.log(o.host.ctx, &log_msg);
                    out_verdict.* = Verdict.refuse(.failed, msg);
                    return error.WeightsUnreadable;
                };
                defer alloc.free(cd);
                handle.cuda_gpu = CudaGpu.init(
                    alloc,
                    bp,
                    cd,
                    handle.engine.cfg,
                    handle.engine.context_window,
                    chosen_chunk,
                    eff_win,
                    @intCast(handle.engine.slots.len),
                    o.memory_budget,
                    &refusal,
                ) catch |err| {
                    var msg_buf: [320]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &msg_buf,
                        "qwen4 CudaExecutor.init failed (ctx={d} chunk={d} win={d} cubin={s}): {s}",
                        .{ handle.engine.context_window, chosen_chunk, eff_win, cd, @errorName(err) },
                    ) catch "qwen4 CudaExecutor.init failed";
                    const log_msg = LogMsg.from(2, msg);
                    o.host.log(o.host.ctx, &log_msg);
                    std.log.err("{s}", .{msg});
                    out_verdict.* = verdictFromOpenError(err, &refusal);
                    return err;
                };
            }
        }
    }

    var router_buf: [96]u8 = undefined;
    const router_tag = route_mod.formatRouterStartup(
        handle.engine.active_route,
        handle.engine.prefill_router_requested,
        &router_buf,
    );
    var startup_buf: [MAX_INFO_STARTUP_BYTES]u8 = @splat(0);
    const max_startup_len: usize = MAX_INFO_STARTUP_BYTES - 1;
    const ple_cache_mb_disp: f64 = if (handle.gpu) |*g|
        @as(f64, @floatFromInt(g.pleCacheBytes())) / (1024.0 * 1024.0)
    else
        0;
    const has_hint_experts = handle.engine.cfg.pack_format == .hint8 and handle.engine.cfg.hint8.expert_format != .unspecified;
    const prefix = std.fmt.bufPrint(
        startup_buf[0..max_startup_len],
        "qwen4 route={s} pack={s}{s}{s} layers={d} ctx={d} chunk={d} conc={d} gpu={s} router={s} drafter=",
        .{
            @tagName(handle.engine.active_route),
            @tagName(handle.engine.cfg.pack_format),
            if (has_hint_experts) " experts=" else "",
            if (has_hint_experts) handle.engine.cfg.hint8.expert_format.jsonName() else "",
            handle.engine.cfg.num_hidden_layers,
            handle.engine.context_window,
            handle.engine.prefill_chunk,
            handle.engine.slots.len,
            if (handle.gpu != null) "metal4-kgdag" else if (handle.rdna_gpu) |*r| r.startupTag() else if (handle.cuda_gpu) |*c| c.startupTag() else "config-only",
            router_tag,
        },
    ) catch "";
    const rem_cap: usize = max_startup_len -| prefix.len;
    const formatTailCapped = struct {
        fn run(dst: []u8, lead: []const u8, val: []const u8, tail_str: []const u8) []const u8 {
            const fixed = lead.len + tail_str.len;
            if (dst.len <= fixed) {
                const n = @min(dst.len, lead.len);
                @memcpy(dst[0..n], lead[0..n]);
                return dst[0..n];
            }
            const budget = dst.len - fixed;
            var pos: usize = 0;
            @memcpy(dst[pos .. pos + lead.len], lead);
            pos += lead.len;
            if (val.len <= budget) {
                @memcpy(dst[pos .. pos + val.len], val);
                pos += val.len;
            } else if (budget > 3) {
                const keep = budget - 3;
                @memcpy(dst[pos .. pos + 3], "...");
                pos += 3;
                @memcpy(dst[pos .. pos + keep], val[val.len - keep ..]);
                pos += keep;
            } else {
                @memcpy(dst[pos .. pos + budget], val[val.len - budget ..]);
                pos += budget;
            }
            @memcpy(dst[pos .. pos + tail_str.len], tail_str);
            pos += tail_str.len;
            return dst[0..pos];
        }
    }.run;
    const formatHeadCapped = struct {
        fn run(dst: []u8, lead: []const u8, val: []const u8, tail_str: []const u8) []const u8 {
            const fixed = lead.len + tail_str.len;
            if (dst.len <= fixed) {
                const n = @min(dst.len, lead.len);
                @memcpy(dst[0..n], lead[0..n]);
                return dst[0..n];
            }
            const budget = dst.len - fixed;
            var pos: usize = 0;
            @memcpy(dst[pos .. pos + lead.len], lead);
            pos += lead.len;
            if (val.len <= budget) {
                @memcpy(dst[pos .. pos + val.len], val);
                pos += val.len;
            } else if (budget > 3) {
                const keep = budget - 3;
                @memcpy(dst[pos .. pos + keep], val[0..keep]);
                pos += keep;
                @memcpy(dst[pos .. pos + 3], "...");
                pos += 3;
            } else {
                @memcpy(dst[pos .. pos + budget], val[0..budget]);
                pos += budget;
            }
            @memcpy(dst[pos .. pos + tail_str.len], tail_str);
            pos += tail_str.len;
            return dst[0..pos];
        }
    }.run;

    const rem_slice = startup_buf[prefix.len .. prefix.len + rem_cap];
    const drafter_desc: []const u8 = blk_dr: {
        if (handle.gpu) |*g| {
            if (g.dflash2 != null) {
                break :blk_dr formatTailCapped(rem_slice, "dflash2 (", g.dflash2_path orelse "", ")");
            }
            const active_name: []const u8 = if (g.activeDrafterKind()) |dk|
                (if (dk == .mtp) "mtp" else "none")
            else
                "none";
            if (g.dflash2_unsupported_reason) |reason| {
                var lead_buf: [32]u8 = undefined;
                const lead = std.fmt.bufPrint(&lead_buf, "{s} (dflash2: ", .{active_name}) catch "none (dflash2: ";
                break :blk_dr formatHeadCapped(rem_slice, lead, reason, ")");
            }
            if (g.dflash2_missing_path) |mp| {
                var lead_buf: [48]u8 = undefined;
                const lead = std.fmt.bufPrint(&lead_buf, "{s} (draft_model not found: ", .{active_name}) catch "none (draft_model not found: ";
                break :blk_dr formatTailCapped(rem_slice, lead, mp, ")");
            }
            const n = @min(rem_slice.len, active_name.len);
            @memcpy(rem_slice[0..n], active_name[0..n]);
            break :blk_dr rem_slice[0..n];
        }
        if (handle.rdna_gpu) |*r| {
            if (r.dflash2 != null) {
                if (try route_mod.resolveDraftModelPath(alloc, o.model_dir.slice(), handle.engine.draft_model)) |dm| {
                    defer alloc.free(dm);
                    break :blk_dr formatTailCapped(rem_slice, "dflash2 (", dm, ")");
                }
                const msg = "dflash2";
                const n = @min(rem_slice.len, msg.len);
                @memcpy(rem_slice[0..n], msg[0..n]);
                break :blk_dr rem_slice[0..n];
            }
            const none_s = "none";
            const n = @min(rem_slice.len, none_s.len);
            @memcpy(rem_slice[0..n], none_s[0..n]);
            break :blk_dr rem_slice[0..n];
        }
        if (handle.cuda_gpu) |*c| {
            const msg = if (c.mtp != null) "mtp" else "none";
            const n = @min(rem_slice.len, msg.len);
            @memcpy(rem_slice[0..n], msg[0..n]);
            break :blk_dr rem_slice[0..n];
        }
        if (try route_mod.resolveDraftModelPath(alloc, o.model_dir.slice(), handle.engine.draft_model)) |dm| {
            defer alloc.free(dm);
            if (pack_fs.ModelPack.open(alloc, dm)) |opened| {
                var draft_pack = opened;
                draft_pack.deinit();
                const msg = "none (draft_model ignored: no Metal NAX)";
                const n = @min(rem_slice.len, msg.len);
                @memcpy(rem_slice[0..n], msg[0..n]);
                break :blk_dr rem_slice[0..n];
            } else |err| switch (err) {
                error.NotFound => break :blk_dr formatTailCapped(rem_slice, "none (draft_model not found: ", dm, ")"),
                else => break :blk_dr formatTailCapped(rem_slice, "none (draft_model unreadable: ", dm, ")"),
            }
        }
        const none_s = "none";
        const n = @min(rem_slice.len, none_s.len);
        @memcpy(rem_slice[0..n], none_s[0..n]);
        break :blk_dr rem_slice[0..n];
    };
    var startup_len: usize = prefix.len + drafter_desc.len;
    if (startup_len < max_startup_len) {
        const ple_tail = std.fmt.bufPrint(
            startup_buf[startup_len..max_startup_len],
            " ple_mode={s} ple_cache_mb={d:.1}",
            .{ handle.pleModeName(), ple_cache_mb_disp },
        ) catch "";
        startup_len += ple_tail.len;
    }
    const startup = startup_buf[0..startup_len];

    out_info.* = .{
        .name = encodeStrTrunc(MAX_INFO_NAME_BYTES, qwen4_name),
        .version = encodeStrTrunc(MAX_INFO_VERSION_BYTES, qwen4_version),
        .startup = encodeStrTrunc(MAX_INFO_STARTUP_BYTES, startup),
        .vocab_size = handle.engine.cfg.vocab_size,
        .context_window = handle.engine.context_window,
        .max_concurrent = if (clamp_to_route_max and handle.engine.active_route == .cuda and !supportsCudaBatchedServe(@ptrCast(handle)))
            1
        else
            @intCast(handle.engine.slots.len),
        .prefill_chunk_size = handle.engine.prefill_chunk,
        .max_draft_tokens = exportedMaxDraftTokens(if (handle.gpu) |*g| g.maxDraftTokens() else 0),
        .embedding_dims = handle.engine.cfg.hidden_size,
        .has_prefix_cache = if (handle.reusesTurns()) 1 else 0,
        .owns_tokenizer = 0,
        .owns_template = 0,
    };
    comptime std.debug.assert(config_mod.MAX_END_TOKENS <= @min(model_vtable.MAX_MODEL_EOS, MAX_INFO_EOS)); // setEos cuts a longer list
    out_info.setEos(handle.engine.cfg.endTokens());
    handle.publishSnapshots();
    out_verdict.* = Verdict.ok;
    return handle;
}

fn cClose(model: *anyopaque) callconv(.c) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    const alloc = h.allocator;
    if (h.cuda_gpu) |*c| c.deinit();
    if (h.rdna_gpu) |*r| r.deinit();
    if (h.gpu) |*g| g.deinit();
    h.turn.deinit();
    h.engine.close();
    alloc.destroy(h);
}

fn slotFromSeq(seq: u64) ?u32 {
    if (seq > std.math.maxInt(u32)) return null;
    return @intCast(seq);
}

fn cAllocSlot(
    model: *anyopaque,
    req_id: u64,
    prompt_span: Span(u32),
    hint: *const CacheHint,
    out_slot: *u64,
    out_cached: *u32,
) callconv(.c) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const prompt = prompt_span.slice();
    if (h.resumeTurn(req_id, prompt, hint)) |hit| {
        const slot, const cached = hit;
        h.planCapture(slot, cached, prompt, hint);
        h.publishSnapshots();
        out_slot.* = slot;
        out_cached.* = cached;
        return Verdict.ok;
    }
    const slot = h.engine.allocSlotAvoiding(req_id, h.turn.keptSlot()) catch {
        return Verdict.refuse(.busy, "no free qwen4 slots");
    };
    h.turn.evict(slot);
    if (h.rdna_gpu) |*r| {
        r.resetSlot(slot) catch |err| {
            h.engine.freeSlot(slot) catch {};
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
    }
    if (h.cuda_gpu) |*c| {
        c.resetSlot(slot) catch |err| {
            h.engine.freeSlot(slot) catch {};
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
    }
    if (h.gpu) |*g| g.resetSlotState(slot);
    h.planCapture(slot, 0, prompt, hint);
    h.publishSnapshots();
    out_slot.* = slot;
    out_cached.* = 0;
    return Verdict.ok;
}

fn cFreeSlot(model: *anyopaque, seq: u64, keep: u32, _: u64) callconv(.c) void {
    const slot = slotFromSeq(seq) orelse return;
    const h: *Handle = @ptrCast(@alignCast(model));
    if (slot >= h.engine.slots.len or !h.engine.slots[slot].in_use) return;
    if (h.pending_capture) |p| {
        if (p.slot == slot) h.pending_capture = null;
    }
    const may_keep = keep != 0 and h.engine.slots[slot].usable;
    if (h.gpu) |*g| {
        // Steps that are still pending write to the slot, so they end first. What they wrote lies after the
        // copy, so the turn can still be kept.
        g.discardPendingPlainGreedyForSlot(slot);
        g.completeTurn(slot, may_keep);
    }
    // A kept slot is reset too, here and not before the first token of the next request. The engine calls this
    // after the finish event. The reset leaves the KV caches and the pooled keys, and `restoreTurn` brings
    // back the rest.
    _ = h.turn.release(slot, may_keep);
    if (h.cuda_gpu) |*c| c.resetSlot(slot) catch {};
    if (h.rdna_gpu) |*r| r.resetSlot(slot) catch {};
    if (h.gpu) |*g| {
        if (slot < h.engine.slots.len and !h.engine.slots[slot].usable) {
            g.resetSlotStateForce(slot);
        } else {
            g.resetSlotState(slot);
        }
    }
    h.engine.freeSlot(slot) catch {};
    h.publishSnapshots();
}

fn cRewindSlot(model: *anyopaque, seq: u64, new_len: u32) callconv(.c) Verdict {
    const slot = slotFromSeq(seq) orelse return Verdict.refuse(.failed, "invalid qwen4 slot");
    const h: *Handle = @ptrCast(@alignCast(model));
    const action = h.engine.planRewind(slot, new_len) catch |err| switch (err) {
        error.InvalidRewindLength => {
            if (new_len < h.engine.slots[slot].seq_len) {
                return Verdict.refuse(.unsupported, "qwen4 partial rewind unsupported (recurrent state); rewind to 0 and prefill");
            }
            return Verdict.refuse(.failed, "rewind length exceeds slot seq_len");
        },
        else => return verdictFromSlotError(err),
    };
    switch (action) {
        .noop => {
            if (h.gpu) |*g| {
                if (g.pending_plain_len > 0 or (slot < g.slot_states.len and g.slot_states[slot].plain_pipe_discarded)) {
                    h.engine.slots[slot].usable = false;
                    return Verdict.refuse(.failed, "qwen4 slot plain pipeline discarded; rewind to 0 or free_slot");
                }
            }
            if (executorSlotPos(h, slot)) |exec_pos| {
                if (exec_pos != new_len) {
                    h.engine.slots[slot].usable = false;
                    return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
                }
            }
            return Verdict.ok;
        },
        .full_reset => {
            if (h.cuda_gpu) |*c| {
                c.resetSlot(slot) catch |err| {
                    return Verdict.named(.failed, @errorName(err));
                };
            }
            if (h.rdna_gpu) |*r| {
                r.resetSlot(slot) catch |err| {
                    return Verdict.named(.failed, @errorName(err));
                };
            }
            if (h.gpu) |*g| g.resetSlotStateForce(slot);
            // The KV cache of the kept turn is overwritten from here.
            h.turn.evict(slot);
            if (h.pending_capture) |p| {
                if (p.slot == slot) h.pending_capture = null;
            }
            h.engine.finishFullReset(slot) catch |err| return verdictFromSlotError(err);
            h.publishSnapshots();
            return Verdict.ok;
        },
    }
}

fn logitsRowSlice(gpu: *const metal_exec.MetalExecutor, slot: u32, row_idx: usize, vocab: usize) ?[]const f32 {
    const raw = gpu.logitsRowPtr(slot, row_idx) orelse return null;
    const f32_ptr: [*]const f32 = @ptrCast(@alignCast(raw));
    return f32_ptr[0..vocab];
}

/// Lookahead hint passed to `prefillSliceAt` for `.cached` PLE async disk overlap and deferred
/// DFlash2 context taps across chunks. Re-exported from `MetalExecutor.ChunkPleLookahead`.
pub const PrefillLookahead = metal_exec.MetalExecutor.ChunkPleLookahead;

/// Drains any in-flight `.cached` PLE lookahead gather on `model` (safe no-op when inactive or RDNA).
pub fn drainPendingPlePrefetch(model: *anyopaque) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| g.discardPendingChunkPlePrefetch();
}

/// Internal zero-copy prefill helper used by in-library `engine_entry.zig` and tests.
pub fn prefillSlice(
    model: *anyopaque,
    slot: u32,
    tokens: []const u32,
    is_last_chunk: bool,
    out_row: *?[]const f32,
) Verdict {
    return prefillSliceAt(model, slot, tokens, null, is_last_chunk, null, out_row);
}

/// Fast CUDA prefill entry point for `engine_entry.zig`: skips full-vocab D2H logits copy on the
/// final token and samples directly on GPU (greedy when `sampler_opt == null` or greedy, or
/// `sampler_sort` / `sampler_one_block` for `top_k in 1..64` with `counter = prompt_len - 1`).
pub fn prefillSliceAtCudaFast(
    model: *anyopaque,
    slot: u32,
    tokens: []const u32,
    expected_pos: ?u32,
    is_last_chunk: bool,
    sampler_opt: ?CudaSamplerSpec,
    out_next_tok: *u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    out_next_tok.* = 0;
    if (tokens.len == 0) return Verdict.refuse(.failed, "empty prefill token span");
    if (tokens.len > std.math.maxInt(u32)) return Verdict.refuse(.failed, "prefill token span overflow");
    const delta: u32 = @intCast(tokens.len);
    h.engine.checkStep(slot, expected_pos, delta) catch |err| return verdictFromSlotError(err);
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            h.engine.beginStep(slot, expected_pos, delta) catch |err| return verdictFromSlotError(err);
            const pos_offset = h.engine.slots[slot].seq_len;
            if (executorSlotPos(h, slot)) |exec_pos| {
                if (exec_pos != pos_offset) {
                    return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
                }
            }
            var dummy_row: ?[]const f32 = null;
            return prefillCudaInner(h, c, slot, tokens, pos_offset, delta, is_last_chunk, sampler_opt, out_next_tok, &dummy_row);
        }
    }
    return Verdict.refuse(.unsupported, "cuda gpu executor not bound");
}

fn prefillCudaInner(
    h: *Handle,
    c: *CudaGpu,
    slot: u32,
    tokens: []const u32,
    pos_offset: u32,
    delta: u32,
    is_last_chunk: bool,
    sampler_opt: ?CudaSamplerSpec,
    out_next_tok: ?*u32,
    out_row: *?[]const f32,
) Verdict {
    if (comptime !has_cuda_runtime) unreachable;
    if (slot >= c.max_slots) return Verdict.refuse(.failed, "invalid qwen4 cuda slot");
    const sm = &c.slots[slot];
    sm.prompt_accum.ensureUnusedCapacity(c.alloc, tokens.len) catch return Verdict.refuse(.failed, "out of memory");
    for (tokens) |t| sm.prompt_accum.appendAssumeCapacity(@intCast(t));
    if (!is_last_chunk) {
        sm.pos = pos_offset + delta;
    } else {
        sm.dirty = true;
        const full_prompt = sm.prompt_accum.items;
        const use_mtp = (c.mtp != null);
        if (use_mtp) {
            const m = &c.mtp.?;
            if (c.max_slots == 1) {
                m.beginRequest(full_prompt) catch |err| return Verdict.named(.failed, @errorName(err));
            } else {
                m.resetSlot(slot);
            }
            if (full_prompt.len > 1) {
                c.exec.prefillPromptWithMtpSlot(slot, full_prompt, 0, m) catch |err| {
                    std.log.err("qwen4 cuda prefill+mtp failed (slot={d}): {s}", .{ slot, @errorName(err) });
                    h.publishSnapshots();
                    return Verdict.named(.failed, @errorName(err));
                };
            }
        } else if (full_prompt.len > 1) {
            c.exec.prefillTokensSlot(slot, full_prompt[0 .. full_prompt.len - 1], 0) catch |err| {
                std.log.err("qwen4 cuda prefill failed (slot={d}): {s}", .{ slot, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
        }
        const last_pos: i32 = @intCast(full_prompt.len - 1);
        const last_tok = full_prompt[full_prompt.len - 1];
        const want_full_logits = (out_next_tok == null);
        const sp_opt: ?cuda_exec.SamplerParams = if (!want_full_logits and sampler_opt != null)
            toCudaSamplerParams(sampler_opt.?, @intCast(last_pos))
        else
            null;
        const logits_dst: ?[]f32 = if (want_full_logits) c.logits_scratch else null;
        var next_tok: i32 = 0;
        if (slot == 0) {
            next_tok = c.exec.stepTokenEx(last_tok, last_pos, sp_opt, logits_dst) catch |err| {
                std.log.err("qwen4 cuda final prompt token failed (slot=0): {s}", .{@errorName(err)});
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            c.last_commit_t = 1;
            c.last_commit_pos = @intCast(last_pos);
            c.last_commit_accepted = 0;
            // MTP catch-up pairs `R[last_pos]` with its predicted next token (`next_tok`).
            c.last_commit_tokens[0] = next_tok;
            if (use_mtp and c.max_slots > 1) {
                c.mtp.?.saveSlotPendingR(0, c.exec.residualRowAddr(0), &.{next_tok}, @intCast(last_pos), 0) catch |err| {
                    return Verdict.named(.failed, @errorName(err));
                };
            }
            sm.mtp_synced = use_mtp;
        } else {
            var out_arr: [1]i32 = undefined;
            var sp_arr: [1]cuda_exec.SamplerParams = undefined;
            const sp_slice: ?[]const cuda_exec.SamplerParams = if (sp_opt) |sp| blk_sp: {
                sp_arr[0] = sp;
                break :blk_sp sp_arr[0..1];
            } else null;
            c.exec.decodeBatchSlotsEx(&.{slot}, &.{last_tok}, &.{last_pos}, &out_arr, sp_slice, logits_dst) catch |err| {
                std.log.err("qwen4 cuda final prompt token failed (slot={d}): {s}", .{ slot, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            next_tok = out_arr[0];
            if (use_mtp) {
                c.mtp.?.saveSlotPendingR(slot, c.exec.residualRowAddr(0), &.{next_tok}, @intCast(last_pos), 0) catch |err| {
                    return Verdict.named(.failed, @errorName(err));
                };
            }
            sm.mtp_synced = use_mtp;
        }
        sm.pos = @intCast(full_prompt.len);
        if (out_next_tok) |tok_out| {
            tok_out.* = @intCast(@max(next_tok, 0));
        } else {
            out_row.* = c.logits_scratch[0..h.engine.cfg.vocab_size];
        }
    }
    _ = h.engine.commitStep(slot, delta) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Single-owner prefill entry point shared by `cPrefill`, `prefillSlice`, and `engine_entry.zig`.
/// Optional `lookahead` carries the plain next chunk and `rem_after_chunk` for `.cached` PLE
/// async prefetch overlap and deferred DFlash2 taps across chunks.
pub fn prefillSliceAt(
    model: *anyopaque,
    slot: u32,
    tokens: []const u32,
    expected_pos: ?u32,
    is_last_chunk: bool,
    lookahead: ?PrefillLookahead,
    out_row: *?[]const f32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    out_row.* = null;
    if (tokens.len == 0) {
        if (h.gpu) |*g| g.discardPendingChunkPlePrefetch();
        return Verdict.refuse(.failed, "empty prefill token span");
    }
    if (tokens.len > std.math.maxInt(u32)) {
        if (h.gpu) |*g| g.discardPendingChunkPlePrefetch();
        return Verdict.refuse(.failed, "prefill token span overflow");
    }
    const delta: u32 = @intCast(tokens.len);

    // Validate slot ownership, usability, pos_offset, and context bounds BEFORE backend checks
    // or `beginStep` so clean pre-GPU refusals (`.unsupported`, overflow, mismatch) never poison!
    h.engine.checkStep(slot, expected_pos, delta) catch |err| {
        if (h.gpu) |*g| g.discardPendingChunkPlePrefetch();
        return verdictFromSlotError(err);
    };
    if (h.rdna_gpu == null and h.gpu == null and h.cuda_gpu == null) {
        return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    }

    h.engine.beginStep(slot, expected_pos, delta) catch |err| {
        if (h.gpu) |*g| g.discardPendingChunkPlePrefetch();
        return verdictFromSlotError(err);
    };
    const pos_offset = h.engine.slots[slot].seq_len;
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != pos_offset) {
            if (h.gpu) |*g| g.discardPendingChunkPlePrefetch();
            return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
        }
    }

    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            return prefillCudaInner(h, c, slot, tokens, pos_offset, delta, is_last_chunk, null, null, out_row);
        }
    }

    if (h.rdna_gpu) |*r| {
        const logits = r.prefill(slot, tokens, pos_offset, is_last_chunk) catch |err| {
            std.log.err("qwen4 rdna prefill failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        _ = h.engine.commitStep(slot, delta) catch |err| {
            h.publishSnapshots();
            return verdictFromSlotError(err);
        };
        if (is_last_chunk) {
            out_row.* = logits[0..h.engine.cfg.vocab_size];
        }
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = &h.gpu.?;
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.runForwardStepWithLookahead(
        slot,
        tokens,
        .prefill,
        is_last_chunk,
        lookahead,
        ple_ptr,
        &h.engine.telemetry,
    ) catch |err| {
        std.log.err("qwen4 metal prefill failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, delta) catch |err| {
        gpu.discardPendingChunkPlePrefetch();
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    if (is_last_chunk) {
        out_row.* = logitsRowSlice(gpu, slot, 0, h.engine.cfg.vocab_size);
    }
    h.noteCapture(slot);
    h.publishSnapshots();
    return Verdict.ok;
}

/// Frees the copy of the last conversation. Returns its bytes. No request may run.
pub fn trimLastTurn(model: *anyopaque) u64 {
    const h: *Handle = @ptrCast(@alignCast(model));
    const g = if (h.gpu) |*g| g else return 0;
    const freed = g.trimTurnState() + h.turn.trim();
    h.publishSnapshots();
    return freed;
}

pub const CudaStreamingTestStats = struct {
    active: bool = false,
    spilled_slabs: u64 = 0,
    prefill_misses: u64 = 0,
    decode_misses: u64 = 0,
    h2d_ops: u64 = 0,
    exec_unusable: bool = false,
    stream_unusable: bool = false,
};

pub fn cudaStreamingStatsForTest(model: *anyopaque) CudaStreamingTestStats {
    if (comptime !has_cuda_runtime) return .{};
    const h: *Handle = @ptrCast(@alignCast(model));
    const c = if (h.cuda_gpu) |*cg| cg else return .{};
    var out: CudaStreamingTestStats = .{
        .exec_unusable = c.exec.isUnusable(),
    };
    if (c.exec.vram_streamer) |*vs| {
        out.active = true;
        out.spilled_slabs = vs.fit.spilled_slabs;
        out.prefill_misses = vs.prefill_layer_misses;
        out.decode_misses = vs.decode_layer_misses;
        out.h2d_ops = vs.dma_queue.telemetry.h2d_ops;
        out.stream_unusable = vs.unusable;
    }
    return out;
}

pub fn cudaExecutorForTest(model: *anyopaque) *cuda_exec.CudaExecutor {
    const h: *Handle = @ptrCast(@alignCast(model));
    return h.cuda_gpu.?.exec;
}

pub fn cudaFailNextResidencySyncForTest(model: *anyopaque) bool {
    if (comptime !builtin.is_test or !has_cuda_runtime) return false;
    const h: *Handle = @ptrCast(@alignCast(model));
    const c = if (h.cuda_gpu) |*cg| cg else return false;
    if (c.exec.vram_streamer) |*vs| {
        vs.fail_next_residency_sync = true;
        return true;
    }
    return false;
}

/// Test-only helper: returns true iff CUDA MTP drafter is bound and its `exec` pointer equals
/// the live heap-allocated `CudaExecutor` address owned by `CudaGpu` (never a moved stack frame).
pub fn cudaMtpExecPtrMatchesForTest(model: *anyopaque) bool {
    if (comptime !has_cuda_runtime) return false;
    const h: *Handle = @ptrCast(@alignCast(model));
    const c = if (h.cuda_gpu) |*cg| cg else return false;
    const m = if (c.mtp) |*md| md else return false;
    return m.exec == c.exec;
}

pub fn executorForTest(model: *anyopaque) *metal_exec.MetalExecutor {
    const h: *Handle = @ptrCast(@alignCast(model));
    return &h.gpu.?;
}

/// `QsModelVtable.trim`. The worker calls it, and a slot in use may need the copy, so then it frees nothing.
fn cTrimModel(model: *anyopaque, _: u64) callconv(.c) u64 {
    const h: *Handle = @ptrCast(@alignCast(model));
    for (h.engine.slots) |sl| if (sl.in_use) return 0;
    return trimLastTurn(model);
}

pub const PrefillAllLogitsExecFn = *const fn (
    ctx: *anyopaque,
    slot: u32,
    tokens: []const u32,
    row_sink: PromptLogitsSink,
) metal_exec.ExecutorError!void;

fn prefillAllLogitsWithExec(
    h: *Handle,
    slot: u32,
    tokens: []const u32,
    exec_ctx: *anyopaque,
    exec_fn: PrefillAllLogitsExecFn,
    row_sink: PromptLogitsSink,
    log_errors: bool,
) Verdict {
    if (tokens.len == 0) return Verdict.refuse(.failed, "empty prefill token span");
    if (tokens.len > std.math.maxInt(u32)) return Verdict.refuse(.failed, "prefill token span overflow");
    const delta: u32 = @intCast(tokens.len);

    // `beginStep` validates slot ownership, usability, and context bounds BEFORE flipping
    // `usable = false`; any error after this point leaves the slot poisoned until `rewind_slot(0)`
    // or `free_slot` (matching `prefillSliceAt` / `decodeStepSlice`).
    h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const pos_offset = h.engine.slots[slot].seq_len;
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != pos_offset) {
            h.publishSnapshots();
            return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
        }
    }
    exec_fn(exec_ctx, slot, tokens, row_sink) catch |err| {
        if (log_errors) std.log.err("qwen4 metal prefill_all_logits failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, delta) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Test-only entry point exercising `prefillAllLogitsSlice`'s real `beginStep` / poison-on-error /
/// `commitStep` transition on CPU without requiring a Metal device.
pub fn prefillAllLogitsWithExecForTest(
    model: *anyopaque,
    slot: u32,
    tokens: []const u32,
    exec_ctx: *anyopaque,
    exec_fn: PrefillAllLogitsExecFn,
    row_sink: PromptLogitsSink,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    return prefillAllLogitsWithExec(h, slot, tokens, exec_ctx, exec_fn, row_sink, false);
}

/// Internal diagnostic all-rows prefill helper used by in-library `engine_entry.zig` for
/// `--prompt-logits-dump` (`prompt_logprobs`). Streams every token's F32 logits in `tokens`
/// through `row_sink` without extra GPU arena allocation.
pub fn prefillAllLogitsSlice(
    model: *anyopaque,
    slot: u32,
    tokens: []const u32,
    row_sink: PromptLogitsSink,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (tokens.len == 0) return Verdict.refuse(.failed, "empty prefill token span");
    if (tokens.len > std.math.maxInt(u32)) return Verdict.refuse(.failed, "prefill token span overflow");
    const delta: u32 = @intCast(tokens.len);

    // Validate slot ownership, usability, and context bounds BEFORE backend/chunk checks
    // so clean pre-GPU refusals (`.unsupported`, `BatchTooLarge`, overflow) never poison!
    h.engine.checkStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            if (slot >= c.max_slots) return Verdict.refuse(.failed, "invalid qwen4 cuda slot");
            h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
            const pos_offset = h.engine.slots[slot].seq_len;
            if (executorSlotPos(h, slot)) |exec_pos| {
                if (exec_pos != pos_offset) {
                    h.publishSnapshots();
                    return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
                }
            }
            c.slots[slot].dirty = true;
            c.slots[slot].mtp_synced = false;
            c.exec.prefillAllLogitsSlot(slot, tokens, pos_offset, row_sink) catch |err| {
                std.log.err("qwen4 cuda prefill_all_logits failed: {s}", .{@errorName(err)});
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            c.slots[slot].pos = pos_offset + delta;
            _ = h.engine.commitStep(slot, delta) catch |err| {
                h.publishSnapshots();
                return verdictFromSlotError(err);
            };
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    if (h.rdna_gpu) |*r| {
        h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
        const pos_offset = h.engine.slots[slot].seq_len;
        if (executorSlotPos(h, slot)) |exec_pos| {
            if (exec_pos != pos_offset) {
                h.publishSnapshots();
                return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
            }
        }
        r.prefillAllLogits(slot, tokens, pos_offset, row_sink) catch |err| {
            std.log.err("qwen4 rdna prefill_all_logits failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        _ = h.engine.commitStep(slot, delta) catch |err| {
            h.publishSnapshots();
            return verdictFromSlotError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    if (tokens.len > gpu.prefill_chunk) return Verdict.named(.failed, "BatchTooLarge");

    const MetalRunner = struct {
        fn run(ctx: *anyopaque, s: u32, toks: []const u32, sink: PromptLogitsSink) metal_exec.ExecutorError!void {
            const mh: *Handle = @ptrCast(@alignCast(ctx));
            const mg = &mh.gpu.?;
            const ple_ptr = if (mh.engine.ple_ngram) |*p| p else null;
            _ = try mg.runPrefillAllLogits(s, toks, ple_ptr, &mh.engine.telemetry, sink);
        }
    };
    return prefillAllLogitsWithExec(h, slot, tokens, @ptrCast(h), MetalRunner.run, row_sink, true);
}

fn cPrefill(
    model: *anyopaque,
    seq: u64,
    tokens: Span(u32),
    pos_offset: u32,
    is_last_chunk: bool,
    out_logits: ?[*]f32,
    out_logits_cap: usize,
    out_logits_len: *usize,
) callconv(.c) Verdict {
    out_logits_len.* = 0;
    const slot = slotFromSeq(seq) orelse return Verdict.refuse(.failed, "invalid qwen4 slot");
    const h: *Handle = @ptrCast(@alignCast(model));
    const vocab: usize = h.engine.cfg.vocab_size;
    if (is_last_chunk) {
        if (out_logits == null or out_logits_cap < vocab) {
            return Verdict.refuse(.failed, "prefill out_logits buffer too small");
        }
    }
    var row_opt: ?[]const f32 = null;
    const v = prefillSliceAt(model, slot, tokens.slice(), pos_offset, is_last_chunk, null, &row_opt);
    if (!v.isOk()) return v;
    if (is_last_chunk) {
        const row = row_opt orelse return Verdict.refuse(.failed, "prefill produced no logits on last chunk");
        if (row.len > out_logits_cap) return Verdict.refuse(.failed, "prefill out_logits buffer too small");
        @memcpy(out_logits.?[0..row.len], row);
        out_logits_len.* = row.len;
    }
    return Verdict.ok;
}

/// Internal zero-copy decode helper used by in-library `engine_entry.zig`.
pub fn decodeStepSlice(
    model: *anyopaque,
    slot: u32,
    token: u32,
    out_row: *?[]const f32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    out_row.* = null;
    h.engine.checkStep(slot, null, 1) catch |err| return verdictFromSlotError(err);
    if (h.rdna_gpu == null and h.gpu == null and h.cuda_gpu == null) {
        return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    }
    h.engine.beginStep(slot, null, 1) catch |err| return verdictFromSlotError(err);
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != h.engine.slots[slot].seq_len) {
            return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
        }
    }
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            if (slot >= c.max_slots) return Verdict.refuse(.failed, "invalid qwen4 cuda slot");
            const sm = &c.slots[slot];
            sm.dirty = true;
            const cur_pos: i32 = @intCast(sm.pos);
            const tok_i32: i32 = @intCast(token);
            var out_arr: [1]i32 = undefined;
            c.exec.decodeBatchSlotsEx(&.{slot}, &.{tok_i32}, &.{cur_pos}, &out_arr, null, c.logits_scratch) catch |err| {
                std.log.err("qwen4 cuda decode_step failed (slot={d}): {s}", .{ slot, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            const next_tok = out_arr[0];
            sm.pos += 1;
            if (slot == 0) {
                c.last_commit_t = 1;
                c.last_commit_pos = @intCast(cur_pos);
                c.last_commit_accepted = 0;
                c.last_commit_tokens[0] = next_tok;
            }
            _ = h.engine.commitStep(slot, 1) catch |err| {
                h.publishSnapshots();
                return verdictFromSlotError(err);
            };
            out_row.* = c.logits_scratch[0..h.engine.cfg.vocab_size];
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    if (h.rdna_gpu) |*r| {
        const sids = [_]u32{slot};
        const toks = [_]u32{token};
        r.decodeStep(&sids, &toks) catch |err| {
            std.log.err("qwen4 rdna decode_step failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        _ = h.engine.commitStep(slot, 1) catch |err| {
            h.publishSnapshots();
            return verdictFromSlotError(err);
        };
        const row = r.logitsRow(0) orelse return Verdict.refuse(.failed, "rdna logits row out of bounds");
        out_row.* = row[0..h.engine.cfg.vocab_size];
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = &h.gpu.?;
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const one = [_]u32{token};
    _ = gpu.runForwardStep(slot, &one, .decode_batch, true, ple_ptr, &h.engine.telemetry) catch |err| {
        std.log.err("qwen4 metal decode_step failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 1) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    out_row.* = logitsRowSlice(gpu, slot, 0, h.engine.cfg.vocab_size);
    h.publishSnapshots();
    return Verdict.ok;
}

fn cDecodeStep(
    model: *anyopaque,
    seqs: Span(u64),
    tokens: Span(u32),
    out_logits: [*]f32,
    out_logits_cap: usize,
    out_logits_len: *usize,
) callconv(.c) Verdict {
    out_logits_len.* = 0;
    const h: *Handle = @ptrCast(@alignCast(model));
    if (seqs.len == 0 or seqs.len != tokens.len) {
        return Verdict.refuse(.failed, "decode_step seqs/tokens length mismatch");
    }
    const vocab: usize = h.engine.cfg.vocab_size;
    const need = seqs.len * vocab;
    if (out_logits_cap < need) {
        return Verdict.refuse(.failed, "decode_step out_logits buffer too small");
    }
    // Pre-validate every slot in the batch BEFORE executing any slot (checks in_use, usable,
    // no duplicate slots in the same batch, context window, and lockstep executor position).
    for (seqs.slice(), 0..) |sq, idx| {
        const sl = slotFromSeq(sq) orelse return Verdict.refuse(.failed, "invalid qwen4 slot");
        h.engine.checkStep(sl, null, 1) catch |err| return verdictFromSlotError(err);
        for (seqs.slice()[0..idx]) |prev_sq| {
            if (prev_sq == sq) {
                return Verdict.refuse(.failed, "decode_step duplicate slot in batch");
            }
        }
        if (executorSlotPos(h, sl)) |exec_pos| {
            if (exec_pos != h.engine.slots[sl].seq_len) {
                return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
            }
        }
    }
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            if (seqs.len > routes_mod.cuda.MAX_CONCURRENT_SLOTS) {
                return Verdict.refuse(.failed, "cuda decode_step batch exceeds B=16");
            }
            var slot_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = undefined;
            var tok_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            var pos_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            var out_tok_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            for (seqs.slice(), tokens.slice(), 0..) |sq, tok, i| {
                const sl = slotFromSeq(sq).?;
                slot_buf[i] = sl;
                tok_buf[i] = @intCast(tok);
                pos_buf[i] = @intCast(c.slots[sl].pos);
                c.slots[sl].dirty = true;
                h.engine.beginStep(sl, null, 1) catch |err| return verdictFromSlotError(err);
            }
            c.exec.decodeBatchSlots(
                slot_buf[0..seqs.len],
                tok_buf[0..seqs.len],
                pos_buf[0..seqs.len],
                out_tok_buf[0..seqs.len],
                out_logits[0..need],
            ) catch |err| {
                std.log.err("qwen4 cuda cDecodeStep failed (B={d}): {s}", .{ seqs.len, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            for (slot_buf[0..seqs.len]) |sl| {
                c.slots[sl].pos += 1;
                // Non-speculative batch graph does not sync MTP KV/residual state (N1).
                c.slots[sl].mtp_synced = false;
                _ = h.engine.commitStep(sl, 1) catch |err| return verdictFromSlotError(err);
            }
            out_logits_len.* = need;
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    if (h.rdna_gpu) |*r| {
        if (seqs.len > rdna_exec.MAX_DECODE_BATCH) {
            return Verdict.refuse(.failed, "rdna decode_step batch exceeds B=8");
        }
        var slot_buf: [rdna_exec.MAX_DECODE_BATCH]u32 = undefined;
        for (seqs.slice(), 0..) |sq, i| {
            slot_buf[i] = slotFromSeq(sq).?;
            h.engine.beginStep(slot_buf[i], null, 1) catch |err| return verdictFromSlotError(err);
        }
        r.decodeStep(slot_buf[0..seqs.len], tokens.slice()) catch |err| {
            std.log.err("qwen4 rdna decode_step failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        for (slot_buf[0..seqs.len], 0..) |sl, i| {
            _ = h.engine.commitStep(sl, 1) catch |err| return verdictFromSlotError(err);
            const row = r.logitsRow(i) orelse return Verdict.refuse(.failed, "rdna logits row out of bounds");
            @memcpy(out_logits[i * vocab .. (i + 1) * vocab], row[0..vocab]);
        }
        out_logits_len.* = need;
        h.publishSnapshots();
        return Verdict.ok;
    }
    for (seqs.slice(), tokens.slice(), 0..) |sq, tok, i| {
        const sl = slotFromSeq(sq).?;
        var row_opt: ?[]const f32 = null;
        const v = decodeStepSlice(model, sl, tok, &row_opt);
        if (!v.isOk()) return v;
        const row = row_opt orelse return Verdict.refuse(.failed, "missing decode logits");
        @memcpy(out_logits[i * vocab .. (i + 1) * vocab], row);
    }
    out_logits_len.* = need;
    return Verdict.ok;
}

fn cDraftStep(
    model: *anyopaque,
    seq: u64,
    last_token: u32,
    max_draft: u32,
    out_draft_tokens: [*]u32,
    out_draft_probs: ?[*]f32,
    out_n_draft: *u32,
) callconv(.c) Verdict {
    const slot = slotFromSeq(seq) orelse return Verdict.refuse(.failed, "invalid qwen4 slot");
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    if (h.rdna_gpu) |*r| {
        const cap = @min(max_draft, r.maxDraftTokens());
        if (cap == 0) {
            out_n_draft.* = 0;
            return Verdict.ok;
        }
        h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
        const n = r.draftStep(slot, last_token, cap, out_draft_tokens[0..cap]) catch |err| {
            std.log.err("qwen4 rdna draft_step failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
        if (out_draft_probs) |probs| {
            for (0..n) |i| probs[i] = 1.0;
        }
        out_n_draft.* = n;
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else {
        out_n_draft.* = 0;
        return Verdict.ok;
    };
    const cap = @min(max_draft, gpu.maxDraftTokens());
    if (cap == 0) {
        out_n_draft.* = 0;
        return Verdict.ok;
    }
    h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const n = gpu.draftStep(slot, last_token, cap, out_draft_tokens[0..cap]) catch |err| {
        std.log.err("qwen4 metal draft_step failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
    if (out_draft_probs) |probs| {
        for (0..n) |i| probs[i] = 1.0;
    }
    out_n_draft.* = n;
    h.publishSnapshots();
    return Verdict.ok;
}

fn validateVerifyStepArgs(
    draft_len: usize,
    verify_ready: bool,
    internal_max_draft: u32,
    advertised_max_draft: u32,
) ?Verdict {
    if (advertised_max_draft == 0) {
        return Verdict.refuse(.unsupported, "verify_step refused: vtable advertises max_draft_tokens=0 (no C-ABI commit)");
    }
    if (!verify_ready or internal_max_draft == 0) {
        return Verdict.refuse(.unsupported, "verify_step refused: engine has no active verify-ready drafter");
    }
    if (draft_len == 0 or draft_len > spec_decode.MAX_DRAFT_TOKENS) {
        return Verdict.refuse(.unsupported, "verify_step requires 1..7 draft tokens (m in 2..8)");
    }
    return null;
}

pub fn draftLinearStep(
    model: *anyopaque,
    slot: u32,
    last_token: u32,
    max_draft: u32,
    out_draft_tokens: [*]u32,
    out_draft_probs: ?[*]f32,
    out_n_draft: *u32,
) Verdict {
    return cDraftStep(model, slot, last_token, max_draft, out_draft_tokens, out_draft_probs, out_n_draft);
}

fn verdictFromPreGpuError(err: metal_exec.ExecutorError) Verdict {
    if (err == error.VerifyUnsupported) return Verdict.named(.unsupported, @errorName(err));
    return Verdict.named(.failed, @errorName(err));
}

/// Internal zero-copy linear verify helper used by in-library `engine_entry.zig`.
pub fn verifyLinearSlice(
    model: *anyopaque,
    slot: u32,
    root_token: u32,
    draft_tokens: Span(u32),
    out_rows: []?[]const f32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    if (h.rdna_gpu) |*r| {
        const max_d = r.maxDraftTokens();
        if (validateVerifyStepArgs(draft_tokens.len, max_d > 0, max_d, max_d)) |refusal| {
            return refusal;
        }
        const total = 1 + draft_tokens.len;
        if (out_rows.len < total) return Verdict.refuse(.failed, "out_rows buffer too small");
        h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
        r.verifyLinearChain(slot, root_token, draft_tokens.slice()) catch |err| {
            std.log.err("qwen4 rdna verifyLinearSlice failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
        const vocab: usize = h.engine.cfg.vocab_size;
        for (0..total) |i| {
            const row = r.logitsRow(i) orelse return Verdict.refuse(.failed, "rdna verify logits row out of bounds");
            out_rows[i] = row[0..vocab];
        }
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const max_d = @max(gpu.maxDraftTokens(), gpu.maxCopyDraftTokens());
    if (validateVerifyStepArgs(draft_tokens.len, gpu.verify_ready, max_d, max_d)) |refusal| {
        return refusal;
    }
    const total = 1 + draft_tokens.len;
    if (out_rows.len < total) return Verdict.refuse(.failed, "out_rows buffer too small");
    // Pre-GPU verify eligibility check BEFORE `beginStep` so `.unsupported` refusals (e.g. steps
    // crossing the dense/sparse boundary) never poison a healthy slot!
    gpu.validateVerifyLinear(slot, draft_tokens.len) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.verifyLinearChain(slot, root_token, draft_tokens.slice(), ple_ptr, &h.engine.telemetry) catch |err| {
        if (err == error.VerifyUnsupported) {
            h.publishSnapshots();
            return Verdict.named(.unsupported, @errorName(err));
        }
        std.log.err("qwen4 metal verifyLinearSlice failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
    const vocab: usize = h.engine.cfg.vocab_size;
    for (0..total) |i| {
        out_rows[i] = logitsRowSlice(gpu, slot, i, vocab);
    }
    h.publishSnapshots();
    return Verdict.ok;
}

fn rdnaVerifyStepRefusal(draft_len: usize) Verdict {
    return validateVerifyStepArgs(draft_len, false, 0, exportedMaxDraftTokens(0)) orelse
        Verdict.refuse(.unsupported, "verify_step refused: vtable advertises max_draft_tokens=0 (rdna_gguf)");
}

fn cVerifyStep(
    model: *anyopaque,
    seq: u64,
    root_token: u32,
    draft_tokens: Span(u32),
    out_logits: [*]f32,
    out_logits_cap: usize,
    out_logits_len: *usize,
) callconv(.c) Verdict {
    out_logits_len.* = 0;
    const slot = slotFromSeq(seq) orelse return Verdict.refuse(.failed, "invalid qwen4 slot");
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    if (h.rdna_gpu != null) {
        // Exported C ABI advertises max_draft_tokens=0 (V07 / N2); refuse fail-closed with zero slot mutation.
        return rdnaVerifyStepRefusal(draft_tokens.len);
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "verify_step refused: vtable advertises max_draft_tokens=0 (config-only mode)");
    const max_d = gpu.maxDraftTokens();
    if (validateVerifyStepArgs(draft_tokens.len, gpu.verify_ready, max_d, exportedMaxDraftTokens(max_d))) |refusal| {
        return refusal;
    }
    const vocab: usize = h.engine.cfg.vocab_size;
    const total = 1 + draft_tokens.len;
    const need = total * vocab;
    if (out_logits_cap < need) return Verdict.refuse(.failed, "verify_step out_logits buffer too small");
    var rows: [spec_decode.MAX_VERIFY_TOKENS]?[]const f32 = @splat(null);
    const v = verifyLinearSlice(model, slot, root_token, draft_tokens, rows[0..total]);
    if (!v.isOk()) return v;
    for (0..total) |i| {
        const row = rows[i] orelse return Verdict.refuse(.failed, "missing verify logits row");
        @memcpy(out_logits[i * vocab .. (i + 1) * vocab], row);
    }
    out_logits_len.* = need;
    return Verdict.ok;
}

/// True when this executor uses Metal's `quickdraft.RoundSession` + calibrated `RoundLadder`
/// (CUDA `cuda` runs its native `DraftCumAdapt` controller inside `runCudaSpeculativeRound`).
pub fn usesMtpRoundSession(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return h.gpu != null;
}

/// True when this executor supports Metal's fused `commitAndDraftVerifyNextMtpLazy` / `commitAndDraftNextMtp`.
pub fn supportsFusedMtpCommitDraft(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return h.gpu != null;
}

/// Active speculative drafter kind (`.dflash2`, `.mtp`, or `null` when drafting is off).
pub fn activeDrafterKind(model: *anyopaque) ?@import("shared/spec_decode.zig").DrafterKind {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.activeDrafterKind();
    if (h.rdna_gpu) |*r| return r.activeDrafterKind();
    if (h.cuda_gpu) |*c| return if (c.mtp != null) .mtp else null;
    return null;
}

/// Times the MTP rounds once on an idle slot at engine startup.
pub fn calibrateMtpRounds(model: *anyopaque, slot: u32) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return;
    const ple_nh: ?*const @import("shared/ple_hash.zig").NgramHash = if (h.engine.ple_ngram) |*nh| nh else null;
    gpu.calibrateMtpRounds(slot, ple_nh);
}

/// The MTP round times that hold at `kv_pos`; never times anything on the request path.
pub fn mtpRoundLadderAt(model: *anyopaque, kv_pos: u32) ?spec_decode.quickdraft.RoundLadder {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return null;
    return gpu.mtpRoundLadderAt(kv_pos);
}

/// Records the time of a served MTP round at `kv_pos` (`drafts == 0`: a plain step).
pub fn observeMtpRound(model: *anyopaque, kv_pos: u32, drafts: u32, ms: f32) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return;
    gpu.observeMtpRound(kv_pos, drafts, ms);
}

/// Records the time of a served `.copy` round at `kv_pos` (`1..internalMaxCopyDraftTokens()` copied drafts).
pub fn observeMtpCopyRound(model: *anyopaque, kv_pos: u32, drafts: u32, ms: f32) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return;
    gpu.observeMtpCopyRound(kv_pos, drafts, ms);
}

/// Maximum copied drafts supported by verify for `.copy` prompt-lookup rounds (decoupled from MTP depth).
pub fn internalMaxCopyDraftTokens(model: *anyopaque) u32 {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.maxCopyDraftTokens();
    return 0;
}

/// The drafted tokens that a check step at `kv_pos` may hold.
pub fn maxDraftAt(model: *anyopaque, kv_pos: u32) u32 {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return std.math.maxInt(u32);
    return gpu.maxDraftAt(kv_pos);
}

/// Enables/disables per-slot MTP trunk observation (`encodeObserveTrunk`).
pub fn setSlotMtpObserveEnabled(model: *anyopaque, slot: u32, enabled: bool) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return;
    gpu.setSlotMtpObserveEnabled(slot, enabled);
}

/// Returns `quickdraft.DFlash2Config` when DFlash2 is the active drafter on `model`.
pub fn dflash2QuickDraftConfig(model: *anyopaque) ?@import("shared/spec_decode.zig").quickdraft.DFlash2Config {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.dflash2QuickDraftConfig();
    if (h.rdna_gpu) |*r| return r.dflash2QuickDraftConfig();
    return null;
}

/// Returns `true` when DFlash2 branching selector tree drafting is active on `model`.
pub fn usesDFlash2SelectorTree(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return false;
    return gpu.usesDFlash2SelectorTree();
}

/// Gates DFlash2 target-layer tap capture & append work on `slot` (disable for non-speculative
/// requests and leading prefill chunks evicted by subsequent chunks).
pub fn setSlotDFlash2TapEnabled(model: *anyopaque, slot: u32, enabled: bool) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| g.setSlotDFlash2TapEnabled(slot, enabled);
    if (h.rdna_gpu) |*r| r.setSlotDFlash2TapEnabled(slot, enabled);
}

/// How many rows of the end of the prompt of `slot` DFlash2 must see (`0` when DFlash2 is not loaded).
pub fn dflash2KeepRows(model: *anyopaque, slot: u32) u32 {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.dflash2KeepRows(slot);
    if (h.rdna_gpu) |*r| return r.dflash2SlidingWindow();
    return 0;
}

/// Returns DFlash2's sliding window length (`0` when DFlash2 is not loaded).
pub fn dflash2SlidingWindow(model: *anyopaque) u32 {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.dflash2SlidingWindow();
    if (h.rdna_gpu) |*r| return r.dflash2SlidingWindow();
    return 0;
}

/// Standalone Round-0 DFlash2 selector tree draft (1 CB; flushes any deferred prefill append into
/// DFlash2's circular context ring before drafting while leaving target trunk KV/GDN/QSA/PLE state read-only).
pub fn draftSpeculativeTree(
    model: *anyopaque,
    slot: u32,
    root_token: u32,
    max_draft: u32,
    end_tokens: []const i32,
    out_tree: *spec_tree.SpecTree,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const cap = @min(max_draft, gpu.maxDraftTokens());
    if (cap == 0) {
        out_tree.* = spec_tree.SpecTree.fromLinearChain(root_token, &.{}) catch unreachable;
        return Verdict.ok;
    }
    gpu.validateDraftSpeculativeTree(slot) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    out_tree.* = gpu.draftSpeculativeTree(slot, root_token, cap, end_tokens, &h.engine.telemetry) catch |err| {
        std.log.err("qwen4 metal draftSpeculativeTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
    h.publishSnapshots();
    return Verdict.ok;
}

/// Single-CB READ-ONLY branching-tree target verification (`2..MAX_VERIFY_TOKENS` nodes).
pub fn verifySpeculativeTree(
    model: *anyopaque,
    slot: u32,
    tree: *const spec_tree.SpecTree,
    out_verify_argmax: []u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateVerifyTree(slot, tree,out_verify_argmax.len, null, null, null) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.verifySpeculativeTree(slot, tree, out_verify_argmax, ple_ptr, &h.engine.telemetry) catch |err| {
        if (err == error.VerifyUnsupported) {
            h.publishSnapshots();
            return Verdict.named(.unsupported, @errorName(err));
        }
        std.log.err("qwen4 metal verifySpeculativeTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
    h.publishSnapshots();
    return Verdict.ok;
}

/// Single-CB READ-ONLY branching-tree target verification returning full F32 target logits
/// (`out_verify_logits[0..tree.len]`, each `[vocab_size]` F32) for stochastic speculative sampling.
pub fn verifySpeculativeTreeLogits(
    model: *anyopaque,
    slot: u32,
    tree: *const spec_tree.SpecTree,
    out_verify_logits: []?[]const f32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    if (out_verify_logits.len < tree.len) return Verdict.refuse(.failed, "out_verify_logits buffer too small");
    gpu.validateVerifyTree(slot, tree,null, out_verify_logits.len, null, null) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.verifySpeculativeTreeLogits(slot, tree, out_verify_logits[0..tree.len], ple_ptr, &h.engine.telemetry) catch |err| {
        if (err == error.VerifyUnsupported) {
            h.publishSnapshots();
            return Verdict.named(.unsupported, @errorName(err));
        }
        std.log.err("qwen4 metal verifySpeculativeTreeLogits failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
    h.publishSnapshots();
    for (0..tree.len) |vi| {
        if (out_verify_logits[vi] == null) return Verdict.refuse(.failed, "missing verify tree logits row");
    }
    return Verdict.ok;
}

/// Single-CB READ-ONLY branching-tree target verification with fused in-CB GPU Top-K (`k_req in 1..64`)
/// + non-finite check, returning exact sorted `(out_vals, out_ids)` of length `tree.len * k_req`.
pub fn verifySpeculativeTreeTopK(
    model: *anyopaque,
    slot: u32,
    tree: *const spec_tree.SpecTree,
    k_req: u32,
    out_vals: []f32,
    out_ids: []i32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const need = @as(usize, tree.len) * @as(usize, k_req);
    if (out_vals.len < need or out_ids.len < need) return Verdict.refuse(.failed, "out_verify_topk buffer too small");
    gpu.validateVerifyTree(slot, tree,null, null, k_req, @min(out_vals.len, out_ids.len)) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.verifySpeculativeTreeTopK(slot, tree, k_req, out_vals[0..need], out_ids[0..need], ple_ptr, &h.engine.telemetry) catch |err| {
        if (err == error.VerifyUnsupported) {
            h.publishSnapshots();
            return Verdict.named(.unsupported, @errorName(err));
        }
        std.log.err("qwen4 metal verifySpeculativeTreeTopK failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
    h.publishSnapshots();
    return Verdict.ok;
}

/// Single-CB 1-token `.decode_batch` step with fused in-CB GPU Top-K (`k_req in 1..64`) + non-finite check.
pub fn decodeStepTopK(
    model: *anyopaque,
    slot: u32,
    token: u32,
    k_req: u32,
    out_vals: []f32,
    out_ids: []i32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 1) catch |err| return verdictFromSlotError(err);
    if (h.rdna_gpu == null and h.gpu == null and h.cuda_gpu == null) {
        return Verdict.refuse(.unsupported, "gpu executor not bound in config-only mode");
    }
    if (k_req == 0 or k_req > @import("qwen4_model").dispatch.MAX_GPU_TOPK or out_vals.len < k_req or out_ids.len < k_req) {
        return Verdict.refuse(.failed, "decodeStepTopK buffer too small");
    }
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            if (k_req != 1) {
                return Verdict.refuse(.unsupported, "qwen4 cuda decodeStepTopK supports greedy Top-K=1 (use decodeStepCudaSampled for stochastic)");
            }
            if (slot >= c.max_slots) return Verdict.refuse(.failed, "invalid qwen4 cuda slot");
            h.engine.beginStep(slot, null, 1) catch |err| return verdictFromSlotError(err);
            const sm = &c.slots[slot];
            sm.dirty = true;
            const cur_pos: i32 = @intCast(sm.pos);
            const tok_i32: i32 = @intCast(token);
            var out_arr: [1]i32 = undefined;
            c.exec.decodeBatchSlots(&.{slot}, &.{tok_i32}, &.{cur_pos}, &out_arr, null) catch |err| {
                std.log.err("qwen4 cuda decodeStepTopK failed (slot={d}): {s}", .{ slot, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            const next_tok = out_arr[0];
            const top_val = c.exec.readHeadLogit(0, next_tok) catch |err| {
                std.log.err("qwen4 cuda decodeStepTopK logit readback failed (slot={d}): {s}", .{ slot, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            sm.pos += 1;
            if (slot == 0) {
                c.last_commit_t = 1;
                c.last_commit_pos = @intCast(cur_pos);
                c.last_commit_accepted = 0;
                c.last_commit_tokens[0] = next_tok;
            }
            out_ids[0] = next_tok;
            out_vals[0] = top_val;
            _ = h.engine.commitStep(slot, 1) catch |err| {
                h.publishSnapshots();
                return verdictFromSlotError(err);
            };
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    h.engine.beginStep(slot, null, 1) catch |err| return verdictFromSlotError(err);
    if (h.rdna_gpu) |*r| {
        if (executorSlotPos(h, slot)) |exec_pos| {
            if (exec_pos != h.engine.slots[slot].seq_len) {
                return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
            }
        }
        r.decodeStepTopK(slot, token, k_req, out_vals[0..k_req], out_ids[0..k_req]) catch |err| {
            std.log.err("qwen4 rdna decodeStepTopK failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        _ = h.engine.commitStep(slot, 1) catch |err| {
            h.publishSnapshots();
            return verdictFromSlotError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = &h.gpu.?;
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.runDecodeStepTopK(slot, token, k_req, out_vals[0..k_req], out_ids[0..k_req], ple_ptr, &h.engine.telemetry) catch |err| {
        std.log.err("qwen4 metal decodeStepTopK failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 1) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// True when `slot` on `model` is eligible for 1-token-ahead plain greedy decode pipelining (`qwen4#3`).
pub fn supportsPlainGreedyPipeline(model: *anyopaque, slot: u32, host_has_model_mask: bool) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.canPipelinePlainGreedy(slot, host_has_model_mask);
    return false;
}

/// Submits the first plain-greedy decode step asynchronously without waiting for GPU completion.
pub fn submitPlainGreedyFirst(
    model: *anyopaque,
    slot: u32,
    token: u32,
    host_has_model_mask: bool,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 1) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound");
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != h.engine.slots[slot].seq_len) {
            return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
        }
    }
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    gpu.submitPlainGreedyFirst(slot, token, host_has_model_mask, ple_ptr, &h.engine.telemetry) catch |err| {
        std.log.err("qwen4 metal submitPlainGreedyFirst failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    return Verdict.ok;
}

/// Submits token `t + 1` asynchronously into the same Metal FIFO queue while step `t` runs on GPU.
pub fn submitPlainGreedyNext(
    model: *anyopaque,
    slot: u32,
    host_has_model_mask: bool,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 2) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound");
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    gpu.submitPlainGreedyNext(slot, host_has_model_mask, ple_ptr, &h.engine.telemetry) catch |err| {
        std.log.err("qwen4 metal submitPlainGreedyNext failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    return Verdict.ok;
}

/// Awaits the oldest in-flight plain-greedy step, advances slot/engine cursors ONLY on finite
/// success (leaving `usable = false` on failure/non-finite), and writes the greedy token ID.
pub fn finishPlainGreedyStep(
    model: *anyopaque,
    slot: u32,
    out_token: *u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.beginStep(slot, null, 1) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound");
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const tok = gpu.finishPlainGreedyStep(slot, ple_ptr, &h.engine.telemetry) catch |err| {
        std.log.err("qwen4 metal finishPlainGreedyStep failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 1) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    out_token.* = tok;
    h.publishSnapshots();
    return Verdict.ok;
}

/// Drains and discards any in-flight plain-greedy steps on `slot` (mandatory before request exit).
pub fn discardPlainGreedyPending(model: *anyopaque, slot: u32) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| g.discardPendingPlainGreedyForSlot(slot);
}

/// True when `model` is a multi-slot (`max_concurrent > 1`) live CUDA SM120/SM121 executor
/// capable of running `decodeStepBatchTop1Cuda` / `decodeStepBatchSampledCuda` (`B = 1..16`).
pub fn supportsCudaBatchedServe(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return h.cuda_gpu != null and h.engine.active_route == .cuda and h.engine.slots.len > 1;
}

/// Fast single-slot CUDA GPU-sampled decode step (`top_k in 1..64` or greedy; zero D2H logits copy).
pub fn decodeStepCudaSampled(
    model: *anyopaque,
    slot: u32,
    token: u32,
    sampler: CudaSamplerSpec,
    out_next_tok: *u32,
) Verdict {
    var out_arr: [1]u32 = undefined;
    const v = decodeStepBatchSampledCuda(model, &.{slot}, &.{token}, &.{sampler}, &out_arr);
    if (v.isOk()) out_next_tok.* = out_arr[0];
    return v;
}

/// Fast batched GPU-sampled decode (`B = 1..16`) for live CUDA continuous batching.
/// Each active row uses its own `CudaSamplerSpec` (`temperature`, `top_p`, `top_k`, `min_p`, `seed`)
/// and exact `counter = slot.pos`, with zero `[B, 248320]` D2H logits copy and zero graph recapture.
pub fn decodeStepBatchSampledCuda(
    model: *anyopaque,
    slots: []const u32,
    tokens: []const u32,
    samplers: []const CudaSamplerSpec,
    out_next_tokens: []u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (slots.len == 0 or slots.len != tokens.len or slots.len != samplers.len or out_next_tokens.len < slots.len) {
        return Verdict.refuse(.failed, "decodeStepBatchSampledCuda length mismatch");
    }
    if (slots.len > routes_mod.cuda.MAX_CONCURRENT_SLOTS) {
        return Verdict.refuse(.failed, "decodeStepBatchSampledCuda batch exceeds B=16");
    }
    for (slots, 0..) |sl, idx| {
        h.engine.checkStep(sl, null, 1) catch |err| return verdictFromSlotError(err);
        for (slots[0..idx]) |prev_sl| {
            if (prev_sl == sl) return Verdict.refuse(.failed, "decodeStepBatchSampledCuda duplicate slot");
        }
        if (executorSlotPos(h, sl)) |exec_pos| {
            if (exec_pos != h.engine.slots[sl].seq_len) {
                return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
            }
        }
    }
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            var tok_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            var pos_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            var out_tok_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            var sp_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]cuda_exec.SamplerParams = undefined;
            for (slots, tokens, samplers, 0..) |sl, tok, sp, i| {
                const pos_u32 = c.slots[sl].pos;
                tok_buf[i] = @intCast(tok);
                pos_buf[i] = @intCast(pos_u32);
                sp_buf[i] = toCudaSamplerParams(sp, pos_u32);
                c.slots[sl].dirty = true;
                h.engine.beginStep(sl, null, 1) catch |err| return verdictFromSlotError(err);
            }
            c.exec.decodeBatchSlotsEx(
                slots,
                tok_buf[0..slots.len],
                pos_buf[0..slots.len],
                out_tok_buf[0..slots.len],
                sp_buf[0..slots.len],
                null,
            ) catch |err| {
                std.log.err("qwen4 cuda decodeStepBatchSampledCuda failed (B={d}): {s}", .{ slots.len, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            for (slots, 0..) |sl, i| {
                c.slots[sl].pos += 1;
                c.slots[sl].mtp_synced = false;
                out_next_tokens[i] = @intCast(out_tok_buf[i]);
                _ = h.engine.commitStep(sl, 1) catch |err| return verdictFromSlotError(err);
            }
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    return Verdict.refuse(.unsupported, "cuda gpu executor not bound");
}

/// True when `slot` on a CUDA executor is synced with its MTP KV ring (works for slot 0 solo
/// AND all slots `0..max_slots-1` in batched MTP concurrency).
pub fn canRunCudaSpeculativeSlot(model: *anyopaque, slot: u32) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            if (c.mtp == null or slot >= c.max_slots or !c.slots[slot].mtp_synced) return false;
            if (slot == 0 and c.max_slots == 1) return c.last_commit_t > 0;
            return c.mtp.?.slot_pend_t[slot] > 0 or (slot == 0 and c.last_commit_t > 0);
        }
    }
    return false;
}

/// True when the bound CUDA executor supports batched multi-slot MTP (`S = 1..16` with segmented GDN kernels).
pub fn canRunCudaBatchedSpeculative(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            return c.mtp != null and c.max_slots > 1 and c.exec.hasBatchedVerifyKernels();
        }
    }
    return false;
}

/// Fast greedy batched decode (`B = 1..16`) for live CUDA continuous batching in `engine_entry.zig`.
/// Uses the screened `i8p_screen` + `i8p_rows` + `sampler_greedy_cluster` CUDA Graph path with
/// zero `[B, 248320]` D2H logits copy.
pub fn decodeStepBatchTop1Cuda(
    model: *anyopaque,
    slots: []const u32,
    tokens: []const u32,
    out_next_tokens: []u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (slots.len == 0 or slots.len != tokens.len or out_next_tokens.len < slots.len) {
        return Verdict.refuse(.failed, "decodeStepBatchTop1Cuda length mismatch");
    }
    if (slots.len > routes_mod.cuda.MAX_CONCURRENT_SLOTS) {
        return Verdict.refuse(.failed, "decodeStepBatchTop1Cuda batch exceeds B=16");
    }
    for (slots, 0..) |sl, idx| {
        h.engine.checkStep(sl, null, 1) catch |err| return verdictFromSlotError(err);
        for (slots[0..idx]) |prev_sl| {
            if (prev_sl == sl) return Verdict.refuse(.failed, "decodeStepBatchTop1Cuda duplicate slot");
        }
        if (executorSlotPos(h, sl)) |exec_pos| {
            if (exec_pos != h.engine.slots[sl].seq_len) {
                return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
            }
        }
    }
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            var tok_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            var pos_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            var out_tok_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            for (slots, tokens, 0..) |sl, tok, i| {
                tok_buf[i] = @intCast(tok);
                pos_buf[i] = @intCast(c.slots[sl].pos);
                c.slots[sl].dirty = true;
                h.engine.beginStep(sl, null, 1) catch |err| return verdictFromSlotError(err);
            }
            c.exec.decodeBatchSlots(
                slots,
                tok_buf[0..slots.len],
                pos_buf[0..slots.len],
                out_tok_buf[0..slots.len],
                null,
            ) catch |err| {
                std.log.err("qwen4 cuda decodeStepBatchTop1Cuda failed (B={d}): {s}", .{ slots.len, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            for (slots, 0..) |sl, i| {
                c.slots[sl].pos += 1;
                c.slots[sl].mtp_synced = false;
                out_next_tokens[i] = @intCast(out_tok_buf[i]);
                _ = h.engine.commitStep(sl, 1) catch |err| return verdictFromSlotError(err);
            }
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    return Verdict.refuse(.unsupported, "cuda gpu executor not bound");
}

/// CUDA MTP speculative round supporting BOTH greedy (`sampler_opt == null` or greedy) AND
/// exact lossless GPU stochastic sampling (`sampler_sort` / `sampler_one_block` with
/// `Philox(seed, pos0 + t)` so draft `d_t` is accepted iff `verify_out[t] == d_t`).
pub fn runCudaSpeculativeRound(
    model: *anyopaque,
    slot: u32,
    root_token: u32,
    max_draft: u32,
    sampler_opt: ?CudaSamplerSpec,
    out_draft_tokens: []u32,
    out_verify_tokens: []u32,
    out_n_draft: *u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            const m = if (c.mtp) |*mtp| mtp else {
                out_n_draft.* = 0;
                return Verdict.ok;
            };
            const cap = @min(max_draft, c.maxDraftTokens());
            if (slot != 0 or !c.slots[0].mtp_synced or cap == 0 or c.last_commit_t == 0 or out_draft_tokens.len < cap or out_verify_tokens.len < cap + 1) {
                out_n_draft.* = 0;
                return Verdict.ok;
            }
            h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
            var draft_i32: [cuda_exec.MAX_VERIFY_T - 1]i32 = @splat(0);
            const n_draft_sz = blk_dr: {
                if (c.max_slots > 1 and m.slot_pend_t[0] > 0) {
                    break :blk_dr m.draftSlot(0, cap, draft_i32[0..cap], c.last_draft_probs[0..cap]) catch |err| {
                        std.log.err("qwen4 cuda mtp.draftSlot(0) failed: {s}", .{@errorName(err)});
                        h.publishSnapshots();
                        return Verdict.named(.failed, @errorName(err));
                    };
                }
                break :blk_dr m.draft(
                    c.last_commit_t,
                    c.last_commit_tokens[0..c.last_commit_t],
                    c.last_commit_pos,
                    c.last_commit_accepted,
                    draft_i32[0..cap],
                    c.last_draft_probs[0..cap],
                    &c.cum,
                ) catch |err| {
                    std.log.err("qwen4 cuda mtp.draft failed: {s}", .{@errorName(err)});
                    h.publishSnapshots();
                    return Verdict.named(.failed, @errorName(err));
                };
            };
            c.last_draft_count = n_draft_sz;
            const win_len: usize = 1 + n_draft_sz;
            c.pending_window_tokens[0] = @intCast(root_token);
            for (0..n_draft_sz) |i| {
                c.pending_window_tokens[1 + i] = draft_i32[i];
                out_draft_tokens[i] = @intCast(draft_i32[i]);
            }
            c.pending_window_len = win_len;
            c.last_round_root_pos = c.slots[0].pos;
            const sp_opt: ?cuda_exec.SamplerParams = if (sampler_opt) |s|
                toCudaSamplerParams(s, c.slots[0].pos)
            else
                null;
            var verify_out: [cuda_exec.MAX_VERIFY_T]i32 = @splat(0);
            c.exec.verifyWindowEx(c.pending_window_tokens[0..win_len], @intCast(c.slots[0].pos), verify_out[0..win_len], sp_opt, null) catch |err| {
                std.log.err("qwen4 cuda verifyWindowEx failed: {s}", .{@errorName(err)});
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            c.pending_verify_out = verify_out;
            for (0..win_len) |i| out_verify_tokens[i] = @intCast(verify_out[i]);
            _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
            out_n_draft.* = @intCast(n_draft_sz);
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    out_n_draft.* = 0;
    return Verdict.ok;
}

/// Batched multi-slot CUDA MTP speculative round (`B = 1..16`, greedy or lossless GPU card sampling):
/// drafts `1..per_slot_cap` tokens per slot via each slot's isolated MTP KV ring, then packs all
/// `S` windows (`sum(1 + k_s) <= max_work_rows`) into ONE batched segmented verify CUDA Graph.
/// Strictly read-only on live slot state; caller MUST follow with `commitCudaBatchedSpeculative`.
pub fn runCudaBatchedSpeculativeRound(
    model: *anyopaque,
    slots: []const u32,
    root_tokens: []const u32,
    max_drafts: []const u32,
    samplers_opt: ?[]const CudaSamplerSpec,
    out_draft_counts: []u32,
    out_draft_tokens: [][spec_decode.MAX_DRAFT_TOKENS]u32,
    out_verify_tokens: [][spec_decode.MAX_VERIFY_TOKENS]u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const S = slots.len;
    if (S == 0 or S > routes_mod.cuda.MAX_CONCURRENT_SLOTS or
        root_tokens.len != S or max_drafts.len != S or
        out_draft_counts.len < S or out_draft_tokens.len < S or out_verify_tokens.len < S)
    {
        return Verdict.refuse(.failed, "runCudaBatchedSpeculativeRound length mismatch");
    }
    for (slots, 0..) |sl, idx| {
        h.engine.checkStep(sl, null, 0) catch |err| return verdictFromSlotError(err);
        for (slots[0..idx]) |prev_sl| {
            if (prev_sl == sl) return Verdict.refuse(.failed, "runCudaBatchedSpeculativeRound duplicate slot");
        }
    }
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            const m = if (c.mtp) |*mtp| mtp else return Verdict.refuse(.unsupported, "cuda mtp drafter not bound");
            const row_budget_per_slot: usize = @max(c.exec.max_work_rows / S, 1);
            const draft_budget_per_slot: u32 = @intCast(@min(row_budget_per_slot -| 1, cuda_exec.MAX_VERIFY_T - 1));

            var total_r: usize = 0;
            var row_samplers: [cuda_exec.MAX_WORK_ROWS_BATCH]cuda_exec.SamplerParams = undefined;
            var any_sampled = false;

            for (0..S) |sg| {
                const sl = slots[sg];
                h.engine.beginStep(sl, null, 0) catch |err| return verdictFromSlotError(err);
                const cap = @min(@min(max_drafts[sg], draft_budget_per_slot), c.maxDraftTokens());
                var draft_i32: [cuda_exec.MAX_VERIFY_T - 1]i32 = @splat(0);
                var n_d: usize = 0;
                if (cap > 0 and c.slots[sl].mtp_synced and m.slot_pend_t[sl] > 0) {
                    n_d = m.draftSlot(sl, cap, draft_i32[0..cap], c.batch_draft_probs[sg][0..cap]) catch |err| {
                        std.log.err("qwen4 cuda batched mtp.draftSlot({d}) failed: {s}", .{ sl, @errorName(err) });
                        h.publishSnapshots();
                        return Verdict.named(.failed, @errorName(err));
                    };
                } else if (cap == 0 and c.slots[sl].mtp_synced and m.slot_pend_t[sl] > 0) {
                    // Keep this slot's MTP KV ring caught up across a cap-0 round (last token / tool gate / no_drafts)
                    // so neither this slot nor its concurrent peers lose MTP synchronization.
                    m.catchupSlot(sl) catch |err| {
                        std.log.err("qwen4 cuda batched mtp.catchupSlot({d}) failed: {s}", .{ sl, @errorName(err) });
                        h.publishSnapshots();
                        return Verdict.named(.failed, @errorName(err));
                    };
                }
                c.batch_slots[sg] = sl;
                c.batch_draft_counts[sg] = n_d;
                c.batch_lens[sg] = @intCast(1 + n_d);
                c.batch_pos0s[sg] = @intCast(c.slots[sl].pos);
                c.batch_tokens[total_r] = @intCast(root_tokens[sg]);
                out_draft_counts[sg] = @intCast(n_d);
                for (0..n_d) |di| {
                    c.batch_tokens[total_r + 1 + di] = draft_i32[di];
                    out_draft_tokens[sg][di] = @intCast(draft_i32[di]);
                }
                if (samplers_opt) |sps| {
                    const sp_slot = sps[sg];
                    for (0 .. 1 + n_d) |j| {
                        row_samplers[total_r + j] = toCudaSamplerParams(sp_slot, c.slots[sl].pos + @as(u32, @intCast(j)));
                    }
                    if (!sp_slot.greedy) any_sampled = true;
                }
                total_r += 1 + n_d;
            }
            c.batch_n_segs = S;

            c.exec.verifyBatchSlotsSeg(
                c.batch_slots[0..S],
                c.batch_lens[0..S],
                c.batch_tokens[0..total_r],
                c.batch_pos0s[0..S],
                c.batch_verify_out[0..total_r],
                if (any_sampled) row_samplers[0..total_r] else null,
            ) catch |err| {
                std.log.err("qwen4 cuda verifyBatchSlotsSeg (S={d}, R={d}) failed: {s}", .{ S, total_r, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };

            var r0: usize = 0;
            for (0..S) |sg| {
                const ln: usize = c.batch_lens[sg];
                for (0..ln) |j| {
                    out_verify_tokens[sg][j] = @intCast(c.batch_verify_out[r0 + j]);
                }
                _ = h.engine.commitStep(c.batch_slots[sg], 0) catch |err| return verdictFromSlotError(err);
                r0 += ln;
            }
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    return Verdict.refuse(.unsupported, "cuda gpu executor not bound");
}

/// Atomically commits `n_accepted[sg] + 1` verified tokens per slot from the immediately preceding
/// `runCudaBatchedSpeculativeRound` across QSA indexer, PLE history, all 30 GDN layers, and each
/// slot's saved MTP pending residuals.
pub fn commitCudaBatchedSpeculative(
    model: *anyopaque,
    slots: []const u32,
    n_accepted: []const u32,
    forced_first_toks: ?[]const i32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const S = slots.len;
    if (S == 0 or n_accepted.len != S) return Verdict.refuse(.failed, "commitCudaBatchedSpeculative length mismatch");
    if (forced_first_toks) |ft| {
        if (ft.len != S) return Verdict.refuse(.failed, "commitCudaBatchedSpeculative forced_first_toks length mismatch");
    }
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            const m = if (c.mtp) |*mtp| mtp else return Verdict.refuse(.unsupported, "cuda mtp drafter not bound");
            if (c.batch_n_segs != S) return Verdict.refuse(.failed, "commitCudaBatchedSpeculative segment count mismatch");
            var n_keeps: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = undefined;
            var total_r: usize = 0;
            for (0..S) |sg| {
                const sl = slots[sg];
                if (sl != c.batch_slots[sg]) return Verdict.refuse(.failed, "commitCudaBatchedSpeculative slot mismatch");
                const nk: u32 = n_accepted[sg] + 1;
                if (nk == 0 or nk > c.batch_lens[sg]) return Verdict.refuse(.failed, "commitCudaBatchedSpeculative accepted out of range");
                n_keeps[sg] = nk;
                total_r += c.batch_lens[sg];
                h.engine.beginStep(sl, null, nk) catch |err| return verdictFromSlotError(err);
            }

            c.exec.commitVerifyBatchSeg(
                c.batch_slots[0..S],
                c.batch_lens[0..S],
                c.batch_tokens[0..total_r],
                c.batch_pos0s[0..S],
                n_keeps[0..S],
            ) catch |err| {
                std.log.err("qwen4 cuda commitVerifyBatchSeg failed: {s}", .{@errorName(err)});
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };

            var r0: usize = 0;
            for (0..S) |sg| {
                const sl = c.batch_slots[sg];
                const nk: usize = n_keeps[sg];
                const acc: usize = n_accepted[sg];
                const pos0: usize = @intCast(c.batch_pos0s[sg]);
                if (c.batch_draft_counts[sg] > 0) {
                    m.observeSlot(sl, c.batch_draft_probs[sg][0..c.batch_draft_counts[sg]], c.batch_draft_counts[sg], acc);
                }
                if (forced_first_toks) |ft| {
                    if (ft[sg] >= 0) c.batch_verify_out[r0] = ft[sg];
                }
                if (c.slots[sl].mtp_synced) {
                    m.saveSlotPendingR(sl, c.exec.residualRowAddr(r0), c.batch_verify_out[r0 .. r0 + nk], pos0, acc) catch |err| {
                        std.log.err("qwen4 cuda saveSlotPendingR({d}) failed: {s}", .{ sl, @errorName(err) });
                        h.publishSnapshots();
                        return Verdict.named(.failed, @errorName(err));
                    };
                }
                c.slots[sl].pos = @intCast(pos0 + nk);
                c.slots[sl].dirty = true;
                if (sl == 0) {
                    c.last_commit_t = nk;
                    c.last_commit_pos = pos0;
                    c.last_commit_accepted = acc;
                    for (0..nk) |j| c.last_commit_tokens[j] = c.batch_verify_out[r0 + j];
                }
                _ = h.engine.commitStep(sl, n_keeps[sg]) catch |err| {
                    h.publishSnapshots();
                    return verdictFromSlotError(err);
                };
                r0 += c.batch_lens[sg];
            }
            c.batch_n_segs = 0;
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    return Verdict.refuse(.unsupported, "cuda gpu executor not bound");
}

/// 1-CB chained greedy speculative round (`draft_chain -> tree_verify -> GPU argmax+finite`).
/// Strictly READ-ONLY on live slot state; caller follows with `commitSpeculative` / `commitSpeculativeTree`.
pub fn runGreedySpeculativeRound(
    model: *anyopaque,
    slot: u32,
    root_token: u32,
    max_draft: u32,
    out_draft_tokens: []u32,
    out_verify_argmax: []u32,
    out_n_draft: *u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu != null) {
            return runCudaSpeculativeRound(model, slot, root_token, max_draft, null, out_draft_tokens, out_verify_argmax, out_n_draft);
        }
    }
    if (h.rdna_gpu) |*r| {
        const cap = @min(max_draft, r.maxDraftTokens());
        if (cap == 0) {
            out_n_draft.* = 0;
            return Verdict.ok;
        }
        h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
        const n = r.runGreedySpeculativeRound(slot, root_token, cap, out_draft_tokens, out_verify_argmax) catch |err| {
            std.log.err("qwen4 rdna runGreedySpeculativeRound failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
        out_n_draft.* = n;
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else {
        out_n_draft.* = 0;
        return Verdict.ok;
    };
    const cap = @min(max_draft, gpu.maxDraftTokens());
    if (cap == 0) {
        out_n_draft.* = 0;
        return Verdict.ok;
    }
    gpu.validateGreedySpeculativeRound(slot, cap, out_draft_tokens.len, out_verify_argmax.len) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, 0) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const res = gpu.runGreedySpeculativeRound(
        slot,
        root_token,
        cap,
        out_draft_tokens,
        out_verify_argmax,
        ple_ptr,
        &h.engine.telemetry,
    ) catch |err| {
        std.log.err("qwen4 metal runGreedySpeculativeRound failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, 0) catch |err| return verdictFromSlotError(err);
    out_n_draft.* = res.n_draft;
    h.publishSnapshots();
    return Verdict.ok;
}

/// Single-owner atomic 4-subsystem speculative round commit (`GDN + Full-Attn/QSA + PLE + Drafter`).
pub fn commitSpeculative(
    model: *anyopaque,
    slot: u32,
    accepted: u32,
    verified_tokens: []const u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const delta: u32 = accepted + 1;
    h.engine.checkStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            if (slot != 0 or delta == 0 or delta > c.pending_window_len) {
                return Verdict.refuse(.failed, "qwen4 cuda commitSpeculative accepted count exceeds verified window");
            }
            h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
            c.exec.commitWindow(c.pending_window_tokens[0..c.pending_window_len], @intCast(c.last_round_root_pos), delta) catch |err| {
                std.log.err("qwen4 cuda commitWindow failed: {s}", .{@errorName(err)});
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            c.cum.observe(c.last_draft_probs[0..c.last_draft_count], c.last_draft_count, accepted);
            c.last_commit_t = c.pending_window_len;
            c.last_commit_pos = c.last_round_root_pos;
            c.last_commit_accepted = accepted;
            // MTP catch-up pairs `R[pos + i]` with its predicted next token (`verify_out[i]`).
            c.last_commit_tokens = c.pending_verify_out;
            if (c.max_slots > 1) {
                if (c.mtp) |*m| {
                    m.observeSlot(0, c.last_draft_probs[0..c.last_draft_count], c.last_draft_count, accepted);
                    m.saveSlotPendingR(0, c.exec.residualRowAddr(0), c.pending_verify_out[0..delta], c.last_round_root_pos, accepted) catch |err| {
                        std.log.err("qwen4 cuda saveSlotPendingR(0) failed: {s}", .{@errorName(err)});
                        h.publishSnapshots();
                        return Verdict.named(.failed, @errorName(err));
                    };
                }
            }
            c.slots[0].pos = c.last_round_root_pos + delta;
            c.pending_window_len = 0;
            _ = h.engine.commitStep(slot, delta) catch |err| {
                h.publishSnapshots();
                return verdictFromSlotError(err);
            };
            h.publishSnapshots();
            return Verdict.ok;
        }
    }
    if (h.rdna_gpu) |*r| {
        h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
        r.commitSpeculativeRound(slot, accepted, verified_tokens) catch |err| {
            std.log.err("qwen4 rdna commitSpeculativeRound failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        _ = h.engine.commitStep(slot, delta) catch |err| {
            h.publishSnapshots();
            return verdictFromSlotError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateCommitSpeculative(slot, accepted, verified_tokens, null) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    gpu.commitSpeculativeRound(slot, accepted, verified_tokens, ple_ptr, &h.engine.telemetry) catch |err| {
        std.log.err("qwen4 metal commitSpeculativeRound failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, delta) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Single-owner atomic 4-subsystem speculative tree commit along an arbitrary `accepted_path`.
pub fn commitSpeculativeTree(
    model: *anyopaque,
    slot: u32,
    accepted: u32,
    verified_tokens: []const u32,
    accepted_path: []const u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const delta: u32 = accepted + 1;
    h.engine.checkStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    if (h.rdna_gpu != null or h.cuda_gpu != null) {
        if (accepted_path.len != accepted + 1) {
            return Verdict.refuse(.failed, "commitSpeculativeTree path length mismatch");
        }
        for (accepted_path, 0..) |node_idx, i| {
            if (node_idx != @as(u32, @intCast(i))) {
                return Verdict.refuse(.unsupported, "commitSpeculativeTree requires linear chain path");
            }
        }
        return commitSpeculative(model, slot, accepted, verified_tokens);
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateCommitSpeculative(slot, accepted, verified_tokens, accepted_path) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    gpu.commitSpeculativeTree(slot, accepted, verified_tokens, accepted_path, ple_ptr, &h.engine.telemetry) catch |err| {
        std.log.err("qwen4 metal commitSpeculativeTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, delta) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

pub const VerifyCommitAndDraftTreeResult = metal_exec.MetalExecutor.VerifyCommitAndDraftTreeResult;

pub fn dflash2DraftCount(model: *anyopaque) u32 {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.dflash2DraftCount();
    return 0;
}

pub fn supportsVerifyCommitAndDraftNextTree(
    model: *anyopaque,
    slot: u32,
    tree: *const spec_tree.SpecTree,
    eos_len: usize,
    host_has_model_mask: bool,
) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.canVerifyCommitAndDraftNextTree(slot, tree, eos_len, host_has_model_mask);
    return false;
}

/// Single-sync greedy DFlash2 round (`verify + accept + commit + append + optional next draft`).
pub fn verifyCommitAndDraftNextTree(
    model: *anyopaque,
    slot: u32,
    tree: *const spec_tree.SpecTree,
    end_tokens: []const i32,
    rem_budget: u32,
    max_tokens_rem: u32,
    think_end_tok: u32,
    next_max_draft: u32,
    host_has_model_mask: bool,
    out_res: *VerifyCommitAndDraftTreeResult,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    h.engine.checkStep(slot, null, tree.len) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateVerifyCommitAndDraftNextTree(slot, tree, end_tokens, rem_budget, max_tokens_rem, host_has_model_mask) catch |err| {
        return verdictFromPreGpuError(err);
    };
    h.engine.beginStep(slot, null, tree.len) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const cap = @min(next_max_draft, gpu.maxDraftTokens());
    out_res.* = gpu.verifyCommitAndDraftNextTree(
        slot,
        tree,
        end_tokens,
        rem_budget,
        max_tokens_rem,
        think_end_tok,
        cap,
        host_has_model_mask,
        ple_ptr,
        &h.engine.telemetry,
    ) catch |err| {
        std.log.err("qwen4 metal verifyCommitAndDraftNextTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, out_res.k_commit) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Fused 1-CB 4-subsystem atomic commit PLUS Round `N+1` DFlash2 selector tree draft.
pub fn commitAndDraftNextTree(
    model: *anyopaque,
    slot: u32,
    accepted: u32,
    verified_tokens: []const u32,
    accepted_path: []const u32,
    next_root_token: u32,
    next_max_draft: u32,
    end_tokens: []const i32,
    out_next_tree: *spec_tree.SpecTree,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const delta: u32 = accepted + 1;
    h.engine.checkStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateCommitSpeculative(slot, accepted, verified_tokens, accepted_path) catch |err| return verdictFromPreGpuError(err);
    gpu.validateDraftSpeculativeTree(slot) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const cap = @min(next_max_draft, gpu.maxDraftTokens());
    out_next_tree.*= gpu.commitAndDraftNextTree(
        slot,
        accepted,
        verified_tokens,
        accepted_path,
        next_root_token,
        cap,
        end_tokens,
        ple_ptr,
        &h.engine.telemetry,
    ) catch |err| {
        std.log.err("qwen4 metal commitAndDraftNextTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, delta) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Fused 1-CB 4-subsystem atomic commit PLUS Round `N+1` MTP draft chain.
pub fn commitAndDraftNextMtp(
    model: *anyopaque,
    slot: u32,
    accepted: u32,
    verified_tokens: []const u32,
    accepted_path: []const u32,
    next_root_token: u32,
    next_max_draft: u32,
    out_next_draft: []u32,
    out_next_n_draft: *u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const delta: u32 = accepted + 1;
    h.engine.checkStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateCommitSpeculative(slot, accepted, verified_tokens, accepted_path) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const cap = @min(next_max_draft, gpu.maxDraftTokens());
    out_next_n_draft.* = gpu.commitAndDraftNextMtp(
        slot,
        accepted,
        verified_tokens,
        accepted_path,
        next_root_token,
        cap,
        out_next_draft,
        ple_ptr,
        &h.engine.telemetry,
    ) catch |err| {
        std.log.err("qwen4 metal commitAndDraftNextMtp failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    _ = h.engine.commitStep(slot, delta) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Single-sync fused 4-subsystem atomic commit PLUS Round `N+1` MTP draft chain PLUS
/// read-only Round `N+1` linear verify + GPU argmax+finite (`qwen4#207` item 2).
pub fn commitAndDraftVerifyNextMtp(
    model: *anyopaque,
    slot: u32,
    accepted: u32,
    verified_tokens: []const u32,
    accepted_path: []const u32,
    next_root_token: u32,
    next_max_draft: u32,
    out_next_draft: []u32,
    out_next_verify_argmax: []u32,
    out_next_n_draft: *u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const delta: u32 = accepted + 1;
    h.engine.checkStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const cap = @min(next_max_draft, gpu.maxDraftTokens());
    gpu.validateCommitAndDraftVerifyNextMtp(
        slot,
        accepted,
        verified_tokens,
        accepted_path,
        cap,
        out_next_draft.len,
        out_next_verify_argmax.len,
    ) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const res = gpu.commitAndDraftVerifyNextMtp(
        slot,
        accepted,
        verified_tokens,
        accepted_path,
        next_root_token,
        cap,
        out_next_draft,
        out_next_verify_argmax,
        ple_ptr,
        &h.engine.telemetry,
    ) catch |err| {
        std.log.err("qwen4 metal commitAndDraftVerifyNextMtp failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    out_next_n_draft.* = res.n_draft;
    _ = h.engine.commitStep(slot, delta) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Pipelined sparse oQ4e 1-round-ahead lazy MTP pre-draft entry point.
/// Falls back cleanly to `commitAndDraftVerifyNextMtp` when not sparse-eligible.
pub fn commitAndDraftVerifyNextMtpLazy(
    model: *anyopaque,
    slot: u32,
    accepted: u32,
    verified_tokens: []const u32,
    accepted_path: []const u32,
    next_root_token: u32,
    next_max_draft: u32,
    end_tokens: []const i32,
    allow_lazy_predraft: bool,
    out_next_draft: []u32,
    out_next_verify_argmax: []u32,
    out_next_n_draft: *u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const delta: u32 = accepted + 1;
    h.engine.checkStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const cap = @min(next_max_draft, gpu.maxDraftTokens());
    gpu.validateCommitAndDraftVerifyNextMtp(
        slot,
        accepted,
        verified_tokens,
        accepted_path,
        cap,
        out_next_draft.len,
        out_next_verify_argmax.len,
    ) catch |err| return verdictFromPreGpuError(err);
    h.engine.beginStep(slot, null, delta) catch |err| return verdictFromSlotError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const res = gpu.commitAndDraftVerifyNextMtpLazy(
        slot,
        accepted,
        verified_tokens,
        accepted_path,
        next_root_token,
        cap,
        end_tokens,
        allow_lazy_predraft,
        out_next_draft,
        out_next_verify_argmax,
        ple_ptr,
        &h.engine.telemetry,
    ) catch |err| {
        std.log.err("qwen4 metal commitAndDraftVerifyNextMtpLazy failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    out_next_n_draft.* = res.n_draft;
    _ = h.engine.commitStep(slot, delta) catch |err| {
        h.publishSnapshots();
        return verdictFromSlotError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Drains and discards any in-flight lazy MTP pre-draft on `slot` (mandatory before every exit).
pub fn discardPendingMtpLazyForSlot(model: *anyopaque, slot: u32) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| g.discardPendingMtpLazyForSlot(slot);
}

/// Cumulative lazy MTP pre-draft counters on this model handle.
pub fn mtpLazyStats(model: *anyopaque) metal_exec.MetalExecutor.MtpLazyStats {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.mtpLazyStats();
    return .{ .built = 0, .kept = 0, .boundary_refused = 0 };
}

fn cMemoryStats(model: *anyopaque, out: *Memory) callconv(.c) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    const snap = h.mem_snap.read();
    out.* = .{
        .active = snap[0],
        .cache = snap[1],
        .peak = snap[2],
    };
}

fn cReportJson(model: *anyopaque, what: Report, out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
    const h: *Handle = @ptrCast(@alignCast(model));
    var tmp: [1024]u8 = undefined;
    const ple_st = if (h.gpu) |*g| g.pleCacheStats() else ple_storage.PleCacheStats{};
    const s = switch (what) {
        .props => blk_p: {
            const has_hint_experts = h.engine.cfg.pack_format == .hint8 and h.engine.cfg.hint8.expert_format != .unspecified;
            break :blk_p std.fmt.bufPrint(
                &tmp,
                "{{\"engine\":\"qwen4\",\"version\":\"{s}\",\"route\":\"{s}\",\"pack\":\"{s}\"{s}{s}{s},\"ple_mode\":\"{s}\",\"ple_cache_bytes\":{d},\"layers\":{d},\"context_window\":{d},\"gpu_bound\":{any}}}",
                .{
                    qwen4_version,
                    @tagName(h.engine.active_route),
                    @tagName(h.engine.cfg.pack_format),
                    if (has_hint_experts) ",\"experts\":\"" else "",
                    if (has_hint_experts) h.engine.cfg.hint8.expert_format.jsonName() else "",
                    if (has_hint_experts) "\"" else "",
                    h.pleModeName(),
                    ple_st.allocated_bytes,
                    h.engine.cfg.num_hidden_layers,
                    h.engine.context_window,
                    h.gpu != null or h.rdna_gpu != null or h.cuda_gpu != null,
                },
            ) catch "";
        },
        .metrics => blk_m: {
            const snap = h.metrics_snap.read();
            break :blk_m std.fmt.bufPrint(
                &tmp,
                "{{\"route\":\"{s}\",\"total_kernel_calls\":{d},\"cmd_bufs\":{d},\"drains\":{d},\"active_slots\":{d},\"ple_cache_bytes\":{d},\"ple_cache_hits\":{d},\"ple_cache_misses\":{d},\"ple_cache_evictions\":{d}}}",
                .{
                    @tagName(h.engine.active_route),
                    snap[0],
                    snap[1],
                    snap[2],
                    snap[3],
                    ple_st.allocated_bytes,
                    ple_st.hits,
                    ple_st.misses,
                    ple_st.evictions,
                },
            ) catch "";
        },
    };
    if (out_buf) |dst| {
        const n = @min(s.len, cap);
        if (n > 0) @memcpy(dst[0..n], s[0..n]);
    }
    return s.len;
}

pub const vtable: QsModelVtable = .{
    .name = encodeStrTrunc(MAX_MODEL_NAME_BYTES, qwen4_name),
    .model_version = encodeStrTrunc(MAX_MODEL_VERSION_BYTES, qwen4_version),
    .probe = cProbe,
    .load_bytes = cLoadBytes,
    .context_for = cContextFor,
    .open = cOpen,
    .close = cClose,
    .alloc_slot = cAllocSlot,
    .free_slot = cFreeSlot,
    .rewind_slot = cRewindSlot,
    .prefill = cPrefill,
    .decode_step = cDecodeStep,
    .draft_step = cDraftStep,
    .verify_step = cVerifyStep,
    .memory_stats = cMemoryStats,
    .trim = cTrimModel,
    .report_json = cReportJson,
};

/// Copy-out C-ABI entrypoint symbol for `quickengine` dynamic registration (Model ABI v3, #896).
pub export fn qs_model_vtable_v3(
    out_table: ?*QsModelVtable,
    cap: u32,
    out_written: ?*u32,
) callconv(.c) c_int {
    const written = out_written orelse return -1;
    written.* = 0;
    const dst = out_table orelse return -1;
    if (cap < @sizeOf(QsModelVtable)) return -1;
    dst.* = vtable;
    written.* = @sizeOf(QsModelVtable);
    return 0;
}

/// Convenience helper for in-process Zig tests reading the copy-out `QsModelVtable`.
pub fn loadVtableV3() QsModelVtable {
    var out: QsModelVtable = undefined;
    var written: u32 = 0;
    const rc = qs_model_vtable_v3(&out, @sizeOf(QsModelVtable), &written);
    std.debug.assert(rc == 0 and written == @sizeOf(QsModelVtable));
    return out;
}

test "vtable: [review-fix] exported qs_model_vtable_v3 reports max_draft_tokens = 0 (N2)" {
    const testing = std.testing;
    try testing.expectEqual(@as(u32, 0), exportedMaxDraftTokens(0));
    try testing.expectEqual(@as(u32, 0), exportedMaxDraftTokens(7));
    var out: QsModelVtable = undefined;
    var written: u32 = 0;
    try testing.expectEqual(@as(c_int, -1), qs_model_vtable_v3(&out, @sizeOf(QsModelVtable) - 8, &written));
    try testing.expectEqual(@as(u32, 0), written);
    try testing.expectEqual(@as(c_int, 0), qs_model_vtable_v3(&out, @sizeOf(QsModelVtable), &written));
    try testing.expectEqual(@as(u32, @sizeOf(QsModelVtable)), written);
    try testing.expect(out.validate());
}

test "vtable: [review-fix] failed cOpen cleans up engine without leaks on OOM or init failure (N3)" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"eos_token_id":248044,
        \\"ple_layer_ids":[2],"ngram_size":5,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const dir_path = path_buf[0..dir_len];

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{
        .ctx = @ptrCast(&dummy_ctx),
        .log = DummyHost.log,
        .wake = DummyHost.wake,
    };
    const open_args: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 512,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };

    // Case 1: Sweep OOM across every allocation inside openHandleWithAllocator (including alloc.create(Handle)).
    // std.testing.allocator fails this test immediately if eng.close() or gpu.deinit() is skipped.
    var fail_idx: usize = 0;
    var opened = false;
    while (fail_idx < 512) : (fail_idx += 1) {
        var fa = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_idx });
        var info: QsModelInfo = .{};
        var verdict: Verdict = .{};
        if (openHandleWithAllocator(fa.allocator(), &open_args, false, &info, &verdict)) |mh| {
            try testing.expectEqual(@as(u32, 0), info.max_draft_tokens);
            cClose(@ptrCast(mh));
            opened = true;
            break;
        } else |_| {
            try testing.expect(!verdict.isOk());
        }
    }
    try testing.expect(opened);

    // Case 2: Executor init failure (e.g. DFlash2DirNotFound) and Handle OOM after executor init
    // must deterministically clean up both `eng.close()` and `gpu.deinit()` with zero leaks.
    const MockCounts = struct {
        eng_closed: usize = 0,
        gpu_deinited: usize = 0,
    };
    const MockEng = struct {
        c: *MockCounts,
        fn close(self: *@This()) void {
            self.c.eng_closed += 1;
        }
    };
    const MockGpu = struct {
        c: *MockCounts,
        fn deinit(self: *@This()) void {
            self.c.gpu_deinited += 1;
        }
    };
    const MockHandle = struct {
        eng: MockEng,
        gpu: ?MockGpu,
    };
    const Hooks = struct {
        fn make(_: std.mem.Allocator, e: MockEng, g: ?MockGpu) MockHandle {
            return .{ .eng = e, .gpu = g };
        }
    };
    const InitFail = struct {
        fn init(_: @This(), _: *MockEng) !?MockGpu {
            return error.DFlash2DirNotFound;
        }
    };
    const InitOk = struct {
        c: *MockCounts,
        fn init(self: @This(), _: *MockEng) !?MockGpu {
            return .{ .c = self.c };
        }
    };

    var c_fail: MockCounts = .{};
    try testing.expectError(
        error.DFlash2DirNotFound,
        assembleHandle(MockEng, MockGpu, MockHandle, testing.allocator, .{ .c = &c_fail }, InitFail{}, Hooks.make),
    );
    try testing.expectEqual(@as(usize, 1), c_fail.eng_closed);
    try testing.expectEqual(@as(usize, 0), c_fail.gpu_deinited);

    var c_oom: MockCounts = .{};
    var fa_zero = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    try testing.expectError(
        error.OutOfMemory,
        assembleHandle(MockEng, MockGpu, MockHandle, fa_zero.allocator(), .{ .c = &c_oom }, InitOk{ .c = &c_oom }, Hooks.make),
    );
    try testing.expectEqual(@as(usize, 1), c_oom.gpu_deinited);
    try testing.expectEqual(@as(usize, 1), c_oom.eng_closed);
}

test "vtable: [verify-ready] V07 verify_step refuses 0/8/63 drafts, no drafter, and exported max_draft_tokens=0 without moving slot" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();

    // 1. V07 argument & capability validator checks:
    //    - 0, 8, 63 drafts refused even when engine is verify-ready and internal drafter active.
    for ([_]usize{ 0, 8, 63 }) |bad_len| {
        const v = validateVerifyStepArgs(bad_len, true, 7, 7);
        try testing.expect(v != null);
        try testing.expect(!v.?.isOk());
    }
    //    - Engine without a drafter (max_draft == 0) or not verify_ready -> refused for valid draft len 3.
    try testing.expect(validateVerifyStepArgs(3, true, 0, 0) != null);
    try testing.expect(validateVerifyStepArgs(3, false, 7, 7) != null);
    //    - Exported C ABI reports max_draft_tokens = 0 (N2) -> refused for valid draft len 3.
    try testing.expect(validateVerifyStepArgs(3, true, 7, exportedMaxDraftTokens(7)) != null);
    //    - Internal engine_entry path with verify_ready=true, max_draft=7, draft_len in 1..7 -> allowed.
    for ([_]usize{ 1, 3, 7 }) |ok_len| {
        try testing.expect(validateVerifyStepArgs(ok_len, true, 7, 7) == null);
    }

    // 2. End-to-end exported qs_model_vtable_v3().verify_step refusal leaves slot seq_len untouched.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"eos_token_id":248044,
        \\"ple_layer_ids":[2],"ngram_size":5,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const open_args: Open = .{
        .model_dir = Str.of(path_buf[0..dir_len]),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cfg_json),
        .context = 512,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: QsModelInfo = .{};
    var verdict: Verdict = .{};
    const vt = loadVtableV3();
    const mh = vt.open.?(&open_args, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh);
    try testing.expectEqual(@as(u32, 0), info.max_draft_tokens);

    var slot: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 1, 2, 3 };
    const hint: CacheHint = .{};
    try testing.expect(vt.alloc_slot.?(mh, 1, Span(u32).of(&prompt), &hint, &slot, &cached).isOk());
    defer vt.free_slot.?(mh, slot, 0, 0);

    const h: *Handle = @ptrCast(@alignCast(mh));
    _ = try h.engine.advanceSlot(@intCast(slot), 17);
    const seq_before = h.engine.slots[@intCast(slot)].seq_len;

    var drafts63: [63]u32 = @splat(5);
    var v_logits: [64]f32 = @splat(0.0);
    var v_len: usize = 0;
    for ([_]usize{ 0, 3, 8, 63 }) |n_d| {
        const vv = vt.verify_step.?(mh, slot, 42, Span(u32).of(drafts63[0..n_d]), &v_logits, v_logits.len, &v_len);
        try testing.expect(!vv.isOk());
        try testing.expectEqual(@as(usize, 0), v_len);
        try testing.expectEqual(seq_before, h.engine.slots[@intCast(slot)].seq_len);
    }
}

test "vtable (#40): cContextFor and cLoadBytes own stack refusal with no cross-call leak" {
    const testing = std.testing;

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const vt = loadVtableV3();

    // 1. First failure: unknown option key via cLoadBytes.
    const bad_opt_open: Open = .{
        .model_dir = Str.of("/tmp/none"),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of("{\"model_type\":\"qwen4_moe\",\"text_config\":{\"vocab_size\":64,\"hidden_size\":64,\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":32}}"),
        .context = 512,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"bogus\":1}"),
        .host = &host,
    };
    var out_bytes: u64 = 0;
    const v1 = vt.load_bytes.?(&bad_opt_open, &out_bytes);
    try testing.expect(!v1.isOk());
    try testing.expect(std.mem.indexOf(u8, v1.whySlice(), "unknown engine option") != null);
    try testing.expect(std.mem.indexOf(u8, v1.whySlice(), "bogus") != null);

    // 2. Second failure: malformed JSON via cContextFor — must report its own reason, never v1's.
    const bad_json_open: Open = .{
        .model_dir = Str.of("/tmp/none"),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of("{bad json"),
        .context = 512,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var out_ctx: u32 = 0;
    const v2 = vt.context_for.?(&bad_json_open, &out_ctx);
    try testing.expect(!v2.isOk());
    try testing.expect(std.mem.indexOf(u8, v2.whySlice(), "malformed json") != null);
    try testing.expect(std.mem.indexOf(u8, v2.whySlice(), "unknown engine option") == null);
}

test "vtable (#69): rdna_gguf clamps prefill_chunk to 512, and load_bytes refuses missing weights and a truncated GGUF" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const rdna_cfg_json =
        \\{"model_type":"qwen4_moe","rdna_gguf":true,"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"eos_token_id":248044,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = rdna_cfg_json });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const vt = loadVtableV3();

    const open_args: Open = .{
        .model_dir = Str.of(path_buf[0..dir_len]),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(rdna_cfg_json),
        .context = 4096,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"rdna_gguf\",\"prefill_chunk\":2048}"),
        .host = &host,
    };

    // 1. cOpen clamps advertised prefill_chunk to MAX_PREFILL_CHUNK (512) for rdna_gguf (#69 P0-2).
    var info: QsModelInfo = .{};
    var verdict: Verdict = .{};
    const mh = vt.open.?(&open_args, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh);
    try testing.expect(verdict.isOk());
    try testing.expectEqual(@as(u32, rdna_exec.MAX_PREFILL_CHUNK), info.prefill_chunk_size);

    // 2. Without weights there is no size to report (#176).
    var out_bytes: u64 = 0;
    const lv = vt.load_bytes.?(&open_args, &out_bytes);
    try testing.expectEqual(Verdict.Code.failed, lv.code);
    try testing.expect(std.mem.indexOf(u8, lv.whySlice(), "no weights") != null);

    // An unserved value is refused by name, at open and by load_bytes (#312).
    const four_kv_heads = try std.mem.replaceOwned(u8, testing.allocator, rdna_cfg_json, "\"num_key_value_heads\":2", "\"num_key_value_heads\":4");
    defer testing.allocator.free(four_kv_heads);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = four_kv_heads });
    const why = "num_key_value_heads is 4, this engine serves 2";
    const lv_sizes = vt.load_bytes.?(&open_args, &out_bytes);
    try testing.expectEqual(Verdict.Code.unsupported, lv_sizes.code);
    try testing.expectEqualStrings(why, lv_sizes.whySlice());
    try testing.expect(vt.open.?(&open_args, &info, &verdict) == null);
    try testing.expectEqual(Verdict.Code.unsupported, verdict.code);
    try testing.expectEqualStrings(why, verdict.whySlice());

    // The route's own check, which comes before the table, names the value too. So does the reader of `config.json`.
    const metal_cases = [_]struct { size: []const u8, generation: []const u8 = "{}", why: []const u8 }{
        .{ .size = "2000", .why = "config.json: hidden_size is 2000, this engine serves 2048" },
        .{ .size = "\"2048\"", .why = "config.json: hidden_size must be a whole number from 0 to 4294967295, but it is text" },
        .{ .size = "2048", .generation = "{\"eos_token_id\":[7,\"8\"]}", .why = "generation_config.json: eos_token_id must be a whole number or a list of them, but it is text" },
    };
    for (metal_cases) |c| {
        const json = try std.mem.concat(testing.allocator, u8, &.{
            "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"vocab_size\":1024,\"num_hidden_layers\":4,\"num_attention_heads\":16," ++
                "\"num_key_value_heads\":2,\"head_dim\":256,\"hidden_size\":",
            c.size,
            "},\"hint4l_quant\":{\"expert_format\":\"hint4l-g16\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256}}",
        });
        defer testing.allocator.free(json);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
        try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = c.generation });
        var args = open_args;
        args.config_json = Str.of(json);
        args.options_json = .{};
        try testing.expect(vt.open.?(&args, &info, &verdict) == null);
        try testing.expectEqual(Verdict.Code.unsupported, verdict.code);
        try testing.expectEqualStrings(c.why, verdict.whySlice());
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = rdna_cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = "{}" });

    // 3. Adding a truncated .gguf shard causes cLoadBytes to inspect GGUF weights and refuse fail-closed (#69 P0-3/P0-6).
    try tmp.dir.writeFile(io, .{ .sub_path = "broken.gguf", .data = "GGUF\x03\x00\x00\x00" });
    var bad_bytes: u64 = 0;
    const lv_bad = vt.load_bytes.?(&open_args, &bad_bytes);
    try testing.expect(!lv_bad.isOk());

    // 4. #69 P0-4 / B4: rdna_gpu C ABI verify_step refuses all draft counts fail-closed (V07).
    for ([_]usize{ 0, 1, 3, 8 }) |n_d| {
        const rv = rdnaVerifyStepRefusal(n_d);
        try testing.expect(!rv.isOk());
    }
}

test "vtable (#21): prefill_router validation and startup line reporting across routes" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const vt = loadVtableV3();

    const hint8_cfg =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"eos_token_id":248044,
        \\"ple_layer_ids":[2],"ngram_size":5,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    const oq4e_cfg =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"eos_token_id":248044},
        \\"quantization":{"bits":4,"group_size":64}}
    ;

    // 1. Invalid prefill_router value & type refused naming key + allowed choices; unknown key lists prefill_router.
    for ([_][]const u8{ "{\"prefill_router\":\"fp16\"}", "{\"prefill_router\":123}" }) |bad_opt| {
        const open_bad: Open = .{
            .model_dir = Str.of("/tmp/none"),
            .model_type = Str.of("qwen4_moe"),
            .config_json = Str.of(hint8_cfg),
            .context = 512,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = Str.of(bad_opt),
            .host = &host,
        };
        var b: u64 = 0;
        const v = vt.load_bytes.?(&open_bad, &b);
        try testing.expect(!v.isOk());
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "prefill_router") != null);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "bf16") != null);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "int8") != null);
    }
    {
        const open_unk: Open = .{
            .model_dir = Str.of("/tmp/none"),
            .model_type = Str.of("qwen4_moe"),
            .config_json = Str.of(hint8_cfg),
            .context = 512,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = Str.of("{\"bogus\":1}"),
            .host = &host,
        };
        var b: u64 = 0;
        const v = vt.load_bytes.?(&open_unk, &b);
        try testing.expect(!v.isOk());
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "prefill_router") != null);
    }

    // 2. Startup line reports router precision on hint8 (unset/int8/bf16) and oq4e (unset/bf16/int8 note).
    var tmp_h8 = testing.tmpDir(.{});
    defer tmp_h8.cleanup();
    try tmp_h8.dir.writeFile(io, .{ .sub_path = "config.json", .data = hint8_cfg });
    var h8_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const h8_dir = h8_path_buf[0..try tmp_h8.dir.realPathFile(io, ".", &h8_path_buf)];

    var tmp_oq = testing.tmpDir(.{});
    defer tmp_oq.cleanup();
    try tmp_oq.dir.writeFile(io, .{ .sub_path = "config.json", .data = oq4e_cfg });
    var oq_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const oq_dir = oq_path_buf[0..try tmp_oq.dir.realPathFile(io, ".", &oq_path_buf)];

    const cases = [_]struct { dir: []const u8, cfg: []const u8, opts: []const u8, expect_substr: []const u8 }{
        .{ .dir = h8_dir, .cfg = hint8_cfg, .opts = "", .expect_substr = "gpu=config-only router=bf16" },
        .{ .dir = h8_dir, .cfg = hint8_cfg, .opts = "{\"prefill_router\":\"bf16\"}", .expect_substr = "gpu=config-only router=bf16" },
        .{ .dir = h8_dir, .cfg = hint8_cfg, .opts = "{\"prefill_router\":\"int8\"}", .expect_substr = "gpu=config-only router=int8" },
        .{ .dir = oq_dir, .cfg = oq4e_cfg, .opts = "", .expect_substr = "gpu=config-only router=bf16" },
        .{ .dir = oq_dir, .cfg = oq4e_cfg, .opts = "{\"prefill_router\":\"bf16\"}", .expect_substr = "gpu=config-only router=bf16" },
        .{ .dir = oq_dir, .cfg = oq4e_cfg, .opts = "{\"prefill_router\":\"int8\"}", .expect_substr = "gpu=config-only router=bf16 (prefill_router=int8 does not apply to oq4e)" },
    };
    for (cases) |tc| {
        const oa: Open = .{
            .model_dir = Str.of(tc.dir),
            .model_type = Str.of("qwen4_moe"),
            .config_json = Str.of(tc.cfg),
            .context = 512,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = Str.of(tc.opts),
            .host = &host,
        };
        var info: QsModelInfo = .{};
        var verdict: Verdict = .{};
        const mh = vt.open.?(&oa, &info, &verdict) orelse return error.TestUnexpectedResult;
        defer vt.close.?(mh);
        try testing.expect(verdict.isOk());
        const startup_str = std.mem.sliceTo(&info.startup, 0);
        try testing.expect(std.mem.indexOf(u8, startup_str, tc.expect_substr) != null);
    }
}

test "vtable: verdictFromOpenError maps UnsupportedPackFormat to .unsupported (#68 item 7c)" {
    const testing = std.testing;
    var refusal: model_weights.Refusal = .{};
    const v = verdictFromOpenError(error.UnsupportedPackFormat, &refusal);
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, v.whySlice(), "pack format") != null);
}

test "vtable (#111): supportsGpuTopK returns false on rdna_gguf and config-only handles" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const io = testing.io;
    const oq4e_cfg =
        \\{"model_type":"qwen4_moe","vocab_size":1024,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"quantization":{"bits":4,"group_size":64}}
    ;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = oq4e_cfg });
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = NoopHost.log, .wake = NoopHost.wake };
    const open_req: Open = .{
        .model_dir = Str.of(dir_path),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(oq4e_cfg),
        .context = 512,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"oq4e\"}"),
        .host = &host,
    };
    var info: QsModelInfo = .{};
    var ov: Verdict = .{};
    const mh = vtable.open.?(&open_req, &info, &ov) orelse return error.TestUnexpectedResult;
    defer vtable.close.?(mh);
    try testing.expect(ov.isOk());
    // Config-only handle (no Metal or RDNA GPU) returns false.
    try testing.expect(!supportsGpuTopK(mh));
    // Predicate enables GPU Top-K for Metal routes when `has_metal_gpu`, and for `.rdna_gguf` when `has_rdna_gpu`.
    try testing.expect(!supportsGpuTopKFor(true, false, .rdna_gguf));
    try testing.expect(supportsGpuTopKFor(false, true, .rdna_gguf));
    try testing.expect(supportsGpuTopKFor(true, false, .hint8));
    try testing.expect(supportsGpuTopKFor(true, false, .oq4e));
    try testing.expect(!supportsGpuTopKFor(false, true, .hint8));
    try testing.expect(!supportsGpuTopKFor(false, false, .hint8));
    // Tree-verify GPU Top-K is Metal-only and must stay false on `.rdna_gguf` regardless of bound GPU.
    try testing.expect(!supportsGpuTopKTree(mh));
    try testing.expect(!supportsGpuTopKTreeFor(true, false, .rdna_gguf));
    try testing.expect(!supportsGpuTopKTreeFor(false, true, .rdna_gguf));
    try testing.expect(!supportsGpuTopKTreeFor(true, true, .rdna_gguf));
    try testing.expect(supportsGpuTopKTreeFor(true, false, .hint8));
    try testing.expect(supportsGpuTopKTreeFor(true, false, .oq4e));
    try testing.expect(!supportsGpuTopKTreeFor(false, true, .hint8));
    try testing.expect(!supportsGpuTopKTreeFor(false, false, .hint8));
    // Config-only handle with rdna_gguf active route (no rdna_gpu bound) still returns false.
    const h: *Handle = @ptrCast(@alignCast(mh));
    const saved_route = h.engine.active_route;
    defer h.engine.active_route = saved_route;
    h.engine.active_route = .rdna_gguf;
    try testing.expect(!supportsGpuTopK(mh));
    try testing.expect(!supportsGpuTopKTree(mh));
}

test "vtable: supportsPromptLogprobs and prefillAllLogitsSlice fail closed without bound GPU" {
    const testing = std.testing;
    const io = testing.io;
    const rdna_cfg =
        \\{"model_type":"qwen4_moe","rdna_gguf":true,"text_config":{"vocab_size":256,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":4096,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[1],
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    ;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = rdna_cfg });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPathFile(io, ".", &path_buf)];

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const oa: Open = .{
        .model_dir = Str.of(dir),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(rdna_cfg),
        .context = 512,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: QsModelInfo = .{};
    var verdict: Verdict = .{};
    const vt = vtable;
    const mh = vt.open.?(&oa, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh);
    try testing.expect(verdict.isOk());
    try testing.expect(!supportsPromptLogprobs(mh));

    var seq: u64 = 0;
    var cached: u32 = 0;
    const ch: CacheHint = .{};
    try testing.expect(vt.alloc_slot.?(mh, 1, .{}, &ch, &seq, &cached).isOk());
    defer vt.free_slot.?(mh, seq, 0, 0);

    const DummySink = struct {
        fn onRows(_: *anyopaque, _: usize, _: usize, _: []const f32) anyerror!void {}
    };
    var dummy: u8 = 0;
    const sink: PromptLogitsSink = .{ .ctx = @ptrCast(&dummy), .on_rows = DummySink.onRows };
    const toks = [_]u32{ 1, 2, 3 };
    const v_unsup = prefillAllLogitsSlice(mh, @intCast(seq), &toks, sink);
    try testing.expectEqual(Verdict.Code.unsupported, v_unsup.code);
    const v_empty = prefillAllLogitsSlice(mh, @intCast(seq), &.{}, sink);
    try testing.expectEqual(Verdict.Code.failed, v_empty.code);
}

test "vtable: cuda clamps prefill_chunk, supports max_concurrent 1..16, refuses 17, and isolates Top-K predicates" {
    const testing = std.testing;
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

    // 1. cOpen clamps advertised prefill_chunk to routes_mod.cuda.MAX_PREFILL_CHUNK for cuda.
    const oa: Open = .{
        .model_dir = Str.of(""),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cuda_cfg),
        .context = 32768,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"cuda\",\"prefill_chunk\":16384}"),
        .host = &host,
    };
    var info: QsModelInfo = .{};
    var verdict: Verdict = .{};
    const vt = vtable;
    const mh = vt.open.?(&oa, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh);
    try testing.expect(verdict.isOk());
    try testing.expectEqual(routes_mod.cuda.MAX_PREFILL_CHUNK, info.prefill_chunk_size);
    try testing.expectEqual(@as(u32, 1), info.max_concurrent);
    try testing.expect(!supportsGpuTopK(mh));
    try testing.expect(!supportsGpuTopKFor(true, false, .cuda));
    try testing.expect(!supportsGpuTopKTreeFor(true, false, .cuda));

    // 2. max_concurrent = 16 succeeds and allocates 16 independent slots.
    var oa_b16 = oa;
    oa_b16.max_concurrent = routes_mod.cuda.MAX_CONCURRENT_SLOTS;
    var info_b16: QsModelInfo = .{};
    var v_b16: Verdict = .{};
    const mh16 = vt.open.?(&oa_b16, &info_b16, &v_b16) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh16);
    try testing.expect(v_b16.isOk());
    try testing.expectEqual(@as(u32, 16), info_b16.max_concurrent);

    var slots: [16]u64 = undefined;
    for (0..16) |i| {
        var cached: u32 = 0;
        const av = vt.alloc_slot.?(mh16, @intCast(i + 1), .{}, &.{}, &slots[i], &cached);
        try testing.expect(av.isOk());
    }
    var extra_slot: u64 = 0;
    var extra_cached: u32 = 0;
    try testing.expectEqual(Verdict.Code.busy, vt.alloc_slot.?(mh16, 17, .{}, &.{}, &extra_slot, &extra_cached).code);
    for (slots) |s| vt.free_slot.?(mh16, s, 0, 0);

    // 3. max_concurrent = 17 is refused fail-closed on cuda (both open and load_bytes).
    var oa_bad = oa;
    oa_bad.max_concurrent = routes_mod.cuda.MAX_CONCURRENT_SLOTS + 1;
    var bad_info: QsModelInfo = .{};
    var bad_v: Verdict = .{};
    try testing.expect(vt.open.?(&oa_bad, &bad_info, &bad_v) == null);
    try testing.expectEqual(Verdict.Code.unsupported, bad_v.code);

    var bad_bytes: u64 = 0;
    try testing.expectEqual(Verdict.Code.unsupported, vt.load_bytes.?(&oa_bad, &bad_bytes).code);

    // 4. load_bytes returns sizeUnknown (.failed) when no .basalt file is present.
    var bytes: u64 = 0;
    const lb_v = vt.load_bytes.?(&oa, &bytes);
    try testing.expectEqual(Verdict.Code.failed, lb_v.code);

    // 5. Auto prefill_chunk (omitted / 0) climbs to 16384 on 32 GiB budget, falls back to 2048 without limit,
    //    and drafter_window enforces >= 8 fail-closed on BOTH open and load_bytes.
    var oa_auto = oa;
    oa_auto.options_json = Str.of("{\"route\":\"cuda\"}");
    oa_auto.memory_budget = 32 << 30;
    var info_auto: QsModelInfo = .{};
    var v_auto: Verdict = .{};
    const mh_auto = vt.open.?(&oa_auto, &info_auto, &v_auto) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh_auto);
    try testing.expect(v_auto.isOk());
    try testing.expectEqual(@as(u32, 16384), info_auto.prefill_chunk_size);

    oa_auto.memory_budget = 0;
    var info_nolim: QsModelInfo = .{};
    var v_nolim: Verdict = .{};
    const mh_nolim = vt.open.?(&oa_auto, &info_nolim, &v_nolim) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh_nolim);
    try testing.expect(v_nolim.isOk());
    try testing.expectEqual(route_mod.PREFILL_CHUNK_WITHOUT_LIMIT, info_nolim.prefill_chunk_size);

    var oa_bad_win = oa;
    oa_bad_win.options_json = Str.of("{\"route\":\"cuda\",\"drafter_window\":7}");
    var v_bad_win: Verdict = .{};
    try testing.expect(vt.open.?(&oa_bad_win, &bad_info, &v_bad_win) == null);
    try testing.expectEqual(Verdict.Code.unsupported, v_bad_win.code);
    try testing.expect(std.mem.indexOf(u8, v_bad_win.whySlice(), "drafter_window") != null);
    try testing.expectEqual(Verdict.Code.unsupported, vt.load_bytes.?(&oa_bad_win, &bad_bytes).code);

    var oa_ok_win = oa;
    oa_ok_win.options_json = Str.of("{\"route\":\"cuda\",\"drafter_window\":8}");
    var info_ok_win: QsModelInfo = .{};
    var v_ok_win: Verdict = .{};
    const mh_ok_win = vt.open.?(&oa_ok_win, &info_ok_win, &v_ok_win) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh_ok_win);
    try testing.expect(v_ok_win.isOk());
}
