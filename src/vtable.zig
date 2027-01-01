// SPDX-License-Identifier: Apache-2.0
//! Pure C-ABI `QsModelVtable` implementation (`qs_model_vtable_v3`, #896) for `quicksilver-ai/qwen4`.
//!
//! Byte-for-byte ABI compatible with `quicksilver/packages/quickengine/src/model_vtable.zig`
//! and `engine_abi.zig` (ABI v2 / Model ABI v3), with zero MLX dependency, zero plugin pointers
//! crossing the C ABI, and zero GPU work inside `memory_stats` or `probe`.
//! Supports both `routes/hint8` and `routes/oq4e` from one binary.

const std = @import("std");
const qs = @import("quicksilver");
const qe_abi = @import("quickengine_abi");
const engine_abi = qe_abi.engine_abi;
const model_vtable = qe_abi.model_vtable;
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const engine_mod = @import("engine.zig");
const route_mod = @import("route.zig");
const config_mod = @import("config.zig");
const config_refusal = @import("shared/config_refusal.zig");
const routes_mod = @import("routes/root.zig");
const memory_plan = @import("memory_plan.zig");
const metal_exec = @import("metal_executor.zig");
const pool_blocks = @import("pool_blocks.zig");
const rdna_exec = @import("rdna_executor.zig");
const rdna_hint_exec = @import("rdna_hint_executor.zig");
const has_cuda_runtime = @hasDecl(qs.backend.cuda, "GraphLaneSpan");
const cuda_exec = if (has_cuda_runtime) @import("cuda_executor.zig") else struct {
    pub const MAX_VERIFY_T: usize = 8;
};
const cuda_hint_exec = if (has_cuda_runtime) @import("cuda_hint_executor.zig") else struct {};
const cuda_hint_mtp = if (has_cuda_runtime) @import("cuda_hint_mtp.zig") else struct {};
const cuda_hint_dflash2 = if (has_cuda_runtime) @import("cuda_hint_dflash2.zig") else struct {};
const cuda_mtp = if (has_cuda_runtime) @import("cuda_mtp.zig") else struct {};
const cuda_dflash2 = if (has_cuda_runtime) @import("cuda_dflash2.zig") else struct {};
const model_weights = @import("shared/model_weights.zig");
const ple_storage = @import("shared/ple_storage.zig");
const load_policy = @import("shared/load_policy.zig");
const checkpoint_loader = @import("shared/checkpoint_loader.zig");
const gguf_weights = @import("shared/gguf_weights.zig");
const gpu_device = @import("shared/gpu_device.zig");
const pack_config = @import("shared/pack_config.zig");
const pack_fs = @import("shared/pack_fs.zig");
const owned = @import("shared/owned.zig");
const spec_decode = @import("shared/spec_decode.zig");
const spec_tree = @import("shared/spec_tree.zig");
const step_kernels = @import("shared/step_kernels.zig");
const step_lists = @import("shared/step_lists.zig");
const group_drafts = @import("shared/group_drafts.zig");
const turn_state = @import("turn_state.zig");
const quickcache = @import("quickcache");
const TurnSnapshot = quickcache.TurnSnapshot;
const LEDGER_QUEUE_ID: u64 = 1;

pub const model_abi_version = model_vtable.model_abi_version;
pub const qwen4_version = "0.2.1";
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
    dflash2: ?*cuda_dflash2.DFlash2Drafter = null,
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
    pending_mtp_prefill: ?cuda_exec.CudaExecutor.DeferredMtpChunk = null,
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
        // Prefer cubin directories packaged alongside libqwen4.so (matches embedded cubin.manifest).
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
        if (model_dir.len > 0) {
            const candidate = try std.fs.path.join(alloc, &.{ model_dir, "cubin" });
            defer alloc.free(candidate);
            if (try probeCubinBase(alloc, candidate, arch_tag)) |found| return found;
        }
        return null;
    }

    fn init(
        alloc: std.mem.Allocator,
        basalt_path: []const u8,
        cubin_dir: []const u8,
        cfg: config_mod.Config,
        sections_opt: ?@import("shared/basalt_pack.zig").SectionBytes,
        ctx_win: u32,
        prefill_chunk: u32,
        drafter_window: u32,
        max_concurrent: u32,
        memory_budget: u64,
        shared_memory: bool,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        refusal_out: ?*model_weights.Refusal,
    ) !CudaGpu {
        const conc: u32 = @max(max_concurrent, 1);
        if (conc > routes_mod.cuda.MAX_CONCURRENT_SLOTS) return error.InvalidConcurrency;
        const memory = try routes_mod.cuda.buildMemoryPlanExact(
            cfg,
            sections_opt,
            ctx_win,
            conc,
            cfg.num_nextn_predict_layers > 0,
            prefill_chunk,
            drafter_window,
            shared_memory,
        );
        if (!memory.fits(memory_budget)) return error.MemoryBudgetExceeded;

        const exec = try alloc.create(cuda_exec.CudaExecutor);
        errdefer alloc.destroy(exec);
        exec.* = try cuda_exec.CudaExecutor.initWithSlotsAndPle(
            alloc,
            basalt_path,
            cubin_dir,
            ctx_win,
            conc,
            ple_mode_opt,
            ple_cache_mb_opt,
            memory_budget,
            refusal_out,
        );
        errdefer exec.deinit();
        try exec.warmPrefillWithChunk(prefill_chunk);

        // Prefer native 5-layer block-parallel DFlash2 when embedded in `.basalt`!
        // Attach `exec.df2_drafter` BEFORE `warmVerifyWindows()` so tap capture is baked into every verify graph.
        const df2_disabled = blk_dfd: {
            const v = std.c.getenv("QWEN4_DISABLE_DFLASH2") orelse break :blk_dfd false;
            break :blk_dfd std.mem.eql(u8, std.mem.span(v), "1");
        };
        var dflash2: ?*cuda_dflash2.DFlash2Drafter = null;
        errdefer if (dflash2) |df2| {
            exec.df2_drafter = null;
            df2.deinit();
            alloc.destroy(df2);
        };
        if (!df2_disabled) {
            if (exec.pack.dflash2) |df_pack| {
                if (cuda_dflash2.DFlash2Drafter.isSupported(df_pack)) {
                    const df2_ptr = try alloc.create(cuda_dflash2.DFlash2Drafter);
                    errdefer alloc.destroy(df2_ptr);
                    df2_ptr.* = try cuda_dflash2.DFlash2Drafter.init(alloc, exec, cubin_dir);
                    dflash2 = df2_ptr;
                    exec.df2_drafter = df2_ptr;
                    exec.invalidateVerifyGraphs();
                }
            }
        }

        try exec.warmVerifyWindows();
        if (conc > 1) {
            try exec.warmBatchSizes(conc);
        }

        // `load_bytes` conservatively includes MTP from `cfg.num_nextn_predict_layers > 0` before
        // opening the `.basalt` header; `CudaGpu.init` binds MTP only when both config and pack have it
        // (and DFlash2 is not bound).
        const has_mtp = cfg.num_nextn_predict_layers > 0 and exec.pack.mtp != null and dflash2 == null;
        var mtp: ?cuda_mtp.MtpDrafter = null;
        errdefer owned.deinitOpt(cuda_mtp.MtpDrafter, &mtp);
        if (has_mtp) {
            if (conc > 1) try exec.warmVerifyBatchBuckets(conc);
            mtp = try cuda_mtp.MtpDrafter.initWithWindow(exec, drafter_window);
            try mtp.?.warm();
        }
        const actual_sections = exec.pack.sectionBytes();
        const actual_memory = try routes_mod.cuda.buildMemoryPlanExact(
            cfg,
            actual_sections,
            ctx_win,
            conc,
            has_mtp,
            prefill_chunk,
            drafter_window,
            exec.dev.info.has_unified_memory,
        );
        if (!actual_memory.fits(memory_budget)) return error.MemoryBudgetExceeded;
        if (dflash2 == null) {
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
        }

        const logits_scratch = try alloc.alloc(f32, cfg.vocab_size);
        @memset(logits_scratch, 0);

        return .{
            .alloc = alloc,
            .exec = exec,
            .mtp = mtp,
            .dflash2 = dflash2,
            .memory = actual_memory,
            .max_slots = conc,
            .logits_scratch = logits_scratch,
            .cum = if (dflash2 != null)
                .{ .table = .dflash2, .base = 0.16, .cur = 0.16 }
            else
                .{ .table = .mtp },
        };
    }

    fn deinit(self: *CudaGpu) void {
        for (&self.slots) |*s| s.prompt_accum.deinit(self.alloc);
        self.alloc.free(self.logits_scratch);
        if (self.dflash2) |df2| {
            self.exec.df2_drafter = null;
            df2.deinit();
            self.alloc.destroy(df2);
        }
        if (self.mtp) |*m| m.deinit();
        self.exec.deinit();
        self.alloc.destroy(self.exec);
    }

    fn initFakeForTest(
        alloc: std.mem.Allocator,
        model_path: []const u8,
        cubin_dir: []const u8,
        facts: *qs.DeviceFacts,
        cfg: config_mod.Config,
        ctx_win: u32,
        prefill_chunk: u32,
        drafter_window: u32,
        max_concurrent: u32,
        with_mtp: bool,
    ) !CudaGpu {
        const conc: u32 = @max(@min(max_concurrent, routes_mod.cuda.MAX_CONCURRENT_SLOTS), 1);
        var op_f = try pack_fs.openOperatorFile(alloc, model_path);
        const fd = std.c.dup(op_f.fd());
        op_f.close();
        if (fd < 0) return error.WeightsUnreadable;
        var owned_fd: ?c_int = fd;
        errdefer if (owned_fd) |f| {
            _ = std.c.close(f);
        };

        var owned_dev: ?qs.Device = try qs.Device.initForTest(&qs.backend.cuda.vtable, facts);
        errdefer if (owned_dev) |*d| d.deinit();

        const pack = if (with_mtp) cuda_exec.buildTinyValidatedPackWithMtp() else cuda_exec.buildTinyValidatedPack();
        const exec = try alloc.create(cuda_exec.CudaExecutor);
        errdefer alloc.destroy(exec);
        exec.* = try cuda_exec.CudaExecutor.initFromValidatedPack(alloc, owned_dev.?, fd, pack, cubin_dir, ctx_win, conc);
        owned_dev = null;
        owned_fd = null;
        errdefer exec.deinit();
        try exec.warmPrefillWithChunk(prefill_chunk);

        var mtp: ?cuda_mtp.MtpDrafter = null;
        errdefer owned.deinitOpt(cuda_mtp.MtpDrafter, &mtp);
        if (with_mtp) {
            mtp = try cuda_mtp.MtpDrafter.initWithWindow(exec, drafter_window);
        }

        const memory = try routes_mod.cuda.buildMemoryPlanExact(
            cfg,
            exec.pack.sectionBytes(),
            ctx_win,
            conc,
            with_mtp,
            prefill_chunk,
            drafter_window,
            false,
        );
        const logits_scratch = try alloc.alloc(f32, cfg.vocab_size);
        @memset(logits_scratch, 0);

        return .{
            .alloc = alloc,
            .exec = exec,
            .mtp = mtp,
            .memory = memory,
            .max_slots = conc,
            .logits_scratch = logits_scratch,
        };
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
        if (self.dflash2) |df2| {
            if (slot == 0) df2.resetSequence();
        }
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
            self.pending_mtp_prefill = null;
            self.cum.reset();
        }
    }

    fn slotPos(self: *const CudaGpu, slot: u32) ?u32 {
        return if (slot < self.max_slots) self.slots[slot].pos else null;
    }

    fn maxDraftTokens(self: *const CudaGpu) u32 {
        return if (self.dflash2 != null or self.mtp != null) @as(u32, cuda_exec.MAX_VERIFY_T - 1) else 0;
    }

    fn startupTag(_: *const CudaGpu) []const u8 {
        return "cuda-sm120-graphs";
    }
    fn pleModeName(self: *const CudaGpu) []const u8 {
        return self.exec.ple_mode.name();
    }
    fn pleCacheBytes(self: *const CudaGpu) u64 {
        return self.exec.pleCacheBytes();
    }
    fn pleCacheStats(self: *const CudaGpu) ple_storage.PleCacheStats {
        return self.exec.pleCacheStats();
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

    fn init(_: std.mem.Allocator, _: []const u8, _: []const u8, _: config_mod.Config, _: ?@import("shared/basalt_pack.zig").SectionBytes, _: u32, _: u32, _: u32, _: u32, _: u64, _: bool, _: ple_storage.PleModeOption, _: ?u32, _: ?*model_weights.Refusal) error{ UnsupportedBackend, MemoryBudgetExceeded, InvalidConcurrency }!@This() {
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
    fn pleModeName(_: *const @This()) []const u8 {
        return "resident";
    }
    fn pleCacheBytes(_: *const @This()) u64 {
        return 0;
    }
    fn pleCacheStats(_: *const @This()) ple_storage.PleCacheStats {
        return .{};
    }
};

const CudaHintGpu = if (has_cuda_runtime) struct {
    alloc: std.mem.Allocator,
    exec: *cuda_hint_exec.CudaHintExecutor,
    mtp: ?*cuda_hint_mtp.HintMtpDrafter = null,
    dflash2: ?*cuda_hint_dflash2.HintDFlash2Drafter = null,
    cum: cuda_mtp.DraftCumAdapt = .{},
    mtp_synced: bool = false,
    last_commit_t: usize = 0,
    last_commit_pos: usize = 0,
    last_commit_accepted: usize = 0,
    last_commit_tokens: [cuda_exec.MAX_VERIFY_T]u32 = @splat(0),
    pending_window_tokens: [cuda_exec.MAX_VERIFY_T]u32 = @splat(0),
    pending_verify_out: [cuda_exec.MAX_VERIFY_T]u32 = @splat(0),
    pending_window_len: usize = 0,
    last_round_root_pos: usize = 0,
    last_draft_probs: [cuda_exec.MAX_VERIFY_T - 1]f32 = @splat(0.0),
    last_draft_count: usize = 0,
    pending_mtp_tokens: []u32 = &.{},
    pending_mtp_pos0: usize = 0,
    memory: memory_plan.MemoryPlan,
    max_slots: u32,
    logits_scratch: []f32,

    fn resolveCubinDir(alloc: std.mem.Allocator, model_dir: []const u8, arch_tag: ?[]const u8) !?[]u8 {
        if (std.c.getenv("QWEN4_CUDA_HINT_CUBIN_DIR")) |env_z| {
            const env_s = std.mem.span(env_z);
            if (env_s.len > 0) return try alloc.dupe(u8, env_s);
        }
        if (std.c.getenv("QS_CUDA_HINT_CUBIN_DIR")) |env_z| {
            const env_s = std.mem.span(env_z);
            if (env_s.len > 0) return try alloc.dupe(u8, env_s);
        }
        return CudaGpu.resolveCubinDir(alloc, model_dir, arch_tag);
    }

    fn init(
        alloc: std.mem.Allocator,
        model_dir: []const u8,
        cubin_dir: []const u8,
        cfg: config_mod.Config,
        ctx_win: u32,
        prefill_chunk: u32,
        drafter_window_opt: ?u32,
        max_concurrent: u32,
        memory_budget: u64,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        draft_model_opt: ?[]const u8,
    ) !CudaHintGpu {
        // `CudaHintGpu` executes 1 active request at a time (`quickengine` queues others), so cap
        // slot state allocation to 1 to avoid wasting ~3.1 GiB VRAM on unused concurrent slots.
        _ = max_concurrent;
        const conc: u32 = 1;

        const exec = try cuda_hint_exec.CudaHintExecutor.initWithPle(
            alloc,
            model_dir,
            cubin_dir,
            cfg,
            ctx_win,
            prefill_chunk,
            conc,
            memory_budget,
            ple_mode_opt,
            ple_cache_mb_opt,
        );
        errdefer exec.deinit();

        const dflash2: ?*cuda_hint_dflash2.HintDFlash2Drafter = cuda_hint_dflash2.HintDFlash2Drafter.initIfPresent(
            alloc,
            exec,
            model_dir,
            cubin_dir,
            draft_model_opt,
        ) catch |err| blk_df: {
            std.log.warn("qwen4 cuda-hint dflash2: disabled ({s})", .{@errorName(err)});
            break :blk_df null;
        };
        errdefer if (dflash2) |df2| {
            exec.df2_drafter = null;
            df2.deinit();
            alloc.destroy(df2);
        };
        if (dflash2) |df2| {
            exec.df2_drafter = df2;
            exec.invalidateVerifyGraphs();
            exec.warmVerifyWindows() catch |err| {
                std.log.warn("qwen4 cuda-hint dflash2: warmVerifyWindows failed ({s})", .{@errorName(err)});
            };
        }

        const mtp = if (dflash2 == null)
            cuda_hint_mtp.HintMtpDrafter.initIfPresent(alloc, exec, model_dir, drafter_window_opt) catch |err| blk_m: {
                std.log.warn("qwen4 cuda-hint mtp: disabled ({s})", .{@errorName(err)});
                break :blk_m null;
            }
        else
            null;
        errdefer if (mtp) |m| m.deinit();

        const logits_scratch = try alloc.alloc(f32, cfg.vocab_size);
        @memset(logits_scratch, -1.0e9);

        return .{
            .alloc = alloc,
            .exec = exec,
            .mtp = mtp,
            .dflash2 = dflash2,
            .cum = if (dflash2 != null)
                .{ .table = .dflash2, .base = 0.16, .cur = 0.16 }
            else
                .{ .table = .mtp },
            .memory = exec.memory_plan,
            .max_slots = conc,
            .logits_scratch = logits_scratch,
        };
    }

    fn clearPendingMtp(self: *CudaHintGpu) void {
        if (self.pending_mtp_tokens.len > 0) {
            self.alloc.free(self.pending_mtp_tokens);
            self.pending_mtp_tokens = &.{};
        }
        self.pending_mtp_pos0 = 0;
    }

    fn deinit(self: *CudaHintGpu) void {
        self.clearPendingMtp();
        if (self.dflash2) |df2| {
            self.exec.df2_drafter = null;
            df2.deinit();
            self.alloc.destroy(df2);
            self.dflash2 = null;
        }
        if (self.mtp) |m| m.deinit();
        self.alloc.free(self.logits_scratch);
        self.exec.deinit();
    }

    fn resetSlot(self: *CudaHintGpu, slot: u32) !void {
        try self.exec.resetSlot(slot);
        if (slot == 0) {
            self.clearPendingMtp();
            if (self.dflash2) |df2| df2.resetSequence();
            if (self.mtp) |m| try m.reset();
            self.mtp_synced = false;
            self.last_commit_t = 0;
            self.pending_window_len = 0;
            self.cum.reset();
        }
    }

    fn maxDraftTokens(self: *const CudaHintGpu) u32 {
        return if (self.dflash2 != null or self.mtp != null) @intCast(cuda_exec.MAX_VERIFY_T - 1) else 0;
    }

    fn activeDrafterKind(self: *const CudaHintGpu) ?spec_decode.DrafterKind {
        if (self.dflash2 != null) return .dflash2;
        return if (self.mtp != null) .mtp else null;
    }

    fn slotPos(self: *const CudaHintGpu, slot: u32) ?u32 {
        return self.exec.slotPos(slot);
    }

    fn startupTag(self: *const CudaHintGpu) []const u8 {
        if (self.exec.use_wmma) return "cuda-hint2-8-wmma";
        return if (self.exec.sm120_attn != null) "cuda-hint2-8-sm120" else "cuda-hint2-8-tc";
    }

    fn pleModeName(self: *const CudaHintGpu) []const u8 {
        return self.exec.pleModeName();
    }

    fn pleCacheBytes(self: *const CudaHintGpu) u64 {
        return self.exec.pleCacheBytes();
    }

    fn pleCacheStats(self: *const CudaHintGpu) ple_storage.PleCacheStats {
        return self.exec.pleCacheStats();
    }
} else struct {
    memory: memory_plan.MemoryPlan,
    max_slots: u32 = 1,

    fn resolveCubinDir(_: std.mem.Allocator, _: []const u8, _: ?[]const u8) !?[]u8 {
        return null;
    }
    fn init(_: std.mem.Allocator, _: []const u8, _: []const u8, _: config_mod.Config, _: u32, _: u32, _: ?u32, _: u32, _: u64, _: ple_storage.PleModeOption, _: ?u32, _: ?[]const u8) error{ UnsupportedBackend, MemoryBudgetExceeded, InvalidConcurrency }!@This() {
        return error.UnsupportedBackend;
    }
    fn deinit(_: *@This()) void {}
    fn resetSlot(_: *@This(), _: u32) !void {}
    fn maxDraftTokens(_: *const @This()) u32 {
        return 0;
    }
    fn activeDrafterKind(_: *const @This()) ?spec_decode.DrafterKind {
        return null;
    }
    fn slotPos(_: *const @This(), _: u32) ?u32 {
        return null;
    }
    fn startupTag(_: *const @This()) []const u8 {
        return "cuda-hint2-8";
    }
    fn pleModeName(_: *const @This()) []const u8 {
        return "resident";
    }
    fn pleCacheBytes(_: *const @This()) u64 {
        return 0;
    }
    fn pleCacheStats(_: *const @This()) ple_storage.PleCacheStats {
        return .{};
    }
};

const Handle = struct {
    allocator: std.mem.Allocator,
    engine: engine_mod.Engine,
    gpu: ?metal_exec.MetalExecutor = null,
    rdna_gpu: ?rdna_exec.RdnaExecutor = null,
    rdna_hint: ?rdna_hint_exec.RdnaHintExecutor = null,
    cuda_gpu: ?CudaGpu = null,
    cuda_hint_gpu: ?CudaHintGpu = null,
    mem_snap: AtomicTriple = .{},
    metrics_snap: AtomicQuad = .{},
    /// Physical GPU slot (`0..engine.max_concurrent-1`) -> active `Ledger` sequence handle.
    gpu_to_seq: []?quickcache.SeqHandle = &.{},
    /// Per-slot fail-closed poison flag for zero-append errors at `cur_len == context_window`
    /// where `Ledger` cannot bind an extra token to transition `.live -> .failed`.
    slot_poisoned: []bool = &.{},
    /// Last output token emitted by `finishPlainGreedyStep` per GPU slot so GPU-fed pipelined
    /// steps (`fed_token == null`) bind the true input token into `Ledger` history.
    last_plain_greedy_out: []u32 = &.{},
    /// Reusable `u32 -> i32` token scratch for `Ledger.bind` (zero per-step allocs after warm-up).
    token_scratch: std.ArrayListUnmanaged(i32) = .empty,
    /// The `StepLists` of the last call for several requests.
    step_work: std.heap.ArenaAllocator,
    /// The last conversation, for its next turn (#80). Only used with `gpu`.
    turn: TurnSnapshot,
    /// The copy that a prompt step of a running request will make.
    pending_capture: ?PendingCapture = null,

    const PendingCapture = struct { slot: u32, handle: u64 };

    /// Host lists of a call for several requests, with one entry for each. Only for that call.
    const StepLists = struct {
        items: []quickcache.BindItem,
        /// The tokens of `items`.
        tokens: [][spec_decode.MAX_VERIFY_TOKENS]i32,
        /// Requests that got a verify capture in this call.
        lent: []u32,
        refused: []?metal_exec.ExecutorError,
    };

    fn startStep(self: *Handle, requests: usize) error{OutOfMemory}!StepLists {
        _ = self.step_work.reset(.retain_capacity);
        return step_lists.alloc(StepLists, self.step_work.allocator(), requests);
    }

    fn reusesTurns(self: *const Handle) bool {
        return self.gpu != null and self.engine.prompt_reuse;
    }

    fn resolveSeq(self: *const Handle, slot: u32) quickcache.Error!quickcache.SeqHandle {
        if (slot >= self.gpu_to_seq.len) return error.InvalidArgument;
        return self.gpu_to_seq[slot] orelse return error.InvalidArgument;
    }

    fn slotUsable(self: *const Handle, slot: u32) bool {
        if (slot < self.slot_poisoned.len and self.slot_poisoned[slot]) return false;
        const seq = self.resolveSeq(slot) catch return false;
        return (self.engine.ledger.seqState(seq) catch return false) == .live;
    }

    fn slotSeqLen(self: *const Handle, slot: u32) u32 {
        const seq = self.resolveSeq(slot) catch return 0;
        return self.engine.ledger.seqLen(seq) catch 0;
    }

    fn convertTokensI32(self: *Handle, tokens: []const u32) quickcache.Error![]const i32 {
        self.token_scratch.clearRetainingCapacity();
        self.token_scratch.ensureTotalCapacity(self.allocator, tokens.len) catch return error.OutOfMemory;
        for (tokens) |t| {
            if (t > std.math.maxInt(i32)) return error.InvalidArgument;
            self.token_scratch.appendAssumeCapacity(@intCast(t));
        }
        return self.token_scratch.items;
    }

    fn checkSlotStep(self: *const Handle, slot: u32, expected_pos: ?u32, delta_tokens: u32) Verdict {
        // Before the sequence is bound: the executor refuses too, but then the request would count as failed.
        if (self.gpu) |*g| if (g.hasPendingBatchedDecode()) return Verdict.named(.busy, "GroupStepRunning");
        const seq = self.resolveSeq(slot) catch return Verdict.refuse(.failed, "invalid qwen4 slot");
        if (slot < self.slot_poisoned.len and self.slot_poisoned[slot]) {
            return Verdict.refuse(.failed, "qwen4 slot unusable after failed step; rewind to 0 or free_slot");
        }
        const st = self.engine.ledger.seqState(seq) catch |err| return verdictFromLedgerError(err);
        if (st == .failed) {
            return Verdict.refuse(.failed, "qwen4 slot unusable after failed step; rewind to 0 or free_slot");
        }
        if (st != .live) return Verdict.refuse(.failed, "invalid qwen4 slot");
        const cur_len = self.engine.ledger.seqLen(seq) catch |err| return verdictFromLedgerError(err);
        if (expected_pos) |exp| {
            if (exp != cur_len) return Verdict.refuse(.failed, "qwen4 prefill pos_offset does not match slot position");
        }
        if (@as(u64, cur_len) + @as(u64, delta_tokens) > @as(u64, self.engine.context_window)) {
            return Verdict.refuse(.failed, "qwen4 slot context overflow");
        }
        const items = [_]quickcache.BindItem{.{ .seq = seq, .append = delta_tokens }};
        _ = self.engine.ledger.planBind(&items, .{}, null) catch |err| return verdictFromLedgerError(err);
        return Verdict.ok;
    }

    /// `checkSlotStep`, and the executor and the ledger agree about the length of the request.
    fn checkSlotInStep(self: *const Handle, slot: u32, delta_tokens: u32) Verdict {
        const chk = self.checkSlotStep(slot, null, delta_tokens);
        if (!chk.isOk()) return chk;
        if (executorSlotPos(self, slot)) |exec_pos| {
            if (exec_pos != self.slotSeqLen(slot)) {
                return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
            }
        }
        return Verdict.ok;
    }

    fn bindTokensStep(self: *Handle, slot: u32, tokens: []const u32) quickcache.Error!quickcache.LeaseToken {
        const seq = try self.resolveSeq(slot);
        const toks_i32 = try self.convertTokensI32(tokens);
        const items = [_]quickcache.BindItem{.{
            .seq = seq,
            .append = @intCast(toks_i32.len),
            .tokens = toks_i32,
        }};
        return self.engine.ledger.bind(LEDGER_QUEUE_ID, &items, .{});
    }

    fn bindZeroStep(self: *Handle, slot: u32) quickcache.Error!quickcache.LeaseToken {
        const seq = try self.resolveSeq(slot);
        const items = [_]quickcache.BindItem{.{ .seq = seq, .append = 0 }};
        return self.engine.ledger.bind(LEDGER_QUEUE_ID, &items, .{});
    }

    fn poisonSlot(self: *Handle, slot: u32) void {
        if (slot < self.slot_poisoned.len) self.slot_poisoned[slot] = true;
        const seq = self.resolveSeq(slot) catch return;
        const st = self.engine.ledger.seqState(seq) catch return;
        if (st != .live) return;
        const dummy = [_]i32{0};
        const items = [_]quickcache.BindItem{.{ .seq = seq, .append = 1, .tokens = &dummy }};
        const lease = self.engine.ledger.bind(LEDGER_QUEUE_ID, &items, .{}) catch return;
        self.engine.ledger.complete(lease, .failed) catch {};
    }

    /// Checks `slots` and binds `runs[i]` to `slots[i]` in one lease before a CUDA step. An empty run
    /// only holds its slot. On a refusal nothing is bound.
    fn beginCudaStep(self: *Handle, slots: []const u32, runs: []const []const i32, lease: *quickcache.LeaseToken) Verdict {
        const max_slots = if (self.cuda_gpu) |*c|
            c.max_slots
        else if (self.cuda_hint_gpu) |*ch|
            ch.max_slots
        else
            return Verdict.refuse(.unsupported, "cuda gpu executor not bound");
        if (slots.len == 0 or slots.len > max_slots or runs.len != slots.len) return Verdict.refuse(.failed, "invalid qwen4 cuda batch");
        if (comptime has_cuda_runtime) {
            if (self.cuda_gpu) |*c| {
                if (c.exec.unusable) return Verdict.named(.failed, "ExecutorUnusable");
            }
        }
        var items: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]quickcache.BindItem = undefined;
        for (slots, runs, 0..) |slot, run, i| {
            const chk = self.checkSlotStep(slot, null, @intCast(run.len));
            if (!chk.isOk()) return chk;
            for (slots[0..i]) |other| {
                if (other == slot) return Verdict.refuse(.failed, "decode_step duplicate slot in batch");
            }
            if (executorSlotPos(self, slot) != self.slotSeqLen(slot)) {
                self.poisonSlot(slot);
                self.publishSnapshots();
                return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
            }
            const seq = self.resolveSeq(slot) catch |err| return verdictFromLedgerError(err);
            items[i] = .{ .seq = seq, .append = @intCast(run.len), .tokens = run };
        }
        lease.* = self.engine.ledger.bind(LEDGER_QUEUE_ID, items[0..slots.len], .{}) catch |err| return verdictFromLedgerError(err);
        return Verdict.ok;
    }

    /// `beginCudaStep` for a round that reads `rows[i]` rows past the end of `slots[i]` and appends nothing.
    /// A slot without room for its rows is refused here, before the lease, so it stays usable.
    fn beginCudaRead(self: *Handle, slots: []const u32, rows: []const u32, lease: *quickcache.LeaseToken) Verdict {
        const no_tokens: [routes_mod.cuda.MAX_CONCURRENT_SLOTS][]const i32 = @splat(&.{});
        if (slots.len > no_tokens.len or rows.len != slots.len) return Verdict.refuse(.failed, "invalid qwen4 cuda batch");
        for (slots, rows) |slot, n| {
            const chk = self.checkSlotStep(slot, null, n);
            if (!chk.isOk()) return chk;
        }
        return self.beginCudaStep(slots, no_tokens[0..slots.len], lease);
    }

    /// Ends the lease of a CUDA step that failed. Its slots accept only a reset.
    fn failCudaStep(self: *Handle, slots: []const u32, lease: quickcache.LeaseToken, step: []const u8, err: anyerror) Verdict {
        self.engine.ledger.complete(lease, .failed) catch {};
        for (slots) |slot| self.poisonSlot(slot);
        std.log.err("qwen4 cuda {s} failed (slots={d}): {s}", .{ step, slots.len, @errorName(err) });
        self.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    }

    fn finishCudaStep(self: *Handle, lease: quickcache.LeaseToken) Verdict {
        defer self.publishSnapshots();
        self.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
        return Verdict.ok;
    }

    fn pickFreeGpuSlotAvoiding(self: *Handle, avoid: ?u32) ?u32 {
        if (self.gpu) |*g| {
            return g.acquireReadyPlace(avoid);
        }
        var found: ?u32 = null;
        for (self.gpu_to_seq, 0..) |entry, idx| {
            if (entry != null) continue;
            found = @intCast(idx);
            if (avoid != found) break;
        }
        return found;
    }

    /// Gives the kept slot to a prompt that continues its conversation. Returns the physical GPU slot
    /// and the number of tokens to skip. Binds and commits `[0..pos)` into `seq` on the single-owner Ledger.
    fn resumeTurnForSeq(self: *Handle, seq: quickcache.SeqHandle, prompt: []const u32, hint: *const CacheHint) ?struct { u32, u32 } {
        const g = if (self.gpu) |*g| g else return null;
        if (hint.cold) {
            self.turn.invalidate();
            return null;
        }
        if (prompt.len <= self.turn.tokens.items.len + turn_state.MIN_NEW_ROWS) return null;
        const kept_slot = self.turn.keptSlot() orelse return null;
        if (kept_slot >= self.gpu_to_seq.len or self.gpu_to_seq[kept_slot] != null) return null;
        if (g.slotStateConstPtr(kept_slot) == null) return null;
        const hit = self.turn.take(prompt, hint.key) orelse return null;
        const pos = hit.point.token_pos;
        // Drafter ownership is controlled exclusively by `engine_entry.syncDrafterOwner`:
        // solo speculative admits pre-bind `keptTurnSlot()` before `attachSchedulerSeq`, while
        // concurrent (`N >= 2`) admits keep `df2_owner_slot == null` so `restoreTurn` restores KV/GDN only.
        const restored = g.restoreTurn(hit.slot, hit.point.recurrent_handle) catch |err| blk: {
            std.log.warn("qwen4: the last conversation cannot be reused: {s}", .{@errorName(err)});
            break :blk 0;
        };
        if (restored == pos and pos <= prompt.len) {
            const toks_i32 = self.convertTokensI32(prompt[0..pos]) catch {
                self.turn.invalidate();
                return null;
            };
            const items = [_]quickcache.BindItem{.{ .seq = seq, .append = pos, .tokens = toks_i32 }};
            if (self.engine.ledger.bind(LEDGER_QUEUE_ID, &items, .{})) |lease| {
                if (self.engine.ledger.complete(lease, .ok)) |_| {
                    if (g.pool_registry) |*reg| _ = reg.acquirePlace(hit.slot);
                    self.gpu_to_seq[hit.slot] = seq;
                    return .{ hit.slot, pos };
                } else |_| {}
            } else |_| {}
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
        if (self.gpu) |*g| return g.ple_mode.name();
        if (self.rdna_hint) |*rh| return rh.ple_mode.name();
        if (self.cuda_gpu) |*c| return c.pleModeName();
        if (self.cuda_hint_gpu) |*ch| return ch.pleModeName();
        return self.engine.ple_mode.name();
    }

    /// The memory plan of the open executor. Null for a model without weights, which holds no memory of its own.
    fn memoryPlan(self: *const Handle) ?*const memory_plan.MemoryPlan {
        if (self.gpu) |*g| return &g.memory;
        if (self.rdna_gpu) |*r| return &r.memory;
        if (self.rdna_hint) |*rh| return &rh.memory;
        if (self.cuda_gpu) |*c| return &c.memory;
        if (self.cuda_hint_gpu) |*ch| return &ch.memory;
        return null;
    }

    fn publishSnapshots(self: *Handle) void {
        const turn_held = if (self.gpu) |*g| g.turn != null else false;
        const mem: memory_plan.Stats = if (self.gpu) |*g|
            g.liveMemoryStats(turn_held)
        else if (self.rdna_gpu) |*r|
            r.memory.stats(false)
        else if (self.rdna_hint) |*rh|
            rh.memory.stats(false)
        else if (self.cuda_gpu) |*c|
            c.memory.stats(false)
        else if (self.cuda_hint_gpu) |*ch|
            ch.memory.stats(false)
        else
            .{ .active = 0, .cache = 0, .peak = 0 };
        self.mem_snap.publish(mem.active, mem.cache, mem.peak);
        const lstats = self.engine.ledger.statsAtomic();
        const active_slots: u64 = @as(u64, lstats.live_slots) + @as(u64, lstats.failed_slots) + @as(u64, lstats.ending_slots);

        const total_calls: u64 = self.engine.telemetry.total();
        const cmd_bufs: u64 = if (self.gpu) |*g|
            (if (g.last_receipt) |r| r.command_buffers else 0)
        else if (self.rdna_gpu) |*r|
            (if (r.last_receipt) |rc| rc.cmd_bufs else 0)
        else if (self.rdna_hint) |*rh|
            rh.last_receipt.cmd_bufs
        else
            0;
        const drains: u64 = if (self.gpu) |*g|
            (if (g.last_receipt) |r| r.host_sync_drains else 0)
        else if (self.rdna_gpu) |*r|
            (if (r.last_receipt) |rc| rc.host_sync_drains else 0)
        else if (self.rdna_hint) |*rh|
            rh.last_receipt.host_sync_drains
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

pub fn verdictFromOpenError(err: anyerror, refusal: *const model_weights.Refusal) Verdict {
    const detail = refusal.slice();
    const withDetail = struct {
        fn make(code: Verdict.Code, fallback: []const u8, d: []const u8) Verdict {
            return Verdict.named(code, if (d.len > 0) d else fallback);
        }
    }.make;
    return switch (err) {
        // `config_refusal.refuse` returns this error and always says why.
        error.ConfigRefused => withDetail(.unsupported, "a config file has a value that this engine refuses", detail),
        error.RoutePackMismatch => withDetail(.unsupported, "qwen4 route does not match model pack format", detail),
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
        error.InvalidPrefillInterleaveValue => withDetail(.unsupported, "invalid options_json value for 'prefill_interleave'", detail),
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
        error.InvalidPleNgramQuant => withDetail(.unsupported, "config.json: unsupported or mismatched ple_ngram_quant", detail),
        error.ExpertFormatMismatch => withDetail(.unsupported, "config.json: expert_format contradicts loaded expert tensors", detail),
        error.ModelValueNotServed, error.InvalidLayerGeometry => withDetail(.unsupported, "the model sizes are not supported on this qwen4 route", detail),
        error.InvalidDimensions => withDetail(.unsupported, "qwen4 checkpoint tensor dimensions do not match config", detail),
        error.DimOutOfRange => withDetail(.unsupported, "qwen4 checkpoint tensor dimension is out of range", detail),
        error.TensorNotFound, error.MissingRequiredTensor => withDetail(.unsupported, "a tensor that this model needs is missing", detail),
        error.MissingModelPrefix => withDetail(.unsupported, "layers.0.attn_hyper_connection.hc_norm.weight: the tensor is missing, so these are not the weights of a qwen4 model", detail),
        error.RankTooHigh,
        error.ByteLengthMismatch,
        error.WeightDtypeMismatch,
        error.WeightShapeMismatch,
        error.ScaleDtypeMismatch,
        error.ScaleShapeMismatch,
        error.BiasDtypeMismatch,
        error.BiasShapeMismatch,
        => withDetail(.unsupported, "a tensor has another type or shape than this model needs", detail),
        error.UnsupportedLinearLayout, error.UnsupportedAffineQuantFormat => withDetail(.unsupported, "qwen4 checkpoint linear layout is unsupported on this device", detail),
        error.TooManyGdnLayers => withDetail(.unsupported, "qwen4 checkpoint exceeds maximum supported GDN layers (128)", detail),
        error.DFlash2DirNotFound => withDetail(.failed, "qwen4 draft_model directory is not readable", detail),
        error.DFlash2ConfigNotFound => withDetail(.failed, "qwen4 draft_model config.json not found", detail),
        error.DFlash2WeightsNotFound => withDetail(.failed, "qwen4 draft_model safetensors weights not found", detail),
        error.InvalidDFlash2Codebook => withDetail(.unsupported, "qwen4 draft_model selector codebook is invalid", detail),
        error.UnsupportedDFlash2Geometry => withDetail(.unsupported, "qwen4 DFlash2 drafter geometry is unsupported", detail),
        error.VerifyUnsupported => withDetail(.unsupported, "qwen4 drafter configured on pack that cannot verify", detail),
        error.ConfigFileNotFound => withDetail(.failed, "config.json not found", detail),
        error.ConfigReadFailed => withDetail(.failed, "config.json or generation_config.json exists but cannot be read", detail),
        error.PleTableDigestMismatch => withDetail(.unsupported, "PLE table manifest ple_ngram_table.json is missing or its SHA-256 disagrees with config.json", detail),
        error.WeightsUnreadable => withDetail(.failed, "the model weights exist but cannot be read", detail),
        error.WeightFileChanged => withDetail(.failed, "a weight file changed while the model was loading; the log names it", detail),
        error.UnsafeShardName => withDetail(.unsupported, "model.safetensors.index.json names a shard outside the model folder", detail),
        error.TokenizerFileNotFound => withDetail(.failed, "neither tokenizer.json nor tiktoken.model found", detail),
        error.MalformedRanks => withDetail(.failed, "malformed tiktoken.model: each line must be a base64 token and its rank, and the ranks must count up from 0", detail),
        error.TokenizerReadFailed, error.TokenizerConfigReadFailed, error.ChatTemplateReadFailed => withDetail(.failed, "failed to read tokenizer/template metadata", detail),
        error.InvalidOptionsJson => withDetail(.failed, "malformed json", detail),
        error.InvalidConcurrency => withDetail(.unsupported, "qwen4 max_concurrent exceeds supported limit", detail),
        error.InvalidConfig => withDetail(.unsupported, "qwen4 invalid context or max_concurrent setting for KV ledger", detail),
        error.UnsupportedGgmlType => withDetail(.unsupported, "qwen4 GGUF tensor quantization type is unsupported", detail),
        error.InvalidTensorDims => withDetail(.unsupported, "qwen4 GGUF tensor dimensions are invalid", detail),
        error.UnalignedBlockShape => withDetail(.unsupported, "qwen4 GGUF tensor block shape is unaligned", detail),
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

/// For an error of `RdnaExecutor`, which keeps the reason itself.
fn verdictFromRdnaPlan(err: anyerror) Verdict {
    var refusal: model_weights.Refusal = .{};
    const why = rdna_exec.lastRefusal();
    if (why.len > 0) refusal.setFmt("{s}", .{why});
    return verdictFromRdnaError(err, &refusal);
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

/// Pure RDNA prefill chunk selector shared by `load_bytes`, `open`, and host unit tests:
/// explicit non-zero `requested` is clamped to `maxPrefillChunkForChip(chip)`; auto (`null`)
/// delegates to `load_policy.choose` using `MemoryLimit.of(memory_budget, device_limit)`.
fn resolveRdnaPrefillChunkForChipWithPlanner(
    chip: routes_mod.rdna.TargetChip,
    ctx_win: u32,
    requested: ?u32,
    memory_budget: u64,
    device_limit: u64,
    ctx: anytype,
    comptime planFn: fn (@TypeOf(ctx), u32) anyerror!u64,
) !u32 {
    const max_c = routes_mod.rdna.maxPrefillChunkForChip(chip);
    const chunks = routes_mod.rdna.prefillChunksForChip(chip);
    const base = @min(route_mod.resolvePrefillChunk(requested, ctx_win), max_c);
    if (requested != null) return base;
    var costs: [routes_mod.rdna.PREFILL_CHUNKS_GFX1151.len]load_policy.ChunkCost = undefined;
    var n: usize = 0;
    for (chunks) |size| {
        const chunk = @min(route_mod.resolvePrefillChunk(size, ctx_win), max_c);
        if (n > 0 and chunk <= costs[n - 1].chunk) continue;
        costs[n].chunk = chunk;
        n += 1;
    }
    if (n == 1) return costs[0].chunk; // Nothing to choose, so the pack is not read here.
    for (costs[0..n]) |*c| {
        const need: load_policy.Need = .{ .gpu = try planFn(ctx, c.chunk) };
        c.in_memory = need;
        c.on_disk = need;
    }
    return load_policy.choose(.{
        .ple_mode = .resident,
        .table_bytes = 0,
        .chunks = costs[0..n],
        .gpu_limit = .of(memory_budget, device_limit),
    }).chunk;
}

/// Single-owner RDNA prefill chunk resolver shared by `load_bytes` and `open`: with `prefill_chunk == null` (auto `0`)
/// `load_policy.choose` picks from the active chip's chunk ladder using `MemoryLimit.of(memory_budget, device_limit)`.
fn resolveRdnaPrefillChunkForChip(
    alloc: std.mem.Allocator,
    chip: routes_mod.rdna.TargetChip,
    model_dir: []const u8,
    cfg: config_mod.Config,
    ple_ngram: ?@import("shared/ple_hash.zig").NgramHash,
    ctx_win: u32,
    requested: ?u32,
    conc: u32,
    draft_model: ?[]const u8,
    drafter_window: ?u32,
    repack_dense_q4: bool,
    memory_budget: u64,
    device_limit: u64,
) !u32 {
    const Probe = struct {
        alloc: std.mem.Allocator,
        model_dir: []const u8,
        cfg: config_mod.Config,
        ple_ngram: ?@import("shared/ple_hash.zig").NgramHash,
        ctx_win: u32,
        conc: u32,
        draft_model: ?[]const u8,
        drafter_window: ?u32,
        repack_dense_q4: bool,
        fn loadBytes(p: @This(), chunk: u32) !u64 {
            return rdna_exec.RdnaExecutor.planLoadBytesWithDrafterWindow(
                p.alloc,
                p.model_dir,
                p.cfg,
                p.ple_ngram,
                p.ctx_win,
                chunk,
                p.conc,
                p.draft_model,
                p.drafter_window,
                p.repack_dense_q4,
            );
        }
    };
    return resolveRdnaPrefillChunkForChipWithPlanner(
        chip,
        ctx_win,
        requested,
        memory_budget,
        device_limit,
        Probe{
            .alloc = alloc,
            .model_dir = model_dir,
            .cfg = cfg,
            .ple_ngram = ple_ngram,
            .ctx_win = ctx_win,
            .conc = conc,
            .draft_model = draft_model,
            .drafter_window = drafter_window,
            .repack_dense_q4 = repack_dense_q4,
        },
        Probe.loadBytes,
    );
}

/// Everything that `open` checks and reads before it needs a GPU device: the options, the config files, the route and the
/// tokenizer files. `load_bytes` runs it too, so both refuse the same calls and the same packs with the same text (#418).
fn openHostPart(alloc: std.mem.Allocator, o: *const Open, clamp_to_route_max: bool, cfg_diag: *pack_config.PackConfigDiag, out_verdict: *Verdict) !engine_mod.Engine {
    var refusal: model_weights.Refusal = .{};
    if (std.mem.trim(u8, o.settings_json.slice(), " \t\r\n").len > 0) {
        out_verdict.* = Verdict.refuse(.unsupported, "qwen4: reserved settings_json must be empty");
        return error.UnsupportedSettings;
    }
    // `Engine.openFromDirWithDiag` parses the options again. Only this call says which option is wrong.
    var opt_diag: route_mod.options_schema.OptionsDiagnostic = .{};
    var opts = route_mod.parseOptionsJsonWithDiag(alloc, o.options_json.slice(), &opt_diag) catch |err| {
        if (opt_diag.message().len > 0) refusal.setFmt("{s}", .{opt_diag.message()});
        out_verdict.* = verdictFromOpenError(err, &refusal);
        return err;
    };
    opts.deinit(alloc);
    const backend = gpu_device.probeBackendKind(&refusal) catch |err| {
        out_verdict.* = verdictFromOpenError(err, &refusal);
        return err;
    };
    return engine_mod.Engine.openFromDirWithDiag(alloc, .{
        .model_dir = o.model_dir.slice(),
        .host_config_json = o.config_json.slice(),
        .options_json = o.options_json.slice(),
        .context_window = o.context,
        .max_concurrent = @max(o.max_concurrent, 1),
        .backend = backend,
        .clamp_to_route_max_concurrent = clamp_to_route_max,
    }, cfg_diag) catch |err| {
        if (cfg_diag.refusal().len > 0) refusal.setFmt("{s}", .{cfg_diag.refusal()});
        out_verdict.* = verdictFromOpenError(err, &refusal);
        return err;
    };
}

const CudaDevicePlanFacts = struct {
    limit_bytes: u64 = 0,
    ceiling: ?u64 = null,
    shared_memory: bool = false,
    arch_buf: [16]u8 = @splat(0),
    arch_len: usize = 0,

    fn archTag(self: *const CudaDevicePlanFacts) ?[]const u8 {
        return if (self.arch_len > 0) self.arch_buf[0..self.arch_len] else null;
    }
};

fn resolveCudaDeviceFacts(memory_budget: u64, refusal: *model_weights.Refusal) !CudaDevicePlanFacts {
    var facts: CudaDevicePlanFacts = .{ .limit_bytes = memory_budget };
    if (gpu_device.isHostTestWithoutGpu()) return facts;
    var dev = (try gpu_device.openCudaDevice(refusal)) orelse return facts;
    defer dev.deinit();
    facts.shared_memory = dev.info.has_unified_memory;
    const dev_lim = gpu_device.memoryLimitBytes(dev);
    if (dev_lim > 0) facts.ceiling = dev_lim;
    if (facts.limit_bytes == 0) facts.limit_bytes = dev_lim;
    const arch = dev.info.arch_name_buf[0..dev.info.arch_name_len];
    const trimmed = std.mem.trimEnd(u8, arch, "a");
    if (std.mem.startsWith(u8, trimmed, "sm_") and trimmed.len <= facts.arch_buf.len) {
        @memcpy(facts.arch_buf[0..trimmed.len], trimmed);
        facts.arch_len = trimmed.len;
    }
    return facts;
}

/// Test-only fake CUDA driver fixture allowing host unit tests in `vtable.zig` and
/// `engine_entry.zig` to open a real `CudaGpu` + `CudaExecutor` (and optional `MtpDrafter`)
/// backed by `qs.backend.cuda.test_driver` without physical NVIDIA hardware.
pub const FakeCudaTestEnv = if (@import("builtin").is_test and has_cuda_runtime) struct {
    pub const Hook = struct {
        model_path: []const u8,
        cubin_dir: []const u8,
        facts: *qs.DeviceFacts,
        with_mtp: bool,
    };
    pub var active: ?Hook = null;

    fixture: cuda_exec.TestCubinFixture,
    model_path: []u8,
    facts: *qs.DeviceFacts,

    pub fn init(gpa: std.mem.Allocator, tmp: *std.testing.TmpDir, with_mtp: bool) !FakeCudaTestEnv {
        const io = std.Io.Threaded.global_single_threaded.io();
        var fixture = try cuda_exec.TestCubinFixture.init(gpa, tmp);
        errdefer fixture.deinit(gpa);

        const basalt_mod = @import("shared/basalt_pack.zig");
        const file_len: i64 = @intCast(4096 + if (with_mtp) cuda_exec.N_EXPERT * basalt_mod.QWEN4_MTP_Q2_BLOB_BYTES else 4096);
        {
            var cf = try tmp.dir.createFile(io, "tiny.basalt", .{ .truncate = true });
            defer cf.close(io);
            if (std.c.ftruncate(cf.handle, file_len) != 0) return error.WeightsUnreadable;
        }
        const model_path = try std.fs.path.join(gpa, &.{ fixture.dir_path, "tiny.basalt" });
        errdefer gpa.free(model_path);

        cuda_exec.Kernels.CubinCache.test_override_manifest = fixture.manifest_text;
        errdefer cuda_exec.Kernels.CubinCache.test_override_manifest = null;

        qs.backend.cuda.test_driver.install();
        errdefer qs.backend.cuda.test_driver.uninstall();
        qs.backend.cuda.test_driver.setDeviceProps(12, 0, 170, 64 << 30, 64 << 30);

        const facts = try cuda_exec.initTestCudaFacts(gpa);
        errdefer qs.device_facts.deinitForTest(facts);

        active = .{
            .model_path = model_path,
            .cubin_dir = fixture.dir_path,
            .facts = facts,
            .with_mtp = with_mtp,
        };
        return .{
            .fixture = fixture,
            .model_path = model_path,
            .facts = facts,
        };
    }

    pub fn deinit(self: *FakeCudaTestEnv, gpa: std.mem.Allocator) void {
        active = null;
        qs.backend.cuda.test_driver.expectAllFreed() catch unreachable;
        qs.device_facts.deinitForTest(self.facts);
        qs.backend.cuda.test_driver.uninstall();
        cuda_exec.Kernels.CubinCache.test_override_manifest = null;
        gpa.free(self.model_path);
        self.fixture.deinit(gpa);
    }
} else void;

/// Single-owner CUDA open & `load_bytes` capability/option contract.
/// Every option that CUDA (`route=cuda`) does not serve fails closed here with a named refusal so
/// `load_bytes` and `open` report identical verdicts.
fn validateCudaOpenOptions(eng: *const engine_mod.Engine, refusal: *model_weights.Refusal) !u32 {
    if (eng.cfg.pack_format == .hint8 and !routes_mod.cuda.isServedCudaHintPack(eng.cfg)) {
        refusal.setFmt(
            "qwen4[cuda]: unsupported HINT pack (trunk={s}, expert={s}, ple={s}, hint4l={}); CUDA only serves the six HINT2-8 P4 packs (HINT8-E6/E5/E4-P4, HINT6-E4-P4, HINT5-E3-P4, HINT4-E2-P4)",
            .{
                eng.cfg.hint8.trunk_format.jsonName(),
                eng.cfg.hint8.expert_format.jsonName(),
                eng.cfg.ple_ngram_quant.jsonName(),
                eng.cfg.hint8.is_hint4l_experts,
            },
        );
        return error.RoutePackMismatch;
    }
    if (eng.max_concurrent > routes_mod.cuda.MAX_CONCURRENT_SLOTS) {
        refusal.setFmt("qwen4[cuda]: max_concurrent={d} exceeds {d}", .{ eng.max_concurrent, routes_mod.cuda.MAX_CONCURRENT_SLOTS });
        return error.InvalidConcurrency;
    }
    if (eng.draft_model) |dm| {
        refusal.setFmt("qwen4[cuda]: external draft_model '{s}' is unsupported on cuda (built-in MTP is used automatically)", .{dm});
        return error.InvalidDraftModelValue;
    }
    if (eng.prefill_interleave != .burst) {
        refusal.setFmt("qwen4[cuda]: prefill_interleave='{s}' is unsupported on cuda (only 'burst' is supported)", .{@tagName(eng.prefill_interleave)});
        return error.InvalidPrefillInterleaveValue;
    }
    return routes_mod.cuda.resolveDrafterWindow(eng.drafter_window, eng.context_window) catch |err| {
        if (err == error.InvalidDrafterWindowValue) {
            var win_buf: [160]u8 = undefined;
            const min_w: u32 = @min(routes_mod.cuda.MTP_MIN_DRAFTER_WINDOW, @max(eng.context_window, 1));
            refusal.setFmt("{s}", .{route_mod.formatDrafterWindowTooSmall(&win_buf, eng.drafter_window orelse 0, min_w)});
        }
        return err;
    };
}

fn resolveCudaPlanParams(
    eng: *const engine_mod.Engine,
    memory_budget: u64,
    refusal: *model_weights.Refusal,
) !struct { chunk: u32, drafter_window: u32, shared_memory: bool } {
    const eff_win = try validateCudaOpenOptions(eng, refusal);
    const facts = try resolveCudaDeviceFacts(memory_budget, refusal);
    const chunk = try routes_mod.cuda.chooseAutoPrefillChunkExact(
        eng.cfg,
        eng.basalt_sections,
        eng.context_window,
        eng.prefill_chunk_requested,
        eng.max_concurrent,
        eng.cfg.num_nextn_predict_layers > 0,
        eff_win,
        facts.limit_bytes,
        facts.shared_memory,
    );
    return .{ .chunk = chunk, .drafter_window = eff_win, .shared_memory = facts.shared_memory };
}

fn resolveRdnaPrefillChunk(
    alloc: std.mem.Allocator,
    model_dir: []const u8,
    cfg: config_mod.Config,
    ple_ngram: ?@import("shared/ple_hash.zig").NgramHash,
    ctx_win: u32,
    requested: ?u32,
    conc: u32,
    draft_model: ?[]const u8,
    drafter_window: ?u32,
    repack_dense_q4: bool,
    memory_budget: u64,
) !u32 {
    const dev = rdna_exec.RdnaExecutor.probeHostDevice(alloc);
    return resolveRdnaPrefillChunkForChip(alloc, dev.chip, model_dir, cfg, ple_ngram, ctx_win, requested, conc, draft_model, drafter_window, repack_dense_q4, memory_budget, dev.device_limit);
}

fn loadBytesImpl(o: *const Open, clamp_to_route_max: bool, bytes: *u64) Verdict {
    var refusal: model_weights.Refusal = .{};
    const alloc = std.heap.page_allocator;
    const model_dir = o.model_dir.slice();
    // `open` comes after it and logs the same lines.
    var cfg_diag: pack_config.PackConfigDiag = .{ .emit_logs = false };
    var verdict: Verdict = Verdict.ok;
    var eng = openHostPart(alloc, o, clamp_to_route_max, &cfg_diag, &verdict) catch return verdict;
    defer eng.close();
    const cfg = eng.cfg;
    const active = eng.active_route;
    const ctx_win = eng.context_window;
    const conc: u32 = eng.max_concurrent;

    if (active == .cuda) {
        _ = routes_mod.validateAndSummarizeRoute(active, cfg) catch |err| {
            return verdictFromOpenError(err, &refusal);
        };
        _ = validateCudaOpenOptions(&eng, &refusal) catch |err| {
            return verdictFromOpenError(err, &refusal);
        };
        if (cfg.pack_format == .hint8) {
            const facts = resolveCudaDeviceFacts(o.memory_budget, &refusal) catch |err| {
                return verdictFromOpenError(err, &refusal);
            };
            const pack_spec = routes_mod.cuda.HintV2PackSpec.fromConfig(cfg);
            var min_p: memory_plan.MemoryPlan = undefined;
            const planned = routes_mod.cuda.planCudaHintMemoryWithSpec(
                cfg,
                pack_spec,
                ctx_win,
                conc,
                facts.shared_memory,
                memory_plan.quickplan.budgetFromOpen(o.memory_budget),
                facts.ceiling,
                null,
                null,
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
        const params = resolveCudaPlanParams(&eng, o.memory_budget, &refusal) catch |err| {
            return verdictFromOpenError(err, &refusal);
        };
        const basalt_path = CudaGpu.findBasaltFile(alloc, model_dir) catch |err| {
            return verdictFromOpenError(err, &refusal);
        };
        if (basalt_path) |bp| {
            defer alloc.free(bp);
            const plan = routes_mod.cuda.buildMemoryPlanExact(
                cfg,
                eng.basalt_sections,
                ctx_win,
                conc,
                cfg.num_nextn_predict_layers > 0,
                params.chunk,
                params.drafter_window,
                params.shared_memory,
            ) catch |err| {
                return verdictFromOpenError(err, &refusal);
            };
            bytes.* = plan.loadBytes();
            return Verdict.ok;
        }
        return sizeUnknown();
    }

    // Single-owner RDNA GGUF byte plan (#69): validate config + GGUF weights and compute exact
    // device weight + slot state + scratch + logits bytes matching `RdnaExecutor.init`.
    if (active == .rdna_gguf) {
        _ = rdna_exec.validateConcurrency(conc) catch |err| {
            return verdictFromRdnaError(err, &refusal);
        };
        const has_gguf = model_dir.len > 0 and (gguf_weights.probeGgufWeights(alloc, model_dir) catch |err| {
            return verdictFromOpenError(err, &refusal);
        });
        if (has_gguf) {
            const chunk = resolveRdnaPrefillChunk(alloc, model_dir, cfg, eng.ple_ngram, ctx_win, eng.prefill_chunk_requested, conc, eng.draft_model, eng.drafter_window, eng.decode_precision == .q4_0, o.memory_budget) catch |err| {
                return verdictFromRdnaPlan(err);
            };
            bytes.* = rdna_exec.RdnaExecutor.planLoadBytesWithDrafterWindow(alloc, model_dir, cfg, eng.ple_ngram, ctx_win, chunk, conc, eng.draft_model, eng.drafter_window, eng.decode_precision == .q4_0) catch |err| {
                return verdictFromRdnaPlan(err);
            };
            return Verdict.ok;
        }
        return sizeUnknown();
    }

    // Single-owner RDNA HINT2–8 byte plan: matches `RdnaHintExecutor.init` byte-for-byte via `load_policy.choose`.
    if (active == .rdna_hint) {
        if (eng.draft_model) |dm| {
            refusal.setFmt("qwen4[rdna_hint]: external draft_model '{s}' is unsupported on rdna_hint (built-in MTP=3 is used automatically)", .{dm});
            return Verdict.named(.unsupported, refusal.slice());
        }
        if (eng.drafter_window) |w| if (w != 0) {
            refusal.setFmt("qwen4[rdna_hint]: drafter_window={d} applies to DFlash-2 drafters only (unsupported with MTP)", .{w});
            return Verdict.named(.unsupported, refusal.slice());
        };
        const has_st = model_dir.len > 0 and (checkpoint_loader.probeSafetensorsWeights(alloc, model_dir) catch |err| {
            return verdictFromOpenError(err, &refusal);
        });
        if (has_st) {
            const plan = rdna_hint_exec.RdnaHintExecutor.planLoadChoice(alloc, model_dir, cfg, eng.ple_mode, eng.ple_cache_mb, ctx_win, eng.prefill_chunk_requested, conc, o.memory_budget, &refusal) catch |err| {
                return verdictFromOpenError(err, &refusal);
            };
            bytes.* = plan.load_bytes;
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
        // The caller compares the bytes with its budget. So this is the plan that `open` builds with that budget, or the
        // smallest one if none fits: then the caller refuses, not this call.
        const plan_ctx: u32 = if (eng.context_requested == 0) 0 else ctx_win;
        var fitted = metal_exec.MetalExecutor.planFitting(
            alloc,
            model_dir,
            cfg,
            active,
            eng.ple_mode,
            eng.ple_cache_mb,
            plan_ctx,
            eng.prefill_chunk_requested,
            eng.prefill_router,
            eng.prompt_reuse,
            conc,
            o.memory_budget,
            device_limit,
            if (eng.ple_ngram) |*nh| nh else null,
            dev_profile,
            true, // openDefaultDevice refuses a GPU without neural accelerators
            eng.draft_model,
            eng.drafter_window,
            &refusal,
        ) catch |err| {
            return verdictFromOpenError(err, &refusal);
        };
        defer fitted.plan.deinit();
        bytes.* = fitted.plan.memory.loadBytes();
        return Verdict.ok;
    }

    if (model_dir.len == 0) return sizeUnknown();
    refusal.setFmt(checkpoint_loader.NO_WEIGHTS, .{model_dir});
    return verdictFromOpenError(error.ModelHasNoWeights, &refusal);
}

/// `load_bytes` for a folder without weights: only the weights say how large the model is.
fn sizeUnknown() Verdict {
    return Verdict.refuse(.failed, "the model folder has no weights, so its memory size is unknown");
}

fn cContextFor(o: *const Open, out: *u32) callconv(.c) Verdict {
    var refusal: model_weights.Refusal = .{};
    const alloc = std.heap.page_allocator;
    var cfg_diag: pack_config.PackConfigDiag = .{ .emit_logs = false };
    var loaded = pack_config.loadPackConfig(alloc, o.model_dir.slice(), o.config_json.slice(), &cfg_diag) catch |err| {
        if (cfg_diag.refusal().len > 0) refusal.setFmt("{s}", .{cfg_diag.refusal()});
        return verdictFromOpenError(err, &refusal);
    };
    defer loaded.deinit(alloc);
    if (o.context == 0 and o.model_dir.slice().len > 0) {
        const model_dir = o.model_dir.slice();
        const has_weights = checkpoint_loader.probeSafetensorsWeights(alloc, model_dir) catch false;
        if (has_weights) {
            var host_verdict: Verdict = Verdict.ok;
            var host_diag: pack_config.PackConfigDiag = .{ .emit_logs = false };
            if (openHostPart(alloc, o, true, &host_diag, &host_verdict)) |eng_val| {
                var eng = eng_val;
                defer eng.close();
                if (eng.active_route != .rdna_gguf and eng.active_route != .rdna_hint) {
                    var dev_profile: ?turbonax_nax_bf16.affine_matmul.DeviceProfile = null;
                    var device_limit: u64 = 0;
                    if (gpu_device.openDefaultDevice(&refusal) catch null) |dev_val| {
                        var dev = dev_val;
                        defer dev.deinit();
                        dev_profile = .fromDevice(&dev);
                        device_limit = gpu_device.memoryLimitBytes(dev);
                    }
                    if (metal_exec.MetalExecutor.planFitting(
                        alloc,
                        model_dir,
                        eng.cfg,
                        eng.active_route,
                        eng.ple_mode,
                        eng.ple_cache_mb,
                        0,
                        eng.prefill_chunk_requested,
                        eng.prefill_router,
                        eng.prompt_reuse,
                        eng.max_concurrent,
                        o.memory_budget,
                        device_limit,
                        if (eng.ple_ngram) |*nh| nh else null,
                        dev_profile,
                        true,
                        eng.draft_model,
                        eng.drafter_window,
                        null,
                    )) |fitted| {
                        var plan = fitted.plan;
                        defer plan.deinit();
                        out.* = plan.context_window;
                        return Verdict.ok;
                    } else |_| {}
                }
            } else |_| {}
        }
    }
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
    const gpu_sl = if (h.gpu) |*g| g.slotStateConstPtr(slot) else null;
    const gpu_kv: ?u32 = if (gpu_sl) |sl| sl.kv_pos else null;
    const gpu_gdn: ?[128]u1 = if (gpu_sl) |sl| sl.gdn_buf_idx else null;
    return .{
        .seq_len = h.slotSeqLen(slot),
        .usable = h.slotUsable(slot),
        .kv_pos = gpu_kv,
        .gdn_buf_idx = gpu_gdn,
    };
}

/// Test-only helper that transitions `slot`'s Ledger sequence to `.failed`, simulating a mid-step
/// failure so tests can verify that only `rewind_slot(0)` or `free_slot` is accepted afterwards.
pub fn poisonSlotForTest(model: *anyopaque, slot: u32) quickcache.Error!void {
    const h: *Handle = @ptrCast(@alignCast(model));
    _ = try h.resolveSeq(slot);
    h.poisonSlot(slot);
}

/// Test-only helper that advances a config-only slot by `delta` tokens through the single-owner
/// `Ledger.bind` + `Ledger.complete(.ok)` transition so tests can exercise `rewind_slot` on a non-zero slot.
pub fn advanceSlotForTest(model: *anyopaque, slot: u32, delta: u32) quickcache.Error!u32 {
    const h: *Handle = @ptrCast(@alignCast(model));
    const seq = try h.resolveSeq(slot);
    const toks = try h.allocator.alloc(i32, delta);
    defer h.allocator.free(toks);
    @memset(toks, 1);
    const items = [_]quickcache.BindItem{.{ .seq = seq, .append = delta, .tokens = toks }};
    const lease = try h.engine.ledger.bind(LEDGER_QUEUE_ID, &items, .{});
    try h.engine.ledger.complete(lease, .ok);
    return h.engine.ledger.seqLen(seq);
}

fn verdictFromLedgerError(err: quickcache.Error) Verdict {
    return switch (err) {
        error.PoolExhausted, error.OutOfPages => Verdict.refuse(.busy, "no free qwen4 slots"),
        error.SequenceTooLong => Verdict.refuse(.failed, "qwen4 slot context overflow"),
        error.DuplicateSequence => Verdict.refuse(.failed, "decode_step duplicate slot in batch"),
        error.InvalidRewind => Verdict.refuse(.failed, "invalid qwen4 rewind length"),
        error.InvalidState => Verdict.refuse(.failed, "qwen4 slot unusable after failed step; rewind to 0 or free_slot"),
        error.ActiveLease => Verdict.refuse(.failed, "qwen4 slot has an active step in flight"),
        error.WrongThread => Verdict.refuse(.failed, "qwen4 vtable calls must run on the opening thread (wrong Ledger owner thread)"),
        error.OutOfMemory => Verdict.refuse(.failed, "out of memory"),
        else => Verdict.refuse(.failed, "invalid qwen4 slot"),
    };
}

fn executorSlotPos(h: *const Handle, slot: u32) ?u32 {
    if (h.gpu) |*g| return if (g.slotStateConstPtr(slot)) |sl| sl.kv_pos else null;
    if (h.rdna_gpu) |*r| return if (slot < r.slots.len) r.slots[slot].pos else null;
    if (h.rdna_hint) |*rh| return if (slot < rh.slots.len) rh.slots[slot].pos else null;
    if (h.cuda_gpu) |*c| return c.slotPos(slot);
    if (h.cuda_hint_gpu) |*ch| return ch.slotPos(slot);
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
        if (h.cuda_hint_gpu) |*ch| return ch.memory.loadBytes();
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
    return if (h.gpu) |*g| g.maxDraftTokens() else if (h.rdna_gpu) |*r| r.maxDraftTokens() else if (h.rdna_hint) |*rh| rh.maxDraftTokens() else if (h.cuda_gpu) |*c| c.maxDraftTokens() else if (h.cuda_hint_gpu) |*ch| ch.maxDraftTokens() else 0;
}

/// Pure route/backend predicate for fused in-CB GPU Top-K decode (`decodeStepTopK`).
/// Supported on Metal (`hint8`, `oq4e`) when `has_metal_gpu` is bound AND on AMD RDNA
/// (`rdna_gguf`, via `k_qsa_samp_topk`) when `has_rdna_gpu` is bound.
pub fn supportsGpuTopKFor(has_metal_gpu: bool, has_rdna_gpu: bool, active_route: route_mod.ActiveRoute) bool {
    const is_rdna = active_route == .rdna_gguf or active_route == .rdna_hint;
    return (has_metal_gpu and !is_rdna and active_route != .cuda) or (has_rdna_gpu and is_rdna);
}

/// True when the active route supports fused in-CB GPU Top-K decode (`decodeStepTopK`).
pub fn supportsGpuTopK(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return supportsGpuTopKFor(h.gpu != null, h.rdna_gpu != null or h.rdna_hint != null, h.engine.active_route) or
        (h.cuda_gpu != null and h.engine.active_route == .cuda) or
        h.cuda_hint_gpu != null;
}

/// Pure route/backend predicate for Metal stochastic speculative tree verify Top-K
/// (`verifySpeculativeTreeTopK`). Never enabled for `.rdna_gguf`, `.rdna_hint`, or `.cuda` even when a GPU is bound.
pub fn supportsGpuTopKTreeFor(has_metal_gpu: bool, has_rdna_gpu: bool, active_route: route_mod.ActiveRoute) bool {
    _ = has_rdna_gpu;
    return has_metal_gpu and active_route != .rdna_gguf and active_route != .rdna_hint and active_route != .cuda;
}

/// True when the active handle owns a live CUDA SM120/SM121 executor (`.cuda` route).
pub fn usesCudaExecutor(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return (h.cuda_gpu != null and h.engine.active_route == .cuda) or h.cuda_hint_gpu != null;
}

/// True when the active route supports Metal stochastic speculative tree verify Top-K (`verifySpeculativeTreeTopK`).
pub fn supportsGpuTopKTree(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return supportsGpuTopKTreeFor(h.gpu != null, h.rdna_gpu != null or h.rdna_hint != null, h.engine.active_route);
}

pub fn usesCachedPle(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.usesCachedPle();
    if (h.rdna_hint) |*rh| return rh.weights.ple_disk != null;
    if (h.cuda_gpu) |*c| return std.mem.eql(u8, c.pleModeName(), "cached");
    if (h.cuda_hint_gpu) |*ch| return std.mem.eql(u8, ch.pleModeName(), "cached");
    return false;
}

pub fn pleCacheStats(model: *anyopaque) ple_storage.PleCacheStats {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| return g.pleCacheStats();
    if (h.rdna_hint) |*rh| return if (rh.weights.ple_disk) |pd| pd.cacheStats() else .{};
    if (h.cuda_gpu) |*c| return c.pleCacheStats();
    if (h.cuda_hint_gpu) |*ch| return ch.pleCacheStats();
    return .{};
}

/// The GPU time of the last step, for the round summary.
pub fn lastStepGpuMs(model: *anyopaque) f64 {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return 0;
    return if (gpu.last_receipt) |r| r.gpu_elapsed_ms else 0;
}

/// Returns true iff this opened handle can emit per-token prefill logits (`runPrefillAllLogits` / `prefillAllLogits`).
/// Multi-slot CUDA (`max_concurrent > 1`) runs `runCudaBatchedWorker`, which does not serve
/// all-rows prompt logprobs / `prompt_logits_dump`; single-slot CUDA (`max_concurrent == 1`) runs
/// the trunk worker and supports them.
pub fn supportsPromptLogprobs(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (supportsCudaBatchedServe(model)) return false;
    return h.gpu != null or h.rdna_gpu != null or h.rdna_hint != null or h.cuda_gpu != null or h.cuda_hint_gpu != null;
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
        .step_work = .init(alloc),
        .turn = .init(alloc),
    };
}

const MISSING_DRAFT_STARTUP_NOTE = " (answers slower; hf download " ++ load_policy.PINNED_DFLASH2_REPO;

fn logMissingDraftModel(o: *const Open, path: []const u8) void {
    var dm_log_buf: [512]u8 = undefined;
    const dm_log = config_refusal.printCut(
        &dm_log_buf,
        "qwen4: draft model not found ({s}); answers will be slower without it. Download with: hf download " ++ load_policy.PINNED_DFLASH2_REPO ++ " --revision " ++ load_policy.PINNED_DFLASH2_REV ++ " --local-dir {s}",
        .{ path, path },
    );
    const log_msg = LogMsg.from(1, dm_log);
    o.host.log(o.host.ctx, &log_msg);
}

fn cOpen(o: *const Open, out_info: *QsModelInfo, out_verdict: *Verdict) callconv(.c) ?*anyopaque {
    const handle = openHandleWithAllocator(std.heap.smp_allocator, o, false, out_info, out_verdict) catch return null;
    return @ptrCast(handle);
}

/// Served `engine_entry` entry point: resolves the route once through `route.resolveRoute` and
/// clamps concurrency to `ActiveRoute.maxConcurrent()` without any pre-open route guessing.
pub fn openForServe(o: *const Open, out_info: *QsModelInfo, out_verdict: *Verdict) ?*anyopaque {
    const handle = openHandleWithAllocator(std.heap.smp_allocator, o, true, out_info, out_verdict) catch return null;
    return @ptrCast(handle);
}

fn openHandleWithAllocator(alloc: std.mem.Allocator, o: *const Open, clamp_to_route_max: bool, out_info: *QsModelInfo, out_verdict: *Verdict) !*Handle {
    var refusal: model_weights.Refusal = .{};
    var cfg_diag: pack_config.PackConfigDiag = .{};
    const eng = openHostPart(alloc, o, clamp_to_route_max, &cfg_diag, out_verdict) catch |err| {
        var msg_buf: [512]u8 = undefined;
        const log_msg = LogMsg.from(2, config_refusal.printCut(&msg_buf, "qwen4 open failed: {s}", .{out_verdict.whySlice()}));
        o.host.log(o.host.ctx, &log_msg);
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
            if (e.active_route == .rdna_gguf or e.active_route == .rdna_hint or e.active_route == .cuda) return null;
            const has_weights = checkpoint_loader.probeSafetensorsWeights(self.alloc, self.o.model_dir.slice()) catch |err| {
                self.out_verdict.* = verdictFromOpenError(err, self.refusal);
                return err;
            };
            if (!has_weights) {
                if (gpu_device.isHostTestWithoutGpu()) return null;
                self.refusal.setFmt(checkpoint_loader.NO_WEIGHTS, .{self.o.model_dir.slice()});
                self.out_verdict.* = verdictFromOpenError(error.ModelHasNoWeights, self.refusal);
                return error.ModelHasNoWeights;
            }
            const ple_mut = if (e.ple_ngram) |*p| p else null;
            const plan_ctx: u32 = if (e.context_requested == 0) 0 else e.context_window;
            const gpu = metal_exec.MetalExecutor.initWithDrafterWindow(
                self.alloc,
                self.o.model_dir.slice(),
                e.cfg,
                e.active_route,
                e.ple_mode,
                e.ple_cache_mb,
                plan_ctx,
                e.prefill_chunk_requested,
                e.prefill_router,
                e.prompt_reuse,
                e.max_concurrent,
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
            e.context_window = gpu.context_window;
            e.prefill_chunk = gpu.prefill_chunk;
            var gpu_mut = gpu;
            errdefer gpu_mut.deinit();
            e.reconfigureLedger(gpu_mut.memory_contract.num_pages, gpu_mut.memory_contract.bytes_per_page) catch |err| {
                self.out_verdict.* = verdictFromOpenError(err, self.refusal);
                return err;
            };
            return gpu_mut;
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
        if (handle.rdna_hint) |*rh| rh.deinit();
        if (handle.cuda_gpu) |*c| c.deinit();
        if (handle.cuda_hint_gpu) |*ch| ch.deinit();
        if (handle.rdna_gpu) |*r| r.deinit();
        if (handle.gpu) |*g| g.deinit();
        alloc.free(handle.last_plain_greedy_out);
        if (handle.slot_poisoned.len > 0) alloc.free(handle.slot_poisoned);
        if (handle.gpu_to_seq.len > 0) alloc.free(handle.gpu_to_seq);
        handle.step_work.deinit();
        handle.token_scratch.deinit(alloc);
        handle.turn.deinit();
        handle.engine.close();
        alloc.destroy(handle);
    }
    handle.gpu_to_seq = alloc.alloc(?quickcache.SeqHandle, handle.engine.max_concurrent) catch {
        out_verdict.* = Verdict.refuse(.failed, "out of memory");
        return error.OutOfMemory;
    };
    @memset(handle.gpu_to_seq, null);
    handle.slot_poisoned = alloc.alloc(bool, handle.engine.max_concurrent) catch {
        out_verdict.* = Verdict.refuse(.failed, "out of memory");
        return error.OutOfMemory;
    };
    @memset(handle.slot_poisoned, false);
    handle.last_plain_greedy_out = alloc.alloc(u32, handle.engine.max_concurrent) catch {
        out_verdict.* = Verdict.refuse(.failed, "out of memory");
        return error.OutOfMemory;
    };
    @memset(handle.last_plain_greedy_out, 0);
    if (handle.gpu) |*g| {
        if (model_weights.missingMtpLine(&g.weights, handle.engine.cfg)) |line| {
            const log_msg = LogMsg.from(1, line);
            o.host.log(o.host.ctx, &log_msg);
        }
        if (g.context_choice.auto) {
            var ctx_log_buf: [512]u8 = undefined;
            const ctx_log = config_refusal.printCut(&ctx_log_buf, "qwen4: {f}", .{g.context_choice});
            const log_msg = LogMsg.from(0, ctx_log);
            o.host.log(o.host.ctx, &log_msg);
        }
        if (g.ple_mode == .cached and g.ple_table_bytes > 0) {
            if (g.ple_choice) |pc| {
                var ple_log_buf: [512]u8 = undefined;
                const ple_log = config_refusal.printCut(&ple_log_buf, "qwen4: {f}", .{pc});
                const log_msg = LogMsg.from(1, ple_log);
                o.host.log(o.host.ctx, &log_msg);
            }
        }
        if (g.dflash2_missing_path) |mp| {
            logMissingDraftModel(o, mp);
        }
    }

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
            handle.engine.max_concurrent,
            handle.engine.draft_model,
            handle.engine.drafter_window,
            handle.engine.decode_precision == .q4_0,
            o.memory_budget,
        ) catch |err| {
            out_verdict.* = verdictFromRdnaPlan(err);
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
            handle.engine.max_concurrent,
            o.memory_budget,
            handle.engine.draft_model,
            handle.engine.drafter_window,
            handle.engine.decode_precision == .q4_0,
            handle.engine.suppress_mask,
        ) catch |err| switch (err) {
            error.RdnaHsaUnavailable => blk: {
                const detail = rdna_exec.lastRefusal();
                if (detail.len > 0) {
                    var msg_buf: [1024]u8 = undefined;
                    const msg = std.fmt.bufPrint(&msg_buf, "qwen4[rdna]: opening in config-only mode: {s}", .{detail}) catch detail;
                    const log_msg = LogMsg.from(1, msg);
                    o.host.log(o.host.ctx, &log_msg);
                    std.log.warn("{s}", .{msg});
                }
                break :blk null;
            },
            else => {
                var msg_buf: [1024]u8 = undefined;
                const detail = rdna_exec.lastRefusal();
                const msg = if (detail.len > 0)
                    std.fmt.bufPrint(&msg_buf, "qwen4 RdnaExecutor.init failed: {s}", .{detail}) catch detail
                else
                    std.fmt.bufPrint(&msg_buf, "qwen4 RdnaExecutor.init failed (ctx={d} chunk={d}): {s}", .{ handle.engine.context_window, handle.engine.prefill_chunk, @errorName(err) }) catch "qwen4 RdnaExecutor.init failed";
                const log_msg = LogMsg.from(2, msg);
                o.host.log(o.host.ctx, &log_msg);
                out_verdict.* = verdictFromRdnaPlan(err);
                return err;
            },
        };
        if (handle.rdna_gpu) |*r| {
            handle.engine.prefill_chunk = r.prefill_chunk;
        }
    }
    const has_rdna_hint = handle.engine.active_route == .rdna_hint and
        (checkpoint_loader.probeSafetensorsWeights(alloc, o.model_dir.slice()) catch |err| {
            out_verdict.* = verdictFromOpenError(err, &refusal);
            return err;
        });
    if (has_rdna_hint) {
        var hint_refusal: model_weights.Refusal = .{};
        if (handle.engine.draft_model) |dm| {
            hint_refusal.setFmt("qwen4[rdna_hint]: external draft_model '{s}' is unsupported on rdna_hint (built-in MTP=3 is used automatically)", .{dm});
            out_verdict.* = Verdict.named(.unsupported, hint_refusal.slice());
            return error.InvalidDraftModelValue;
        }
        if (handle.engine.drafter_window) |w| if (w != 0) {
            hint_refusal.setFmt("qwen4[rdna_hint]: drafter_window={d} applies to DFlash-2 drafters only (unsupported with MTP)", .{w});
            out_verdict.* = Verdict.named(.unsupported, hint_refusal.slice());
            return error.InvalidDrafterWindowValue;
        };
        handle.rdna_hint = rdna_hint_exec.RdnaHintExecutor.init(
            alloc,
            o.model_dir.slice(),
            handle.engine.cfg,
            handle.engine.ple_ngram,
            handle.engine.ple_mode,
            handle.engine.ple_cache_mb,
            handle.engine.context_window,
            handle.engine.prefill_chunk_requested,
            handle.engine.max_concurrent,
            o.memory_budget,
            handle.engine.suppress_mask,
            &hint_refusal,
        ) catch |err| switch (err) {
            error.RdnaHsaUnavailable => null,
            else => {
                const detail = hint_refusal.slice();
                var msg_buf: [512]u8 = undefined;
                const msg = if (detail.len > 0)
                    detail
                else
                    std.fmt.bufPrint(&msg_buf, "qwen4 RdnaHintExecutor.init failed: {s}", .{@errorName(err)}) catch "qwen4 RdnaHintExecutor.init failed";
                const log_msg = LogMsg.from(2, msg);
                o.host.log(o.host.ctx, &log_msg);
                std.log.err("{s}", .{msg});
                out_verdict.* = verdictFromOpenError(err, &hint_refusal);
                return err;
            },
        };
        if (handle.rdna_hint) |*rh| {
            handle.engine.prefill_chunk = rh.prefill_chunk;
        }
    }
    // `staging` is host memory and not part of `load_bytes`.
    if (handle.memoryPlan()) |plan| std.debug.print("qwen4[memory]: load_bytes={d} {f}\n", .{ plan.loadBytes(), plan.* });

    if (handle.engine.active_route == .cuda) {
        const eff_win = validateCudaOpenOptions(&handle.engine, &refusal) catch |err| {
            out_verdict.* = verdictFromOpenError(err, &refusal);
            return err;
        };
        const cuda_facts = resolveCudaDeviceFacts(o.memory_budget, &refusal) catch |err| {
            out_verdict.* = verdictFromOpenError(err, &refusal);
            return err;
        };
        if (handle.engine.cfg.pack_format == .hint8) {
            handle.engine.prefill_chunk = @intCast(routes_mod.cuda.HINT_PREFILL_CHUNK);
            if (!gpu_device.isHostTestWithoutGpu()) {
                const has_st = checkpoint_loader.probeSafetensorsWeights(alloc, o.model_dir.slice()) catch |err| {
                    out_verdict.* = verdictFromOpenError(err, &refusal);
                    return err;
                };
                if (!has_st) {
                    const msg = "qwen4: no safetensors weight files found in model_dir for CUDA HINT2-8";
                    const log_msg = LogMsg.from(2, msg);
                    o.host.log(o.host.ctx, &log_msg);
                    out_verdict.* = Verdict.refuse(.failed, msg);
                    return error.WeightsUnreadable;
                }
                if (comptime !has_cuda_runtime) {
                    const msg = "qwen4 cuda hint2-8 requires a quicksilver build with CUDA runtime";
                    const log_msg = LogMsg.from(2, msg);
                    o.host.log(o.host.ctx, &log_msg);
                    out_verdict.* = Verdict.refuse(.unsupported, msg);
                    return error.UnsupportedBackend;
                }
                const cubin_opt = CudaHintGpu.resolveCubinDir(alloc, o.model_dir.slice(), cuda_facts.archTag()) catch |err| {
                    out_verdict.* = verdictFromOpenError(err, &refusal);
                    return err;
                };
                const cd = cubin_opt orelse {
                    const msg = "qwen4 cuda hint2-8 cubin directory not found (checked QWEN4_CUDA_HINT_CUBIN_DIR, QWEN4_CUDA_CUBIN_DIR, <lib_dir>/../share/qwen4/cubin, and <model_dir>/cubin)";
                    const log_msg = LogMsg.from(2, msg);
                    o.host.log(o.host.ctx, &log_msg);
                    out_verdict.* = Verdict.refuse(.failed, msg);
                    return error.WeightsUnreadable;
                };
                defer alloc.free(cd);
                handle.cuda_hint_gpu = CudaHintGpu.init(
                    alloc,
                    o.model_dir.slice(),
                    cd,
                    handle.engine.cfg,
                    handle.engine.context_window,
                    handle.engine.prefill_chunk_requested orelse 0,
                    eff_win,
                    handle.engine.max_concurrent,
                    o.memory_budget,
                    handle.engine.ple_mode,
                    handle.engine.ple_cache_mb,
                    handle.engine.draft_model,
                ) catch |err| {
                    var msg_buf: [320]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &msg_buf,
                        "qwen4 CudaHintExecutor.init failed (ctx={d} cubin={s}): {s}",
                        .{ handle.engine.context_window, cd, @errorName(err) },
                    ) catch "qwen4 CudaHintExecutor.init failed";
                    const log_msg = LogMsg.from(2, msg);
                    o.host.log(o.host.ctx, &log_msg);
                    std.log.err("{s}", .{msg});
                    out_verdict.* = verdictFromOpenError(err, &refusal);
                    return err;
                };
            }
        } else {
            const chosen_chunk = routes_mod.cuda.chooseAutoPrefillChunkExact(
                handle.engine.cfg,
                handle.engine.basalt_sections,
                handle.engine.context_window,
                handle.engine.prefill_chunk_requested,
                handle.engine.max_concurrent,
                handle.engine.cfg.num_nextn_predict_layers > 0,
                eff_win,
                cuda_facts.limit_bytes,
                cuda_facts.shared_memory,
            ) catch |err| {
                out_verdict.* = verdictFromOpenError(err, &refusal);
                return err;
            };
            handle.engine.prefill_chunk = chosen_chunk;
            if (comptime @import("builtin").is_test and has_cuda_runtime) {
                if (FakeCudaTestEnv.active) |hook| {
                    handle.cuda_gpu = CudaGpu.initFakeForTest(
                        alloc,
                        hook.model_path,
                        hook.cubin_dir,
                        hook.facts,
                        handle.engine.cfg,
                        handle.engine.context_window,
                        chosen_chunk,
                        eff_win,
                        handle.engine.max_concurrent,
                        hook.with_mtp,
                    ) catch |err| {
                        out_verdict.* = verdictFromOpenError(err, &refusal);
                        return err;
                    };
                }
            }
            const basalt_opt = if (handle.cuda_gpu == null) CudaGpu.findBasaltFile(alloc, o.model_dir.slice()) catch |err| {
                refusal.setFmt("qwen4: failed to inspect .basalt pack in model_dir: {s}", .{@errorName(err)});
                out_verdict.* = verdictFromOpenError(err, &refusal);
                return err;
            } else null;
            if (handle.cuda_gpu == null and basalt_opt == null and !gpu_device.isHostTestWithoutGpu()) {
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
                        const msg = "qwen4 cuda cubin directory not found (checked QWEN4_CUDA_CUBIN_DIR, <lib_dir>/../share/qwen4/cubin, and <model_dir>/cubin for cubin.manifest)";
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
                        handle.engine.basalt_sections,
                        handle.engine.context_window,
                        chosen_chunk,
                        eff_win,
                        handle.engine.max_concurrent,
                        o.memory_budget,
                        cuda_facts.shared_memory,
                        handle.engine.ple_mode,
                        handle.engine.ple_cache_mb,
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
    else if (handle.rdna_hint) |*rh|
        if (rh.weights.ple_disk) |pd| @as(f64, @floatFromInt(pd.cacheBytes())) / (1024.0 * 1024.0) else 0
    else if (handle.cuda_gpu) |*c|
        @as(f64, @floatFromInt(c.pleCacheBytes())) / (1024.0 * 1024.0)
    else if (handle.cuda_hint_gpu) |*ch|
        @as(f64, @floatFromInt(ch.pleCacheBytes())) / (1024.0 * 1024.0)
    else
        0;
    const has_hint_experts = handle.engine.cfg.pack_format == .hint8 and handle.engine.cfg.hint8.expert_format != .unspecified;
    const ple_slower_tag: []const u8 = if (handle.gpu) |*g| (if (g.ple_mode == .cached and g.ple_table_bytes > 0) " (disk, slower)" else "") else "";
    // Only the text about the drafter can be long. It is shortened to what the fields before and after it leave.
    var tail_buf: [96]u8 = undefined;
    const tail = std.fmt.bufPrint(&tail_buf, " ple_mode={s}{s} ple_cache_mb={d:.1} prefill_interleave={s}", .{
        handle.pleModeName(), ple_slower_tag, ple_cache_mb_disp, @tagName(handle.engine.prefill_interleave),
    }) catch "";
    const ctx_auto_tag: []const u8 = if (handle.gpu) |*g| (if (g.context_choice.auto) "(auto)" else "") else "";
    const prefix = std.fmt.bufPrint(
        startup_buf[0 .. max_startup_len - tail.len],
        "qwen4 route={s} pack={s}{s}{s} layers={d} ctx={d}{s} chunk={d} conc={d} gpu={s} router={s} drafter=",
        .{
            @tagName(handle.engine.active_route),
            @tagName(handle.engine.cfg.pack_format),
            if (has_hint_experts) " experts=" else "",
            if (has_hint_experts) handle.engine.cfg.hint8.expert_format.jsonName() else "",
            handle.engine.cfg.num_hidden_layers,
            handle.engine.context_window,
            ctx_auto_tag,
            handle.engine.prefill_chunk,
            handle.engine.max_concurrent,
            if (handle.gpu != null) "metal4-kgdag" else if (handle.rdna_gpu) |*r| r.startupTag() else if (handle.rdna_hint) |*rh| rh.startupTag() else if (handle.cuda_gpu) |*c| c.startupTag() else if (handle.cuda_hint_gpu) |*ch| ch.startupTag() else "config-only",
            router_tag,
        },
    ) catch "";
    const rem_cap: usize = max_startup_len - tail.len - prefix.len;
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
            if (g.dflash2_missing_path != null) {
                break :blk_dr formatHeadCapped(rem_slice, active_name, MISSING_DRAFT_STARTUP_NOTE, ")");
            }
            if (g.mtp_unsupported_reason) |reason| break :blk_dr formatHeadCapped(rem_slice, "none (mtp: ", reason, ")");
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
            const none_s = if (r.activeDrafterKind() == .mtp) "mtp" else "none";
            const n = @min(rem_slice.len, none_s.len);
            @memcpy(rem_slice[0..n], none_s[0..n]);
            break :blk_dr rem_slice[0..n];
        }
        if (handle.rdna_hint) |*rh| {
            const dr_s = if (rh.activeDrafterKind() == .mtp) "mtp" else "none";
            const n = @min(rem_slice.len, dr_s.len);
            @memcpy(rem_slice[0..n], dr_s[0..n]);
            break :blk_dr rem_slice[0..n];
        }
        if (handle.cuda_gpu) |*c| {
            const msg = if (c.dflash2 != null) "dflash2" else if (c.mtp != null) "mtp" else "none";
            const n = @min(rem_slice.len, msg.len);
            @memcpy(rem_slice[0..n], msg[0..n]);
            break :blk_dr rem_slice[0..n];
        }
        if (handle.cuda_hint_gpu) |*ch| {
            const msg = if (ch.dflash2 != null) "dflash2" else if (ch.mtp != null) "mtp" else "none";
            const n = @min(rem_slice.len, msg.len);
            @memcpy(rem_slice[0..n], msg[0..n]);
            break :blk_dr rem_slice[0..n];
        }
        if (handle.engine.active_route != .oq4e and handle.engine.active_route != .rdna_hint) {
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
                    error.NotFound => {
                        logMissingDraftModel(o, dm);
                        break :blk_dr formatHeadCapped(rem_slice, "none", MISSING_DRAFT_STARTUP_NOTE, ")");
                    },
                    else => break :blk_dr formatTailCapped(rem_slice, "none (draft_model unreadable: ", dm, ")"),
                }
            }
        }
        const none_s = "none";
        const n = @min(rem_slice.len, none_s.len);
        @memcpy(rem_slice[0..n], none_s[0..n]);
        break :blk_dr rem_slice[0..n];
    };
    const tail_at = prefix.len + drafter_desc.len;
    @memcpy(startup_buf[tail_at..][0..tail.len], tail);
    const startup = startup_buf[0 .. tail_at + tail.len];

    out_info.* = .{
        .name = encodeStrTrunc(MAX_INFO_NAME_BYTES, qwen4_name),
        .version = encodeStrTrunc(MAX_INFO_VERSION_BYTES, qwen4_version),
        .startup = encodeStrTrunc(MAX_INFO_STARTUP_BYTES, startup),
        .vocab_size = handle.engine.cfg.vocab_size,
        .context_window = handle.engine.context_window,
        .max_concurrent = if (clamp_to_route_max and handle.engine.active_route == .cuda and !supportsCudaBatchedServe(@ptrCast(handle)))
            1
        else
            handle.engine.max_concurrent,
        .prefill_chunk_size = handle.engine.prefill_chunk,
        .max_draft_tokens = exportedMaxDraftTokens(internalMaxDraftTokens(handle)),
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
    if (h.rdna_hint) |*rh| rh.deinit();
    if (h.cuda_gpu) |*c| c.deinit();
    if (h.cuda_hint_gpu) |*ch| ch.deinit();
    if (h.rdna_gpu) |*r| r.deinit();
    if (h.gpu) |*g| g.deinit();
    alloc.free(h.last_plain_greedy_out);
    if (h.slot_poisoned.len > 0) alloc.free(h.slot_poisoned);
    if (h.gpu_to_seq.len > 0) alloc.free(h.gpu_to_seq);
    h.step_work.deinit();
    h.token_scratch.deinit(alloc);
    h.turn.deinit();
    h.engine.close();
    alloc.destroy(h);
}

/// Single-owner `quickbatch` ABI 6 + Pool Block memory contract from `MetalExecutor`, or `null`
/// in config-only / RDNA mode.
pub fn memoryContract(model: *anyopaque) ?pool_blocks.QuickbatchMemoryContract {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.memory_contract else null;
}

pub fn hasExtraPoolBlocks(model: *anyopaque) bool {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.hasExtraPoolBlocks() else false;
}

/// Step-thread poll for a completed extra pool block; updates live `memory_stats` ONLY when a
/// block actually published or was refused (S1: zero per-token snapshot work at N=1/idle).
pub fn pollPoolBlockReady(model: *anyopaque) ?u32 {
    const h: *Handle = @ptrCast(@alignCast(model));
    const g = if (h.gpu) |*gpu| gpu else return null;
    if (!g.hasExtraPoolBlocks()) return null;
    const res = g.pollPoolBlockReadyDetailed();
    if (res.changed) h.publishSnapshots();
    return res.ready_places;
}

/// Requests off-step creation of the next unallocated extra pool block when needed.
/// Publishes live `memory_stats` immediately when a block starts building or fails to start (M6).
pub fn requestPoolBlockIfNeeded(
    model: *anyopaque,
    pending_count: usize,
    wake_fn: ?*const fn (?*anyopaque) void,
    wake_ctx: ?*anyopaque,
) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    const g = if (h.gpu) |*gpu| gpu else return false;
    if (!g.hasExtraPoolBlocks()) return false;
    const res = g.requestPoolBlockIfNeededDetailed(pending_count, wake_fn, wake_ctx);
    if (res.changed) h.publishSnapshots();
    return res.started;
}

pub fn onRequestEnded(model: *anyopaque) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| g.onRequestEnded();
}

pub fn readyPlacesCount(model: *anyopaque) u32 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.readyPlacesCount() else h.engine.max_concurrent;
}

pub fn isPoolAllocBusy(model: *anyopaque) bool {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.isPoolAllocBusy() else false;
}

pub fn trimEmptyExtraBlocks(model: *anyopaque) metal_exec.MetalExecutor.TrimBlocksResult {
    const h: *Handle = @ptrCast(@alignCast(model));
    const g = if (h.gpu) |*gpu| gpu else return .{ .freed_bytes = 0, .ready_places = h.engine.max_concurrent };
    const res = g.trimEmptyExtraBlocks();
    if (h.turn.keptSlot()) |ks| {
        if (g.slotStateConstPtr(ks) == null) h.turn.invalidate();
    }
    if (res.freed_bytes > 0) h.publishSnapshots();
    return res;
}

pub fn osAllocRefusals(model: *anyopaque) u64 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.osAllocRefusals() else 0;
}

/// Test-only snapshot sequence counter for S1 zero-overhead verification.
pub fn debugMemSnapSeq(model: *anyopaque) u64 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return h.mem_snap.seq.load(.acquire);
}

pub fn lastBlockAllocMs(model: *anyopaque) f64 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.last_block_alloc_ms else 0.0;
}

/// Borrows the single-owner `quickcache.Ledger` owned by `Engine` for `quickbatch.Scheduler.initWithLedger`.
pub fn ledgerPtr(model: *anyopaque) *quickcache.Ledger {
    const h: *Handle = @ptrCast(@alignCast(model));
    return &h.engine.ledger;
}

/// Single-owner maximum active rows in one plain batched decode step for this opened engine.
pub fn groupRows(model: *anyopaque) u32 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.groupRows() else step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS;
}

/// Single-owner maximum active rows in one batched check/draft step for this opened engine
/// (`MetalExecutor.draftStepRows`, matching the exact ceiling enforced by executor submit).
pub fn draftStepRows(model: *anyopaque) u32 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.draftStepRows() else 0;
}

/// The most requests of a step (`MetalExecutor.groupRequests`).
pub fn groupRequests(model: *anyopaque) u32 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.groupRequests() else step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS;
}

/// Pack family for `PluginGroupDepths` (`qwen4_hint8.env` vs `qwen4_hint4l.env`).
pub fn groupPackFamily(model: *anyopaque) group_drafts.PluginGroupDepths.PackFamily {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.groupPackFamily() else .hint8;
}

/// Returns the resolved concurrent prefill/decode interleaving policy from `options_json`.
pub fn prefillInterleave(model: *anyopaque) route_mod.PrefillInterleave {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return h.engine.prefill_interleave;
}

/// True when the model handle has a live Metal GPU executor bound (false in config-only or RDNA mode).
pub fn hasMetalGpu(model: *anyopaque) bool {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return h.gpu != null;
}

/// Binds a `quickbatch.Scheduler`-opened `SeqHandle` to a physical GPU slot, handling `#80`
/// `TurnSnapshot` restore/capture through the exact same single owner as `cAllocSlot`.
/// When `prefer_slot0` is true (solo admit, N1), takes place 0 on a turn miss (evicting any
/// mismatched kept turn on place 0) and only captures kept turns on place 0 so solo requests
/// never lose drafting on Block 0.
pub fn attachSchedulerSeq(
    model: *anyopaque,
    seq: quickcache.SeqHandle,
    prompt: []const u32,
    hint: *const CacheHint,
    prefer_slot0: bool,
    out_slot: *u32,
    out_cached: *u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    return attachSeqInternal(h, seq, prompt, hint, prefer_slot0, true, out_slot, out_cached);
}

/// Detaches a physical GPU slot after `quickbatch.Scheduler` has ended or cancelled its sequence.
/// Handles `#80` `TurnSnapshot` release/completion and resets the physical GPU slot cleanly.
pub fn detachSchedulerSeq(model: *anyopaque, slot: u32, keep: bool, usable: bool) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    detachSlotInternal(h, slot, keep, usable, false);
}

/// Physical GPU slot currently holding a kept `#80` `TurnSnapshot`, or `null`.
pub fn keptTurnSlot(model: *anyopaque) ?u32 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return h.turn.keptSlot();
}

/// Verifies the `gpu_to_seq[gpu_slot] == seq` invariant before executing a scheduled step.
pub fn verifyGpuSlotSeq(model: *anyopaque, gpu_slot: u32, seq: quickcache.SeqHandle) bool {
    const h: *const Handle = @ptrCast(@alignCast(model));
    if (gpu_slot >= h.gpu_to_seq.len) return false;
    const bound = h.gpu_to_seq[gpu_slot] orelse return false;
    return std.meta.eql(bound, seq);
}

/// Per-slot pre-check before admitting a lane into a batched GPU decode step so one bad/poisoned
/// or diverged slot fails only itself without aborting healthy peers in the batch.
pub fn checkSlotDecodeReady(model: *anyopaque, slot: u32) Verdict {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return h.checkSlotInStep(slot, 1);
}

/// Test-only helper: returns the active `Ledger` sequence handle currently bound to `slot`.
pub fn seqHandleForSlotForTest(model: *anyopaque, slot: u32) ?quickcache.SeqHandle {
    const h: *const Handle = @ptrCast(@alignCast(model));
    if (slot >= h.gpu_to_seq.len) return null;
    return h.gpu_to_seq[slot];
}

pub const StepTimingMs = struct {
    gpu_ms: f64 = 0.0,
    host_ms: f64 = 0.0,
};

/// Returns the most recent Metal GPU + host-encode duration recorded by `MetalExecutor.last_receipt`.
pub fn lastStepTimingMs(model: *anyopaque) StepTimingMs {
    const h: *const Handle = @ptrCast(@alignCast(model));
    const g = if (h.gpu) |*g| g else return .{};
    const r = g.last_receipt orelse return .{};
    return .{ .gpu_ms = r.gpu_elapsed_ms, .host_ms = r.encode_elapsed_ms };
}

/// Number of draft attempts skipped because the caller's slot did not own the shared 1x drafter.
pub fn draftsSkippedNotOwner(model: *anyopaque) u64 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.drafts_skipped_not_owner else 0;
}

/// Current owner of the single shared drafter (`MetalExecutor.df2_owner_slot`), or `null`.
pub fn drafterOwner(model: *anyopaque) ?u32 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.df2_owner_slot else null;
}

/// How many requests may draft while they decode together. 0: none.
pub fn groupDraftRequests(model: *anyopaque) u32 {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.groupDraftRequests() else 0;
}

/// Whether the memory for the drafts of several requests is there (`MetalExecutor.groupDraftsReady`).
pub fn groupDraftsReady(model: *anyopaque) bool {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.groupDraftsReady() else false;
}

/// Whether the request in `slot` can draft in a group now (`MetalExecutor.mayDraft`).
pub fn mayDraft(model: *anyopaque, slot: u32) bool {
    const h: *const Handle = @ptrCast(@alignCast(model));
    return if (h.gpu) |*g| g.mayDraft(slot) else false;
}

/// Transfers ownership of the single shared drafter (`dflash2` / `mtp`) to `new_owner` (or `null` when
/// switching to `N >= 2` batched decode).
pub fn setDrafterOwner(model: *anyopaque, new_owner: ?u32) metal_exec.MetalExecutor.DrafterOwnerError!void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| try g.setDrafterOwner(new_owner);
}

/// Drains and discards any pending lazy MTP pre-drafts across all slots.
pub fn discardPendingMtpLazyAll(model: *anyopaque) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| g.discardPendingMtpLazyAll();
}

/// Drains and discards any pending 1-ahead plain-greedy steps across all slots.
pub fn discardPendingPlainGreedyAll(model: *anyopaque) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| g.discardPendingPlainGreedyAll();
    @memset(h.last_plain_greedy_out, 0);
}

fn attachSeqInternal(
    h: *Handle,
    seq: quickcache.SeqHandle,
    prompt: []const u32,
    hint: *const CacheHint,
    prefer_slot0: bool,
    slot0_only_capture: bool,
    out_slot: *u32,
    out_cached: *u32,
) Verdict {
    if (h.resumeTurnForSeq(seq, prompt, hint)) |hit| {
        const slot, const cached = hit;
        if (slot < h.slot_poisoned.len) h.slot_poisoned[slot] = false;
        if (!slot0_only_capture or slot == 0) h.planCapture(slot, cached, prompt, hint);
        h.publishSnapshots();
        out_slot.* = slot;
        out_cached.* = cached;
        return Verdict.ok;
    }
    const avoid_slot: ?u32 = if (prefer_slot0) null else h.turn.keptSlot();
    var slot_opt = h.pickFreeGpuSlotAvoiding(avoid_slot);
    if (!slot0_only_capture) {
        const hit_avoid = avoid_slot != null and slot_opt != null and slot_opt.? == avoid_slot.?;
        if (slot_opt == null or hit_avoid) {
            // Raw vtable callers (`cAllocSlot`) have no off-step worker loop; materialize planned
            // extra pool blocks on demand if a second concurrent slot or non-kept slot is needed.
            if (h.gpu) |*g| {
                if (g.hasExtraPoolBlocks() and g.readyPlacesCount() < g.max_concurrent) {
                    if (slot_opt) |s| g.releaseReadyPlace(s);
                    g.materializeExtraBlocksSync() catch {};
                    slot_opt = h.pickFreeGpuSlotAvoiding(avoid_slot);
                }
            }
        }
    }
    const slot = slot_opt orelse {
        return Verdict.refuse(.busy, "no free qwen4 slots");
    };
    h.turn.evict(slot);
    if (h.rdna_gpu) |*r| {
        r.resetSlot(slot) catch |err| {
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
    }
    if (h.rdna_hint) |*rh| {
        rh.resetSlot(slot) catch |err| {
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
    }
    if (h.cuda_gpu) |*c| {
        c.resetSlot(slot) catch |err| {
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
    }
    if (h.cuda_hint_gpu) |*ch| {
        ch.resetSlot(slot) catch |err| {
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
    }
    if (h.gpu) |*g| g.resetSlotState(slot);
    h.gpu_to_seq[slot] = seq;
    if (slot < h.slot_poisoned.len) h.slot_poisoned[slot] = false;
    if (!slot0_only_capture or slot == 0) h.planCapture(slot, 0, prompt, hint);
    h.publishSnapshots();
    out_slot.* = slot;
    out_cached.* = 0;
    return Verdict.ok;
}

fn detachSlotInternal(h: *Handle, slot: u32, keep: bool, usable_override: ?bool, end_in_ledger: bool) void {
    if (slot >= h.gpu_to_seq.len) return;
    const seq = h.gpu_to_seq[slot] orelse return;
    if (h.pending_capture) |p| {
        if (p.slot == slot) h.pending_capture = null;
    }
    const usable = usable_override orelse h.slotUsable(slot);
    const may_keep = keep and usable;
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
    if (h.cuda_gpu) |*c| c.resetSlot(slot) catch |err| {
        std.log.warn("qwen4[cuda]: resetSlot({d}) failed during detach: {s}", .{ slot, @errorName(err) });
    };
    if (h.cuda_hint_gpu) |*ch| ch.resetSlot(slot) catch |err| {
        std.log.warn("qwen4[cuda-hint]: resetSlot({d}) failed during detach: {s}", .{ slot, @errorName(err) });
    };
    if (h.rdna_gpu) |*r| r.resetSlot(slot) catch {};
    if (h.rdna_hint) |*rh| rh.resetSlot(slot) catch {};
    if (h.gpu) |*g| {
        if (!usable) {
            g.resetSlotStateForce(slot);
        } else {
            g.resetSlotState(slot);
        }
        g.releaseReadyPlace(slot);
    }
    h.gpu_to_seq[slot] = null;
    if (slot < h.slot_poisoned.len) h.slot_poisoned[slot] = false;
    if (slot < h.last_plain_greedy_out.len) h.last_plain_greedy_out[slot] = 0;
    if (end_in_ledger) {
        _ = h.engine.ledger.end(seq, 0, null) catch {};
    }
    h.publishSnapshots();
}

fn slotFromSeq(seq: u64) ?u32 {
    if (seq > std.math.maxInt(u32)) return null;
    return @intCast(seq);
}

/// Allocates a slot in `Ledger` and attaches it to a physical GPU slot.
/// Must be called from the opening thread (or the thread that claimed `Ledger` ownership).
fn cAllocSlot(
    model: *anyopaque,
    _: u64,
    prompt_span: Span(u32),
    hint: *const CacheHint,
    out_slot: *u64,
    out_cached: *u32,
) callconv(.c) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const seq = h.engine.ledger.open() catch |err| return verdictFromLedgerError(err);
    var slot: u32 = 0;
    var cached: u32 = 0;
    const v = attachSeqInternal(h, seq, prompt_span.slice(), hint, false, false, &slot, &cached);
    if (!v.isOk()) {
        _ = h.engine.ledger.end(seq, 0, null) catch {};
        h.publishSnapshots();
        return v;
    }
    out_slot.* = slot;
    out_cached.* = cached;
    return Verdict.ok;
}

/// Releases a slot and ends its `Ledger` sequence. Must be called from the `Ledger` owner thread.
fn cFreeSlot(model: *anyopaque, seq: u64, keep: u32, _: u64) callconv(.c) void {
    const slot = slotFromSeq(seq) orelse return;
    const h: *Handle = @ptrCast(@alignCast(model));
    detachSlotInternal(h, slot, keep != 0, null, true);
}

/// Rewinds a live or failed slot to `new_len`. Must be called from the `Ledger` owner thread.
fn cRewindSlot(model: *anyopaque, seq_u64: u64, new_len: u32) callconv(.c) Verdict {
    const slot = slotFromSeq(seq_u64) orelse return Verdict.refuse(.failed, "invalid qwen4 slot");
    const h: *Handle = @ptrCast(@alignCast(model));
    const seq = h.resolveSeq(slot) catch return Verdict.refuse(.failed, "invalid qwen4 slot");
    const st = h.engine.ledger.seqState(seq) catch |err| return verdictFromLedgerError(err);
    if (st != .live and st != .failed) return Verdict.refuse(.failed, "invalid qwen4 slot");
    const cur_len = h.engine.ledger.seqLen(seq) catch |err| return verdictFromLedgerError(err);

    if (new_len == 0) {
        // The step still counts on the tokens of the sequence.
        if (h.gpu) |*g| if (g.inGroupStep(slot)) return Verdict.named(.busy, "GroupStepRunning");
        if (h.cuda_gpu) |*c| {
            c.resetSlot(slot) catch |err| {
                return Verdict.named(.failed, @errorName(err));
            };
        }
        if (h.cuda_hint_gpu) |*ch| {
            ch.resetSlot(slot) catch |err| {
                return Verdict.named(.failed, @errorName(err));
            };
        }
        if (h.rdna_gpu) |*r| {
            r.resetSlot(slot) catch |err| {
                return Verdict.named(.failed, @errorName(err));
            };
        }
        if (h.rdna_hint) |*rh| {
            rh.resetSlot(slot) catch |err| {
                return Verdict.named(.failed, @errorName(err));
            };
        }
        if (h.gpu) |*g| g.resetSlotStateForce(slot);
        // The KV cache of the kept turn is overwritten from here.
        h.turn.evict(slot);
        if (h.pending_capture) |p| {
            if (p.slot == slot) h.pending_capture = null;
        }
        if (st == .failed) {
            _ = h.engine.ledger.end(seq, 0, null) catch |err| return verdictFromLedgerError(err);
            const fresh = h.engine.ledger.open() catch |err| return verdictFromLedgerError(err);
            h.gpu_to_seq[slot] = fresh;
        } else {
            _ = h.engine.ledger.rewind(seq, 0) catch |err| return verdictFromLedgerError(err);
        }
        if (slot < h.slot_poisoned.len) h.slot_poisoned[slot] = false;
        h.publishSnapshots();
        return Verdict.ok;
    }

    if (st == .failed or (slot < h.slot_poisoned.len and h.slot_poisoned[slot])) {
        return Verdict.refuse(.failed, "qwen4 slot unusable after failed step; rewind to 0 or free_slot");
    }
    if (new_len < cur_len) {
        return Verdict.refuse(.unsupported, "qwen4 partial rewind unsupported (recurrent state); rewind to 0 and prefill");
    }
    if (new_len > cur_len) {
        return Verdict.refuse(.failed, "rewind length exceeds slot seq_len");
    }

    // `new_len == cur_len`: no-op check against pending plain pipeline and executor position.
    if (h.gpu) |*g| {
        const sl_opt = g.slotStateConstPtr(slot);
        if (g.pending_plain_len > 0 or (sl_opt != null and sl_opt.?.plain_pipe_discarded)) {
            h.poisonSlot(slot);
            h.publishSnapshots();
            return Verdict.refuse(.failed, "qwen4 slot plain pipeline discarded; rewind to 0 or free_slot");
        }
    }
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != new_len) {
            h.poisonSlot(slot);
            h.publishSnapshots();
            return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
        }
    }
    return Verdict.ok;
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
    var dummy_row: ?[]const f32 = null;
    return prefillCuda(h, slot, tokens, expected_pos, is_last_chunk, sampler_opt, out_next_tok, &dummy_row);
}

fn prefillCuda(
    h: *Handle,
    slot: u32,
    tokens: []const u32,
    expected_pos: ?u32,
    is_last_chunk: bool,
    sampler_opt: ?CudaSamplerSpec,
    out_next_tok: ?*u32,
    out_row: *?[]const f32,
) Verdict {
    if (comptime !has_cuda_runtime) return Verdict.refuse(.unsupported, "cuda gpu executor not bound");
    const chk = h.checkSlotStep(slot, expected_pos, @intCast(tokens.len));
    if (!chk.isOk()) return chk;
    const run = h.convertTokensI32(tokens) catch |err| return verdictFromLedgerError(err);
    var lease: quickcache.LeaseToken = undefined;
    const begun = h.beginCudaStep(&.{slot}, &.{run}, &lease);
    if (!begun.isOk()) return begun;
    if (h.cuda_hint_gpu) |*ch| {
        const pos_offset = ch.slotPos(slot) orelse 0;
        const delta: u32 = @intCast(tokens.len);
        const want_full_logits = (out_next_tok == null);
        const sp_opt: ?cuda_exec.SamplerParams = if (!want_full_logits and sampler_opt != null)
            toCudaSamplerParams(sampler_opt.?, pos_offset + delta - 1)
        else
            null;
        const logits_dst: ?[]f32 = if (is_last_chunk and want_full_logits) ch.logits_scratch else null;
        const tok = ch.exec.prefillTokens(slot, tokens, is_last_chunk, sp_opt, logits_dst) catch |err|
            return h.failCudaStep(&.{slot}, lease, "hint prefill", err);
        if (is_last_chunk) {
            if (out_next_tok) |tok_out| {
                tok_out.* = tok;
                if (slot == 0) {
                    ch.clearPendingMtp();
                    if (ch.dflash2) |df2| {
                        ch.last_commit_t = 1;
                        ch.last_commit_pos = pos_offset + delta - 1;
                        ch.last_commit_accepted = 0;
                        ch.last_commit_tokens[0] = tok;
                        ch.pending_window_len = 0;
                        ch.mtp_synced = true;
                        ch.cum.reset();
                        df2.prefetchDraftAsync(@intCast(tok), pos_offset + delta);
                    } else if (ch.mtp != null) {
                        const last_rows = @min(tokens.len, ch.exec.lastResidualRows());
                        if (last_rows > 0) {
                            const tail_start = tokens.len - last_rows;
                            ch.pending_mtp_tokens = ch.alloc.dupe(u32, tokens[tail_start..]) catch |err|
                                return h.failCudaStep(&.{slot}, lease, "hint mtp defer alloc", err);
                            ch.pending_mtp_pos0 = pos_offset + tail_start;
                            ch.last_commit_t = 1;
                            ch.last_commit_pos = pos_offset + delta - 1;
                            ch.last_commit_accepted = 0;
                            ch.last_commit_tokens[0] = tok;
                            ch.pending_window_len = 0;
                            ch.mtp_synced = true;
                            ch.cum.reset();
                        }
                    }
                }
            } else {
                out_row.* = ch.logits_scratch[0..h.engine.cfg.vocab_size];
            }
        }
        return h.finishCudaStep(lease);
    }
    runCudaPrefill(h, &h.cuda_gpu.?, slot, run, is_last_chunk, sampler_opt, out_next_tok, out_row) catch |err|
        return h.failCudaStep(&.{slot}, lease, "prefill", err);
    return h.finishCudaStep(lease);
}

fn runCudaPrefill(
    h: *Handle,
    c: *CudaGpu,
    slot: u32,
    tokens: []const i32,
    is_last_chunk: bool,
    sampler_opt: ?CudaSamplerSpec,
    out_next_tok: ?*u32,
    out_row: *?[]const f32,
) !void {
    const sm = &c.slots[slot];
    try sm.prompt_accum.appendSlice(c.alloc, tokens);
    if (!is_last_chunk) {
        sm.pos += @intCast(tokens.len);
    } else {
        sm.dirty = true;
        const full_prompt = sm.prompt_accum.items;
        const use_df2 = (c.dflash2 != null and slot == 0);
        const use_mtp = (c.mtp != null);
        if (use_df2) {
            const df2 = c.dflash2.?;
            df2.resetSequence();
            df2.notePrompt(full_prompt);
            const pf_len = full_prompt.len -| 1;
            const start_pos: usize = pf_len -| cuda_dflash2.MAX_TAP_ROWS;
            c.exec.df2_prefill_start_pos = start_pos;
            if (pf_len > 0) {
                try c.exec.prefillTokensSlot(slot, full_prompt[0..pf_len], 0);
                if (pf_len > start_pos) {
                    try df2.commitTaps(0, pf_len - start_pos, start_pos);
                }
            }
        } else if (use_mtp) {
            const m = &c.mtp.?;
            if (c.max_slots == 1) {
                try m.beginRequest(full_prompt);
            } else {
                m.resetSlot(slot);
            }
            if (full_prompt.len > 1) {
                const defer_last = (c.max_slots == 1 and slot == 0);
                c.pending_mtp_prefill = try c.exec.prefillPromptWithMtpSlotDeferred(slot, full_prompt, 0, m, defer_last);
            }
        } else if (full_prompt.len > 1) {
            try c.exec.prefillTokensSlot(slot, full_prompt[0 .. full_prompt.len - 1], 0);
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
            next_tok = try c.exec.stepTokenEx(last_tok, last_pos, sp_opt, logits_dst);
            c.last_commit_t = 1;
            c.last_commit_pos = @intCast(last_pos);
            c.last_commit_accepted = 0;
            // MTP catch-up pairs `R[last_pos]` with its predicted next token (`next_tok`).
            c.last_commit_tokens[0] = next_tok;
            if (use_df2) {
                try c.dflash2.?.commitTaps(0, 1, @intCast(last_pos));
            }
            if (use_mtp and c.max_slots > 1) {
                try c.mtp.?.saveSlotPendingR(0, c.exec.residualRowAddr(0), &.{next_tok}, @intCast(last_pos), 0);
            }
            sm.mtp_synced = use_mtp or use_df2;
        } else {
            var out_arr: [1]i32 = undefined;
            var sp_arr: [1]cuda_exec.SamplerParams = undefined;
            const sp_slice: ?[]const cuda_exec.SamplerParams = if (sp_opt) |sp| blk_sp: {
                sp_arr[0] = sp;
                break :blk_sp sp_arr[0..1];
            } else null;
            try c.exec.decodeBatchSlotsEx(&.{slot}, &.{last_tok}, &.{last_pos}, &out_arr, sp_slice, logits_dst);
            next_tok = out_arr[0];
            if (use_mtp) try c.mtp.?.saveSlotPendingR(slot, c.exec.residualRowAddr(0), &.{next_tok}, @intCast(last_pos), 0);
            sm.mtp_synced = use_mtp;
        }
        sm.pos = @intCast(full_prompt.len);
        if (out_next_tok) |tok_out| {
            tok_out.* = @intCast(@max(next_tok, 0));
        } else {
            out_row.* = c.logits_scratch[0..h.engine.cfg.vocab_size];
        }
    }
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
    if (h.cuda_gpu != null or h.cuda_hint_gpu != null) return prefillCuda(h, slot, tokens, expected_pos, is_last_chunk, null, null, out_row);
    const delta: u32 = @intCast(tokens.len);

    // Validate slot ownership, usability, pos_offset, and context bounds BEFORE backend checks
    // or `Ledger.bind` so clean pre-GPU refusals (`.unsupported`, overflow, mismatch) never poison!
    const chk = h.checkSlotStep(slot, expected_pos, delta);
    if (!chk.isOk()) {
        if (h.gpu) |*g| g.discardPendingChunkPlePrefetch();
        return chk;
    }
    if (h.rdna_gpu == null and h.rdna_hint == null and h.gpu == null) {
        return Verdict.refuse(.unsupported, "gpu executor not bound in config-only mode");
    }

    const pos_offset = h.slotSeqLen(slot);
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != pos_offset) {
            if (h.gpu) |*g| g.discardPendingChunkPlePrefetch();
            h.poisonSlot(slot);
            h.publishSnapshots();
            return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
        }
    }
    const lease = h.bindTokensStep(slot, tokens) catch |err| {
        if (h.gpu) |*g| g.discardPendingChunkPlePrefetch();
        return verdictFromLedgerError(err);
    };

    if (h.rdna_hint) |*rh| {
        const next_chunk_tokens: []const u32 = if (lookahead) |la| la.next_tokens else &.{};
        const logits = rh.prefillWithLookahead(slot, tokens, next_chunk_tokens, pos_offset, is_last_chunk) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna-hint prefill failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        if (is_last_chunk) {
            out_row.* = logits[0..h.engine.cfg.vocab_size];
        }
        h.publishSnapshots();
        return Verdict.ok;
    }

    if (h.rdna_gpu) |*r| {
        const next_chunk_tokens: []const u32 = if (lookahead) |la| la.next_tokens else &.{};
        const logits = r.prefillWithLookahead(slot, tokens, next_chunk_tokens, pos_offset, is_last_chunk) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna prefill failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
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
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal prefill failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        gpu.discardPendingChunkPlePrefetch();
        h.publishSnapshots();
        return verdictFromLedgerError(err);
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
    const st = h.engine.ledger.statsAtomic();
    if (st.live_slots > 0 or st.failed_slots > 0 or st.ending_slots > 0) return 0;
    const freed_blocks = trimEmptyExtraBlocks(model).freed_bytes;
    return freed_blocks + trimLastTurn(model);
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

    const chk = h.checkSlotStep(slot, null, delta);
    if (!chk.isOk()) return chk;
    const pos_offset = h.slotSeqLen(slot);
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != pos_offset) {
            h.poisonSlot(slot);
            h.publishSnapshots();
            return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
        }
    }
    const lease = h.bindTokensStep(slot, tokens) catch |err| return verdictFromLedgerError(err);
    exec_fn(exec_ctx, slot, tokens, row_sink) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        if (log_errors) std.log.err("qwen4 metal prefill_all_logits failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Test-only entry point exercising `prefillAllLogitsSlice`'s real `Ledger.bind` / poison-on-error /
/// `Ledger.complete` transition on CPU without requiring a Metal device.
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
    const chk = h.checkSlotStep(slot, null, delta);
    if (!chk.isOk()) return chk;
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            const run = h.convertTokensI32(tokens) catch |err| return verdictFromLedgerError(err);
            var lease: quickcache.LeaseToken = undefined;
            const begun = h.beginCudaStep(&.{slot}, &.{run}, &lease);
            if (!begun.isOk()) return begun;
            const sm = &c.slots[slot];
            sm.dirty = true;
            sm.mtp_synced = false;
            c.exec.prefillAllLogitsSlot(slot, tokens, sm.pos, row_sink) catch |err|
                return h.failCudaStep(&.{slot}, lease, "prefill_all_logits", err);
            sm.pos += delta;
            return h.finishCudaStep(lease);
        }
        if (h.cuda_hint_gpu) |*ch| {
            if (slot >= ch.max_slots) return Verdict.refuse(.failed, "invalid qwen4 cuda-hint slot");
            const run = h.convertTokensI32(tokens) catch |err| return verdictFromLedgerError(err);
            var lease: quickcache.LeaseToken = undefined;
            const begun = h.beginCudaStep(&.{slot}, &.{run}, &lease);
            if (!begun.isOk()) return begun;
            ch.exec.prefillAllLogits(slot, tokens, row_sink) catch |err|
                return h.failCudaStep(&.{slot}, lease, "hint prefill_all_logits", err);
            return h.finishCudaStep(lease);
        }
    }
    if (h.rdna_hint) |*rh| {
        const pos_offset = h.slotSeqLen(slot);
        if (executorSlotPos(h, slot)) |exec_pos| {
            if (exec_pos != pos_offset) {
                h.poisonSlot(slot);
                h.publishSnapshots();
                return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
            }
        }
        const lease = h.bindTokensStep(slot, tokens) catch |err| return verdictFromLedgerError(err);
        _ = rh.prefillAllLogits(slot, tokens, pos_offset, row_sink) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna-hint prefill_all_logits failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_gpu) |*r| {
        const pos_offset = h.slotSeqLen(slot);
        if (executorSlotPos(h, slot)) |exec_pos| {
            if (exec_pos != pos_offset) {
                h.poisonSlot(slot);
                h.publishSnapshots();
                return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
            }
        }
        const lease = h.bindTokensStep(slot, tokens) catch |err| return verdictFromLedgerError(err);
        r.prefillAllLogits(slot, tokens, pos_offset, row_sink) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna prefill_all_logits failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound in config-only mode");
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

/// Runs prompt prefill for `seq`. Must be called from the `Ledger` owner thread.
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
    const chk = h.checkSlotStep(slot, null, 1);
    if (!chk.isOk()) return chk;
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            var next: [1]i32 = undefined;
            const v = decodeCudaTokens(h, &.{slot}, &.{token}, &next, null, c.logits_scratch);
            if (!v.isOk()) return v;
            noteCudaSlot0Token(c, slot, next[0]);
            out_row.* = c.logits_scratch[0..h.engine.cfg.vocab_size];
            return Verdict.ok;
        }
        if (h.cuda_hint_gpu) |*ch| {
            var next: [1]i32 = undefined;
            const v = decodeCudaTokens(h, &.{slot}, &.{token}, &next, null, ch.logits_scratch);
            if (!v.isOk()) return v;
            out_row.* = ch.logits_scratch[0..h.engine.cfg.vocab_size];
            return Verdict.ok;
        }
    }
    if (h.rdna_gpu == null and h.rdna_hint == null and h.gpu == null) {
        return Verdict.refuse(.unsupported, "gpu executor not bound in config-only mode");
    }
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != h.slotSeqLen(slot)) {
            h.poisonSlot(slot);
            h.publishSnapshots();
            return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
        }
    }
    const one = [_]u32{token};
    const lease = h.bindTokensStep(slot, &one) catch |err| return verdictFromLedgerError(err);
    if (h.rdna_hint) |*rh| {
        const sids = [_]u32{slot};
        const toks = [_]u32{token};
        rh.decodeStep(&sids, &toks) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna-hint decode_step failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        const row = rh.logitsRow(0) orelse return Verdict.refuse(.failed, "rdna-hint logits row out of bounds");
        out_row.* = row[0..h.engine.cfg.vocab_size];
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_gpu) |*r| {
        const sids = [_]u32{slot};
        const toks = [_]u32{token};
        r.decodeStep(&sids, &toks) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna decode_step failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        const row = r.logitsRow(0) orelse return Verdict.refuse(.failed, "rdna logits row out of bounds");
        out_row.* = row[0..h.engine.cfg.vocab_size];
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = &h.gpu.?;
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.runForwardStep(slot, &one, .decode_batch, true, ple_ptr, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal decode_step failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    out_row.* = logitsRowSlice(gpu, slot, 0, h.engine.cfg.vocab_size);
    h.publishSnapshots();
    return Verdict.ok;
}

/// Active async batched decode lease held between `submitBatchDecode*` and `finishBatchDecode*`
/// so the host can stream step `t - 1`'s tokens to the server while step `t` runs on GPU.
pub const BatchDecodeLease = struct {
    lease: quickcache.LeaseToken,
    /// Of the executor: until the next step for several requests.
    slots: []const u32,
    count: usize = 0,
    greedy: bool = false,
    k_req: u32 = 0,
};

pub const BatchDecodeOutcome = metal_exec.MetalExecutor.BatchedDecodeOutcome;

const GroupCall = metal_exec.MetalExecutor.GroupCall;

/// A call for several requests that has its lease.
const BoundGroup = struct {
    lease: quickcache.LeaseToken,
    /// Requests that got a verify capture for this call. In `step_work`.
    lent: []const u32,

    fn returnCaptures(gpu: *metal_exec.MetalExecutor, lent: []const u32) void {
        for (lent) |slot| gpu.returnVerifyCapture(slot);
    }
};

/// Binds a call for several requests, but only if every one of them can take part. One lease stands for all of them, so
/// nothing that only one request is to blame for may come up after this.
///
/// After a refusal nothing has changed. `refused` has an entry for each request (or none at all, if the caller does not
/// need them): why it cannot take part. Without any reason the call as a whole is not possible.
fn bindGroup(h: *Handle, gpu: *metal_exec.MetalExecutor, call: GroupCall, refused: []?Verdict, out: *BoundGroup) Verdict {
    @memset(refused, null);
    if (gpu.hasPendingBatchedDecode()) return Verdict.named(.busy, "GroupStepRunning");
    const n = call.requests();
    if (n == 0 or n > gpu.groupRequests() or (call == .step and call.step.rows.len != n)) {
        return Verdict.refuse(.failed, "metal group call invalid shape");
    }
    std.debug.assert(refused.len == 0 or refused.len == n);
    const lists = h.startStep(n) catch |err| return verdictFromLedgerError(err);

    var first_refusal: ?Verdict = null;
    for (0..n) |i| {
        const committed: u32 = if (call.commitOf(i)) |cm| cm.accepted +| 1 else 0;
        const v = h.checkSlotInStep(call.slot(i), committed +| call.rowsOf(i));
        if (v.isOk()) continue;
        if (refused.len > 0) refused[i] = v;
        if (first_refusal == null) first_refusal = v;
    }
    if (first_refusal) |v| return v;

    // If the call is refused, only the loans made here end. A request can hold one from a step that it has not committed.
    var n_lent: usize = 0;
    for (0..n) |i| {
        if (call.rowsOf(i) < 2) continue;
        const slot = call.slot(i);
        const had = if (gpu.slotStateConstPtr(slot)) |st| st.verify_capture != null else false;
        gpu.lendVerifyCapture(slot) catch |err| {
            BoundGroup.returnCaptures(gpu, lists.lent[0..n_lent]);
            return verdictFromPreGpuError(err);
        };
        if (had) continue;
        lists.lent[n_lent] = slot;
        n_lent += 1;
    }
    const lent = lists.lent[0..n_lent];

    const n_refused = gpu.planGroupStep(call, lists.refused) catch |err| {
        BoundGroup.returnCaptures(gpu, lent);
        return verdictFromPreGpuError(err);
    };
    if (n_refused > 0) {
        BoundGroup.returnCaptures(gpu, lent);
        for (lists.refused, 0..) |why, i| {
            const v = Verdict.named(.failed, @errorName(why orelse continue));
            if (refused.len > 0) refused[i] = v;
            if (first_refusal == null) first_refusal = v;
        }
        return first_refusal.?;
    }

    var first: usize = 0;
    for (lists.items, lists.tokens, 0..) |*item, *buf, i| {
        // Drafts are not part of the sequence before they are accepted.
        const appended: []const u32 = if (call.commitOf(i)) |cm| cm.verified_tokens else switch (call) {
            .step => |c| if (c.rows[i] == 1) c.tokens[first..][0..1] else &.{},
            .plain => |c| c.tokens[i..][0..1],
            .commit_and_step, .commit, .draft => &.{},
        };
        first += call.rowsOf(i);
        for (appended, buf[0..appended.len]) |t, *o| o.* = @intCast(t);
        item.* = .{ .seq = h.gpu_to_seq[call.slot(i)].?, .append = @intCast(appended.len), .tokens = buf[0..appended.len] };
    }
    const lease = h.engine.ledger.bind(LEDGER_QUEUE_ID, lists.items, .{}) catch |err| {
        BoundGroup.returnCaptures(gpu, lent);
        return verdictFromLedgerError(err);
    };
    gpu.group_call_sent = false;
    out.* = .{ .lease = lease, .lent = lent };
    return Verdict.ok;
}

/// Ends the lease of a call for several requests that the executor did not do. If its work never went to the GPU, the
/// requests are as before the call. Else nobody knows what the GPU has written, so all of them end.
fn dropGroup(h: *Handle, gpu: *metal_exec.MetalExecutor, call: GroupCall, bound: BoundGroup, refused: []?Verdict, err: metal_exec.ExecutorError) Verdict {
    if (gpu.group_call_sent) {
        const text = "qwen4 metal {s} for {d} requests failed in its GPU work: {s}";
        const args = .{ @tagName(call), call.requests(), @errorName(err) };
        // An error line makes a test fail, and this one is made on purpose.
        const wanted = (comptime @import("builtin").is_test) and gpu.group_fault_for_test != null;
        if (wanted) std.log.warn(text, args) else std.log.err(text, args);
    }
    const v = Verdict.named(.failed, @errorName(err));
    BoundGroup.returnCaptures(gpu, bound.lent);
    var all_end = gpu.group_call_sent;
    h.engine.ledger.complete(bound.lease, if (all_end) .failed else .cancelled) catch |complete_err| {
        // The lease stays, and the next one for any of them would be refused.
        std.log.err("qwen4 metal {s}: the lease does not end: {s}", .{ @tagName(call), @errorName(complete_err) });
        all_end = true;
    };
    if (all_end) {
        for (0..call.requests()) |i| {
            h.poisonSlot(call.slot(i));
            gpu.resetSlotStateForce(call.slot(i));
        }
        @memset(refused, v);
    }
    h.publishSnapshots();
    return v;
}

/// One greedy step for several requests, `rows[i]` rows for `slots[i]`: its next token, then its drafts in a line.
/// A request with one row is a token further after `finishBatchDecodeGreedy`. One with drafts is not: it moves with its
/// own commit (`commitSpeculative`, `commitAndDraftNextTree`), or it ends. The next group step waits for that.
/// `refused`: see `bindGroup`.
pub fn submitGroupGreedy(
    model: *anyopaque,
    slots: []const u32,
    tokens: []const u32,
    rows: []const u32,
    refused: []?Verdict,
    out_lease: *BatchDecodeLease,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const call: GroupCall = .{ .step = .{ .slots = slots, .tokens = tokens, .rows = rows } };
    var bound: BoundGroup = undefined;
    const v = bindGroup(h, gpu, call, refused, &bound);
    if (!v.isOk()) return v;
    const ple_nh = if (h.engine.ple_ngram) |*nh| nh else null;
    gpu.submitGroupGreedy(slots, tokens, rows, ple_nh, &h.engine.telemetry) catch |err| return dropGroup(h, gpu, call, bound, refused, err);
    out_lease.* = .{ .lease = bound.lease, .slots = gpu.pending_batched.?.slots, .count = slots.len, .greedy = true };
    return Verdict.ok;
}

pub fn finishBatchDecodeGreedy(
    model: *anyopaque,
    batch: BatchDecodeLease,
    out_outcome: *BatchDecodeOutcome,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    out_outcome.* = gpu.finishBatchedDecodeGreedy(&h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(batch.lease, .failed) catch {};
        for (batch.slots[0..batch.count]) |sl| {
            h.poisonSlot(sl);
            gpu.resetSlotStateForce(sl);
        }
        std.log.err("qwen4 metal finishBatchedDecodeGreedy failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(batch.lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    // Per-row NaN isolation: poison & force-reset ONLY non-finite rows; healthy rows stay live.
    for (0..out_outcome.count) |bi| {
        if (!out_outcome.row_finite[bi] and !out_outcome.gone[bi]) {
            const bad_sl = batch.slots[bi];
            h.poisonSlot(bad_sl);
            gpu.resetSlotStateForce(bad_sl);
        }
    }
    h.publishSnapshots();
    return Verdict.ok;
}

pub fn submitBatchDecodeTopK(
    model: *anyopaque,
    slots: []const u32,
    tokens: []const u32,
    k_req: u32,
    refused: []?Verdict,
    out_lease: *BatchDecodeLease,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const call: GroupCall = .{ .plain = .{ .slots = slots, .tokens = tokens } };
    var bound: BoundGroup = undefined;
    const v = bindGroup(h, gpu, call, refused, &bound);
    if (!v.isOk()) return v;
    const ple_nh = if (h.engine.ple_ngram) |*nh| nh else null;
    gpu.submitBatchedDecodeTopK(slots, tokens, k_req, ple_nh, &h.engine.telemetry) catch |err| return dropGroup(h, gpu, call, bound, refused, err);
    out_lease.* = .{ .lease = bound.lease,.slots = gpu.pending_batched.?.slots, .count = slots.len, .greedy = false, .k_req = k_req };
    return Verdict.ok;
}

pub fn finishBatchDecodeTopK(
    model: *anyopaque,
    batch: BatchDecodeLease,
    out_vals: []f32,
    out_ids: []i32,
    out_outcome: *BatchDecodeOutcome,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    out_outcome.* = gpu.finishBatchedDecodeTopK(&h.engine.telemetry, out_vals, out_ids) catch |err| {
        h.engine.ledger.complete(batch.lease, .failed) catch {};
        for (batch.slots[0..batch.count]) |sl| {
            h.poisonSlot(sl);
            gpu.resetSlotStateForce(sl);
        }
        std.log.err("qwen4 metal finishBatchedDecodeTopK failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(batch.lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    // Per-row NaN isolation: poison & force-reset ONLY non-finite rows; healthy rows stay live.
    for (0..out_outcome.count) |bi| {
        if (!out_outcome.row_finite[bi] and !out_outcome.gone[bi]) {
            const bad_sl = batch.slots[bi];
            h.poisonSlot(bad_sl);
            gpu.resetSlotStateForce(bad_sl);
        }
    }
    h.publishSnapshots();
    return Verdict.ok;
}

pub fn submitBatchDecode(
    model: *anyopaque,
    slots: []const u32,
    tokens: []const u32,
    refused: []?Verdict,
    out_lease: *BatchDecodeLease,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const call: GroupCall = .{ .plain = .{ .slots = slots, .tokens = tokens } };
    var bound: BoundGroup = undefined;
    const v = bindGroup(h, gpu, call, refused, &bound);
    if (!v.isOk()) return v;
    const ple_nh = if (h.engine.ple_ngram) |*nh| nh else null;
    gpu.submitBatchedDecode(slots, tokens, ple_nh, &h.engine.telemetry) catch |err| return dropGroup(h, gpu, call, bound, refused, err);
    out_lease.* = .{ .lease = bound.lease,.slots = gpu.pending_batched.?.slots, .count = slots.len, .greedy = false };
    return Verdict.ok;
}

pub fn finishBatchDecode(
    model: *anyopaque,
    batch: BatchDecodeLease,
    out_logits: []f32,
    out_outcome: *BatchDecodeOutcome,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const vocab: usize = h.engine.cfg.vocab_size;
    const need = batch.count * vocab;
    if (out_logits.len < need) return Verdict.refuse(.failed, "decode_batch out_logits buffer too small");
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    out_outcome.* = gpu.finishBatchedDecode(&h.engine.telemetry, out_logits[0..need]) catch |err| {
        h.engine.ledger.complete(batch.lease, .failed) catch {};
        for (batch.slots[0..batch.count]) |sl| {
            h.poisonSlot(sl);
            gpu.resetSlotStateForce(sl);
        }
        std.log.err("qwen4 metal finishBatchedDecode failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(batch.lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    for (0..out_outcome.count) |bi| {
        if (!out_outcome.row_finite[bi] and !out_outcome.gone[bi]) {
            const bad_sl = batch.slots[bi];
            h.poisonSlot(bad_sl);
            gpu.resetSlotStateForce(bad_sl);
        }
    }
    h.publishSnapshots();
    return Verdict.ok;
}

/// One step for several requests with all their logits, for `cDecodeStep`. A row that is not finite makes its own request
/// unusable, and the verdict is not ok and names it. The others are a token further, so the host gets all rows also then:
/// `written` is set as soon as the step has run. The bad row is all NaN.
fn decodeBatchSlice(model: *anyopaque, slots: []const u32, tokens: []const u32, out_logits: []f32, written: *usize) Verdict {
    var lease: BatchDecodeLease = undefined;
    const submitted = submitBatchDecode(model, slots, tokens, &.{}, &lease);
    if (!submitted.isOk()) return submitted;
    var outcome: BatchDecodeOutcome = undefined;
    const finished = finishBatchDecode(model, lease, out_logits, &outcome);
    if (!finished.isOk()) return finished;
    written.* = out_logits.len;
    const vocab = out_logits.len / slots.len;
    var verdict = Verdict.ok;
    for (outcome.row_finite, slots, 0..) |finite, slot, i| {
        if (finite) continue;
        @memset(out_logits[i * vocab ..][0..vocab], std.math.nan(f32));
        if (!verdict.isOk()) continue;
        var why: [96]u8 = undefined;
        verdict = Verdict.named(.failed, std.fmt.bufPrint(&why, "NonFiniteLogits in row {d} (slot {d}), the other rows are good", .{ i, slot }) catch unreachable);
    }
    return verdict;
}

/// Runs batched decode (up to `MetalExecutor.groupRequests`). Must be called from the `Ledger` owner thread.
///
/// On Metal with two or more sequences, a verdict that starts with `NonFiniteLogits` still comes with all rows
/// (`out_logits_len`). The row that it names is all NaN, and its sequence is not usable any more. The other sequences
/// are one token further, so the host must take their rows and not repeat the call. After every other refusal
/// `out_logits_len` is 0.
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
        const chk = h.checkSlotInStep(sl, 1);
        if (!chk.isOk()) return chk;
        for (seqs.slice()[0..idx]) |prev_sq| {
            if (prev_sq == sq) {
                return Verdict.refuse(.failed, "decode_step duplicate slot in batch");
            }
        }
    }
    if (comptime has_cuda_runtime) {
        if (h.cuda_hint_gpu != null) {
            if (seqs.len > 1) {
                return Verdict.refuse(.unsupported, "qwen4 cuda-hint does not support batched multi-slot decode; use max_concurrent=1");
            }
            const sl = slotFromSeq(seqs.slice()[0]).?;
            var next: [1]i32 = undefined;
            const v = decodeCudaTokens(h, &.{sl}, tokens.slice()[0..1], &next, null, out_logits[0..vocab]);
            if (!v.isOk()) return v;
            out_logits_len.* = need;
            return Verdict.ok;
        }
        if (h.cuda_gpu) |*c| {
            if (seqs.len > routes_mod.cuda.MAX_CONCURRENT_SLOTS) {
                return Verdict.refuse(.failed, "cuda decode_step batch exceeds B=16");
            }
            var slot_buf: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = undefined;
            var next: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
            for (seqs.slice(), 0..) |sq, i| slot_buf[i] = slotFromSeq(sq).?;
            const v = decodeCudaTokens(h, slot_buf[0..seqs.len], tokens.slice(), next[0..seqs.len], null, out_logits[0..need]);
            if (!v.isOk()) return v;
            // The non-speculative batch graph does not advance the MTP drafter.
            for (slot_buf[0..seqs.len]) |sl| c.slots[sl].mtp_synced = false;
            out_logits_len.* = need;
            return Verdict.ok;
        }
    }
    if (h.rdna_hint) |*rh| {
        if (seqs.len > rdna_exec.MAX_DECODE_BATCH) {
            return Verdict.refuse(.failed, "rdna-hint decode_step batch exceeds B=8");
        }
        var slot_buf: [rdna_exec.MAX_DECODE_BATCH]u32 = undefined;
        var tok_i32_arr: [rdna_exec.MAX_DECODE_BATCH]i32 = undefined;
        var items: [rdna_exec.MAX_DECODE_BATCH]quickcache.BindItem = undefined;
        for (seqs.slice(), tokens.slice(), 0..) |sq, tok, i| {
            slot_buf[i] = slotFromSeq(sq).?;
            if (tok > std.math.maxInt(i32)) return Verdict.refuse(.failed, "decode_step token out of range");
            tok_i32_arr[i] = @intCast(tok);
            const seq = h.resolveSeq(slot_buf[i]) catch return Verdict.refuse(.failed, "invalid qwen4 slot");
            items[i] = .{ .seq = seq, .append = 1, .tokens = tok_i32_arr[i .. i + 1] };
        }
        const lease = h.engine.ledger.bind(LEDGER_QUEUE_ID, items[0..seqs.len], .{}) catch |err| return verdictFromLedgerError(err);
        rh.decodeStep(slot_buf[0..seqs.len], tokens.slice()) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna-hint decode_step failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        for (0..seqs.len) |i| {
            const row = rh.logitsRow(i) orelse return Verdict.refuse(.failed, "rdna-hint logits row out of bounds");
            @memcpy(out_logits[i * vocab .. (i + 1) * vocab], row[0..vocab]);
        }
        out_logits_len.* = need;
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_gpu) |*r| {
        if (seqs.len > rdna_exec.MAX_DECODE_BATCH) {
            return Verdict.refuse(.failed, "rdna decode_step batch exceeds B=8");
        }
        var slot_buf: [rdna_exec.MAX_DECODE_BATCH]u32 = undefined;
        var tok_i32_arr: [rdna_exec.MAX_DECODE_BATCH]i32 = undefined;
        var items: [rdna_exec.MAX_DECODE_BATCH]quickcache.BindItem = undefined;
        for (seqs.slice(), tokens.slice(), 0..) |sq, tok, i| {
            slot_buf[i] = slotFromSeq(sq).?;
            if (tok > std.math.maxInt(i32)) return Verdict.refuse(.failed, "decode_step token out of range");
            tok_i32_arr[i] = @intCast(tok);
            const seq = h.resolveSeq(slot_buf[i]) catch return Verdict.refuse(.failed, "invalid qwen4 slot");
            items[i] = .{ .seq = seq, .append = 1, .tokens = tok_i32_arr[i .. i + 1] };
        }
        const lease = h.engine.ledger.bind(LEDGER_QUEUE_ID, items[0..seqs.len], .{}) catch |err| return verdictFromLedgerError(err);
        r.decodeStep(slot_buf[0..seqs.len], tokens.slice()) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna decode_step failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        for (0..seqs.len) |i| {
            const row = r.logitsRow(i) orelse return Verdict.refuse(.failed, "rdna logits row out of bounds");
            @memcpy(out_logits[i * vocab .. (i + 1) * vocab], row[0..vocab]);
        }
        out_logits_len.* = need;
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.gpu) |*g| if (seqs.len >= 2) {
        if (seqs.len > g.groupRequests()) {
            return Verdict.refuse(.failed, "metal decode_step has more requests than one step takes");
        }
        const slots = h.allocator.alloc(u32, seqs.len) catch |err| return verdictFromLedgerError(err);
        defer h.allocator.free(slots);
        for (seqs.slice(), slots) |sq, *slot| slot.* = slotFromSeq(sq).?;
        return decodeBatchSlice(model, slots, tokens.slice(), out_logits[0..need], out_logits_len);
    };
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
    const chk = h.checkSlotStep(slot, null, 0);
    if (!chk.isOk()) return chk;
    if (h.rdna_gpu) |*r| {
        const cap = @min(max_draft, r.maxDraftTokens());
        if (cap == 0) {
            out_n_draft.* = 0;
            return Verdict.ok;
        }
        const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
        const n = r.draftStep(slot, last_token, cap, out_draft_tokens[0..cap]) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            h.poisonSlot(slot);
            std.log.err("qwen4 rdna draft_step failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
        if (out_draft_probs) |probs| {
            for (0..n) |i| probs[i] = 1.0;
        }
        out_n_draft.* = n;
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_hint) |*rh| {
        const cap = @min(max_draft, rh.maxDraftTokens());
        if (cap == 0) {
            out_n_draft.* = 0;
            return Verdict.ok;
        }
        const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
        const n = rh.draftStep(slot, last_token, cap, out_draft_tokens[0..cap]) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            h.poisonSlot(slot);
            std.log.err("qwen4 rdna_hint draft_step failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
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
    const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
    const n = gpu.draftStep(slot, last_token, cap, out_draft_tokens[0..cap]) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        h.poisonSlot(slot);
        std.log.err("qwen4 metal draft_step failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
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
    return Verdict.named(switch (err) {
        error.VerifyUnsupported => .unsupported,
        // The request is fine and can go on after the step.
        error.GroupStepRunning => .busy,
        else => .failed,
    }, @errorName(err));
}

test "vtable: a request that must wait for a step of several requests is busy and not failed" {
    const Code = Verdict.Code;
    try std.testing.expectEqual(Code.busy, verdictFromPreGpuError(error.GroupStepRunning).code);
    try std.testing.expectEqual(Code.unsupported, verdictFromPreGpuError(error.VerifyUnsupported).code);
    try std.testing.expectEqual(Code.failed, verdictFromPreGpuError(error.InvalidSlot).code);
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
    const chk = h.checkSlotStep(slot, null, 0);
    if (!chk.isOk()) return chk;
    if (h.rdna_gpu) |*r| {
        const max_d = r.maxDraftTokens();
        if (validateVerifyStepArgs(draft_tokens.len, max_d > 0, max_d, max_d)) |refusal| {
            return refusal;
        }
        const total = 1 + draft_tokens.len;
        if (out_rows.len < total) return Verdict.refuse(.failed, "out_rows buffer too small");
        const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
        r.verifyLinearChain(slot, root_token, draft_tokens.slice()) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            h.poisonSlot(slot);
            std.log.err("qwen4 rdna verifyLinearSlice failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
        const vocab: usize = h.engine.cfg.vocab_size;
        for (0..total) |i| {
            const row = r.logitsRow(i) orelse return Verdict.refuse(.failed, "rdna verify logits row out of bounds");
            out_rows[i] = row[0..vocab];
        }
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_hint) |*rh| {
        const max_d = rh.maxDraftTokens();
        if (validateVerifyStepArgs(draft_tokens.len, max_d > 0, max_d, max_d)) |refusal| {
            return refusal;
        }
        const total = 1 + draft_tokens.len;
        if (out_rows.len < total) return Verdict.refuse(.failed, "out_rows buffer too small");
        const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
        rh.verifyLinearChain(slot, root_token, draft_tokens.slice()) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            h.poisonSlot(slot);
            std.log.err("qwen4 rdna_hint verifyLinearSlice failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
        const vocab: usize = h.engine.cfg.vocab_size;
        for (0..total) |i| {
            const row = rh.logitsRow(i) orelse return Verdict.refuse(.failed, "rdna_hint verify logits row out of bounds");
            out_rows[i] = row[0..vocab];
        }
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound in config-only mode");
    const max_d = @max(gpu.maxDraftTokens(), gpu.maxCopyDraftTokens());
    if (validateVerifyStepArgs(draft_tokens.len, gpu.verify_ready, max_d, max_d)) |refusal| {
        return refusal;
    }
    const total = 1 + draft_tokens.len;
    if (out_rows.len < total) return Verdict.refuse(.failed, "out_rows buffer too small");
    // Pre-GPU verify eligibility check BEFORE `Ledger.bind` so `.unsupported` refusals (e.g. steps
    // crossing the dense/sparse boundary) never poison a healthy slot!
    gpu.validateVerifyLinear(slot, draft_tokens.len) catch |err| return verdictFromPreGpuError(err);
    const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.verifyLinearChain(slot, root_token, draft_tokens.slice(), ple_ptr, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        if (err == error.VerifyUnsupported) {
            h.publishSnapshots();
            return Verdict.named(.unsupported, @errorName(err));
        }
        h.poisonSlot(slot);
        std.log.err("qwen4 metal verifyLinearSlice failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, 0);
    if (!chk.isOk()) return chk;
    if (h.rdna_gpu != null or h.rdna_hint != null) {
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
    if (h.rdna_hint) |*rh| return rh.activeDrafterKind();
    if (h.cuda_gpu) |*c| return if (c.dflash2 != null) .dflash2 else if (c.mtp != null) .mtp else null;
    if (h.cuda_hint_gpu) |*ch| return ch.activeDrafterKind();
    return null;
}

/// Times the MTP rounds once on an idle slot at engine startup.
pub fn calibrateMtpRounds(model: *anyopaque, slot: u32) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.rdna_gpu) |*r| {
        _ = r.ensureMtpRoundLadder(slot);
        return;
    }
    if (h.rdna_hint) |*rh| {
        _ = rh.ensureMtpRoundLadder(slot);
        return;
    }
    const gpu = if (h.gpu) |*g| g else return;
    const ple_nh: ?*const @import("shared/ple_hash.zig").NgramHash = if (h.engine.ple_ngram) |*nh| nh else null;
    gpu.calibrateMtpRounds(slot, ple_nh);
}

/// The MTP round times that hold at `kv_pos`; never times anything on the request path.
pub fn mtpRoundLadderAt(model: *anyopaque, kv_pos: u32) ?spec_decode.quickdraft.RoundLadder {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.rdna_gpu) |*r| return r.getMtpRoundLadder();
    if (h.rdna_hint) |*rh| return rh.getMtpRoundLadder();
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
    if (h.rdna_gpu) |*r| return r.maxDraftAt(kv_pos);
    if (h.rdna_hint) |*rh| return rh.maxDraftAt(kv_pos);
    const gpu = if (h.gpu) |*g| g else return std.math.maxInt(u32);
    return gpu.maxDraftAt(kv_pos);
}

/// Enables/disables per-slot MTP trunk observation (`encodeObserveTrunk`).
pub fn setSlotMtpObserveEnabled(model: *anyopaque, slot: u32, enabled: bool) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.rdna_gpu) |*r| {
        r.setSlotMtpObserveEnabled(slot, enabled);
        return;
    }
    if (h.rdna_hint) |*rh| {
        rh.setSlotMtpObserveEnabled(slot, enabled);
        return;
    }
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
    const chk = h.checkSlotStep(slot, null, 0);
    if (!chk.isOk()) return chk;
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const cap = @min(max_draft, gpu.maxDraftTokens());
    if (cap == 0) {
        out_tree.* = spec_tree.SpecTree.fromLinearChain(root_token, &.{}) catch unreachable;
        return Verdict.ok;
    }
    gpu.validateDraftSpeculativeTree(slot) catch |err| return verdictFromPreGpuError(err);
    const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
    out_tree.* = gpu.draftSpeculativeTree(slot, root_token, cap, end_tokens, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        h.poisonSlot(slot);
        std.log.err("qwen4 metal draftSpeculativeTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, 0);
    if (!chk.isOk()) return chk;
    if (h.rdna_gpu) |*r| {
        if (!tree.isLinearChain() or tree.len == 0 or out_verify_argmax.len < tree.len) {
            return Verdict.refuse(.unsupported, "rdna verifySpeculativeTree requires linear chain");
        }
        const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
        r.verifyLinearChainGreedy(slot, tree.tokens[0], tree.tokens[1..tree.len], out_verify_argmax[0..tree.len]) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna verifySpeculativeTree failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_hint) |*rh| {
        if (!tree.isLinearChain() or tree.len == 0 or out_verify_argmax.len < tree.len) {
            return Verdict.refuse(.unsupported, "rdna_hint verifySpeculativeTree requires linear chain");
        }
        const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
        rh.verifyLinearChainGreedy(slot, tree.tokens[0], tree.tokens[1..tree.len], out_verify_argmax[0..tree.len]) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna_hint verifySpeculativeTree failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateVerifyTree(slot, tree, out_verify_argmax.len, null, null, null) catch |err| return verdictFromPreGpuError(err);
    const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.verifySpeculativeTree(slot, tree, out_verify_argmax, ple_ptr, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        if (err == error.VerifyUnsupported) {
            h.publishSnapshots();
            return Verdict.named(.unsupported, @errorName(err));
        }
        h.poisonSlot(slot);
        std.log.err("qwen4 metal verifySpeculativeTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, 0);
    if (!chk.isOk()) return chk;
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    if (out_verify_logits.len < tree.len) return Verdict.refuse(.failed, "out_verify_logits buffer too small");
    gpu.validateVerifyTree(slot, tree, null, out_verify_logits.len, null, null) catch |err| return verdictFromPreGpuError(err);
    const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.verifySpeculativeTreeLogits(slot, tree, out_verify_logits[0..tree.len], ple_ptr, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        if (err == error.VerifyUnsupported) {
            h.publishSnapshots();
            return Verdict.named(.unsupported, @errorName(err));
        }
        h.poisonSlot(slot);
        std.log.err("qwen4 metal verifySpeculativeTreeLogits failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, 0);
    if (!chk.isOk()) return chk;
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const need = @as(usize, tree.len) * @as(usize, k_req);
    if (out_vals.len < need or out_ids.len < need) return Verdict.refuse(.failed, "out_verify_topk buffer too small");
    gpu.validateVerifyTree(slot, tree, null, null, k_req, @min(out_vals.len, out_ids.len)) catch |err| return verdictFromPreGpuError(err);
    const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.verifySpeculativeTreeTopK(slot, tree, k_req, out_vals[0..need], out_ids[0..need], ple_ptr, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        if (err == error.VerifyUnsupported) {
            h.publishSnapshots();
            return Verdict.named(.unsupported, @errorName(err));
        }
        h.poisonSlot(slot);
        std.log.err("qwen4 metal verifySpeculativeTreeTopK failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, 1);
    if (!chk.isOk()) return chk;
    if (h.rdna_gpu == null and h.rdna_hint == null and h.gpu == null and h.cuda_gpu == null and h.cuda_hint_gpu == null) {
        return Verdict.refuse(.unsupported, "gpu executor not bound in config-only mode");
    }
    if (k_req == 0 or k_req > @import("qwen4_model").dispatch.MAX_GPU_TOPK or out_vals.len < k_req or out_ids.len < k_req) {
        return Verdict.refuse(.failed, "decodeStepTopK buffer too small");
    }
    if (comptime has_cuda_runtime) {
        if (h.cuda_hint_gpu) |*ch| {
            if (k_req != 1) {
                return Verdict.refuse(.unsupported, "qwen4 cuda-hint decodeStepTopK supports greedy Top-K=1 (use decodeStepCudaSampled for stochastic)");
            }
            const v = decodeCudaTokens(h, &.{slot}, &.{token}, out_ids[0..1], null, null);
            if (!v.isOk()) return v;
            out_vals[0] = ch.exec.readLastGreedyVal() catch |err| {
                h.poisonSlot(slot);
                std.log.err("qwen4 cuda-hint decodeStepTopK logit readback failed (slot={d}): {s}", .{ slot, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            return Verdict.ok;
        }
        if (h.cuda_gpu) |*c| {
            if (k_req != 1) {
                return Verdict.refuse(.unsupported, "qwen4 cuda decodeStepTopK supports greedy Top-K=1 (use decodeStepCudaSampled for stochastic)");
            }
            const v = decodeCudaTokens(h, &.{slot}, &.{token}, out_ids[0..1], null, null);
            if (!v.isOk()) return v;
            noteCudaSlot0Token(c, slot, out_ids[0]);
            out_vals[0] = c.exec.readHeadLogit(0, out_ids[0]) catch |err| {
                h.poisonSlot(slot);
                std.log.err("qwen4 cuda decodeStepTopK logit readback failed (slot={d}): {s}", .{ slot, @errorName(err) });
                h.publishSnapshots();
                return Verdict.named(.failed, @errorName(err));
            };
            return Verdict.ok;
        }
    }
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != h.slotSeqLen(slot)) {
            h.poisonSlot(slot);
            h.publishSnapshots();
            return Verdict.refuse(.failed, "qwen4 slot executor position diverged from engine position");
        }
    }
    const one = [_]u32{token};
    const lease = h.bindTokensStep(slot, &one) catch |err| return verdictFromLedgerError(err);
    if (h.rdna_hint) |*rh| {
        rh.decodeStepTopK(slot, token, k_req, out_vals[0..k_req], out_ids[0..k_req]) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna-hint decodeStepTopK failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_gpu) |*r| {
        r.decodeStepTopK(slot, token, k_req, out_vals[0..k_req], out_ids[0..k_req]) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna decodeStepTopK failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = &h.gpu.?;
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    _ = gpu.runDecodeStepTopK(slot, token, k_req, out_vals[0..k_req], out_ids[0..k_req], ple_ptr, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal decodeStepTopK failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, 1);
    if (!chk.isOk()) return chk;
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound");
    if (executorSlotPos(h, slot)) |exec_pos| {
        if (exec_pos != h.slotSeqLen(slot)) {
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
    const chk = h.checkSlotStep(slot, null, 2);
    if (!chk.isOk()) return chk;
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound");
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    gpu.submitPlainGreedyNext(slot, host_has_model_mask, ple_ptr, &h.engine.telemetry) catch |err| {
        std.log.err("qwen4 metal submitPlainGreedyNext failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    return Verdict.ok;
}

/// Awaits the oldest in-flight plain-greedy step, advances slot/Ledger cursors ONLY on finite
/// success (leaving the sequence `.failed` on failure/non-finite), and writes the greedy token ID.
pub fn finishPlainGreedyStep(
    model: *anyopaque,
    slot: u32,
    out_token: *u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const chk = h.checkSlotStep(slot, null, 1);
    if (!chk.isOk()) return chk;
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound");
    const fed_tok: u32 = if (gpu.pending_plain_len > 0 and gpu.pending_plain[0] != null and gpu.pending_plain[0].?.fed_token != null)
        gpu.pending_plain[0].?.fed_token.?
    else if (slot < h.last_plain_greedy_out.len)
        h.last_plain_greedy_out[slot]
    else
        0;
    const one = [_]u32{fed_tok};
    const lease = h.bindTokensStep(slot, &one) catch |err| return verdictFromLedgerError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const tok = gpu.finishPlainGreedyStep(slot, ple_ptr, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal finishPlainGreedyStep failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    if (slot < h.last_plain_greedy_out.len) h.last_plain_greedy_out[slot] = tok;
    out_token.* = tok;
    h.publishSnapshots();
    return Verdict.ok;
}

/// Drains and discards any in-flight plain-greedy steps on `slot` (mandatory before request exit).
pub fn discardPlainGreedyPending(model: *anyopaque, slot: u32) void {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (h.gpu) |*g| g.discardPendingPlainGreedyForSlot(slot);
    if (slot < h.last_plain_greedy_out.len) h.last_plain_greedy_out[slot] = 0;
}

/// True when `model` is a multi-slot (`max_concurrent > 1`) live CUDA SM120/SM121 executor
/// capable of running `decodeStepBatchTop1Cuda` / `decodeStepBatchSampledCuda` (`B = 1..16`).
pub fn supportsCudaBatchedServe(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    return h.cuda_gpu != null and h.engine.active_route == .cuda and h.engine.max_concurrent > 1;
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
    if (samplers.len != slots.len) return Verdict.refuse(.failed, "decodeStepBatchSampledCuda length mismatch");
    return decodeCudaBatch(h, slots, tokens, samplers, out_next_tokens);
}

/// One batched decode step whose tokens the GPU picks. It does not advance the MTP drafter.
fn decodeCudaBatch(h: *Handle, slots: []const u32, tokens: []const u32, samplers: ?[]const CudaSamplerSpec, out_next_tokens: []u32) Verdict {
    if (slots.len > routes_mod.cuda.MAX_CONCURRENT_SLOTS or out_next_tokens.len < slots.len) {
        return Verdict.refuse(.failed, "invalid qwen4 cuda batch");
    }
    var next: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]i32 = undefined;
    const v = decodeCudaTokens(h, slots, tokens, next[0..slots.len], samplers, null);
    if (!v.isOk()) return v;
    for (slots, next[0..slots.len], out_next_tokens[0..slots.len]) |slot, tok, *out| {
        if (h.cuda_gpu) |*c| c.slots[slot].mtp_synced = false;
        out.* = @intCast(tok);
    }
    return Verdict.ok;
}

/// Decodes one token in each of `slots`. The GPU picks `out`: with `samplers`, or else the best token.
fn decodeCudaTokens(
    h: *Handle,
    slots: []const u32,
    tokens: []const u32,
    out: []i32,
    samplers: ?[]const CudaSamplerSpec,
    logits: ?[]f32,
) Verdict {
    if (comptime !has_cuda_runtime) return Verdict.refuse(.unsupported, "cuda gpu executor not bound");
    const max = routes_mod.cuda.MAX_CONCURRENT_SLOTS;
    if (slots.len > max or tokens.len != slots.len) return Verdict.refuse(.failed, "invalid qwen4 cuda batch");
    if (h.cuda_hint_gpu != null and slots.len > 1) {
        return Verdict.refuse(.unsupported, "qwen4 cuda-hint does not support batched multi-slot decode; use max_concurrent=1");
    }
    var toks: [max]i32 = undefined;
    var runs: [max][]const i32 = undefined;
    for (tokens, 0..) |tok, i| {
        toks[i] = std.math.cast(i32, tok) orelse return Verdict.refuse(.failed, "decode_step token out of range");
        runs[i] = toks[i .. i + 1];
    }
    var lease: quickcache.LeaseToken = undefined;
    const begun = h.beginCudaStep(slots, runs[0..slots.len], &lease);
    if (!begun.isOk()) return begun;
    if (h.cuda_hint_gpu) |*ch| {
        const sl = slots[0];
        const pos_u32 = ch.slotPos(sl) orelse 0;
        ch.clearPendingMtp();
        ch.mtp_synced = false;
        const sp_opt: ?cuda_exec.SamplerParams = if (samplers) |s| toCudaSamplerParams(s[0], pos_u32) else null;
        const next_tok = ch.exec.decodeToken(sl, tokens[0], sp_opt, logits) catch |err|
            return h.failCudaStep(slots, lease, "hint decode_step", err);
        out[0] = @intCast(next_tok);
        return h.finishCudaStep(lease);
    }
    const c = &h.cuda_gpu.?;
    var positions: [max]i32 = undefined;
    var params: [max]cuda_exec.SamplerParams = undefined;
    for (slots, 0..) |slot, i| {
        const sm = &c.slots[slot];
        sm.dirty = true;
        positions[i] = @intCast(sm.pos);
        if (samplers) |s| params[i] = toCudaSamplerParams(s[i], sm.pos);
    }
    c.exec.decodeBatchSlotsEx(
        slots,
        toks[0..slots.len],
        positions[0..slots.len],
        out,
        if (samplers != null) params[0..slots.len] else null,
        logits,
    ) catch |err| return h.failCudaStep(slots, lease, "decode_step", err);
    for (slots) |slot| c.slots[slot].pos += 1;
    return h.finishCudaStep(lease);
}

/// After a plain step of slot 0: the MTP drafter catches up from this one token.
fn noteCudaSlot0Token(c: *CudaGpu, slot: u32, next_tok: i32) void {
    if (slot != 0) return;
    c.last_commit_t = 1;
    c.last_commit_pos = c.slots[0].pos - 1;
    c.last_commit_accepted = 0;
    c.last_commit_tokens[0] = next_tok;
}

/// True when `slot` on a CUDA executor is synced with its MTP KV ring (works for slot 0 solo
/// AND all slots `0..max_slots-1` in batched MTP concurrency).
pub fn canRunCudaSpeculativeSlot(model: *anyopaque, slot: u32) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            if (c.dflash2 != null and slot == 0) return c.slots[0].mtp_synced and c.last_commit_t > 0;
            if (c.mtp == null or slot >= c.max_slots or !c.slots[slot].mtp_synced) return false;
            if (slot == 0 and c.max_slots == 1) return c.last_commit_t > 0;
            return c.mtp.?.slot_pend_t[slot] > 0 or (slot == 0 and c.last_commit_t > 0);
        }
        if (h.cuda_hint_gpu) |*ch| {
            return slot == 0 and (ch.dflash2 != null or ch.mtp != null) and ch.mtp_synced and ch.last_commit_t > 0;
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
    return decodeCudaBatch(h, slots, tokens, null, out_next_tokens);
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
    const chk = h.checkSlotStep(slot, null, 0);
    if (!chk.isOk()) return chk;
    out_n_draft.* = 0;
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            const cap = @min(max_draft, c.maxDraftTokens());
            if (slot != 0 or !c.slots[0].mtp_synced or cap == 0 or c.last_commit_t == 0 or out_draft_tokens.len < cap or out_verify_tokens.len < cap + 1) {
                return Verdict.ok;
            }
            if (c.dflash2) |df2| {
                var lease: quickcache.LeaseToken = undefined;
                const begun = h.beginCudaRead(&.{slot}, &.{cap + 1}, &lease);
                if (!begun.isOk()) return begun;
                out_n_draft.* = draftAndVerifyCudaDFlash2Slot0(c, df2, root_token, cap, sampler_opt, out_draft_tokens, out_verify_tokens) catch |err|
                    return h.failCudaStep(&.{slot}, lease, "dflash2 speculative round", err);
                return h.finishCudaStep(lease);
            }
            const m = if (c.mtp) |*mtp| mtp else return Verdict.ok;
            var lease: quickcache.LeaseToken = undefined;
            const begun = h.beginCudaRead(&.{slot}, &.{cap + 1}, &lease);
            if (!begun.isOk()) return begun;
            if (c.pending_mtp_prefill) |pm| {
                c.pending_mtp_prefill = null;
                const next_slice = c.slots[0].prompt_accum.items[pm.next_offset .. pm.next_offset + pm.next_len];
                m.prefillSlot(0, pm.r_addr, next_slice, pm.cell0) catch |err|
                    return h.failCudaStep(&.{slot}, lease, "deferred mtp prefill", err);
            }
            out_n_draft.* = draftAndVerifyCudaSlot0(c, m, root_token, cap, sampler_opt, out_draft_tokens, out_verify_tokens) catch |err|
                return h.failCudaStep(&.{slot}, lease, "speculative round", err);
            return h.finishCudaStep(lease);
        }
        if (h.cuda_hint_gpu) |*ch| {
            const cap = @min(max_draft, ch.maxDraftTokens());
            if (slot != 0 or !ch.mtp_synced or cap == 0 or ch.last_commit_t == 0 or out_draft_tokens.len < cap or out_verify_tokens.len < cap + 1) {
                out_n_draft.* = 0;
                return Verdict.ok;
            }
            if (ch.dflash2) |df2| {
                var lease: quickcache.LeaseToken = undefined;
                const begun = h.beginCudaRead(&.{slot}, &.{cap + 1}, &lease);
                if (!begun.isOk()) return begun;
                const cur_pos = ch.exec.slotPos(0) orelse return h.failCudaStep(&.{slot}, lease, "hint slotPos", error.InvalidSlot);
                var df_ids: [cuda_exec.MAX_VERIFY_T - 1]i32 = @splat(0);
                var df_conf: [cuda_exec.MAX_VERIFY_T - 1]f32 = @splat(0);
                const raw_n = df2.draft(@intCast(root_token), cur_pos, &df_ids, &df_conf) catch |err|
                    return h.failCudaStep(&.{slot}, lease, "hint dflash2.draft", err);
                const max_n: usize = @min(raw_n, cap);
                var keep_n: usize = 0;
                while (keep_n < max_n and ch.cum.keep(df_conf[0..max_n], keep_n)) : (keep_n += 1) {}
                const n_draft_sz: usize = @max(keep_n, @min(max_n, 1));
                for (0..n_draft_sz) |i| ch.last_draft_probs[i] = df_conf[i];
                ch.last_draft_count = n_draft_sz;
                const win_len: usize = 1 + n_draft_sz;
                ch.pending_window_tokens[0] = root_token;
                for (0..n_draft_sz) |i| {
                    const tid: u32 = @intCast(@max(df_ids[i], 0));
                    ch.pending_window_tokens[1 + i] = tid;
                    out_draft_tokens[i] = tid;
                }
                ch.pending_window_len = win_len;
                ch.last_round_root_pos = cur_pos;
                const sp_opt: ?cuda_exec.SamplerParams = if (sampler_opt) |s|
                    toCudaSamplerParams(s, cur_pos)
                else
                    null;
                var verify_out: [cuda_exec.MAX_VERIFY_T]u32 = @splat(0);
                ch.exec.verifyWindowEx(ch.pending_window_tokens[0..win_len], cur_pos, verify_out[0..win_len], sp_opt, null) catch |err|
                    return h.failCudaStep(&.{slot}, lease, "hint verifyWindowEx", err);
                ch.pending_verify_out = verify_out;
                for (0..win_len) |i| out_verify_tokens[i] = verify_out[i];
                out_n_draft.* = @intCast(n_draft_sz);
                return h.finishCudaStep(lease);
            }
            const m = ch.mtp orelse {
                out_n_draft.* = 0;
                return Verdict.ok;
            };
            var lease: quickcache.LeaseToken = undefined;
            const begun = h.beginCudaRead(&.{slot}, &.{cap + 1}, &lease);
            if (!begun.isOk()) return begun;
            if (ch.pending_mtp_tokens.len > 0) {
                defer ch.clearPendingMtp();
                m.prefillFromExec(ch.pending_mtp_tokens, ch.pending_mtp_pos0) catch |err|
                    return h.failCudaStep(&.{slot}, lease, "hint deferred mtp prefill", err);
            }
            var draft_u32: [cuda_exec.MAX_VERIFY_T - 1]u32 = @splat(0);
            const n_draft_sz = m.draft(
                ch.last_commit_t,
                ch.last_commit_tokens[0..ch.last_commit_t],
                ch.last_commit_pos,
                ch.last_commit_accepted,
                draft_u32[0..cap],
                ch.last_draft_probs[0..cap],
                &ch.cum,
            ) catch |err| return h.failCudaStep(&.{slot}, lease, "hint mtp.draft", err);
            ch.last_draft_count = n_draft_sz;
            const win_len: usize = 1 + n_draft_sz;
            ch.pending_window_tokens[0] = root_token;
            for (0..n_draft_sz) |i| {
                ch.pending_window_tokens[1 + i] = draft_u32[i];
                out_draft_tokens[i] = draft_u32[i];
            }
            ch.pending_window_len = win_len;
            const cur_pos = ch.exec.slotPos(0) orelse return h.failCudaStep(&.{slot}, lease, "hint slotPos", error.InvalidSlot);
            ch.last_round_root_pos = cur_pos;
            const sp_opt: ?cuda_exec.SamplerParams = if (sampler_opt) |s|
                toCudaSamplerParams(s, cur_pos)
            else
                null;
            var verify_out: [cuda_exec.MAX_VERIFY_T]u32 = @splat(0);
            ch.exec.verifyWindowEx(ch.pending_window_tokens[0..win_len], cur_pos, verify_out[0..win_len], sp_opt, null) catch |err|
                return h.failCudaStep(&.{slot}, lease, "hint verifyWindowEx", err);
            ch.pending_verify_out = verify_out;
            for (0..win_len) |i| out_verify_tokens[i] = verify_out[i];
            out_n_draft.* = @intCast(n_draft_sz);
            return h.finishCudaStep(lease);
        }
    }
    return Verdict.ok;
}

fn draftAndVerifyCudaDFlash2Slot0(
    c: *CudaGpu,
    df2: *cuda_dflash2.DFlash2Drafter,
    root_token: u32,
    cap: u32,
    sampler_opt: ?CudaSamplerSpec,
    out_draft_tokens: []u32,
    out_verify_tokens: []u32,
) !u32 {
    var df_ids: [cuda_exec.MAX_VERIFY_T - 1]i32 = @splat(0);
    var df_conf: [cuda_exec.MAX_VERIFY_T - 1]f32 = @splat(0);
    const raw_n = try df2.draft(@intCast(root_token), c.slots[0].pos, &df_ids, &df_conf);
    const max_n: usize = @min(raw_n, cap);
    var keep_n: usize = 0;
    while (keep_n < max_n and c.cum.keep(df_conf[0..max_n], keep_n)) : (keep_n += 1) {}
    const min_keep: usize = @min(max_n, 1);
    const n_draft_sz: usize = @max(keep_n, min_keep);
    for (0..n_draft_sz) |i| c.last_draft_probs[i] = df_conf[i];
    c.last_draft_count = n_draft_sz;
    const win_len: usize = 1 + n_draft_sz;
    c.pending_window_tokens[0] = @intCast(root_token);
    for (0..n_draft_sz) |i| {
        c.pending_window_tokens[1 + i] = df_ids[i];
        out_draft_tokens[i] = @intCast(df_ids[i]);
    }
    c.pending_window_len = win_len;
    c.last_round_root_pos = c.slots[0].pos;
    const sp_opt: ?cuda_exec.SamplerParams = if (sampler_opt) |s| toCudaSamplerParams(s, c.slots[0].pos) else null;
    var verify_out: [cuda_exec.MAX_VERIFY_T]i32 = @splat(0);
    try c.exec.verifyWindowEx(c.pending_window_tokens[0..win_len], @intCast(c.slots[0].pos), verify_out[0..win_len], sp_opt, null);
    c.pending_verify_out = verify_out;
    for (0..win_len) |i| out_verify_tokens[i] = @intCast(verify_out[i]);
    return @intCast(n_draft_sz);
}

fn draftAndVerifyCudaSlot0(
    c: *CudaGpu,
    m: *cuda_mtp.MtpDrafter,
    root_token: u32,
    cap: u32,
    sampler_opt: ?CudaSamplerSpec,
    out_draft_tokens: []u32,
    out_verify_tokens: []u32,
) !u32 {
    var draft_i32: [cuda_exec.MAX_VERIFY_T - 1]i32 = @splat(0);
    const n_draft: usize = if (c.max_slots > 1 and m.slot_pend_t[0] > 0)
        try m.draftSlot(0, cap, draft_i32[0..cap], c.last_draft_probs[0..cap])
    else
        try m.draft(
            c.last_commit_t,
            c.last_commit_tokens[0..c.last_commit_t],
            c.last_commit_pos,
            c.last_commit_accepted,
            draft_i32[0..cap],
            c.last_draft_probs[0..cap],
            &c.cum,
        );
    c.last_draft_count = n_draft;
    const win_len: usize = 1 + n_draft;
    c.pending_window_tokens[0] = @intCast(root_token);
    for (0..n_draft) |i| {
        c.pending_window_tokens[1 + i] = draft_i32[i];
        out_draft_tokens[i] = @intCast(draft_i32[i]);
    }
    c.pending_window_len = win_len;
    c.last_round_root_pos = c.slots[0].pos;
    const sp_opt: ?cuda_exec.SamplerParams = if (sampler_opt) |s| toCudaSamplerParams(s, c.slots[0].pos) else null;
    var verify_out: [cuda_exec.MAX_VERIFY_T]i32 = @splat(0);
    try c.exec.verifyWindowEx(c.pending_window_tokens[0..win_len], @intCast(c.slots[0].pos), verify_out[0..win_len], sp_opt, null);
    c.pending_verify_out = verify_out;
    for (0..win_len) |i| out_verify_tokens[i] = @intCast(verify_out[i]);
    return @intCast(n_draft);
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
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            const m = if (c.mtp) |*mtp| mtp else return Verdict.refuse(.unsupported, "cuda mtp drafter not bound");
            const row_budget_per_slot: usize = @max(c.exec.max_work_rows / S, 1);
            const draft_budget_per_slot: u32 = @intCast(@min(row_budget_per_slot -| 1, cuda_exec.MAX_VERIFY_T - 1));
            var caps: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = undefined;
            var rows: [routes_mod.cuda.MAX_CONCURRENT_SLOTS]u32 = undefined;
            for (max_drafts, caps[0..S], rows[0..S]) |max_draft, *cap, *n| {
                cap.* = @min(max_draft, draft_budget_per_slot, c.maxDraftTokens());
                n.* = cap.* + 1;
            }
            var lease: quickcache.LeaseToken = undefined;
            const begun = h.beginCudaRead(slots, rows[0..S], &lease);
            if (!begun.isOk()) return begun;

            var total_r: usize = 0;
            var row_samplers: [cuda_exec.MAX_WORK_ROWS_BATCH]cuda_exec.SamplerParams = undefined;
            var any_sampled = false;

            for (0..S) |sg| {
                const sl = slots[sg];
                const cap = caps[sg];
                var draft_i32: [cuda_exec.MAX_VERIFY_T - 1]i32 = @splat(0);
                var n_d: usize = 0;
                if (cap > 0 and c.slots[sl].mtp_synced and m.slot_pend_t[sl] > 0) {
                    n_d = m.draftSlot(sl, cap, draft_i32[0..cap], c.batch_draft_probs[sg][0..cap]) catch |err|
                        return h.failCudaStep(slots, lease, "batched draft", err);
                } else if (cap == 0 and c.slots[sl].mtp_synced and m.slot_pend_t[sl] > 0) {
                    // Keep this slot's MTP KV ring caught up across a cap-0 round (last token / tool gate / no_drafts)
                    // so neither this slot nor its concurrent peers lose MTP synchronization.
                    m.catchupSlot(sl) catch |err| return h.failCudaStep(slots, lease, "batched draft catch-up", err);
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
                    for (0..1 + n_d) |j| {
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
            ) catch |err| return h.failCudaStep(slots, lease, "batched verify", err);

            var r0: usize = 0;
            for (0..S) |sg| {
                const ln: usize = c.batch_lens[sg];
                for (0..ln) |j| {
                    out_verify_tokens[sg][j] = @intCast(c.batch_verify_out[r0 + j]);
                }
                r0 += ln;
            }
            return h.finishCudaStep(lease);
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
            var runs: [routes_mod.cuda.MAX_CONCURRENT_SLOTS][]const i32 = undefined;
            var total_r: usize = 0;
            for (0..S) |sg| {
                const sl = slots[sg];
                if (sl != c.batch_slots[sg]) return Verdict.refuse(.failed, "commitCudaBatchedSpeculative slot mismatch");
                const nk: u32 = n_accepted[sg] + 1;
                if (nk == 0 or nk > c.batch_lens[sg]) return Verdict.refuse(.failed, "commitCudaBatchedSpeculative accepted out of range");
                n_keeps[sg] = nk;
                runs[sg] = c.batch_tokens[total_r..][0..nk];
                total_r += c.batch_lens[sg];
            }
            var lease: quickcache.LeaseToken = undefined;
            const begun = h.beginCudaStep(slots, runs[0..S], &lease);
            if (!begun.isOk()) return begun;

            c.exec.commitVerifyBatchSeg(
                c.batch_slots[0..S],
                c.batch_lens[0..S],
                c.batch_tokens[0..total_r],
                c.batch_pos0s[0..S],
                n_keeps[0..S],
            ) catch |err| return h.failCudaStep(slots, lease, "batched commit", err);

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
                    m.saveSlotPendingR(sl, c.exec.residualRowAddr(r0), c.batch_verify_out[r0 .. r0 + nk], pos0, acc) catch |err|
                        return h.failCudaStep(slots, lease, "batched commit of the drafter", err);
                }
                c.slots[sl].pos = @intCast(pos0 + nk);
                c.slots[sl].dirty = true;
                if (sl == 0) {
                    c.last_commit_t = nk;
                    c.last_commit_pos = pos0;
                    c.last_commit_accepted = acc;
                    for (0..nk) |j| c.last_commit_tokens[j] = c.batch_verify_out[r0 + j];
                }
                r0 += c.batch_lens[sg];
            }
            c.batch_n_segs = 0;
            return h.finishCudaStep(lease);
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
    if (h.cuda_gpu != null or h.cuda_hint_gpu != null) {
        return runCudaSpeculativeRound(model, slot, root_token, max_draft, null, out_draft_tokens, out_verify_argmax, out_n_draft);
    }
    const chk = h.checkSlotStep(slot, null, 0);
    if (!chk.isOk()) return chk;
    if (h.rdna_gpu) |*r| {
        const cap = @min(max_draft, r.maxDraftTokens());
        if (cap == 0) {
            out_n_draft.* = 0;
            return Verdict.ok;
        }
        const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
        const n = r.runGreedySpeculativeRound(slot, root_token, cap, out_draft_tokens, out_verify_argmax) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            h.poisonSlot(slot);
            std.log.err("qwen4 rdna runGreedySpeculativeRound failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
        out_n_draft.* = n;
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_hint) |*rh| {
        const cap = @min(max_draft, rh.maxDraftTokens());
        if (cap == 0) {
            out_n_draft.* = 0;
            return Verdict.ok;
        }
        const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
        const n = rh.runGreedySpeculativeRound(slot, root_token, cap, out_draft_tokens, out_verify_argmax) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            h.poisonSlot(slot);
            std.log.err("qwen4 rdna_hint runGreedySpeculativeRound failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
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
    const lease = h.bindZeroStep(slot) catch |err| return verdictFromLedgerError(err);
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
        h.engine.ledger.complete(lease, .failed) catch {};
        h.poisonSlot(slot);
        std.log.err("qwen4 metal runGreedySpeculativeRound failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, delta);
    if (!chk.isOk()) return chk;
    if (verified_tokens.len < delta) return Verdict.refuse(.failed, "commitSpeculative verified_tokens too short");
    if (comptime has_cuda_runtime) {
        if (h.cuda_gpu) |*c| {
            if (slot != 0 or delta > c.pending_window_len) {
                return Verdict.refuse(.failed, "qwen4 cuda commitSpeculative accepted count exceeds verified window");
            }
            const window = c.pending_window_tokens[0..c.pending_window_len];
            var lease: quickcache.LeaseToken = undefined;
            const begun = h.beginCudaStep(&.{slot}, &.{window[0..delta]}, &lease);
            if (!begun.isOk()) return begun;
            c.exec.commitWindow(window, @intCast(c.last_round_root_pos), delta) catch |err|
                return h.failCudaStep(&.{slot}, lease, "commit", err);
            if (c.dflash2) |df2| {
                df2.commitTaps(0, delta, c.last_round_root_pos) catch |err|
                    return h.failCudaStep(&.{slot}, lease, "dflash2 commitTaps", err);
                df2.prefetchDraftAsync(c.pending_verify_out[accepted], c.last_round_root_pos + @as(usize, delta));
            }
            c.cum.observe(c.last_draft_probs[0..c.last_draft_count], c.last_draft_count, accepted);
            c.last_commit_t = delta;
            c.last_commit_pos = c.last_round_root_pos;
            c.last_commit_accepted = accepted;
            // MTP catch-up pairs `R[pos + i]` with its predicted next token (`verify_out[i]`).
            c.last_commit_tokens = c.pending_verify_out;
            if (c.max_slots > 1) {
                if (c.mtp) |*m| {
                    m.observeSlot(0, c.last_draft_probs[0..c.last_draft_count], c.last_draft_count, accepted);
                    m.saveSlotPendingR(0, c.exec.residualRowAddr(0), c.pending_verify_out[0..delta], c.last_round_root_pos, accepted) catch |err|
                        return h.failCudaStep(&.{slot}, lease, "commit of the drafter", err);
                }
            }
            c.slots[0].pos = c.last_round_root_pos + delta;
            c.pending_window_len = 0;
            return h.finishCudaStep(lease);
        }
        if (h.cuda_hint_gpu) |*ch| {
            if (slot != 0 or delta == 0 or delta > ch.pending_window_len) {
                return Verdict.refuse(.failed, "qwen4 cuda-hint commitSpeculative accepted count exceeds verified window");
            }
            var win_i32: [cuda_exec.MAX_VERIFY_T]i32 = undefined;
            for (0..delta) |i| win_i32[i] = @intCast(ch.pending_window_tokens[i]);
            var lease: quickcache.LeaseToken = undefined;
            const begun = h.beginCudaStep(&.{slot}, &.{win_i32[0..delta]}, &lease);
            if (!begun.isOk()) return begun;
            ch.exec.commitWindow(ch.pending_window_tokens[0..ch.pending_window_len], @intCast(ch.last_round_root_pos), delta) catch |err|
                return h.failCudaStep(&.{slot}, lease, "hint commitWindow", err);
            if (ch.dflash2) |df2| {
                df2.commitTaps(0, delta, ch.last_round_root_pos) catch |err|
                    return h.failCudaStep(&.{slot}, lease, "hint dflash2 commitTaps", err);
                df2.prefetchDraftAsync(@intCast(ch.pending_verify_out[accepted]), ch.last_round_root_pos + @as(usize, delta));
            }
            ch.cum.observe(ch.last_draft_probs[0..ch.last_draft_count], ch.last_draft_count, accepted);
            ch.last_commit_t = delta;
            ch.last_commit_pos = ch.last_round_root_pos;
            ch.last_commit_accepted = accepted;
            ch.last_commit_tokens = ch.pending_verify_out;
            ch.pending_window_len = 0;
            // Launch next round's MTP conditional graph NOW so it runs on the GPU
            // overlapped with `commitWindow` AND `qsrv`'s CPU SSE streaming.
            if (ch.mtp) |m| {
                if (ch.mtp_synced and ch.pending_mtp_tokens.len == 0) {
                    m.prefetchDraftAsync(
                        ch.last_commit_t,
                        ch.last_commit_tokens[0..ch.last_commit_t],
                        ch.last_commit_pos,
                        ch.last_commit_accepted,
                        ch.maxDraftTokens(),
                        &ch.cum,
                    );
                }
            }
            return h.finishCudaStep(lease);
        }
    }
    if (h.rdna_gpu) |*r| {
        const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
        r.commitSpeculativeRound(slot, accepted, verified_tokens) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna commitSpeculativeRound failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_hint) |*rh| {
        const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
        rh.commitSpeculativeRound(slot, accepted, verified_tokens) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna_hint commitSpeculativeRound failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound in config-only mode");
    gpu.validateCommitSpeculative(slot, accepted, verified_tokens, null) catch |err| return verdictFromPreGpuError(err);
    const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    gpu.commitSpeculativeRound(slot, accepted, verified_tokens, ple_ptr, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal commitSpeculativeRound failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, delta);
    if (!chk.isOk()) return chk;
    if (verified_tokens.len < delta) return Verdict.refuse(.failed, "commitSpeculativeTree verified_tokens too short");
    if (h.rdna_gpu != null or h.rdna_hint != null or h.cuda_gpu != null or h.cuda_hint_gpu != null) {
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
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "gpu executor not bound in config-only mode");
    gpu.validateCommitSpeculative(slot, accepted, verified_tokens, accepted_path) catch |err| return verdictFromPreGpuError(err);
    const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    gpu.commitSpeculativeTree(slot, accepted, verified_tokens, accepted_path, ple_ptr, &h.engine.telemetry) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal commitSpeculativeTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, tree.len);
    if (!chk.isOk()) return chk;
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateVerifyCommitAndDraftNextTree(slot, tree, end_tokens, rem_budget, max_tokens_rem, host_has_model_mask) catch |err| {
        return verdictFromPreGpuError(err);
    };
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
        h.poisonSlot(slot);
        std.log.err("qwen4 metal verifyCommitAndDraftNextTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    const lease = h.bindTokensStep(slot, out_res.committed_tokens[0..out_res.k_commit]) catch |err| {
        h.poisonSlot(slot);
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, delta);
    if (!chk.isOk()) return chk;
    if (verified_tokens.len < delta) return Verdict.refuse(.failed, "commitAndDraftNextTree verified_tokens too short");
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateCommitSpeculative(slot, accepted, verified_tokens, accepted_path) catch |err| return verdictFromPreGpuError(err);
    gpu.validateDraftSpeculativeTree(slot) catch |err| return verdictFromPreGpuError(err);
    const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    const cap = @min(next_max_draft, gpu.maxDraftTokens());
    out_next_tree.* = gpu.commitAndDraftNextTree(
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
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal commitAndDraftNextTree failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

pub fn supportsGdnRounds(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return false;
    return gpu.supportsGdnRounds();
}

pub fn supportsFusedGroupDraftVerify(model: *anyopaque) bool {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return false;
    return gpu.supportsFusedGroupDraftVerify();
}

pub fn enterGdnRounds(model: *anyopaque, slots: []const u32) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.enterGdnRounds(slots) catch |err| return verdictFromPreGpuError(err);
    return Verdict.ok;
}

pub fn leaveGdnRounds(model: *anyopaque, slots: []const u32) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.ok;
    if (!gpu.supportsGdnRounds()) return Verdict.ok;
    const left = gpu.leaveGdnRoundsDetailed(slots) catch |err| {
        std.log.err("qwen4 metal leaveGdnRounds failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        const code: Verdict.Code = if (err == error.GroupStepRunning) .busy else .failed;
        return Verdict.named(code, @errorName(err));
    };
    if (left) h.publishSnapshots();
    return Verdict.ok;
}

/// Single-wait fused async multi-request speculative round: commits `commits` from Round `N-1`,
/// drafts Round `N` (`uniform_w` rows/request via `#380`), and verifies Round `N` directly on GPU
/// (`encodePleGatherDevice` + `#376` GDN + `#372/#374/#378` QSA) in ONE async CommandBuffer.
pub fn submitCommitDraftAndVerifyGroupGreedy(
    model: *anyopaque,
    commits: []const GroupCommitSpec,
    slots: []const u32,
    anchors: []const u32,
    uniform_w: u32,
    refused: []?Verdict,
    out_lease: *BatchDecodeLease,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const call: GroupCall = .{ .commit_and_step = .{ .commits = commits, .slots = slots, .anchors = anchors, .rows = uniform_w } };
    var bound: BoundGroup = undefined;
    const v = bindGroup(h, gpu, call, refused, &bound);
    if (!v.isOk()) return v;
    const ple_nh = if (h.engine.ple_ngram) |*nh| nh else null;
    gpu.submitCommitDraftAndVerifyGroupGreedy(commits, slots, anchors, uniform_w, ple_nh, &h.engine.telemetry) catch |err| return dropGroup(h, gpu, call, bound, refused, err);
    out_lease.* = .{ .lease = bound.lease,.slots = gpu.pending_batched.?.slots, .count = slots.len, .greedy = true };
    return Verdict.ok;
}

pub const GroupCommitSpec = metal_exec.MetalExecutor.GroupCommitItem;

/// Batched DFlash2 greedy draft for `B >= 2` slots in ONE CommandBuffer (`turbonax #380`).
pub fn draftGroupGreedy(
    model: *anyopaque,
    slots: []const u32,
    anchors: []const u32,
    uniform_w: u32,
    out_drafts: [][spec_decode.MAX_DRAFT_TOKENS]u32,
    out_lens: []u32,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    var bound: BoundGroup = undefined;
    const v = bindGroup(h, gpu, .{ .draft = .{ .slots = slots, .anchors = anchors, .rows = uniform_w } }, &.{}, &bound);
    if (!v.isOk()) return v;
    gpu.draftGroupGreedy(slots, anchors, uniform_w, out_drafts, out_lens, &h.engine.telemetry) catch |err| {
        // A draft only reads the requests. So they are as before, also if its GPU work failed.
        h.engine.ledger.complete(bound.lease, .cancelled) catch {};
        std.log.warn("qwen4 metal draftGroupGreedy failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(bound.lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

/// Batched single-CB commit of `B >= 2` checked group slots PLUS optional batched Round `N+1`
/// DFlash2 greedy draft in ONE CommandBuffer (`turbonax #380`).
pub fn commitAndDraftGroupGreedy(
    model: *anyopaque,
    commits: []const GroupCommitSpec,
    draft_slots: []const u32,
    draft_anchors: []const u32,
    draft_uniform_w: u32,
    out_drafts: [][spec_decode.MAX_DRAFT_TOKENS]u32,
    out_lens: []u32,
    refused: []?Verdict,
) Verdict {
    const h: *Handle = @ptrCast(@alignCast(model));
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    const call: GroupCall = .{ .commit = commits };
    var bound: BoundGroup = undefined;
    const v = bindGroup(h, gpu, call, refused, &bound);
    if (!v.isOk()) return v;
    const ple_ptr = if (h.engine.ple_ngram) |*p| p else null;
    gpu.commitAndDraftGroupGreedy(
        commits,
        draft_slots,
        draft_anchors,
        draft_uniform_w,
        out_drafts,
        out_lens,
        ple_ptr,
        &h.engine.telemetry,
    ) catch |err| return dropGroup(h, gpu, call, bound, refused, err);
    h.engine.ledger.complete(bound.lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, delta);
    if (!chk.isOk()) return chk;
    if (verified_tokens.len < delta) return Verdict.refuse(.failed, "commitAndDraftNextMtp verified_tokens too short");
    if (h.rdna_gpu) |*r| {
        if (accepted_path.len != delta) {
            return Verdict.refuse(.failed, "rdna commitAndDraftNextMtp path length mismatch");
        }
        for (accepted_path, 0..) |node_idx, i| {
            if (node_idx != @as(u32, @intCast(i))) {
                return Verdict.refuse(.unsupported, "rdna commitAndDraftNextMtp requires linear chain path");
            }
        }
        const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
        const cap = @min(next_max_draft, r.maxDraftTokens());
        out_next_n_draft.* = r.commitAndDraftNextMtp(
            slot,
            accepted,
            verified_tokens,
            next_root_token,
            cap,
            out_next_draft,
        ) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna commitAndDraftNextMtp failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    if (h.rdna_hint) |*rh| {
        if (accepted_path.len != delta) {
            return Verdict.refuse(.failed, "rdna_hint commitAndDraftNextMtp path length mismatch");
        }
        for (accepted_path, 0..) |node_idx, i| {
            if (node_idx != @as(u32, @intCast(i))) {
                return Verdict.refuse(.unsupported, "rdna_hint commitAndDraftNextMtp requires linear chain path");
            }
        }
        const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
        const cap = @min(next_max_draft, rh.maxDraftTokens());
        out_next_n_draft.* = rh.commitAndDraftNextMtp(
            slot,
            accepted,
            verified_tokens,
            next_root_token,
            cap,
            out_next_draft,
        ) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna_hint commitAndDraftNextMtp failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
        h.engine.ledger.complete(lease, .ok) catch |err| {
            h.publishSnapshots();
            return verdictFromLedgerError(err);
        };
        h.publishSnapshots();
        return Verdict.ok;
    }
    const gpu = if (h.gpu) |*g| g else return Verdict.refuse(.unsupported, "metal gpu executor not bound in config-only mode");
    gpu.validateCommitSpeculative(slot, accepted, verified_tokens, accepted_path) catch |err| return verdictFromPreGpuError(err);
    const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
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
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal commitAndDraftNextMtp failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
    };
    h.publishSnapshots();
    return Verdict.ok;
}

fn rdnaCommitAndDraftVerifyNextMtp(
    h: *Handle,
    r: anytype,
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
    const delta: u32 = accepted + 1;
    if (accepted_path.len != delta) {
        return Verdict.refuse(.failed, "rdna commitAndDraftVerifyNextMtp accepted_path length mismatch");
    }
    for (accepted_path, 0..) |p, idx| {
        if (p != idx) {
            return Verdict.refuse(.unsupported, "rdna commitAndDraftVerifyNextMtp requires linear chain path");
        }
    }
    const cap = @min(next_max_draft, r.maxDraftTokens());
    if (cap > out_next_draft.len or 1 + cap > out_next_verify_argmax.len) {
        return Verdict.refuse(.failed, "rdna commitAndDraftVerifyNextMtp output slice too small");
    }
    const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
    const n = r.commitAndDraftNextMtp(
        slot,
        accepted,
        verified_tokens,
        next_root_token,
        cap,
        out_next_draft,
    ) catch |err| {
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 rdna commitAndDraftNextMtp failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    if (n > 0) {
        r.verifyLinearChainGreedy(
            slot,
            next_root_token,
            out_next_draft[0..n],
            out_next_verify_argmax[0 .. 1 + n],
        ) catch |err| {
            h.engine.ledger.complete(lease, .failed) catch {};
            std.log.err("qwen4 rdna verifyLinearChainGreedy (fused MTP) failed: {s}", .{@errorName(err)});
            h.publishSnapshots();
            return Verdict.named(.failed, @errorName(err));
        };
    }
    out_next_n_draft.* = n;
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, delta);
    if (!chk.isOk()) return chk;
    if (verified_tokens.len < delta) return Verdict.refuse(.failed, "commitAndDraftVerifyNextMtp verified_tokens too short");
    if (h.rdna_gpu) |*r| {
        return rdnaCommitAndDraftVerifyNextMtp(
            h,
            r,
            slot,
            accepted,
            verified_tokens,
            accepted_path,
            next_root_token,
            next_max_draft,
            out_next_draft,
            out_next_verify_argmax,
            out_next_n_draft,
        );
    }
    if (h.rdna_hint) |*rh| {
        return rdnaCommitAndDraftVerifyNextMtp(
            h,
            rh,
            slot,
            accepted,
            verified_tokens,
            accepted_path,
            next_root_token,
            next_max_draft,
            out_next_draft,
            out_next_verify_argmax,
            out_next_n_draft,
        );
    }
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
    const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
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
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal commitAndDraftVerifyNextMtp failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    out_next_n_draft.* = res.n_draft;
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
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
    const chk = h.checkSlotStep(slot, null, delta);
    if (!chk.isOk()) return chk;
    if (verified_tokens.len < delta) return Verdict.refuse(.failed, "commitAndDraftVerifyNextMtpLazy verified_tokens too short");
    if (h.rdna_gpu) |*r| {
        return rdnaCommitAndDraftVerifyNextMtp(
            h,
            r,
            slot,
            accepted,
            verified_tokens,
            accepted_path,
            next_root_token,
            next_max_draft,
            out_next_draft,
            out_next_verify_argmax,
            out_next_n_draft,
        );
    }
    if (h.rdna_hint) |*rh| {
        return rdnaCommitAndDraftVerifyNextMtp(
            h,
            rh,
            slot,
            accepted,
            verified_tokens,
            accepted_path,
            next_root_token,
            next_max_draft,
            out_next_draft,
            out_next_verify_argmax,
            out_next_n_draft,
        );
    }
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
    const lease = h.bindTokensStep(slot, verified_tokens[0..delta]) catch |err| return verdictFromLedgerError(err);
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
        h.engine.ledger.complete(lease, .failed) catch {};
        std.log.err("qwen4 metal commitAndDraftVerifyNextMtpLazy failed: {s}", .{@errorName(err)});
        h.publishSnapshots();
        return Verdict.named(.failed, @errorName(err));
    };
    out_next_n_draft.* = res.n_draft;
    h.engine.ledger.complete(lease, .ok) catch |err| {
        h.publishSnapshots();
        return verdictFromLedgerError(err);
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
    const ple_st = if (h.gpu) |*g|
        g.pleCacheStats()
    else if (h.cuda_gpu) |*c|
        c.pleCacheStats()
    else if (h.cuda_hint_gpu) |*ch|
        ch.pleCacheStats()
    else
        ple_storage.PleCacheStats{};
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
                    h.gpu != null or h.rdna_gpu != null or h.rdna_hint != null or h.cuda_gpu != null or h.cuda_hint_gpu != null,
                },
            ) catch "";
        },
        .metrics => blk_m: {
            const snap = h.metrics_snap.read();
            const os_refusals = if (h.gpu) |*g| g.osAllocRefusals() else 0;
            const os_retries = if (h.gpu) |*g| g.osRefusalRetries() else 0;
            const bld_blk = if (h.gpu) |*g| g.poolBuildingBlockIdx() else 0;
            const bld_bytes = if (h.gpu) |*g| g.poolBuildingBytes() else 0;
            break :blk_m std.fmt.bufPrint(
                &tmp,
                "{{\"route\":\"{s}\",\"total_kernel_calls\":{d},\"cmd_bufs\":{d},\"drains\":{d},\"active_slots\":{d},\"ple_cache_bytes\":{d},\"ple_cache_hits\":{d},\"ple_cache_misses\":{d},\"ple_cache_evictions\":{d},\"os_alloc_refusals\":{d},\"os_alloc_refusal_retries\":{d},\"pool_building_block\":{d},\"pool_building_bytes\":{d}}}",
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
                    os_refusals,
                    os_retries,
                    bld_blk,
                    bld_bytes,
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
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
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

test "vtable: the lists of a call for several requests have its size, and an error leaks nothing" {
    const testing = std.testing;
    const run = struct {
        fn run(gpa: std.mem.Allocator, requests: usize) !void {
            var h: Handle = .{ .allocator = gpa, .engine = undefined, .step_work = .init(gpa), .turn = .init(gpa) };
            defer h.step_work.deinit();
            const lists = try h.startStep(requests);
            try testing.expectEqual(requests, lists.items.len);
            try testing.expectEqual(requests, lists.tokens.len);
            try testing.expectEqual(requests, lists.lent.len);
        }
    }.run;
    for ([_]usize{ 2, 16, 256 }) |requests| try testing.checkAllAllocationFailures(testing.allocator, run, .{requests});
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
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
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
    _ = try advanceSlotForTest(mh, @intCast(slot), 17);
    const seq_before = h.slotSeqLen(@intCast(slot));

    var drafts63: [63]u32 = @splat(5);
    var v_logits: [64]f32 = @splat(0.0);
    var v_len: usize = 0;
    for ([_]usize{ 0, 3, 8, 63 }) |n_d| {
        const vv = vt.verify_step.?(mh, slot, 42, Span(u32).of(drafts63[0..n_d]), &v_logits, v_logits.len, &v_len);
        try testing.expect(!vv.isOk());
        try testing.expectEqual(@as(usize, 0), v_len);
        try testing.expectEqual(seq_before, h.slotSeqLen(@intCast(slot)));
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
    try testing.expect(std.mem.startsWith(u8, v2.whySlice(), "config.json: the file is not valid JSON ("));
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
    const why = "config.json: num_key_value_heads is 4, this engine serves 2";
    const lv_sizes = vt.load_bytes.?(&open_args, &out_bytes);
    try testing.expectEqual(Verdict.Code.unsupported, lv_sizes.code);
    try testing.expectEqualStrings(why, lv_sizes.whySlice());
    try testing.expect(vt.open.?(&open_args, &info, &verdict) == null);
    try testing.expectEqual(Verdict.Code.unsupported, verdict.code);
    try testing.expectEqualStrings(why, verdict.whySlice());

    // The route's own check, which comes before the table, names the value too. So does the reader of `config.json`.
    const metal_cases = [_]struct { size: []const u8, generation: []const u8 = "{}", why: []const u8 }{
        .{ .size = "2000", .why = "config.json: hidden_size is 2000, this engine serves 2048" },
        .{ .size = "\"2048\"", .why = "config.json: text_config.hidden_size is \"2048\", it must be a whole number from 0 to 4294967295" },
        .{ .size = "2048", .generation = "{\"eos_token_id\":[7,\"8\"]}", .why = "generation_config.json: eos_token_id[1] is \"8\", it must be a whole number up to 4294967295, or a list of them" },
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
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    const oq4e_cfg =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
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

test "vtable: an arena without memory is too large, in the words of the refusal, on both routes (#411)" {
    const testing = std.testing;
    var refusal: model_weights.Refusal = .{};
    refusal.setFmt("its part weights needs 7 bytes", .{});
    for ([_]Verdict{ verdictFromOpenError(error.ArenaOutOfMemory, &refusal), verdictFromRdnaError(error.ArenaOutOfMemory, &refusal) }) |v| {
        try testing.expectEqual(Verdict.Code.too_large, v.code);
        try testing.expectEqualStrings("its part weights needs 7 bytes", v.whySlice());
    }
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
        .options_json = Str.of("{\"route\":\"cuda\",\"prefill_chunk\":20480}"),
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

    // 5. Auto prefill_chunk (omitted / 0) climbs to 20480 on 32 GiB budget, falls back to 2048 without limit,
    //    and drafter_window enforces >= 8 fail-closed on BOTH open and load_bytes.
    var oa_auto = oa;
    oa_auto.options_json = Str.of("{\"route\":\"cuda\"}");
    oa_auto.memory_budget = 32 << 30;
    var info_auto: QsModelInfo = .{};
    var v_auto: Verdict = .{};
    const mh_auto = vt.open.?(&oa_auto, &info_auto, &v_auto) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh_auto);
    try testing.expect(v_auto.isOk());
    try testing.expectEqual(@as(u32, 20480), info_auto.prefill_chunk_size);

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

test "vtable (#9): rdna_gguf max_draft_tokens routing (config-only=0, MTP=3, DFlash-2=7)" {
    const testing = std.testing;
    // Pure single-owner policy pinning: DFlash-2 overrides MTP, MTP serves 3, plain serves 0.
    try testing.expectEqual(@as(u32, 0), rdna_exec.RdnaExecutor.maxDraftTokensFor(false, 0, false));
    try testing.expectEqual(@as(u32, rdna_exec.MTP_MAX_DRAFT_TOKENS), rdna_exec.RdnaExecutor.maxDraftTokensFor(false, 0, true));
    try testing.expectEqual(@as(u32, 7), rdna_exec.RdnaExecutor.maxDraftTokensFor(true, 7, false));
    try testing.expectEqual(@as(u32, 7), rdna_exec.RdnaExecutor.maxDraftTokensFor(true, 7, true));
    // Config-only rdna_gguf handle (no bound GPU executor) reports 0 on both internal and exported ABI.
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
    try testing.expectEqual(@as(u32, 0), info.max_draft_tokens);
    try testing.expectEqual(@as(u32, 0), internalMaxDraftTokens(mh));
}

test "vtable (#331): RDNA prefill chunk resolver clamps per chip and uses device_limit when memory_budget is 0" {
    const testing = std.testing;
    const gib: u64 = 1 << 30;
    const MockPlanner = struct {
        fn loadBytes(_: @This(), chunk: u32) anyerror!u64 {
            // Base 24 GiB + 256 MiB per 2048 tokens of chunk scratch.
            return 24 * gib + (@as(u64, chunk) * 128 * 1024);
        }
    };
    const p: MockPlanner = .{};
    // Explicit 8192 stays 8192 on gfx1151 and clamps to 512 on gfx1201.
    try testing.expectEqual(@as(u32, 8192), try resolveRdnaPrefillChunkForChipWithPlanner(.gfx1151, 32768, 8192, 0, 0, p, MockPlanner.loadBytes));
    try testing.expectEqual(@as(u32, 512), try resolveRdnaPrefillChunkForChipWithPlanner(.gfx1201, 32768, 8192, 0, 0, p, MockPlanner.loadBytes));
    // Auto (prefill_chunk=0) with memory_budget=0 falls back to device_limit (like Metal):
    // 96 GiB unified Halo gets 8192; unknown limit (0) caps at PREFILL_CHUNK_WITHOUT_LIMIT (2048).
    try testing.expectEqual(@as(u32, 8192), try resolveRdnaPrefillChunkForChipWithPlanner(.gfx1151, 32768, null, 0, 96 * gib, p, MockPlanner.loadBytes));
    try testing.expectEqual(@as(u32, 2048), try resolveRdnaPrefillChunkForChipWithPlanner(.gfx1151, 32768, null, 0, 0, p, MockPlanner.loadBytes));
    // Explicit memory_budget overrides device_limit when non-zero; 25.3 GiB leaves room for 2048 (+1 GiB reserve) but not 4096.
    try testing.expectEqual(@as(u32, 2048), try resolveRdnaPrefillChunkForChipWithPlanner(.gfx1151, 32768, null, 25 * gib + 300 * (1 << 20), 96 * gib, p, MockPlanner.loadBytes));
    // gfx1201 auto always resolves to 512.
    try testing.expectEqual(@as(u32, 512), try resolveRdnaPrefillChunkForChipWithPlanner(.gfx1201, 32768, null, 0, 32 * gib, p, MockPlanner.loadBytes));
}

test "vtable (#331-B5): device limit exceeded and failing arena both map to too_large with size" {
    const testing = std.testing;
    var mem_over = try memory_plan.MemoryPlan.init(4096, false);
    try mem_over.add(.weights, 28 * (@as(u64, 1) << 30));
    try mem_over.add(.slot_state, 6 * (@as(u64, 1) << 30));
    const dev_limit: u64 = 32 * (@as(u64, 1) << 30);

    // 1. memory_budget == 0 checked against device_limit before arena allocation.
    const budget_err = rdna_exec.checkMemoryBudget(mem_over, 0, dev_limit);
    try testing.expectError(error.MemoryBudgetExceeded, budget_err);
    var ref_budget: model_weights.Refusal = .{};
    ref_budget.setFmt("{s}", .{rdna_exec.lastRefusal()});
    const v_budget = verdictFromRdnaError(error.MemoryBudgetExceeded, &ref_budget);
    try testing.expectEqual(Verdict.Code.too_large, v_budget.code);
    try testing.expect(std.mem.indexOf(u8, v_budget.whySlice(), "36507222016") != null);
    try testing.expect(std.mem.indexOf(u8, v_budget.whySlice(), "34359738368") != null);

    // 2. Failing GPU arena via shared memory_plan.createArena returns ArenaOutOfMemory -> too_large with part and byte size.
    var dummy_ctx: qs.Context = undefined;
    memory_plan.fail_part_for_test = .slot_state;
    defer memory_plan.fail_part_for_test = null;
    var ref_arena: model_weights.Refusal = .{};
    try testing.expectError(error.ArenaOutOfMemory, memory_plan.createArena(&dummy_ctx, .slot_state, 123456789, &ref_arena));
    const v_arena = verdictFromRdnaError(error.ArenaOutOfMemory, &ref_arena);
    try testing.expectEqual(Verdict.Code.too_large, v_arena.code);
    try testing.expect(std.mem.indexOf(u8, v_arena.whySlice(), "slot_state") != null);
    try testing.expect(std.mem.indexOf(u8, v_arena.whySlice(), "123456789") != null);
}

test "vtable (#331-B6): rope_theta != 10000000 gives identical unsupported text from load_bytes and open" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Build a minimal valid GGUF v3 shard with qwen4exp.rope.freq_base = 500000.0.
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(alloc);
    const putU32 = struct {
        fn run(a: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), v: u32) !void {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, v, .little);
            try out.appendSlice(a, &b);
        }
    }.run;
    const putU64 = struct {
        fn run(a: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), v: u64) !void {
            var b: [8]u8 = undefined;
            std.mem.writeInt(u64, &b, v, .little);
            try out.appendSlice(a, &b);
        }
    }.run;
    const putStr = struct {
        fn run(a: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) !void {
            try putU64(a, out, s.len);
            try out.appendSlice(a, s);
        }
    }.run;
    try buf.appendSlice(alloc, "GGUF");
    try putU32(alloc, &buf, 3); // version
    try putU64(alloc, &buf, 1); // tensor_count
    try putU64(alloc, &buf, 3); // kv_count
    // KV 0: general.architecture = "qwen4exp" (type 8 = string)
    try putStr(alloc, &buf, "general.architecture");
    try putU32(alloc, &buf, 8);
    try putStr(alloc, &buf, "qwen4exp");
    // KV 1: qwen4exp.block_count = 4 (type 4 = u32)
    try putStr(alloc, &buf, "qwen4exp.block_count");
    try putU32(alloc, &buf, 4);
    try putU32(alloc, &buf, 4);
    // KV 2: qwen4exp.rope.freq_base = 500000.0 (type 6 = f32)
    try putStr(alloc, &buf, "qwen4exp.rope.freq_base");
    try putU32(alloc, &buf, 6);
    try putU32(alloc, &buf, @bitCast(@as(f32, 500_000.0)));
    // Tensor 0: token_embd.weight [2048, 4] Q4_0 (type 2), offset 0
    try putStr(alloc, &buf, "token_embd.weight");
    try putU32(alloc, &buf, 2);
    try putU64(alloc, &buf, 2048);
    try putU64(alloc, &buf, 4);
    try putU32(alloc, &buf, 2);
    try putU64(alloc, &buf, 0);
    // Pad past header alignment + tensor bytes (2048*4 Q4_0 = 4608 B).
    while (buf.items.len < 8192) try buf.append(alloc, 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.gguf", .data = buf.items });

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
        .config_json = .{},
        .context = 4096,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };

    const vt = loadVtableV3();
    var out_bytes: u64 = 0;
    const lv = vt.load_bytes.?(&oa, &out_bytes);
    var info: QsModelInfo = .{};
    var ov: Verdict = .{};
    try testing.expect(vt.open.?(&oa, &info, &ov) == null);

    try testing.expectEqual(Verdict.Code.unsupported, lv.code);
    try testing.expectEqual(Verdict.Code.unsupported, ov.code);
    try testing.expectEqualStrings(lv.whySlice(), ov.whySlice());
    try testing.expect(std.mem.indexOf(u8, lv.whySlice(), "qwen4exp.rope.freq_base") != null);
    try testing.expect(std.mem.indexOf(u8, lv.whySlice(), "500000") != null);
    try testing.expect(std.mem.indexOf(u8, lv.whySlice(), "10000000") != null);
}

test "vtable (#428): WrongThread maps to named opening-thread verdict and ActiveRoute.effectiveMaxConcurrent is single owner" {
    const testing = std.testing;
    const wt = verdictFromLedgerError(error.WrongThread);
    try testing.expectEqual(Verdict.Code.failed, wt.code);
    try testing.expect(std.mem.indexOf(u8, wt.whySlice(), "opening thread") != null);

    try testing.expectEqual(@as(u32, 1), route_mod.ActiveRoute.hint8.effectiveMaxConcurrent(0, true));
    try testing.expectEqual(@as(u32, 64), route_mod.ActiveRoute.hint8.effectiveMaxConcurrent(64, true));
    try testing.expectEqual(route_mod.ActiveRoute.hint8.maxConcurrent(), route_mod.ActiveRoute.hint8.effectiveMaxConcurrent(100_000, true));
    try testing.expectEqual(@as(u32, 64), route_mod.ActiveRoute.hint8.effectiveMaxConcurrent(64, false));
    try testing.expectEqual(@as(u32, 1), route_mod.ActiveRoute.rdna_gguf.effectiveMaxConcurrent(8, true));
}

test "vtable (quicksilver#2339): cOpen and openForServe bind a general-purpose allocator to Ledger (never page_allocator)" {
    const testing = std.testing;
    const io = testing.io;
    const cfg_json =
        \\{"model_type":"qwen4_moe","rdna_gguf":true,"text_config":{"vocab_size":256,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":4096,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[1],
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    ;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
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
    const mh_serve = openForServe(&oa, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer vtable.close.?(mh_serve);
    try testing.expect(verdict.isOk());
    try testing.expect(ledgerPtr(mh_serve).allocator.vtable != std.heap.page_allocator.vtable);
    try testing.expectEqual(std.heap.smp_allocator.vtable, ledgerPtr(mh_serve).allocator.vtable);

    var info_c: QsModelInfo = .{};
    var verdict_c: Verdict = .{};
    const mh_c = vtable.open.?(&oa, &info_c, &verdict_c) orelse return error.TestUnexpectedResult;
    defer vtable.close.?(mh_c);
    try testing.expect(verdict_c.isOk());
    try testing.expect(ledgerPtr(mh_c).allocator.vtable != std.heap.page_allocator.vtable);
    try testing.expectEqual(std.heap.smp_allocator.vtable, ledgerPtr(mh_c).allocator.vtable);
}

test "vtable (#331-B6 / #389): rope_theta != 10000000 gives identical unsupported text from load_bytes and open" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Build a minimal valid GGUF v3 shard with qwen4exp.rope.freq_base = 500000.0.
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(alloc);
    const putU32 = struct {
        fn run(a: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), v: u32) !void {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, v, .little);
            try out.appendSlice(a, &b);
        }
    }.run;
    const putU64 = struct {
        fn run(a: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), v: u64) !void {
            var b: [8]u8 = undefined;
            std.mem.writeInt(u64, &b, v, .little);
            try out.appendSlice(a, &b);
        }
    }.run;
    const putStr = struct {
        fn run(a: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) !void {
            try putU64(a, out, s.len);
            try out.appendSlice(a, s);
        }
    }.run;
    try buf.appendSlice(alloc, "GGUF");
    try putU32(alloc, &buf, 3); // version
    try putU64(alloc, &buf, 1); // tensor_count
    try putU64(alloc, &buf, 3); // kv_count
    // KV 0: general.architecture = "qwen4exp" (type 8 = string)
    try putStr(alloc, &buf, "general.architecture");
    try putU32(alloc, &buf, 8);
    try putStr(alloc, &buf, "qwen4exp");
    // KV 1: qwen4exp.block_count = 4 (type 4 = u32)
    try putStr(alloc, &buf, "qwen4exp.block_count");
    try putU32(alloc, &buf, 4);
    try putU32(alloc, &buf, 4);
    // KV 2: qwen4exp.rope.freq_base = 500000.0 (type 6 = f32)
    try putStr(alloc, &buf, "qwen4exp.rope.freq_base");
    try putU32(alloc, &buf, 6);
    try putU32(alloc, &buf, @bitCast(@as(f32, 500_000.0)));
    // Tensor 0: token_embd.weight [2048, 4] Q4_0 (type 2), offset 0
    try putStr(alloc, &buf, "token_embd.weight");
    try putU32(alloc, &buf, 2);
    try putU64(alloc, &buf, 2048);
    try putU64(alloc, &buf, 4);
    try putU32(alloc, &buf, 2);
    try putU64(alloc, &buf, 0);
    // Pad past header alignment + tensor bytes (2048*4 Q4_0 = 4608 B).
    while (buf.items.len < 8192) try buf.append(alloc, 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.gguf", .data = buf.items });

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
        .config_json = .{},
        .context = 4096,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };

    const vt = loadVtableV3();
    var out_bytes: u64 = 0;
    const lv = vt.load_bytes.?(&oa, &out_bytes);
    var info: QsModelInfo = .{};
    var ov: Verdict = .{};
    try testing.expect(vt.open.?(&oa, &info, &ov) == null);

    try testing.expectEqual(Verdict.Code.unsupported, lv.code);
    try testing.expectEqual(Verdict.Code.unsupported, ov.code);
    try testing.expectEqualStrings(lv.whySlice(), ov.whySlice());
    try testing.expectEqualStrings(
        "the GGUF metadata: qwen4exp.rope.freq_base is 500000, the AMD kernels serve 10000000",
        lv.whySlice(),
    );

    // Serve entry points must return the exact same unsupported verdict and message.
    const slv = loadBytesForServe(&oa, &out_bytes);
    var sov: Verdict = .{};
    try testing.expect(openForServe(&oa, &info, &sov) == null);
    try testing.expectEqual(Verdict.Code.unsupported, slv.code);
    try testing.expectEqual(Verdict.Code.unsupported, sov.code);
    try testing.expectEqualStrings(lv.whySlice(), slv.whySlice());
    try testing.expectEqualStrings(lv.whySlice(), sov.whySlice());
}

test "vtable (#456): cuda open and load_bytes refuse draft_model and prefill_interleave=balanced identically" {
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
    const base_oa: Open = .{
        .model_dir = Str.of(""),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cuda_cfg),
        .context = 4096,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"cuda\"}"),
        .host = &host,
    };

    const vt = vtable;
    var info: QsModelInfo = .{};
    var ov: Verdict = .{};
    var out_bytes: u64 = 0;

    // 1. External draft_model is refused on both open and load_bytes with identical text.
    var oa_dm = base_oa;
    oa_dm.options_json = Str.of("{\"route\":\"cuda\",\"draft_model\":\"/tmp/df2\"}");
    try testing.expect(vt.open.?(&oa_dm, &info, &ov) == null);
    const lv_dm = vt.load_bytes.?(&oa_dm, &out_bytes);
    try testing.expectEqual(Verdict.Code.unsupported, ov.code);
    try testing.expectEqual(Verdict.Code.unsupported, lv_dm.code);
    try testing.expectEqualStrings(ov.whySlice(), lv_dm.whySlice());
    try testing.expect(std.mem.indexOf(u8, ov.whySlice(), "draft_model") != null);

    // 2. prefill_interleave=balanced is refused on both open and load_bytes with identical text.
    var oa_bal = base_oa;
    oa_bal.options_json = Str.of("{\"route\":\"cuda\",\"prefill_interleave\":\"balanced\"}");
    try testing.expect(vt.open.?(&oa_bal, &info, &ov) == null);
    const lv_bal = vt.load_bytes.?(&oa_bal, &out_bytes);
    try testing.expectEqual(Verdict.Code.unsupported, ov.code);
    try testing.expectEqual(Verdict.Code.unsupported, lv_bal.code);
    try testing.expectEqualStrings(ov.whySlice(), lv_bal.whySlice());
    try testing.expect(std.mem.indexOf(u8, ov.whySlice(), "prefill_interleave") != null);

    // 3. prefill_interleave=burst is accepted on open.
    var oa_burst = base_oa;
    oa_burst.options_json = Str.of("{\"route\":\"cuda\",\"prefill_interleave\":\"burst\"}");
    const mh = vt.open.?(&oa_burst, &info, &ov) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh);
    try testing.expect(ov.isOk());
}

test "vtable (#456 L1/L2): cuda speculative round at end of context and ExecutorUnusable do not poison slots" {
    if (comptime !has_cuda_runtime) return;
    const testing = std.testing;
    const gpa = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var env = try FakeCudaTestEnv.init(gpa, &tmp, true);
    defer env.deinit(gpa);

    const cuda_cfg =
        \\{"model_type":"qwen4_moe","cuda":true,"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"hc_count":4,"hc_lowrank":256,"num_nextn_predict_layers":1,"max_position_embeddings":32768,"rms_norm_eps":1e-6,"rope_theta":10000000.0}}
    ;
    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };

    // 1. Open live fake-driver CUDA handle with context=64, max_concurrent=1 (with MTP).
    const oa1: Open = .{
        .model_dir = Str.of(""),
        .model_type = Str.of("qwen4_moe"),
        .config_json = Str.of(cuda_cfg),
        .context = 64,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = Str.of("{\"route\":\"cuda\",\"prefill_chunk\":64}"),
        .host = &host,
    };
    var info1: QsModelInfo = .{};
    var v1: Verdict = .{};
    const mh1 = openForServe(&oa1, &info1, &v1) orelse return error.TestUnexpectedResult;
    defer vtable.close.?(mh1);
    try testing.expect(v1.isOk());
    try testing.expect(supportsPromptLogprobs(mh1));
    try testing.expect(!supportsCudaBatchedServe(mh1));

    const h1: *Handle = @ptrCast(@alignCast(mh1));
    try testing.expect(h1.cuda_gpu != null);
    try testing.expect(h1.cuda_gpu.?.mtp != null);

    var slot_u64: u64 = 0;
    var cached: u32 = 0;
    const prompt_60: [60]u32 = @splat(0);
    try testing.expect(vtable.alloc_slot.?(mh1, 1, Span(u32).of(&prompt_60), &.{}, &slot_u64, &cached).isOk());
    defer vtable.free_slot.?(mh1, slot_u64, 0, 0);
    const slot: u32 = @intCast(slot_u64);

    // Prefill 60 tokens so only 4 tokens of context remain (60 + 8 > 64).
    var pf_logits: ?[]const f32 = null;
    try testing.expect(prefillSliceAt(mh1, slot, &prompt_60, 0, true, null, &pf_logits).isOk());
    try testing.expectEqual(@as(u32, 60), h1.cuda_gpu.?.slots[slot].pos);
    h1.cuda_gpu.?.slots[slot].mtp_synced = true;
    h1.cuda_gpu.?.last_commit_t = 1;

    // L1: Speculative round requesting 7 drafts (8 rows > 4 remaining) is refused by beginCudaRead
    // BEFORE Ledger.bind, leaving the slot usable for the next step.
    var draft_buf: [8]u32 = @splat(0);
    var verify_buf: [9]u32 = @splat(0);
    var n_draft: u32 = 99;
    const spec_v = runCudaSpeculativeRound(mh1, slot, 0, 7, null, &draft_buf, &verify_buf, &n_draft);
    try testing.expect(!spec_v.isOk());
    try testing.expectEqual(@as(u32, 0), n_draft);
    try testing.expect(h1.slotUsable(slot));

    // Slot is still usable: a 1-token decode succeeds and advances pos 60 -> 61.
    var dec_logits: ?[]const f32 = null;
    try testing.expect(decodeStepSlice(mh1, slot, 0, &dec_logits).isOk());
    try testing.expectEqual(@as(u32, 61), h1.cuda_gpu.?.slots[slot].pos);

    // L2: Marking the executor unusable returns ExecutorUnusable and does NOT poison the slot.
    h1.cuda_gpu.?.exec.unusable = true;
    const u_v = decodeStepSlice(mh1, slot, 0, &dec_logits);
    try testing.expectEqual(Verdict.Code.failed, u_v.code);
    try testing.expectEqualStrings("ExecutorUnusable", u_v.whySlice());
    try testing.expect(h1.slotUsable(slot));
    h1.cuda_gpu.?.exec.unusable = false;
    try testing.expect(decodeStepSlice(mh1, slot, 0, &dec_logits).isOk());
    try testing.expectEqual(@as(u32, 62), h1.cuda_gpu.?.slots[slot].pos);

    // 2. Multi-slot live CUDA handle (max_concurrent=2) enables batched serve and disables prompt_logprobs.
    var oa2 = oa1;
    oa2.max_concurrent = 2;
    var info2: QsModelInfo = .{};
    var v2: Verdict = .{};
    const mh2 = openForServe(&oa2, &info2, &v2) orelse return error.TestUnexpectedResult;
    defer vtable.close.?(mh2);
    try testing.expect(v2.isOk());
    try testing.expect(supportsCudaBatchedServe(mh2));
    try testing.expect(!supportsPromptLogprobs(mh2));
}
