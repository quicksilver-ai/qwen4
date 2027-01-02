// SPDX-License-Identifier: Apache-2.0
//! Single-source served-kernel capture and load-time pipeline pre-creation for `quicksilver-ai/qwen4`.
//!
//! Drives the EXACT real `forward_dataflow.executeForwardStep` + load-time router prep across
//! every served regime (decode `M=1..12`, narrow `M=16,32`, prefill `M=64,512,2048`, dense SDPA
//! `kv<=2048`, sparse QSA `kv>2048`, PLE `.bf16`/`.hint4l`/`.hint4xl`, `routes/hint8` `.hint4l`/`.hint8`,
//! `routes/oq4e` `.q4_g64`, and fallback unjoined shapes) using a zero-GPU demand-paged `MAP_ANON`
//! mock `hal.VTable`.
//!
//! Two callers share this ONE single source of truth (zero hand-typed kernel lists):
//!   1. Build time (`tools/qwen4_aot_metallib.zig`): captures every `(source, fn_name, math_mode)`
//!      the server can create and compiles them into ONE `qwen4_served.metallib` + manifest.
//!   2. Load time (`MetalExecutor.init`): forwards `kernelCompile` / `kernelCompileFc` directly to
//!      the live `qs.Context`'s `PipelineCache` so every served PSO is created from the ONE
//!      precompiled `.metallib` at startup with zero GPU dispatches and zero runtime JIT.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const qs_ops = @import("quickgroup_ops_host");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_hc = @import("turbonax_hc");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_quant = @import("turbonax_quant");
const turbonax_dflash2 = @import("turbonax_dflash2");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const qwen4_model = @import("qwen4_model");

const config = @import("../config.zig");
const route = @import("../route.zig");
const mw = @import("metal_weights.zig");
const model_weights = @import("model_weights.zig");
const fc_dispatch = @import("fc_dispatch.zig");
const linear_dispatch = @import("linear_dispatch.zig");
const forward_plan = @import("../routes/forward_plan.zig");
const forward_dataflow = @import("../routes/forward_dataflow.zig");
const telemetry_mod = @import("call_telemetry.zig");
const ple_hash = @import("ple_hash.zig");
const quickweights = @import("quickweights.zig");
const spec_tree = @import("spec_tree.zig");
const spec_decode = @import("spec_decode.zig");
const step_forms = @import("step_forms.zig");
const drafter_mtp = @import("drafter_mtp.zig");
const drafter_dflash2 = @import("drafter_dflash2.zig");
const step_kernels = @import("step_kernels.zig");

pub const CapturedKernel = struct {
    source: []const u8,
    source_sha256: [32]u8,
    fn_name: []const u8,
    math_mode: qs.MathMode,
};

const CaptureState = struct {
    allocator: Allocator,
    /// Non-null during build-time capture.
    captured: ?*std.ArrayList(CapturedKernel) = null,
    /// Non-null during load-time PSO pre-creation on a live `qs.Context`.
    warm_ctx: ?*qs.Context = null,
    warm_count: usize = 0,
    /// Demand-paged `MAP_ANON` backing allocations (freed in `bufferRelease`).
    allocs: std.AutoHashMapUnmanaged(usize, usize) = .empty,
};

var g_state_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_state: ?*CaptureState = null;

var g_dummy_dev_tok: u8 = 1;
var g_dummy_stream_tok: u8 = 2;
var g_dummy_event_tok: u8 = 3;
var g_dummy_cmd_tok: u8 = 4;
var g_dummy_enc_tok: u8 = 5;
var g_dummy_kernel_tok: u8 = 6;

const MockVTable = struct {
    fn deviceInitDefault(_: qs.backend.BackendConfig, out_info: *qs.DeviceInfo) qs.Error!*anyopaque {
        var obs: qs.qd_observe.QdObservation = .{
            .max_buffer_length = 64 * 1024 * 1024 * 1024,
            .recommended_working_set_size = 96 * 1024 * 1024 * 1024,
            .memory_size_bytes = 512 * 1024 * 1024 * 1024,
            .max_threadgroup_memory_length = 32768,
            .max_threads_per_threadgroup = 1024,
            .iogpu_resource_limit = 0,
            .gpu_cores = 80,
            .os_major = 26,
            .os_minor = 2,
            .os_patch = 0,
            .has_unified_memory = 1,
            .supports_apple7 = 1,
            .supports_apple8 = 1,
            .supports_apple9 = 1,
            .supports_apple10 = 1,
            .supports_metal3 = 1,
            .os_at_least_macos_15 = 1,
            .os_at_least_macos_26 = 1,
            .os_at_least_macos_26_2 = 1,
            .os_at_least_macos_27 = 0,
        };
        obs.setName("Apple M5 Ultra");
        obs.setArchName("applegpu_g17d");
        out_info.* = qs.DeviceInfo.fromMetalObservation(obs);
        out_info.max_buffer_bytes = obs.max_buffer_length;
        out_info.recommended_working_set_bytes = obs.recommended_working_set_size;
        return @ptrCast(&g_dummy_dev_tok);
    }

    fn noop1(_: *anyopaque) void {}
    fn noop2(_: *anyopaque, _: *anyopaque) void {}
    fn archName(_: *anyopaque, out: []u8) []const u8 {
        const s = "applegpu_g17d";
        const n = @min(s.len, out.len);
        @memcpy(out[0..n], s[0..n]);
        return out[0..n];
    }

    fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
        return @ptrCast(&g_dummy_stream_tok);
    }

    fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
        const st = g_state orelse return qs.Error.BufferAllocFailed;
        const page: usize = 16384;
        const actual = std.mem.alignForward(usize, @max(len, page), page);
        const mapped = std.posix.mmap(
            null,
            actual,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        ) catch return qs.Error.BufferAllocFailed;
        const addr = @intFromPtr(mapped.ptr);
        st.allocs.put(st.allocator, addr, actual) catch {
            std.posix.munmap(mapped);
            return qs.Error.OutOfMemory;
        };
        return .{
            .raw = @ptrFromInt(addr),
            .host_ptr = mapped.ptr,
            .len = actual,
            .domain = domain,
        };
    }

    fn bufferWrapHostNoCopy(_: *anyopaque, ptr: *anyopaque, _: usize) qs.Error!*anyopaque {
        return ptr;
    }

    fn bufferRetain(buf: *anyopaque) ?*anyopaque {
        return buf;
    }

    fn bufferRelease(buf: *anyopaque) void {
        const st = g_state orelse return;
        const addr = @intFromPtr(buf);
        if (st.allocs.fetchRemove(addr)) |kv| {
            const slice: []align(std.heap.page_size_min) u8 = @as([*]align(std.heap.page_size_min) u8, @ptrFromInt(addr))[0..kv.value];
            std.posix.munmap(slice);
        }
    }

    fn copyH2D(_: *anyopaque, _: *anyopaque, dst_host: ?[*]u8, dst_len: usize, dst_off: usize, src: []const u8) qs.Error!void {
        if (dst_host) |hp| {
            if (dst_off + src.len <= dst_len) {
                @memcpy(hp[dst_off .. dst_off + src.len], src);
            }
        }
    }

    fn copyD2H(_: *anyopaque, dst: []u8, _: *anyopaque, src_host: ?[*]const u8, src_len: usize, src_off: usize) qs.Error!void {
        if (src_host) |hp| {
            if (src_off + dst.len <= src_len) {
                @memcpy(dst, hp[src_off .. src_off + dst.len]);
            }
        } else {
            @memset(dst, 0);
        }
    }

    fn recordOrWarm(
        lang: qs.KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: qs.MathMode,
        fc: *const qs.FnConstants,
    ) qs.Error!qs.backend.CompiledKernel {
        const st = g_state orelse return qs.Error.PipelineCompileFailed;
        if (lang == .msl) {
            if (st.captured) |list| {
                const sha = catalog.metal_units.sourceSha256(source);
                var exists = false;
                for (list.items) |it| {
                    if (it.math_mode == math_mode and
                        std.mem.eql(u8, &it.source_sha256, &sha) and
                        std.mem.eql(u8, it.fn_name, fn_name_z))
                    {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    const src_copy = st.allocator.dupe(u8, source) catch return qs.Error.OutOfMemory;
                    errdefer st.allocator.free(src_copy);
                    const fn_copy = st.allocator.dupe(u8, fn_name_z) catch return qs.Error.OutOfMemory;
                    list.append(st.allocator, .{
                        .source = src_copy,
                        .source_sha256 = sha,
                        .fn_name = fn_copy,
                        .math_mode = math_mode,
                    }) catch {
                        st.allocator.free(fn_copy);
                        return qs.Error.OutOfMemory;
                    };
                }
            }
            if (st.warm_ctx) |rctx| {
                if (fc.len == 0) {
                    _ = try rctx.pipelines.getOrCompileStatic(rctx.dev, .msl, source, fn_name_z, math_mode);
                } else {
                    _ = try rctx.pipelines.getOrCompileStaticFc(rctx.dev, .msl, source, fn_name_z, math_mode, fc);
                }
                st.warm_count += 1;
            }
        }
        return .{
            .raw = @ptrCast(&g_dummy_kernel_tok),
            .max_threads_per_block = 1024,
            .warp_size = 32,
            .static_tg_memory_bytes = 0,
            .written_slots = null,
        };
    }

    fn kernelCompile(_: *anyopaque, lang: qs.KernelLanguage, source: []const u8, fn_name_z: [:0]const u8, math_mode: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
        return recordOrWarm(lang, source, fn_name_z, math_mode, &.none);
    }

    fn kernelCompileFc(_: *anyopaque, lang: qs.KernelLanguage, source: []const u8, fn_name_z: [:0]const u8, math_mode: qs.MathMode, fc: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
        return recordOrWarm(lang, source, fn_name_z, math_mode, fc);
    }

    fn eventCreate(_: *anyopaque) qs.Error!*anyopaque {
        return @ptrCast(&g_dummy_event_tok);
    }
    fn eventValue(_: *anyopaque) u64 {
        return 0;
    }
    fn eventSignalCpu(_: *anyopaque, _: u64) void {}
    fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
        return @ptrCast(&g_dummy_cmd_tok);
    }
    fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
    fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
        return @ptrCast(&g_dummy_enc_tok);
    }
    fn cmdAddCompletedHandler(_: *anyopaque, fn_ptr: qs.backend.CmdCompletedFn, ctx_ptr: ?*anyopaque) qs.Error!void {
        fn_ptr(ctx_ptr, 0);
    }
    fn cmdCommitAsync(_: *anyopaque) qs.Error!void {}
    fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
        return .{};
    }
    fn lastError() []const u8 {
        return "served_capture mock";
    }
};

fn buildMockVTable() qs.backend.VTable {
    var vt: qs.backend.VTable = undefined;
    vt.kind = .metal;
    vt.deviceInitDefault = MockVTable.deviceInitDefault;
    vt.deviceRelease = MockVTable.noop1;
    vt.deviceArchName = MockVTable.archName;
    vt.streamCreate = MockVTable.streamCreate;
    vt.streamRelease = MockVTable.noop1;
    vt.residencyAdd = null;
    vt.residencyRemove = null;
    vt.residencyCommit = null;
    vt.bufferAlloc = MockVTable.bufferAlloc;
    vt.bufferWrapHostNoCopy = MockVTable.bufferWrapHostNoCopy;
    vt.bufferRetain = MockVTable.bufferRetain;
    vt.bufferRelease = MockVTable.bufferRelease;
    vt.copyH2D = MockVTable.copyH2D;
    vt.copyD2H = MockVTable.copyD2H;
    vt.kernelCompile = MockVTable.kernelCompile;
    vt.kernelCompileFc = MockVTable.kernelCompileFc;
    if (@hasField(qs.backend.VTable, "kernelRegisterPrecompiled")) {
        vt.kernelRegisterPrecompiled = null;
    }
    if (@hasField(qs.backend.VTable, "kernelRuntimeCompileEntry")) {
        vt.kernelRuntimeCompileEntry = null;
    }
    vt.kernelRelease = MockVTable.noop1;
    vt.eventCreate = MockVTable.eventCreate;
    vt.eventRelease = MockVTable.noop1;
    vt.eventValue = MockVTable.eventValue;
    vt.eventSignalCpu = MockVTable.eventSignalCpu;
    vt.cmdBegin = MockVTable.cmdBegin;
    vt.cmdWaitEvent = MockVTable.cmdEv;
    vt.cmdSignalEvent = MockVTable.cmdEv;
    vt.cmdBeginCompute = MockVTable.cmdBeginCompute;
    vt.cmdBeginComputeConcurrent = MockVTable.cmdBeginCompute;
    qs.backend.setNoopEncoderHooks(&vt);
    vt.cmdAddCompletedHandler = MockVTable.cmdAddCompletedHandler;
    vt.cmdCommitAsync = MockVTable.cmdCommitAsync;
    vt.cmdWait = MockVTable.cmdWait;
    vt.cmdCommitAndWait = MockVTable.cmdWait;
    vt.cmdRelease = MockVTable.noop1;
    vt.lastError = MockVTable.lastError;
    return vt;
}

const mock_vtable: qs.backend.VTable = buildMockVTable();

const MockContext = struct { ctx: qs.Context, owned_facts: ?*qs.DeviceFacts };

fn makeMockContext(allocator: Allocator, real_facts: ?*qs.DeviceFacts) !MockContext {
    return makeMockContextOn(&mock_vtable, allocator, real_facts);
}

fn makeMockContextOn(vt: *const qs.backend.VTable, allocator: Allocator, real_facts: ?*qs.DeviceFacts) !MockContext {
    var info: qs.DeviceInfo = .{};
    const dev_raw = try mock_vtable.deviceInitDefault(.{}, &info);
    var owned_facts: ?*qs.DeviceFacts = null;
    const facts_ptr: *qs.DeviceFacts = if (real_facts) |rf| rf else blk: {
        const f = try allocator.create(qs.DeviceFacts);
        var prof: qs.quickdevice.DeviceProfile = .{};
        try prof.setField(allocator, .page_size, 16384, .host);
        try prof.setField(allocator, .max_buffer_bytes, 64 * 1024 * 1024 * 1024, .host);
        try prof.setField(allocator, .recommended_working_set_bytes, 96 * 1024 * 1024 * 1024, .host);
        try prof.setField(allocator, .total_memory_bytes, 512 * 1024 * 1024 * 1024, .host);
        try prof.setField(allocator, .unified_memory, true, .host);
        f.* = .{
            .join_key_buf = @splat(0),
            .join_key_len = 0,
            .profile = prof,
            .ledger = qs.MemoryLedger.init(256 * 1024 * 1024 * 1024),
            .is_test = false,
        };
        owned_facts = f;
        break :blk f;
    };
    errdefer if (owned_facts) |of| {
        of.ledger.deinit();
        allocator.destroy(of);
    };
    const dev: qs.Device = .{
        .vt = vt,
        .raw = dev_raw,
        .info = info,
        .env = try qs.config.snapshot(),
        .facts = facts_ptr,
    };
    const stream = try dev.createStream();
    const ctx = try qs.Context.initFromDeviceAndStream(allocator, dev, stream);
    return .{ .ctx = ctx, .owned_facts = owned_facts };
}

fn allocHint8Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
    const wq = try arena.allocTensor(&.{ out_dim, in_dim }, .int8);
    const ws = try arena.allocTensor(&.{ @divExact(in_dim, 256), out_dim }, .float32);
    return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
}

fn allocHintV2Linear(arena: *qs.Arena, format: config.Hint8ExpertFormat, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
    const v2 = format.hintV2() orelse return error.UnsupportedRoute;
    const bits: i32 = @intCast(v2.bits);
    const sel_b: i32 = @intCast(v2.selector_bytes);
    const wq = try arena.allocTensor(&.{ out_dim, @divExact(in_dim * bits, 8) }, .uint8);
    const wm = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 256) * sel_b }, .uint8);
    const ws = try arena.allocTensor(&.{ @divExact(in_dim, 256), out_dim }, .float32);
    return .{ .hint_v2 = .{ .format = format, .w_q = wq, .w_m = wm, .w_s = ws } };
}

fn allocBf16Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
    return .{ .bf16 = try arena.allocTensor(&.{ out_dim, in_dim }, .bfloat16) };
}

fn allocQ4G64Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
    const wq = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 8) }, .uint32);
    const sc = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 64) }, .bfloat16);
    const bi = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 64) }, .bfloat16);
    return .{ .q4_g64 = .{ .w_q = wq, .scales = sc, .biases = bi } };
}

fn allocAffineQ8G64Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
    const wq = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 4) }, .uint32);
    const sc = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 64) }, .bfloat16);
    const bi = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 64) }, .bfloat16);
    return .{ .affine = .{ .w_q = wq, .scales = sc, .biases = bi, .bits = 8, .group_size = 64 } };
}

fn allocAffineQ8G128Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
    const wq = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 4) }, .uint32);
    const sc = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 128) }, .bfloat16);
    const bi = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 128) }, .bfloat16);
    return .{ .affine = .{ .w_q = wq, .scales = sc, .biases = bi, .bits = 8, .group_size = 128 } };
}

fn allocAffineQ6G64Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
    const wq = try arena.allocTensor(&.{ out_dim, @divExact(in_dim * 6, 32) }, .uint32);
    const sc = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 64) }, .bfloat16);
    const bi = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 64) }, .bfloat16);
    return .{ .affine = .{ .w_q = wq, .scales = sc, .biases = bi, .bits = 6, .group_size = 64 } };
}

pub fn makeConfig() config.Config {
    return .{
        .vocab_size = 248320,
        .hidden_size = 2048,
        .num_hidden_layers = 4, // L0=GDN, L1=GDN+PLE, L2=GDN, L3=Full-Attn+QSA
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .max_position_embeddings = 32768,
        .full_attention_interval = 4,
        .rms_norm_eps = 1e-6,
        .hc_count = 4,
        .hc_lowrank = 256,
        .has_ple = true,
        .ple_layer_idx = 1,
        .ple_conv_kernel = 4,
        .ple = .{
            .ngram_size = 3,
            .heads_per_ngram = 4,
            .ngram_vocab_size_base = 1024,
            .divisible_by = 512,
            .split_parts = 1,
            .seed = 10007,
        },
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .qsa = .{
            .n_heads = 4,
            .head_dim = 128,
            .budget = 2048,
            .compress_ratio = 4,
        },
        .hint8 = .{
            .is_hint4l_experts = true,
            .block_size = 256,
            .hadamard = 256,
        },
    };
}

pub const SyntheticVariant = struct {
    active_route: route.ActiveRoute,
    expert_kind: enum { hint4l, hint8, hint2v2_s4d8, hint3v2_s16d16, hint4v2_s16d16, hint5v2_s16d16, hint6v2_s16d16, q4_g64, bf16 },
    /// Trunk linear storage format for `routes/hint8` (`.hint8` or packed `.hint6v2_s16d16`/`.hint5v2_s16d16`/`.hint4v2_s16d16`).
    trunk_format: config.Hint8ExpertFormat = .hint8,
    joined: bool,
    /// Real oQ4e pack layout: Q8-G64 embed/trunk/PLE/gate, Q8-G128 shared expert, Q6-G64 lm_head, and PLE `weight_scale`.
    quant_gate: bool = false,
    ple_format: mw.WrappedPleFormat,
    ple_emb_dim: i32 = 1024,
    ple_on_l0: bool = false,
    prefill_router: route.PrefillRouter = route.DEFAULT_PREFILL_ROUTER,
    ms: []const usize,
    kv_positions: []const u32,
};

/// Real published DFlash2 `layers.*.{attention_conv,mlp_conv}.kernel_projection.weight` shape:
/// `[2 * conv_kernel_size(2) * (hidden_size(2048) / conv_group_size(16)), hidden_size(2048)] = [512, 2048]`.
pub const CAPTURED_DFLASH2_CONV_PROJ_SHAPE: [2]i32 = .{ 512, 2048 };

pub const MockSyntheticWeights = struct {
    state: *CaptureState,
    mock: MockContext,
    arena: qs.Arena,
    weights: model_weights.LoadedQwen4Weights,

    pub fn deinit(self: *MockSyntheticWeights, allocator: Allocator) void {
        self.weights.deinit();
        self.arena.deinit();
        self.mock.ctx.deinit();
        if (self.mock.owned_facts) |of| {
            of.ledger.deinit();
            allocator.destroy(of);
        }
        g_state = null;
        self.state.allocs.deinit(allocator);
        allocator.destroy(self.state);
        _ = std.c.pthread_mutex_unlock(&g_state_mu);
    }
};

/// Builds a mock context + synthetic weights for host manifest parity tests (no GPU needed).
pub fn buildSyntheticWeightsOnMock(
    allocator: Allocator,
    v: SyntheticVariant,
) !MockSyntheticWeights {
    _ = std.c.pthread_mutex_lock(&g_state_mu);
    errdefer _ = std.c.pthread_mutex_unlock(&g_state_mu);
    const state = try allocator.create(CaptureState);
    errdefer allocator.destroy(state);
    state.* = .{ .allocator = allocator };
    errdefer state.allocs.deinit(allocator);
    g_state = state;
    errdefer g_state = null;

    var mock = try makeMockContext(allocator, null);
    errdefer {
        mock.ctx.deinit();
        if (mock.owned_facts) |of| {
            of.ledger.deinit();
            allocator.destroy(of);
        }
    }
    var cfg = makeConfig();
    cfg.gdn_state_f32 = config.gdnStateF32ForTrunk(trunkFormatForVariant(v));
    cfg.hint8.trunk_format = v.trunk_format;
    cfg.hint8.expert_format = switch (v.expert_kind) {
        .hint4l => .hint4l_g16,
        .hint8 => .hint8,
        .hint2v2_s4d8 => .hint2v2_s4d8,
        .hint3v2_s16d16 => .hint3v2_s16d16,
        .hint4v2_s16d16 => .hint4v2_s16d16,
        .hint5v2_s16d16 => .hint5v2_s16d16,
        .hint6v2_s16d16 => .hint6v2_s16d16,
        .q4_g64, .bf16 => .unspecified,
    };
    cfg.hint8.is_hint4l_experts = (v.expert_kind == .hint4l);
    if (v.ple_emb_dim == 2048) cfg.ple.heads_per_ngram = 8;
    var arena = try mock.ctx.createArena(4 * 1024 * 1024 * 1024);
    errdefer arena.deinit();
    const weights = try buildSyntheticWeights(allocator, &arena, cfg, v);
    return .{ .state = state, .mock = mock, .arena = arena, .weights = weights };
}

fn trunkFormatForVariant(v: SyntheticVariant) config.TrunkFormat {
    return switch (v.active_route) {
        .hint8 => .hint8,
        .oq4e => if (v.expert_kind == .bf16) .bf16 else .oq4e,
        .rdna_gguf, .rdna_hint => .rdna_gguf,
    };
}

pub fn buildSyntheticWeights(
    allocator: Allocator,
    arena: *qs.Arena,
    cfg: config.Config,
    v: SyntheticVariant,
) !model_weights.LoadedQwen4Weights {
    const H: i32 = @intCast(cfg.hidden_size);
    const HC: i32 = @intCast(cfg.hc_count);
    const LR: i32 = @intCast(cfg.hc_lowrank);
    const KH: i32 = HC * H;
    const E: i32 = @intCast(cfg.num_experts);
    const IMOE: i32 = @intCast(cfg.moe_intermediate_size);
    const SH: i32 = @intCast(cfg.shared_expert_intermediate_size);
    const VOCAB: i32 = @intCast(cfg.vocab_size);

    const makeLin = struct {
        fn f(a: *qs.Arena, r: route.ActiveRoute, tf: config.Hint8ExpertFormat, n: i32, k: i32) !model_weights.LinearTensor {
            return switch (r) {
                .hint8 => if (tf.isHintV2()) allocHintV2Linear(a, tf, n, k) else allocHint8Linear(a, n, k),
                .oq4e => allocQ4G64Linear(a, n, k),
                .rdna_gguf, .rdna_hint => error.UnsupportedRoute,
            };
        }
    }.f;

    const makeHc = struct {
        fn f(a: *qs.Arena, r: route.ActiveRoute, tf: config.Hint8ExpertFormat, joined: bool, with_inj: bool) !model_weights.HcTensorBlock {
            const norm = try a.allocTensor(&.{ 4, 2048 }, .bfloat16);
            if (r == .oq4e) {
                return .{
                    .hc_norm = norm,
                    .hc_norm_raw = norm,
                    .down = try allocAffineQ8G64Linear(a, 256, 8192),
                    .up = try allocAffineQ8G64Linear(a, 8192, 256),
                    .inject = if (with_inj) try allocAffineQ8G64Linear(a, 4, 8192) else null,
                };
            }
            const is_h8_trunk = (r == .hint8 and !tf.isHintV2());
            return .{
                .hc_norm = norm,
                .down = try makeLin(a, r, tf, 256, 8192),
                .up = try makeLin(a, r, tf, 8192, 256),
                .inject = if (with_inj) try allocBf16Linear(a, 4, 8192) else null,
                .up_jhs_q = if (is_h8_trunk and joined) try a.allocTensor(&.{ 2048, 4, 256 }, .int8) else null,
                .up_jhs_s = if (is_h8_trunk and joined) try a.allocTensor(&.{ 2048, 4 }, .float32) else null,
                .inject_t = if (r == .hint8 and joined and with_inj) .{ .raw = try a.allocTensor(&.{ 8192, 4 }, .bfloat16) } else null,
            };
        }
    }.f;

    // Share weights across layers (pure metadata/shape capture — saves virtual address space too!).
    const hc_attn = try makeHc(arena, v.active_route, v.trunk_format, v.joined, true);
    const hc_mlp = try makeHc(arena, v.active_route, v.trunk_format, v.joined, true);
    const final_mixer = try makeHc(arena, v.active_route, v.trunk_format, v.joined, false);

    const oq4e_real_q8 = (v.active_route == .oq4e and v.quant_gate);
    const gdn_block: model_weights.GdnTensorBlock = .{
        .in_proj_qkv = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 8192, H) else try makeLin(arena, v.active_route, v.trunk_format, 8192, H),
        .in_proj_z = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 4096, H) else try makeLin(arena, v.active_route, v.trunk_format, 4096, H),
        .in_proj_a = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 32, H) else try allocBf16Linear(arena, 32, H),
        .in_proj_b = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 32, H) else try allocBf16Linear(arena, 32, H),
        .in_proj_qkvz = if (v.joined) (if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 12288, H) else try makeLin(arena, v.active_route, v.trunk_format, 12288, H)) else null,
        .in_proj_ab = if (v.joined) (if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 64, H) else try allocBf16Linear(arena, 64, H)) else null,
        .in_proj_qkvab = if (v.joined and oq4e_real_q8) try allocAffineQ8G64Linear(arena, 12352, H) else null,
        .in_proj_ab_t = if (v.joined and !oq4e_real_q8) .{ .raw = try arena.allocTensor(&.{ H, 64 }, .bfloat16) } else null,
        .out_proj = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, H, 4096) else try makeLin(arena, v.active_route, v.trunk_format, H, 4096),
        .conv1d_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16),
        .a_log = try arena.allocTensor(&.{32}, .float32),
        .a_log_bf16 = try arena.allocTensor(&.{32}, .bfloat16),
        .dt_bias = try arena.allocTensor(&.{32}, .bfloat16),
        .norm_w = try arena.allocTensor(&.{128}, .bfloat16),
    };

    const full_block: model_weights.FullAttnTensorBlock = .{
        .q_proj = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 8192, H) else try makeLin(arena, v.active_route, v.trunk_format, 8192, H),
        .k_proj = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 512, H) else try makeLin(arena, v.active_route, v.trunk_format, 512, H),
        .v_proj = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 512, H) else try makeLin(arena, v.active_route, v.trunk_format, 512, H),
        .o_proj = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, H, 4096) else try makeLin(arena, v.active_route, v.trunk_format, H, 4096),
        .q_norm = try arena.allocTensor(&.{256}, .bfloat16),
        .k_norm = try arena.allocTensor(&.{256}, .bfloat16),
        .q_norm_f32 = if (v.active_route == .oq4e) try arena.allocTensor(&.{256}, .float32) else null,
        .k_norm_f32 = if (v.active_route == .oq4e) try arena.allocTensor(&.{256}, .float32) else null,
        .idx_qk = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, 640, H) else try makeLin(arena, v.active_route, v.trunk_format, 640, H),
        .idx_q_norm = try arena.allocTensor(&.{128}, .bfloat16),
        .idx_k_norm = try arena.allocTensor(&.{128}, .bfloat16),
        .joined_qkvi = if (v.active_route == .hint8 and v.joined) try makeLin(arena, v.active_route, v.trunk_format, 9856, H) else null,
        .joined_qkvi_q8 = if (v.joined and oq4e_real_q8) try allocAffineQ8G64Linear(arena, 9856, H) else null,
    };

    const experts: model_weights.RoutedExpertsTensor = switch (v.expert_kind) {
        .hint4l => .{ .hint4l = .{
            .gu_w = try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 2) }, .uint8),
            .gu_m = try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 256) }, .uint64),
            .gu_s = try arena.allocTensor(&.{ E, @divExact(H, 256), 2 * IMOE }, .float32),
            .gu_s_enb = if (v.joined) try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 256) }, .float32) else null,
            .gu_w_i8 = null,
            .dn_w = try arena.allocTensor(&.{ E, H, @divExact(IMOE, 2) }, .uint8),
            .dn_m = try arena.allocTensor(&.{ E, H, @divExact(IMOE, 256) }, .uint64),
            .dn_s = try arena.allocTensor(&.{ E, @divExact(IMOE, 256), H }, .float32),
            .dn_s_enb = if (v.joined) try arena.allocTensor(&.{ E, H, @divExact(IMOE, 256) }, .float32) else null,
            .dn_w_i8 = null,
        } },
        .hint8 => .{ .hint8 = .{
            .gu_w = try arena.allocTensor(&.{ E, 2 * IMOE, H }, .int8),
            .gu_s = try arena.allocTensor(&.{ E, @divExact(H, 256), 2 * IMOE }, .float32),
            .gu_s_enb = if (v.joined) try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 256) }, .float32) else null,
            .dn_w = try arena.allocTensor(&.{ E, H, IMOE }, .int8),
            .dn_s = try arena.allocTensor(&.{ E, @divExact(IMOE, 256), H }, .float32),
            .dn_s_enb = if (v.joined) try arena.allocTensor(&.{ E, H, @divExact(IMOE, 256) }, .float32) else null,
        } },
        .hint2v2_s4d8, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => blk: {
            const fmt: config.Hint8ExpertFormat = switch (v.expert_kind) {
                .hint2v2_s4d8 => .hint2v2_s4d8,
                .hint3v2_s16d16 => .hint3v2_s16d16,
                .hint4v2_s16d16 => .hint4v2_s16d16,
                .hint5v2_s16d16 => .hint5v2_s16d16,
                .hint6v2_s16d16 => .hint6v2_s16d16,
                else => unreachable,
            };
            const v2 = fmt.hintV2().?;
            const bits: i32 = @intCast(v2.bits);
            const sel_b: i32 = @intCast(v2.selector_bytes);
            break :blk .{ .hint_v2 = .{
                .format = fmt,
                .gu_w = try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H * bits, 8) }, .uint8),
                .gu_m = try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 256) * sel_b }, .uint8),
                .gu_s = try arena.allocTensor(&.{ E, @divExact(H, 256), 2 * IMOE }, .float32),
                .gu_s_enb = if (v.joined) try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 256) }, .float32) else null,
                .dn_w = try arena.allocTensor(&.{ E, H, @divExact(IMOE * bits, 8) }, .uint8),
                .dn_m = try arena.allocTensor(&.{ E, H, @divExact(IMOE, 256) * sel_b }, .uint8),
                .dn_s = try arena.allocTensor(&.{ E, @divExact(IMOE, 256), H }, .float32),
                .dn_s_enb = if (v.joined) try arena.allocTensor(&.{ E, H, @divExact(IMOE, 256) }, .float32) else null,
            } };
        },
        .q4_g64 => .{ .q4_g64 = .{
            .gu_w = try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 8) }, .uint32),
            .gu_s = try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 64) }, .bfloat16),
            .gu_b = try arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 64) }, .bfloat16),
            .dn_w = try arena.allocTensor(&.{ E, H, @divExact(IMOE, 8) }, .uint32),
            .dn_s = try arena.allocTensor(&.{ E, H, @divExact(IMOE, 64) }, .bfloat16),
            .dn_b = try arena.allocTensor(&.{ E, H, @divExact(IMOE, 64) }, .bfloat16),
        } },
        .bf16 => .{ .bf16 = .{
            .gu_w = try arena.allocTensor(&.{ E, 2 * IMOE, H }, .bfloat16),
            .dn_w = try arena.allocTensor(&.{ E, H, IMOE }, .bfloat16),
        } },
    };

    const moe_block: model_weights.MoeTensorBlock = .{
        .router = try allocBf16Linear(arena, E, H),
        .router_q = if (v.active_route == .hint8 and v.joined and v.prefill_router == .int8) try arena.allocTensor(&.{ E, H }, .int8) else null,
        .router_s = if (v.active_route == .hint8 and v.joined and v.prefill_router == .int8) try arena.allocTensor(&.{ @divExact(H, 256), E }, .float32) else null,
        .sg_rot_f32 = if (v.active_route == .hint8 and v.joined and v.prefill_router == .int8) try arena.allocTensor(&.{H}, .float32) else null,
        .experts = experts,
        .shared_gate = if (oq4e_real_q8) try allocAffineQ8G128Linear(arena, SH, H) else try makeLin(arena, v.active_route, v.trunk_format, SH, H),
        .shared_up = if (oq4e_real_q8) try allocAffineQ8G128Linear(arena, SH, H) else try makeLin(arena, v.active_route, v.trunk_format, SH, H),
        .shared_gate_up = if (v.active_route == .hint8 and v.joined)
            try makeLin(arena, v.active_route, v.trunk_format, 2 * SH, H)
        else if (oq4e_real_q8 and v.joined)
            try allocAffineQ8G128Linear(arena, 2 * SH, H)
        else
            null,
        .shared_down = if (oq4e_real_q8) try allocAffineQ8G128Linear(arena, H, SH) else try makeLin(arena, v.active_route, v.trunk_format, H, SH),
        .shared_expert_gate = if (v.quant_gate) .{ .affine = .{
            .w_q = try arena.allocTensor(&.{ 1, @divExact(H, 4) }, .uint32),
            .scales = try arena.allocTensor(&.{ 1, @divExact(H, 64) }, .bfloat16),
            .biases = try arena.allocTensor(&.{ 1, @divExact(H, 64) }, .bfloat16),
            .bits = 8,
            .group_size = 64,
        } } else try allocBf16Linear(arena, 1, H),
    };

    const ple_k_sz: i32 = @intCast(cfg.ple_conv_kernel);
    const ple_emb_d: i32 = v.ple_emb_dim;
    const ple_block: model_weights.PleLayerTensors = .{
        .key_proj = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, KH, ple_emb_d) else try makeLin(arena, v.active_route, v.trunk_format, KH, ple_emb_d),
        .value_proj = if (oq4e_real_q8) try allocAffineQ8G64Linear(arena, H, ple_emb_d) else try makeLin(arena, v.active_route, v.trunk_format, H, ple_emb_d),
        .joined_kv = if (v.active_route == .hint8 and v.joined) try makeLin(arena, v.active_route, v.trunk_format, KH + H, ple_emb_d) else null,
        .norm_key = try arena.allocTensor(&.{ HC, H }, .bfloat16),
        .norm_query = try arena.allocTensor(&.{ HC, H }, .bfloat16),
        .norm_conv = try arena.allocTensor(&.{ HC, H }, .bfloat16),
        .conv_w = try arena.allocTensor(&.{ KH, ple_k_sz }, .bfloat16),
    };

    const layers = try allocator.alloc(model_weights.LayerTensors, 4);
    errdefer allocator.free(layers);
    layers[0] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = if (v.ple_on_l0) ple_block else null };
    layers[1] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = if (!v.ple_on_l0) ple_block else null };
    layers[2] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = null };
    layers[3] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .full = full_block }, .moe = moe_block, .ple = null };

    const ple_row_bytes: u64 = switch (v.ple_format) {
        .bf16 => 128 * 2,
        .hint4l_g16 => 72,
        .hint4xl_g16_m8, .hint4v2_s16d16 => 76,
        .q4_g32 => 80,
    };
    const ple_nh = try ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );
    const ple_pages: i32 = @intCast(@max((@as(u64, @intCast(ple_nh.total_rows)) * ple_row_bytes + 4095) / 4096, 256));

    _ = LR;
    return .{
        .allocator = allocator,
        .prefix = "model.language_model",
        .active_route = v.active_route,
        .prefill_router = v.prefill_router,
        .embed_tokens = if (oq4e_real_q8) .{ .affine = .{
            .w_q = try arena.allocTensor(&.{ VOCAB, @divExact(H, 4) }, .uint32),
            .scales = try arena.allocTensor(&.{ VOCAB, @divExact(H, 64) }, .bfloat16),
            .biases = try arena.allocTensor(&.{ VOCAB, @divExact(H, 64) }, .bfloat16),
            .bits = 8,
            .group_size = 64,
        } } else .{ .bf16 = try arena.allocTensor(&.{ VOCAB, H }, .bfloat16) },
        .lm_head = if (oq4e_real_q8) try allocAffineQ6G64Linear(arena, VOCAB, H) else try makeLin(arena, v.active_route, v.trunk_format, VOCAB, H),
        .final_mixer = final_mixer,
        .layers = layers,
        .sigtab_bf16 = if (v.active_route == .oq4e) try arena.allocTensor(&.{65536}, .bfloat16) else null,
        .attn_rope_inv_freq_f32 = if (v.active_route == .oq4e) try arena.allocTensor(&.{32}, .float32) else null,
        .gdn_q_scale_bf16 = try arena.allocTensor(&.{1}, .bfloat16),
        .gdn_k_scale_bf16 = try arena.allocTensor(&.{1}, .bfloat16),
        .ple_table = try arena.allocTensor(&.{ ple_pages, 512 }, .uint64),
        .ple_format = v.ple_format,
        .ple_scale = if (v.quant_gate) try arena.allocTensor(&.{ 1, 1 }, .bfloat16) else null,
        .ple_row_bytes = ple_row_bytes,
    };
}

/// Encodes one decode step for each group size that needs two launches of the shared layers, and one for each other
/// form of the dense layers.
fn isWideSampleRow(rows: u32, max_group_rows: u32) bool {
    // `17..32` covers every balanced chunk width `8..16`; `48`, `64`, `96`, `128`, and `max_group_rows`
    // cover multi-chunk steps, `dense_fold` (`> 32` rows), and `hc_smallm` `bm64_sk16` / `bm128_sk16`.
    return (rows >= 17 and rows <= 32) or
        rows == 48 or rows == 64 or rows == 96 or rows == 128 or
        (rows >= 17 and rows == max_group_rows);
}

fn isBorderSampleRow(rows: u32, max_group_rows: u32, borders: step_kernels.SpeedBorders) bool {
    const cuts = [_]u32{
        borders.group_hc_min_rows,
        borders.group_regdirect_min_m,
        borders.group_q2_head_min_m,
    };
    for (cuts) |cut| {
        if (cut <= max_group_rows and (rows == cut or (cut > 1 and rows == cut - 1))) return true;
    }
    return false;
}

fn driveWideGroupSteps(
    allocator: Allocator,
    ctx: *qs.Context,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    first: *const forward_dataflow.SlotDataflowState,
    ple_nh: *const ple_hash.NgramHash,
    sizes: enum { all_sizes, ends },
    keys: step_forms.ServedKeys,
    borders: step_kernels.SpeedBorders,
) !void {
    const Policy = step_kernels.BatchGroupPolicy;
    const max_group_rows = keys.max_batch_rows;
    if (max_group_rows < Policy.A1_MAX_GROUP_ROWS) return;
    var it = keys;
    while (it.next()) |sk| {
        if (sk.regime != .decode_batch or sk.rows <= Policy.A1_MAX_GROUP_ROWS) continue;
        const on_border = isBorderSampleRow(sk.rows, max_group_rows, borders);
        if (!isWideSampleRow(sk.rows, max_group_rows) and !on_border) continue;
        if (sizes == .ends and !on_border and sk.rows != Policy.A1_MAX_GROUP_ROWS + 1 and sk.rows != 32 and sk.rows != 64 and sk.rows != max_group_rows) continue;
        try driveGroupStep(allocator, ctx, scratch, weights, cfg, active_route, first, ple_nh, sk.rows, .pieces, false, borders);
    }
    if (sizes == .ends) {
        if (weights.layers.len > 0 and weights.layers[0].moe.experts == .hint_v2) {
            for ([_]u32{ borders.group_regdirect_min_m -| 1, borders.group_regdirect_min_m }) |r| {
                if (r > Policy.A1_MAX_GROUP_ROWS and r <= max_group_rows) {
                    try driveGroupStep(allocator, ctx, scratch, weights, cfg, active_route, first, ple_nh, r, .pieces, true, borders);
                }
            }
        }
        return;
    }
    for ([_]step_kernels.GroupDense{ .bf16, .int8 }) |dense| {
        for ([_]u32{ Policy.A1_MAX_GROUP_ROWS, 48, 64 }) |r| {
            if (r <= max_group_rows) {
                try driveGroupStep(allocator, ctx, scratch, weights, cfg, active_route, first, ple_nh, r, dense, false, borders);
            }
        }
        if (max_group_rows > 64) {
            try driveGroupStep(allocator, ctx, scratch, weights, cfg, active_route, first, ple_nh, max_group_rows, dense, false, borders);
        }
    }
}

/// As `submitGroupGreedy` does. The requests share the tensors of `first`: nothing runs on the GPU here.
fn driveGroupStep(
    allocator: Allocator,
    ctx: *qs.Context,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    first: *const forward_dataflow.SlotDataflowState,
    ple_nh: *const ple_hash.NgramHash,
    rows: usize,
    dense: step_kernels.GroupDense,
    group_experts_regdirect: bool,
    borders: step_kernels.SpeedBorders,
) !void {
    var host = std.heap.ArenaAllocator.init(allocator);
    defer host.deinit();
    const a = host.allocator();
    const states = try a.alloc(forward_dataflow.SlotDataflowState, rows);
    const slots = try a.alloc(*forward_dataflow.SlotDataflowState, rows);
    for (slots, states) |*slot, *state| {
        state.* = first.*;
        slot.* = state;
    }
    const tokens = try a.alloc(u32, rows);
    @memset(tokens, 3);
    const one_each = try a.alloc(u32, rows);
    @memset(one_each, 1);
    const group: forward_dataflow.GroupRows = try .init(try a.alloc(u32, rows), one_each, @intCast(rows));
    const n: i32 = @intCast(rows);

    try scratch.reset();
    const prep = try forward_dataflow.prepareGroupStep(
        ctx.dev,
        scratch,
        weights,
        cfg,
        active_route,
        tokens,
        group,
        slots,
        try a.alloc(forward_dataflow.BatchedRequestMeta, rows),
        try .init(a, rows),
        null,
        ple_nh,
        null,
        dense,
        dense == .int8,
        group_experts_regdirect,
        false,
        borders,
    );
    const head: forward_dataflow.BatchedDecodeLmMode = .{ .topk = .{
        .k_req = 1,
        .out_idx = try scratch.allocTensor(&.{ n, 1 }, .int32),
        .out_val = try scratch.allocTensor(&.{ n, 1 }, .float32),
        .part_val = try scratch.allocTensor(&.{ n, 64 }, .float32),
        .part_idx = try scratch.allocTensor(&.{ n, 64 }, .int32),
        .nonfinite_flag = try scratch.allocTensor(&.{1}, .uint32),
        .scratch_logits_f32 = first.logits_f32,
    } };
    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    var tel: telemetry_mod.CallTelemetry = .{};
    _ = forward_dataflow.encodeBatchedDecodeStepIntoEncoder(
        ctx.dev,
        fc_dispatch.FcContext.runtimeOnly(ctx).cache(),
        &enc,
        null,
        null,
        scratch,
        &prep,
        weights,
        cfg,
        active_route,
        slots,
        head,
        &tel,
    ) catch |err| {
        std.debug.print("served_capture: the group step of {d} rows ({s}) failed: {s}\n", .{ rows, @tagName(dense), @errorName(err) });
        return err;
    };
    enc.end();
    _ = try cb.commitAndWait();
}

fn driveAllServedRegimes(allocator: Allocator, ctx: *qs.Context, filter_route: ?route.ActiveRoute, keys: step_forms.ServedKeys, borders: step_kernels.SpeedBorders) !void {
    const max_group_rows: u32 = keys.max_batch_rows;
    const base_cfg = makeConfig();

    // 1. Load-time router prep + HINT4L->INT8 unpack (`MetalExecutor.init`).
    if (filter_route == null or filter_route.? == .hint8) {
        var prep_arena = try ctx.createArena(16 * 1024 * 1024);
        defer prep_arena.deinit();
        const rek = try prep_arena.allocTensor(&.{ 256, 2048 }, .bfloat16);
        const rq = try prep_arena.allocTensor(&.{ 256, 2048 }, .int8);
        const rs = try prep_arena.allocTensor(&.{ 8, 256 }, .float32);
        const seg = try prep_arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
        const sgr = try prep_arena.allocTensor(&.{ 1, 2048 }, .float32);
        const up_w = try prep_arena.allocTensor(&.{ 1, 64, 1024 }, .uint8);
        const up_m = try prep_arena.allocTensor(&.{ 1, 64, 8 }, .uint64);
        const up_q = try prep_arena.allocTensor(&.{ 1, 64, 2048 }, .int8);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
            .x = rek,
            .q = rq,
            .s = rs,
            .variant = .r1,
        });
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
            .x = seg,
            .x_rot = sgr,
        });
        _ = try qwen4_model.dispatch.encodeHint4lUnpackG16U64(ctx.dev, &ctx.pipelines, &enc, .{
            .w_pack = up_w,
            .m_scales = up_m,
            .q_out = up_q,
            .total_rows = 64,
            .k_dim = 2048,
            .max_tgs = forward_dataflow.hint4UnpackCoschedBlocks(.win1_oproj_gu_half0, .hint4l),
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Capture Q2-G64 LM-Head + Top-16 HINT8 Rerank (D2 + V1):
        //   - `hint8_to_q2_g64`
        //   - `quant_hint8_rot_f16` (K=2048) & `qwen4_int8_h256_rot_f16` (non-2048 fallback)
        //   - `q2_g64_gemv_top32_bm1_lse0_f16`
        //   - `q2_g64_nax_smallm_lse0_f16` (`M=2, 3, 4, 8`)
        //   - `q2_top32_rerank_blk_nolse_k16_f16`
        var q2_arena = try ctx.createArena(16 * 1024 * 1024);
        defer q2_arena.deinit();
        const q2_vocab: u32 = 2048;
        const q2_k: u32 = 2048;
        const q2_wq = try q2_arena.allocTensor(&.{ @intCast(q2_vocab), @intCast(q2_k) }, .int8);
        const q2_ws = try q2_arena.allocTensor(&.{ @intCast(q2_k / 256), @intCast(q2_vocab) }, .float32);
        const q2_wq2 = try q2_arena.allocTensor(&.{ @intCast(q2_vocab), @intCast(q2_k / 4) }, .uint8);
        const q2_ws2 = try q2_arena.allocTensor(&.{ @intCast(q2_vocab), @intCast(q2_k / 64) }, .float16);
        const q2_wb2 = try q2_arena.allocTensor(&.{ @intCast(q2_vocab), @intCast(q2_k / 64) }, .float16);
        const q2_mask = try q2_arena.allocTensor(&.{1}, .uint8);
        const q2_x_bf16 = try q2_arena.allocTensor(&.{ 16, @intCast(q2_k) }, .bfloat16);
        const q2_x_f16 = try q2_arena.allocTensor(&.{ 16, @intCast(q2_k) }, .float16);
        const q2_x_rot_bf16 = try q2_arena.allocTensor(&.{ 16, @intCast(q2_k) }, .bfloat16);
        const q2_max_tgs: i32 = @intCast(@import("step_kernels.zig").Q2LmHeadPolicy.maxPass1Tgs(q2_vocab));
        const q2_ov = try q2_arena.allocTensor(&.{ 16, q2_max_tgs, 4 }, .float32);
        const q2_oi = try q2_arena.allocTensor(&.{ 16, q2_max_tgs, 4 }, .int32);
        const q2_omax = try q2_arena.allocTensor(&.{ 16, q2_max_tgs }, .float32);
        const q2_osum = try q2_arena.allocTensor(&.{ 16, q2_max_tgs }, .float32);
        const q2_tlps = try q2_arena.allocTensor(&.{16}, .float32);
        const q2_pv = try q2_arena.allocTensor(&.{ 1, 64 }, .float32);
        const q2_pi = try q2_arena.allocTensor(&.{ 1, 64 }, .int32);
        const q2_ids = try q2_arena.allocTensor(&.{16}, .int32);
        const q2_nf = try q2_arena.allocTensor(&.{1}, .uint32);
        const lm_q2: model_weights.LmHeadQ2 = .{
            .wq_q2 = q2_wq2,
            .ws_q2 = q2_ws2,
            .wb_q2 = q2_wb2,
            .suppress_mask = q2_mask,
            .vocab = q2_vocab,
            .k_dim = q2_k,
        };
        var q2_cb = try ctx.beginCommandBuffer(false);
        defer q2_cb.release();
        var q2_enc = try q2_cb.beginComputeConcurrent();
        const pso_h8_to_q2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_nax_int8.q2_lm_head.hint8_to_q2_bundle);
        try turbonax_nax_int8.q2_lm_head.encodeHint8ToQ2WithPso(
            &q2_enc,
            pso_h8_to_q2,
            .{ .n_rows = q2_vocab, .k_dim = q2_k },
            q2_wq,
            q2_ws,
            q2_wq2,
            q2_ws2,
            q2_wb2,
        );
        // Also capture `qwen4_int8_h256_rot_f16` (for non-2048 K fallback).
        {
            var xv256 = try qs.Tensor.initContiguous(q2_x_bf16.mtlBuf(), q2_x_bf16.byteOffset(), q2_x_bf16.hostPtr(), &.{ 1, 256 }, .bfloat16);
            xv256.owner = q2_x_bf16.owner;
            var xf256 = try qs.Tensor.initContiguous(q2_x_f16.mtlBuf(), q2_x_f16.byteOffset(), q2_x_f16.hostPtr(), &.{ 1, 256 }, .float16);
            xf256.owner = q2_x_f16.owner;
            _ = try @import("turbonax_quant").encodeHint8Rot(ctx.dev, &ctx.pipelines, &q2_enc, .{
                .x = xv256,
                .x_rot = xf256,
            });
        }
        // Capture served wide-M Q2 Pass-1 bundles directly from `Q2LmHeadPolicy.servedWidePass1Bundles()`
        // (`allWideNaxPass1Bundles()`) and exercise `cm = 16` through `encodeQ2LmHeadGreedyArgmaxWithK`.
        for (@import("step_kernels.zig").Q2LmHeadPolicy.servedWidePass1BundlesForRows(max_group_rows)) |wb| {
            _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, wb);
        }
        q2_enc.memoryBarrierBuffers();
        for ([_]i32{ 1, 2, 3, 4, 8, 16 }) |cm| {
            var xv = try qs.Tensor.initContiguous(q2_x_bf16.mtlBuf(), q2_x_bf16.byteOffset(), q2_x_bf16.hostPtr(), &.{ cm, @intCast(q2_k) }, .bfloat16);
            xv.owner = q2_x_bf16.owner;
            var xf = try qs.Tensor.initContiguous(q2_x_f16.mtlBuf(), q2_x_f16.byteOffset(), q2_x_f16.hostPtr(), &.{ cm, @intCast(q2_k) }, .float16);
            xf.owner = q2_x_f16.owner;
            var xbf = try qs.Tensor.initContiguous(q2_x_rot_bf16.mtlBuf(), q2_x_rot_bf16.byteOffset(), q2_x_rot_bf16.hostPtr(), &.{ cm, @intCast(q2_k) }, .bfloat16);
            xbf.owner = q2_x_rot_bf16.owner;
            var idv = try qs.Tensor.initContiguous(q2_ids.mtlBuf(), q2_ids.byteOffset(), q2_ids.hostPtr(), &.{cm}, .int32);
            idv.owner = q2_ids.owner;
            for ([_]bool{ true, false }) |use_k32| {
                for ([_]?qs.Tensor{ null, xbf }) |rerank_bf16| {
                    try forward_dataflow.encodeQ2LmHeadGreedyArgmaxWithK(
                        ctx.dev,
                        fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                        &q2_enc,
                        xv,
                        model_weights.LinearTensor{ .hint8 = .{ .w_q = q2_wq, .w_s = q2_ws } },
                        lm_q2,
                        idv,
                        q2_nf,
                        .{
                            .x_rot_f16 = xf,
                            .x_rot_bf16 = rerank_bf16,
                            .out_v = q2_ov,
                            .out_i = q2_oi,
                            .out_max = q2_omax,
                            .out_sum = q2_osum,
                            .top_lps = q2_tlps,
                            .part_val = q2_pv,
                            .part_idx = q2_pi,
                        },
                        use_k32,
                    );
                    q2_enc.memoryBarrierBuffers();
                }
            }
        }
        q2_enc.end();
        _ = try q2_cb.commitAndWait();
    }
    // Load-time all-arena GPU page-table prefault (`encodeGpuPrefaultPages`, both routes).
    {
        var pf_arena = try ctx.createArena(2 * 1024 * 1024);
        defer pf_arena.deinit();
        const pf_src = try pf_arena.allocTensor(&.{ 4, 4096 }, .uint32);
        const pf_sink = try pf_arena.allocTensor(&.{8}, .uint32);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeGpuPrefaultPages(ctx.dev, &ctx.pipelines, &enc, .{
            .src_u32 = pf_src,
            .out_sink = pf_sink,
            .num_pages = 4,
        });
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeGpuWriteTouchPages(ctx.dev, &ctx.pipelines, &enc, .{
            .dst_u32 = pf_src,
            .num_pages = 4,
        });
        // Capture the 5 fast MTP & DFlash2 speculative decoding `qwen4_model` graphs into the
        // ONE `qwen4_served.metallib` (`rt_jit == 0`):
        //   - `qwen4_quant_bf16_to_q4_g64`
        //   - `qwen4_q4_g64_moe_decode_s1_swiglu`
        //   - `qwen4_q4_g64_moe_decode_s2_sum_shared`
        //   - `qwen4_argmax_finite_f32_stage1` & `qwen4_argmax_finite_f32_stage2`
        const q_x = try pf_arena.allocTensor(&.{ 8, 64 }, .bfloat16);
        const q_w = try pf_arena.allocTensor(&.{ 8, 8 }, .uint32);
        const q_s = try pf_arena.allocTensor(&.{ 8, 1 }, .bfloat16);
        const q_b = try pf_arena.allocTensor(&.{ 8, 1 }, .bfloat16);
        _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = q_x,
            .w_q = q_w,
            .scales = q_s,
            .biases = q_b,
        });
        const moe_x = try pf_arena.allocTensor(&.{ 1, 64 }, .bfloat16);
        const moe_gu_w = try pf_arena.allocTensor(&.{ 4, 128, 8 }, .uint32);
        const moe_gu_s = try pf_arena.allocTensor(&.{ 4, 128, 1 }, .bfloat16);
        const moe_gu_b = try pf_arena.allocTensor(&.{ 4, 128, 1 }, .bfloat16);
        const moe_inds = try pf_arena.allocTensor(&.{2}, .uint32);
        const moe_scores = try pf_arena.allocTensor(&.{2}, .bfloat16);
        const moe_act = try pf_arena.allocTensor(&.{ 2, 64 }, .bfloat16);
        const moe_dn_w = try pf_arena.allocTensor(&.{ 4, 64, 8 }, .uint32);
        const moe_dn_s = try pf_arena.allocTensor(&.{ 4, 64, 1 }, .bfloat16);
        const moe_dn_b = try pf_arena.allocTensor(&.{ 4, 64, 1 }, .bfloat16);
        const moe_sh = try pf_arena.allocTensor(&.{ 1, 64 }, .bfloat16);
        const moe_sg = try pf_arena.allocTensor(&.{1}, .bfloat16);
        const moe_y = try pf_arena.allocTensor(&.{ 1, 64 }, .bfloat16);
        _ = try qwen4_model.dispatch.encodeQ4G64MoeDecodeS1Swiglu(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = moe_x,
            .w_q = moe_gu_w,
            .scales = moe_gu_s,
            .biases = moe_gu_b,
            .inds = moe_inds,
            .act_out = moe_act,
        });
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeQ4G64MoeDecodeS2SumShared(ctx.dev, &ctx.pipelines, &enc, .{
            .act_in = moe_act,
            .w_q = moe_dn_w,
            .scales = moe_dn_s,
            .biases = moe_dn_b,
            .inds = moe_inds,
            .scores = moe_scores,
            .sh_down = moe_sh,
            .sg_logit = moe_sg,
            .y_out = moe_y,
        });
        // Capture M=1 HINT8 MoE decode Stage 1 + Stage 2 sum+shared (MTP draft experts).
        const h8m_x = try pf_arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        const h8m_gu_w = try pf_arena.allocTensor(&.{ 4, 512, 256 }, .int8);
        const h8m_gu_s = try pf_arena.allocTensor(&.{ 4, 1, 512 }, .float32);
        const h8m_y1 = try pf_arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        const h8m_act = try pf_arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        const h8m_dn_w = try pf_arena.allocTensor(&.{ 4, 256, 256 }, .int8);
        const h8m_dn_s = try pf_arena.allocTensor(&.{ 4, 1, 256 }, .float32);
        const h8m_sh = try pf_arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        const h8m_y2 = try pf_arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        _ = try qwen4_model.dispatch.encodeHint8MoeDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
            .x_rot = h8m_x,
            .w_q = h8m_gu_w,
            .w_s = h8m_gu_s,
            .inds = moe_inds,
            .y_out = h8m_y1,
        });
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeHint8MoeDecodeS2WsumShared(ctx.dev, &ctx.pipelines, &enc, .{
            .act_rot = h8m_act,
            .w_q = h8m_dn_w,
            .w_s = h8m_dn_s,
            .inds = moe_inds,
            .scores = moe_scores,
            .sh_down = h8m_sh,
            .sg_logit = moe_sg,
            .y_out = h8m_y2,
        });
        const am_logits = try pf_arena.allocTensor(&.{ 1, 256 }, .float32);
        const am_pv = try pf_arena.allocTensor(&.{ 1, 64 }, .float32);
        const am_pi = try pf_arena.allocTensor(&.{ 1, 64 }, .int32);
        const am_out = try pf_arena.allocTensor(&.{2}, .int32);
        const am_nf = try pf_arena.allocTensor(&.{1}, .uint32);
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = am_logits,
            .part_val = am_pv,
            .part_idx = am_pi,
            .out_ids = am_out,
            .nonfinite_flag = am_nf,
            .dst_offset = 0,
        });
        const tk_pv = try pf_arena.allocTensor(&.{ 1, 64 * 20 }, .float32);
        const tk_pi = try pf_arena.allocTensor(&.{ 1, 64 * 20 }, .int32);
        const tk_ov = try pf_arena.allocTensor(&.{ 1, 20 }, .float32);
        const tk_oi = try pf_arena.allocTensor(&.{ 1, 20 }, .int32);
        _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = am_logits,
            .part_val = tk_pv,
            .part_idx = tk_pi,
            .out_val = tk_ov,
            .out_idx = tk_oi,
            .nonfinite_flag = am_nf,
            .k_req = 20,
        });
        // Also capture the dedicated minimal-SMEM k_req == 1 TopK pair (`_stage1_k1`, `_stage2_k1`)
        // so plain greedy decode executes with `rt_jit == 0` (#70).
        const tk1_pv = try pf_arena.allocTensor(&.{ 1, 64 }, .float32);
        const tk1_pi = try pf_arena.allocTensor(&.{ 1, 64 }, .int32);
        const tk1_ov = try pf_arena.allocTensor(&.{ 1, 1 }, .float32);
        const tk1_oi = try pf_arena.allocTensor(&.{ 1, 1 }, .int32);
        _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = am_logits,
            .part_val = tk1_pv,
            .part_idx = tk1_pi,
            .out_val = tk1_ov,
            .out_idx = tk1_oi,
            .nonfinite_flag = am_nf,
            .k_req = 1,
        });
        // Capture BF16 `uint4` Stage-1 Argmax & TopK (`k=20`, `k=1`) for direct BF16 LM-head paths (`rt_jit == 0`).
        const am_logits_bf16 = try pf_arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = am_logits_bf16,
            .part_val = am_pv,
            .part_idx = am_pi,
            .out_ids = am_out,
            .nonfinite_flag = am_nf,
            .dst_offset = 0,
        });
        _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = am_logits_bf16,
            .part_val = tk_pv,
            .part_idx = tk_pi,
            .out_val = tk_ov,
            .out_idx = tk_oi,
            .nonfinite_flag = am_nf,
            .k_req = 20,
        });
        _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = am_logits_bf16,
            .part_val = tk1_pv,
            .part_idx = tk1_pi,
            .out_val = tk1_ov,
            .out_idx = tk1_oi,
            .nonfinite_flag = am_nf,
            .k_req = 1,
        });
        // Capture all 3 `encodePleGatherDevice` (`PleDeviceIdsHashLoader`) variants + `embedTakeTile`
        // for 1-CB chained draft -> verify (`rt_jit == 0` across every PLE format & route).
        const ple_tbl = try pf_arena.allocTensor(&.{ 16, 512 }, .uint64);
        const ple_ids = try pf_arena.allocTensor(&.{ 1, 3 }, .int32);
        const ple_prev = try pf_arena.allocTensor(&.{ 1, 2 }, .uint32);
        const ple_p81 = try pf_arena.allocTensor(&.{81}, .int64);
        const ple_ps = ple_p81.hostSlice(i64).?;
        @memset(ple_ps, 0);
        ple_ps[0] = 3;
        ple_ps[1] = 8;
        ple_ps[2] = 4;
        ple_ps[3] = 3;
        ple_ps[5] = 128;
        ple_ps[6] = 256;
        for (0..8) |h| {
            ple_ps[16 + h] = 16;
            ple_ps[48 + h] = @intCast(h * 16);
        }
        ple_ps[80] = 3;
        const ple_toks = try pf_arena.allocTensor(&.{ 3, 3 }, .uint32);
        const ple_out = try pf_arena.allocTensor(&.{ 3, 8, 128 }, .bfloat16);
        for ([_]qwen4_model.dispatch.PleRowFormat{ .bf16, .hint4l_g16, .hint4xl_g16_m8, .q4_g32, .hint4v2_s16d16 }) |pfmt| {
            _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
                .table = ple_tbl,
                .toks = ple_toks,
                .params_i64 = ple_p81,
                .out = ple_out,
            }, .{ .total_tokens = 3, .n_heads = 8, .dim = 128, .ngram_sz = 3, .format = pfmt });
            _ = try qwen4_model.dispatch.encodePleGatherDevice(ctx.dev, &ctx.pipelines, &enc, .{
                .table = ple_tbl,
                .ids_2d = ple_ids,
                .prev_hist = ple_prev,
                .params_i64 = ple_p81,
                .out = ple_out,
            }, .{ .total_tokens = 3, .n_heads = 8, .dim = 128, .ngram_sz = 3, .w_len = 3, .format = pfmt });
        }
        const emb_tbl = try pf_arena.allocTensor(&.{ 16, 2048 }, .bfloat16);
        const emb_ids = try pf_arena.allocTensor(&.{3}, .int32);
        const emb_out = try pf_arena.allocTensor(&.{ 3, 4, 2048 }, .bfloat16);
        try qs_ops.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, emb_tbl, emb_ids, emb_out, 4);
        // Capture `turbonax#119` + `#130` 16-way split QSA top-K select (nb >= 16,384, >= 64K context)
        // so long-context decode/verify/MTP hit `rt_jit == 0` without allocating a 64K synthetic KV cache.
        const split_nb: i32 = @intCast(turbonax_qsa.SELECT_SPLIT_MIN_NB);
        const split_sc = try pf_arena.allocTensor(&.{ 1, 1, split_nb }, .float32);
        const split_loc = try pf_arena.allocTensor(&.{ 1, 1, @intCast(turbonax_qsa.SELECT_SPLIT_G * turbonax_qsa.SELECT_SPLIT_TOPK) }, .int32);
        const split_ids = try pf_arena.allocTensor(&.{ 1, 1, @intCast(turbonax_qsa.SELECT_SPLIT_TOPK) }, .int32);
        _ = try turbonax_qsa.encodeSelectAuto(ctx.dev, &ctx.pipelines, &enc, .{
            .scores = split_sc,
            .ids = split_ids,
            .local_ids = split_loc,
            .q_offset = split_nb * 4,
            .ratio = 4,
            .policy = .f32_t512_k512_d11,
        });
        // Capture `cast(f32 -> bf16)` used by `encodeHint8LmHeadDirectF32Rounded` (`#84`).
        const cast_f32 = try pf_arena.allocTensor(&.{ 1, 256 }, .float32);
        const cast_bf16 = try pf_arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, cast_f32, cast_bf16);
        // Capture `turbonax#368` + `#372` pooled QSA many-requests kernels (`rt_jit == 0`)
        // plus strided 3D BF16 transpose used to convert `[1, H, B, D]` <-> `[B, H, 1, D]`.
        _ = try turbonax_qsa.many_requests.prewarmCommitRequests(ctx.dev, &ctx.pipelines);
        _ = try turbonax_qsa.many_requests.prewarmScoreSelectRequests(ctx.dev, &ctx.pipelines);
        _ = try turbonax_qsa.many_requests.prewarmAttentionRequests(ctx.dev, &ctx.pipelines);
        // The GDN check for many requests, its replay, and pooled plain decode (#375) — both BF16 rot and fused INT8 quant.
        _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_gdn.lazyVerifyPoolRotBundle(.tl4));
        _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_gdn.lazyVerifyPoolQuantBundle(.tl4));
        _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_gdn.pool_dispatch.decodeReplayPoolBf16Bundle());
        _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_gdn.pool_dispatch.decode1DispPoolRotBundle());
        _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_gdn.pool_dispatch.decode1DispPoolQuantBundle());
        const oq_bhsd = try pf_arena.allocTensor(&.{ 2, 16, 256 }, .bfloat16);
        const oq_bh_dst = try pf_arena.allocTensor(&.{ 2, 16, 256 }, .bfloat16);
        var oq_bhsd_tr = oq_bhsd;
        oq_bhsd_tr.strides = .{ 256, 2 * 256, 1, 0, 0, 0, 0, 0 };
        try qs_ops.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, oq_bhsd_tr, oq_bh_dst);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2. Full served regime sweep covering EVERY branch in `forward_dataflow.zig` & `linear_dispatch.zig`.
    // Sparse QSA `kv_positions` are derived directly from `cfg.qsa.budget` & `cfg.qsa.compress_ratio`
    // (NOT hardcoded from a single run):
    //   - `useSparseQsaForChunk` triggers at `total_kv >= budget + compress_ratio` (`2052`).
    //   - For `m = 1`, `kv_pos = min_sparse_kv - 1 + rem` for `rem in 0..compress_ratio` (`2051..2054`)
    //     hits EVERY reachable `total_kv % compress_ratio` -> BOTH `QsaDecodeSplitPlan` `NS=64` & `NS=65`,
    //     `qsa_decode_parts_gqa8_ch32_bf16`, `tail_len = 0..3`, and `n_new_clamped = 0, 1`!
    //   - `d11_kv_pos = 8192 * compress_ratio + compress_ratio` (`32772`) gives `nb_after = 8193 > 8192`,
    //     hitting `selectQsaPackedPolicy` `.f16_t512_k512_d11` alongside `.f16_t128_k512_d8` & `.f16_t512_k512_d8`.
    const blk_sz: u32 = @max(base_cfg.qsa.compress_ratio, 1);
    const min_sparse_kv: u32 = base_cfg.qsa.budget + blk_sz;
    const min_sparse_pos: u32 = min_sparse_kv - 1;
    const d11_kv_pos: u32 = 8192 * blk_sz + blk_sz;
    var hint8_kv_positions_buf: [16]u32 = undefined;
    var hint8_kv_len: usize = 0;
    hint8_kv_positions_buf[hint8_kv_len] = 0;
    hint8_kv_len += 1;
    // Dense continuation `kv_pos=1, m=64` captures the 4th causal `.full_nax_stock`
    // `(fc[200]=true, fc[201]=false)` specialization (`SQ%64==0, SK%32!=0`) so `rt_jit == 0`.
    hint8_kv_positions_buf[hint8_kv_len] = 1;
    hint8_kv_len += 1;
    for (0..blk_sz) |rem| {
        hint8_kv_positions_buf[hint8_kv_len] = min_sparse_pos + @as(u32, @intCast(rem));
        hint8_kv_len += 1;
    }
    hint8_kv_positions_buf[hint8_kv_len] = d11_kv_pos;
    hint8_kv_len += 1;
    const hint8_kv_positions = hint8_kv_positions_buf[0..hint8_kv_len];
    const sparse_pair_kv_positions = [_]u32{ 0, 1, min_sparse_pos, min_sparse_pos + 1 };

    const variants = [_]SyntheticVariant{
        // Primary served `routes/hint8` (real Qwen4-35B-A3B PLE K=4/D=3/emb=1024 on L1 with deferred_write=true -> L311,
        // HINT4L experts unpacked to INT8, joined QKVI/PLE/QKVZ/JHS, HINT4XL PLE):
        // covers decode M=1..12 (L50, L33, encodeScoreDecode + f32_t512_k512_d11, L103, L110/L296),
        // narrow M=16/32/62 (L215, L142), prefill M=64/65/512/1024/2048/4096 (L311, L267, L215, L142, L159..L213).
        .{
            .active_route = .hint8,
            .expert_kind = .hint4l,
            .joined = true,
            .ple_format = .hint4xl_g16_m8,
            .ple_emb_dim = 1024,
            // Include M=5184 (>5120 S1 inline cap) and M=7232 (>7168 S2 inline cap) alongside
            // 512..2048 (`ko32_f2`) and 4096 (`ko64_f1`) so BOTH inline 4-bit Stage-1/Stage-2 AND
            // unpacked INT8 Stage-1/Stage-2 (`DET5 BM=64`) are AOT-captured into `qwen4_served.metallib` (`rt_jit == 0`).
            .ms = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 32, 62, 64, 65, 512, 1024, 2048, 4096, 5184, 7232 },
            .kv_positions = hint8_kv_positions,
        },
        // Served PLE K=4/D=3 with emb=2048 AND deferred_write=false (`ple_on_l0=true` -> captures L753 + 10240x2048):
        .{
            .active_route = .hint8,
            .expert_kind = .hint4l,
            .joined = true,
            .ple_format = .hint4xl_g16_m8,
            .ple_emb_dim = 2048,
            .ple_on_l0 = true,
            .ms = &.{ 1, 64 },
            .kv_positions = &.{0},
        },
        // `.hint4l_g16` gather variant + unjoined HINT4L prefill fallback
        // (`M = 1..16` HINT4L fails closed with `UnifiedMoePreconditionFailed` when ENB scales / joined `shared_gate_up` are absent):
        .{
            .active_route = .hint8,
            .expert_kind = .hint4l,
            .joined = false,
            .ple_format = .hint4l_g16,
            .ple_emb_dim = 2048,
            .ms = &.{64},
            .kv_positions = &.{0},
        },
        // Pure HINT8 served route (BF16 GDN SSM state via `gdnStateF32ForTrunk(.hint8)` + joined QKVZ/AB/QKVI + Small-M Decode & Coop MoE):
        // captures `qwen4_hint8_moe_decode_s1/s2` at M=1..16 alongside BF16 GDN decode/small-prefill/WY paths
        // and sparse continuation (`has_prev=true, M=512`) so HINT8 runs with `rt_jit == 0` across all context lengths.
        .{
            .active_route = .hint8,
            .expert_kind = .hint8,
            .joined = true,
            .ple_format = .hint4xl_g16_m8,
            .ple_emb_dim = 1024,
            .ms = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32, 62, 64, 512 },
            .kv_positions = &sparse_pair_kv_positions,
        },
        // Recipe-selected INT8 prefill router override (`prefill_router=int8`) on `routes/hint8`:
        // captures `encodeMoeRouterTopkGatePrefillI8` into `qwen4_served.metallib` alongside the
        // default BF16 prefill router (`rt_jit == 0` under both `bf16` and `int8`).
        .{
            .active_route = .hint8,
            .expert_kind = .hint4l,
            .joined = true,
            .ple_format = .hint4xl_g16_m8,
            .ple_emb_dim = 1024,
            .prefill_router = .int8,
            .ms = &.{ 16, 32, 64, 512, 1024 },
            .kv_positions = &.{0},
        },
        // Unjoined fallback paths (`joined=false`, `.bf16` PLE) so synthetic/test fixtures also hit 0 JIT
        // (`M = 1..4` served HINT8 fails closed with `UnifiedMoePreconditionFailed` when joined `shared_gate_up` is absent):
        .{
            .active_route = .hint8,
            .expert_kind = .hint8,
            .joined = false,
            .ple_format = .bf16,
            .ple_emb_dim = 2048,
            .ms = &.{ 5, 16, 64 },
            .kv_positions = &sparse_pair_kv_positions,
        },
        // Real published HINT8-E4-P4 (`hint4v2_s16d16` experts + `hint8` trunk + `hint4v2_s16d16` PLE, emb=2048):
        .{
            .active_route = .hint8,
            .expert_kind = .hint4v2_s16d16,
            .trunk_format = .hint8,
            .joined = true,
            .ple_format = .hint4v2_s16d16,
            .ple_emb_dim = 2048,
            .ms = &.{ 1, 2, 4, 8, 12, 16, 64, 512 },
            .kv_positions = &sparse_pair_kv_positions,
        },
        // Real published HINT6-E4-P4 (packed `hint6v2_s16d16` trunk + `hint4v2_s16d16` experts + `hint4v2_s16d16` PLE):
        .{
            .active_route = .hint8,
            .expert_kind = .hint4v2_s16d16,
            .trunk_format = .hint6v2_s16d16,
            .joined = true,
            .ple_format = .hint4v2_s16d16,
            .ple_emb_dim = 2048,
            .ms = &.{ 1, 4, 8, 12, 16, 64 },
            .kv_positions = &.{0},
        },
        // Real published HINT4-E2-P4 (packed `hint4v2_s16d16` trunk + `hint2v2_s4d8` experts + `hint4v2_s16d16` PLE):
        .{
            .active_route = .hint8,
            .expert_kind = .hint2v2_s4d8,
            .trunk_format = .hint4v2_s16d16,
            .joined = true,
            .ple_format = .hint4v2_s16d16,
            .ple_emb_dim = 2048,
            .ms = &.{ 1, 4, 8, 12, 16, 64 },
            .kv_positions = &.{0},
        },
        // Secondary served `routes/oq4e` (BF16 / MLX affine Q4-G64 + sharded Q4-G32 PLE):
        .{
            .active_route = .oq4e,
            .expert_kind = .q4_g64,
            .joined = true,
            .ple_format = .q4_g32,
            .ple_emb_dim = 2048,
            .ms = &.{ 1, 16, 32, 64, 512 },
            .kv_positions = &sparse_pair_kv_positions,
        },
        // Real oQ4e pack: quantized shared-expert gate and PLE K=4/D=3 with emb=2048.
        .{
            .active_route = .oq4e,
            .expert_kind = .q4_g64,
            .joined = true,
            .quant_gate = true,
            .ple_format = .q4_g32,
            .ple_emb_dim = 2048,
            .ms = &.{ 1, 4, 16, 32, 64, 65, 512 },
            .kv_positions = &sparse_pair_kv_positions,
        },
        .{
            .active_route = .oq4e,
            .expert_kind = .bf16,
            .joined = true,
            .ple_format = .bf16,
            .ple_emb_dim = 2048,
            .ms = &.{ 1, 64 },
            .kv_positions = &.{0},
        },
    };

    var tok_buf: [7232]u32 = undefined;
    for (&tok_buf, 0..) |*t, i| t.* = @intCast((i * 17 + 3) % 1024);

    for (variants) |v| {
        if (filter_route) |fr| {
            if (v.active_route != fr) continue;
        }
        var cfg = makeConfig();
        cfg.gdn_state_f32 = config.gdnStateF32ForTrunk(trunkFormatForVariant(v));
        cfg.hint8.trunk_format = v.trunk_format;
        cfg.hint8.expert_format = switch (v.expert_kind) {
            .hint4l => .hint4l_g16,
            .hint8 => .hint8,
            .hint2v2_s4d8 => .hint2v2_s4d8,
            .hint3v2_s16d16 => .hint3v2_s16d16,
            .hint4v2_s16d16 => .hint4v2_s16d16,
            .hint5v2_s16d16 => .hint5v2_s16d16,
            .hint6v2_s16d16 => .hint6v2_s16d16,
            .q4_g64, .bf16 => .unspecified,
        };
        cfg.hint8.is_hint4l_experts = (v.expert_kind == .hint4l);
        if (v.ple_emb_dim == 2048) {
            // A 2048-dim PLE uses 8 heads/n-gram (16 heads * 128 cols) so quantized 128-col rows stay in-bounds.
            cfg.ple.heads_per_ngram = 8;
        }
        const ple_nh = try ple_hash.NgramHash.init(
            cfg.vocab_size,
            cfg.ple.ngram_size,
            cfg.ple.heads_per_ngram,
            cfg.ple.ngram_vocab_size_base,
            cfg.ple.divisible_by,
            cfg.ple.seed,
            0,
            cfg.ngram_eos,
        );
        const max_m: u32 = @intCast(v.ms[v.ms.len - 1]);
        var max_kv_pos: u32 = 0;
        for (v.kv_positions) |kp| max_kv_pos = @max(max_kv_pos, kp);
        const ctx_win: u32 = @max(@as(u32, 8192), std.mem.alignForward(u32, max_kv_pos + max_m, 4096));
        var w_arena = try ctx.createArena(4 * 1024 * 1024 * 1024);
        defer w_arena.deinit();
        var s_arena = try ctx.createArena(1024 * 1024 * 1024);
        defer s_arena.deinit();

        var weights = try buildSyntheticWeights(allocator, &w_arena, cfg, v);
        defer weights.deinit();
        const df2_cap_cfg: drafter_dflash2.DFlash2Config = .{
            .hidden_size = 2048,
            .vocab_size = cfg.vocab_size,
            .num_hidden_layers = 1,
            .num_attention_heads = 16,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .intermediate_size = 6144,
            .sliding_window = 2048,
            .block_size = 8,
            .mask_token_id = 248077,
            .num_target_layers = 5,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
        };
        const df2_standalone_bytes = drafter_dflash2.maxAppendScratchBytes(df2_cap_cfg, .all_hint8, 2048);
        const df2_chained_bytes = df2_standalone_bytes + drafter_dflash2.maxDraftScratchBytes(df2_cap_cfg, .all_hint8, cfg.vocab_size);
        var cap_weights = weights;
        if (v.active_route == .hint8 and v.joined) cap_weights.group_hc = true;
        const cap_kv: u32 = @max(ctx_win, max_m);
        const cap_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
        const cap_qsa_nb: u32 = @max((cap_kv + cap_blk_sz - 1) / cap_blk_sz, 16);
        const fast_caps = forward_dataflow.FastWeightCaps.fromWeights(&cap_weights, true);
        const cap_batch_rows: u32 = @max(max_group_rows, 64);
        const cap_keys: step_forms.ServedKeys = .{
            .max_batch_rows = cap_batch_rows,
            .max_verify_rows = spec_decode.MAX_VERIFY_TOKENS,
            .max_forced_verify_rows = cap_batch_rows,
            .max_prefill_rows = max_m,
        };
        const cap_peak = forward_dataflow.ScratchPeak.initFromKeys(.{
            .cfg = cfg,
            .active_route = v.active_route,
            .regime = .prefill,
            .tokens_in_step = max_m,
            .max_decode_batch = cap_batch_rows,
            .qsa_nb = cap_qsa_nb,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = cfg.shared_expert_intermediate_size,
            .ple_emb_dim = @intCast(v.ple_emb_dim),
            .ple_k_size = cfg.ple_conv_kernel,
            .has_ple = true,
            .ple_n_heads = ple_nh.n_heads,
            .ple_ngram_size = @max(cfg.ple.ngram_size, 2),
            .emit_logits = true,
            .fast_caps = fast_caps,
            .prefill_router = v.prefill_router,
        }, cap_keys, .{
            .alone = df2_standalone_bytes,
            .after_verify = df2_chained_bytes,
            .after_prefill = if (df2_standalone_bytes == 0) df2_chained_bytes else 0,
        });
        const scratch_bytes = cap_peak.arenaBytes();
        var sc_arena = try ctx.createArena(@intCast(scratch_bytes));
        defer sc_arena.deinit();

        const use_gdn_pingpong = v.active_route == .hint8;
        const gdn_dt: qs.DType = if (cfg.gdn_state_f32) .float32 else .bfloat16;
        var gdn_states: [3]quickweights.GdnStateDvDk = undefined;
        var gdn_convs: [3]qs.Tensor = undefined;
        var gdn_states_alt: [3]quickweights.GdnStateDvDk = undefined;
        var gdn_convs_alt: [3]qs.Tensor = undefined;
        for (0..3) |i| {
            gdn_states[i] = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, gdn_dt) };
            gdn_convs[i] = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
            if (use_gdn_pingpong) {
                gdn_states_alt[i] = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, gdn_dt) };
                gdn_convs_alt[i] = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
            }
        }
        var kvk = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
        var kvv = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
        var qsa_kp = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16)};
        var qsa_kt = [_]qs.Tensor{try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
        var qsa_tl = [_]u32{0};
        var qsa_nb = [_]u32{0};
        const ple_st_len: i32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple.ngram_size);
        const ple_cs = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16);
        const logits = try s_arena.allocTensor(&.{ @intCast(cap_batch_rows), @intCast(cfg.vocab_size) }, .float32);

        var tap_gdn: [3]qs.Tensor = undefined;
        var tap_conv: [3]qs.Tensor = undefined;
        for (&tap_gdn, &tap_conv) |*st, *cs| {
            st.* = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, gdn_dt);
            cs.* = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        }
        const tap: forward_dataflow.StateTap = .{
            .row = forward_dataflow.StateTap.BLOCK,
            .gdn = &tap_gdn,
            .gdn_conv = &tap_conv,
            .ple_conv = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16),
            .mtp_last_stream = null,
            .mtp_tail = null,
        };
        // A prompt step that also copies the state for the next turn (#80): two scans, the second one with
        // whole blocks or with an open one, and the first one with and without an earlier state.
        const tapped_ms = [_]usize{ 2 * forward_dataflow.StateTap.BLOCK, 2 * forward_dataflow.StateTap.BLOCK + 1 };
        const with_tap = v.joined and max_m > tapped_ms[1];

        for (v.kv_positions) |kv_pos| {
            const n_tapped: usize = if (with_tap and (kv_pos == 0 or kv_pos == min_sparse_pos)) tapped_ms.len else 0;
            for (0..v.ms.len + n_tapped) |mi| {
                const tapped = mi >= v.ms.len;
                const m = if (tapped) tapped_ms[mi - v.ms.len] else v.ms[mi];
                // At sparse `kv_pos == min_sparse_pos`: run `M=1` (decode QSA NS=64 + GDN), `M=2,16`
                // (decode-batch sparse QSA `f16_t128_k512_d8`), `M=65` (GDN `tail_init`), and `M=512, 2048`
                // (sparse QSA prefill `f16_t512_k512_d8` + GDN `aligned_init`).
                // At other sparse `kv_pos` (`min_sparse_pos + 1..3` for NS=65 & tail remainders, and
                // `d11_kv_pos` for `f16_t512_k512_d11`): run `M=1` (plus `M=512` at `d11_kv_pos`).
                if (tapped) {} else if (kv_pos == min_sparse_pos) {
                    if (m != 1 and m != 2 and m != 16 and m != 65 and m != 512 and m != 2048) continue;
                } else if (kv_pos == d11_kv_pos) {
                    if (m != 1 and m != 512) continue;
                } else if (kv_pos == 1) {
                    if (m != 64) continue;
                } else if (kv_pos > 0) {
                    if (m != 1) continue;
                }
                var slot: forward_dataflow.SlotDataflowState = .{
                    .gdn_states = &gdn_states,
                    .gdn_conv_states = &gdn_convs,
                    .gdn_states_alt = if (use_gdn_pingpong) &gdn_states_alt else null,
                    .gdn_conv_states_alt = if (use_gdn_pingpong) &gdn_convs_alt else null,
                    .gdn_buf_idx = @splat(0),
                    .kv_k_caches = &kvk,
                    .kv_v_caches = &kvv,
                    .qsa_k_pools = &qsa_kp,
                    .qsa_k_raw_tails = &qsa_kt,
                    .qsa_k_tail_lens = &qsa_tl,
                    .qsa_nb_cached = &qsa_nb,
                    .ple_conv_state = ple_cs,
                    .ple_conv_valid = kv_pos > 0,
                    .ple_prev_toks = @splat(1),
                    .ple_prev_valid = kv_pos > 0,
                    .kv_pos = kv_pos,
                    .logits_f32 = logits,
                    .state_tap = if (tapped) tap else null,
                };
                qsa_nb[0] = kv_pos / 4;
                qsa_tl[0] = kv_pos % 4;
                const regime: forward_plan.ExecRegime = if (m <= 16)
                    .decode_batch
                else
                    .prefill;
                const emit_logits = (m <= 64);
                var tel: telemetry_mod.CallTelemetry = .{};
                _ = forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
                    fc_dispatch.FcContext.runtimeOnly(ctx),
                    &sc_arena,
                    &weights,
                    cfg,
                    v.active_route,
                    regime,
                    tok_buf[0..m],
                    null,
                    &slot,
                    emit_logits,
                    null,
                    null,
                    null,
                    null,
                    &ple_nh,
                    &tel,
                    false,
                    null,
                    null,
                    borders,
                ) catch |err| {
                    std.debug.print(
                        "served_capture: executeForwardStep failed (route={s} exp={s} joined={} ple={s} m={d} kv={d}): {s}\n",
                        .{ @tagName(v.active_route), @tagName(v.expert_kind), v.joined, @tagName(v.ple_format), m, kv_pos, @errorName(err) },
                    );
                    return err;
                };
            }
        }

        if (v.active_route == .hint8 and v.joined) {
            const first: forward_dataflow.SlotDataflowState = .{
                .gdn_states = &gdn_states,
                .gdn_conv_states = &gdn_convs,
                .gdn_states_alt = &gdn_states_alt,
                .gdn_conv_states_alt = &gdn_convs_alt,
                .gdn_buf_idx = @splat(0),
                .kv_k_caches = &kvk,
                .kv_v_caches = &kvv,
                .qsa_k_pools = &qsa_kp,
                .qsa_k_raw_tails = &qsa_kt,
                .qsa_k_tail_lens = &qsa_tl,
                .qsa_nb_cached = &qsa_nb,
                .ple_conv_state = ple_cs,
                .ple_conv_state_alt = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16),
                .ple_conv_valid = true,
                .ple_prev_toks = @splat(1),
                .ple_prev_valid = true,
                .kv_pos = 1,
                .logits_f32 = logits,
            };
            qsa_nb[0] = 0;
            qsa_tl[0] = 1;
            try driveWideGroupSteps(allocator, ctx, &sc_arena, &weights, cfg, v.active_route, &first, &ple_nh, .all_sizes, keys, borders);
            // The switches of a group step are off by default. Their kernels belong to the library all the same.
            var switched = weights;
            switched.group_hc = true;
            try driveWideGroupSteps(allocator, ctx, &sc_arena, &switched, cfg, v.active_route, &first, &ple_nh, .ends, keys, borders);
        }

        // Capture MTP drafter, read-only verify (`TL=2,3` GDN + dense/sparse QSA `W=2,3`),
        // `encodeDecodeReplay`, `ropeDynamic` (`pos_base=1`), and atomic 4-subsystem commit
        // into the ONE `qwen4_served.metallib` (`rt_jit=0` on live speculative serving).
        if (v.active_route == .hint8 and v.joined and v.expert_kind == .hint4l) {
            const mtp_w: model_weights.MtpTensorBlock = .{
                .prefix = "mtp",
                .pre_norm_emb = try w_arena.allocTensor(&.{2048}, .bfloat16),
                .pre_norm_hid = try w_arena.allocTensor(&.{8192}, .bfloat16),
                .fc_emb = try allocHint8Linear(&w_arena, 2048, 2048),
                .fc_hid = try allocHint8Linear(&w_arena, 2048, 2048),
                .fc_hid_flat = false,
                .hc_attn = weights.layers[3].hc_attn,
                .self_attn = weights.layers[3].attn.full,
                .idx_k = try allocHint8Linear(&w_arena, 128, 2048),
                .hc_mlp = weights.layers[3].hc_mlp,
                .moe = weights.layers[3].moe,
                .mixer = weights.final_mixer,
            };
            weights.mtp = mtp_w;

            var gdn_pk = [_]qs.Tensor{
                try s_arena.allocTensor(&.{ 8, 16, 128 }, .float32),
                try s_arena.allocTensor(&.{ 8, 16, 128 }, .float32),
                try s_arena.allocTensor(&.{ 8, 16, 128 }, .float32),
            };
            var gdn_pv = [_]qs.Tensor{
                try s_arena.allocTensor(&.{ 8, 32, 128 }, .float32),
                try s_arena.allocTensor(&.{ 8, 32, 128 }, .float32),
                try s_arena.allocTensor(&.{ 8, 32, 128 }, .float32),
            };
            var gdn_pg = [_]qs.Tensor{
                try s_arena.allocTensor(&.{ 8, 32, 2 }, .float32),
                try s_arena.allocTensor(&.{ 8, 32, 2 }, .float32),
                try s_arena.allocTensor(&.{ 8, 32, 2 }, .float32),
            };
            var gdn_ci = [_]qs.Tensor{
                try s_arena.allocTensor(&.{ 11, 8192 }, .bfloat16),
                try s_arena.allocTensor(&.{ 11, 8192 }, .bfloat16),
                try s_arena.allocTensor(&.{ 11, 8192 }, .bfloat16),
            };
            var cand_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
            var cand_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
            var cand_kr = [_]qs.Tensor{try s_arena.allocTensor(&.{ 8, 128 }, .bfloat16)};
            const ple_cat = try s_arena.allocTensor(&.{ 1, 33, 8192 }, .bfloat16);
            const vh_stream = try s_arena.allocTensor(&.{ 66, 8192 }, .bfloat16);
            const mtp_st: spec_decode.MtpSlotState = .{
                .k_cache = try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16),
                .v_cache = try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16),
                .qsa_k_pool = try s_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16),
                .qsa_k_raw_tail = try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16),
                .last_stream = try s_arena.allocTensor(&.{ 1, 8192 }, .bfloat16),
                .draft_k = try s_arena.allocTensor(&.{ 1, 2, 7, 256 }, .bfloat16),
                .draft_v = try s_arena.allocTensor(&.{ 1, 2, 7, 256 }, .bfloat16),
                .draft_kraw = try s_arena.allocTensor(&.{ 7, 128 }, .bfloat16),
                .draft_stream = try s_arena.allocTensor(&.{ 1, 8192 }, .bfloat16),
                .head_pos_base = 1,
                .head_seq_offset = 16,
                .last_pos = 16,
                .has_last_stream = true,
            };

            const verify_cases = [_]struct { m: usize, kv: u32 }{
                .{ .m = 2, .kv = 16 },
                .{ .m = 3, .kv = 16 },
                .{ .m = 4, .kv = 16 },
                .{ .m = 5, .kv = 16 },
                .{ .m = 6, .kv = 16 },
                .{ .m = 7, .kv = 16 },
                .{ .m = 8, .kv = 16 },
                .{ .m = 2, .kv = min_sparse_pos },
                .{ .m = 3, .kv = min_sparse_pos + 2 },
                .{ .m = 4, .kv = min_sparse_pos + 2 },
                .{ .m = 5, .kv = min_sparse_pos + 2 },
                .{ .m = 6, .kv = min_sparse_pos + 2 },
                .{ .m = 7, .kv = min_sparse_pos + 2 },
                .{ .m = 8, .kv = min_sparse_pos + 2 },
            };
            for (verify_cases) |vc_case| {
                var slot_v: forward_dataflow.SlotDataflowState = .{
                    .gdn_states = &gdn_states,
                    .gdn_conv_states = &gdn_convs,
                    .gdn_states_alt = &gdn_states_alt,
                    .gdn_conv_states_alt = &gdn_convs_alt,
                    .gdn_buf_idx = @splat(0),
                    .kv_k_caches = &kvk,
                    .kv_v_caches = &kvv,
                    .qsa_k_pools = &qsa_kp,
                    .qsa_k_raw_tails = &qsa_kt,
                    .qsa_k_tail_lens = &qsa_tl,
                    .qsa_nb_cached = &qsa_nb,
                    .ple_conv_state = ple_cs,
                    .ple_conv_valid = true,
                    .ple_prev_toks = @splat(1),
                    .ple_prev_valid = true,
                    .kv_pos = vc_case.kv,
                    .logits_f32 = logits,
                    .verify_capture = .{
                        .gdn_pk = &gdn_pk,
                        .gdn_pv = &gdn_pv,
                        .gdn_pg = &gdn_pg,
                        .gdn_conv_in = &gdn_ci,
                        .attn_cand_k = &cand_k,
                        .attn_cand_v = &cand_v,
                        .attn_cand_kraw = &cand_kr,
                        .ple_conv_cat = ple_cat,
                        .verify_h_stream = vh_stream,
                        .has_verify_h_stream = true,
                    },
                    .mtp = mtp_st,
                };
                qsa_nb[0] = vc_case.kv / 4;
                qsa_tl[0] = vc_case.kv % 4;
                var tel_v: telemetry_mod.CallTelemetry = .{};
                _ = forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
                    fc_dispatch.FcContext.runtimeOnly(ctx),
                    &sc_arena,
                    &weights,
                    cfg,
                    .hint8,
                    .tree_verify,
                    tok_buf[0..vc_case.m],
                    null,
                    &slot_v,
                    true,
                    null,
                    null,
                    null,
                    null,
                    &ple_nh,
                    &tel_v,
                    false,
                    null,
                    null,
                    borders,
                ) catch |err| {
                    std.debug.print("served_capture: MTP verify failed (m={d} kv={d}): {s}\n", .{ vc_case.m, vc_case.kv, @errorName(err) });
                    return err;
                };
            }

            // Capture branching-tree verify across ALL widths `W = 3..8`, BOTH dense
            // (`encodeDenseSdpaTreeD256`, one kernel for every width and position)
            // AND sparse QSA (`kv_pos = 2060, 2062, 2063` hitting `n_new = 0, 1, 2`),
            // PLUS both `ple_conv_valid = false` (`has_prev = false`) and `true` (`has_prev = true`)
            // so `encodeStepSplit4VerifyTree2Disp` (TL=3..8), `encodeDecodePartsTree(tree_mode=true)` (W=3..8),
            // `encodeScoreDecodeExtra` (`n_new=0,1,2`), and `encodePleTreeConvAdd` are all AOT-captured.
            const branch_parents_3 = [_]i16{ -1, 0, 0 };
            const branch_parents_4 = [_]i16{ -1, 0, 0, 1 };
            const branch_parents_5 = [_]i16{ -1, 0, 0, 1, 3 };
            const branch_parents_6 = [_]i16{ -1, 0, 0, 1, 3, 4 };
            const branch_parents_7 = [_]i16{ -1, 0, 0, 1, 3, 4, 5 };
            const branch_parents_8 = [_]i16{ -1, 0, 0, 1, 3, 4, 5, 2 };
            const branch_parent_sets = [_][]const i16{
                &branch_parents_3,
                &branch_parents_4,
                &branch_parents_5,
                &branch_parents_6,
                &branch_parents_7,
                &branch_parents_8,
            };
            for (branch_parent_sets) |bpars| {
                const bw: u32 = @intCast(bpars.len);
                const btree = try spec_tree.SpecTree.fromNodes(tok_buf[0..bpars.len], bpars);
                std.debug.assert(!btree.isLinearChain());
                const bt_regimes = [_]struct { kv: u32, ple_valid: bool }{
                    .{ .kv = 32 - bw, .ple_valid = false }, // dense, PLE `has_prev = false`
                    .{ .kv = 16, .ple_valid = true }, // dense, PLE `has_prev = true`
                    .{ .kv = 2060, .ple_valid = true }, // sparse QSA (`tail_len=0`, hits `n_new=0` for W=3..4 and `n_new=1` for W=5..8)
                    .{ .kv = 2062, .ple_valid = true }, // sparse QSA (`tail_len=2`, hits `n_new=1` for W=3..6 and `n_new=2` for W=7..8)
                    .{ .kv = 2063, .ple_valid = true }, // sparse QSA (`tail_len=3`, hits `n_new=1` for W=3..5 and `n_new=2` for W=6..8)
                };
                for (bt_regimes) |br| {
                    var slot_bt: forward_dataflow.SlotDataflowState = .{
                        .gdn_states = &gdn_states,
                        .gdn_conv_states = &gdn_convs,
                        .gdn_states_alt = &gdn_states_alt,
                        .gdn_conv_states_alt = &gdn_convs_alt,
                        .gdn_buf_idx = @splat(0),
                        .kv_k_caches = &kvk,
                        .kv_v_caches = &kvv,
                        .qsa_k_pools = &qsa_kp,
                        .qsa_k_raw_tails = &qsa_kt,
                        .qsa_k_tail_lens = &qsa_tl,
                        .qsa_nb_cached = &qsa_nb,
                        .ple_conv_state = ple_cs,
                        .ple_conv_valid = br.ple_valid,
                        .ple_prev_toks = @splat(1),
                        .ple_prev_valid = br.ple_valid,
                        .kv_pos = br.kv,
                        .logits_f32 = logits,
                        .verify_capture = .{
                            .gdn_pk = &gdn_pk,
                            .gdn_pv = &gdn_pv,
                            .gdn_pg = &gdn_pg,
                            .gdn_conv_in = &gdn_ci,
                            .attn_cand_k = &cand_k,
                            .attn_cand_v = &cand_v,
                            .attn_cand_kraw = &cand_kr,
                            .ple_conv_cat = ple_cat,
                            .verify_h_stream = vh_stream,
                            .has_verify_h_stream = true,
                        },
                        .mtp = mtp_st,
                    };
                    qsa_nb[0] = br.kv / 4;
                    qsa_tl[0] = br.kv % 4;
                    var tel_bt: telemetry_mod.CallTelemetry = .{};
                    _ = forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
                        fc_dispatch.FcContext.runtimeOnly(ctx),
                        &sc_arena,
                        &weights,
                        cfg,
                        .hint8,
                        .tree_verify,
                        btree.tokens[0..btree.len],
                        &btree,
                        &slot_bt,
                        true,
                        null,
                        null,
                        null,
                        null,
                        &ple_nh,
                        &tel_bt,
                        false,
                        null,
                        null,
                        borders,
                    ) catch |err| {
                        std.debug.print(
                            "served_capture: branching-tree verify failed (W={d} kv={d} ple_valid={}): {s}\n",
                            .{ bw, br.kv, br.ple_valid, @errorName(err) },
                        );
                        return err;
                    };
                }
            }

            // Capture MTP draftStep (dense + sparse) + encodeDecodeReplay + encodeObserveTrunk (ropeDynamic) + encodeMtpCommit
            var mtp_cap = mtp_st;
            var d_out: [2]u32 = @splat(0);
            _ = drafter_mtp.runMtpDraftStep(fc_dispatch.FcContext.runtimeOnly(ctx), &sc_arena, &weights, &mtp_w, cfg, .hint8, &mtp_cap, logits, 1, 2, &d_out) catch |err| {
                std.debug.print("served_capture: MTP draft dense failed: {s}\n", .{@errorName(err)});
                return err;
            };
            mtp_cap.head_seq_offset = min_sparse_pos + 2;
            mtp_cap.qsa_nb_cached = (min_sparse_pos + 2) / 4;
            mtp_cap.qsa_tail_len = (min_sparse_pos + 2) % 4;
            mtp_cap.last_pos = min_sparse_pos + 2;
            _ = drafter_mtp.runMtpDraftStep(fc_dispatch.FcContext.runtimeOnly(ctx), &sc_arena, &weights, &mtp_w, cfg, .hint8, &mtp_cap, logits, 1, 2, &d_out) catch |err| {
                std.debug.print("served_capture: MTP draft sparse failed: {s}\n", .{@errorName(err)});
                return err;
            };

            try sc_arena.reset();
            var c_cb = try ctx.beginCommandBuffer(false);
            errdefer c_cb.release();
            var c_enc = try c_cb.beginComputeConcurrent();
            const path_t = try sc_arena.allocTensor(&.{2}, .int32);
            @memset(path_t.hostSlice(i32).?, 0);
            const n_path_t = try sc_arena.allocTensor(&.{1}, .int32);
            const crows_t = try sc_arena.allocTensor(&.{3}, .int32);
            var pk3 = try qs.Tensor.initContiguous(gdn_pk[0].mtlBuf(), gdn_pk[0].byteOffset(), gdn_pk[0].hostPtr(), &.{ 3, 16, 128 }, .float32);
            pk3.owner = gdn_pk[0].owner;
            var pv3 = try qs.Tensor.initContiguous(gdn_pv[0].mtlBuf(), gdn_pv[0].byteOffset(), gdn_pv[0].hostPtr(), &.{ 3, 32, 128 }, .float32);
            pv3.owner = gdn_pv[0].owner;
            var pg3 = try qs.Tensor.initContiguous(gdn_pg[0].mtlBuf(), gdn_pg[0].byteOffset(), gdn_pg[0].hostPtr(), &.{ 3, 32, 2 }, .float32);
            pg3.owner = gdn_pg[0].owner;
            var ci6 = try qs.Tensor.initContiguous(gdn_ci[0].mtlBuf(), gdn_ci[0].byteOffset(), gdn_ci[0].hostPtr(), &.{ 1, 6, 8192 }, .bfloat16);
            ci6.owner = gdn_ci[0].owner;
            var co3 = try qs.Tensor.initContiguous(gdn_convs_alt[0].mtlBuf(), gdn_convs_alt[0].byteOffset(), gdn_convs_alt[0].hostPtr(), &.{ 1, 3, 8192 }, .bfloat16);
            co3.owner = gdn_convs_alt[0].owner;
            _ = turbonax_gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &c_enc, .{
                .state_in = gdn_states[0].raw,
                .pk = pk3,
                .pv = pv3,
                .pg = pg3,
                .path = path_t,
                .n_path = n_path_t,
                .conv_in = ci6,
                .conv_rows = crows_t,
                .state_out = gdn_states_alt[0].raw,
                .conv_out = co3,
            }) catch |err| {
                std.debug.print("served_capture: GDN encodeDecodeReplay failed: {s}\n", .{@errorName(err)});
                return err;
            };
            // Capture composable speculative commit KGDAGs (`encodeKvPathGatherAppend` + `encodeRowGatherBf16`)
            // so branching-tree and partial-accept commits execute with `rt_jit == 0`.
            const kraw_cap_dst = try sc_arena.allocTensor(&.{ 2, 128 }, .bfloat16);
            var ck_cap = try qs.Tensor.initContiguous(cand_k[0].mtlBuf(), cand_k[0].byteOffset(), cand_k[0].hostPtr(), &.{ 1, 2, 8, 256 }, .bfloat16);
            ck_cap.owner = cand_k[0].owner;
            var cv_cap = try qs.Tensor.initContiguous(cand_v[0].mtlBuf(), cand_v[0].byteOffset(), cand_v[0].hostPtr(), &.{ 1, 2, 8, 256 }, .bfloat16);
            cv_cap.owner = cand_v[0].owner;
            var kr_cap = try qs.Tensor.initContiguous(cand_kr[0].mtlBuf(), cand_kr[0].byteOffset(), cand_kr[0].hostPtr(), &.{ 8, 128 }, .bfloat16);
            kr_cap.owner = cand_kr[0].owner;
            _ = qwen4_model.dispatch.encodeKvPathGatherAppend(ctx.dev, &ctx.pipelines, &c_enc, .{
                .cand_k = ck_cap,
                .cand_v = cv_cap,
                .cand_kraw = kr_cap,
                .path = path_t,
                .kv_k_dst = kvk[0],
                .kv_v_dst = kvv[0],
                .kraw_dst = kraw_cap_dst,
                .k_commit = 2,
                .hkv = 2,
                .hd = 256,
                .qsa_hd = 128,
                .active_len = 8,
                .ctx_win = @intCast(kvk[0].shape[2]),
                .base_pos = 0,
            }) catch |err| {
                std.debug.print("served_capture: encodeKvPathGatherAppend failed: {s}\n", .{@errorName(err)});
                return err;
            };
            const rg_dst = try sc_arena.allocTensor(&.{ 2, 2048 }, .bfloat16);
            const rg_src = try sc_arena.allocTensor(&.{ 8, 2048 }, .bfloat16);
            _ = qwen4_model.dispatch.encodeRowGatherBf16(ctx.dev, &ctx.pipelines, &c_enc, .{
                .src = rg_src,
                .row_idx = path_t,
                .dst = rg_dst,
                .src_rows = 8,
                .n_rows = 2,
                .width = 2048,
            }) catch |err| {
                std.debug.print("served_capture: encodeRowGatherBf16 failed: {s}\n", .{@errorName(err)});
                return err;
            };
            const rgf_dst = try sc_arena.allocTensor(&.{ 2, 64 }, .float32);
            const rgf_src = try sc_arena.allocTensor(&.{ 8, 64 }, .float32);
            _ = qwen4_model.dispatch.encodeRowGatherF32(ctx.dev, &ctx.pipelines, &c_enc, .{
                .src = rgf_src,
                .row_idx = path_t,
                .dst = rgf_dst,
                .src_rows = 8,
                .n_rows = 2,
                .width = 64,
            }) catch |err| {
                std.debug.print("served_capture: encodeRowGatherF32 failed: {s}\n", .{@errorName(err)});
                return err;
            };
            const qsa_prep_in = try sc_arena.allocTensor(&.{ 8, 128 }, .bfloat16);
            const qsa_prep_nw = try sc_arena.allocTensor(&.{128}, .bfloat16);
            const qsa_prep_pool = try sc_arena.allocTensor(&.{ 8, 128 }, .bfloat16);
            _ = qwen4_model.dispatch.encodeQsaPoolKPrep(ctx.dev, &ctx.pipelines, &c_enc, .{
                .k_cat = qsa_prep_in,
                .norm_w = qsa_prep_nw,
                .k_pool = qsa_prep_pool,
                .n_blocks = 2,
                .ratio = 4,
                .nb_cached = 0,
                .rope_dims = 64,
                .pos_base = 0,
                .eps = cfg.rms_norm_eps,
                .rope_theta = cfg.rope_theta,
            }) catch |err| {
                std.debug.print("served_capture: encodeQsaPoolKPrep failed: {s}\n", .{@errorName(err)});
                return err;
            };
            // Capture device-driven single-sync DFlash2 verify+commit KGDAGs (`rt_jit == 0`).
            const dyn_path_t = try sc_arena.allocTensor(&.{8}, .int32);
            @memset(dyn_path_t.hostSlice(i32).?, 0);
            const dyn_n_path = try sc_arena.allocTensor(&.{1}, .int32);
            dyn_n_path.hostSlice(i32).?[0] = 2;
            const dyn_kraw_dst = try sc_arena.allocTensor(&.{ 8, 128 }, .bfloat16);
            _ = qwen4_model.dispatch.encodeKvPathGatherAppendDyn(ctx.dev, &ctx.pipelines, &c_enc, .{
                .cand_k = ck_cap,
                .cand_v = cv_cap,
                .cand_kraw = kr_cap,
                .path = dyn_path_t,
                .n_path = dyn_n_path,
                .kv_k_dst = kvk[0],
                .kv_v_dst = kvv[0],
                .kraw_dst = dyn_kraw_dst,
                .max_k_commit = 8,
                .hkv = 2,
                .hd = 256,
                .qsa_hd = 128,
                .active_len = 8,
                .ctx_win = @intCast(kvk[0].shape[2]),
                .base_pos = 0,
            }) catch |err| {
                std.debug.print("served_capture: encodeKvPathGatherAppendDyn failed: {s}\n", .{@errorName(err)});
                return err;
            };
            const dyn_raw_tail = try sc_arena.allocTensor(&.{ 4, 128 }, .bfloat16);
            _ = turbonax_qsa.encodePoolKPrepWithTailDyn(ctx.dev, &ctx.pipelines, &c_enc, .{
                .raw_tail = dyn_raw_tail,
                .k_raw = dyn_kraw_dst,
                .norm_w = qsa_prep_nw,
                .n_path = dyn_n_path,
                .k_pool = qsa_prep_pool,
                .t_len = 0,
                .active_len = 8,
                .ratio = 4,
                .nb_cached = 0,
                .pool_cap = 8,
                .rope_dims = 64,
                .pos_base = 0,
                .eps = cfg.rms_norm_eps,
                .rope_theta = cfg.rope_theta,
            }) catch |err| {
                std.debug.print("served_capture: encodePoolKPrepWithTailDyn failed: {s}\n", .{@errorName(err)});
                return err;
            };
            const sv_in = try sc_arena.allocTensor(&.{80}, .int32);
            @memset(sv_in.hostSlice(i32).?, 0);
            const sv_am = try sc_arena.allocTensor(&.{8}, .int32);
            const sv_nf = try sc_arena.allocTensor(&.{1}, .uint32);
            const sv_out_path = try sc_arena.allocTensor(&.{8}, .int32);
            const sv_out_np = try sc_arena.allocTensor(&.{1}, .int32);
            const sv_out_cr = try sc_arena.allocTensor(&.{3}, .int32);
            const sv_out_pr = try sc_arena.allocTensor(&.{6}, .int32);
            const sv_out_dp = try sc_arena.allocTensor(&.{2}, .int32);
            const sv_out_di = try sc_arena.allocTensor(&.{8}, .int32);
            const sv_out_qp = try sc_arena.allocTensor(&.{1}, .int32);
            const sv_out_am = try sc_arena.allocTensor(&.{5}, .int32);
            const sv_out_meta = try sc_arena.allocTensor(&.{16}, .uint32);
            _ = qwen4_model.dispatch.encodeSpecVerifyGreedy(ctx.dev, &ctx.pipelines, &c_enc, .{
                .verify_in_i32 = sv_in,
                .verify_argmax = sv_am,
                .verify_nonfinite = sv_nf,
                .out_path = sv_out_path,
                .out_n_path = sv_out_np,
                .out_conv_rows = sv_out_cr,
                .out_ple_rows = sv_out_pr,
                .out_df2_pos = sv_out_dp,
                .out_df2_draft_ids = sv_out_di,
                .out_df2_q_pos = sv_out_qp,
                .out_df2_attn_meta = sv_out_am,
                .out_meta = sv_out_meta,
                .active_len = 8,
                .vocab_size = 1024,
                .n_eos = 0,
                .rem_budget = 16,
                .max_tokens_rem = 16,
                .base_pos = 0,
                .ple_state_len = 6,
                .df2_head = 0,
                .df2_ctx_len = 16,
                .df2_base_pos = 0,
                .df2_ring_cap = 512,
                .df2_sliding_window = 512,
                .df2_q_len = 8,
                .df2_attn_want = drafter_dflash2.defaultAttnSplitWant(),
            }) catch |err| {
                std.debug.print("served_capture: encodeSpecVerifyGreedy failed: {s}\n", .{@errorName(err)});
                return err;
            };
            var mtp_obs = mtp_st;
            mtp_obs.reset();
            const mtp_cap_host_small: drafter_mtp.MtpHostScratch = .{
                .tok_ids = try sc_arena.allocTensor(&.{8}, .int32),
            };
            const mtp_cap_host_pf: drafter_mtp.MtpHostScratch = .{
                .tok_ids = try sc_arena.allocTensor(&.{66}, .int32),
            };
            const mtp_cap_host_cm: drafter_mtp.MtpHostScratch = .{
                .tok_ids = try sc_arena.allocTensor(&.{4}, .int32),
            };
            var mtp_sc_cur = drafter_mtp.ScratchCursor.fromArena(&sc_arena);
            _ = drafter_mtp.encodeObserveTrunk(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &c_enc, &mtp_sc_cur, mtp_cap_host_small, &weights, &mtp_w, cfg, .hint8, &mtp_obs, vh_stream, tok_buf[0..8], 0, null) catch |err| {
                std.debug.print("served_capture: MTP encodeObserveTrunk (m=8) failed: {s}\n", .{@errorName(err)});
                return err;
            };
            // Also capture prefill observe (`s_len = 65 > HC_DEC_MAX_M=64`) so both tiled and
            // prefill MTP observe kernels are AOT-compiled into the single `.metallib` (`rt_jit == 0`!).
            mtp_obs.reset();
            const mtp_obs_after_pf = drafter_mtp.encodeObserveTrunk(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &c_enc, &mtp_sc_cur, mtp_cap_host_pf, &weights, &mtp_w, cfg, .hint8, &mtp_obs, vh_stream, tok_buf[0..66], 0, null) catch |err| {
                std.debug.print("served_capture: MTP encodeObserveTrunk (m=66) failed: {s}\n", .{@errorName(err)});
                return err;
            };
            mtp_obs.applyCursorState(mtp_obs_after_pf);
            _ = drafter_mtp.encodeMtpCommit(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &c_enc, &mtp_sc_cur, mtp_cap_host_cm, &weights, &mtp_w, cfg, &mtp_obs, 2, tok_buf[0..3], vh_stream, 66) catch |err| {
                std.debug.print("served_capture: MTP encodeMtpCommit failed: {s}\n", .{@errorName(err)});
                return err;
            };
            c_enc.end();
            _ = try c_cb.commitAndWait();

            // Also capture D1 load-time Q4-G64 MTP (`fc_emb`, `fc_hid`, `joined_qkvi`, `o_proj`,
            // `shared_gate_up`, `shared_down`, `experts = .q4_g64`) AND D3 1-CB chained verify
            // (`encodeForwardStepIntoEncoder` with `DeviceVerifyInput` + `encodePleGatherDevice`)
            // so real M5 Ultra checkpoints with `MLX_SERVE_QWEN4_MTP_Q4=1` hit `rt_jit == 0`!
            var q4_mtp_arena = try ctx.createArena(512 * 1024 * 1024);
            defer q4_mtp_arena.deinit();
            var mtp_self_q4 = weights.layers[3].attn.full;
            mtp_self_q4.q_proj = try allocQ4G64Linear(&q4_mtp_arena, 8192, 2048);
            mtp_self_q4.k_proj = try allocQ4G64Linear(&q4_mtp_arena, 512, 2048);
            mtp_self_q4.v_proj = try allocQ4G64Linear(&q4_mtp_arena, 512, 2048);
            mtp_self_q4.idx_qk = try allocQ4G64Linear(&q4_mtp_arena, 640, 2048);
            mtp_self_q4.joined_qkvi = try allocQ4G64Linear(&q4_mtp_arena, 9856, 2048);
            mtp_self_q4.o_proj = try allocQ4G64Linear(&q4_mtp_arena, 2048, 4096);
            var mtp_moe_q4 = weights.layers[3].moe;
            mtp_moe_q4.shared_gate = try allocQ4G64Linear(&q4_mtp_arena, 512, 2048);
            mtp_moe_q4.shared_up = try allocQ4G64Linear(&q4_mtp_arena, 512, 2048);
            mtp_moe_q4.shared_gate_up = try allocQ4G64Linear(&q4_mtp_arena, 1024, 2048);
            mtp_moe_q4.shared_down = try allocQ4G64Linear(&q4_mtp_arena, 2048, 512);
            mtp_moe_q4.experts = .{ .q4_g64 = .{
                .gu_w = try q4_mtp_arena.allocTensor(&.{ 256, 1024, 256 }, .uint32),
                .gu_s = try q4_mtp_arena.allocTensor(&.{ 256, 1024, 32 }, .bfloat16),
                .gu_b = try q4_mtp_arena.allocTensor(&.{ 256, 1024, 32 }, .bfloat16),
                .dn_w = try q4_mtp_arena.allocTensor(&.{ 256, 2048, 64 }, .uint32),
                .dn_s = try q4_mtp_arena.allocTensor(&.{ 256, 2048, 8 }, .bfloat16),
                .dn_b = try q4_mtp_arena.allocTensor(&.{ 256, 2048, 8 }, .bfloat16),
            } };
            const mtp_w_q4: model_weights.MtpTensorBlock = .{
                .prefix = "mtp",
                .pre_norm_emb = mtp_w.pre_norm_emb,
                .pre_norm_hid = mtp_w.pre_norm_hid,
                .fc_emb = try allocQ4G64Linear(&q4_mtp_arena, 2048, 2048),
                .fc_hid = try allocQ4G64Linear(&q4_mtp_arena, 2048, 2048),
                .fc_hid_flat = false,
                .hc_attn = mtp_w.hc_attn,
                .self_attn = mtp_self_q4,
                .idx_k = try allocQ4G64Linear(&q4_mtp_arena, 128, 2048),
                .hc_mlp = mtp_w.hc_mlp,
                .moe = mtp_moe_q4,
                .mixer = mtp_w.mixer,
            };
            weights.mtp = mtp_w_q4;

            var mtp_q4_cap = mtp_st;
            _ = drafter_mtp.runMtpDraftStep(fc_dispatch.FcContext.runtimeOnly(ctx), &sc_arena, &weights, &mtp_w_q4, cfg, .hint8, &mtp_q4_cap, logits, 1, 2, &d_out) catch |err| {
                std.debug.print("served_capture: Q4-G64 MTP draft dense failed: {s}\n", .{@errorName(err)});
                return err;
            };
            mtp_q4_cap.head_seq_offset = min_sparse_pos + 2;
            mtp_q4_cap.qsa_nb_cached = (min_sparse_pos + 2) / 4;
            mtp_q4_cap.qsa_tail_len = (min_sparse_pos + 2) % 4;
            mtp_q4_cap.last_pos = min_sparse_pos + 2;
            _ = drafter_mtp.runMtpDraftStep(fc_dispatch.FcContext.runtimeOnly(ctx), &sc_arena, &weights, &mtp_w_q4, cfg, .hint8, &mtp_q4_cap, logits, 1, 2, &d_out) catch |err| {
                std.debug.print("served_capture: Q4-G64 MTP draft sparse failed: {s}\n", .{@errorName(err)});
                return err;
            };

            try sc_arena.reset();
            var q4_cb = try ctx.beginCommandBuffer(false);
            errdefer q4_cb.release();
            var q4_enc = try q4_cb.beginComputeConcurrent();
            const q4_host_sm: drafter_mtp.MtpHostScratch = .{
                .tok_ids = try sc_arena.allocTensor(&.{8}, .int32),
            };
            const q4_host_pf: drafter_mtp.MtpHostScratch = .{
                .tok_ids = try sc_arena.allocTensor(&.{66}, .int32),
            };
            const q4_host_cm: drafter_mtp.MtpHostScratch = .{
                .tok_ids = try sc_arena.allocTensor(&.{4}, .int32),
            };
            var q4_sc_cur = drafter_mtp.ScratchCursor.fromArena(&sc_arena);
            var mtp_q4_obs = mtp_st;
            mtp_q4_obs.reset();
            _ = drafter_mtp.encodeObserveTrunk(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &q4_enc, &q4_sc_cur, q4_host_sm, &weights, &mtp_w_q4, cfg, .oq4e, &mtp_q4_obs, vh_stream, tok_buf[0..8], 0, null) catch |err| {
                std.debug.print("served_capture: Q4-G64 MTP encodeObserveTrunk (m=8) failed: {s}\n", .{@errorName(err)});
                return err;
            };
            mtp_q4_obs.reset();
            const mtp_q4_obs_after_pf = drafter_mtp.encodeObserveTrunk(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &q4_enc, &q4_sc_cur, q4_host_pf, &weights, &mtp_w_q4, cfg, .oq4e, &mtp_q4_obs, vh_stream, tok_buf[0..66], 0, null) catch |err| {
                std.debug.print("served_capture: Q4-G64 MTP encodeObserveTrunk (m=66) failed: {s}\n", .{@errorName(err)});
                return err;
            };
            mtp_q4_obs.applyCursorState(mtp_q4_obs_after_pf);
            _ = drafter_mtp.encodeMtpCommit(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &q4_enc, &q4_sc_cur, q4_host_cm, &weights, &mtp_w_q4, cfg, &mtp_q4_obs, 2, tok_buf[0..3], vh_stream, 66) catch |err| {
                std.debug.print("served_capture: Q4-G64 MTP encodeMtpCommit failed: {s}\n", .{@errorName(err)});
                return err;
            };
            q4_enc.end();
            _ = try q4_cb.commitAndWait();

            // Capture D3 1-CB chained verify across ALL MTP (`m=2..3`) and DFlash2 (`m=2..8`) widths
            // (`turbonax_gdn.gdn_unified` TL=2..8, QSA W=2..8, Q2 GEMV m=1..3 + Q2 NAX SmallM m=4..8,
            // and DFlash2 target-layer tap capture modes `.attn_mix`/`.mlp_mix`/`.mean`/`.sum`/`.stream0`).
            const df2_tap_buf = try s_arena.allocTensor(&.{ @intCast(spec_decode.MAX_VERIFY_TOKENS), 2048 }, .bfloat16);
            const df2_tap_arr = [_]qs.Tensor{df2_tap_buf};
            const df2_tap_modes = [_]spec_decode.DFlash2TapMode{ .attn_mix, .mlp_mix, .mean, .sum, .stream0 };
            for ([_]struct { m: u32, kv: u32, tap_idx: usize }{
                .{ .m = 2, .kv = 16, .tap_idx = 0 },
                .{ .m = 3, .kv = 16, .tap_idx = 1 },
                .{ .m = 4, .kv = 16, .tap_idx = 2 },
                .{ .m = 5, .kv = 16, .tap_idx = 3 },
                .{ .m = 6, .kv = 16, .tap_idx = 4 },
                .{ .m = 7, .kv = 16, .tap_idx = 0 },
                .{ .m = 8, .kv = 16, .tap_idx = 0 },
                .{ .m = 3, .kv = min_sparse_pos + 2, .tap_idx = 0 },
                .{ .m = 8, .kv = min_sparse_pos + 2, .tap_idx = 0 },
            }) |dc| {
                var tap_spec: spec_decode.DFlash2TapSpec = .{
                    .num_taps = 1,
                    .layer_shift = 0,
                    .mode = df2_tap_modes[dc.tap_idx],
                    .max_rows = spec_decode.MAX_VERIFY_TOKENS,
                    .out_taps = &df2_tap_arr,
                };
                tap_spec.target_layer_ids[0] = 0;
                var slot_d3: forward_dataflow.SlotDataflowState = .{
                    .gdn_states = &gdn_states,
                    .gdn_conv_states = &gdn_convs,
                    .gdn_states_alt = &gdn_states_alt,
                    .gdn_conv_states_alt = &gdn_convs_alt,
                    .gdn_buf_idx = @splat(0),
                    .kv_k_caches = &kvk,
                    .kv_v_caches = &kvv,
                    .qsa_k_pools = &qsa_kp,
                    .qsa_k_raw_tails = &qsa_kt,
                    .qsa_k_tail_lens = &qsa_tl,
                    .qsa_nb_cached = &qsa_nb,
                    .ple_conv_state = ple_cs,
                    .ple_conv_valid = true,
                    .ple_prev_toks = @splat(1),
                    .ple_prev_valid = true,
                    .kv_pos = dc.kv,
                    .logits_f32 = logits,
                    .verify_capture = .{
                        .gdn_pk = &gdn_pk,
                        .gdn_pv = &gdn_pv,
                        .gdn_pg = &gdn_pg,
                        .gdn_conv_in = &gdn_ci,
                        .attn_cand_k = &cand_k,
                        .attn_cand_v = &cand_v,
                        .attn_cand_kraw = &cand_kr,
                        .ple_conv_cat = ple_cat,
                        .verify_h_stream = vh_stream,
                        .has_verify_h_stream = true,
                    },
                    .mtp = mtp_st,
                    .dflash2_tap = tap_spec,
                };
                qsa_nb[0] = dc.kv / 4;
                qsa_tl[0] = dc.kv % 4;
                try sc_arena.reset();
                const d_ids = try sc_arena.allocTensor(&.{@intCast(dc.m)}, .int32);
                const d_ph = try sc_arena.allocTensor(&.{ 1, @intCast(ple_nh.ngram_size - 1) }, .uint32);
                var prep = try forward_dataflow.prepareForwardStep(
                    ctx.dev,
                    &sc_arena,
                    &weights,
                    cfg,
                    .hint8,
                    .tree_verify,
                    null,
                    .{
                        .ids_i32 = d_ids,
                        .ple_prev_hist = d_ph,
                    },
                    &slot_d3,
                    true,
                    null,
                    &ple_nh,
                );
                prep.speed_borders = borders;
                var d3_cb = try ctx.beginCommandBuffer(false);
                errdefer d3_cb.release();
                var d3_enc = try d3_cb.beginComputeConcurrent();
                var tel_d3: telemetry_mod.CallTelemetry = .{};
                _ = try forward_dataflow.encodeForwardStepIntoEncoder(
                    ctx.dev,
                    fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &d3_enc,
                    null,
                    null,
                    false,
                    &sc_arena,
                    &prep,
                    &weights,
                    cfg,
                    .hint8,
                    .tree_verify,
                    null,
                    &slot_d3,
                    .bf16_only,
                    &tel_d3,
                );
                d3_enc.end();
                _ = try d3_cb.commitAndWait();
            }

            // Capture ALL 19 `turbonax_dflash2` bundles AOT so DFlash2 runs with `rt_jit == 0`.
            const df2_bundles = [_]qs.KernelBundle{
                turbonax_dflash2.dyn_conv_s0_bundle,
                turbonax_dflash2.dyn_conv_s1_bundle,
                turbonax_dflash2.dyn_conv_s0_lb2_bundle,
                turbonax_dflash2.dyn_conv_s0_lb3_bundle,
                turbonax_dflash2.dyn_conv_s0_lb4_bundle,
                turbonax_dflash2.dyn_conv_s0_lb8_bundle,
                turbonax_dflash2.dyn_conv_s1_lb2_bundle,
                turbonax_dflash2.dyn_conv_s1_lb3_bundle,
                turbonax_dflash2.dyn_conv_s1_lb4_bundle,
                turbonax_dflash2.dyn_conv_s1_lb8_bundle,
                turbonax_dflash2.kv_norm_rope_ring_bundle,
                turbonax_dflash2.qkv_norm_rope_bundle,
                turbonax_dflash2.swiglu_bundle,
                turbonax_dflash2.attn_part_bundle,
                turbonax_dflash2.attn_merge_bundle,
                turbonax_dflash2.edges_probs_bundle,
                turbonax_dflash2.scatter_probs_bundle,
                turbonax_dflash2.sampled_select_bundle,
                turbonax_dflash2.overlap_verdict_bundle,
            };
            for (df2_bundles) |b| {
                _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, b);
            }
            for (turbonax_dflash2.allServedPoolBundles()) |b| {
                _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, b);
            }

            // Drive REAL `drafter_dflash2.encodeAppendContext` + `drafter_dflash2.encodeDraftBlock`
            // across BOTH Q4-G64 (default `MLX_SERVE_QWEN4_DFLASH2_BITS=4`) and BF16 (`BITS=16`),
            // `n_rows = 1, 2, 4, 8, 64, 512, 2048` (with ring wrap-around), `q_len = 2..8`,
            // `splits == 1` & `splits >= 2`, DynConv on & off, and Q2 LM-head on & off so
            // `qs.ops.concatAxis` (5-way axis=1), `fc` (`K=10240`), `kernel_projection` (`N=512`),
            // `gate_up_proj` (`N=12288`), `mlp_down` (`K=6144`), and Q2 greedy (`M=1..7`) are ALL
            // AOT-captured into the single `.metallib` (`rt_jit == 0`!).
            {
                var df2_arena = try ctx.createArena(1024 * 1024 * 1024);
                defer df2_arena.deinit();
                const df2_cfg: drafter_dflash2.DFlash2Config = .{
                    .hidden_size = 2048,
                    .vocab_size = cfg.vocab_size,
                    .num_hidden_layers = 1,
                    .num_attention_heads = 16,
                    .num_key_value_heads = 2,
                    .head_dim = 128,
                    .intermediate_size = 6144,
                    .sliding_window = 2048,
                    .block_size = 8,
                    .mask_token_id = 248077,
                    .num_target_layers = 5,
                    .conv_kernel_size = 2,
                    .conv_group_size = 16,
                };
                const df2_ring_cap: u32 = 2048;
                var df2_k_rings = [_]qs.Tensor{try df2_arena.allocTensor(&.{ 2, @intCast(df2_ring_cap), 128 }, .bfloat16)};
                var df2_v_rings = [_]qs.Tensor{try df2_arena.allocTensor(&.{ 2, @intCast(df2_ring_cap), 128 }, .bfloat16)};
                var df2_taps: [5]qs.Tensor = undefined;
                for (0..5) |ti| {
                    df2_taps[ti] = try df2_arena.allocTensor(&.{ 2048, 2048 }, .bfloat16);
                }
                const df2_conv_base = try df2_arena.allocTensor(&.{ 2, 2, 2048 }, .bfloat16);
                const df2_conv_proj: model_weights.LinearTensor = .{ .bf16 = try df2_arena.allocTensor(&CAPTURED_DFLASH2_CONV_PROJ_SHAPE, .bfloat16) };
                const df2_ln = try df2_arena.allocTensor(&.{2048}, .bfloat16);
                const df2_qk_norm = try df2_arena.allocTensor(&.{128}, .bfloat16);
                const df2_pos2 = try df2_arena.allocTensor(&.{2}, .int32);
                const df2_qpos = try df2_arena.allocTensor(&.{1}, .int32);
                const df2_meta5 = try df2_arena.allocTensor(&.{5}, .int32);
                const df2_ids8 = try df2_arena.allocTensor(&.{8}, .int32);
                const df2_nf = try df2_arena.allocTensor(&.{1}, .uint32);

                const df2_selector: drafter_dflash2.CandidateSelectorWeights = .{
                    .hidden_projection = .{ .bf16 = try df2_arena.allocTensor(&.{ 256, 2048 }, .bfloat16) },
                    .predecessor_codebook = try df2_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 256 }, .bfloat16),
                    .successor_codebook = try df2_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 256 }, .bfloat16),
                };

                const df2_q4_layer: drafter_dflash2.DFlash2LayerWeights = .{
                    .input_layernorm = df2_ln,
                    .post_attention_layernorm = df2_ln,
                    .qkv_proj = try allocQ4G64Linear(&df2_arena, 2560, 2048),
                    .kv_proj = try allocQ4G64Linear(&df2_arena, 512, 2048),
                    .o_proj = try allocQ4G64Linear(&df2_arena, 2048, 2048),
                    .q_norm = df2_qk_norm,
                    .k_norm = df2_qk_norm,
                    .attention_conv = .{ .base_kernel = df2_conv_base, .kernel_projection = df2_conv_proj },
                    .gate_up_proj = try allocQ4G64Linear(&df2_arena, 12288, 2048),
                    .mlp_down = try allocQ4G64Linear(&df2_arena, 2048, 6144),
                    .mlp_conv = .{ .base_kernel = df2_conv_base, .kernel_projection = df2_conv_proj },
                };
                const df2_bf16_layer: drafter_dflash2.DFlash2LayerWeights = .{
                    .input_layernorm = df2_ln,
                    .post_attention_layernorm = df2_ln,
                    .qkv_proj = .{ .bf16 = try df2_arena.allocTensor(&.{ 2560, 2048 }, .bfloat16) },
                    .kv_proj = .{ .bf16 = try df2_arena.allocTensor(&.{ 512, 2048 }, .bfloat16) },
                    .o_proj = .{ .bf16 = try df2_arena.allocTensor(&.{ 2048, 2048 }, .bfloat16) },
                    .q_norm = df2_qk_norm,
                    .k_norm = df2_qk_norm,
                    .attention_conv = null,
                    .gate_up_proj = .{ .bf16 = try df2_arena.allocTensor(&.{ 12288, 2048 }, .bfloat16) },
                    .mlp_down = .{ .bf16 = try df2_arena.allocTensor(&.{ 2048, 6144 }, .bfloat16) },
                    .mlp_conv = null,
                };
                var df2_layers_q4 = [_]drafter_dflash2.DFlash2LayerWeights{df2_q4_layer};
                var df2_layers_bf16 = [_]drafter_dflash2.DFlash2LayerWeights{df2_bf16_layer};
                const df2_w_q4: drafter_dflash2.DFlash2Weights = .{
                    .allocator = allocator,
                    .config = df2_cfg,
                    .quantized_q4 = true,
                    .fc = try allocQ4G64Linear(&df2_arena, 2048, 10240),
                    .hidden_norm = df2_ln,
                    .norm = df2_ln,
                    .layers = &df2_layers_q4,
                    .selector = df2_selector,
                };
                const df2_w_bf16: drafter_dflash2.DFlash2Weights = .{
                    .allocator = allocator,
                    .config = df2_cfg,
                    .quantized_q4 = false,
                    .fc = .{ .bf16 = try df2_arena.allocTensor(&.{ 2048, 10240 }, .bfloat16) },
                    .hidden_norm = df2_ln,
                    .norm = df2_ln,
                    .layers = &df2_layers_bf16,
                    .selector = df2_selector,
                };

                const df2_lm_q2: ?model_weights.LmHeadQ2 = if (weights.lm_head == .hint8) .{
                    .wq_q2 = try df2_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 512 }, .uint8),
                    .ws_q2 = try df2_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 32 }, .float16),
                    .wb_q2 = try df2_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 32 }, .float16),
                    .suppress_mask = try df2_arena.allocTensor(&.{1}, .uint8),
                    .vocab = cfg.vocab_size,
                    .k_dim = 2048,
                } else null;

                for ([_]*const drafter_dflash2.DFlash2Weights{ &df2_w_q4, &df2_w_bf16 }) |dw| {
                    var df2_slot: drafter_dflash2.DFlash2SlotState = .{
                        .k_rings = &df2_k_rings,
                        .v_rings = &df2_v_rings,
                        .prefill_taps = &df2_taps,
                        .ring_cap = df2_ring_cap,
                        .sliding_window = df2_cfg.sliding_window,
                    };
                    // 1. Capture `encodeAppendContext` across decode-commit & prefill widths + wrap-around.
                    for ([_]struct { n: u32, start_ctx: u32 }{
                        .{ .n = 1, .start_ctx = 0 },
                        .{ .n = 2, .start_ctx = 1 },
                        .{ .n = 4, .start_ctx = 3 },
                        .{ .n = 8, .start_ctx = 7 },
                        .{ .n = 64, .start_ctx = 15 },
                        .{ .n = 512, .start_ctx = 100 },
                        .{ .n = 2048, .start_ctx = 0 },
                        .{ .n = 8, .start_ctx = 2044 }, // forces ring wrap (`first_len=4, wrap_len=4`)
                    }) |ac| {
                        df2_slot.head = 0;
                        df2_slot.ctx_len = ac.start_ctx;
                        df2_slot.base_pos = 0;
                        try sc_arena.reset();
                        var df2_sc = drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
                        var df2_cb = try ctx.beginCommandBuffer(false);
                        errdefer df2_cb.release();
                        var df2_enc = try df2_cb.beginComputeConcurrent();
                        _ = drafter_dflash2.encodeAppendContext(
                            ctx.dev,
                            fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                            &df2_enc,
                            &df2_sc,
                            df2_pos2,
                            dw,
                            &df2_slot,
                            &df2_taps,
                            ac.n,
                        ) catch |err| {
                            std.debug.print("served_capture: DFlash2 encodeAppendContext (q4={} n={d} start_ctx={d}) failed: {s}\n", .{ dw.quantized_q4, ac.n, ac.start_ctx, @errorName(err) });
                            return err;
                        };
                        df2_enc.end();
                        _ = try df2_cb.commitAndWait();
                    }

                    // 2. Capture `encodeDraftBlock` for `q_len = 2..8` (`splits=1` & `splits>=2`, Q2 on & off).
                    const saved_q2 = weights.lm_head_q2;
                    defer weights.lm_head_q2 = saved_q2;
                    for ([_]struct { q_len: u32, ctx_len: u32, use_q2: bool }{
                        .{ .q_len = 2, .ctx_len = 16, .use_q2 = true },
                        .{ .q_len = 3, .ctx_len = 16, .use_q2 = true },
                        .{ .q_len = 4, .ctx_len = 16, .use_q2 = true },
                        .{ .q_len = 5, .ctx_len = 16, .use_q2 = true },
                        .{ .q_len = 6, .ctx_len = 16, .use_q2 = true },
                        .{ .q_len = 7, .ctx_len = 16, .use_q2 = true },
                        .{ .q_len = 8, .ctx_len = 16, .use_q2 = true },
                        .{ .q_len = 8, .ctx_len = 2048, .use_q2 = true },
                        .{ .q_len = 8, .ctx_len = 16, .use_q2 = false },
                    }) |dc| {
                        weights.lm_head_q2 = if (dc.use_q2) df2_lm_q2 else null;
                        df2_slot.head = 0;
                        df2_slot.ctx_len = dc.ctx_len;
                        df2_slot.base_pos = 0;
                        const attn_plan = try drafter_dflash2.planDraftAttn(&df2_slot, dc.ctx_len, dc.q_len, df2_cfg.sliding_window);
                        try sc_arena.reset();
                        var df2_sc = drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
                        var df2_cb = try ctx.beginCommandBuffer(false);
                        errdefer df2_cb.release();
                        var df2_enc = try df2_cb.beginComputeConcurrent();
                        drafter_dflash2.encodeDraftBlock(
                            ctx.dev,
                            fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                            &df2_enc,
                            &df2_sc,
                            df2_qpos,
                            df2_meta5,
                            attn_plan,
                            &weights,
                            dw,
                            cfg,
                            &df2_slot,
                            df2_ids8,
                            dc.q_len,
                            df2_nf,
                        ) catch |err| {
                            std.debug.print("served_capture: DFlash2 encodeDraftBlock (q4={} q_len={d} ctx={d} q2={}) failed: {s}\n", .{ dw.quantized_q4, dc.q_len, dc.ctx_len, dc.use_q2, @errorName(err) });
                            return err;
                        };
                        df2_enc.end();
                        _ = try df2_cb.commitAndWait();
                    }

                    // 3. Capture `encodeDraftSelector` across `q_len in {2, 3, 4, 8}` (`splits=1` and
                    // `splits>=2`) so `edges_probs_bundle`, `encodeQ2LmHeadTopK(k=16)` (`q2_gemv_lse1`,
                    // `q2_nax_smallm_lse1`, `q2_rerank_blk_lse_bundle`), and `hidden_projection`
                    // (`[256, 2048]` BF16 GEMM) are ALL captured into `qwen4_served.metallib`.
                    weights.lm_head_q2 = df2_lm_q2;
                    for ([_]struct { q_len: u32, ctx_len: u32 }{
                        .{ .q_len = 2, .ctx_len = 16 },
                        .{ .q_len = 3, .ctx_len = 16 },
                        .{ .q_len = 4, .ctx_len = 16 },
                        .{ .q_len = 8, .ctx_len = 16 },
                        .{ .q_len = 8, .ctx_len = 2048 },
                    }) |sc_case| {
                        df2_slot.head = 0;
                        df2_slot.ctx_len = sc_case.ctx_len;
                        df2_slot.base_pos = 0;
                        const attn_plan = try drafter_dflash2.planDraftAttn(&df2_slot, sc_case.ctx_len, sc_case.q_len, df2_cfg.sliding_window);
                        const r_i32: i32 = @intCast(sc_case.q_len - 1);
                        const k_sel_i32: i32 = @intCast(df2_cfg.selector_top_k);
                        try sc_arena.reset();
                        const df2_out_cands = try sc_arena.allocTensor(&.{ r_i32, k_sel_i32 }, .int32);
                        const df2_out_probs = try sc_arena.allocTensor(&.{ r_i32, k_sel_i32, k_sel_i32 }, .float32);
                        var df2_sc = drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
                        var df2_cb = try ctx.beginCommandBuffer(false);
                        errdefer df2_cb.release();
                        var df2_enc = try df2_cb.beginComputeConcurrent();
                        drafter_dflash2.encodeDraftSelector(
                            ctx.dev,
                            fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                            &df2_enc,
                            &df2_sc,
                            df2_qpos,
                            df2_meta5,
                            attn_plan,
                            &weights,
                            dw,
                            cfg,
                            &df2_slot,
                            df2_ids8,
                            sc_case.q_len,
                            df2_out_cands,
                            df2_out_probs,
                            df2_nf,
                        ) catch |err| {
                            std.debug.print("served_capture: DFlash2 encodeDraftSelector (q4={} q_len={d} ctx={d}) failed: {s}\n", .{ dw.quantized_q4, sc_case.q_len, sc_case.ctx_len, @errorName(err) });
                            return err;
                        };
                        df2_enc.end();
                        _ = try df2_cb.commitAndWait();
                    }
                }

                // 4. Explicitly capture `qs.ops.q4G64Gemm(..., .mlx)` across `M in {1, 2, 3, 4, 7, 8, 16, 32, 48, 64, 96, 128}`
                //    over all DFlash2 Q4-G64 shapes plus packed-ragged `Dflash2DynConvRmsNorm` (`#495`)
                //    so 16/32-request 32..128-row batch drafts hit 100% AOT (`rt_jit == 0`).
                {
                    const q4_weights = [_]model_weights.LinearTensor{
                        df2_q4_layer.kv_proj,
                        df2_q4_layer.qkv_proj,
                        df2_q4_layer.o_proj,
                        df2_q4_layer.gate_up_proj,
                        df2_q4_layer.mlp_down,
                        df2_w_q4.fc,
                    };
                    for ([_]i32{ 1, 2, 3, 4, 7, 8, 16, 32, 48, 64, 96, 128 }) |m_cap| {
                        if (m_cap > @as(i32, @intCast(@max(max_group_rows, spec_decode.MAX_VERIFY_TOKENS)))) continue;
                        try sc_arena.reset();
                        var df2_q4_cb = try ctx.beginCommandBuffer(false);
                        errdefer df2_q4_cb.release();
                        var df2_q4_enc = try df2_q4_cb.beginComputeConcurrent();
                        for (q4_weights) |w_q4| {
                            const n_i: i32 = w_q4.q4_g64.w_q.shape[0];
                            const k_i: i32 = w_q4.q4_g64.w_q.shape[1] * 8;
                            const x_t = try sc_arena.allocTensor(&.{ m_cap, k_i }, .bfloat16);
                            const y_t = try sc_arena.allocTensor(&.{ m_cap, n_i }, .bfloat16);
                            var ac_q4: linear_dispatch.ActCache = .{};
                            try linear_dispatch.encodeLinear(ctx.dev, fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &df2_q4_enc, x_t, w_q4, y_t, &ac_q4, .{});
                        }
                        df2_q4_enc.end();
                        _ = try df2_q4_cb.commitAndWait();
                    }
                    try sc_arena.reset();
                    const rag_x = try sc_arena.allocTensor(&.{ 5, 2048 }, .bfloat16);
                    const rag_res = try sc_arena.allocTensor(&.{ 5, 2048 }, .bfloat16);
                    const rag_dyn = try sc_arena.allocTensor(&.{ 5, 512 }, .bfloat16);
                    const rag_rt = try sc_arena.allocTensor(&.{ 2, 4 }, .uint32);
                    const rag_ro = try sc_arena.allocTensor(&.{ 5, 2048 }, .bfloat16);
                    const rag_no = try sc_arena.allocTensor(&.{ 5, 2048 }, .bfloat16);
                    const rag_reqs = [_]qwen4_model.dispatch.Dflash2DynConvRmsNormRaggedReq{
                        .{ .place = 0, .row0 = 0, .rows = 2, .pos = 0 },
                        .{ .place = 1, .row0 = 2, .rows = 3, .pos = 0 },
                    };
                    var rag_cb = try ctx.beginCommandBuffer(false);
                    errdefer rag_cb.release();
                    var rag_enc = try rag_cb.beginComputeConcurrent();
                    _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNormRagged(ctx.dev, &ctx.pipelines, &rag_enc, .{
                        .x_in = rag_x,
                        .base_w = df2_conv_base,
                        .dyn_flat = rag_dyn,
                        .res = rag_res,
                        .req_table = rag_rt,
                        .norm_w = df2_ln,
                        .res_out = rag_ro,
                        .norm_out = rag_no,
                    }, .{
                        .requests = &rag_reqs,
                        .total_rows = 5,
                        .h_dim = 2048,
                        .ks_dim = 2,
                        .gs_dim = 16,
                        .eps = cfg.rms_norm_eps,
                    });
                    rag_enc.end();
                    _ = try rag_cb.commitAndWait();
                }
            }

            weights.mtp = null;
        }
    }

    // 4b. Capture & warm ALL 10 unified MoE bundles (`decode_s1`, `decode_s1_router`, `decode_s2`,
    //     `mid_fwht256`) with valid `[[function_constant]]` values so both build-time AOT capture
    //     and live `warmServedPipelines` / `prewarmMoeUnifiedPack` hit 100% AOT (`rt_jit == 0`, `missCount == 0`).
    {
        const moe_cap_spec: turbonax_nax_int8.MoeUnifiedPrewarmSpec = .{
            .k_dim = 2048,
            .h_dim = 2048,
            .inter = 512,
            .ns = 512,
            .e_dim = 256,
            .max_m = 1,
        };
        if (filter_route == null or filter_route.? == .hint8) {
            _ = try turbonax_nax_int8.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, .hint8, moe_cap_spec);
            for ([_]turbonax_nax_int8.HintPromptFormat{ .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
                const u_pack: turbonax_nax_int8.MoeUnifiedPack = switch (fmt) {
                    .hint4l => .hint4l,
                    .hint2v2_g8m5 => .hint2v2_g8m5,
                    .hint3v2_s16d16 => .hint3v2_s16d16,
                    .hint4v2_s16d16 => .hint4v2_s16d16,
                    .hint5v2_s16d16 => .hint5v2_s16d16,
                    .hint6v2_s16d16 => .hint6v2_s16d16,
                };
                if (fmt.facts().served_expert_decode) {
                    _ = try turbonax_nax_int8.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, u_pack, moe_cap_spec);
                }
                if (fmt.facts().served_expert_prompt) {
                    try turbonax_nax_int8.prewarmHintPrompt(ctx.dev, &ctx.pipelines, fmt);
                }
                if (fmt.facts().served_trunk_decode) {
                    try turbonax_nax_int8.prewarmHintTrunkUnpack(ctx.dev, &ctx.pipelines, fmt);
                }
            }
            // Capture served packed-trunk Unified MoE `(experts, shared)` pairs (`(H4, H6)`, `(H3, H5)`, `(H2, H4)`).
            for ([_]struct { pack: turbonax_nax_int8.MoeUnifiedPack, ef: turbonax_nax_int8.HintPromptFormat, sh: turbonax_nax_int8.HintPromptFormat }{
                .{ .pack = .hint4v2_s16d16, .ef = .hint4v2_s16d16, .sh = .hint6v2_s16d16 },
                .{ .pack = .hint3v2_s16d16, .ef = .hint3v2_s16d16, .sh = .hint5v2_s16d16 },
                .{ .pack = .hint2v2_g8m5, .ef = .hint2v2_g8m5, .sh = .hint4v2_s16d16 },
            }) |pair| {
                if (pair.ef.facts().served_expert_decode and pair.sh.facts().served_trunk_decode) {
                    var sh_spec = moe_cap_spec;
                    sh_spec.shared_format = pair.sh;
                    _ = try turbonax_nax_int8.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, pair.pack, sh_spec);
                }
            }
            // Capture opt-in `>= 24`-row HINT4v2 RegDirect group MoE kernels (`MLX_SERVE_QWEN4_GROUP_EXPERTS=1`,
            // both 1-pass `<= 64r` and 2-pass `65..128r` route sort) so wide server cells hit 100% AOT (`rt_jit == 0`).
            try turbonax_nax_int8.prewarmRegdirectHint4v2(ctx.dev, &ctx.pipelines);
            _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_nax_int8.prefill_route_sort.ROUTE_PAR_FAST_INV_BUNDLE);
            if (max_group_rows > 64) {
                _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_nax_int8.prefill_route_sort.ROUTE_PAR_PASS1_BUNDLE);
                _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_nax_int8.prefill_route_sort.ROUTE_PAR_PASS2_INV_BUNDLE);
            }
            _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_nax_int8.moe_dense_stage1.DENSE_STAGE1_BUNDLE);
        }
        if (filter_route == null or filter_route.? == .oq4e) {
            _ = try turbonax_nax_int8.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, .oq4e, moe_cap_spec);
        }
    }

    // 4c. Capture all served `turbonax_nax_int8` GEMV bundles (HINT8 + HINT4/5/6v2 packed trunk),
    //     packed-trunk Q2 LM-head bundles, and packed-trunk Unified HC bundles (`M=1..8`) so
    //     load-time prewarm hits 100% AOT (`rt_jit == 0`).
    if (filter_route == null or filter_route.? == .hint8) {
        for (turbonax_nax_int8.dispatch.allServedBundles()) |bundle| {
            _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
        }
        // The gate inputs beside the GDN matrix of one row are a bundle of `turbonax_gdn`.
        try turbonax_gdn.prewarmGdnInInlineRotM1Fc(ctx.dev, &ctx.pipelines, turbonax_gdn.gdn_unified.SUPPORTED_QKV_STRIDE, turbonax_gdn.graphs.SUPPORTED_ROT_K);
        for (turbonax_nax_int8.allServedHintGemvBundles()) |bundle| {
            _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
        }
        for (turbonax_nax_int8.allServedHintV2Q2Bundles()) |bundle| {
            _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
        }
        for ([_]turbonax_hc.HcQuant{ .hint4v2, .hint5v2, .hint6v2 }) |hq| {
            for ([_]bool{ false, true }) |with_inj| {
                for ([_]bool{ false, true }) |with_write| {
                    _ = try turbonax_hc.prewarmHcL1UnifiedFc(ctx.dev, &ctx.pipelines, hq, with_write, with_inj, 1);
                }
                _ = try turbonax_hc.prewarmHcL2UnifiedFc(ctx.dev, &ctx.pipelines, hq, with_inj, 1);
            }
        }
        // Capture native `HcL2Unified16Core` bundles only for formats whose single-owner `l2MaxKernelRows` serves > 8 rows.
        for ([_]turbonax_hc.HcQuant{ .hint8, .hint4v2, .hint5v2, .hint6v2 }) |hq| {
            if (turbonax_hc.hc_unified.l2MaxKernelRows(hq) > turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS) {
                for ([_]bool{ false, true }) |with_inj| {
                    _ = try turbonax_hc.prewarmHcL2UnifiedFc(ctx.dev, &ctx.pipelines, hq, with_inj, turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS + 1);
                }
            }
        }
    }

    // 5. Capture & warm EVERY served `turbonax_nax_bf16` bundle (Q8-G64, Q8-G128, Q6-G64, Q4-G32
    //    affine matmul + KGDAG embed_gather + splitk_accum) AND all 18 affine Q8-G64 2-launch HC
    //    bundles so `routes/oq4e` runs with `rt_jit == 0` across every decode/verify width M=1..16.
    if (filter_route == null or filter_route.? == .oq4e) {
        for (turbonax_nax_bf16.allServedBundles()) |bundle| {
            _ = ctx.pipelines.getOrCompileBundle(ctx.dev, bundle) catch |err| {
                std.debug.print("served_capture: turbonax_nax_bf16 bundle {s} failed: {s}\n", .{ bundle.fn_name_z, @errorName(err) });
                return err;
            };
        }
        for (turbonax_gdn.oq4e_decode_step.allServedBundles()) |bundle| {
            _ = ctx.pipelines.getOrCompileBundle(ctx.dev, bundle) catch |err| {
                std.debug.print("served_capture: turbonax_gdn oq4e bundle {s} failed: {s}\n", .{ bundle.fn_name_z, @errorName(err) });
                return err;
            };
        }
        // Capture all 4 opt-in F32-gate WY-Prep bundles (`{bf16,f32_alog} x {no_init,init}`) so
        // oQ4e prefill (`M >= 64`) hits `rt_jit == 0` under both F32 and BF16 `a_log`.
        {
            var wy_arena = try ctx.createArena(64 * 1024 * 1024);
            defer wy_arena.deinit();
            const wy_qkv = try wy_arena.allocTensor(&.{ 1, 64, 12288 }, .bfloat16);
            const wy_cs = try wy_arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
            const wy_cw = try wy_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
            const wy_ab = try wy_arena.allocTensor(&.{ 1, 64, 64 }, .bfloat16);
            const wy_alog_f32 = try wy_arena.allocTensor(&.{32}, .float32);
            const wy_alog_bf16 = try wy_arena.allocTensor(&.{32}, .bfloat16);
            const wy_dt = try wy_arena.allocTensor(&.{32}, .bfloat16);
            const wy_qs = try wy_arena.allocTensor(&.{1}, .bfloat16);
            const wy_ks = try wy_arena.allocTensor(&.{1}, .bfloat16);
            const wy_w = try wy_arena.allocTensor(&.{ 1, 32, 1, 64, 128 }, .bfloat16);
            const wy_u = try wy_arena.allocTensor(&.{ 1, 32, 1, 64, 128 }, .bfloat16);
            const wy_a = try wy_arena.allocTensor(&.{ 1, 32, 1, 64, 64 }, .bfloat16);
            const wy_gc = try wy_arena.allocTensor(&.{ 1, 32, 1, 64 }, .float32);
            const wy_qo = try wy_arena.allocTensor(&.{ 1, 64, 16, 128 }, .bfloat16);
            const wy_ko = try wy_arena.allocTensor(&.{ 1, 64, 16, 128 }, .bfloat16);
            const wy_co = try wy_arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
            var wy_cb = try ctx.beginCommandBuffer(false);
            defer wy_cb.release();
            var wy_enc = try wy_cb.beginComputeConcurrent();
            for ([_]qs.Tensor{ wy_alog_bf16, wy_alog_f32 }) |al| {
                for ([_]?qs.Tensor{ null, wy_cs }) |cs_opt| {
                    _ = try turbonax_gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &wy_enc, .{
                        .qkv = wy_qkv,
                        .conv_state = cs_opt,
                        .conv_w = wy_cw,
                        .a_in = wy_ab,
                        .b_in = wy_ab,
                        .a_log = al,
                        .dt_bias = wy_dt,
                        .q_scale = wy_qs,
                        .k_scale = wy_ks,
                        .w = wy_w,
                        .u = wy_u,
                        .a = wy_a,
                        .g_cum = wy_gc,
                        .q_out = wy_qo,
                        .k_out = wy_ko,
                        .conv_out = wy_co,
                        .gate_f32 = true,
                    });
                }
            }
            wy_enc.end();
        }
        for (turbonax_qsa.oq4e_attn_decode.allServedBundles()) |bundle| {
            _ = ctx.pipelines.getOrCompileBundle(ctx.dev, bundle) catch |err| {
                std.debug.print("served_capture: turbonax_qsa oq4e bundle {s} failed: {s}\n", .{ bundle.fn_name_z, @errorName(err) });
                return err;
            };
        }
        // Capture unified oQ4e Dense SDPA Plan 2 (`>= 1024` keys), standalone BF16 gate epilogue,
        // and the HC Q8-G64 kernels of every row count that the engine loads, so `rt_jit == 0`.
        _ = try turbonax_qsa.prewarmDenseSdpaUnifiedChains(ctx.dev, &ctx.pipelines, .plan2, false, false);
        _ = try turbonax_qsa.prewarmDenseSdpaUnifiedCombine(ctx.dev, &ctx.pipelines, .plan2, .bf16, turbonax_qsa.qsa_unified.OUT_DIM, .pre_sigmoid_bf16);
        _ = try turbonax_qsa.prewarmAttnGateEpilogue(ctx.dev, &ctx.pipelines, .bf16, turbonax_qsa.qsa_unified.OUT_DIM, .pre_sigmoid_bf16, 1);
        _ = try turbonax_qsa.prewarmAttnGateEpilogue(ctx.dev, &ctx.pipelines, .bf16, turbonax_qsa.qsa_unified.OUT_DIM, .pre_sigmoid_bf16, 8);
        for (1..turbonax_hc.hc_unified.MAX_KERNEL_M_ROWS + 1) |m| {
            for ([_]bool{ false, true }) |with_inj| {
                for ([_]bool{ false, true }) |with_write| {
                    _ = try turbonax_hc.prewarmHcL1UnifiedFc(ctx.dev, &ctx.pipelines, .q8g64, with_write, with_inj, @intCast(m));
                }
                _ = try turbonax_hc.prewarmHcL2UnifiedFc(ctx.dev, &ctx.pipelines, .q8g64, with_inj, @intCast(m));
            }
        }
        // Pre-warm sparse QSA verify + MTP sparse draft bundles for `routes/oq4e` (`rt_jit == 0` past 2K).
        for ([_]qs.KernelBundle{
            turbonax_qsa.verify_score_decode.SCORE_DECODE_BUNDLE,
            turbonax_qsa.verify_score_decode.SCORE_DECODE_EXTRA_BUNDLE,
            turbonax_qsa.decode.DECODE_PARTS_BATCHED_BUNDLE,
            turbonax_qsa.decode.DECODE_PARTS_TREE_BUNDLE,
        }) |bundle| {
            _ = ctx.pipelines.getOrCompileBundle(ctx.dev, bundle) catch |err| {
                std.debug.print("served_capture: turbonax_qsa sparse verify bundle {s} failed: {s}\n", .{ bundle.fn_name_z, @errorName(err) });
                return err;
            };
        }
        {
            var rf_arena = try ctx.createArena(64 * 1024);
            defer rf_arena.deinit();
            const rf_out = try rf_arena.allocTensor(&.{32}, .float32);
            var rf_cb = try ctx.beginCommandBuffer(false);
            defer rf_cb.release();
            var rf_enc = try rf_cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeRopeInvFreqF32(ctx.dev, &ctx.pipelines, &rf_enc, .{
                .out_f32 = rf_out,
                .theta = 10_000_000.0,
            });
            rf_enc.end();
        }
        // Capture oQ4e MTP P0 kernels (#144): load-time affine Q6-G64 -> Q2-G64 quantizer,
        // Q2 Pass-1 (lse0 GEMV M=1..3 + NAX SmallM M=4..8) + exact Q6-G64 Top-32 rescore,
        // and decoupled-position `turbonax_qsa.encodeOq4ePrepQk` (#252) so `rt_jit == 0`.
        {
            var oq2_arena = try ctx.createArena(16 * 1024 * 1024);
            defer oq2_arena.deinit();
            const q2_vocab: u32 = 1024;
            const q2_k: u32 = 2048;
            const lm_q6 = try allocAffineQ6G64Linear(&oq2_arena, @intCast(q2_vocab), @intCast(q2_k));
            const oq2_wq2 = try oq2_arena.allocTensor(&.{ @intCast(q2_vocab), @intCast(q2_k / 4) }, .uint8);
            const oq2_ws2 = try oq2_arena.allocTensor(&.{ @intCast(q2_vocab), @intCast(q2_k / 64) }, .float16);
            const oq2_wb2 = try oq2_arena.allocTensor(&.{ @intCast(q2_vocab), @intCast(q2_k / 64) }, .float16);
            const oq2_mask = try oq2_arena.allocTensor(&.{@intCast(q2_vocab)}, .uint8);
            const oq2_x_bf16 = try oq2_arena.allocTensor(&.{ 24, @intCast(q2_k) }, .bfloat16);
            const oq2_y_bf16 = try oq2_arena.allocTensor(&.{ 8, @intCast(q2_vocab) }, .bfloat16);
            const oq2_x_f16 = try oq2_arena.allocTensor(&.{ 24, @intCast(q2_k) }, .float16);
            const max_tgs: i32 = @intCast(turbonax_nax_int8.q2_lm_head.numTgsForNaxSmallM(q2_vocab));
            const oq2_ov = try oq2_arena.allocTensor(&.{ 24, max_tgs, 4 }, .float32);
            const oq2_oi = try oq2_arena.allocTensor(&.{ 24, max_tgs, 4 }, .int32);
            const oq2_ids = try oq2_arena.allocTensor(&.{24}, .int32);
            const oq2_nf = try oq2_arena.allocTensor(&.{1}, .uint32);
            const oq2_pv = try oq2_arena.allocTensor(&.{ 24, 64 }, .float32);
            const oq2_pi = try oq2_arena.allocTensor(&.{ 24, 64 }, .int32);
            const lm_q2: model_weights.LmHeadQ2 = .{
                .wq_q2 = oq2_wq2,
                .ws_q2 = oq2_ws2,
                .wb_q2 = oq2_wb2,
                .suppress_mask = oq2_mask,
                .vocab = q2_vocab,
                .k_dim = q2_k,
            };

            const mp_qp = try oq2_arena.allocTensor(&.{ 1, 8192 }, .bfloat16);
            const mp_kp = try oq2_arena.allocTensor(&.{ 1, 512 }, .bfloat16);
            const mp_vp = try oq2_arena.allocTensor(&.{ 1, 512 }, .bfloat16);
            const mp_qs = try oq2_arena.allocTensor(&.{256}, .float32);
            const mp_ks = try oq2_arena.allocTensor(&.{256}, .float32);
            const mp_inv = try oq2_arena.allocTensor(&.{32}, .float32);
            const mp_qrot = try oq2_arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
            const mp_kc = try oq2_arena.allocTensor(&.{ 1, 2, 16, 256 }, .bfloat16);
            const mp_vc = try oq2_arena.allocTensor(&.{ 1, 2, 16, 256 }, .bfloat16);
            const mp_dk = try oq2_arena.allocTensor(&.{ 1, 2, 7, 256 }, .bfloat16);
            const mp_dv = try oq2_arena.allocTensor(&.{ 1, 2, 7, 256 }, .bfloat16);
            const mp_gs = try oq2_arena.allocTensor(&.{ 1, 4096 }, .bfloat16);

            var oq2_cb = try ctx.beginCommandBuffer(false);
            defer oq2_cb.release();
            var oq2_enc = try oq2_cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeQ6G64ToQ2G64(ctx.dev, &ctx.pipelines, &oq2_enc, .{
                .w_q = lm_q6.affine.w_q,
                .scales = lm_q6.affine.scales,
                .biases = lm_q6.affine.biases,
                .wq_q2 = oq2_wq2,
                .ws_q2 = oq2_ws2,
                .wb_q2 = oq2_wb2,
            });
            oq2_enc.memoryBarrierBuffers();
            for ([_]i32{ 1, 2, 3, 4, 8, 24 }) |cm| {
                var xv = try qs.Tensor.initContiguous(oq2_x_bf16.mtlBuf(), oq2_x_bf16.byteOffset(), oq2_x_bf16.hostPtr(), &.{ cm, @intCast(q2_k) }, .bfloat16);
                xv.owner = oq2_x_bf16.owner;
                if (cm <= 8) {
                    var yv_bf16 = try qs.Tensor.initContiguous(oq2_y_bf16.mtlBuf(), oq2_y_bf16.byteOffset(), oq2_y_bf16.hostPtr(), &.{ cm, @intCast(q2_vocab) }, .bfloat16);
                    yv_bf16.owner = oq2_y_bf16.owner;
                    // Capture oQ4e `.bfloat16` `encodeQ6G64` LM-head kernels (`r1/r2/r3/r4_rps4_bf16`) so `.bf16_only` hits `rt_jit == 0`.
                    try forward_dataflow.encodeOq4eLmHeadDecode(ctx.dev, &ctx.pipelines, &oq2_enc, xv, lm_q6, yv_bf16);
                    oq2_enc.memoryBarrierBuffers();
                }
                var xf = try qs.Tensor.initContiguous(oq2_x_f16.mtlBuf(), oq2_x_f16.byteOffset(), oq2_x_f16.hostPtr(), &.{ cm, @intCast(q2_k) }, .float16);
                xf.owner = oq2_x_f16.owner;
                var idv = try qs.Tensor.initContiguous(oq2_ids.mtlBuf(), oq2_ids.byteOffset(), oq2_ids.hostPtr(), &.{cm}, .int32);
                idv.owner = oq2_ids.owner;
                try forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
                    ctx.dev,
                    fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &oq2_enc,
                    xv,
                    lm_q6.affine,
                    lm_q2,
                    idv,
                    oq2_nf,
                    .{
                        .x_rot_f16 = xf,
                        .out_v = oq2_ov,
                        .out_i = oq2_oi,
                        .part_val = oq2_pv,
                        .part_idx = oq2_pi,
                    },
                );
                oq2_enc.memoryBarrierBuffers();
            }
            _ = try turbonax_qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &oq2_enc, .{
                .q_proj = mp_qp,
                .k_proj = mp_kp,
                .v_proj = mp_vp,
                .q_scale = mp_qs,
                .k_scale = mp_ks,
                .inv_freq = mp_inv,
                .queries = mp_qrot,
                .kv_k_cache = mp_kc,
                .kv_v_cache = mp_vc,
                .gate_sig = mp_gs,
                .kv_pos = 1,
                .kv_write_pos = 0,
                .eps = 1e-6,
            });
            // Also capture the 3 lazy MTP pre-draft kernels (`mtp_oq4e_prep_qk_dyn`,
            // `mtp_lazy_verdict`, `qsa_q_norm_rope_dev`) so `rt_jit == 0`.
            const mp_pos_dev = try oq2_arena.allocTensor(&.{1}, .int32);
            const mp_lv_va = try oq2_arena.allocTensor(&.{5}, .int32);
            const mp_lv_di = try oq2_arena.allocTensor(&.{5}, .int32);
            const mp_lv_nf = try oq2_arena.allocTensor(&.{1}, .uint32);
            const mp_lv_eos = try oq2_arena.allocTensor(&.{1}, .uint32);
            const mp_lv_out_ids = try oq2_arena.allocTensor(&.{5}, .int32);
            const mp_lv_ctrl = try oq2_arena.allocTensor(&.{136}, .int32);
            const mp_lv_ancb = try oq2_arena.allocTensor(&.{4}, .uint32);
            const mp_lv_gids = try oq2_arena.allocTensor(&.{4 * 64}, .int32);
            const mp_lv_vflags = try oq2_arena.allocTensor(&.{4 * 64}, .int32);
            const mp_qsa_qin = try oq2_arena.allocTensor(&.{ 4, 128 }, .bfloat16);
            const mp_qsa_nw = try oq2_arena.allocTensor(&.{128}, .bfloat16);
            const mp_qsa_qout = try oq2_arena.allocTensor(&.{ 1, 4, 1, 128 }, .bfloat16);
            _ = try qwen4_model.dispatch.encodeMtpOq4ePrepQkDyn(ctx.dev, &ctx.pipelines, &oq2_enc, .{
                .q_proj = mp_qp,
                .k_proj = mp_kp,
                .v_proj = mp_vp,
                .q_scale = mp_qs,
                .k_scale = mp_ks,
                .inv_freq = mp_inv,
                .pos_dev = mp_pos_dev,
                .queries = mp_qrot,
                .kv_k_cache = mp_kc,
                .kv_v_cache = mp_vc,
                .gate_sig = mp_gs,
                .rope_pos_delta = 0,
                .kv_write_pos = 0,
                .eps = 1e-6,
            });
            _ = try qwen4_model.dispatch.encodeMtpLazyVerdict(ctx.dev, &ctx.pipelines, &oq2_enc, .{
                .verify_argmax = mp_lv_va,
                .draft_ids_in = mp_lv_di,
                .verify_nonfinite = mp_lv_nf,
                .eos_ids = mp_lv_eos,
                .out_next_draft_ids = mp_lv_out_ids,
                .out_ctrl = mp_lv_ctrl,
                .out_ancb = mp_lv_ancb,
                .out_gids = mp_lv_gids,
                .out_vflags = mp_lv_vflags,
                .active_len = 5,
                .d_next = 4,
                .p0 = 2052,
                .pos_base = 1,
                .n_htail = 0,
                .n_extra_max = 2,
                .n_eos = 1,
                .vocab_size = 248320,
            });
            _ = try qwen4_model.dispatch.encodeQsaQNormRopeDev(ctx.dev, &ctx.pipelines, &oq2_enc, .{
                .q_in = mp_qsa_qin,
                .norm_w = mp_qsa_nw,
                .pos_dev = mp_pos_dev,
                .q_out = mp_qsa_qout,
                .n_heads = 4,
                .pos_delta = 0,
                .rope_dims = 64,
                .eps = 1e-6,
                .rope_theta = 10_000_000.0,
            });
            oq2_enc.memoryBarrierBuffers();
            var k_row = try mp_kc.advanceBytes(0);
            k_row.shape[2] = 1;
            var v_row = try mp_vc.advanceBytes(0);
            v_row.shape[2] = 1;
            try qs_ops.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &oq2_enc, k_row, v_row, mp_dk, mp_dv, 0);
            oq2_enc.end();
            _ = try oq2_cb.commitAndWait();
        }
        var hc_arena = try ctx.createArena(16 * 1024 * 1024);
        defer hc_arena.deinit();
        const hc_h = try hc_arena.allocTensor(&.{ 1, 4, 2048 }, .bfloat16);
        const hc_hn = try hc_arena.allocTensor(&.{ 1, 4, 2048 }, .bfloat16);
        const hc_xn = try hc_arena.allocTensor(&.{ 1, 4, 2048 }, .bfloat16);
        const hc_nw = try hc_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        const hc_po = try hc_arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
        const hc_pi = try hc_arena.allocTensor(&.{ 1, 4 }, .bfloat16);
        const hc_mix = try hc_arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
        const hc_ij = try hc_arena.allocTensor(&.{ 1, 4 }, .bfloat16);
        const hc_up = try allocAffineQ8G64Linear(&hc_arena, 8192, 256);
        const hc_inj = try allocAffineQ8G64Linear(&hc_arena, 4, 8192);
        var hc_cb = try ctx.beginCommandBuffer(false);
        defer hc_cb.release();
        var hc_enc = try hc_cb.beginComputeConcurrent();
        const hc_sigtab = try hc_arena.allocTensor(&.{65536}, .bfloat16);
        const hc_act = try hc_arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        for ([_]bool{ false, true }) |with_wr| {
            for ([_]bool{ false, true }) |with_ij| {
                _ = try turbonax_hc.encodeHcAffineQ8G64PrefillNorm(ctx.dev, &ctx.pipelines, &hc_enc, .{
                    .h_in = hc_h,
                    .norm_w = hc_nw,
                    .inject_w = if (with_ij) hc_inj.affine.w_q else null,
                    .inject_s = if (with_ij) hc_inj.affine.scales else null,
                    .inject_b = if (with_ij) hc_inj.affine.biases else null,
                    .sigtab = if (with_ij) hc_sigtab else null,
                    .prev_out = if (with_wr) hc_po else null,
                    .prev_inj = if (with_wr) hc_pi else null,
                    .xn = hc_xn,
                    .h_next = if (with_wr) hc_hn else null,
                    .inj = if (with_ij) hc_ij else null,
                });
            }
        }
        _ = try turbonax_hc.encodeHcAffineQ8G64PrefillUpMix(ctx.dev, &ctx.pipelines, &hc_enc, .{
            .act = hc_act,
            .up_w = hc_up.affine.w_q,
            .up_s = hc_up.affine.scales,
            .up_b = hc_up.affine.biases,
            .xn = hc_xn,
            .sigtab = hc_sigtab,
            .mixed = hc_mix,
        });
        hc_enc.end();
        _ = try hc_cb.commitAndWait();

        // Capture `.qmm_dq_thin` (turbonax#89: transient Q8 dequant + stock thin NAX BF16 GEMM
        // for `M >= 4096, N <= 32`) on both aligned (`M=4096`) and unaligned (`M=4097`) row counts
        // across all three thin oQ4e shapes (`in_proj_ab` 32x2048, `hc_block_inject` 4x8192,
        // `shared_expert_gate` 1x2048) so `rt_jit == 0` on 4K and 17.7K prompts.
        var thin_arena = try ctx.createArena(96 * 1024 * 1024);
        defer thin_arena.deinit();
        const thin_shapes = [_]struct { n: i32, k: i32 }{
            .{ .n = 32, .k = 2048 },
            .{ .n = 4, .k = 8192 },
            .{ .n = 1, .k = 2048 },
        };
        for (thin_shapes) |sh| {
            for ([_]i32{ 4096, 4097 }) |m_thin| {
                try thin_arena.reset();
                const thin_scratch = try thin_arena.allocTensor(&.{256 * 1024}, .float32);
                const w_af = try allocAffineQ8G64Linear(&thin_arena, sh.n, sh.k);
                const x_t = try thin_arena.allocTensor(&.{ m_thin, sh.k }, .bfloat16);
                const y_t = try thin_arena.allocTensor(&.{ m_thin, sh.n }, .bfloat16);
                var thin_cb = try ctx.beginCommandBuffer(false);
                defer thin_cb.release();
                var thin_enc = try thin_cb.beginComputeConcurrent();
                _ = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(
                    &ctx.dev,
                    &ctx.pipelines,
                    &thin_enc,
                    .{ .bits = 8, .group_size = 64 },
                    x_t,
                    w_af.affine.w_q,
                    w_af.affine.scales,
                    w_af.affine.biases,
                    y_t,
                    thin_scratch,
                );
                thin_enc.end();
                _ = try thin_cb.commitAndWait();
            }
        }
    }
}

/// Pure-CPU build-time capture: drives `forward_dataflow` across all served regimes and returns
/// every unique `(source, fn_name, math_mode)` created by the server (caller frees with `freeCaptured`).
pub fn collectServedKernels(allocator: Allocator) !std.ArrayList(CapturedKernel) {
    _ = std.c.pthread_mutex_lock(&g_state_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_state_mu);
    const fb_scope = forward_dataflow.pushScopedFallbackDebugMode(.off);
    defer fb_scope.restore();

    var list: std.ArrayList(CapturedKernel) = .empty;
    errdefer freeCaptured(allocator, &list);

    var state: CaptureState = .{
        .allocator = allocator,
        .captured = &list,
    };
    defer state.allocs.deinit(allocator);
    g_state = &state;
    defer g_state = null;

    var mc = try makeMockContext(allocator, null);
    defer {
        mc.ctx.deinit();
        if (mc.owned_facts) |of| {
            of.ledger.deinit();
            allocator.destroy(of);
        }
    }
    try driveAllServedRegimes(allocator, &mc.ctx, null, step_forms.ServedKeys.forAotCapture(), step_kernels.SpeedBorders.default);
    return list;
}

pub fn freeCaptured(allocator: Allocator, list: *std.ArrayList(CapturedKernel)) void {
    for (list.items) |item| {
        allocator.free(item.source);
        allocator.free(item.fn_name);
    }
    list.deinit(allocator);
}

/// Load-time PSO pre-creation driven directly by `step_forms.ServedKeys` (design §5.2 & §5.7):
/// creates every served pipeline in `real_ctx.pipelines` from the already-registered ONE AOT
/// `.metallib` with zero GPU dispatches and zero runtime `newLibraryWithSource`.
pub fn warmServedPipelines(
    allocator: Allocator,
    real_ctx: *qs.Context,
    active_route: route.ActiveRoute,
    keys: step_forms.ServedKeys,
    borders: step_kernels.SpeedBorders,
) !usize {
    if (comptime builtin.os.tag != .macos) return 0;
    _ = std.c.pthread_mutex_lock(&g_state_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_state_mu);
    const fb_scope = forward_dataflow.pushScopedFallbackDebugMode(.off);
    defer fb_scope.restore();

    var state: CaptureState = .{
        .allocator = allocator,
        .warm_ctx = real_ctx,
    };
    defer state.allocs.deinit(allocator);
    g_state = &state;
    defer g_state = null;

    // Use an isolated synthetic MemoryLedger (`null`) so demand-paged mock capture arenas
    // (~6.5-7 GiB virtual) never debit the process's real `DeviceFacts.ledger` (#35).
    var mc = try makeMockContext(allocator, null);
    defer {
        mc.ctx.deinit();
        if (mc.owned_facts) |of| {
            of.ledger.deinit();
            allocator.destroy(of);
        }
    }
    try driveAllServedRegimes(allocator, &mc.ctx, active_route, keys, borders);
    return state.warm_count;
}

test "served_capture: captures both inline 4-bit (ko32_f2 <=2048, ko64_f1 <=5120) and unpacked INT8 (>5120) Coop Stage-1 & Stage-2 kernels" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var captured = try collectServedKernels(alloc);
    defer freeCaptured(alloc, &captured);
    var saw_s1_inline_ko32 = false;
    var saw_s1_inline_ko64 = false;
    var saw_s1_direct_i8 = false;
    var saw_s2_inline_bm32 = false;
    var saw_s2_inline_bm64 = false;
    var saw_s2_direct_bm32 = false;
    var saw_s2_direct_bm64 = false;
    for (captured.items) |it| {
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16")) saw_s1_inline_ko32 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16")) saw_s1_inline_ko64 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_coop_stage1_direct_b256_bf16")) saw_s1_direct_i8 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32")) saw_s2_inline_bm32 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64")) saw_s2_inline_bm64 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_coop_stage2_det5_rc_b256_bm32")) saw_s2_direct_bm32 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_coop_stage2_det5_rc_b256_bm64")) saw_s2_direct_bm64 = true;
    }
    try std.testing.expect(saw_s1_inline_ko32);
    try std.testing.expect(saw_s1_inline_ko64);
    try std.testing.expect(saw_s1_direct_i8);
    try std.testing.expect(saw_s2_inline_bm32);
    try std.testing.expect(saw_s2_inline_bm64);
    try std.testing.expect(saw_s2_direct_bm32);
    try std.testing.expect(saw_s2_direct_bm64);
}

test "served_capture (#349): the one-row kernels and those of more rows are in the kernel archive" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var captured = try collectServedKernels(alloc);
    defer freeCaptured(alloc, &captured);
    for ([_][]const u8{
        "qs_fus__nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16",
        "qs_fus__gdn_ab_only_parity_2048_32_bf16",
        "qs_fus__gdn_rot_and_ab_parity_2048_32_bf16",
        "qs_fus__nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16",
    }) |name| {
        for (captured.items) |it| {
            if (std.mem.eql(u8, it.fn_name, name)) break;
        } else {
            std.debug.print("not captured: {s}\n", .{name});
            return error.TestUnexpectedResult;
        }
    }
}

test "served_capture: warmServedPipelines does not mutate process-global fallback_debug_mode for concurrent live model (#43)" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;

    const prev_mode = forward_dataflow.fallbackDebugMode();
    defer forward_dataflow.setFallbackDebugModeForTest(prev_mode);
    forward_dataflow.setFallbackDebugModeForTest(.strict);

    // Build a minimal non-recursive mock real_ctx so warmServedPipelines exercises its full
    // pipeline-warming path on CPU without touching a Metal device or global DeviceFacts.ledger.
    const NoopWarm = struct {
        fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return .{
                .raw = @ptrCast(&g_dummy_kernel_tok),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = 0,
                .written_slots = null,
            };
        }
        fn compileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            return .{
                .raw = @ptrCast(&g_dummy_kernel_tok),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = 0,
                .written_slots = null,
            };
        }
    };
    var noop_vtable = mock_vtable;
    noop_vtable.kernelCompile = NoopWarm.compile;
    noop_vtable.kernelCompileFc = NoopWarm.compileFc;

    var warm_mc = try makeMockContext(alloc, null);
    defer {
        warm_mc.ctx.deinit();
        if (warm_mc.owned_facts) |of| {
            of.ledger.deinit();
            alloc.destroy(of);
        }
    }
    warm_mc.ctx.dev.vt = &noop_vtable;

    const Shared = struct {
        ready: std.atomic.Value(bool) = .init(false),
        stop: std.atomic.Value(bool) = .init(false),
        mode_violations: std.atomic.Value(usize) = .init(0),
        guard_violations: std.atomic.Value(usize) = .init(0),
        checks: std.atomic.Value(usize) = .init(0),
    };
    var shared: Shared = .{};
    const live_model_thread = try std.Thread.spawn(.{}, struct {
        fn run(s: *Shared) void {
            s.ready.store(true, .release);
            var iter: usize = 0;
            while (!s.stop.load(.acquire)) {
                if (forward_dataflow.fallbackDebugMode() != .strict) {
                    _ = s.mode_violations.fetchAdd(1, .monotonic);
                }
                if (iter % 1000 == 0) {
                    const res = forward_dataflow.guardSlowFallbackRaw(.moe_trunk_generic, true, 0, 1, "hint8", "concurrent_live_model");
                    if (res != error.SlowFallbackRefused) {
                        _ = s.guard_violations.fetchAdd(1, .monotonic);
                    }
                }
                iter += 1;
                _ = s.checks.fetchAdd(1, .monotonic);
                std.Thread.yield() catch {};
            }
        }
    }.run, .{&shared});
    defer {
        shared.stop.store(true, .release);
        live_model_thread.join();
    }
    while (!shared.ready.load(.acquire)) std.Thread.yield() catch {};

    const keys_32: step_forms.ServedKeys = .{
        .max_batch_rows = 32,
        .max_verify_rows = spec_decode.MAX_VERIFY_TOKENS,
        .max_prefill_rows = step_forms.AOT_CAPTURE_PREFILL_MAX_M,
    };
    const warmed = try warmServedPipelines(alloc, &warm_mc.ctx, .hint8, keys_32, step_kernels.SpeedBorders.default);
    shared.stop.store(true, .release);

    try std.testing.expect(warmed > 0);
    try std.testing.expect(shared.checks.load(.monotonic) > 0);
    try std.testing.expectEqual(@as(usize, 0), shared.mode_violations.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), shared.guard_violations.load(.monotonic));

    // R2: keys with `max_batch_rows <= 64` skip 96/128-row drives, m128 Q2, and 2-pass route sort,
    // while `max_batch_rows == 128` warms strictly more pipelines.
    const keys_128: step_forms.ServedKeys = .{
        .max_batch_rows = 128,
        .max_verify_rows = spec_decode.MAX_VERIFY_TOKENS,
        .max_prefill_rows = step_forms.AOT_CAPTURE_PREFILL_MAX_M,
    };
    const warmed_128 = try warmServedPipelines(alloc, &warm_mc.ctx, .hint8, keys_128, step_kernels.SpeedBorders.default);
    try std.testing.expect(warmed_128 > warmed);
    // Process-global strict mode must also remain intact on the caller thread after warming returns.
    try std.testing.expectEqual(forward_dataflow.FallbackDebugMode.strict, forward_dataflow.fallbackDebugMode());
}

test "served_capture: warmServedPipelines succeeds with single-stream keys (max_batch_rows=1)" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;

    const NoopWarm = struct {
        fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return .{
                .raw = @ptrCast(&g_dummy_kernel_tok),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = 0,
                .written_slots = null,
            };
        }
        fn compileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            return .{
                .raw = @ptrCast(&g_dummy_kernel_tok),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = 0,
                .written_slots = null,
            };
        }
    };
    var noop_vtable = mock_vtable;
    noop_vtable.kernelCompile = NoopWarm.compile;
    noop_vtable.kernelCompileFc = NoopWarm.compileFc;

    var warm_mc = try makeMockContext(alloc, null);
    defer {
        warm_mc.ctx.deinit();
        if (warm_mc.owned_facts) |of| {
            of.ledger.deinit();
            alloc.destroy(of);
        }
    }
    warm_mc.ctx.dev.vt = &noop_vtable;

    const single_stream_keys: step_forms.ServedKeys = .{
        .max_batch_rows = 1,
        .max_verify_rows = spec_decode.MAX_VERIFY_TOKENS,
        .max_forced_verify_rows = 1,
        .max_prefill_rows = 18432,
    };
    const warmed = try warmServedPipelines(alloc, &warm_mc.ctx, .hint8, single_stream_keys, step_kernels.SpeedBorders.default);
    try std.testing.expect(warmed > 0);
}

test "served_capture: pure HINT8 trunk M=1..16 executes zero SLOW_FALLBACK under strict mode" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    _ = std.c.pthread_mutex_lock(&g_state_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_state_mu);

    forward_dataflow.setFallbackDebugModeForTest(.strict);
    defer forward_dataflow.setFallbackDebugModeForTest(null);

    var list: std.ArrayList(CapturedKernel) = .empty;
    defer freeCaptured(alloc, &list);
    var state: CaptureState = .{ .allocator = alloc, .captured = &list };
    defer state.allocs.deinit(alloc);
    g_state = &state;
    defer g_state = null;

    var mc = try makeMockContext(alloc, null);
    defer {
        mc.ctx.deinit();
        if (mc.owned_facts) |of| {
            of.ledger.deinit();
            alloc.destroy(of);
        }
    }

    const v: SyntheticVariant = .{
        .active_route = .hint8,
        .expert_kind = .hint8,
        .joined = true,
        .ple_format = .hint4xl_g16_m8,
        .ple_emb_dim = 1024,
        .ms = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
        .kv_positions = &.{0},
    };
    var cfg = makeConfig();
    // Match served HINT8+DFlash2 BF16 GDN state, so every `M=1..16` has a fast GDN path; below we also sweep `M=1..16` on
    // full-attention layers so every integer `1 <= M <= 16` is proven zero-fallback through MoE.
    cfg.gdn_state_f32 = config.gdnStateF32ForTrunk(.hint8);
    const ple_nh = try ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );
    const ctx_win: u32 = 8192;
    var w_arena = try mc.ctx.createArena(4 * 1024 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try mc.ctx.createArena(1024 * 1024 * 1024);
    defer s_arena.deinit();

    var weights = try buildSyntheticWeights(alloc, &w_arena, cfg, v);
    defer weights.deinit();
    const scratch_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(
        cfg,
        v.active_route,
        ctx_win,
        16,
        64,
        32,
        16,
        128,
        cfg.shared_expert_intermediate_size,
        @intCast(v.ple_emb_dim),
        cfg.ple_conv_kernel,
        true,
        ple_nh.n_heads,
        forward_dataflow.FastWeightCaps.fromWeights(&weights, true),
    );
    var sc_arena = try mc.ctx.createArena(@intCast(scratch_bytes));
    defer sc_arena.deinit();

    var gdn_states: [3]quickweights.GdnStateDvDk = undefined;
    var gdn_convs: [3]qs.Tensor = undefined;
    var gdn_states_alt: [3]quickweights.GdnStateDvDk = undefined;
    var gdn_convs_alt: [3]qs.Tensor = undefined;
    for (0..3) |i| {
        gdn_states[i] = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
        gdn_convs[i] = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        gdn_states_alt[i] = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
        gdn_convs_alt[i] = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    }
    var kvk = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
    var kvv = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
    var qsa_kp = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16)};
    var qsa_kt = [_]qs.Tensor{try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
    var qsa_tl = [_]u32{0};
    var qsa_nb = [_]u32{0};
    const ple_st_len: i32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple.ngram_size);
    const ple_cs = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16);
    const logits = try s_arena.allocTensor(&.{ 64, @intCast(cfg.vocab_size) }, .float32);

    var gdn_pk = [_]qs.Tensor{
        try s_arena.allocTensor(&.{ 8, 16, 128 }, .float32),
        try s_arena.allocTensor(&.{ 8, 16, 128 }, .float32),
        try s_arena.allocTensor(&.{ 8, 16, 128 }, .float32),
    };
    var gdn_pv = [_]qs.Tensor{
        try s_arena.allocTensor(&.{ 8, 32, 128 }, .float32),
        try s_arena.allocTensor(&.{ 8, 32, 128 }, .float32),
        try s_arena.allocTensor(&.{ 8, 32, 128 }, .float32),
    };
    var gdn_pg = [_]qs.Tensor{
        try s_arena.allocTensor(&.{ 8, 32, 2 }, .float32),
        try s_arena.allocTensor(&.{ 8, 32, 2 }, .float32),
        try s_arena.allocTensor(&.{ 8, 32, 2 }, .float32),
    };
    var gdn_ci = [_]qs.Tensor{
        try s_arena.allocTensor(&.{ 11, 8192 }, .bfloat16),
        try s_arena.allocTensor(&.{ 11, 8192 }, .bfloat16),
        try s_arena.allocTensor(&.{ 11, 8192 }, .bfloat16),
    };
    var cand_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
    var cand_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
    var cand_kr = [_]qs.Tensor{try s_arena.allocTensor(&.{ 8, 128 }, .bfloat16)};
    const ple_cat = try s_arena.allocTensor(&.{ 1, 33, 8192 }, .bfloat16);
    const vh_stream = try s_arena.allocTensor(&.{ 66, 8192 }, .bfloat16);

    const tok_ids = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    // 1. Real hybrid (3 GDN + 1 FullAttn) HINT8 trunk: plain decode (M=1), read-only verify (M=2..8),
    //    and prompt pieces (M=2..16) all execute with zero SLOW_FALLBACK under `.strict` mode.
    for (1..17) |m| {
        var slot: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &gdn_states,
            .gdn_conv_states = &gdn_convs,
            .gdn_states_alt = &gdn_states_alt,
            .gdn_conv_states_alt = &gdn_convs_alt,
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kvk,
            .kv_v_caches = &kvv,
            .qsa_k_pools = &qsa_kp,
            .qsa_k_raw_tails = &qsa_kt,
            .qsa_k_tail_lens = &qsa_tl,
            .qsa_nb_cached = &qsa_nb,
            .ple_conv_state = ple_cs,
            .ple_conv_valid = false,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = false,
            .kv_pos = 0,
            .logits_f32 = logits,
        };
        var tel: telemetry_mod.CallTelemetry = .{};
        _ = try forward_dataflow.executeForwardStep(
            fc_dispatch.FcContext.runtimeOnly(&mc.ctx),
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            .decode_batch,
            tok_ids[0..m],
            &slot,
            m <= 12,
            null,
            &ple_nh,
            &tel,
        );
    }
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
        var slot_v: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &gdn_states,
            .gdn_conv_states = &gdn_convs,
            .gdn_states_alt = &gdn_states_alt,
            .gdn_conv_states_alt = &gdn_convs_alt,
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kvk,
            .kv_v_caches = &kvv,
            .qsa_k_pools = &qsa_kp,
            .qsa_k_raw_tails = &qsa_kt,
            .qsa_k_tail_lens = &qsa_tl,
            .qsa_nb_cached = &qsa_nb,
            .ple_conv_state = ple_cs,
            .ple_conv_valid = true,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = true,
            .kv_pos = 16,
            .logits_f32 = logits,
            .verify_capture = .{
                .gdn_pk = &gdn_pk,
                .gdn_pv = &gdn_pv,
                .gdn_pg = &gdn_pg,
                .gdn_conv_in = &gdn_ci,
                .attn_cand_k = &cand_k,
                .attn_cand_v = &cand_v,
                .attn_cand_kraw = &cand_kr,
                .ple_conv_cat = ple_cat,
                .verify_h_stream = vh_stream,
                .has_verify_h_stream = true,
            },
        };
        qsa_nb[0] = 4;
        qsa_tl[0] = 0;
        var tel_v: telemetry_mod.CallTelemetry = .{};
        _ = try forward_dataflow.executeForwardStep(
            fc_dispatch.FcContext.runtimeOnly(&mc.ctx),
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            .tree_verify,
            tok_ids[0..m],
            &slot_v,
            true,
            null,
            &ple_nh,
            &tel_v,
        );
    }
    // 2. Also prove every single M=1..16 (including M=9..12) takes the fused HINT8 small-M MoE path
    //    with zero SLOW_FALLBACK on a 35B-geometry full-attention layer.
    var fa_cfg = cfg;
    fa_cfg.num_hidden_layers = 1;
    fa_cfg.full_attention_interval = 1;
    fa_cfg.has_ple = false;
    var fa_weights = weights;
    fa_weights.layers = weights.layers[3..4];
    for (v.ms) |m| {
        var slot_fa: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &gdn_states,
            .gdn_conv_states = &gdn_convs,
            .gdn_states_alt = &gdn_states_alt,
            .gdn_conv_states_alt = &gdn_convs_alt,
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kvk,
            .kv_v_caches = &kvv,
            .qsa_k_pools = &qsa_kp,
            .qsa_k_raw_tails = &qsa_kt,
            .qsa_k_tail_lens = &qsa_tl,
            .qsa_nb_cached = &qsa_nb,
            .ple_conv_state = ple_cs,
            .ple_conv_valid = false,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = false,
            .kv_pos = 0,
            .logits_f32 = logits,
        };
        qsa_nb[0] = 0;
        qsa_tl[0] = 0;
        var tel_fa: telemetry_mod.CallTelemetry = .{};
        _ = try forward_dataflow.executeForwardStep(
            fc_dispatch.FcContext.runtimeOnly(&mc.ctx),
            &sc_arena,
            &fa_weights,
            fa_cfg,
            .hint8,
            .decode_batch,
            tok_ids[0..m],
            &slot_fa,
            m <= 12,
            null,
            null,
            &tel_fa,
        );
    }

    var saw_dec_s1_router = false;
    var saw_dec_s2 = false;
    var saw_mid_fwht = false;
    for (list.items) |it| {
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_unified_decode_s1_router_hint8_bf16")) saw_dec_s1_router = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_unified_decode_s2_hint8_bf16")) saw_dec_s2 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_moe_unified_mid_fwht256_bf16")) saw_mid_fwht = true;
    }
    try std.testing.expect(saw_dec_s1_router);
    try std.testing.expect(saw_dec_s2);
    try std.testing.expect(saw_mid_fwht);

    // 3. Negative check: disconnecting the fast HINT8 small-M path (non-HINT8 shared_down)
    //    must fail closed with `UnifiedMoePreconditionFailed` for M=1..4 (`MoeServingPolicy.useUnifiedMoe(.hint8, m)`)
    //    and hit `moe_trunk_generic` (`SlowFallbackRefused` under `.strict` mode) at M=8 and M=16.
    const saved_sdn = weights.layers[3].moe.shared_down;
    defer weights.layers[3].moe.shared_down = saved_sdn;
    weights.layers[3].moe.shared_down = .{ .bf16 = try w_arena.allocTensor(&.{ 2048, 512 }, .bfloat16) };
    for ([_]usize{ 1, 4, 8, 16 }) |neg_m| {
        var slot_neg: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &gdn_states,
            .gdn_conv_states = &gdn_convs,
            .gdn_states_alt = &gdn_states_alt,
            .gdn_conv_states_alt = &gdn_convs_alt,
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kvk,
            .kv_v_caches = &kvv,
            .qsa_k_pools = &qsa_kp,
            .qsa_k_raw_tails = &qsa_kt,
            .qsa_k_tail_lens = &qsa_tl,
            .qsa_nb_cached = &qsa_nb,
            .ple_conv_state = ple_cs,
            .ple_conv_valid = false,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = false,
            .kv_pos = 0,
            .logits_f32 = logits,
        };
        var tel_neg: telemetry_mod.CallTelemetry = .{};
        const expected_err = if (forward_dataflow.MoeServingPolicy.useUnifiedMoe(.hint8, @intCast(neg_m), forward_dataflow.MoeServingPolicy.HINT8_UNIFIED_MAX_M))
            error.UnifiedMoePreconditionFailed
        else
            error.SlowFallbackRefused;
        try std.testing.expectError(
            expected_err,
            forward_dataflow.executeForwardStep(
                fc_dispatch.FcContext.runtimeOnly(&mc.ctx),
                &sc_arena,
                &fa_weights,
                fa_cfg,
                .hint8,
                .decode_batch,
                tok_ids[0..neg_m],
                &slot_neg,
                neg_m <= 12,
                null,
                null,
                &tel_neg,
            ),
        );
    }
}

test "served_capture: served HINT full-attention prompt step launches exact QsaServingPolicy gate epilogue at M=5 and M=13" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    _ = std.c.pthread_mutex_lock(&g_state_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_state_mu);

    forward_dataflow.setFallbackDebugModeForTest(.strict);
    defer forward_dataflow.setFallbackDebugModeForTest(null);

    const cases = [_]struct {
        m: usize,
        kv_pos: u32,
        want_epi_rot: bool,
        want_prefill_mul_quant: bool,
    }{
        .{ .m = 5, .kv_pos = 0, .want_epi_rot = true, .want_prefill_mul_quant = false },
        .{ .m = 13, .kv_pos = 0, .want_epi_rot = false, .want_prefill_mul_quant = true },
        .{ .m = 5, .kv_pos = 2048, .want_epi_rot = true, .want_prefill_mul_quant = false },
        .{ .m = 13, .kv_pos = 2048, .want_epi_rot = false, .want_prefill_mul_quant = true },
    };

    const tok_ids = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };
    for (cases) |tc| {
        var list: std.ArrayList(CapturedKernel) = .empty;
        defer freeCaptured(alloc, &list);
        var state: CaptureState = .{ .allocator = alloc, .captured = &list };
        defer state.allocs.deinit(alloc);
        g_state = &state;
        defer g_state = null;

        var mc = try makeMockContext(alloc, null);
        defer {
            mc.ctx.deinit();
            if (mc.owned_facts) |of| {
                of.ledger.deinit();
                alloc.destroy(of);
            }
        }

        const v: SyntheticVariant = .{
            .active_route = .hint8,
            .expert_kind = .hint4l,
            .joined = true,
            .ple_format = .hint4xl_g16_m8,
            .ple_emb_dim = 1024,
            .ms = &.{tc.m},
            .kv_positions = &.{tc.kv_pos},
        };
        var cfg = makeConfig();
        cfg.gdn_state_f32 = config.gdnStateF32ForTrunk(.hint8);
        const ctx_win: u32 = 8192;

        var w_arena = try mc.ctx.createArena(4 * 1024 * 1024 * 1024);
        defer w_arena.deinit();
        var s_arena = try mc.ctx.createArena(1024 * 1024 * 1024);
        defer s_arena.deinit();

        var weights = try buildSyntheticWeights(alloc, &w_arena, cfg, v);
        defer weights.deinit();

        // Single served full-attention layer (`L3`) so every captured attention gate epilogue kernel
        // comes directly from `encodeBlockFullAttn` on a real served HINT prompt step.
        var fa_cfg = cfg;
        fa_cfg.num_hidden_layers = 1;
        fa_cfg.full_attention_interval = 1;
        fa_cfg.has_ple = false;
        var fa_weights = weights;
        fa_weights.layers = weights.layers[3..4];

        const scratch_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(
            fa_cfg,
            .hint8,
            ctx_win,
            64,
            64,
            32,
            16,
            128,
            fa_cfg.shared_expert_intermediate_size,
            @intCast(v.ple_emb_dim),
            fa_cfg.ple_conv_kernel,
            false,
            0,
            forward_dataflow.FastWeightCaps.fromWeights(&fa_weights, true),
        );
        var sc_arena = try mc.ctx.createArena(@intCast(scratch_bytes));
        defer sc_arena.deinit();

        var kvk = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
        var kvv = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
        var qsa_kp = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16)};
        var qsa_kt = [_]qs.Tensor{try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
        var qsa_tl = [_]u32{0};
        var qsa_nb = [_]u32{tc.kv_pos / 4};
        const logits = try s_arena.allocTensor(&.{ 64, @intCast(fa_cfg.vocab_size) }, .float32);

        var slot: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &.{},
            .gdn_conv_states = &.{},
            .kv_k_caches = &kvk,
            .kv_v_caches = &kvv,
            .qsa_k_pools = &qsa_kp,
            .qsa_k_raw_tails = &qsa_kt,
            .qsa_k_tail_lens = &qsa_tl,
            .qsa_nb_cached = &qsa_nb,
            .kv_pos = tc.kv_pos,
            .logits_f32 = logits,
        };
        var tel: telemetry_mod.CallTelemetry = .{};
        _ = try forward_dataflow.executeForwardStep(
            fc_dispatch.FcContext.runtimeOnly(&mc.ctx),
            &sc_arena,
            &fa_weights,
            fa_cfg,
            .hint8,
            .prefill,
            tok_ids[0..tc.m],
            &slot,
            true,
            null,
            null,
            &tel,
        );

        var saw_epi_rot = false;
        var saw_prefill_mul_quant = false;
        var saw_epi_quant_i8 = false;
        for (list.items) |it| {
            if (std.mem.eql(u8, it.fn_name, "qs_fus__qsa_attn_gate_epi_rot_bf16")) saw_epi_rot = true;
            if (std.mem.eql(u8, it.fn_name, "qs_fus__qsa_attn_gate_mul_quant_prefill_bf16")) saw_prefill_mul_quant = true;
            if (std.mem.eql(u8, it.fn_name, "qs_fus__qsa_attn_gate_epi_quant_i8")) saw_epi_quant_i8 = true;
        }
        try std.testing.expectEqual(tc.want_epi_rot, saw_epi_rot);
        try std.testing.expectEqual(tc.want_prefill_mul_quant, saw_prefill_mul_quant);
        try std.testing.expect(!saw_epi_quant_i8);
    }
}
test "served_capture: oq4e_compact_moe captures compact MoE prefill bundles and qmm_dq_thin dequant + thin BF16 NAX GEMM" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var captured = try collectServedKernels(alloc);
    defer freeCaptured(alloc, &captured);
    var saw_route_hist = false;
    var saw_route_scan = false;
    var saw_route_scatter = false;
    var saw_compact_gu = false;
    var saw_compact_dn = false;
    var saw_gather_shared = false;
    var saw_dequant_q8_g64 = false;
    var saw_dequant_q8_g128 = false;
    var saw_thin_sn2 = false;
    const dq_q8_g64_fn = turbonax_nax_bf16.affine_dequant.dequant_q8_g64_bundle.fn_name_z;
    const dq_q8_g128_fn = turbonax_nax_bf16.affine_dequant.dequant_q8_g128_bundle.fn_name_z;
    for (captured.items) |it| {
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_bf16_moe_prefill_route_hist")) saw_route_hist = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_bf16_moe_prefill_route_scan_tiles")) saw_route_scan = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_bf16_moe_prefill_route_scatter")) saw_route_scatter = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_bf16_moe_compact_q4_g64_gateup_swiglu")) saw_compact_gu = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_bf16_moe_compact_q4_g64_down")) saw_compact_dn = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_bf16_moe_gather_reduce_shared_bf16")) saw_gather_shared = true;
        if (std.mem.eql(u8, it.fn_name, dq_q8_g64_fn)) saw_dequant_q8_g64 = true;
        if (std.mem.eql(u8, it.fn_name, dq_q8_g128_fn)) saw_dequant_q8_g128 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_mlx_gemm_thin_nax_nt_sn2_bf16")) saw_thin_sn2 = true;
    }
    try std.testing.expect(saw_route_hist);
    try std.testing.expect(saw_route_scan);
    try std.testing.expect(saw_route_scatter);
    try std.testing.expect(saw_compact_gu);
    try std.testing.expect(saw_compact_dn);
    try std.testing.expect(saw_gather_shared);
    try std.testing.expect(saw_dequant_q8_g64);
    try std.testing.expect(saw_dequant_q8_g128);
    try std.testing.expect(saw_thin_sn2);
}

test "served_capture: captures #119+#130 64K split QSA select kernels" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var captured = try collectServedKernels(alloc);
    defer freeCaptured(alloc, &captured);
    const expected = [_][]const u8{
        "qs_fus__qsa_select_split_local_f32_g16_t512_k512_d8",
        "qs_fus__qsa_select_split_merge_f32_g16_t1024_k512_d8",
    };
    for (expected) |want| {
        var found = false;
        for (captured.items) |it| {
            if (std.mem.eql(u8, it.fn_name, want)) {
                found = true;
                break;
            }
        }
        if (!found) {
            std.debug.print("served_capture: missing expected #119/#130 kernel {s}\n", .{want});
        }
        try std.testing.expect(found);
    }
}

test "served_capture: captures #84 LM-head f32->bf16 cast and #515 BF16 Q2 rerank kernels" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var captured = try collectServedKernels(alloc);
    defer freeCaptured(alloc, &captured);
    var has_cast_f32_bf16 = false;
    var has_q2_rerank_lse_bf16 = false;
    var has_q2_rerank_nolse_k16_bf16 = false;
    for (captured.items) |it| {
        if (std.mem.eql(u8, it.fn_name, "qs_cast_f32_to_bf16")) has_cast_f32_bf16 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_q2_top32_rerank_blk_lse_bf16")) has_q2_rerank_lse_bf16 = true;
        if (std.mem.eql(u8, it.fn_name, "qs_fus__nax_int8_q2_top32_rerank_blk_nolse_k16_bf16")) has_q2_rerank_nolse_k16_bf16 = true;
    }
    try std.testing.expect(has_cast_f32_bf16);
    try std.testing.expect(has_q2_rerank_lse_bf16);
    try std.testing.expect(has_q2_rerank_nolse_k16_bf16);
}

test "served_capture: captures every served unified HC kernel in turbonax's tables" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var captured = try collectServedKernels(alloc);
    defer freeCaptured(alloc, &captured);
    const hc = turbonax_hc.hc_unified;
    var missing: usize = 0;
    for (hc.L1_TABLE) |row| {
        for (captured.items) |it| {
            if (std.mem.eql(u8, it.fn_name, row.bundle.fn_name_z)) break;
        } else {
            std.debug.print("served_capture: missing HC kernel {s}\n", .{row.bundle.fn_name_z});
            missing += 1;
        }
    }
    for (hc.L2_TABLE) |row| {
        const is_served = !row.native16 or hc.l2MaxKernelRows(row.quant) > hc.MAX_KERNEL_M_ROWS;
        var found = false;
        for (captured.items) |it| {
            if (std.mem.eql(u8, it.fn_name, row.bundle.fn_name_z)) {
                found = true;
                break;
            }
        }
        if (is_served and !found) {
            std.debug.print("served_capture: missing HC kernel {s}\n", .{row.bundle.fn_name_z});
            missing += 1;
        }
        if (!is_served) try std.testing.expect(!found);
    }
    try std.testing.expectEqual(@as(usize, 0), missing);
}

test "served_capture: captures #208/#250 unified dense tree SDPA and the unified MoE, GDN and QSA graphs" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var captured = try collectServedKernels(alloc);
    defer freeCaptured(alloc, &captured);
    const expected = [_][]const u8{
        // MoE unified (10 surviving graphs: Form 2 HINT8/HINT4L M=1..16 + Form 1 oQ4e M=1 incl. #250 Router-in-S1)
        "qs_fus__nax_int8_moe_unified_decode_s1_hint8_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s1_router_hint8_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s2_hint8_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s1_hint4l_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s1_router_hint4l_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s2_hint4l_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s1_oq4e_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s1_router_oq4e_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s2_oq4e_bf16",
        "qs_fus__nax_int8_moe_unified_mid_fwht256_bf16",
        // GDN unified (19 graphs)
        "qs_fus__gdn_norm_gate_unified_bf16",
        "qs_fus__gdn_norm_gate_unified_fwht256_rot_bf16",
        "qs_fus__gdn_norm_gate_unified_fwht256_quant_rps1_bf16",
        "qs_fus__gdn_norm_gate_unified_fwht256_quant_rps4_bf16",
        "qs_fus__gdn_decode_1disp_tl1_fwht256_rot_bf16",
        "qs_fus__gdn_step_split4_dec_bf16_tl8",
        "qs_fus__gdn_lazy_verify_pool_tl4_fwht256_rot_bf16",
        "qs_fus__gdn_lazy_verify_pool_tl4_fwht256_quant_bf16",
        "qs_fus__gdn_decode_replay_pool_bf16",
        "qs_fus__gdn_decode_1disp_tl1_pool_fwht256_rot_bf16",
        "qs_fus__gdn_decode_1disp_tl1_pool_fwht256_quant_bf16",
        "qs_fus__gdn_step_split4_ver_lin_bf16_tl2",
        "qs_fus__gdn_step_split4_ver_lin_bf16_tl3",
        "qs_fus__gdn_step_split4_ver_lin_bf16_tl4",
        "qs_fus__gdn_step_split4_ver_lin_bf16_tl5",
        "qs_fus__gdn_step_split4_ver_lin_bf16_tl6",
        "qs_fus__gdn_step_split4_ver_lin_bf16_tl7",
        "qs_fus__gdn_step_split4_ver_lin_bf16_tl8",
        "qs_fus__gdn_step_split4_ver_tree_bf16_tl3",
        "qs_fus__gdn_step_split4_ver_tree_bf16_tl4",
        "qs_fus__gdn_step_split4_ver_tree_bf16_tl5",
        "qs_fus__gdn_step_split4_ver_tree_bf16_tl6",
        "qs_fus__gdn_step_split4_ver_tree_bf16_tl7",
        "qs_fus__gdn_step_split4_ver_tree_bf16_tl8",
        // QSA unified + retained HINT legacy dense/1-row sparse/prompt-epilogue kernels (`QsaServingPolicy`)
        "qs_fus__qwen4_dense_sdpa_tree_d256_bf16",
        "qs_fus__qsa_decode_merge_ns64_bf16",
        "qs_fus__qsa_decode_merge_ns65_bf16",
        "qs_fus__qsa_attn_gate_mul_quant_prefill_bf16",
        "qs_fus__qsa_decode_merge_gate_bf16",
        "qs_fus__qsa_decode_merge_gate_rot_bf16",
        "qs_fus__qsa_attn_gate_epi_bf16",
        "qs_fus__qsa_attn_gate_epi_rot_bf16",
        "qs_fus__qsa_dense_sdpa_u_p1_chains_bf16",
        "qs_fus__qsa_dense_sdpa_u_p2_chains_bf16",
        "qs_fus__qsa_dense_sdpa_u_p1_sep_chains_bf16",
        "qs_fus__qsa_dense_sdpa_u_p1_sep_tree_chains_bf16",
        "qs_fus__qsa_dense_sdpa_u_p1_combine_bf16",
        "qs_fus__qsa_dense_sdpa_u_p1_combine_rot_bf16",
        "qs_fus__qsa_dense_sdpa_u_p2_combine_bf16",
        "qs_fus__qsa_pool_k_prep_with_tail_bf16",
        "qs_fus__qsa_pool_k_prep_with_tail_dyn_bf16",
        "qs_fus__qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16",
        "qs_fus__qsa_kv_append_requests_bf16",
        "qs_fus__qsa_pool_k_prep_with_tail_requests_bf16",
        "qs_fus__qsa_score_decode_requests_bf16",
        "qs_fus__qsa_select_packed_requests_f32",
        "qs_fus__qsa_select_split_local_requests_f32",
        "qs_fus__qsa_select_split_merge_requests_f32",
        "qs_fus__qsa_decode_parts_requests_bf16",
        // Batch 15 (#212) oQ4e wins + unified F32 GDN gate across M=1..16, M=17..63, M>=64
        "qs_fus__nax_bf16_row_exact_bf16_r1_rps1_bf16",
        "qs_fus__gdn_oq4e_decode_step_s1_f32",
        "qs_fus__gdn_oq4e_decode_step_s4_f32",
        "qs_fus__gdn_oq4e_decode_step_s16_f32",
        "qs_fus__gdn_wy_prep_v6_bf16_f32_gate",
        "qs_fus__gdn_wy_prep_v6_bf16_init_f32_gate",
        "qs_fus__gdn_wy_prep_v6_f32_alog_f32_gate",
        "qs_fus__gdn_wy_prep_v6_f32_alog_init_f32_gate",
        "qs_fus__qwen4_gdn_decay_beta_f32_gate_bf16",
        // Batch 17 (#246 oQ4e _m4 GateUp MoE decode + #248 ROWS=5..8 Q8/Q6/Group4/BF16 router)
        "qs_fus__nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_m4_bf16",
        "qs_fus__nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_bf16_m4_bf16",
        "qs_fus__nax_bf16_row_exact_q8_g64_r5_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_q8_g64_r6_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_q8_g64_r7_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_q8_g64_r8_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_group4_q8_g64_r5_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_group4_q8_g64_r6_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_group4_q8_g64_r7_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_group4_q8_g64_r8_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_q6_g64_r5_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_q6_g64_r6_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_q6_g64_r7_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_q6_g64_r8_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_q6_g64_r5_rps2_f32",
        "qs_fus__nax_bf16_row_exact_q6_g64_r6_rps2_f32",
        "qs_fus__nax_bf16_row_exact_q6_g64_r7_rps2_f32",
        "qs_fus__nax_bf16_row_exact_q6_g64_r8_rps2_f32",
        "qs_fus__nax_bf16_row_exact_bf16_r5_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_bf16_r6_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_bf16_r7_rps2_bf16",
        "qs_fus__nax_bf16_row_exact_bf16_r8_rps2_bf16",
    };
    var missing: usize = 0;
    for (expected) |want| {
        var found = false;
        for (captured.items) |it| {
            if (std.mem.eql(u8, it.fn_name, want)) {
                found = true;
                break;
            }
        }
        if (!found) {
            std.debug.print("served_capture: missing expected #208 unified kernel {s}\n", .{want});
            missing += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), missing);
    for (captured.items) |it| {
        try std.testing.expect(!std.mem.eql(u8, it.fn_name, "qs_fus__qsa_attn_gate_epi_quant_i8"));
    }
}

test "served_capture: captures all HINT4v2 (s16d16) PLE, unified MoE, prompt, and unpack kernels" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var captured = try collectServedKernels(alloc);
    defer freeCaptured(alloc, &captured);

    const static_expected = [_][]const u8{
        "qs_fus__qwen4_ple_gather_host_hint4v2_s16d16",
        "qs_fus__qwen4_ple_gather_dev_hint4v2_s16d16",
        "qs_fus__nax_int8_moe_unified_decode_s1_hint4v2_s16d16_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16",
        "qs_fus__nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16",
        "qs_fus__nax_int8_hint4v2_s16d16_unpack_g16_i8",
        "qs_fus__nax_int8_hint4v2_s16d16_moe_regdirect_s1_swiglu_bf16",
        "qs_fus__nax_int8_hint4v2_s16d16_moe_regdirect_s2_sorted_bf16",
        "qs_fus__nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17",
        turbonax_nax_int8.prefill_route_sort.ROUTE_PAR_PASS1_BUNDLE.fn_name_z,
        turbonax_nax_int8.prefill_route_sort.ROUTE_PAR_PASS2_INV_BUNDLE.fn_name_z,
        "qs_fus__dense_i8_fold_128x64_sg8_s3_k512_bf16",
        "qs_fus__nax_int8_moe_sum_topk_shared_inv_v4_bf16",
    };
    var missing: usize = 0;
    for (static_expected) |want| {
        var found = false;
        for (captured.items) |it| {
            if (std.mem.eql(u8, it.fn_name, want)) {
                found = true;
                break;
            }
        }
        if (!found) {
            std.debug.print("served_capture: missing expected HINT4v2 kernel {s}\n", .{want});
            missing += 1;
        }
    }
    for ([_]turbonax_nax_int8.HintPromptFormat{ .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        if (!fmt.facts().served_expert_prompt) continue;
        for (turbonax_nax_int8.hintPromptBundles(fmt)) |b| {
            var found = false;
            for (captured.items) |it| {
                if (std.mem.eql(u8, it.fn_name, b.fn_name_z)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                std.debug.print("served_capture: missing expected HINT4 prompt kernel {s}\n", .{b.fn_name_z});
                missing += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), missing);
}

/// The launches of an encoded step, in order. "+" stands before a launch that starts beside the one before it; all others
/// come after a wait. "wait" is a wait that no launch needs.
const LaunchLog = struct {
    var arena: Allocator = undefined;
    var names: std.ArrayList([]const u8) = .empty;
    var steps: std.ArrayList([]const u8) = .empty;
    var cur: usize = 0;
    var waited = true;

    const FIRST_KERNEL = 0x100000;

    fn reset(a: Allocator) void {
        arena = a;
        names = .empty;
        steps = .empty;
        cur = 0;
        waited = true;
    }
    fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, name: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
        const short = if (std.mem.startsWith(u8, name, "qs_fus__")) name["qs_fus__".len..] else name;
        const copy = arena.dupe(u8, short) catch return qs.Error.OutOfMemory;
        names.append(arena, copy) catch return qs.Error.OutOfMemory;
        return .{
            .raw = @ptrFromInt(FIRST_KERNEL + names.items.len - 1),
            .max_threads_per_block = 1024,
            .warp_size = 32,
            .static_tg_memory_bytes = 0,
            .written_slots = null,
        };
    }
    fn compileFc(dev: *anyopaque, lang: qs.KernelLanguage, src: []const u8, name: [:0]const u8, mode: qs.MathMode, _: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
        return compile(dev, lang, src, name, mode);
    }
    fn setKernel(_: *anyopaque, kernel: *anyopaque) void {
        cur = @intFromPtr(kernel) - FIRST_KERNEL;
    }
    fn launch(_: *anyopaque, _: [3]u32, _: [3]u32) void {
        const name = names.items[cur];
        const step = if (waited) name else std.mem.concat(arena, u8, &.{ "+", name }) catch unreachable;
        steps.append(arena, step) catch unreachable;
        waited = false;
    }
    fn wait(_: *anyopaque) void {
        if (waited) steps.append(arena, "wait") catch unreachable;
        waited = true;
    }

    fn vtable() qs.backend.VTable {
        var vt = buildMockVTable();
        vt.kernelCompile = compile;
        vt.kernelCompileFc = compileFc;
        qs.backend.setTestEncoderHooksForTest(&vt, .{
            .encSetKernel = setKernel,
            .encLaunchBlocks = launch,
            .encLaunchThreads = launch,
            .encBarrier = wait,
        });
        return vt;
    }

    /// The steps of layer `index`. Each layer starts with the first of its two HC L1 launches.
    fn layer(index: usize) ![]const []const u8 {
        var bounds: [2]usize = undefined;
        var seen: usize = 0;
        for (steps.items, 0..) |step, i| {
            if (!std.mem.startsWith(u8, step, "hc_unified_l1_")) continue;
            if (seen == 2 * index) bounds[0] = i;
            if (seen == 2 * index + 2) {
                bounds[1] = i;
                return steps.items[bounds[0]..bounds[1]];
            }
            seen += 1;
        }
        return error.LayerNotFound;
    }

    /// Forgets the launches, and keeps the kernels that the pipeline cache already holds.
    fn nextStep() void {
        steps = .empty;
        waited = true;
    }

    fn expectLayer(pack: []const u8, index: usize, want: []const []const u8) !void {
        return expectSteps(pack, index, try layer(index), want);
    }

    /// Compares only the last `want.len` steps of the layer.
    fn expectLayerEnd(pack: []const u8, index: usize, want: []const []const u8) !void {
        const got = try layer(index);
        return expectSteps(pack, index, got[got.len -| want.len..], want);
    }

    fn expectSteps(pack: []const u8, index: usize, got: []const []const u8, want: []const []const u8) !void {
        const same = got.len == want.len and for (got, want) |g, w| {
            if (!std.mem.eql(u8, g, w)) break false;
        } else true;
        if (same) return;
        std.debug.print("{s}, layer {d}, launches:\n", .{ pack, index });
        for (got) |step| std.debug.print("            \"{s}\",\n", .{step});
        return error.TestUnexpectedResult;
    }
};

/// Stores every HINT8 matrix of the trunk in the packed `format`.
fn packTrunk(arena: *qs.Arena, w: *model_weights.LoadedQwen4Weights, format: config.Hint8ExpertFormat) !void {
    const Pack = struct {
        a: *qs.Arena,
        format: config.Hint8ExpertFormat,
        bits: i32,
        fn one(self: @This(), lin: *model_weights.LinearTensor) !void {
            const n = lin.hint8.w_q.shape[0];
            const k = lin.hint8.w_q.shape[1];
            lin.* = .{ .hint_v2 = .{
                .format = self.format,
                .w_q = try self.a.allocTensor(&.{ n, @divExact(k * self.bits, 8) }, .uint8),
                .w_m = try self.a.allocTensor(&.{ n, @divExact(k, 16) }, .uint8),
                .w_s = try self.a.allocTensor(&.{ @divExact(k, 256), n }, .float32),
            } };
        }
        fn hc(self: @This(), block: *model_weights.HcTensorBlock) !void {
            try self.one(&block.down);
            try self.one(&block.up);
            block.up_jhs_q = null;
            block.up_jhs_s = null;
        }
    };
    const bits = forward_dataflow.hintPromptFormatFor(format).?.facts().bits;
    const pack: Pack = .{ .a = arena, .format = format, .bits = @intCast(bits) };
    try pack.one(&w.lm_head);
    try pack.hc(&w.final_mixer);
    for (w.layers) |*ly| {
        try pack.hc(&ly.hc_attn);
        try pack.hc(&ly.hc_mlp);
        switch (ly.attn) {
            .linear => |*g| for ([_]*model_weights.LinearTensor{ &g.in_proj_qkv, &g.in_proj_z, &g.in_proj_qkvz.?, &g.out_proj }) |lin| try pack.one(lin),
            .full => |*f| for ([_]*model_weights.LinearTensor{ &f.q_proj, &f.k_proj, &f.v_proj, &f.o_proj, &f.idx_qk, &f.joined_qkvi.? }) |lin| try pack.one(lin),
        }
        for ([_]*model_weights.LinearTensor{ &ly.moe.shared_gate, &ly.moe.shared_up, &ly.moe.shared_gate_up.?, &ly.moe.shared_down }) |lin| try pack.one(lin);
        if (ly.ple) |*p| for ([_]*model_weights.LinearTensor{ &p.key_proj, &p.value_proj, &p.joined_kv.? }) |lin| try pack.one(lin);
    }
}

/// The launches of a packed trunk: `trunk` names its format in the HC and GEMV kernels, `moe` the pair of formats of the
/// experts and the shared expert.
fn PackedTrunkSteps(comptime trunk: []const u8, comptime moe: []const u8) type {
    return struct {
        const l1 = "hc_unified_l1_" ++ trunk ++ "_write_inj";
        const l2 = "hc_unified_l2_" ++ trunk ++ "_inj";
        const gemv = "nax_int8_gemv_" ++ trunk ++ "_b256f_m1_bf16";
        const router = "nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16";
        const s1 = "nax_int8_moe_unified_decode_s1_router_" ++ moe ++ "_bf16";

        const gdn = [_][]const u8{
            l1,
            l2,
            // The first launch rotates only; the matrix does not wait for the gate inputs.
            "gdn_rot_and_ab_parity_2048_32_bf16",
            "gdn_ab_only_parity_2048_32_bf16",
            "+" ++ gemv,
            "gdn_decode_1disp_tl1_fwht256_rot_bf16",
            gemv,
            l1,
            l2,
            router,
            s1,
            "nax_int8_moe_unified_decode_s2_mid_" ++ moe ++ "_bf16",
        };
        const attn = [_][]const u8{
            l1,
            l2,
            "quant_hint8_rot_bf16",
            gemv,
            "qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16",
            "qsa_score_decode_bf16",
            "qsa_select_packed_f32_t512_k512_d11",
            "qsa_decode_parts_gqa8_ch32_bf16",
            "qsa_decode_merge_gate_rot_bf16",
            gemv,
            l1,
            l2,
            router,
            s1,
            "nax_int8_moe_unified_decode_s2_mid_" ++ moe ++ "_bf16",
        };
        /// From 2 rows on, the rotation has its own launch.
        const moe_2_rows = [_][]const u8{
            router,
            s1,
            "nax_int8_moe_unified_mid_fwht256_bf16",
            "nax_int8_moe_unified_decode_s2_" ++ moe ++ "_bf16",
        };
    };
}

test "served_capture: the launches and waits of one decode step, per layer" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    _ = std.c.pthread_mutex_lock(&g_state_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_state_mu);
    var names_arena = std.heap.ArenaAllocator.init(alloc);
    defer names_arena.deinit();
    const vt = LaunchLog.vtable();

    // Sparse attention, and the one new token does not fill a block of the index.
    const POS: u32 = 17800;
    const CTX_WIN: u32 = 32768;
    const VerifyMoe = struct { rows: usize, want: []const []const u8 };
    const Hint6E4 = PackedTrunkSteps("hint6v2", "hint4v2_s16d16_sh_hint6v2");
    const Hint5E3 = PackedTrunkSteps("hint5v2", "hint3v2_s16d16_sh_hint5v2");
    const Hint4E2 = PackedTrunkSteps("hint4v2", "hint2v2_g8m5_sh_hint4v2");
    const packs = [_]struct {
        name: []const u8,
        route: route.ActiveRoute,
        /// The format of a packed trunk; null for HINT8 and oQ4e.
        trunk: ?config.Hint8ExpertFormat = null,
        /// Not used for oQ4e.
        experts: config.Hint8ExpertFormat = .hint4v2_s16d16,
        gdn: []const []const u8,
        attn: []const []const u8,
        verify_moe: []const VerifyMoe = &.{},
    }{
        .{
            .name = "HINT8-E4-P4",
            .route = .hint8,
            .gdn = &.{
                "hc_unified_l1_hint8_write_inj",
                "hc_unified_l2_hint8_inj",
                "gdn_ab_only_parity_2048_32_bf16",
                "+nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16",
                "gdn_decode_1disp_tl1_fwht256_rot_bf16",
                "nax_int8_gemv_i8_b256f_m1_bf16",
                "hc_unified_l1_hint8_write_inj",
                "hc_unified_l2_hint8_inj",
                "nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16",
                "nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16",
                "nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16",
            },
            .attn = &.{
                "hc_unified_l1_hint8_write_inj",
                "hc_unified_l2_hint8_inj",
                "quant_hint8_rot_bf16",
                "nax_int8_gemv_i8_b256f_m1_bf16",
                "qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16",
                "qsa_score_decode_bf16",
                "qsa_select_packed_f32_t512_k512_d11",
                "qsa_decode_parts_gqa8_ch32_bf16",
                "qsa_decode_merge_gate_rot_bf16",
                "nax_int8_gemv_i8_b256f_m1_bf16",
                "hc_unified_l1_hint8_write_inj",
                "hc_unified_l2_hint8_inj",
                "nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16",
                "nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16",
                "nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16",
            },
            .verify_moe = &.{
                .{ .rows = 4, .want = &.{
                    "nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16",
                    "nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16",
                    "nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16",
                } },
                .{ .rows = 5, .want = &.{
                    "nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16",
                    "nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16",
                    "nax_int8_moe_unified_mid_fwht256_bf16",
                    "nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16",
                } },
            },
        },
        .{
            .name = "HINT6-E4-P4",
            .route = .hint8,
            .trunk = .hint6v2_s16d16,
            .gdn = &Hint6E4.gdn,
            .attn = &Hint6E4.attn,
            .verify_moe = &.{.{ .rows = 2, .want = &Hint6E4.moe_2_rows }},
        },
        .{
            .name = "HINT5-E3-P4",
            .route = .hint8,
            .trunk = .hint5v2_s16d16,
            .experts = .hint3v2_s16d16,
            .gdn = &Hint5E3.gdn,
            .attn = &Hint5E3.attn,
            .verify_moe = &.{.{ .rows = 2, .want = &Hint5E3.moe_2_rows }},
        },
        .{
            .name = "HINT4-E2-P4",
            .route = .hint8,
            .trunk = .hint4v2_s16d16,
            .experts = .hint2v2_s4d8,
            .gdn = &Hint4E2.gdn,
            .attn = &Hint4E2.attn,
            .verify_moe = &.{.{ .rows = 2, .want = &Hint4E2.moe_2_rows }},
        },
        .{
            .name = "oQ4e",
            .route = .oq4e,
            .gdn = &.{
                "hc_unified_l1_q8g64_write_inj",
                "hc_unified_l2_q8g64_inj",
                "nax_bf16_row_exact_q8_g64_r1_rps4_bf16",
                "gdn_oq4e_decode_step_s1_f32",
                "nax_bf16_row_exact_q8_g64_r1_rps1_bf16",
                "hc_unified_l1_q8g64_write_inj",
                "hc_unified_l2_q8g64_inj",
                "nax_bf16_row_exact_bf16_r1_rps1_bf16",
                "nax_int8_moe_unified_decode_s1_router_oq4e_bf16",
                "nax_int8_moe_unified_decode_s2_oq4e_bf16",
            },
            .attn = &.{
                "hc_unified_l1_q8g64_write_inj",
                "hc_unified_l2_q8g64_inj",
                "nax_bf16_row_exact_q8_g64_r1_rps4_bf16",
                "qsa_oq4e_prep_qk_bf16",
                "+qsa_prep_idx_q_bf16",
                "+qs_strided_slice_copy_bf16",
                "qsa_score_decode_bf16",
                "qsa_select_packed_f32_t512_k512_d11",
                "qsa_decode_parts_gqa8_ch32_bf16",
                "qsa_decode_merge_gate_bf16",
                "nax_bf16_row_exact_q8_g64_r1_rps1_bf16",
                "hc_unified_l1_q8g64_write_inj",
                "hc_unified_l2_q8g64_inj",
                "nax_bf16_row_exact_bf16_r1_rps1_bf16",
                "nax_int8_moe_unified_decode_s1_router_oq4e_bf16",
                "nax_int8_moe_unified_decode_s2_oq4e_bf16",
            },
        },
    };

    var wrong = false;
    for (packs) |pack| {
        LaunchLog.reset(names_arena.allocator());
        var state: CaptureState = .{ .allocator = alloc };
        defer state.allocs.deinit(alloc);
        g_state = &state;
        defer g_state = null;
        var mc = try makeMockContextOn(&vt, alloc, null);
        defer {
            mc.ctx.deinit();
            mc.owned_facts.?.ledger.deinit();
            alloc.destroy(mc.owned_facts.?);
        }

        const hint = pack.route == .hint8;
        const v: SyntheticVariant = .{
            .active_route = pack.route,
            .expert_kind = if (hint) .hint4l else .q4_g64,
            .joined = true,
            .quant_gate = !hint,
            .ple_format = if (hint) .hint4v2_s16d16 else .q4_g32,
            .ple_emb_dim = 2048,
            .ms = &.{1},
            .kv_positions = &.{POS},
        };
        var cfg = makeConfig();
        cfg.gdn_state_f32 = config.gdnStateF32ForTrunk(trunkFormatForVariant(v));
        cfg.ple.heads_per_ngram = 8;
        const nh = try ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);

        var w_arena = try mc.ctx.createArena(8 * 1024 * 1024 * 1024);
        defer w_arena.deinit();
        var s_arena = try mc.ctx.createArena(1024 * 1024 * 1024);
        defer s_arena.deinit();
        var weights = try buildSyntheticWeights(alloc, &w_arena, cfg, v);
        defer weights.deinit();
        if (hint) {
            // Bytes of codes and of selectors for 256 weights.
            const facts = forward_dataflow.hintPromptFormatFor(pack.experts).?.facts();
            const w_b: i32 = @as(i32, @intCast(facts.bits)) * 32;
            const m_b: i32 = @intCast(facts.m_bytes_per_256);
            const experts: model_weights.RoutedExpertsTensor = .{ .hint_v2 = .{
                .format = pack.experts,
                .gu_w = try w_arena.allocTensor(&.{ 256, 1024, 8 * w_b }, .uint8),
                .gu_m = try w_arena.allocTensor(&.{ 256, 1024, 8 * m_b }, .uint8),
                .gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32),
                .gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32),
                .dn_w = try w_arena.allocTensor(&.{ 256, 2048, 2 * w_b }, .uint8),
                .dn_m = try w_arena.allocTensor(&.{ 256, 2048, 2 * m_b }, .uint8),
                .dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32),
                .dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32),
            } };
            for (weights.layers) |*ly| ly.moe.experts = experts;
        }
        if (pack.trunk) |format| try packTrunk(&w_arena, &weights, format);

        const scratch_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(cfg, pack.route, CTX_WIN, 512, 64, 32, 16, 128, cfg.shared_expert_intermediate_size, @intCast(v.ple_emb_dim), cfg.ple_conv_kernel, true, nh.n_heads, forward_dataflow.FastWeightCaps.fromWeights(&weights, true));
        var sc_arena = try mc.ctx.createArena(@intCast(scratch_bytes));
        defer sc_arena.deinit();

        const state_dtype: qs.DType = if (cfg.gdn_state_f32) .float32 else .bfloat16;
        var states: [2][3]quickweights.GdnStateDvDk = undefined;
        var convs: [2][3]qs.Tensor = undefined;
        for (&states, &convs) |*st, *cv| {
            for (st) |*t| t.* = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, state_dtype) };
            for (cv) |*t| t.* = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        }
        var kv_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(CTX_WIN), 256 }, .bfloat16)};
        var kv_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(CTX_WIN), 256 }, .bfloat16)};
        var pool = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(CTX_WIN / 4), 128 }, .bfloat16)};
        var tail = [_]qs.Tensor{try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
        var tail_len = [_]u32{POS % 4};
        var blocks = [_]u32{POS / 4};
        const ple_rows: i32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple.ngram_size);
        var slot: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &states[0],
            .gdn_conv_states = &convs[0],
            .gdn_states_alt = &states[1],
            .gdn_conv_states_alt = &convs[1],
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kv_k,
            .kv_v_caches = &kv_v,
            .qsa_k_pools = &pool,
            .qsa_k_raw_tails = &tail,
            .qsa_k_tail_lens = &tail_len,
            .qsa_nb_cached = &blocks,
            .ple_conv_state = try s_arena.allocTensor(&.{ 1, ple_rows, 8192 }, .bfloat16),
            .ple_conv_valid = true,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = true,
            .kv_pos = POS,
            .logits_f32 = try s_arena.allocTensor(&.{ 1, @intCast(cfg.vocab_size) }, .float32),
        };
        var tel: telemetry_mod.CallTelemetry = .{};
        _ = try forward_dataflow.executeForwardStep(fc_dispatch.FcContext.runtimeOnly(&mc.ctx), &sc_arena, &weights, cfg, pack.route, .decode_batch, &.{7}, &slot, true, null, &nh, &tel);

        // `makeConfig`: layer 2 is a GDN layer without PLE, layer 3 has full attention.
        LaunchLog.expectLayer(pack.name, 2, pack.gdn) catch {
            wrong = true;
        };
        LaunchLog.expectLayer(pack.name, 3, pack.attn) catch {
            wrong = true;
        };

        // A step that checks drafted tokens: the MoE block, at the last row count with the rotation inside stage 2 and at
        // the first one without.
        for (pack.verify_moe) |verify| {
            var pk: [3]qs.Tensor = undefined;
            var pv: [3]qs.Tensor = undefined;
            var pg: [3]qs.Tensor = undefined;
            var conv_in: [3]qs.Tensor = undefined;
            for (&pk, &pv, &pg, &conv_in) |*k, *val, *g, *c| {
                k.* = try s_arena.allocTensor(&.{ 8, 16, 128 }, .float32);
                val.* = try s_arena.allocTensor(&.{ 8, 32, 128 }, .float32);
                g.* = try s_arena.allocTensor(&.{ 8, 32, 2 }, .float32);
                c.* = try s_arena.allocTensor(&.{ 11, 8192 }, .bfloat16);
            }
            var cand_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
            var cand_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
            var cand_kraw = [_]qs.Tensor{try s_arena.allocTensor(&.{ 8, 128 }, .bfloat16)};
            slot.verify_capture = .{
                .gdn_pk = &pk,
                .gdn_pv = &pv,
                .gdn_pg = &pg,
                .gdn_conv_in = &conv_in,
                .attn_cand_k = &cand_k,
                .attn_cand_v = &cand_v,
                .attn_cand_kraw = &cand_kraw,
                .ple_conv_cat = try s_arena.allocTensor(&.{ 1, ple_rows + 8, 8192 }, .bfloat16),
                .verify_h_stream = try s_arena.allocTensor(&.{ 66, 8192 }, .bfloat16),
                .has_verify_h_stream = true,
            };
            slot.logits_f32 = try s_arena.allocTensor(&.{ @intCast(verify.rows), @intCast(cfg.vocab_size) }, .float32);
            slot.kv_pos = POS;
            slot.ple_conv_valid = true;
            slot.ple_prev_valid = true;
            tail_len[0] = POS % 4;
            blocks[0] = POS / 4;
            const tokens = [_]u32{ 7, 8, 9, 10, 11 };
            LaunchLog.nextStep();
            _ = try forward_dataflow.executeForwardStep(fc_dispatch.FcContext.runtimeOnly(&mc.ctx), &sc_arena, &weights, cfg, pack.route, .tree_verify, tokens[0..verify.rows], &slot, true, null, &nh, &tel);
            for ([_]usize{ 2, 3 }) |index| LaunchLog.expectLayerEnd(pack.name, index, verify.want) catch {
                std.debug.print("in a step of {d} rows\n", .{verify.rows});
                wrong = true;
            };
        }
    }
    try std.testing.expect(!wrong);
}

test "served_capture: HINT4 unpack co-schedule grid_blocks per window across M=5121, 7169, 17786" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    _ = std.c.pthread_mutex_lock(&g_state_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_state_mu);

    const UnpackLaunch = struct {
        fn_name: []const u8,
        fc_len: u8,
        grid_x: u32,
        tg_x: u32,
    };
    const KEntry = struct {
        fn_name: []u8,
        fc_len: u8,
    };
    const Rec = struct {
        var k_entries: std.ArrayList(KEntry) = .empty;
        var unpacks: std.ArrayList(UnpackLaunch) = .empty;
        var cur_k: usize = 0;
        var rec_alloc: Allocator = undefined;

        fn reset(a: Allocator) void {
            for (k_entries.items) |ke| a.free(ke.fn_name);
            k_entries.deinit(a);
            k_entries = .empty;
            unpacks.deinit(a);
            unpacks = .empty;
            cur_k = 0;
            rec_alloc = a;
        }

        fn regKernel(fn_name_z: [:0]const u8, fc: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            const copy = rec_alloc.dupe(u8, fn_name_z) catch return qs.Error.OutOfMemory;
            const id = k_entries.items.len;
            k_entries.append(rec_alloc, .{ .fn_name = copy, .fc_len = @intCast(fc.len) }) catch {
                rec_alloc.free(copy);
                return qs.Error.OutOfMemory;
            };
            return .{
                .raw = @ptrFromInt(0x100000 + id),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = 0,
                .written_slots = null,
            };
        }

        fn kCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, fn_name_z: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return regKernel(fn_name_z, &.none);
        }
        fn kCompileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, fn_name_z: [:0]const u8, _: qs.MathMode, fc: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            return regKernel(fn_name_z, fc);
        }
        fn onSetKernel(_: *anyopaque, k: *anyopaque) void {
            const addr = @intFromPtr(k);
            cur_k = if (addr >= 0x100000) addr - 0x100000 else 0;
        }
        fn onLaunchBlocks(_: *anyopaque, grid: [3]u32, tg: [3]u32) void {
            const ke = k_entries.items[cur_k];
            if (std.mem.indexOf(u8, ke.fn_name, "unpack_g16") != null) {
                unpacks.append(rec_alloc, .{
                    .fn_name = ke.fn_name,
                    .fc_len = ke.fc_len,
                    .grid_x = grid[0],
                    .tg_x = tg[0],
                }) catch unreachable;
            }
        }
    };

    const makeAuditVt = struct {
        fn build() qs.backend.VTable {
            var vt = buildMockVTable();
            vt.kernelCompile = Rec.kCompile;
            vt.kernelCompileFc = Rec.kCompileFc;
            qs.backend.setTestEncoderHooksForTest(&vt, .{
                .encSetKernel = Rec.onSetKernel,
                .encLaunchBlocks = Rec.onLaunchBlocks,
            });
            return vt;
        }
    }.build;
    const audit_vt = makeAuditVt();

    const cases = [_]struct {
        m: usize,
        is_v2: bool,
        want_fn: []const u8,
        want_per_layer: []const u32,
    }{
        .{ .m = 5121, .is_v2 = false, .want_fn = "qs_fus__qwen4_hint4l_unpack_g16_u64", .want_per_layer = &.{ 40, 40 } },
        .{ .m = 5121, .is_v2 = true, .want_fn = "qs_fus__nax_int8_hint4v2_s16d16_unpack_g16_i8", .want_per_layer = &.{ 40, 80 } },
        .{ .m = 7169, .is_v2 = false, .want_fn = "qs_fus__qwen4_hint4l_unpack_g16_u64", .want_per_layer = &.{ 40, 40, 40 } },
        .{ .m = 7169, .is_v2 = true, .want_fn = "qs_fus__nax_int8_hint4v2_s16d16_unpack_g16_i8", .want_per_layer = &.{ 40, 80, 20 } },
        .{ .m = 17786, .is_v2 = false, .want_fn = "qs_fus__qwen4_hint4l_unpack_g16_u64", .want_per_layer = &.{ 40, 40, 40 } },
        .{ .m = 17786, .is_v2 = true, .want_fn = "qs_fus__nax_int8_hint4v2_s16d16_unpack_g16_i8", .want_per_layer = &.{ 40, 80, 20 } },
    };

    for (cases) |tc| {
        Rec.reset(alloc);
        defer Rec.reset(alloc);

        var state: CaptureState = .{ .allocator = alloc };
        defer state.allocs.deinit(alloc);
        g_state = &state;
        defer g_state = null;

        var info: qs.DeviceInfo = .{};
        const dev_raw = try audit_vt.deviceInitDefault(.{}, &info);
        const facts = try alloc.create(qs.DeviceFacts);
        defer {
            facts.ledger.deinit();
            alloc.destroy(facts);
        }
        var prof: qs.quickdevice.DeviceProfile = .{};
        try prof.setField(alloc, .page_size, 16384, .host);
        try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024 * 1024, .host);
        try prof.setField(alloc, .recommended_working_set_bytes, 96 * 1024 * 1024 * 1024, .host);
        try prof.setField(alloc, .total_memory_bytes, 512 * 1024 * 1024 * 1024, .host);
        try prof.setField(alloc, .unified_memory, true, .host);
        facts.* = .{
            .join_key_buf = @splat(0),
            .join_key_len = 0,
            .profile = prof,
            .ledger = qs.MemoryLedger.init(256 * 1024 * 1024 * 1024),
            .is_test = false,
        };
        const dev: qs.Device = .{
            .vt = &audit_vt,
            .raw = dev_raw,
            .info = info,
            .env = try qs.config.snapshot(),
            .facts = facts,
        };
        const stream = try dev.createStream();
        var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, stream);
        defer ctx.deinit();

        const ctx_win: u32 = 32768;
        const v: SyntheticVariant = .{
            .active_route = .hint8,
            .expert_kind = .hint4l,
            .joined = true,
            .ple_format = if (tc.is_v2) .hint4v2_s16d16 else .hint4xl_g16_m8,
            .ple_emb_dim = 1024,
            .ms = &.{tc.m},
            .kv_positions = &.{0},
        };
        var cfg = makeConfig();
        cfg.gdn_state_f32 = config.gdnStateF32ForTrunk(.hint8);
        cfg.hint8.expert_format = if (tc.is_v2) .hint4v2_s16d16 else .hint4l_g16;
        cfg.hint8.is_hint4l_experts = true;

        const ple_nh = try ple_hash.NgramHash.init(
            cfg.vocab_size,
            cfg.ple.ngram_size,
            cfg.ple.heads_per_ngram,
            cfg.ple.ngram_vocab_size_base,
            cfg.ple.divisible_by,
            cfg.ple.seed,
            0,
            cfg.ngram_eos,
        );

        var w_arena = try ctx.createArena(8 * 1024 * 1024 * 1024);
        defer w_arena.deinit();
        var s_arena = try ctx.createArena(4 * 1024 * 1024 * 1024);
        defer s_arena.deinit();

        var weights = try buildSyntheticWeights(alloc, &w_arena, cfg, v);
        defer weights.deinit();
        if (tc.is_v2) {
            const E: i32 = @intCast(cfg.num_experts);
            const H: i32 = @intCast(cfg.hidden_size);
            const IMOE: i32 = @intCast(cfg.moe_intermediate_size);
            const v2_exp: model_weights.RoutedExpertsTensor = .{ .hint_v2 = .{
                .format = .hint4v2_s16d16,
                .gu_w = try w_arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 2) }, .uint8),
                .gu_m = try w_arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 16) }, .uint8),
                .gu_s = try w_arena.allocTensor(&.{ E, @divExact(H, 256), 2 * IMOE }, .float32),
                .gu_s_enb = try w_arena.allocTensor(&.{ E, 2 * IMOE, @divExact(H, 256) }, .float32),
                .dn_w = try w_arena.allocTensor(&.{ E, H, @divExact(IMOE, 2) }, .uint8),
                .dn_m = try w_arena.allocTensor(&.{ E, H, @divExact(IMOE, 16) }, .uint8),
                .dn_s = try w_arena.allocTensor(&.{ E, @divExact(IMOE, 256), H }, .float32),
                .dn_s_enb = try w_arena.allocTensor(&.{ E, H, @divExact(IMOE, 256) }, .float32),
            } };
            for (weights.layers) |*ly| ly.moe.experts = v2_exp;
        }

        const scratch_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(
            cfg,
            .hint8,
            ctx_win,
            18432,
            64,
            32,
            16,
            128,
            cfg.shared_expert_intermediate_size,
            @intCast(v.ple_emb_dim),
            cfg.ple_conv_kernel,
            true,
            ple_nh.n_heads,
            forward_dataflow.FastWeightCaps.fromWeights(&weights, true),
        );
        var sc_arena = try ctx.createArena(@intCast(scratch_bytes));
        defer sc_arena.deinit();

        const gdn_dt: qs.DType = if (cfg.gdn_state_f32) .float32 else .bfloat16;
        var gdn_states: [3]quickweights.GdnStateDvDk = undefined;
        var gdn_convs: [3]qs.Tensor = undefined;
        var gdn_states_alt: [3]quickweights.GdnStateDvDk = undefined;
        var gdn_convs_alt: [3]qs.Tensor = undefined;
        for (0..3) |i| {
            gdn_states[i] = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, gdn_dt) };
            gdn_convs[i] = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
            gdn_states_alt[i] = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, gdn_dt) };
            gdn_convs_alt[i] = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        }
        var kvk = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
        var kvv = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
        var qsa_kp = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16)};
        var qsa_kt = [_]qs.Tensor{try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
        var qsa_tl = [_]u32{0};
        var qsa_nb = [_]u32{0};
        const ple_st_len: i32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple.ngram_size);
        const ple_cs = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16);
        const logits = try s_arena.allocTensor(&.{ 1, @intCast(cfg.vocab_size) }, .float32);

        const tok_buf = try alloc.alloc(u32, tc.m);
        defer alloc.free(tok_buf);
        for (tok_buf, 0..) |*t, i| t.* = @intCast((i * 17 + 3) % 1024);

        var slot: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &gdn_states,
            .gdn_conv_states = &gdn_convs,
            .gdn_states_alt = &gdn_states_alt,
            .gdn_conv_states_alt = &gdn_convs_alt,
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kvk,
            .kv_v_caches = &kvv,
            .qsa_k_pools = &qsa_kp,
            .qsa_k_raw_tails = &qsa_kt,
            .qsa_k_tail_lens = &qsa_tl,
            .qsa_nb_cached = &qsa_nb,
            .ple_conv_state = ple_cs,
            .ple_conv_valid = false,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = false,
            .kv_pos = 0,
            .logits_f32 = logits,
        };
        var tel: telemetry_mod.CallTelemetry = .{};
        _ = try forward_dataflow.executeForwardStep(
            fc_dispatch.FcContext.runtimeOnly(&ctx),
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            .prefill,
            tok_buf,
            &slot,
            true,
            null,
            &ple_nh,
            &tel,
        );

        const fmt: turbonax_nax_int8.HintPromptFormat = if (tc.is_v2) .hint4v2_s16d16 else .hint4l;
        const win_seq = [_]forward_dataflow.Hint4UnpackWindow{
            .win1_oproj_gu_half0,
            .win2_router_shared_gu_half1,
            .win3_s1_dn_full,
        };
        try std.testing.expectEqual(4 * tc.want_per_layer.len, Rec.unpacks.items.len);
        for (Rec.unpacks.items, 0..) |u, idx| {
            const slot_in_layer = idx % tc.want_per_layer.len;
            const want_policy = forward_dataflow.hint4UnpackCoschedBlocks(win_seq[slot_in_layer], fmt);
            try std.testing.expectEqualStrings(tc.want_fn, u.fn_name);
            try std.testing.expectEqual(@as(u8, 0), u.fc_len);
            try std.testing.expectEqual(@as(u32, 256), u.tg_x);
            try std.testing.expectEqual(tc.want_per_layer[slot_in_layer], want_policy);
            try std.testing.expectEqual(want_policy, u.grid_x);
        }
    }
}

test "served_capture (#423): continuation prefill M >= 64 uses fused PleGateNormConvAddV2 with ping-pong state" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    _ = std.c.pthread_mutex_lock(&g_state_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_state_mu);

    var names_arena = std.heap.ArenaAllocator.init(alloc);
    defer names_arena.deinit();
    const vt = LaunchLog.vtable();
    LaunchLog.reset(names_arena.allocator());
    var state: CaptureState = .{ .allocator = alloc };
    defer state.allocs.deinit(alloc);
    g_state = &state;
    defer g_state = null;
    var mc = try makeMockContextOn(&vt, alloc, null);
    defer {
        mc.ctx.deinit();
        mc.owned_facts.?.ledger.deinit();
        alloc.destroy(mc.owned_facts.?);
    }

    const CTX_WIN: u32 = 4096;
    const v: SyntheticVariant = .{
        .active_route = .hint8,
        .expert_kind = .hint4l,
        .joined = true,
        .quant_gate = false,
        .ple_format = .hint4v2_s16d16,
        .ple_emb_dim = 2048,
        .ms = &.{128},
        .kv_positions = &.{128},
    };
    var cfg = makeConfig();
    cfg.gdn_state_f32 = true;
    cfg.ple.heads_per_ngram = 8;
    const nh = try ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);

    var w_arena = try mc.ctx.createArena(8 * 1024 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try mc.ctx.createArena(1024 * 1024 * 1024);
    defer s_arena.deinit();
    var weights = try buildSyntheticWeights(alloc, &w_arena, cfg, v);
    defer weights.deinit();

    const scratch_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(cfg, .hint8, CTX_WIN, 256, 64, 32, 16, 128, cfg.shared_expert_intermediate_size, @intCast(v.ple_emb_dim), cfg.ple_conv_kernel, true, nh.n_heads, forward_dataflow.FastWeightCaps.fromWeights(&weights, true));
    var sc_arena = try mc.ctx.createArena(@intCast(scratch_bytes));
    defer sc_arena.deinit();

    var states: [2][3]quickweights.GdnStateDvDk = undefined;
    var convs: [2][3]qs.Tensor = undefined;
    for (&states, &convs) |*st, *cv| {
        for (st) |*t| t.* = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, .float32) };
        for (cv) |*t| t.* = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    }
    var kv_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(CTX_WIN), 256 }, .bfloat16)};
    var kv_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(CTX_WIN), 256 }, .bfloat16)};
    var pool = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(CTX_WIN / 4), 128 }, .bfloat16)};
    var tail = [_]qs.Tensor{try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
    var tail_len = [_]u32{0};
    var blocks = [_]u32{32};
    const ple_rows: i32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple.ngram_size);
    const ple_cs0 = try s_arena.allocTensor(&.{ 1, ple_rows, 8192 }, .bfloat16);
    const ple_cs1 = try s_arena.allocTensor(&.{ 1, ple_rows, 8192 }, .bfloat16);
    const logits = try s_arena.allocTensor(&.{ 1, @intCast(cfg.vocab_size) }, .float32);
    var toks: [128]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % 1024);

    // Continuation chunks at M=64 and M=128 with and without `ple_conv_state_alt`.
    for ([_]struct { m: usize, with_alt: bool }{
        .{ .m = 128, .with_alt = true },
        .{ .m = 128, .with_alt = false },
        .{ .m = 64, .with_alt = true },
    }) |tc| {
        LaunchLog.nextStep();
        var slot: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &states[0],
            .gdn_conv_states = &convs[0],
            .gdn_states_alt = &states[1],
            .gdn_conv_states_alt = &convs[1],
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kv_k,
            .kv_v_caches = &kv_v,
            .qsa_k_pools = &pool,
            .qsa_k_raw_tails = &tail,
            .qsa_k_tail_lens = &tail_len,
            .qsa_nb_cached = &blocks,
            .ple_conv_state = ple_cs0,
            .ple_conv_state_alt = if (tc.with_alt) ple_cs1 else null,
            .ple_conv_buf_idx = 0,
            .ple_conv_valid = true,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = true,
            .kv_pos = 128,
            .logits_f32 = logits,
        };
        var tel: telemetry_mod.CallTelemetry = .{};
        _ = try forward_dataflow.executeForwardStep(
            fc_dispatch.FcContext.runtimeOnly(&mc.ctx),
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            .prefill,
            toks[0..tc.m],
            &slot,
            false,
            null,
            &nh,
            &tel,
        );
        var saw_v2_write = false;
        var saw_slow_ple = false;
        for (LaunchLog.steps.items) |step| {
            const name = if (step.len > 0 and step[0] == '+') step[1..] else step;
            if (std.mem.eql(u8, name, "ple_gate_norm_conv_add_v2_write_bf16")) saw_v2_write = true;
            if (std.mem.eql(u8, name, "ple_conv_bf16") or
                std.mem.eql(u8, name, "ple_gate_sig_bf16") or
                std.mem.eql(u8, name, "ple_gate_norm_joined_bf16") or
                std.mem.eql(u8, name, "ple_dilated_conv_add_bf16"))
            {
                saw_slow_ple = true;
            }
        }
        try std.testing.expect(saw_v2_write);
        try std.testing.expect(!saw_slow_ple);
        try std.testing.expect(slot.ple_conv_valid);
        try std.testing.expectEqual(@as(u1, if (tc.with_alt) 1 else 0), slot.ple_conv_buf_idx);
    }

    // 2-piece prompt (`128 + 5`): chunk 0 (M=128) runs V2 cold direct-write; trailing piece
    // (M=5 < 9) runs `can_ple_joined` (`ple_gate_norm_joined_bf16` + `ple_dilated_conv_add_bf16`)
    // with ping-pong state handoff, never falling back to `ple_conv_bf16` / `ple_gate_sig_bf16`.
    {
        var slot: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &states[0],
            .gdn_conv_states = &convs[0],
            .gdn_states_alt = &states[1],
            .gdn_conv_states_alt = &convs[1],
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kv_k,
            .kv_v_caches = &kv_v,
            .qsa_k_pools = &pool,
            .qsa_k_raw_tails = &tail,
            .qsa_k_tail_lens = &tail_len,
            .qsa_nb_cached = &blocks,
            .ple_conv_state = ple_cs0,
            .ple_conv_state_alt = ple_cs1,
            .ple_conv_buf_idx = 0,
            .ple_conv_valid = false,
            .ple_prev_toks = @splat(0),
            .ple_prev_valid = false,
            .kv_pos = 0,
            .logits_f32 = logits,
        };
        var tel: telemetry_mod.CallTelemetry = .{};

        LaunchLog.nextStep();
        _ = try forward_dataflow.executeForwardStep(
            fc_dispatch.FcContext.runtimeOnly(&mc.ctx),
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            .prefill,
            toks[0..128],
            &slot,
            false,
            null,
            &nh,
            &tel,
        );
        var saw_c0_v2 = false;
        for (LaunchLog.steps.items) |step| {
            const name = if (step.len > 0 and step[0] == '+') step[1..] else step;
            if (std.mem.eql(u8, name, "ple_gate_norm_conv_add_v2_write_bf16")) saw_c0_v2 = true;
        }
        try std.testing.expect(saw_c0_v2);
        try std.testing.expect(slot.ple_conv_valid);
        try std.testing.expectEqual(@as(u1, 0), slot.ple_conv_buf_idx);

        LaunchLog.nextStep();
        _ = try forward_dataflow.executeForwardStep(
            fc_dispatch.FcContext.runtimeOnly(&mc.ctx),
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            .prefill,
            toks[0..5],
            &slot,
            true,
            null,
            &nh,
            &tel,
        );
        var saw_c1_joined = false;
        var saw_c1_dilated = false;
        var saw_c1_v2 = false;
        var saw_c1_slow = false;
        for (LaunchLog.steps.items) |step| {
            const name = if (step.len > 0 and step[0] == '+') step[1..] else step;
            if (std.mem.eql(u8, name, "ple_gate_norm_joined_bf16")) saw_c1_joined = true;
            if (std.mem.eql(u8, name, "ple_dilated_conv_add_bf16")) saw_c1_dilated = true;
            if (std.mem.eql(u8, name, "ple_gate_norm_conv_add_v2_write_bf16") or
                std.mem.eql(u8, name, "ple_gate_norm_conv_add_v2_bf16"))
            {
                saw_c1_v2 = true;
            }
            if (std.mem.eql(u8, name, "ple_conv_bf16") or std.mem.eql(u8, name, "ple_gate_sig_bf16")) {
                saw_c1_slow = true;
            }
        }
        try std.testing.expect(saw_c1_joined);
        try std.testing.expect(saw_c1_dilated);
        try std.testing.expect(!saw_c1_v2);
        try std.testing.expect(!saw_c1_slow);
        try std.testing.expect(slot.ple_conv_valid);
        try std.testing.expectEqual(@as(u1, 1), slot.ple_conv_buf_idx);
    }
}

test "served_capture: GROUP_HC=1 at 17 rows accepts canonical [4, 2048] hc_norm and fails closed on raw 1D [8192]" {
    if (comptime builtin.os.tag != .macos) return;
    const alloc = std.testing.allocator;
    _ = std.c.pthread_mutex_lock(&g_state_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_state_mu);

    var state: CaptureState = .{ .allocator = alloc };
    defer state.allocs.deinit(alloc);
    g_state = &state;
    defer g_state = null;
    var mc = try makeMockContext(alloc, null);
    defer {
        mc.ctx.deinit();
        if (mc.owned_facts) |of| {
            of.ledger.deinit();
            alloc.destroy(of);
        }
    }

    const CTX_WIN: u32 = 4096;
    const v: SyntheticVariant = .{
        .active_route = .hint8,
        .expert_kind = .hint4l,
        .joined = true,
        .quant_gate = false,
        .ple_format = .hint4v2_s16d16,
        .ple_emb_dim = 2048,
        .ms = &.{16},
        .kv_positions = &.{1},
    };
    var cfg = makeConfig();
    cfg.ple.heads_per_ngram = 8;
    const nh = try ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);

    var w_arena = try mc.ctx.createArena(8 * 1024 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try mc.ctx.createArena(1024 * 1024 * 1024);
    defer s_arena.deinit();
    var weights = try buildSyntheticWeights(alloc, &w_arena, cfg, v);
    defer weights.deinit();
    weights.group_hc = true;

    const scratch_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(cfg, .hint8, CTX_WIN, 256, 32, 32, 16, 128, cfg.shared_expert_intermediate_size, @intCast(v.ple_emb_dim), cfg.ple_conv_kernel, true, nh.n_heads, forward_dataflow.FastWeightCaps.fromWeights(&weights, true));
    var sc_arena = try mc.ctx.createArena(@intCast(scratch_bytes));
    defer sc_arena.deinit();

    var states: [2][3]quickweights.GdnStateDvDk = undefined;
    var convs: [2][3]qs.Tensor = undefined;
    for (&states, &convs) |*st, *cv| {
        for (st) |*t| t.* = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
        for (cv) |*t| t.* = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    }
    var kv_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(CTX_WIN), 256 }, .bfloat16)};
    var kv_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(CTX_WIN), 256 }, .bfloat16)};
    var pool = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(CTX_WIN / 4), 128 }, .bfloat16)};
    var tail = [_]qs.Tensor{try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
    var tail_len = [_]u32{1};
    var blocks = [_]u32{0};
    const ple_st_len: i32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple.ngram_size);
    const first: forward_dataflow.SlotDataflowState = .{
        .gdn_states = &states[0],
        .gdn_conv_states = &convs[0],
        .gdn_states_alt = &states[1],
        .gdn_conv_states_alt = &convs[1],
        .gdn_buf_idx = @splat(0),
        .kv_k_caches = &kv_k,
        .kv_v_caches = &kv_v,
        .qsa_k_pools = &pool,
        .qsa_k_raw_tails = &tail,
        .qsa_k_tail_lens = &tail_len,
        .qsa_nb_cached = &blocks,
        .ple_conv_state = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16),
        .ple_conv_state_alt = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16),
        .ple_conv_valid = true,
        .ple_prev_toks = @splat(1),
        .ple_prev_valid = true,
        .kv_pos = 1,
        .logits_f32 = try s_arena.allocTensor(&.{ 32, @intCast(cfg.vocab_size) }, .float32),
    };

    try driveGroupStep(alloc, &mc.ctx, &sc_arena, &weights, cfg, .hint8, &first, &nh, 16, .int8, false, step_kernels.SpeedBorders.default);
    try driveGroupStep(alloc, &mc.ctx, &sc_arena, &weights, cfg, .hint8, &first, &nh, 17, .int8, false, step_kernels.SpeedBorders.default);

    // Uncanonicalized 1D [8192] hc_norm must fail closed once loader canonicalization (#500) owns the shape.
    const norm_1d = try w_arena.allocTensor(&.{8192}, .bfloat16);
    weights.layers[0].hc_attn.hc_norm = norm_1d;
    try std.testing.expectError(error.InvalidShape, driveGroupStep(alloc, &mc.ctx, &sc_arena, &weights, cfg, .hint8, &first, &nh, 17, .int8, false, step_kernels.SpeedBorders.default));
}
