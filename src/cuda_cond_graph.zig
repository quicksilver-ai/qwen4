// SPDX-License-Identifier: Apache-2.0
//! CUDA 12.4 Conditional Graph builder & runner for zero-bubble MTP speculative chains.
//!
//! Captures `[round_catchup + draft_0 + cond_0] -> IF h1 [step_1 + cond_1] -> ... -> IF h_{K-1} [step_{K-1}]`
//! into ONE `CUgraphExec` via `libcuda.so.1` (`cuGraphConditionalHandleCreate`, `cuGraphAddNode`,
//! `cuStreamBeginCaptureToGraph`). Eliminates all intra-MTP host-GPU round-trips while skipping
//! unused chain steps on device with 0-ULP bit-identical `DraftCumAdapt` arithmetic.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const cuda = qs.backend.cuda;
const basalt_cubin = @import("shared/basalt_cubin.zig");

pub const CUresult = c_int;
pub const CUdevice = c_int;
pub const CUcontext = ?*anyopaque;
pub const CUstream = ?*anyopaque;
pub const CUevent = ?*anyopaque;
pub const CUmodule = ?*anyopaque;
pub const CUfunction = ?*anyopaque;
pub const CUgraph = ?*anyopaque;
pub const CUgraphNode = ?*anyopaque;
pub const CUgraphExec = ?*anyopaque;
pub const CUgraphConditionalHandle = u64;

const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;
const CU_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY: u64 = 8;
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: u32 = 4;
const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 6;
const CU_GRAPH_NODE_TYPE_CONDITIONAL: u32 = 13;
const CU_GRAPH_COND_TYPE_IF: u32 = 0;
const CU_GRAPH_COND_ASSIGN_DEFAULT: c_uint = 1;

const CUlaunchAttribute = extern struct {
    id: u32 = 0,
    _pad: u32 = 0,
    value: [64]u8 = @splat(0),
};

const CUlaunchConfig = extern struct {
    grid_x: u32 = 1,
    grid_y: u32 = 1,
    grid_z: u32 = 1,
    block_x: u32 = 1,
    block_y: u32 = 1,
    block_z: u32 = 1,
    shared_mem_bytes: u32 = 0,
    _pad0: u32 = 0,
    h_stream: CUstream = null,
    attrs: ?[*]CUlaunchAttribute = null,
    num_attrs: u32 = 0,
    _pad1: u32 = 0,
};

const CUgraphConditionalNodeParams = extern struct {
    handle: CUgraphConditionalHandle = 0,
    type: u32 = CU_GRAPH_COND_TYPE_IF,
    size: u32 = 1,
    ph_graph_out: ?*CUgraph = null,
    ctx: CUcontext = null,
};

const CUgraphNodeParams = extern struct {
    type: u32 = CU_GRAPH_NODE_TYPE_CONDITIONAL,
    reserved0: [3]u32 = .{ 0, 0, 0 },
    conditional: CUgraphConditionalNodeParams = .{},
    pad: [208]u8 = @splat(0),
};

comptime {
    std.debug.assert(@sizeOf(CUlaunchAttribute) == 72);
    std.debug.assert(@offsetOf(CUlaunchAttribute, "value") == 8);
    std.debug.assert(@sizeOf(CUlaunchConfig) == 56);
    std.debug.assert(@offsetOf(CUlaunchConfig, "h_stream") == 32);
    std.debug.assert(@offsetOf(CUlaunchConfig, "attrs") == 40);
    std.debug.assert(@offsetOf(CUlaunchConfig, "num_attrs") == 48);
    std.debug.assert(@sizeOf(CUgraphConditionalNodeParams) == 32);
    std.debug.assert(@offsetOf(CUgraphConditionalNodeParams, "ph_graph_out") == 16);
    std.debug.assert(@offsetOf(CUgraphConditionalNodeParams, "ctx") == 24);
    std.debug.assert(@sizeOf(CUgraphNodeParams) == 256);
    std.debug.assert(@offsetOf(CUgraphNodeParams, "conditional") == 16);
}

const DriverApi = struct {
    cuDeviceGetByPCIBusId: *const fn (*CUdevice, [*:0]const u8) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease_v2: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxPushCurrent_v2: *const fn (CUcontext) callconv(.c) CUresult,
    cuCtxPopCurrent_v2: *const fn (*CUcontext) callconv(.c) CUresult,
    cuCtxGetStreamPriorityRange: *const fn (*c_int, *c_int) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*CUstream, c_uint) callconv(.c) CUresult,
    cuStreamCreateWithPriority: *const fn (*CUstream, c_uint, c_int) callconv(.c) CUresult,
    cuStreamDestroy_v2: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamQuery: *const fn (CUstream) callconv(.c) CUresult,
    cuEventCreate: *const fn (*CUevent, c_uint) callconv(.c) CUresult,
    cuEventDestroy_v2: *const fn (CUevent) callconv(.c) CUresult,
    cuEventRecord: *const fn (CUevent, CUstream) callconv(.c) CUresult,
    cuStreamWaitEvent: *const fn (CUstream, CUevent, c_uint) callconv(.c) CUresult,
    cuModuleLoadData: *const fn (*CUmodule, *const anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuFuncSetAttribute: *const fn (CUfunction, c_int, c_int) callconv(.c) CUresult,
    cuLaunchKernelEx: *const fn (*const CUlaunchConfig, CUfunction, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGraphCreate: *const fn (*CUgraph, c_uint) callconv(.c) CUresult,
    cuGraphDestroy: *const fn (CUgraph) callconv(.c) CUresult,
    cuGraphConditionalHandleCreate: *const fn (*CUgraphConditionalHandle, CUgraph, CUcontext, c_uint, c_uint) callconv(.c) CUresult,
    cuGraphAddChildGraphNode: *const fn (*CUgraphNode, CUgraph, ?[*]const CUgraphNode, usize, CUgraph) callconv(.c) CUresult,
    cuGraphAddNode_v2: *const fn (*CUgraphNode, CUgraph, ?[*]const CUgraphNode, ?*const anyopaque, usize, *CUgraphNodeParams) callconv(.c) CUresult,
    cuStreamBeginCapture_v2: *const fn (CUstream, c_uint) callconv(.c) CUresult,
    cuStreamBeginCaptureToGraph: *const fn (CUstream, CUgraph, ?[*]const CUgraphNode, ?*const anyopaque, usize, c_uint) callconv(.c) CUresult,
    cuStreamEndCapture: *const fn (CUstream, *CUgraph) callconv(.c) CUresult,
    cuGraphInstantiateWithFlags: *const fn (*CUgraphExec, CUgraph, u64) callconv(.c) CUresult,
    cuGraphUpload: *const fn (CUgraphExec, CUstream) callconv(.c) CUresult,
    cuGraphLaunch: *const fn (CUgraphExec, CUstream) callconv(.c) CUresult,
    cuGraphExecDestroy: *const fn (CUgraphExec) callconv(.c) CUresult,

    var mu: std.atomic.Mutex = .unlocked;
    var loaded: u8 = 0; // 0 = unloaded, 1 = ok, 2 = unavailable
    var api: DriverApi = undefined;

    fn get() ?*const DriverApi {
        while (!mu.tryLock()) std.atomic.spinLoopHint();
        defer mu.unlock();
        if (loaded == 1) return &api;
        if (loaded == 2) return null;
        var lib = std.DynLib.open("libcuda.so.1") catch {
            loaded = 2;
            return null;
        };
        inline for (comptime std.meta.fieldNames(DriverApi)) |name| {
            @field(api, name) = lib.lookup(@FieldType(DriverApi, name), name) orelse {
                lib.close();
                loaded = 2;
                return null;
            };
        }
        // Keep libcuda.so.1 resident for process lifetime.
        loaded = 1;
        return &api;
    }
};

pub const RawKernel = struct {
    func: CUfunction,
    pdl: bool = false,
    cluster_dim: [3]u32 = .{ 0, 0, 0 },
    max_shared_set: u32 = 0,
};

pub const MAX_ARGS: usize = 24;

pub const RecordedCmd = struct {
    pipe_raw: ?*anyopaque,
    grid: [3]u32,
    tg: [3]u32,
    shared: u32,
    argc: u8,
    arg_offs: [MAX_ARGS]u32 = @splat(0),
    arg_lens: [MAX_ARGS]u16 = @splat(0),
};

/// Lightweight command recorder attached to `MtpEnc` or `HintEnc` during conditional-graph capture.
pub const Recorder = struct {
    alloc: Allocator,
    cmds: std.ArrayListUnmanaged(RecordedCmd) = .empty,
    bytes: std.ArrayListUnmanaged(u8) = .empty,
    cur_pipe: ?*anyopaque = null,
    cur_shared: u32 = 0,
    cur_argc: u8 = 0,
    cur_offs: [MAX_ARGS]u32 = @splat(0),
    cur_lens: [MAX_ARGS]u16 = @splat(0),

    pub fn init(alloc: Allocator) Recorder {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *Recorder) void {
        self.cmds.deinit(self.alloc);
        self.bytes.deinit(self.alloc);
    }

    pub fn reset(self: *Recorder) void {
        self.cmds.clearRetainingCapacity();
        self.bytes.clearRetainingCapacity();
        self.cur_pipe = null;
        self.cur_shared = 0;
        self.cur_argc = 0;
    }

    pub fn cmdCount(self: *const Recorder) usize {
        return self.cmds.items.len;
    }

    pub fn bind(self: *Recorder, pipe: qs.Pipeline) void {
        self.cur_pipe = pipe.raw;
        self.cur_shared = 0;
        self.cur_argc = 0;
        @memset(&self.cur_lens, 0);
    }

    pub fn setArgValue(self: *Recorder, comptime T: type, val_ptr: *const T, slot: u32) Allocator.Error!void {
        const raw_bytes = std.mem.asBytes(val_ptr);
        if (slot >= MAX_ARGS) return;
        const aligned_len = (self.bytes.items.len + 7) & ~@as(usize, 7);
        if (aligned_len > self.bytes.items.len) {
            try self.bytes.appendNTimes(self.alloc, 0, aligned_len - self.bytes.items.len);
        }
        const off: u32 = @intCast(self.bytes.items.len);
        try self.bytes.appendSlice(self.alloc, raw_bytes);
        self.cur_offs[slot] = off;
        self.cur_lens[slot] = @intCast(raw_bytes.len);
        if (@as(u8, @intCast(slot + 1)) > self.cur_argc) {
            self.cur_argc = @intCast(slot + 1);
        }
    }

    pub fn setShared(self: *Recorder, n: usize) void {
        self.cur_shared = @intCast(n);
    }

    pub fn launch(self: *Recorder, grid: [3]u32, tg: [3]u32) Allocator.Error!void {
        try self.cmds.append(self.alloc, .{
            .pipe_raw = self.cur_pipe,
            .grid = grid,
            .tg = tg,
            .shared = self.cur_shared,
            .argc = self.cur_argc,
            .arg_offs = self.cur_offs,
            .arg_lens = self.cur_lens,
        });
        self.cur_shared = 0;
    }
};

pub const MAX_LANES: usize = @max(cuda.MAX_GRAPH_LANES, 4);

pub const CondGraphRunner = struct {
    alloc: Allocator,
    api: *const DriverApi,
    cu_dev: CUdevice,
    ctx: CUcontext,
    run_stream: CUstream,
    commit_stream: CUstream,
    cap_stream: CUstream,
    side_streams: [MAX_LANES]CUstream = @splat(null),
    fork_ev: CUevent,
    join_evs: [MAX_LANES]CUevent = @splat(null),
    extra_evs: [MAX_LANES]CUevent = @splat(null),
    done_ev: CUevent,
    step_ev: CUevent,
    commit_ev: CUevent,
    modules: std.StringHashMapUnmanaged(CUmodule) = .empty,
    kernels: std.AutoHashMapUnmanaged(usize, RawKernel) = .empty,
    busy: bool = false,
    commit_busy: bool = false,

    pub fn init(alloc: Allocator, dev: qs.Device) !?CondGraphRunner {
        const api = DriverApi.get() orelse return null;
        const pci = dev.info.pci_bus_id_buf[0..dev.info.pci_bus_id_len];
        if (pci.len == 0 or pci.len >= 64) return null;
        var pci_z: [64:0]u8 = @splat(0);
        @memcpy(pci_z[0..pci.len], pci);
        pci_z[pci.len] = 0;

        var cu_dev: CUdevice = -1;
        if (api.cuDeviceGetByPCIBusId(&cu_dev, @ptrCast(&pci_z)) != 0 or cu_dev < 0) return null;
        var ctx: CUcontext = null;
        if (api.cuDevicePrimaryCtxRetain(&ctx, cu_dev) != 0 or ctx == null) return null;
        errdefer _ = api.cuDevicePrimaryCtxRelease_v2(cu_dev);

        if (api.cuCtxPushCurrent_v2(ctx) != 0) return null;
        defer {
            var popped: CUcontext = null;
            _ = api.cuCtxPopCurrent_v2(&popped);
        }

        var run_s: CUstream = null;
        var commit_s: CUstream = null;
        var cap_s: CUstream = null;
        if (api.cuStreamCreate(&run_s, CU_STREAM_NON_BLOCKING) != 0) return null;
        errdefer _ = api.cuStreamDestroy_v2(run_s);
        if (api.cuStreamCreate(&commit_s, CU_STREAM_NON_BLOCKING) != 0) return null;
        errdefer _ = api.cuStreamDestroy_v2(commit_s);
        if (api.cuStreamCreate(&cap_s, CU_STREAM_NON_BLOCKING) != 0) return null;
        errdefer _ = api.cuStreamDestroy_v2(cap_s);

        var fork_ev: CUevent = null;
        var done_ev: CUevent = null;
        var step_ev: CUevent = null;
        var commit_ev: CUevent = null;
        if (api.cuEventCreate(&fork_ev, CU_EVENT_DISABLE_TIMING) != 0) return null;
        errdefer _ = api.cuEventDestroy_v2(fork_ev);
        if (api.cuEventCreate(&done_ev, CU_EVENT_DISABLE_TIMING) != 0) return null;
        errdefer _ = api.cuEventDestroy_v2(done_ev);
        if (api.cuEventCreate(&step_ev, CU_EVENT_DISABLE_TIMING) != 0) return null;
        errdefer _ = api.cuEventDestroy_v2(step_ev);
        if (api.cuEventCreate(&commit_ev, CU_EVENT_DISABLE_TIMING) != 0) return null;
        errdefer _ = api.cuEventDestroy_v2(commit_ev);

        var side_streams: [MAX_LANES]CUstream = @splat(null);
        var join_evs: [MAX_LANES]CUevent = @splat(null);
        var extra_evs: [MAX_LANES]CUevent = @splat(null);
        errdefer {
            for (side_streams) |s| if (s != null) {
                _ = api.cuStreamDestroy_v2(s);
            };
            for (join_evs) |e| if (e != null) {
                _ = api.cuEventDestroy_v2(e);
            };
            for (extra_evs) |e| if (e != null) {
                _ = api.cuEventDestroy_v2(e);
            };
        }
        var least_prio: c_int = 0;
        var greatest_prio: c_int = 0;
        _ = api.cuCtxGetStreamPriorityRange(&least_prio, &greatest_prio);
        for (0..MAX_LANES) |i| {
            if (api.cuStreamCreateWithPriority(&side_streams[i], CU_STREAM_NON_BLOCKING, greatest_prio) != 0) return null;
            if (api.cuEventCreate(&join_evs[i], CU_EVENT_DISABLE_TIMING) != 0) return null;
            if (api.cuEventCreate(&extra_evs[i], CU_EVENT_DISABLE_TIMING) != 0) return null;
        }

        return .{
            .alloc = alloc,
            .api = api,
            .cu_dev = cu_dev,
            .ctx = ctx,
            .run_stream = run_s,
            .commit_stream = commit_s,
            .cap_stream = cap_s,
            .side_streams = side_streams,
            .fork_ev = fork_ev,
            .join_evs = join_evs,
            .extra_evs = extra_evs,
            .done_ev = done_ev,
            .step_ev = step_ev,
            .commit_ev = commit_ev,
        };
    }

    pub fn deinit(self: *CondGraphRunner) void {
        if (self.api.cuCtxPushCurrent_v2(self.ctx) == 0) {
            _ = self.api.cuStreamSynchronize(self.run_stream);
            _ = self.api.cuStreamSynchronize(self.commit_stream);
            _ = self.api.cuStreamSynchronize(self.cap_stream);
            var it = self.modules.iterator();
            while (it.next()) |e| {
                _ = self.api.cuModuleUnload(e.value_ptr.*);
                self.alloc.free(e.key_ptr.*);
            }
            for (self.side_streams) |s| if (s != null) {
                _ = self.api.cuStreamDestroy_v2(s);
            };
            for (self.join_evs) |e| if (e != null) {
                _ = self.api.cuEventDestroy_v2(e);
            };
            for (self.extra_evs) |e| if (e != null) {
                _ = self.api.cuEventDestroy_v2(e);
            };
            _ = self.api.cuEventDestroy_v2(self.commit_ev);
            _ = self.api.cuEventDestroy_v2(self.step_ev);
            _ = self.api.cuEventDestroy_v2(self.done_ev);
            _ = self.api.cuEventDestroy_v2(self.fork_ev);
            _ = self.api.cuStreamDestroy_v2(self.cap_stream);
            _ = self.api.cuStreamDestroy_v2(self.commit_stream);
            _ = self.api.cuStreamDestroy_v2(self.run_stream);
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        self.modules.deinit(self.alloc);
        self.kernels.deinit(self.alloc);
        _ = self.api.cuDevicePrimaryCtxRelease_v2(self.cu_dev);
    }

    /// Registers a `qs.Pipeline` by loading its `CUfunction` from `cubin_bytes` (cached by `mod_key`).
    pub fn registerKernel(
        self: *CondGraphRunner,
        pipe: qs.Pipeline,
        mod_key: []const u8,
        cubin_bytes: []const u8,
        sym: [:0]const u8,
        attrs: cuda.LaunchAttrs,
    ) !void {
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        const mod = if (self.modules.get(mod_key)) |m| m else blk: {
            var m: CUmodule = null;
            if (self.api.cuModuleLoadData(&m, cubin_bytes.ptr) != 0 or m == null) return error.ShaderCompilationFailed;
            errdefer _ = self.api.cuModuleUnload(m);
            const k_dup = try self.alloc.dupe(u8, mod_key);
            errdefer self.alloc.free(k_dup);
            try self.modules.put(self.alloc, k_dup, m);
            break :blk m;
        };
        const resolved = basalt_cubin.findFunctionSymbol(cubin_bytes, sym) catch sym;
        var func: CUfunction = null;
        if (self.api.cuModuleGetFunction(&func, mod, resolved.ptr) != 0 or func == null) return error.ShaderCompilationFailed;
        try self.kernels.put(self.alloc, @intFromPtr(pipe.raw), .{
            .func = func,
            .pdl = attrs.programmatic_dependent_launch,
            .cluster_dim = attrs.cluster_dim,
        });
    }

    fn checkCu(rc: CUresult, stage: []const u8, detail: usize) error{CommandBufferCommitFailed}!void {
        if (rc != 0) {
            std.log.warn("cond_graph: {s} failed rc={d} detail={d}", .{ stage, rc, detail });
            return error.CommandBufferCommitFailed;
        }
    }

    fn launchRecordedCmd(self: *CondGraphRunner, stream: CUstream, rec: *const Recorder, cmd: *const RecordedCmd, disable_pdl: bool, cmd_idx: usize) !void {
        const key = @intFromPtr(cmd.pipe_raw orelse return error.InvalidShape);
        const rk = self.kernels.getPtr(key) orelse return error.UnsupportedOperation;
        if (cmd.shared > rk.max_shared_set) {
            if (cmd.shared > 48 * 1024) {
                try checkCu(self.api.cuFuncSetAttribute(rk.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, @intCast(cmd.shared)), "cuFuncSetAttribute(launch)", cmd_idx);
            }
            rk.max_shared_set = cmd.shared;
        }
        var attrs: [2]CUlaunchAttribute = .{ .{}, .{} };
        var n_attrs: u32 = 0;
        if (rk.cluster_dim[0] != 0) {
            attrs[n_attrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            @memcpy(attrs[n_attrs].value[0..12], std.mem.asBytes(&rk.cluster_dim));
            n_attrs += 1;
        }
        if (rk.pdl and !disable_pdl) {
            attrs[n_attrs].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            const one: u32 = 1;
            @memcpy(attrs[n_attrs].value[0..4], std.mem.asBytes(&one));
            n_attrs += 1;
        }
        const cfg: CUlaunchConfig = .{
            .grid_x = cmd.grid[0],
            .grid_y = cmd.grid[1],
            .grid_z = cmd.grid[2],
            .block_x = cmd.tg[0],
            .block_y = cmd.tg[1],
            .block_z = cmd.tg[2],
            .shared_mem_bytes = cmd.shared,
            .h_stream = stream,
            .attrs = if (n_attrs > 0) &attrs else null,
            .num_attrs = n_attrs,
        };
        var params: [MAX_ARGS]?*anyopaque = @splat(null);
        for (0..cmd.argc) |i| {
            const off = cmd.arg_offs[i];
            params[i] = @ptrCast(@constCast(&rec.bytes.items[off]));
        }
        try checkCu(self.api.cuLaunchKernelEx(&cfg, rk.func, if (cmd.argc > 0) &params else null, null), "cuLaunchKernelEx", cmd_idx);
    }

    fn replaySegmentToStream(self: *CondGraphRunner, rec: *const Recorder, lanes: []const cuda.GraphLaneSpan) !void {
        const cap_s = self.cap_stream;
        const cmds = rec.cmds.items;
        if (lanes.len == 0) {
            for (cmds, 0..) |*cmd, idx_u| try self.launchRecordedCmd(cap_s, rec, cmd, false, idx_u);
            return;
        }
        for (cmds, 0..) |*cmd, idx_u| {
            const i: u32 = @intCast(idx_u);
            for (lanes) |sp| {
                if (sp.join_before_cmd == i) {
                    try checkCu(self.api.cuStreamWaitEvent(cap_s, self.join_evs[sp.lane - 1], 0), "join_wait", idx_u);
                }
            }
            var any_fork = false;
            for (lanes) |sp| {
                if (sp.fork_before_cmd == i) {
                    any_fork = true;
                    break;
                }
            }
            if (any_fork) {
                try checkCu(self.api.cuEventRecord(self.fork_ev, cap_s), "fork_record", idx_u);
                for (lanes) |sp| {
                    if (sp.fork_before_cmd == i) {
                        try checkCu(self.api.cuStreamWaitEvent(self.side_streams[sp.lane - 1], self.fork_ev, 0), "fork_wait", idx_u);
                    }
                }
            }
            var target_s = cap_s;
            var disable_pdl = false;
            var ending_lane: u8 = 0;
            for (lanes) |sp| {
                if (i >= sp.start_cmd and i < sp.end_cmd) {
                    const lidx: usize = sp.lane - 1;
                    target_s = self.side_streams[lidx];
                    if (sp.extra_wait_before_cmd == i) {
                        try checkCu(self.api.cuStreamWaitEvent(target_s, self.extra_evs[lidx], 0), "extra_wait", idx_u);
                    }
                    if (sp.disable_pdl or (sp.first_plain and i == sp.start_cmd)) disable_pdl = true;
                    if (i + 1 == sp.end_cmd) ending_lane = sp.lane;
                    break;
                }
            }
            try self.launchRecordedCmd(target_s, rec, cmd, disable_pdl, idx_u);
            for (lanes) |sp| {
                if (sp.extra_wait_after_cmd == i) {
                    try checkCu(self.api.cuEventRecord(self.extra_evs[sp.lane - 1], cap_s), "extra_record", idx_u);
                }
            }
            if (ending_lane != 0) {
                try checkCu(self.api.cuEventRecord(self.join_evs[ending_lane - 1], self.side_streams[ending_lane - 1]), "join_record", idx_u);
            }
        }
        const end_idx: u32 = @intCast(cmds.len);
        for (lanes) |sp| {
            if (sp.join_before_cmd == end_idx) {
                try checkCu(self.api.cuStreamWaitEvent(cap_s, self.join_evs[sp.lane - 1], 0), "end_join_wait", end_idx);
            }
        }
    }

    pub const SegmentCallback = struct {
        ctx: *anyopaque,
        recordRound: *const fn (ctx: *anyopaque, rec: *Recorder, lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan), handles: []const u64) anyerror!void,
        recordStep: *const fn (ctx: *anyopaque, j: usize, rec: *Recorder, lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan), next_handle: u64) anyerror!void,
    };

    /// Captures a full multi-step CUDA 12.4 Conditional Graph (`steps >= 2`) and pre-uploads it.
    pub fn captureConditional(self: *CondGraphRunner, max_steps: usize, cb: SegmentCallback) !CUgraphExec {
        if (max_steps < 2 or max_steps > 16) return error.InvalidShape;
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }

        var top: CUgraph = null;
        try checkCu(self.api.cuGraphCreate(&top, 0), "cuGraphCreate", 0);
        if (top == null) return error.CommandBufferCommitFailed;
        defer _ = self.api.cuGraphDestroy(top);

        var handles: [16]CUgraphConditionalHandle = @splat(0);
        for (1..max_steps) |j| {
            try checkCu(self.api.cuGraphConditionalHandleCreate(&handles[j], top, self.ctx, 0, CU_GRAPH_COND_ASSIGN_DEFAULT), "cuGraphConditionalHandleCreate", j);
        }

        var rec = Recorder.init(self.alloc);
        defer rec.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.alloc);

        // Pre-configure dynamic shared memory limits outside stream capture (CUDA forbids cuFuncSetAttribute during capture).
        try cb.recordRound(cb.ctx, &rec, &lanes, handles[1..max_steps]);
        for (rec.cmds.items, 0..) |*cmd, ci| {
            if (cmd.shared > 48 * 1024) {
                const key = @intFromPtr(cmd.pipe_raw orelse return error.InvalidShape);
                const rk = self.kernels.getPtr(key) orelse return error.UnsupportedOperation;
                if (cmd.shared > rk.max_shared_set) {
                    try checkCu(self.api.cuFuncSetAttribute(rk.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, @intCast(cmd.shared)), "pre_smem_round", ci);
                    rk.max_shared_set = cmd.shared;
                }
            }
        }
        // Step 0 child graph
        var prev: CUgraphNode = null;
        try checkCu(self.api.cuStreamBeginCapture_v2(self.cap_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "begin_g0", 0);
        {
            var g0: CUgraph = null;
            const rep_res = self.replaySegmentToStream(&rec, lanes.items);
            const end_rc = self.api.cuStreamEndCapture(self.cap_stream, &g0);
            defer if (g0 != null) {
                _ = self.api.cuGraphDestroy(g0);
            };
            try rep_res;
            try checkCu(end_rc, "end_g0", 0);
            if (g0 == null) return error.CommandBufferCommitFailed;
            try checkCu(self.api.cuGraphAddChildGraphNode(&prev, top, null, 0, g0), "addChild_g0", 0);
        }

        // Conditional IF nodes for steps 1 .. max_steps - 1
        for (1..max_steps) |j| {
            rec.reset();
            lanes.clearRetainingCapacity();
            const next_h: u64 = if (j + 1 < max_steps) handles[j + 1] else 0;
            try cb.recordStep(cb.ctx, j, &rec, &lanes, next_h);
            for (rec.cmds.items, 0..) |*cmd, ci| {
                if (cmd.shared > 48 * 1024) {
                    const key = @intFromPtr(cmd.pipe_raw orelse return error.InvalidShape);
                    const rk = self.kernels.getPtr(key) orelse return error.UnsupportedOperation;
                    if (cmd.shared > rk.max_shared_set) {
                        try checkCu(self.api.cuFuncSetAttribute(rk.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, @intCast(cmd.shared)), "pre_smem_step", ci);
                        rk.max_shared_set = cmd.shared;
                    }
                }
            }

            var np: CUgraphNodeParams = .{};
            np.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
            np.conditional.handle = handles[j];
            np.conditional.type = CU_GRAPH_COND_TYPE_IF;
            np.conditional.size = 1;
            np.conditional.ctx = self.ctx;
            var node: CUgraphNode = null;
            try checkCu(self.api.cuGraphAddNode_v2(&node, top, @ptrCast(&prev), null, 1, &np), "addNode_cond", j);
            const body: CUgraph = (np.conditional.ph_graph_out orelse return error.CommandBufferCommitFailed).*;
            if (body == null) return error.CommandBufferCommitFailed;

            try checkCu(self.api.cuStreamBeginCaptureToGraph(self.cap_stream, body, null, null, 0, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "begin_body", j);
            var captured: CUgraph = null;
            const rep_res = self.replaySegmentToStream(&rec, lanes.items);
            const end_rc = self.api.cuStreamEndCapture(self.cap_stream, &captured);
            try rep_res;
            try checkCu(end_rc, "end_body", j);
            prev = node;
        }

        var exec: CUgraphExec = null;
        try checkCu(self.api.cuGraphInstantiateWithFlags(&exec, top, CU_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY), "instantiate", 0);
        if (exec == null) return error.CommandBufferCommitFailed;
        errdefer _ = self.api.cuGraphExecDestroy(exec);
        try checkCu(self.api.cuGraphUpload(exec, self.cap_stream), "upload", 0);
        try checkCu(self.api.cuStreamSynchronize(self.cap_stream), "sync_upload", 0);
        return exec;
    }

    pub fn destroyExec(self: *CondGraphRunner, exec: CUgraphExec) void {
        if (exec == null) return;
        if (self.api.cuCtxPushCurrent_v2(self.ctx) == 0) {
            _ = self.api.cuGraphExecDestroy(exec);
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
    }

    pub fn syncIfBusy(self: *CondGraphRunner) !void {
        if (!self.busy) return;
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        if (self.api.cuStreamSynchronize(self.run_stream) != 0) return error.CommandBufferExecutionFailed;
        self.busy = false;
    }

    pub fn launchAsync(self: *CondGraphRunner, exec: CUgraphExec) !void {
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        if (self.api.cuGraphLaunch(exec, self.run_stream) != 0) return error.CommandBufferCommitFailed;
        _ = self.api.cuStreamQuery(self.run_stream);
        self.busy = true;
    }

    pub fn streamDone(self: *CondGraphRunner) !bool {
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        const rc = self.api.cuStreamQuery(self.run_stream);
        if (rc == 0) {
            self.busy = false;
            return true;
        }
        if (rc == 600) return false; // CUDA_ERROR_NOT_READY
        return error.CommandBufferExecutionFailed;
    }

    /// Captures a single multi-lane CUDA Graph with Priority `-5` side streams and
    /// `CU_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY = 8`, then pre-uploads it.
    pub fn capturePlainGraph(self: *CondGraphRunner, rec: *const Recorder, lanes: []const cuda.GraphLaneSpan) !CUgraphExec {
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        for (rec.cmds.items, 0..) |*cmd, ci| {
            if (cmd.shared > 48 * 1024) {
                const key = @intFromPtr(cmd.pipe_raw orelse return error.InvalidShape);
                const rk = self.kernels.getPtr(key) orelse return error.UnsupportedOperation;
                if (cmd.shared > rk.max_shared_set) {
                    try checkCu(self.api.cuFuncSetAttribute(rk.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, @intCast(cmd.shared)), "pre_smem_plain", ci);
                    rk.max_shared_set = cmd.shared;
                }
            }
        }
        try checkCu(self.api.cuStreamBeginCapture_v2(self.cap_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "begin_plain", 0);
        var g: CUgraph = null;
        const rep_res = self.replaySegmentToStream(rec, lanes);
        const end_rc = self.api.cuStreamEndCapture(self.cap_stream, &g);
        defer if (g != null) {
            _ = self.api.cuGraphDestroy(g);
        };
        try rep_res;
        try checkCu(end_rc, "end_plain", 0);
        if (g == null) return error.CommandBufferCommitFailed;
        var exec: CUgraphExec = null;
        try checkCu(self.api.cuGraphInstantiateWithFlags(&exec, g, CU_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY), "instantiate_plain", 0);
        if (exec == null) return error.CommandBufferCommitFailed;
        errdefer _ = self.api.cuGraphExecDestroy(exec);
        try checkCu(self.api.cuGraphUpload(exec, self.cap_stream), "upload_plain", 0);
        try checkCu(self.api.cuStreamSynchronize(self.cap_stream), "sync_upload_plain", 0);
        return exec;
    }

    pub fn launchRecorderAsync(self: *CondGraphRunner, rec: *const Recorder) !void {
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        for (rec.cmds.items, 0..) |*cmd, ci| {
            try self.launchRecordedCmd(self.run_stream, rec, cmd, false, ci);
        }
        _ = self.api.cuStreamQuery(self.run_stream);
        self.busy = true;
    }

    pub fn waitCommitOnRun(self: *CondGraphRunner) !void {
        if (!self.commit_busy) return;
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        if (self.api.cuStreamWaitEvent(self.run_stream, self.commit_ev, 0) != 0) return error.CommandBufferCommitFailed;
    }

    pub fn recordStepDone(self: *CondGraphRunner) !void {
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        if (self.api.cuEventRecord(self.step_ev, self.run_stream) != 0) return error.CommandBufferCommitFailed;
    }

    pub fn launchCommitAsync(self: *CondGraphRunner, exec: CUgraphExec) !void {
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        if (self.api.cuStreamWaitEvent(self.commit_stream, self.step_ev, 0) != 0) return error.CommandBufferCommitFailed;
        if (self.api.cuGraphLaunch(exec, self.commit_stream) != 0) return error.CommandBufferCommitFailed;
        if (self.api.cuEventRecord(self.commit_ev, self.commit_stream) != 0) return error.CommandBufferCommitFailed;
        _ = self.api.cuStreamQuery(self.commit_stream);
        self.commit_busy = true;
    }

    pub fn syncCommitIfBusy(self: *CondGraphRunner) !void {
        if (!self.commit_busy) return;
        if (self.api.cuCtxPushCurrent_v2(self.ctx) != 0) return error.DeviceInfoFailed;
        defer {
            var popped: CUcontext = null;
            _ = self.api.cuCtxPopCurrent_v2(&popped);
        }
        if (self.api.cuStreamSynchronize(self.commit_stream) != 0) return error.CommandBufferExecutionFailed;
        self.commit_busy = false;
    }
};
