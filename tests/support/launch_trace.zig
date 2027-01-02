// SPDX-License-Identifier: Apache-2.0
//! Pure-CPU Launch-Trace Recorder over a mock `qs.backend.VTable` (`work/row-caps/design.md` §5.7).
//!
//! Records every GPU kernel dispatch emitted by `forward_dataflow` (kernel name, math mode,
//! function-constant tuple, 3D grid, 3D threadgroup, barrier epoch, and bound buffer slot hash)
//! on CPU using demand-paged `MAP_ANON` buffers — zero GPU access, millisecond runtime.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");

pub const RecordedKernel = struct {
    fn_name: []u8,
    math_mode: qs.MathMode,
    fc: qs.FnConstants,
};

pub const RecordedLaunch = struct {
    kernel_idx: u32,
    fn_name: []const u8,
    math_mode: qs.MathMode,
    fc: qs.FnConstants,
    is_threads: bool,
    grid: [3]u32,
    block: [3]u32,
    barrier_epoch: u32,
    n_buffers: u16,
    n_bytes: u16,
    binds_hash: u64,
    shared_mem_bytes: u32,

    pub fn eql(a: RecordedLaunch, b: RecordedLaunch) bool {
        return std.mem.eql(u8, a.fn_name, b.fn_name) and
            a.math_mode == b.math_mode and
            fcEql(&a.fc, &b.fc) and
            a.is_threads == b.is_threads and
            std.mem.eql(u32, &a.grid, &b.grid) and
            std.mem.eql(u32, &a.block, &b.block) and
            a.barrier_epoch == b.barrier_epoch and
            a.n_buffers == b.n_buffers and
            a.n_bytes == b.n_bytes and
            a.binds_hash == b.binds_hash and
            a.shared_mem_bytes == b.shared_mem_bytes;
    }
};

pub fn fcEql(a: *const qs.FnConstants, b: *const qs.FnConstants) bool {
    if (a.len != b.len) return false;
    for (a.items[0..a.len], b.items[0..b.len]) |x, y| {
        if (x.index != y.index or x.kind != y.kind or x.value != y.value) return false;
    }
    return true;
}

pub const LaunchTrace = struct {
    allocator: Allocator,
    launches: std.ArrayListUnmanaged(RecordedLaunch) = .empty,
    barriers: u32 = 0,
    fc_launches: u32 = 0,

    pub fn init(allocator: Allocator) LaunchTrace {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *LaunchTrace) void {
        self.launches.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn clear(self: *LaunchTrace) void {
        self.launches.clearRetainingCapacity();
        self.barriers = 0;
        self.fc_launches = 0;
    }

    pub fn clone(self: *const LaunchTrace, allocator: Allocator) !LaunchTrace {
        var out: LaunchTrace = .{
            .allocator = allocator,
            .barriers = self.barriers,
            .fc_launches = self.fc_launches,
        };
        try out.launches.appendSlice(allocator, self.launches.items);
        return out;
    }

    pub fn eql(a: *const LaunchTrace, b: *const LaunchTrace) bool {
        if (a.launches.items.len != b.launches.items.len or a.barriers != b.barriers) return false;
        for (a.launches.items, b.launches.items) |la, lb| {
            if (!la.eql(lb)) return false;
        }
        return true;
    }

    pub fn firstDiffIndex(a: *const LaunchTrace, b: *const LaunchTrace) ?usize {
        const n = @min(a.launches.items.len, b.launches.items.len);
        for (0..n) |i| {
            if (!a.launches.items[i].eql(b.launches.items[i])) return i;
        }
        if (a.launches.items.len != b.launches.items.len) return n;
        return null;
    }

    pub fn containsKernel(self: *const LaunchTrace, substr: []const u8) bool {
        for (self.launches.items) |l| {
            if (std.mem.indexOf(u8, l.fn_name, substr) != null) return true;
        }
        return false;
    }

    /// Appends deterministic golden TSV lines for one `(pack, regime, rows, kv_pos)` case:
    /// header `CASE\t<id>\t<n_launches>\t<barriers>` followed by one line per launch recording
    /// kernel name, math mode, FC values, dispatch kind, grid, TG, barrier epoch, buffer/byte
    /// counts, shared memory, and `binds_hash`.
    pub fn appendGoldenCase(
        self: *const LaunchTrace,
        allocator: Allocator,
        out: *std.ArrayListUnmanaged(u8),
        case_id: []const u8,
    ) !void {
        var line_buf: [1024]u8 = undefined;
        const hdr = try std.fmt.bufPrint(&line_buf, "CASE\t{s}\t{d}\t{d}\n", .{
            case_id,
            self.launches.items.len,
            self.barriers,
        });
        try out.appendSlice(allocator, hdr);
        for (self.launches.items, 0..) |l, idx| {
            var fc_buf: [256]u8 = undefined;
            var fc_pos: usize = 0;
            if (l.fc.len == 0) {
                fc_buf[0] = '-';
                fc_pos = 1;
            } else {
                for (l.fc.items[0..l.fc.len], 0..) |item, fi| {
                    if (fi > 0) {
                        fc_buf[fc_pos] = ',';
                        fc_pos += 1;
                    }
                    const seg = try std.fmt.bufPrint(fc_buf[fc_pos..], "{d}={s}:{d}", .{
                        item.index,
                        @tagName(item.kind),
                        item.value,
                    });
                    fc_pos += seg.len;
                }
            }
            const row = try std.fmt.bufPrint(
                &line_buf,
                "{d}\t{s}\t{s}\t{s}\t{s}\t{d},{d},{d}\t{d},{d},{d}\t{d}\t{d}\t{d}\t{d}\t{x:0>16}\n",
                .{
                    idx,
                    l.fn_name,
                    @tagName(l.math_mode),
                    fc_buf[0..fc_pos],
                    if (l.is_threads) "t" else "b",
                    l.grid[0],
                    l.grid[1],
                    l.grid[2],
                    l.block[0],
                    l.block[1],
                    l.block[2],
                    l.barrier_epoch,
                    l.n_buffers,
                    l.n_bytes,
                    l.shared_mem_bytes,
                    l.binds_hash,
                },
            );
            try out.appendSlice(allocator, row);
        }
    }
};

/// Compares `actual_tsv` line-by-line against `expected_tsv` recorded from the unmodified base
/// commit, printing the exact case and differing launch line on mismatch.
pub fn expectGoldenTsvEqual(expected_tsv: []const u8, actual_tsv: []const u8) error{GoldenTraceMismatch}!void {
    if (std.mem.eql(u8, expected_tsv, actual_tsv)) return;
    var exp_it = std.mem.splitScalar(u8, expected_tsv, '\n');
    var act_it = std.mem.splitScalar(u8, actual_tsv, '\n');
    var cur_case: []const u8 = "<header>";
    var line_no: usize = 1;
    while (true) : (line_no += 1) {
        const exp_opt = exp_it.next();
        const act_opt = act_it.next();
        if (exp_opt == null and act_opt == null) break;
        const exp_line = exp_opt orelse "<EOF>";
        const act_line = act_opt orelse "<EOF>";
        if (std.mem.startsWith(u8, exp_line, "CASE\t")) cur_case = exp_line;
        if (!std.mem.eql(u8, exp_line, act_line)) {
            std.debug.print(
                "launch_trace golden mismatch at line {d} ({s}):\n  expected(base): {s}\n  actual(head):   {s}\n",
                .{ line_no, cur_case, exp_line, act_line },
            );
            return error.GoldenTraceMismatch;
        }
    }
    return error.GoldenTraceMismatch;
}

const RecorderState = struct {
    allocator: Allocator,
    allocs: std.AutoHashMapUnmanaged(usize, usize) = .empty,
    kernels: std.ArrayListUnmanaged(RecordedKernel) = .empty,
    trace: LaunchTrace,
    cur_kernel_idx: u32 = 0,
    cur_n_buffers: u16 = 0,
    cur_n_bytes: u16 = 0,
    cur_binds_hash: u64 = 0xcbf29ce484222325,
    cur_shared_mem: u32 = 0,

    fn resetEncState(self: *RecorderState) void {
        self.cur_n_buffers = 0;
        self.cur_n_bytes = 0;
        self.cur_binds_hash = 0xcbf29ce484222325;
        self.cur_shared_mem = 0;
    }

    fn mixHash(self: *RecorderState, val: u64) void {
        self.cur_binds_hash = (self.cur_binds_hash ^ val) *% 0x100000001b3;
    }
};

var g_rec_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_rec: ?*RecorderState = null;

var g_tok_dev: u8 = 1;
var g_tok_stream: u8 = 2;
var g_tok_event: u8 = 3;
var g_tok_cmd: u8 = 4;
var g_tok_enc: u8 = 5;

const Hooks = struct {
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
        obs.setName("Apple M5 Ultra (launch-trace)");
        obs.setArchName("applegpu_g17d");
        out_info.* = qs.DeviceInfo.fromMetalObservation(obs);
        out_info.max_buffer_bytes = obs.max_buffer_length;
        out_info.recommended_working_set_bytes = obs.recommended_working_set_size;
        return @ptrCast(&g_tok_dev);
    }

    fn noop1(_: *anyopaque) void {}
    fn archName(_: *anyopaque, out: []u8) []const u8 {
        const s = "applegpu_g17d";
        const n = @min(s.len, out.len);
        @memcpy(out[0..n], s[0..n]);
        return out[0..n];
    }

    fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
        return @ptrCast(&g_tok_stream);
    }

    fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
        const st = g_rec orelse return qs.Error.BufferAllocFailed;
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
        const st = g_rec orelse return;
        const addr = @intFromPtr(buf);
        if (st.allocs.fetchRemove(addr)) |kv| {
            const slice: []align(std.heap.page_size_min) u8 = @as([*]align(std.heap.page_size_min) u8, @ptrFromInt(addr))[0..kv.value];
            std.posix.munmap(slice);
        }
    }

    fn copyH2D(_: *anyopaque, _: *anyopaque, dst_host: ?[*]u8, dst_len: usize, dst_off: usize, src: []const u8) qs.Error!void {
        if (dst_host) |hp| {
            if (dst_off + src.len <= dst_len) @memcpy(hp[dst_off .. dst_off + src.len], src);
        }
    }

    fn copyD2H(_: *anyopaque, dst: []u8, _: *anyopaque, src_host: ?[*]const u8, src_len: usize, src_off: usize) qs.Error!void {
        if (src_host) |hp| {
            if (src_off + dst.len <= src_len) {
                @memcpy(dst, hp[src_off .. src_off + dst.len]);
                return;
            }
        }
        @memset(dst, 0);
    }

    fn compileImpl(fn_name_z: [:0]const u8, math_mode: qs.MathMode, fc: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
        const st = g_rec orelse return qs.Error.PipelineCompileFailed;
        const name_copy = st.allocator.dupe(u8, fn_name_z) catch return qs.Error.OutOfMemory;
        errdefer st.allocator.free(name_copy);
        st.kernels.append(st.allocator, .{
            .fn_name = name_copy,
            .math_mode = math_mode,
            .fc = fc.*,
        }) catch return qs.Error.OutOfMemory;
        const id: usize = st.kernels.items.len; // 1-based non-null handle
        return .{
            .raw = @ptrFromInt(id * 8),
            .max_threads_per_block = 1024,
            .warp_size = 32,
            .static_tg_memory_bytes = 0,
            .written_slots = null,
        };
    }

    fn kernelCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, fn_name_z: [:0]const u8, math_mode: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
        return compileImpl(fn_name_z, math_mode, &.none);
    }

    fn kernelCompileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, fn_name_z: [:0]const u8, math_mode: qs.MathMode, fc: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
        return compileImpl(fn_name_z, math_mode, fc);
    }

    fn eventCreate(_: *anyopaque) qs.Error!*anyopaque {
        return @ptrCast(&g_tok_event);
    }
    fn eventValue(_: *anyopaque) u64 {
        return 0;
    }
    fn eventSignalCpu(_: *anyopaque, _: u64) void {}
    fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
        return @ptrCast(&g_tok_cmd);
    }
    fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
    fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
        if (g_rec) |st| st.resetEncState();
        return @ptrCast(&g_tok_enc);
    }

    fn encSetKernel(_: *anyopaque, kernel: *anyopaque) void {
        const st = g_rec orelse return;
        const id: usize = @intFromPtr(kernel) / 8;
        st.cur_kernel_idx = if (id > 0) @intCast(id - 1) else 0;
        st.resetEncState();
    }

    fn encSetBuffer(_: *anyopaque, _: *anyopaque, offset: usize, slot: u32) void {
        const st = g_rec orelse return;
        st.cur_n_buffers +|= 1;
        st.mixHash((@as(u64, slot) << 32) ^ @as(u64, offset));
    }

    fn encSetBuffers(_: *anyopaque, _: [*]const *anyopaque, offsets: [*]const usize, start_slot: u32, count: u32) qs.Error!void {
        const st = g_rec orelse return;
        for (0..count) |i| {
            st.cur_n_buffers +|= 1;
            st.mixHash((@as(u64, start_slot + @as(u32, @intCast(i))) << 32) ^ @as(u64, offsets[i]));
        }
    }

    fn encSetBytes(_: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void {
        const st = g_rec orelse return;
        st.cur_n_bytes +|= 1;
        st.mixHash((@as(u64, slot) << 32) ^ @as(u64, len));
        const bytes: [*]const u8 = @ptrCast(ptr);
        for (bytes[0..len]) |b| st.mixHash(b);
    }

    fn encSetSharedMem(_: *anyopaque, len: usize, _: u32) void {
        const st = g_rec orelse return;
        st.cur_shared_mem = @intCast(@min(len, std.math.maxInt(u32)));
    }

    fn encBarrier(_: *anyopaque) void {
        const st = g_rec orelse return;
        st.trace.barriers += 1;
    }

    fn recordLaunch(is_threads: bool, grid: [3]u32, block: [3]u32) void {
        const st = g_rec orelse return;
        if (st.cur_kernel_idx >= st.kernels.items.len) return;
        const k = &st.kernels.items[st.cur_kernel_idx];
        if (k.fc.len > 0) st.trace.fc_launches += 1;
        st.trace.launches.append(st.allocator, .{
            .kernel_idx = st.cur_kernel_idx,
            .fn_name = k.fn_name,
            .math_mode = k.math_mode,
            .fc = k.fc,
            .is_threads = is_threads,
            .grid = grid,
            .block = block,
            .barrier_epoch = st.trace.barriers,
            .n_buffers = st.cur_n_buffers,
            .n_bytes = st.cur_n_bytes,
            .binds_hash = st.cur_binds_hash,
            .shared_mem_bytes = st.cur_shared_mem,
        }) catch {};
    }

    fn encLaunchBlocks(_: *anyopaque, grid: [3]u32, block: [3]u32) void {
        recordLaunch(false, grid, block);
    }

    fn encLaunchThreads(_: *anyopaque, grid: [3]u32, block: [3]u32) void {
        recordLaunch(true, grid, block);
    }

    fn encEnd(_: *anyopaque) void {}
    fn cmdAddCompletedHandler(_: *anyopaque, fn_ptr: qs.backend.CmdCompletedFn, ctx_ptr: ?*anyopaque) qs.Error!void {
        fn_ptr(ctx_ptr, 0);
    }
    fn cmdCommitAsync(_: *anyopaque) qs.Error!void {}
    fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
        return .{};
    }
    fn lastError() []const u8 {
        return "launch_trace recorder";
    }
};

fn buildRecorderVTable() qs.backend.VTable {
    var vt: qs.backend.VTable = undefined;
    vt.kind = .metal;
    vt.deviceInitDefault = Hooks.deviceInitDefault;
    vt.deviceRelease = Hooks.noop1;
    vt.deviceArchName = Hooks.archName;
    vt.captureStart = null;
    vt.captureStop = null;
    vt.streamCreate = Hooks.streamCreate;
    vt.streamRelease = Hooks.noop1;
    vt.residencyAdd = null;
    vt.residencyRemove = null;
    vt.residencyCommit = null;
    vt.bufferAlloc = Hooks.bufferAlloc;
    vt.bufferWrapHostNoCopy = Hooks.bufferWrapHostNoCopy;
    vt.bufferRetain = Hooks.bufferRetain;
    vt.bufferRelease = Hooks.bufferRelease;
    vt.copyH2D = Hooks.copyH2D;
    vt.copyD2H = Hooks.copyD2H;
    vt.kernelCompile = Hooks.kernelCompile;
    vt.kernelCompileFc = Hooks.kernelCompileFc;
    if (@hasField(qs.backend.VTable, "kernelRegisterPrecompiled")) vt.kernelRegisterPrecompiled = null;
    if (@hasField(qs.backend.VTable, "kernelRuntimeCompileEntry")) vt.kernelRuntimeCompileEntry = null;
    vt.kernelRelease = Hooks.noop1;
    vt.eventCreate = Hooks.eventCreate;
    vt.eventRelease = Hooks.noop1;
    vt.eventValue = Hooks.eventValue;
    vt.eventSignalCpu = Hooks.eventSignalCpu;
    vt.cmdBegin = Hooks.cmdBegin;
    vt.cmdWaitEvent = Hooks.cmdEv;
    vt.cmdSignalEvent = Hooks.cmdEv;
    vt.cmdBeginCompute = Hooks.cmdBeginCompute;
    vt.cmdBeginComputeConcurrent = Hooks.cmdBeginCompute;
    if (comptime builtin.is_test) {
        qs.backend.setTestEncoderHooksForTest(&vt, .{
            .encSetKernel = Hooks.encSetKernel,
            .encSetBuffer = Hooks.encSetBuffer,
            .encSetBuffers = Hooks.encSetBuffers,
            .encReplayBatch = null,
            .encSetBytes = Hooks.encSetBytes,
            .encSetSharedMem = Hooks.encSetSharedMem,
            .encBarrier = Hooks.encBarrier,
            .encLaunchBlocks = Hooks.encLaunchBlocks,
            .encLaunchThreads = Hooks.encLaunchThreads,
            .encEnd = Hooks.encEnd,
        });
    } else {
        qs.backend.setNoopEncoderHooks(&vt);
    }
    vt.cmdAddCompletedHandler = Hooks.cmdAddCompletedHandler;
    vt.cmdCommitAsync = Hooks.cmdCommitAsync;
    vt.cmdWait = Hooks.cmdWait;
    vt.cmdCommitAndWait = Hooks.cmdWait;
    vt.cmdRelease = Hooks.noop1;
    vt.lastError = Hooks.lastError;
    return vt;
}

const recorder_vtable: qs.backend.VTable = buildRecorderVTable();

pub const RecordingContext = struct {
    allocator: Allocator,
    state: *RecorderState,
    ctx: qs.Context,
    facts: *qs.DeviceFacts,

    pub fn init(allocator: Allocator) !RecordingContext {
        _ = std.c.pthread_mutex_lock(&g_rec_mu);
        errdefer _ = std.c.pthread_mutex_unlock(&g_rec_mu);

        const state = try allocator.create(RecorderState);
        errdefer allocator.destroy(state);
        state.* = .{
            .allocator = allocator,
            .trace = LaunchTrace.init(allocator),
        };
        errdefer {
            state.trace.deinit();
            state.allocs.deinit(allocator);
        }
        g_rec = state;
        errdefer g_rec = null;

        var info: qs.DeviceInfo = .{};
        const dev_raw = try recorder_vtable.deviceInitDefault(.{}, &info);
        const facts = try allocator.create(qs.DeviceFacts);
        errdefer allocator.destroy(facts);
        var prof: qs.quickdevice.DeviceProfile = .{};
        try prof.setField(allocator, .page_size, 16384, .host);
        try prof.setField(allocator, .max_buffer_bytes, 64 * 1024 * 1024 * 1024, .host);
        try prof.setField(allocator, .recommended_working_set_bytes, 96 * 1024 * 1024 * 1024, .host);
        try prof.setField(allocator, .total_memory_bytes, 512 * 1024 * 1024 * 1024, .host);
        try prof.setField(allocator, .unified_memory, true, .host);
        facts.* = .{
            .join_key_buf = @splat(0),
            .join_key_len = 0,
            .profile = prof,
            .ledger = qs.MemoryLedger.init(256 * 1024 * 1024 * 1024),
            .is_test = true,
        };
        errdefer facts.ledger.deinit();

        const dev: qs.Device = .{
            .vt = &recorder_vtable,
            .raw = dev_raw,
            .info = info,
            .env = try qs.config.snapshot(),
            .facts = facts,
        };
        const stream = try dev.createStream();
        const ctx = try qs.Context.initFromDeviceAndStream(allocator, dev, stream);
        return .{
            .allocator = allocator,
            .state = state,
            .ctx = ctx,
            .facts = facts,
        };
    }

    pub fn deinit(self: *RecordingContext) void {
        self.ctx.deinit();
        self.facts.ledger.deinit();
        self.allocator.destroy(self.facts);
        for (self.state.kernels.items) |k| self.allocator.free(k.fn_name);
        self.state.kernels.deinit(self.allocator);
        self.state.trace.deinit();
        // Release any unfreed mmap buffers (defensive).
        var it = self.state.allocs.iterator();
        while (it.next()) |kv| {
            const slice: []align(std.heap.page_size_min) u8 = @as([*]align(std.heap.page_size_min) u8, @ptrFromInt(kv.key_ptr.*))[0..kv.value_ptr.*];
            std.posix.munmap(slice);
        }
        self.state.allocs.deinit(self.allocator);
        g_rec = null;
        self.allocator.destroy(self.state);
        _ = std.c.pthread_mutex_unlock(&g_rec_mu);
    }

    pub fn resetTrace(self: *RecordingContext) void {
        self.state.trace.clear();
    }

    pub fn trace(self: *const RecordingContext) *const LaunchTrace {
        return &self.state.trace;
    }
};
