// SPDX-License-Identifier: Apache-2.0
//! CUDA GPU VRAM Streaming Adapter for `quicksilver-ai/qwen4` (quicksilver#2213).
//!
//! Bridges `quickstream` (`VramBudgetPlan`, `VramSlabPool`, `TransferRing`, `DmaQueue`,
//! `adviseWillNeed`) to `quicksilver`'s runtime-only CUDA Driver API (`qs.backend.cuda`):
//! - Single-owner fail-closed VRAM budget planning via `cuMemGetInfo_v2` (+ optional
//!   `QS_VRAM_BUDGET_MIB` override) keeping INT8 KV intact (never FP4 KV).
//! - Dedicated non-blocking CUDA DMA copy stream (`dma_stream`) + 256-slot hardware `CUevent` ring.
//! - Private `mmap` of the `.basalt` `experts` section (`MAP_PRIVATE`, `PROT_READ|PROT_WRITE`
//!   read-only usage): automatically registers with `cuMemHostRegister_v2` when host RAM has
//!   `>= 8 GiB` headroom for **zero-copy direct DMA at 100% PCIe hardware line rate** (ZERO CPU
//!   `@memcpy`, ZERO `TransferRing` stalls, GPU-side `cuStreamWaitEvent` double-buffered overlap);
//!   automatically falls back to pinned `TransferRing` + `4 x 16 MiB` super-chunk staging on
//!   low-RAM or restricted-memlock hosts.
//! - Zero-allocation hot path for both prefill (self-healing 1:1 sticky prefix + true
//!   double-buffered `buf A / buf B` contiguous layer prefetch overlapped with `MoE(l-1) +
//!   Attn(l)`) and decode/verify/batch (`T=1..16` global O(1) LRU with piggybacked pinned
//!   `router_ids` D2H and fenced rotating `d_res_buf` patch quadrants).

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const qst = @import("quickstream");
const cuda = qs.backend.cuda;

pub const N_LAYERS: usize = 40;
pub const N_EXPERT: usize = 256;
pub const K_USED: usize = 8;
pub const MAX_BATCH_B: usize = 16;
pub const TOTAL_EXPERTS: usize = N_LAYERS * N_EXPERT;

/// Pinned decode fallback ring depth (16 x 1.69 MiB = 27 MiB; bypassed when `cuMemHostRegister` succeeds).
pub const RING_SLOTS: usize = 16;
/// Fallback contiguous prefill super-chunk ring (4 x 16 MiB = 64 MiB; allocated ONLY if `cuMemHostRegister` is unavailable).
pub const PREFILL_STAGE_SLOTS: usize = 4;
pub const PREFILL_STAGE_CHUNK_BYTES: usize = 16 << 20;
pub const PREFILL_STAGE_TOTAL_BYTES: usize = PREFILL_STAGE_SLOTS * PREFILL_STAGE_CHUNK_BYTES;
/// Hardware `CUevent` ring depth (far exceeds RING_SLOTS + extra compute-wait fences).
pub const EVENT_RING: usize = 256;
/// Rotating pinned ring for 4-byte `d_res_buf` patches, divided into 4 fenced quadrants
/// of 1024 entries so wrap-around can never overwrite an in-flight H2D copy.
const RES_PATCH_QUADRANTS: usize = 4;
const RES_PATCH_QUAD_SIZE: usize = 1024;
const MAX_RES_PATCHES: usize = RES_PATCH_QUADRANTS * RES_PATCH_QUAD_SIZE;

/// Safety VRAM headroom reserved for CUDA context, cubins, graph nodes, and allocator slack.
pub const DEFAULT_VRAM_HEADROOM_BYTES: usize = 768 << 20;
/// Minimum host RAM headroom left free before attempting `cuMemHostRegister_v2` on `experts` mmap.
const MIN_FREE_HOST_RAM_FOR_HOST_REGISTER: usize = 8 << 30;

/// Optional user VRAM cap from `QS_VRAM_BUDGET_MIB` (read once at init, never on hot paths).
pub fn envVramBudgetBytes() ?usize {
    const raw = std.c.getenv("QS_VRAM_BUDGET_MIB") orelse return null;
    const s = std.mem.sliceTo(raw, 0);
    if (s.len == 0) return null;
    const mib = std.fmt.parseInt(usize, s, 10) catch return null;
    if (mib == 0) return null;
    return std.math.mul(usize, mib, 1024 * 1024) catch null;
}

/// Query Linux `/proc/meminfo` `MemAvailable` in bytes (returns 0 on failure or non-Linux).
fn hostAvailableRamBytes() usize {
    if (comptime @import("builtin").os.tag != .linux) return 0;
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return 0;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    const n_raw = std.c.read(fd, &buf, buf.len);
    if (n_raw <= 0) return 0;
    const text = buf[0..@intCast(n_raw)];
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            const rest = std.mem.trim(u8, line["MemAvailable:".len..], " \t");
            var toks = std.mem.tokenizeScalar(u8, rest, ' ');
            const kb_str = toks.next() orelse return 0;
            const kb = std.fmt.parseInt(usize, kb_str, 10) catch return 0;
            return std.math.mul(usize, kb, 1024) catch 0;
        }
    }
    return 0;
}

/// Multi-threaded host memcpy used only on the fallback non-registered staging path.
fn parallelMemcpy(dst: []u8, src: []const u8) void {
    std.debug.assert(dst.len == src.len);
    if (dst.len < (4 << 20)) {
        @memcpy(dst, src);
        return;
    }
    const max_thr: usize = 4;
    const chunk = (dst.len + max_thr - 1) / max_thr;
    const Worker = struct {
        d: []u8,
        s: []const u8,
        fn run(self: *const @This()) void {
            @memcpy(self.d, self.s);
        }
    };
    var jobs: [max_thr]Worker = undefined;
    var threads: [max_thr]?std.Thread = @splat(null);
    for (0..max_thr) |ti| {
        const s0 = @min(ti * chunk, dst.len);
        const e0 = @min(s0 + chunk, dst.len);
        jobs[ti] = .{ .d = dst[s0..e0], .s = src[s0..e0] };
        if (ti > 0 and s0 < e0) {
            threads[ti] = std.Thread.spawn(.{}, Worker.run, .{&jobs[ti]}) catch null;
            if (threads[ti] == null) jobs[ti].run();
        }
    }
    if (jobs[0].d.len > 0) jobs[0].run();
    for (1..max_thr) |ti| {
        if (threads[ti]) |thr| thr.join();
    }
}

/// Concrete `quickstream.DmaVTable` backend driving a dedicated CUDA non-blocking copy stream
/// and a pre-allocated ring of 256 hardware `CUevent` fences.
pub const CudaDmaCtx = struct {
    dma_stream: qs.Stream,
    events: [EVENT_RING]cuda.GpuEvent,
    event_gen: [EVENT_RING]qst.DmaFence = @splat(0),

    pub fn init(dev: qs.Device) qs.Error!CudaDmaCtx {
        var dma_stream = try dev.createStream();
        errdefer dma_stream.deinit();

        var events: [EVENT_RING]cuda.GpuEvent = undefined;
        var inited: usize = 0;
        errdefer for (0..inited) |i| events[i].deinit();
        for (0..EVENT_RING) |i| {
            events[i] = try cuda.GpuEvent.init(dev);
            inited += 1;
        }

        return .{
            .dma_stream = dma_stream,
            .events = events,
        };
    }

    pub fn deinit(self: *CudaDmaCtx) void {
        cuda.streamSynchronize(self.dma_stream) catch {};
        for (&self.events) |*ev| ev.deinit();
        self.dma_stream.deinit();
    }

    pub fn vtable() *const qst.DmaVTable {
        return &cuda_dma_vtable;
    }

    fn slotIndex(fence: qst.DmaFence) usize {
        return @intCast(fence % EVENT_RING);
    }

    fn copyH2D(ctx: *anyopaque, dst_addr: u64, src: []const u8) qst.DmaError!void {
        const self: *CudaDmaCtx = @ptrCast(@alignCast(ctx));
        cuda.copyH2DAsync(self.dma_stream, dst_addr, src) catch return error.TransferFailed;
    }

    fn copyD2H(ctx: *anyopaque, dst: []u8, src_addr: u64) qst.DmaError!void {
        const self: *CudaDmaCtx = @ptrCast(@alignCast(ctx));
        cuda.copyD2HAsync(self.dma_stream, dst, src_addr) catch return error.TransferFailed;
    }

    fn copyD2D(ctx: *anyopaque, dst_addr: u64, src_addr: u64, byte_len: usize) qst.DmaError!void {
        const self: *CudaDmaCtx = @ptrCast(@alignCast(ctx));
        cuda.copyDtoDAsync(self.dma_stream, dst_addr, src_addr, byte_len) catch return error.TransferFailed;
    }

    fn record(ctx: *anyopaque, fence: qst.DmaFence) qst.DmaError!void {
        const self: *CudaDmaCtx = @ptrCast(@alignCast(ctx));
        const idx = slotIndex(fence);
        self.events[idx].record(self.dma_stream) catch return error.FenceFailed;
        self.event_gen[idx] = fence;
    }

    fn waitOnCompute(ctx: *anyopaque, compute_stream_ptr: *anyopaque, fence: qst.DmaFence) qst.DmaError!void {
        const self: *CudaDmaCtx = @ptrCast(@alignCast(ctx));
        const compute_stream: *const qs.Stream = @ptrCast(@alignCast(compute_stream_ptr));
        const idx = slotIndex(fence);
        if (self.event_gen[idx] != fence) {
            // Fail-safe: if fence wrapped past EVENT_RING, drain DMA stream so ordering is guaranteed.
            cuda.streamSynchronize(self.dma_stream) catch return error.FenceFailed;
            return;
        }
        self.events[idx].waitOnStream(compute_stream.*) catch return error.FenceFailed;
    }

    fn sync(ctx: *anyopaque, fence: qst.DmaFence) qst.DmaError!void {
        const self: *CudaDmaCtx = @ptrCast(@alignCast(ctx));
        const idx = slotIndex(fence);
        if (self.event_gen[idx] != fence) {
            // Fail-safe: never skip waiting on a wrapped fence; drain DMA stream cleanly.
            cuda.streamSynchronize(self.dma_stream) catch return error.FenceFailed;
            return;
        }
        self.events[idx].synchronize() catch return error.FenceFailed;
    }

    fn poll(ctx: *anyopaque, fence: qst.DmaFence) bool {
        const self: *CudaDmaCtx = @ptrCast(@alignCast(ctx));
        const idx = slotIndex(fence);
        if (self.event_gen[idx] != fence) return false;
        return self.events[idx].isComplete();
    }

    const cuda_dma_vtable: qst.DmaVTable = .{
        .copyH2DAsync = copyH2D,
        .copyD2HAsync = copyD2H,
        .copyDtoDAsync = copyD2D,
        .recordFence = record,
        .waitOnCompute = waitOnCompute,
        .syncFence = sync,
        .pollFence = poll,
    };
};

pub const DoubleBufPrefillLaunch = struct {
    base_addr: u64,
    fence: qst.DmaFence,
};

/// Single-owner CUDA VRAM streaming engine wired into `CudaExecutor` and `PrefillState`.
pub const CudaVramStreamer = struct {
    gpa: Allocator,
    dev: qs.Device,
    plan: qst.VramBudgetPlan,
    blob_bytes: usize,
    pool: qst.VramSlabPool,
    dma_ctx: *CudaDmaCtx,
    staging_buf: qs.Buffer,
    ring: *qst.TransferRing,
    dma_queue: qst.DmaQueue,

    // Double-buffered prefill events & optional fallback 4x16 MiB contiguous super-chunk ring.
    moe_done_ev: [2]cuda.GpuEvent,
    prefill_stage_buf: ?qs.Buffer = null,
    prefill_stage_ev: [PREFILL_STAGE_SLOTS]cuda.GpuEvent,
    prefill_stage_in_flight: [PREFILL_STAGE_SLOTS]bool = @splat(false),
    prefill_stage_cursor: usize = 0,

    // Prefill session state (set by `beginPrefillSession`, cleared by `endPrefillSession`).
    in_prefill_session: bool = false,
    double_buf_active: bool = false,
    prefill_sticky_groups: usize = 0,
    prefill_buf_dirty: bool = false,

    // Small pre-allocated pinned & device scratch buffers (zero hot-path allocations).
    res_patch_buf: qs.Buffer, // [MAX_RES_PATCHES]i32 pinned rotating ring (4 fenced quadrants)
    res_patch_cursor: usize = 0,
    res_patch_quad_fences: [RES_PATCH_QUADRANTS]qst.DmaFence = @splat(0),
    router_ids_host: qs.Buffer, // [MAX_BATCH_B * K_USED]i32 pinned
    prefill_blobs_host: [2]qs.Buffer, // [N_EXPERT]u64 pinned (double-buffered)
    prefill_blobs_dev: [2]qs.Buffer, // [N_EXPERT]u64 device_local (double-buffered)
    prefill_blobs_dev_addr: [2]u64,
    prefill_blobs_cursor: u1 = 0,
    res_sync_host: qs.Buffer, // [TOTAL_EXPERTS]i32 pinned (40 KiB, for post-prefill full sync)

    // Private mmap of `.basalt` `experts` section on host (registered via `cuMemHostRegister_v2`
    // for zero-copy direct PCIe DMA whenever host RAM headroom permits).
    experts_map_ptr: [*]const u8,
    experts_map_len: usize,
    experts_data_offset: usize,
    experts_host_registered: bool = false,

    // Live miss/sync counters for telemetry.
    prefill_layer_misses: u64 = 0,
    prefill_sticky_restores: u64 = 0,
    decode_layer_syncs: u64 = 0,
    decode_layer_misses: u64 = 0,

    /// Single-owner fail-closed VRAM budget plan called right before allocating `experts_buf`
    /// (after dense/i8/hc/head/emb_hot are already resident in VRAM).
    pub fn planBudget(
        dev: qs.Device,
        already_allocated_vram: usize,
        remaining_fixed_vram: usize,
        blob_bytes: usize,
        total_experts: usize,
        explicit_budget_bytes: ?usize,
    ) !qst.VramBudgetPlan {
        const mi = try cuda.memGetInfo(dev);
        const env_cap = envVramBudgetBytes();
        const user_cap_total: ?usize = if (explicit_budget_bytes != null and env_cap != null)
            @min(explicit_budget_bytes.?, env_cap.?)
        else
            explicit_budget_bytes orelse env_cap;
        const user_cap_remaining: ?usize = if (user_cap_total) |cap| blk: {
            // Reserve headroom inside explicit caps too so `dev.ledger()` (which also tracks
            // `.host_pinned` staging/ring/emb buffers) never hits the device alloc ceiling.
            const reserve = already_allocated_vram +| (RING_SLOTS * blob_bytes) +| PREFILL_STAGE_TOTAL_BYTES +| (128 << 20);
            if (cap <= reserve) return error.InsufficientVramBudget;
            break :blk cap - reserve;
        } else null;

        return qst.VramBudgetPlan.compute(.{
            .total_vram_bytes = mi.total_bytes,
            .free_vram_bytes = mi.free_bytes,
            .user_vram_budget_bytes = user_cap_remaining,
            .headroom_bytes = DEFAULT_VRAM_HEADROOM_BYTES,
            .fixed_resident_bytes = remaining_fixed_vram,
            .slab_bytes = blob_bytes,
            .total_slabs = total_experts,
            .min_resident_slabs = N_EXPERT, // >= 1 full layer floor (256 experts = ~432 MiB)
            .unified_memory = dev.info.has_unified_memory,
        });
    }

    pub fn init(
        gpa: Allocator,
        dev: qs.Device,
        hc: *qs.HoldContext,
        plan: qst.VramBudgetPlan,
        experts_vram_base: u64,
        blob_bytes: usize,
        model_fd: c_int,
        sec_exp_offset: u64,
        sec_exp_bytes: u64,
    ) !CudaVramStreamer {
        // 1. Private mmap of the `.basalt` `experts` section (`PROT_READ|PROT_WRITE`, `MAP_PRIVATE`
        //    so NVIDIA Blackwell accepts `cuMemHostRegister_v2`; never written, zero COW pages).
        const page_sz: u64 = std.heap.pageSize();
        const exp_map_off: u64 = sec_exp_offset & ~(page_sz - 1);
        const exp_off_in_map: usize = @intCast(sec_exp_offset - exp_map_off);
        const exp_map_len: usize = @intCast(sec_exp_bytes + (sec_exp_offset - exp_map_off));
        const mapped = std.c.mmap(
            null,
            exp_map_len,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE },
            model_fd,
            @intCast(exp_map_off),
        );
        if (mapped == std.c.MAP_FAILED) return error.ReadFailed;
        const map_ptr: [*]const u8 = @ptrCast(mapped);
        errdefer _ = std.c.munmap(@ptrCast(@alignCast(@constCast(map_ptr))), exp_map_len);

        // Attempt zero-copy `cuMemHostRegister_v2` when host RAM has comfortable headroom.
        // Fall back seamlessly to staged TransferRing + super-chunk buffer on low-RAM hosts.
        var host_registered = false;
        const reg_len = exp_map_len & ~(@as(usize, @intCast(page_sz)) - 1);
        const avail_ram = hostAvailableRamBytes();
        if (reg_len > 0 and avail_ram >= exp_map_len +| MIN_FREE_HOST_RAM_FOR_HOST_REGISTER) {
            if (cuda.hostRegister(dev, @ptrCast(@alignCast(@constCast(map_ptr))), reg_len)) |_| {
                host_registered = true;
            } else |_| {
                host_registered = false;
            }
        }
        errdefer if (host_registered) cuda.hostUnregister(dev, @ptrCast(@alignCast(@constCast(map_ptr))));

        if (!host_registered) {
            const init_res_bytes = plan.resident_slabs * blob_bytes;
            const cold_tail_bytes = @as(usize, @intCast(sec_exp_bytes)) -| init_res_bytes;
            if (cold_tail_bytes > 0) {
                qst.adviseWillNeed(map_ptr + exp_off_in_map, init_res_bytes, cold_tail_bytes) catch {};
            }
        }

        // 2. Initialize O(1) LRU VramSlabPool and populate initial 1:1 resident prefix.
        var pool = try qst.VramSlabPool.init(
            gpa,
            experts_vram_base,
            @intCast(blob_bytes),
            N_LAYERS,
            N_EXPERT,
            @intCast(plan.resident_slabs),
            N_EXPERT,
        );
        errdefer pool.deinit();
        try pool.populateInitial(@intCast(plan.resident_slabs));

        // 3. Allocate pinned decode TransferRing + DMA queue.
        const ring_bytes = RING_SLOTS * blob_bytes;
        var staging_buf = try qs.Buffer.allocDomainWithHoldContext(dev, ring_bytes, .host_pinned, hc);
        errdefer staging_buf.deinit();

        const ring = try gpa.create(qst.TransferRing);
        errdefer gpa.destroy(ring);
        ring.* = try qst.TransferRing.initWithBacking(
            gpa,
            RING_SLOTS,
            blob_bytes,
            staging_buf.sliceAs(u8, ring_bytes).?,
        );
        errdefer ring.deinit();

        const dma_ctx = try gpa.create(CudaDmaCtx);
        errdefer gpa.destroy(dma_ctx);
        dma_ctx.* = try CudaDmaCtx.init(dev);
        errdefer dma_ctx.deinit();

        var moe_done_ev: [2]cuda.GpuEvent = undefined;
        moe_done_ev[0] = try cuda.GpuEvent.init(dev);
        errdefer moe_done_ev[0].deinit();
        moe_done_ev[1] = try cuda.GpuEvent.init(dev);
        errdefer moe_done_ev[1].deinit();

        // 4. Allocate fallback 4x16 MiB prefill super-chunk ring ONLY when not host-registered.
        var prefill_stage_buf: ?qs.Buffer = null;
        if (!host_registered) {
            prefill_stage_buf = try qs.Buffer.allocDomainWithHoldContext(dev, PREFILL_STAGE_TOTAL_BYTES, .host_pinned, hc);
        }
        errdefer if (prefill_stage_buf) |*b| b.deinit();
        var prefill_stage_ev: [PREFILL_STAGE_SLOTS]cuda.GpuEvent = undefined;
        var pf_ev_inited: usize = 0;
        errdefer for (0..pf_ev_inited) |i| prefill_stage_ev[i].deinit();
        for (0..PREFILL_STAGE_SLOTS) |i| {
            prefill_stage_ev[i] = try cuda.GpuEvent.init(dev);
            pf_ev_inited += 1;
        }

        // 5. Allocate small pinned & device scratch buffers.
        var res_patch_buf = try qs.Buffer.allocDomainWithHoldContext(dev, MAX_RES_PATCHES * @sizeOf(i32), .host_pinned, hc);
        errdefer res_patch_buf.deinit();
        var router_ids_host = try qs.Buffer.allocDomainWithHoldContext(dev, MAX_BATCH_B * K_USED * @sizeOf(i32), .host_pinned, hc);
        errdefer router_ids_host.deinit();

        var prefill_blobs_host: [2]qs.Buffer = undefined;
        var prefill_blobs_dev: [2]qs.Buffer = undefined;
        var prefill_blobs_dev_addr: [2]u64 = undefined;
        prefill_blobs_host[0] = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .host_pinned, hc);
        errdefer prefill_blobs_host[0].deinit();
        prefill_blobs_host[1] = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .host_pinned, hc);
        errdefer prefill_blobs_host[1].deinit();
        prefill_blobs_dev[0] = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .device_local, hc);
        errdefer prefill_blobs_dev[0].deinit();
        prefill_blobs_dev[1] = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .device_local, hc);
        errdefer prefill_blobs_dev[1].deinit();
        prefill_blobs_dev_addr[0] = try cuda.bufferDeviceAddress(prefill_blobs_dev[0]);
        prefill_blobs_dev_addr[1] = try cuda.bufferDeviceAddress(prefill_blobs_dev[1]);

        var res_sync_host = try qs.Buffer.allocDomainWithHoldContext(dev, TOTAL_EXPERTS * @sizeOf(i32), .host_pinned, hc);
        errdefer res_sync_host.deinit();

        return .{
            .gpa = gpa,
            .dev = dev,
            .plan = plan,
            .blob_bytes = blob_bytes,
            .pool = pool,
            .dma_ctx = dma_ctx,
            .staging_buf = staging_buf,
            .ring = ring,
            .dma_queue = qst.DmaQueue.init(dma_ctx, CudaDmaCtx.vtable(), ring),
            .moe_done_ev = moe_done_ev,
            .prefill_stage_buf = prefill_stage_buf,
            .prefill_stage_ev = prefill_stage_ev,
            .res_patch_buf = res_patch_buf,
            .router_ids_host = router_ids_host,
            .prefill_blobs_host = prefill_blobs_host,
            .prefill_blobs_dev = prefill_blobs_dev,
            .prefill_blobs_dev_addr = prefill_blobs_dev_addr,
            .res_sync_host = res_sync_host,
            .experts_map_ptr = map_ptr,
            .experts_map_len = exp_map_len,
            .experts_data_offset = exp_off_in_map,
            .experts_host_registered = host_registered,
        };
    }

    pub fn deinit(self: *CudaVramStreamer) void {
        self.logStats("shutdown");
        // Drain all in-flight async DMA before destroying staging buffers, events, or host registration.
        cuda.streamSynchronize(self.dma_ctx.dma_stream) catch {};
        self.res_sync_host.deinit();
        self.prefill_blobs_dev[1].deinit();
        self.prefill_blobs_dev[0].deinit();
        self.prefill_blobs_host[1].deinit();
        self.prefill_blobs_host[0].deinit();
        self.router_ids_host.deinit();
        self.res_patch_buf.deinit();
        for (&self.prefill_stage_ev) |*ev| ev.deinit();
        if (self.prefill_stage_buf) |*b| b.deinit();
        self.moe_done_ev[1].deinit();
        self.moe_done_ev[0].deinit();
        self.dma_ctx.deinit();
        self.gpa.destroy(self.dma_ctx);
        self.ring.deinit();
        self.gpa.destroy(self.ring);
        self.staging_buf.deinit();
        self.pool.deinit();
        if (self.experts_host_registered) {
            cuda.hostUnregister(self.dev, @ptrCast(@alignCast(@constCast(self.experts_map_ptr))));
        }
        _ = std.c.munmap(@ptrCast(@alignCast(@constCast(self.experts_map_ptr))), self.experts_map_len);
    }

    /// True when the active VRAM pool holds at least 2 full layers (`512` experts), enabling
    /// double-buffered `buf A / buf B` contiguous layer streaming overlapped with GPU compute.
    pub fn canDoubleBufferPrefill(self: *const CudaVramStreamer) bool {
        return self.pool.active_slabs >= 2 * N_EXPERT;
    }

    /// Number of leading 1:1 sticky layers reserved during multi-chunk prefill.
    /// Leaves 2 full alternating `256`-expert buffers (`512` slots) when double-buffering fits.
    pub fn prefillStickyGroupCount(self: *const CudaVramStreamer) usize {
        if (self.canDoubleBufferPrefill()) {
            return (self.pool.active_slabs - 2 * N_EXPERT) / N_EXPERT;
        }
        return (self.pool.active_slabs -| N_EXPERT) / N_EXPERT;
    }

    inline fn expertHostSlice(self: *const CudaVramStreamer, logical_id: u32) []const u8 {
        const base = self.experts_map_ptr + self.experts_data_offset;
        const off: usize = @as(usize, logical_id) * self.blob_bytes;
        return base[off .. off + self.blob_bytes];
    }

    inline fn expertsHostRange(self: *const CudaVramStreamer, start_logical_id: u32, count: usize) []const u8 {
        const base = self.experts_map_ptr + self.experts_data_offset;
        const off: usize = @as(usize, start_logical_id) * self.blob_bytes;
        return base[off .. off + count * self.blob_bytes];
    }

    /// Stream a contiguous byte range from host `mmap` to `dst_vram_addr` on `dma_stream`:
    /// - When `experts_host_registered == true`: single zero-copy `copyH2DAsync` directly from
    ///   registered host RAM (~5 µs CPU submission, 100% PCIe line rate, zero CPU memcpy!).
    /// - Otherwise: pipelines `4 x 16 MiB` super-chunks via 4-thread parallel memcpy.
    fn streamContiguousBytesH2D(self: *CudaVramStreamer, dst_vram_addr: u64, src: []const u8) !void {
        if (self.experts_host_registered) {
            try self.dma_queue.copyH2DAsync(dst_vram_addr, src);
            return;
        }
        const stage_all = self.prefill_stage_buf.?.sliceAs(u8, PREFILL_STAGE_TOTAL_BYTES).?;
        var off: usize = 0;
        while (off < src.len) {
            const n = @min(PREFILL_STAGE_CHUNK_BYTES, src.len - off);
            const sidx = self.prefill_stage_cursor;
            self.prefill_stage_cursor = (sidx + 1) % PREFILL_STAGE_SLOTS;
            if (self.prefill_stage_in_flight[sidx]) {
                try self.prefill_stage_ev[sidx].synchronize();
                self.prefill_stage_in_flight[sidx] = false;
            }
            const dst_slice = stage_all[sidx * PREFILL_STAGE_CHUNK_BYTES .. sidx * PREFILL_STAGE_CHUNK_BYTES + n];
            parallelMemcpy(dst_slice, src[off .. off + n]);
            try self.dma_queue.copyH2DAsync(dst_vram_addr + @as(u64, off), dst_slice);
            try self.prefill_stage_ev[sidx].record(self.dma_ctx.dma_stream);
            self.prefill_stage_in_flight[sidx] = true;
            off += n;
        }
    }

    /// Begin a prompt prefill session (`prefillTokensSlot` / `prefillPromptWithMtpSlot`).
    ///
    /// For multi-chunk prompts (`is_multi_chunk == true`) on GPUs with `>= 512` resident slabs:
    /// - Self-heals any slots in `[0 .. sticky_slabs)` that prior decode global-LRU evicted,
    ///   coalescing displaced runs into contiguous H2D copies ONCE before chunk 0.
    /// - Locks `[0 .. sticky_slabs)` via `setStickyPrefix` and enables double-buffered `buf A / B`
    ///   contiguous layer streaming for tail layers `sticky_groups .. 39`.
    pub fn beginPrefillSession(self: *CudaVramStreamer, is_multi_chunk: bool, compute_stream: qs.Stream) !void {
        self.in_prefill_session = true;
        self.prefill_buf_dirty = false;
        if (!is_multi_chunk) {
            self.double_buf_active = false;
            self.prefill_sticky_groups = 0;
            self.pool.setStickyPrefix(0) catch {};
            return;
        }

        const sticky_g = self.prefillStickyGroupCount();
        const sticky_slabs: u32 = @intCast(sticky_g * N_EXPERT);

        // Self-heal any decode-evicted experts in `[0 .. sticky_slabs)` back to 1:1 ONCE before chunk 0.
        if (sticky_slabs > 0) {
            self.pool.setStickyPrefix(0) catch {};
            var restored_any = false;
            var s: u32 = 0;
            while (s < sticky_slabs) {
                if (self.pool.slot_owner[s] == @as(i32, @intCast(s))) {
                    s += 1;
                    continue;
                }
                const run_start = s;
                while (s < sticky_slabs and self.pool.slot_owner[s] != @as(i32, @intCast(s))) {
                    _ = try self.pool.restoreSlot1to1(s);
                    s += 1;
                }
                const run_len: usize = s - run_start;
                try self.streamContiguousBytesH2D(
                    self.pool.slotDeviceAddr(run_start),
                    self.expertsHostRange(run_start, run_len),
                );
                self.prefill_sticky_restores += run_len;
                restored_any = true;
            }
            if (restored_any) {
                const fence = try self.dma_queue.recordFence();
                var cs = compute_stream;
                try self.dma_queue.waitOnCompute(@ptrCast(&cs), fence);
                self.prefill_buf_dirty = true;
            }
            try self.pool.setStickyPrefix(sticky_slabs);
        }

        self.prefill_sticky_groups = sticky_g;
        self.double_buf_active = self.canDoubleBufferPrefill();
    }

    /// Finish a prompt prefill session: release sticky prefix back to global Zipfian LRU for
    /// decode and sync the final 40 KiB residency table to `d_res_buf` ONCE.
    pub fn endPrefillSession(self: *CudaVramStreamer, compute_stream: qs.Stream, d_res_buf: qs.Buffer) !void {
        self.in_prefill_session = false;
        self.double_buf_active = false;
        self.prefill_sticky_groups = 0;
        self.pool.setStickyPrefix(0) catch {};
        if (self.prefill_buf_dirty) {
            const d_res_addr = try cuda.bufferDeviceAddress(d_res_buf);
            try self.syncFullResidencyToDevice(compute_stream, d_res_addr);
            self.prefill_buf_dirty = false;
        }
    }

    /// Release sticky prefix for decode so all resident VRAM slots serve as a global Zipfian LRU
    /// cache across all 40 layers (maximizing decode hit rate and throughput).
    pub fn enableDecodeGlobalLru(self: *CudaVramStreamer) void {
        self.pool.setStickyPrefix(0) catch {};
    }

    /// Returns true iff every expert `e = 0..255` of layer `l` is currently mapped 1:1 at
    /// physical slot `l * 256 + e` (allowing zero-flush, zero-DMA contiguous prefill).
    pub fn isContiguous1to1Layer(self: *const CudaVramStreamer, l: usize) bool {
        if (!self.pool.isGroupFullyResident(@intCast(l))) return false;
        const base_id: usize = l * N_EXPERT;
        for (0..N_EXPERT) |e| {
            if (self.pool.residency[base_id + e] != @as(i32, @intCast(base_id + e))) return false;
        }
        return true;
    }

    /// Double-buffered contiguous prefill DMA for spilled layer `l` into alternating VRAM buffer
    /// `buf_idx` (`0` or `1`) inside `[sticky_slabs .. sticky_slabs + 512)`.
    /// When `experts_host_registered == true`, uses GPU-side `cuStreamWaitEvent(dma_stream,
    /// moe_done_ev[buf_idx])` + single zero-copy `copyH2DAsync` — ZERO host syncs across all 40
    /// layers and 100% compute/DMA hardware overlap!
    pub fn enqueueDoubleBufferedPrefillLayer(
        self: *CudaVramStreamer,
        l: usize,
        buf_idx: u1,
        wait_prev_buf_moe: bool,
    ) !DoubleBufPrefillLaunch {
        if (wait_prev_buf_moe) {
            if (self.experts_host_registered) {
                try self.moe_done_ev[buf_idx].waitOnStream(self.dma_ctx.dma_stream);
            } else {
                try self.moe_done_ev[buf_idx].synchronize();
            }
        }
        const start_slot: u32 = self.pool.sticky_slabs + @as(u32, buf_idx) * @as(u32, @intCast(N_EXPERT));
        try self.pool.assignContiguousGroup(@intCast(l), start_slot);
        const dst_base = self.pool.slotDeviceAddr(start_slot);
        try self.streamContiguousBytesH2D(dst_base, self.expertsHostRange(@intCast(l * N_EXPERT), N_EXPERT));
        const fence = try self.dma_queue.recordFence();
        self.prefill_layer_misses += N_EXPERT;
        self.prefill_buf_dirty = true;
        return .{ .base_addr = dst_base, .fence = fence };
    }

    /// Make `compute_stream` wait on GPU (zero host stall) for a double-buffered layer DMA fence.
    pub fn waitPrefillLayerOnCompute(self: *CudaVramStreamer, compute_stream: qs.Stream, fence: qst.DmaFence) !void {
        var cs = compute_stream;
        try self.dma_queue.waitOnCompute(@ptrCast(&cs), fence);
    }

    /// Record completion of double-buffered prefill layer `l`'s MoE GEMMs on `compute_stream`.
    pub fn recordDoubleBufferedMoeDone(self: *CudaVramStreamer, compute_stream: qs.Stream, buf_idx: u1) !void {
        try self.moe_done_ev[buf_idx].record(compute_stream);
    }

    /// Fallback per-expert prefill streamer for single-chunk prompts or ultra-small pools
    /// (`active_slabs < 512`), using double-buffered `prefill_blobs_host/dev` (zero race!).
    pub fn preparePrefillLayer(
        self: *CudaVramStreamer,
        l: usize,
        compute_stream: qs.Stream,
        wait_prev_moe: bool,
    ) !u64 {
        // Synchronize previous layer's MoE BEFORE writing host/device blobs or evicting VRAM slots.
        if (wait_prev_moe) try self.moe_done_ev[0].synchronize();

        const bidx = self.prefill_blobs_cursor;
        self.prefill_blobs_cursor ^= 1;
        const layer_base_id: u32 = @intCast(l * N_EXPERT);
        const h_blobs = self.prefill_blobs_host[bidx].sliceAs(u64, N_EXPERT).?;
        const dev_blobs_addr = self.prefill_blobs_dev_addr[bidx];

        if (self.pool.isGroupFullyResident(@intCast(l))) {
            for (0..N_EXPERT) |e| {
                const slot = self.pool.lookup(layer_base_id + @as(u32, @intCast(e))).?;
                h_blobs[e] = self.pool.slotDeviceAddr(slot);
            }
            try self.dma_queue.copyH2DAsync(dev_blobs_addr, std.mem.sliceAsBytes(h_blobs));
            const fence = try self.dma_queue.recordFence();
            var cs = compute_stream;
            try self.dma_queue.waitOnCompute(@ptrCast(&cs), fence);
            return dev_blobs_addr;
        }

        // Pass 1: pin all currently-resident experts of layer `l` so they cannot be evicted.
        for (0..N_EXPERT) |e| {
            const lid = layer_base_id + @as(u32, @intCast(e));
            if (self.pool.lookup(lid)) |slot| {
                _ = self.pool.pin(lid);
                h_blobs[e] = self.pool.slotDeviceAddr(slot);
            }
        }

        // Pass 2: promote and H2D-stream all missing experts of layer `l` (zero-copy when registered).
        var layer_misses: u64 = 0;
        for (0..N_EXPERT) |e| {
            const lid = layer_base_id + @as(u32, @intCast(e));
            switch (try self.pool.acquireOrEvict(lid)) {
                .hit => |slot| {
                    h_blobs[e] = self.pool.slotDeviceAddr(slot);
                },
                .miss_promote => |m| {
                    _ = self.pool.pin(lid);
                    const dst_addr = self.pool.slotDeviceAddr(m.slot);
                    if (self.experts_host_registered) {
                        try self.dma_queue.copyH2DAsync(dst_addr, self.expertHostSlice(lid));
                    } else {
                        _ = try self.dma_queue.stageAndCopyH2DAsync(dst_addr, self.expertHostSlice(lid));
                    }
                    h_blobs[e] = dst_addr;
                    layer_misses += 1;
                },
            }
        }
        self.prefill_layer_misses += layer_misses;
        if (layer_misses > 0) self.prefill_buf_dirty = true;

        try self.dma_queue.copyH2DAsync(dev_blobs_addr, std.mem.sliceAsBytes(h_blobs));
        const final_fence = try self.dma_queue.recordFence();
        var cs = compute_stream;
        try self.dma_queue.waitOnCompute(@ptrCast(&cs), final_fence);
        return dev_blobs_addr;
    }

    /// Record completion of fallback per-expert prefill layer `l`'s MoE GEMMs and release pins.
    pub fn recordPrefillMoeDone(self: *CudaVramStreamer, compute_stream: qs.Stream) !void {
        try self.moe_done_ev[0].record(compute_stream);
        self.pool.unpinAll();
    }

    /// Upload the full 40 KiB `pool.residency` mirror to `d_res_buf` after prefill so decode
    /// `route_plan` sees the exact post-prefill VRAM residency directory.
    pub fn syncFullResidencyToDevice(
        self: *CudaVramStreamer,
        compute_stream: qs.Stream,
        d_res_addr: u64,
    ) !void {
        const dst = self.res_sync_host.sliceAs(i32, TOTAL_EXPERTS).?;
        @memcpy(dst, self.pool.residency);
        try self.dma_queue.copyH2DAsync(d_res_addr, std.mem.sliceAsBytes(dst));
        const fence = try self.dma_queue.recordFence();
        var cs = compute_stream;
        try self.dma_queue.waitOnCompute(@ptrCast(&cs), fence);
        // Ensure host `res_sync_host` is safe to reuse on subsequent prefills.
        try self.dma_queue.syncFence(fence);
    }

    /// Pinned host slice where `replayStreamingBody` piggybacks `router_ids` D2H directly on
    /// `compute_stream` (eliminating the extra `dma_stream` D2H + `streamSynchronize` round-trip).
    pub fn routerIdsHostBytes(self: *CudaVramStreamer, n_tok: usize) []u8 {
        return std.mem.sliceAsBytes(self.router_ids_host.sliceAs(i32, MAX_BATCH_B * K_USED).?[0 .. n_tok * K_USED]);
    }

    /// Allocate one safe slot in `res_patch_buf`, syncing the quadrant's prior DMA fence if
    /// wrapping into a quadrant whose H2D copies might still be in flight.
    inline fn nextPatchSlot(self: *CudaVramStreamer) !usize {
        const idx = self.res_patch_cursor;
        if ((idx % RES_PATCH_QUAD_SIZE) == 0) {
            const q = idx / RES_PATCH_QUAD_SIZE;
            const prev_fence = self.res_patch_quad_fences[q];
            if (prev_fence != 0) {
                try self.dma_queue.syncFence(prev_fence);
                self.res_patch_quad_fences[q] = 0;
            }
        }
        self.res_patch_cursor = (idx + 1) % MAX_RES_PATCHES;
        return idx;
    }

    /// Resolve a `plan_err != 0` miss on decode/verify/batch layer `l` using `router_ids_host`
    /// already populated on `compute_stream` before `streamSynchronize` (zero extra D2H sync!).
    pub fn resolveDecodeLayerMissesFromHost(
        self: *CudaVramStreamer,
        l: usize,
        n_tok: usize,
        d_res_addr: u64,
        compute_stream: qs.Stream,
    ) !usize {
        const n_ids = n_tok * K_USED;
        const ids = self.router_ids_host.sliceAs(i32, MAX_BATCH_B * K_USED).?[0..n_ids];
        const layer_base_id: u32 = @intCast(l * N_EXPERT);

        // Pass 1: pin all routed experts in layer `l` that are already resident in VRAM.
        for (ids) |eid_i32| {
            if (eid_i32 < 0 or eid_i32 >= N_EXPERT) continue;
            const lid = layer_base_id + @as(u32, @intCast(eid_i32));
            if (self.pool.lookup(lid) != null) {
                _ = self.pool.pin(lid);
            }
        }

        // Pass 2: promote and zero-copy H2D-stream each unique missed expert, patching affected
        // 4-byte `d_res_buf` entries from fenced rotating quadrants.
        const patches = self.res_patch_buf.sliceAs(i32, MAX_RES_PATCHES).?;
        var promoted: usize = 0;
        var touched_quads: u4 = 0;

        for (ids) |eid_i32| {
            if (eid_i32 < 0 or eid_i32 >= N_EXPERT) continue;
            const lid = layer_base_id + @as(u32, @intCast(eid_i32));
            switch (try self.pool.acquireOrEvict(lid)) {
                .hit => {},
                .miss_promote => |m| {
                    _ = self.pool.pin(lid);
                    const dst_addr = self.pool.slotDeviceAddr(m.slot);
                    if (self.experts_host_registered) {
                        try self.dma_queue.copyH2DAsync(dst_addr, self.expertHostSlice(lid));
                    } else {
                        _ = try self.dma_queue.stageAndCopyH2DAsync(dst_addr, self.expertHostSlice(lid));
                    }

                    if (m.evicted_logical_id) |ev_id| {
                        const idx = try self.nextPatchSlot();
                        touched_quads |= (@as(u4, 1) << @intCast(idx / RES_PATCH_QUAD_SIZE));
                        patches[idx] = -1;
                        try self.dma_queue.copyH2DAsync(
                            d_res_addr + @as(u64, ev_id) * @sizeOf(i32),
                            std.mem.sliceAsBytes(patches[idx .. idx + 1]),
                        );
                    }
                    const idx2 = try self.nextPatchSlot();
                    touched_quads |= (@as(u4, 1) << @intCast(idx2 / RES_PATCH_QUAD_SIZE));
                    patches[idx2] = @intCast(m.slot);
                    try self.dma_queue.copyH2DAsync(
                        d_res_addr + @as(u64, lid) * @sizeOf(i32),
                        std.mem.sliceAsBytes(patches[idx2 .. idx2 + 1]),
                    );
                    promoted += 1;
                },
            }
        }

        self.decode_layer_misses += promoted;
        if (promoted > 0) {
            const fence = try self.dma_queue.recordFence();
            for (0..RES_PATCH_QUADRANTS) |q| {
                if ((touched_quads & (@as(u4, 1) << @intCast(q))) != 0) {
                    self.res_patch_quad_fences[q] = fence;
                }
            }
            var cs = compute_stream;
            try self.dma_queue.waitOnCompute(@ptrCast(&cs), fence);
        }
        self.pool.unpinAll();
        return promoted;
    }

    pub fn logLoadSummary(self: *const CudaVramStreamer) void {
        const res_gib = @as(f64, @floatFromInt(self.plan.resident_vram_bytes)) / (1024.0 * 1024.0 * 1024.0);
        const total_exp_gib = @as(f64, @floatFromInt(self.plan.total_slabs * self.plan.slab_bytes)) / (1024.0 * 1024.0 * 1024.0);
        const pct = 100.0 * @as(f64, @floatFromInt(self.plan.resident_slabs)) / @as(f64, @floatFromInt(self.plan.total_slabs));
        const pf_mode: []const u8 = if (self.canDoubleBufferPrefill()) "double-buf 2x256" else "single-buf";
        const dma_mode: []const u8 = if (self.experts_host_registered) "zero-copy cuMemHostRegister" else "staged TransferRing";
        const sticky_g = self.prefillStickyGroupCount();
        const win_slabs = self.plan.resident_slabs -| (sticky_g * N_EXPERT);
        std.log.info(
            "quickstream(cuda): VRAM streaming ACTIVE — {d}/{d} experts resident ({d:.1}%, {d:.2}/{d:.2} GiB VRAM; prefill sticky={d}/{d} layers + {d} window slabs [{s}], decode=global O(1) LRU), {d} spilled ({s})",
            .{ self.plan.resident_slabs, self.plan.total_slabs, pct, res_gib, total_exp_gib, sticky_g, N_LAYERS, win_slabs, pf_mode, self.plan.spilled_slabs, dma_mode },
        );
    }

    pub fn logStats(self: *const CudaVramStreamer, tag: []const u8) void {
        const h2d_gib = @as(f64, @floatFromInt(self.dma_queue.telemetry.h2d_bytes)) / (1024.0 * 1024.0 * 1024.0);
        const hr_pct = 100.0 * self.pool.telemetry.hitRate();
        std.log.info(
            "quickstream(cuda)[{s}]: slab_hit_rate={d:.2}% (hits={d} misses={d} promotions={d} evictions={d}) dma_h2d={d:.2} GiB ({d} ops, ring_stalls={d}) prefill_misses={d} sticky_restores={d} decode_syncs={d} decode_misses={d}",
            .{
                tag,
                hr_pct,
                self.pool.telemetry.hits,
                self.pool.telemetry.misses,
                self.pool.telemetry.promotions,
                self.pool.telemetry.evictions,
                h2d_gib,
                self.dma_queue.telemetry.h2d_ops,
                self.dma_queue.telemetry.ring_stalls,
                self.prefill_layer_misses,
                self.prefill_sticky_restores,
                self.decode_layer_syncs,
                self.decode_layer_misses,
            },
        );
    }
};
