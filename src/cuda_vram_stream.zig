// SPDX-License-Identifier: Apache-2.0
//! CUDA GPU VRAM Streaming Adapter for `quicksilver-ai/qwen4` (quicksilver#2213).
//!
//! Bridges `quickstream` (`VramBudgetPlan`, `VramSlabPool`, `TransferRing`, `DmaQueue`,
//! `adviseWillNeed`) to `quicksilver`'s runtime-only CUDA Driver API (`qs.backend.cuda`):
//! - Single-owner fail-closed VRAM budget planning via `cuMemGetInfo_v2` (+ optional
//!   `QS_VRAM_BUDGET_MIB` override) keeping INT8 KV intact (never FP4 KV).
//! - Dedicated non-blocking CUDA DMA copy stream (`dma_stream`) + 16-slot `.host_pinned`
//!   `TransferRing` (~28 MiB pinned host RAM) + 32-slot hardware `CUevent` ring.
//! - Read-only `mmap` of the `.basalt` `experts` section (`MAP_PRIVATE`, `MADV_WILLNEED`
//!   on the spilled cold tail) so host RSS stays minimal and boot stays fast.
//! - Zero-allocation hot path for both prefill (overlapped per-layer DMA behind GDN/QSA
//!   compute) and decode/verify/batch (`T=1..16` on-demand LRU promote + 4-byte `d_res_buf`
//!   patching with zero CUDA Graph recapture).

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

/// Pinned staging ring depth (16 x 1.69 MiB = 27 MiB pinned host RAM).
pub const RING_SLOTS: usize = 16;
/// Hardware `CUevent` ring depth (far exceeds RING_SLOTS + extra compute-wait fences).
pub const EVENT_RING: usize = 256;
/// Rotating pinned ring for 4-byte `d_res_buf` patches (avoids host syncFence stall on decode misses).
const MAX_RES_PATCHES: usize = 4096;

/// Safety VRAM headroom reserved for CUDA context, cubins, graph nodes, and allocator slack.
pub const DEFAULT_VRAM_HEADROOM_BYTES: usize = 768 << 20;

/// Optional user VRAM cap from `QS_VRAM_BUDGET_MIB` (read once at init, never on hot paths).
pub fn envVramBudgetBytes() ?usize {
    const raw = std.c.getenv("QS_VRAM_BUDGET_MIB") orelse return null;
    const s = std.mem.sliceTo(raw, 0);
    if (s.len == 0) return null;
    const mib = std.fmt.parseInt(usize, s, 10) catch return null;
    if (mib == 0) return null;
    return std.math.mul(usize, mib, 1024 * 1024) catch null;
}

/// Concrete `quickstream.DmaVTable` backend driving a dedicated CUDA non-blocking copy stream
/// and a pre-allocated ring of hardware `CUevent` fences.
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

/// Single-owner CUDA VRAM streaming engine wired into `CudaExecutor` and `PrefillState`.
pub const CudaVramStreamer = struct {
    gpa: Allocator,
    plan: qst.VramBudgetPlan,
    blob_bytes: usize,
    pool: qst.VramSlabPool,
    dma_ctx: *CudaDmaCtx,
    staging_buf: qs.Buffer,
    ring: *qst.TransferRing,
    dma_queue: qst.DmaQueue,
    moe_done_ev: cuda.GpuEvent,

    // Small pre-allocated pinned & device scratch buffers (zero hot-path allocations).
    res_patch_buf: qs.Buffer, // [MAX_RES_PATCHES]i32 pinned rotating ring
    res_patch_cursor: usize = 0,
    router_ids_host: qs.Buffer, // [MAX_BATCH_B * K_USED]i32 pinned
    prefill_blobs_host: qs.Buffer, // [N_EXPERT]u64 pinned
    prefill_blobs_dev: qs.Buffer, // [N_EXPERT]u64 device_local
    prefill_blobs_dev_addr: u64,
    res_sync_host: qs.Buffer, // [TOTAL_EXPERTS]i32 pinned (40 KiB, for post-prefill full sync)

    // Read-only mmap of `.basalt` `experts` section on host.
    experts_map_ptr: [*]const u8,
    experts_map_len: usize,
    experts_data_offset: usize,

    // Live miss/sync counters for telemetry.
    prefill_layer_misses: u64 = 0,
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
            const reserve = already_allocated_vram +| (RING_SLOTS * blob_bytes) +| (128 << 20);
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
        // 1. Read-only mmap of the `.basalt` `experts` section.
        const page_sz: u64 = std.heap.pageSize();
        const exp_map_off: u64 = sec_exp_offset & ~(page_sz - 1);
        const exp_off_in_map: usize = @intCast(sec_exp_offset - exp_map_off);
        const exp_map_len: usize = @intCast(sec_exp_bytes + (sec_exp_offset - exp_map_off));
        const mapped = std.c.mmap(
            null,
            exp_map_len,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            model_fd,
            @intCast(exp_map_off),
        );
        if (mapped == std.c.MAP_FAILED) return error.ReadFailed;
        const map_ptr: [*]const u8 = @ptrCast(mapped);
        errdefer _ = std.c.munmap(@ptrCast(@alignCast(@constCast(map_ptr))), exp_map_len);

        // Warm the initially spilled cold-tail experts in OS page cache asynchronously.
        const init_res_bytes = plan.resident_slabs * blob_bytes;
        const cold_tail_bytes = @as(usize, @intCast(sec_exp_bytes)) -| init_res_bytes;
        if (cold_tail_bytes > 0) {
            qst.adviseWillNeed(map_ptr + exp_off_in_map, init_res_bytes, cold_tail_bytes) catch {};
        }

        // 2. Initialize VramSlabPool and populate initial 1:1 resident prefix.
        // Prefill dynamically activates the sticky prefix to avoid Belady sequential-scan
        // thrashing; decode uses full global Zipfian LRU across all resident VRAM slots.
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

        // 3. Allocate pinned staging ring (`RING_SLOTS * blob_bytes` ~ 27 MiB) and DMA queue.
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

        var moe_done_ev = try cuda.GpuEvent.init(dev);
        errdefer moe_done_ev.deinit();

        // 4. Allocate tiny pinned & device scratch buffers.
        var res_patch_buf = try qs.Buffer.allocDomainWithHoldContext(dev, MAX_RES_PATCHES * @sizeOf(i32), .host_pinned, hc);
        errdefer res_patch_buf.deinit();
        var router_ids_host = try qs.Buffer.allocDomainWithHoldContext(dev, MAX_BATCH_B * K_USED * @sizeOf(i32), .host_pinned, hc);
        errdefer router_ids_host.deinit();
        var prefill_blobs_host = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .host_pinned, hc);
        errdefer prefill_blobs_host.deinit();
        var prefill_blobs_dev = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .device_local, hc);
        errdefer prefill_blobs_dev.deinit();
        const prefill_blobs_dev_addr = try cuda.bufferDeviceAddress(prefill_blobs_dev);
        var res_sync_host = try qs.Buffer.allocDomainWithHoldContext(dev, TOTAL_EXPERTS * @sizeOf(i32), .host_pinned, hc);
        errdefer res_sync_host.deinit();

        return .{
            .gpa = gpa,
            .plan = plan,
            .blob_bytes = blob_bytes,
            .pool = pool,
            .dma_ctx = dma_ctx,
            .staging_buf = staging_buf,
            .ring = ring,
            .dma_queue = qst.DmaQueue.init(dma_ctx, CudaDmaCtx.vtable(), ring),
            .moe_done_ev = moe_done_ev,
            .res_patch_buf = res_patch_buf,
            .router_ids_host = router_ids_host,
            .prefill_blobs_host = prefill_blobs_host,
            .prefill_blobs_dev = prefill_blobs_dev,
            .prefill_blobs_dev_addr = prefill_blobs_dev_addr,
            .res_sync_host = res_sync_host,
            .experts_map_ptr = map_ptr,
            .experts_map_len = exp_map_len,
            .experts_data_offset = exp_off_in_map,
        };
    }

    pub fn deinit(self: *CudaVramStreamer) void {
        self.logStats("shutdown");
        self.res_sync_host.deinit();
        self.prefill_blobs_dev.deinit();
        self.prefill_blobs_host.deinit();
        self.router_ids_host.deinit();
        self.res_patch_buf.deinit();
        self.moe_done_ev.deinit();
        self.dma_ctx.deinit();
        self.gpa.destroy(self.dma_ctx);
        self.ring.deinit();
        self.gpa.destroy(self.ring);
        self.staging_buf.deinit();
        self.pool.deinit();
        _ = std.c.munmap(@ptrCast(@alignCast(@constCast(self.experts_map_ptr))), self.experts_map_len);
    }

    /// Protect leading full layers during multi-chunk prefill to eliminate Belady sequential-scan
    /// thrashing while leaving `[sticky_slabs .. active_slabs)` as the streaming window.
    pub fn enablePrefillStickyPrefix(self: *CudaVramStreamer) void {
        const sticky_groups: u32 = @intCast((self.pool.active_slabs -| N_EXPERT) / N_EXPERT);
        self.pool.setStickyPrefix(sticky_groups * @as(u32, @intCast(N_EXPERT))) catch {};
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

    inline fn expertHostSlice(self: *const CudaVramStreamer, logical_id: u32) []const u8 {
        const base = self.experts_map_ptr + self.experts_data_offset;
        const off: usize = @as(usize, logical_id) * self.blob_bytes;
        return base[off .. off + self.blob_bytes];
    }

    /// Ensures all 256 experts of prefill layer `l` are resident in VRAM, streaming missing
    /// experts asynchronously on `dma_stream` while layer `l`'s pre-MoE attention runs on
    /// `compute_stream`. Returns the device address of `prefill_blobs_dev[0..256]` after
    /// enqueuing a GPU-side `cuStreamWaitEvent` on `compute_stream`.
    pub fn preparePrefillLayer(
        self: *CudaVramStreamer,
        l: usize,
        compute_stream: qs.Stream,
        wait_prev_moe: bool,
    ) !u64 {
        const layer_base_id: u32 = @intCast(l * N_EXPERT);
        const h_blobs = self.prefill_blobs_host.sliceAs(u64, N_EXPERT).?;

        if (self.pool.isGroupFullyResident(@intCast(l))) {
            // Fast path: all 256 experts of layer `l` already resident in VRAM -> 0 DMA!
            for (0..N_EXPERT) |e| {
                const slot = self.pool.lookup(layer_base_id + @as(u32, @intCast(e))).?;
                h_blobs[e] = self.pool.slotDeviceAddr(slot);
            }
            // Still upload the 2 KiB pointer array cleanly on `dma_stream` and fence `compute_stream`.
            if (wait_prev_moe) try self.moe_done_ev.synchronize();
            try self.dma_queue.copyH2DAsync(self.prefill_blobs_dev_addr, std.mem.sliceAsBytes(h_blobs));
            const fence = try self.dma_queue.recordFence();
            var cs = compute_stream;
            try self.dma_queue.waitOnCompute(@ptrCast(&cs), fence);
            return self.prefill_blobs_dev_addr;
        }

        // Wait for previous layer's MoE GEMMs to finish reading VRAM slots before evicting any slot.
        // Note: layer `l`'s GDN/QSA pre-MoE is already queued & running on `compute_stream` right now!
        if (wait_prev_moe) try self.moe_done_ev.synchronize();

        // Pass 1: pin all currently-resident experts of layer `l` so they cannot be evicted.
        for (0..N_EXPERT) |e| {
            const lid = layer_base_id + @as(u32, @intCast(e));
            if (self.pool.lookup(lid)) |slot| {
                _ = self.pool.pin(lid);
                h_blobs[e] = self.pool.slotDeviceAddr(slot);
            }
        }

        // Pass 2: promote and H2D-stream all missing experts of layer `l` through `TransferRing`.
        var last_fence: qst.DmaFence = 0;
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
                    last_fence = try self.dma_queue.stageAndCopyH2DAsync(dst_addr, self.expertHostSlice(lid));
                    h_blobs[e] = dst_addr;
                    layer_misses += 1;
                },
            }
        }
        self.prefill_layer_misses += layer_misses;

        // Upload the 2 KiB `blobs[0..256]` table on `dma_stream` and make `compute_stream` wait on GPU.
        try self.dma_queue.copyH2DAsync(self.prefill_blobs_dev_addr, std.mem.sliceAsBytes(h_blobs));
        const final_fence = try self.dma_queue.recordFence();
        var cs = compute_stream;
        try self.dma_queue.waitOnCompute(@ptrCast(&cs), final_fence);
        return self.prefill_blobs_dev_addr;
    }

    /// Record completion of prefill layer `l`'s MoE GEMMs on `compute_stream` and release pins.
    pub fn recordPrefillMoeDone(self: *CudaVramStreamer, compute_stream: qs.Stream) !void {
        try self.moe_done_ev.record(compute_stream);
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

    /// Resolve a `plan_err != 0` miss on decode/verify/batch layer `l` (called immediately after
    /// `layer_pre[l]` has synchronized on `compute_stream`, guaranteeing all prior layers `0..l-1`
    /// have completely finished reading VRAM slots).
    ///
    /// Reads the routed expert IDs (`n_tok * 8`), pins already-resident routed experts of layer `l`,
    /// promotes & H2D-streams every missed expert via `TransferRing` + `DmaQueue`, patches the
    /// affected 4-byte entries in `d_res_buf`, and makes `compute_stream` wait on the DMA fence.
    pub fn resolveDecodeLayerMisses(
        self: *CudaVramStreamer,
        l: usize,
        n_tok: usize,
        router_ids_dev: u64,
        d_res_addr: u64,
        compute_stream: qs.Stream,
    ) !usize {
        const n_ids = n_tok * K_USED;
        const ids = self.router_ids_host.sliceAs(i32, MAX_BATCH_B * K_USED).?[0..n_ids];
        try cuda.copyD2HAsync(self.dma_ctx.dma_stream, std.mem.sliceAsBytes(ids), router_ids_dev);
        try cuda.streamSynchronize(self.dma_ctx.dma_stream);

        const layer_base_id: u32 = @intCast(l * N_EXPERT);

        // Pass 1: pin all routed experts in layer `l` that are already resident in VRAM.
        for (ids) |eid_i32| {
            if (eid_i32 < 0 or eid_i32 >= N_EXPERT) continue;
            const lid = layer_base_id + @as(u32, @intCast(eid_i32));
            if (self.pool.lookup(lid) != null) {
                _ = self.pool.pin(lid);
            }
        }

        // Pass 2: promote and H2D-stream each unique missed expert, collecting 4-byte `d_res_buf` patches
        // into the rotating pinned ring (avoids blocking host `syncFence` — GPU waits via `waitOnCompute`).
        const patches = self.res_patch_buf.sliceAs(i32, MAX_RES_PATCHES).?;
        var promoted: usize = 0;

        for (ids) |eid_i32| {
            if (eid_i32 < 0 or eid_i32 >= N_EXPERT) continue;
            const lid = layer_base_id + @as(u32, @intCast(eid_i32));
            switch (try self.pool.acquireOrEvict(lid)) {
                .hit => {},
                .miss_promote => |m| {
                    _ = self.pool.pin(lid);
                    const dst_addr = self.pool.slotDeviceAddr(m.slot);
                    _ = try self.dma_queue.stageAndCopyH2DAsync(dst_addr, self.expertHostSlice(lid));

                    if (m.evicted_logical_id) |ev_id| {
                        const idx = self.res_patch_cursor;
                        self.res_patch_cursor = (idx + 1) % MAX_RES_PATCHES;
                        patches[idx] = -1;
                        try self.dma_queue.copyH2DAsync(
                            d_res_addr + @as(u64, ev_id) * @sizeOf(i32),
                            std.mem.sliceAsBytes(patches[idx .. idx + 1]),
                        );
                    }
                    const idx2 = self.res_patch_cursor;
                    self.res_patch_cursor = (idx2 + 1) % MAX_RES_PATCHES;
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
        const ring_mib = @as(f64, @floatFromInt(RING_SLOTS * self.blob_bytes)) / (1024.0 * 1024.0);
        const sticky_g: usize = (self.plan.resident_slabs -| N_EXPERT) / N_EXPERT;
        const win_slabs = self.plan.resident_slabs -| (sticky_g * N_EXPERT);
        std.log.info(
            "quickstream(cuda): VRAM streaming ACTIVE — {d}/{d} experts resident ({d:.1}%, {d:.2}/{d:.2} GiB VRAM; prefill sticky={d}/{d} layers + {d} window slabs, decode=global LRU), {d} spilled to mmap+DMA (ring={d:.1} MiB pinned)",
            .{ self.plan.resident_slabs, self.plan.total_slabs, pct, res_gib, total_exp_gib, sticky_g, N_LAYERS, win_slabs, self.plan.spilled_slabs, ring_mib },
        );
    }

    pub fn logStats(self: *const CudaVramStreamer, tag: []const u8) void {
        const h2d_gib = @as(f64, @floatFromInt(self.dma_queue.telemetry.h2d_bytes)) / (1024.0 * 1024.0 * 1024.0);
        const hr_pct = 100.0 * self.pool.telemetry.hitRate();
        std.log.info(
            "quickstream(cuda)[{s}]: slab_hit_rate={d:.2}% (hits={d} misses={d} promotions={d} evictions={d}) dma_h2d={d:.2} GiB ({d} ops, ring_stalls={d}) prefill_misses={d} decode_syncs={d} decode_misses={d}",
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
                self.decode_layer_syncs,
                self.decode_layer_misses,
            },
        );
    }
};
