// SPDX-License-Identifier: Apache-2.0
//! CUDA GPU VRAM Streaming Adapter for `quicksilver-ai/qwen4` (quicksilver#2213).
//!
//! Bridges `quickstream` (`VramSlabPool`, `TransferRing`, `DmaQueue`, `adviseWillNeed`) and
//! `quickplan` (`SlabFit` from single-owner `planCudaMemory`) to `quicksilver`'s runtime-only
//! CUDA Driver API (`qs.backend.cuda`):
//! - Sole memory planner: `quickplan.effectiveBudget` + `quickplan.fitSlabs` via `routes/cuda/plan.zig`
//!   (no second budget planner, no `QS_VRAM_BUDGET_MIB`, keeping INT8 KV intact — never FP4 KV).
//! - Dedicated non-blocking CUDA DMA copy stream (`dma_stream`) + 256-slot hardware `CUevent` ring,
//!   routing every H2D transfer through bounds-checked `cuda.copyH2DAsync(stream, buf, off, src)`.
//! - Split zero-copy RAII `cuda.HostRegistration` on private `mmap` of `.basalt` `experts`: registers
//!   the spilled cold tail synchronously (~2.9 s at 1M) for immediate 100% PCIe line-rate DMA
//!   and registers the resident prefix asynchronously on a background thread (~5 s faster boot!);
//!   automatically falls back to pinned `TransferRing` + `4 x 16 MiB` super-chunk staging on
//!   low-RAM or restricted-memlock hosts.
//! - Zero-allocation hot path for both prefill (self-healing 1:1 sticky prefix + true
//!   double-buffered `buf A / buf B` contiguous layer prefetch overlapped with `MoE(l-1) +
//!   Attn(l)` + sparse short-prompt streaming for `T <= 256`) and decode/verify/batch
//!   (`T=1..64` global O(1) 2-bit frequency-aware LRU with spin-poll `GpuEvent` sync,
//!   piggybacked `router_ids` D2H, bulk 1 KiB layer-slice `d_res_buf` patching, `abortPromote`
//!   rollback on failed fills, and fenced rotating patch quadrants).

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const qst = @import("quickstream");
const cuda = qs.backend.cuda;
const memory_plan = @import("memory_plan.zig");
const pack_fs = @import("shared/pack_fs.zig");

pub const N_LAYERS: usize = 40;
pub const N_EXPERT: usize = 256;
pub const K_USED: usize = 8;
pub const MAX_BATCH_B: usize = 16;
pub const MAX_WORK_ROWS: usize = 64;
pub const TOTAL_EXPERTS: usize = N_LAYERS * N_EXPERT;

/// Pinned decode fallback ring depth (16 x 1.69 MiB = 27 MiB; bypassed once host-registered).
pub const RING_SLOTS: usize = 16;
/// Fallback contiguous prefill super-chunk ring (4 x 16 MiB = 64 MiB; allocated ONLY if `HostRegistration` is unavailable).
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
/// Rotating pinned ring for bulk 1 KiB per-layer `d_res_buf` promotion uploads (`promoted >= 4`).
const LAYER_PATCH_SLOTS: usize = 4;

/// Minimum host RAM headroom left free before attempting `HostRegistration` on `experts` mmap.
const MIN_FREE_HOST_RAM_FOR_HOST_REGISTER: usize = 8 << 30;
/// Bounded spin-poll iterations before falling back to blocking `cuEventSynchronize` (~1–2 ms).
const SPIN_POLL_ITERS: usize = 200_000;

/// Query Linux `/proc/meminfo` `MemAvailable` in bytes via `pack_fs` (logs warning and returns 0 on error).
fn hostAvailableRamBytes(gpa: Allocator) usize {
    if (comptime @import("builtin").os.tag != .linux) return 0;
    const text = pack_fs.readOperatorFile(gpa, "/proc/meminfo", 256 * 1024) catch |err| {
        std.log.warn("quickstream(cuda): failed to read /proc/meminfo ({s}); falling back to staged H2D", .{@errorName(err)});
        return 0;
    };
    defer gpa.free(text);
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
    std.log.warn("quickstream(cuda): /proc/meminfo missing MemAvailable; falling back to staged H2D", .{});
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

/// Registered CUDA target buffer for checked `cuda.copyH2DAsync(stream, buf, offset, src)`.
pub const DmaTarget = struct {
    buf: qs.Buffer,
    base: u64,
    len: usize,
};

/// Concrete `quickstream.DmaVTable` backend driving a dedicated CUDA non-blocking copy stream
/// and a pre-allocated ring of 256 hardware `CUevent` fences. Every H2D transfer is validated
/// against a registered `qs.Buffer` via `cuda.copyH2DAsync(stream, buf, off, src)`.
pub const CudaDmaCtx = struct {
    dma_stream: qs.Stream,
    events: [EVENT_RING]cuda.GpuEvent,
    event_gen: [EVENT_RING]qst.DmaFence = @splat(0),
    targets: [4]?DmaTarget = @splat(null),
    n_targets: usize = 0,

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

    pub fn registerTarget(self: *CudaDmaCtx, buf: qs.Buffer, base: u64) error{TargetTableFull}!void {
        if (self.n_targets >= self.targets.len) return error.TargetTableFull;
        self.targets[self.n_targets] = .{ .buf = buf, .base = base, .len = buf.len };
        self.n_targets += 1;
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
        for (self.targets[0..self.n_targets]) |t_opt| {
            const t = t_opt orelse continue;
            if (dst_addr >= t.base) {
                const off_u64 = dst_addr - t.base;
                if (off_u64 <= t.len and src.len <= t.len - @as(usize, @intCast(off_u64))) {
                    cuda.copyH2DAsync(self.dma_stream, t.buf, @intCast(off_u64), src) catch return error.TransferFailed;
                    return;
                }
            }
        }
        return error.TransferFailed;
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
            cuda.streamSynchronize(self.dma_stream) catch return error.FenceFailed;
            return;
        }
        self.events[idx].waitOnStream(compute_stream.*) catch return error.FenceFailed;
    }

    fn sync(ctx: *anyopaque, fence: qst.DmaFence) qst.DmaError!void {
        const self: *CudaDmaCtx = @ptrCast(@alignCast(ctx));
        const idx = slotIndex(fence);
        if (self.event_gen[idx] != fence) {
            cuda.streamSynchronize(self.dma_stream) catch return error.FenceFailed;
            return;
        }
        self.events[idx].synchronize() catch return error.FenceFailed;
    }

    fn syncAll(ctx: *anyopaque) qst.DmaError!void {
        const self: *CudaDmaCtx = @ptrCast(@alignCast(ctx));
        cuda.streamSynchronize(self.dma_stream) catch return error.FenceFailed;
    }

    const cuda_dma_vtable: qst.DmaVTable = .{
        .copyH2DAsync = copyH2D,
        .recordFence = record,
        .waitOnCompute = waitOnCompute,
        .syncFence = sync,
        .syncStream = syncAll,
    };
};

pub const DoubleBufPrefillLaunch = struct {
    base_addr: u64,
    fence: qst.DmaFence,
};

/// Background thread state for asynchronous RAII `cuda.HostRegistration` of the initially-resident
/// prefix range `[0 .. prefix_reg_len)` so server startup only waits on the smaller spilled tail.
const BgPrefixRegister = struct {
    dev: qs.Device,
    ptr: *anyopaque,
    len: usize,
    reg: ?cuda.HostRegistration = null,
    done_flag: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    fn worker(self: *BgPrefixRegister) void {
        if (cuda.HostRegistration.init(self.dev, self.ptr, self.len)) |r| {
            self.reg = r;
            self.done_flag.store(true, .release);
        } else |err| {
            std.log.warn("quickstream(cuda): background prefix HostRegistration failed ({s}); using staged H2D", .{@errorName(err)});
        }
    }

    fn start(self: *BgPrefixRegister) void {
        self.thread = std.Thread.spawn(.{}, worker, .{self}) catch null;
    }

    fn joinAndUnregister(self: *BgPrefixRegister) void {
        if (self.thread) |thr| {
            thr.join();
            self.thread = null;
        }
        if (self.reg) |*r| {
            r.deinit();
            self.reg = null;
        }
        self.done_flag.store(false, .release);
    }
};

/// Single-owner CUDA VRAM streaming engine wired into `CudaExecutor` and `PrefillState`.
pub const CudaVramStreamer = struct {
    gpa: Allocator,
    dev: qs.Device,
    fit: qs.quickplan.SlabFit,
    blob_bytes: usize,
    pool: qst.VramSlabPool,
    dma_ctx: *CudaDmaCtx,
    staging_buf: qs.Buffer,
    ring: *qst.TransferRing,
    dma_queue: qst.DmaQueue,

    // Hardware events: double-buffered prefill MoE completion + fast spin-poll decode sync.
    moe_done_ev: [2]cuda.GpuEvent,
    layer_sync_ev: cuda.GpuEvent,
    /// Latched true if a residency-table sync or rollback (`abortPromote` / `endPrefillSession`)
    /// fails so subsequent steps fail closed with `error.StreamCorrupted` (#362 B4).
    unusable: bool = false,
    /// Test-only fault-injection hook (compiled out of served builds): fail the next
    /// `endPrefillSession` residency sync so tests verify the decode path fails closed (#362).
    fail_next_residency_sync: if (builtin.is_test) bool else void = if (builtin.is_test) false else {},

    // Optional fallback 4x16 MiB contiguous super-chunk ring (allocated ONLY if tail isn't registered).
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
    res_layer_patch_buf: qs.Buffer, // [LAYER_PATCH_SLOTS * N_EXPERT]i32 pinned (bulk 1 KiB layer upload)
    res_layer_patch_cursor: usize = 0,
    res_layer_patch_fences: [LAYER_PATCH_SLOTS]qst.DmaFence = @splat(0),
    router_ids_host: qs.Buffer, // [MAX_WORK_ROWS * K_USED]i32 pinned
    router_ids_host_addr: u64,
    prefill_counts_host: qs.Buffer, // [N_EXPERT + 1]i32 pinned (1 KiB `tb.off` bounds, sparse short-prompt prefill)
    prefill_blobs_host: [2]qs.Buffer, // [N_EXPERT]u64 pinned (double-buffered)
    prefill_blobs_dev: [2]qs.Buffer, // [N_EXPERT]u64 device_local (double-buffered)
    prefill_blobs_dev_addr: [2]u64,
    prefill_blobs_cursor: u1 = 0,
    res_sync_host: qs.Buffer, // [TOTAL_EXPERTS]i32 pinned (40 KiB, for post-prefill full sync)

    // Private mmap of `.basalt` `experts` section on host with split sync-tail / async-prefix
    // RAII `cuda.HostRegistration`.
    experts_map_ptr: [*]const u8,
    experts_map_len: usize,
    experts_data_offset: usize,
    reg_split_off: usize = 0, // page-aligned split between prefix `[0..split)` and tail `[split..reg_len)`
    tail_host_reg: ?cuda.HostRegistration = null,
    bg_prefix_reg: ?*BgPrefixRegister = null,

    // Live miss/sync counters for telemetry.
    prefill_layer_misses: u64 = 0,
    prefill_sparse_skipped: u64 = 0,
    prefill_sticky_restores: u64 = 0,
    decode_layer_syncs: u64 = 0,
    decode_layer_misses: u64 = 0,

    pub fn init(
        gpa: Allocator,
        dev: qs.Device,
        hc: *qs.HoldContext,
        host_hc: *qs.HoldContext,
        fit: qs.quickplan.SlabFit,
        experts_buf: qs.Buffer,
        experts_vram_base: u64,
        d_res_buf: qs.Buffer,
        d_res_base: u64,
        blob_bytes: usize,
        model_fd: c_int,
        sec_exp_offset: u64,
        sec_exp_bytes: u64,
    ) !CudaVramStreamer {
        // 1. Private mmap of the `.basalt` `experts` section (`PROT_READ|PROT_WRITE`, `MAP_PRIVATE`
        //    so NVIDIA Blackwell accepts `HostRegistration`; never written, zero COW pages).
        const page_sz: usize = std.heap.pageSize();
        const exp_map_off: u64 = sec_exp_offset & ~(@as(u64, page_sz) - 1);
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

        // Split registration on a FULL sticky-layer boundary (`sticky_groups * 256` experts,
        // guaranteed 4 KiB page-aligned since `256 * 1,769,488` is divisible by 4096):
        // - Every spilled prefill layer (`sticky_groups..39`) lives strictly inside the single
        //   sync-registered tail `[split_off .. reg_len)` (never straddles two registrations!).
        // - Every sticky prefix layer (`0..sticky_groups-1`) lives strictly inside `[0 .. split_off)`.
        const reg_len = exp_map_len & ~(page_sz - 1);
        const res_slabs: usize = @intCast(fit.resident_slabs);
        const sticky_g: usize = if (res_slabs >= 2 * N_EXPERT)
            (res_slabs - 2 * N_EXPERT) / N_EXPERT
        else
            (res_slabs -| N_EXPERT) / N_EXPERT;
        const raw_split = exp_off_in_map + sticky_g * N_EXPERT * blob_bytes;
        const split_off: usize = @min(raw_split & ~(page_sz - 1), reg_len);
        var tail_host_reg: ?cuda.HostRegistration = null;
        var bg_prefix: ?*BgPrefixRegister = null;

        // On unified-memory GPUs (`has_unified_memory == true`), skip pinning the ~18 GiB experts
        // mmap via `HostRegistration` so pinned footprint stays strictly within the planned 64 MiB
        // fallback staging buffer. On discrete GPUs, register the spilled tail when host RAM suffices.
        const avail_ram = hostAvailableRamBytes(gpa);
        if (!dev.info.has_unified_memory and reg_len > 0 and avail_ram >= exp_map_len +| MIN_FREE_HOST_RAM_FOR_HOST_REGISTER) {
            const tail_len = reg_len - split_off;
            if (tail_len > 0) {
                tail_host_reg = cuda.HostRegistration.init(
                    dev,
                    @ptrCast(@alignCast(@constCast(map_ptr + split_off))),
                    tail_len,
                ) catch |err| blk_reg: {
                    std.log.warn("quickstream(cuda): tail HostRegistration failed ({s}); using planned 64 MiB fallback staging", .{@errorName(err)});
                    break :blk_reg null;
                };
            }
            if (tail_host_reg != null and split_off > 0) {
                const bg = try gpa.create(BgPrefixRegister);
                bg.* = .{
                    .dev = dev,
                    .ptr = @ptrCast(@alignCast(@constCast(map_ptr))),
                    .len = split_off,
                };
                bg.start();
                bg_prefix = bg;
            }
        }
        errdefer {
            if (bg_prefix) |bg| {
                bg.joinAndUnregister();
                gpa.destroy(bg);
            }
            if (tail_host_reg) |*r| r.deinit();
        }

        if (tail_host_reg == null) {
            const init_res_bytes = res_slabs * blob_bytes;
            const cold_tail_bytes = @as(usize, @intCast(sec_exp_bytes)) -| init_res_bytes;
            if (cold_tail_bytes > 0) {
                qst.adviseWillNeed(map_ptr + exp_off_in_map, init_res_bytes, cold_tail_bytes) catch {};
            }
        }

        // 2. Initialize O(1) frequency-aware LRU VramSlabPool and populate initial 1:1 prefix.
        var pool = try qst.VramSlabPool.init(
            gpa,
            experts_vram_base,
            @intCast(blob_bytes),
            N_LAYERS,
            N_EXPERT,
            @intCast(res_slabs),
        );
        errdefer pool.deinit();
        try pool.populateInitial(@intCast(res_slabs));

        // 3. Allocate pinned decode fallback TransferRing + DMA queue.
        const ring_bytes = RING_SLOTS * blob_bytes;
        var staging_buf = try qs.Buffer.allocDomainWithHoldContext(dev, ring_bytes, .host_pinned, host_hc);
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

        var layer_sync_ev = try cuda.GpuEvent.init(dev);
        errdefer layer_sync_ev.deinit();

        // 4. Allocate fallback 4x16 MiB prefill super-chunk ring ONLY when tail isn't registered.
        var prefill_stage_buf: ?qs.Buffer = null;
        if (tail_host_reg == null) {
            prefill_stage_buf = try qs.Buffer.allocDomainWithHoldContext(dev, PREFILL_STAGE_TOTAL_BYTES, .host_pinned, host_hc);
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
        var res_patch_buf = try qs.Buffer.allocDomainWithHoldContext(dev, MAX_RES_PATCHES * @sizeOf(i32), .host_pinned, host_hc);
        errdefer res_patch_buf.deinit();
        var res_layer_patch_buf = try qs.Buffer.allocDomainWithHoldContext(dev, LAYER_PATCH_SLOTS * N_EXPERT * @sizeOf(i32), .host_pinned, host_hc);
        errdefer res_layer_patch_buf.deinit();
        var router_ids_host = try qs.Buffer.allocDomainWithHoldContext(dev, MAX_WORK_ROWS * K_USED * @sizeOf(i32), .host_pinned, host_hc);
        errdefer router_ids_host.deinit();
        const router_ids_host_addr = try cuda.bufferDeviceAddress(router_ids_host);
        var prefill_counts_host = try qs.Buffer.allocDomainWithHoldContext(dev, (N_EXPERT + 1) * @sizeOf(i32), .host_pinned, host_hc);
        errdefer prefill_counts_host.deinit();

        var prefill_blobs_host: [2]qs.Buffer = undefined;
        var prefill_blobs_dev: [2]qs.Buffer = undefined;
        var prefill_blobs_dev_addr: [2]u64 = undefined;
        prefill_blobs_host[0] = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .host_pinned, host_hc);
        errdefer prefill_blobs_host[0].deinit();
        prefill_blobs_host[1] = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .host_pinned, host_hc);
        errdefer prefill_blobs_host[1].deinit();
        prefill_blobs_dev[0] = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .device_local, hc);
        errdefer prefill_blobs_dev[0].deinit();
        prefill_blobs_dev[1] = try qs.Buffer.allocDomainWithHoldContext(dev, N_EXPERT * @sizeOf(u64), .device_local, hc);
        errdefer prefill_blobs_dev[1].deinit();
        prefill_blobs_dev_addr[0] = try cuda.bufferDeviceAddress(prefill_blobs_dev[0]);
        prefill_blobs_dev_addr[1] = try cuda.bufferDeviceAddress(prefill_blobs_dev[1]);

        var res_sync_host = try qs.Buffer.allocDomainWithHoldContext(dev, TOTAL_EXPERTS * @sizeOf(i32), .host_pinned, host_hc);
        errdefer res_sync_host.deinit();

        // Register all 4 CUDA target buffers for bounds-checked `cuda.copyH2DAsync`.
        try dma_ctx.registerTarget(experts_buf, experts_vram_base);
        try dma_ctx.registerTarget(d_res_buf, d_res_base);
        try dma_ctx.registerTarget(prefill_blobs_dev[0], prefill_blobs_dev_addr[0]);
        try dma_ctx.registerTarget(prefill_blobs_dev[1], prefill_blobs_dev_addr[1]);

        return .{
            .gpa = gpa,
            .dev = dev,
            .fit = fit,
            .blob_bytes = blob_bytes,
            .pool = pool,
            .dma_ctx = dma_ctx,
            .staging_buf = staging_buf,
            .ring = ring,
            .dma_queue = qst.DmaQueue.init(dma_ctx, CudaDmaCtx.vtable(), ring),
            .moe_done_ev = moe_done_ev,
            .layer_sync_ev = layer_sync_ev,
            .prefill_stage_buf = prefill_stage_buf,
            .prefill_stage_ev = prefill_stage_ev,
            .res_patch_buf = res_patch_buf,
            .res_layer_patch_buf = res_layer_patch_buf,
            .router_ids_host = router_ids_host,
            .router_ids_host_addr = router_ids_host_addr,
            .prefill_counts_host = prefill_counts_host,
            .prefill_blobs_host = prefill_blobs_host,
            .prefill_blobs_dev = prefill_blobs_dev,
            .prefill_blobs_dev_addr = prefill_blobs_dev_addr,
            .res_sync_host = res_sync_host,
            .experts_map_ptr = map_ptr,
            .experts_map_len = exp_map_len,
            .experts_data_offset = exp_off_in_map,
            .reg_split_off = split_off,
            .tail_host_reg = tail_host_reg,
            .bg_prefix_reg = bg_prefix,
        };
    }

    pub fn deinit(self: *CudaVramStreamer) void {
        self.logStats("shutdown");
        // Drain all in-flight async DMA before destroying staging buffers, events, or host registrations.
        cuda.streamSynchronize(self.dma_ctx.dma_stream) catch {};
        self.res_sync_host.deinit();
        self.prefill_blobs_dev[1].deinit();
        self.prefill_blobs_dev[0].deinit();
        self.prefill_blobs_host[1].deinit();
        self.prefill_blobs_host[0].deinit();
        self.prefill_counts_host.deinit();
        self.router_ids_host.deinit();
        self.res_layer_patch_buf.deinit();
        self.res_patch_buf.deinit();
        for (&self.prefill_stage_ev) |*ev| ev.deinit();
        if (self.prefill_stage_buf) |*b| b.deinit();
        self.layer_sync_ev.deinit();
        self.moe_done_ev[1].deinit();
        self.moe_done_ev[0].deinit();
        self.dma_ctx.deinit();
        self.gpa.destroy(self.dma_ctx);
        self.ring.deinit();
        self.gpa.destroy(self.ring);
        self.staging_buf.deinit();
        self.pool.deinit();
        if (self.bg_prefix_reg) |bg| {
            bg.joinAndUnregister();
            self.gpa.destroy(bg);
        }
        if (self.tail_host_reg) |*r| {
            r.deinit();
            self.tail_host_reg = null;
        }
        _ = std.c.munmap(@ptrCast(@alignCast(@constCast(self.experts_map_ptr))), self.experts_map_len);
    }

    /// True iff the host mmap byte span for `[start_logical_id .. start_logical_id + count)` lies
    /// strictly inside ONE `HostRegistration` region (CUDA forbids a single H2D copy straddling
    /// two separate host registrations).
    pub inline fn isHostRangeRegistered(self: *const CudaVramStreamer, start_logical_id: u32, count: usize) bool {
        if (self.tail_host_reg == null) return false;
        const off0 = self.experts_data_offset + @as(usize, start_logical_id) * self.blob_bytes;
        const off1 = off0 + count * self.blob_bytes;
        if (off0 >= self.reg_split_off) return true;
        if (off1 <= self.reg_split_off) {
            return if (self.bg_prefix_reg) |bg| bg.done_flag.load(.acquire) else false;
        }
        // Never allow a single `cuMemcpyHtoDAsync` to straddle two separate host registrations.
        return false;
    }

    /// True when zero-copy async prefill overlap is available for spilled layers `>= prefillStickyGroupCount()`.
    pub inline fn canZeroCopyPrefillTail(self: *const CudaVramStreamer) bool {
        return self.tail_host_reg != null;
    }

    /// Fast bounded spin-poll synchronization on `compute_stream` avoiding Linux futex sleep
    /// wakeup jitter across the 39 partial-layer checks in decode.
    pub fn syncComputeStreamFast(self: *CudaVramStreamer, compute_stream: qs.Stream) !void {
        try self.layer_sync_ev.record(compute_stream);
        for (0..SPIN_POLL_ITERS) |_| {
            if (try self.layer_sync_ev.isComplete()) return;
            std.atomic.spinLoopHint();
        }
        try self.layer_sync_ev.synchronize();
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

    /// Stream a contiguous range of `count` experts from host `mmap` to `dst_vram_addr`:
    /// - Zero-copy single `copyH2DAsync` when the range is host-registered (~5 µs CPU time, 100% PCIe line rate).
    /// - Fallback to `prefill_stage_buf` (or `TransferRing` if `prefill_stage_buf == null` during early prefix registration).
    fn streamContiguousExpertsH2D(self: *CudaVramStreamer, dst_vram_addr: u64, start_logical_id: u32, count: usize) !void {
        const src = self.expertsHostRange(start_logical_id, count);
        if (self.isHostRangeRegistered(start_logical_id, count)) {
            try self.dma_queue.copyH2DAsync(dst_vram_addr, src);
            return;
        }
        if (self.prefill_stage_buf) |*sb| {
            const stage_all = sb.sliceAs(u8, PREFILL_STAGE_TOTAL_BYTES).?;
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
            return;
        }
        // Early-boot prefix restore while background `cuMemHostRegister` is still completing:
        // stage cleanly through `TransferRing` per expert slab (zero extra allocation!).
        for (0..count) |i| {
            const lid = start_logical_id + @as(u32, @intCast(i));
            const dst = dst_vram_addr + @as(u64, i * self.blob_bytes);
            if (self.isHostRangeRegistered(lid, 1)) {
                try self.dma_queue.copyH2DAsync(dst, self.expertHostSlice(lid));
            } else {
                _ = try self.dma_queue.stageAndCopyH2DAsync(dst, self.expertHostSlice(lid));
            }
        }
    }

    /// Records actual `.device_local` GPU metadata buffers into `reserved` for non-circular
    /// `MemoryPlan.verify` (#362 B2).
    pub fn recordReserved(self: *const CudaVramStreamer, reserved: *memory_plan.Reserved) !void {
        try reserved.add(.weights, self.prefill_blobs_dev[0].len);
        try reserved.add(.weights, self.prefill_blobs_dev[1].len);
    }

    /// Begin a prompt prefill session (`prefillTokensSlot` / `prefillPromptWithMtpSlot`).
    pub fn beginPrefillSession(self: *CudaVramStreamer, is_multi_chunk: bool, compute_stream: qs.Stream) !void {
        if (self.unusable) return error.StreamCorrupted;
        self.in_prefill_session = true;
        self.prefill_buf_dirty = false;
        if (!is_multi_chunk) {
            self.double_buf_active = false;
            self.prefill_sticky_groups = 0;
            try self.pool.setStickyPrefix(0);
            return;
        }

        const sticky_g = self.prefillStickyGroupCount();
        const sticky_slabs: u32 = @intCast(sticky_g * N_EXPERT);

        // Self-heal any decode-evicted experts in `[0 .. sticky_slabs)` back to 1:1 ONCE before chunk 0.
        if (sticky_slabs > 0) {
            try self.pool.setStickyPrefix(0);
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
                try self.streamContiguousExpertsH2D(self.pool.slotDeviceAddr(run_start), run_start, run_len);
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

    /// Finish a prompt prefill session: release pins and sticky prefix back to global Zipfian LRU
    /// for decode and sync the final 40 KiB residency table to `d_res_buf` ONCE. Marks
    /// `self.unusable = true` on failure so subsequent steps fail closed (#362 B4).
    pub fn endPrefillSession(self: *CudaVramStreamer, compute_stream: qs.Stream, d_res_buf: qs.Buffer) !void {
        errdefer self.unusable = true;
        self.in_prefill_session = false;
        self.double_buf_active = false;
        self.prefill_sticky_groups = 0;
        self.pool.unpinAll();
        try self.pool.setStickyPrefix(0);
        if (comptime builtin.is_test) {
            if (self.fail_next_residency_sync) {
                self.fail_next_residency_sync = false;
                return error.CommandBufferExecutionFailed;
            }
        }
        if (self.prefill_buf_dirty) {
            const d_res_addr = try cuda.bufferDeviceAddress(d_res_buf);
            try self.syncFullResidencyToDevice(compute_stream, d_res_addr);
            self.prefill_buf_dirty = false;
        }
    }

    pub fn enableDecodeGlobalLru(self: *CudaVramStreamer) !void {
        if (self.unusable) return error.StreamCorrupted;
        try self.pool.setStickyPrefix(0);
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
    pub fn enqueueDoubleBufferedPrefillLayer(
        self: *CudaVramStreamer,
        l: usize,
        buf_idx: u1,
        wait_prev_buf_moe: bool,
    ) !DoubleBufPrefillLaunch {
        const lid_start: u32 = @intCast(l * N_EXPERT);
        const zero_copy = self.isHostRangeRegistered(lid_start, N_EXPERT);
        if (wait_prev_buf_moe) {
            if (zero_copy) {
                try self.moe_done_ev[buf_idx].waitOnStream(self.dma_ctx.dma_stream);
            } else {
                try self.moe_done_ev[buf_idx].synchronize();
            }
        }
        const start_slot: u32 = self.pool.sticky_slabs + @as(u32, buf_idx) * @as(u32, @intCast(N_EXPERT));
        try self.pool.assignContiguousGroup(@intCast(l), start_slot);
        const dst_base = self.pool.slotDeviceAddr(start_slot);
        try self.streamContiguousExpertsH2D(dst_base, lid_start, N_EXPERT);
        const fence = try self.dma_queue.recordFence();
        self.prefill_layer_misses += N_EXPERT;
        self.prefill_buf_dirty = true;
        return .{ .base_addr = dst_base, .fence = fence };
    }

    pub fn waitPrefillLayerOnCompute(self: *CudaVramStreamer, compute_stream: qs.Stream, fence: qst.DmaFence) !void {
        var cs = compute_stream;
        try self.dma_queue.waitOnCompute(@ptrCast(&cs), fence);
    }

    pub fn recordDoubleBufferedMoeDone(self: *CudaVramStreamer, compute_stream: qs.Stream, buf_idx: u1) !void {
        try self.moe_done_ev[buf_idx].record(compute_stream);
    }

    /// Pinned host slice (`1028 B`) for `tb.off[0..257]` sparse short-prompt prefill (`T <= 256`).
    pub fn prefillCountsHostBytes(self: *CudaVramStreamer) []u8 {
        return std.mem.sliceAsBytes(self.prefill_counts_host.sliceAs(i32, N_EXPERT + 1).?);
    }

    /// Records a compute-stream fence after committing layer `l - 1`'s MoE + layer `l`'s router
    /// so `preparePrefillLayer` ALWAYS waits for in-flight MoE kernels before unpinning or evicting
    /// any VRAM slab (closing the `T > 256` first-fallback-layer race, #362 B3).
    pub fn recordPrefillComputeFence(self: *CudaVramStreamer, compute_stream: qs.Stream) !void {
        try self.moe_done_ev[0].record(compute_stream);
    }

    /// Fallback / single-chunk per-expert prefill streamer. When `use_sparse_counts == true`,
    /// reads `tb.off[0..257]` (`prefill_counts_host`, populated on `compute_stream`) and skips
    /// every expert with `off[e + 1] == off[e]` (0 routed tokens) — cutting short-prompt DMA by 40%–85%!
    pub fn preparePrefillLayer(
        self: *CudaVramStreamer,
        l: usize,
        compute_stream: qs.Stream,
        wait_prev_moe: bool,
        use_sparse_counts: bool,
    ) !u64 {
        if (self.unusable) return error.StreamCorrupted;
        const fully_resident = self.pool.isGroupFullyResident(@intCast(l));
        // Always synchronize preceding compute work (including resident `MoE(l - 1)` on the first
        // fallback layer at `T > 256`) BEFORE releasing pins or evicting/overwriting ANY slab or
        // reusing `prefill_blobs_dev[bidx]` (#362 B3).
        if (wait_prev_moe or !fully_resident) {
            try self.moe_done_ev[0].synchronize();
            self.pool.unpinAll();
        }

        const bidx = self.prefill_blobs_cursor;
        self.prefill_blobs_cursor ^= 1;
        const layer_base_id: u32 = @intCast(l * N_EXPERT);
        const h_blobs = self.prefill_blobs_host[bidx].sliceAs(u64, N_EXPERT).?;
        const dev_blobs_addr = self.prefill_blobs_dev_addr[bidx];
        const offs = self.prefill_counts_host.sliceAs(i32, N_EXPERT + 1).?;

        if (fully_resident) {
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

        // Pass 1: pin all currently-resident active experts of layer `l`.
        for (0..N_EXPERT) |e| {
            if (use_sparse_counts and offs[e + 1] == offs[e]) {
                h_blobs[e] = 0;
                self.prefill_sparse_skipped += 1;
                continue;
            }
            const lid = layer_base_id + @as(u32, @intCast(e));
            if (self.pool.lookup(lid)) |slot| {
                _ = self.pool.pin(lid);
                h_blobs[e] = self.pool.slotDeviceAddr(slot);
            }
        }

        // Pass 2: promote and zero-copy H2D-stream only active missing experts of layer `l`.
        var layer_misses: u64 = 0;
        for (0..N_EXPERT) |e| {
            if (use_sparse_counts and offs[e + 1] == offs[e]) continue;
            const lid = layer_base_id + @as(u32, @intCast(e));
            switch (try self.pool.acquireOrEvict(lid)) {
                .hit => |slot| {
                    h_blobs[e] = self.pool.slotDeviceAddr(slot);
                },
                .miss_promote => |m| {
                    // Roll back unpinned slot via `abortPromote` if H2D fill fails (#2216 B5);
                    // mark streamer unusable if rollback itself fails (#362 B4). Pin only after fill succeeds.
                    {
                        errdefer self.pool.abortPromote(m.slot) catch |ab_err| {
                            std.log.err("quickstream(cuda): abortPromote({d}) failed ({s}); marking streamer unusable", .{ m.slot, @errorName(ab_err) });
                            self.unusable = true;
                        };
                        const dst_addr = self.pool.slotDeviceAddr(m.slot);
                        if (self.isHostRangeRegistered(lid, 1)) {
                            try self.dma_queue.copyH2DAsync(dst_addr, self.expertHostSlice(lid));
                        } else {
                            _ = try self.dma_queue.stageAndCopyH2DAsync(dst_addr, self.expertHostSlice(lid));
                        }
                        h_blobs[e] = dst_addr;
                    }
                    _ = self.pool.pin(lid);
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

    pub fn recordPrefillMoeDone(self: *CudaVramStreamer, compute_stream: qs.Stream) !void {
        // Record MoE completion event; pins stay held until `preparePrefillLayer` / `endPrefillSession`
        // waits on this event (never release pins while MoE is still in flight, #362 B3).
        try self.moe_done_ev[0].record(compute_stream);
    }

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
        try self.dma_queue.syncFence(fence);
    }

    pub fn routerIdsHostBytes(self: *CudaVramStreamer, n_tok: usize) []u8 {
        return std.mem.sliceAsBytes(self.router_ids_host.sliceAs(i32, MAX_WORK_ROWS * K_USED).?[0 .. n_tok * K_USED]);
    }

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
    /// already populated on `compute_stream` before `syncComputeStreamFast` (zero extra D2H sync!).
    /// Batches promotions into one 1 KiB contiguous layer-slice H2D when `promoted >= 4`.
    pub fn resolveDecodeLayerMissesFromHost(
        self: *CudaVramStreamer,
        l: usize,
        n_tok: usize,
        d_res_addr: u64,
        compute_stream: qs.Stream,
    ) !usize {
        if (self.unusable) return error.StreamCorrupted;
        const n_ids = n_tok * K_USED;
        const ids = self.router_ids_host.sliceAs(i32, MAX_WORK_ROWS * K_USED).?[0..n_ids];
        const layer_base_id: u32 = @intCast(l * N_EXPERT);

        // Pass 1: pin all routed experts in layer `l` that are already resident in VRAM.
        for (ids) |eid_i32| {
            if (eid_i32 < 0 or eid_i32 >= N_EXPERT) continue;
            const lid = layer_base_id + @as(u32, @intCast(eid_i32));
            if (self.pool.lookup(lid) != null) {
                _ = self.pool.pin(lid);
            }
        }

        // Pass 2: promote and zero-copy H2D-stream each unique missed expert.
        const patches = self.res_patch_buf.sliceAs(i32, MAX_RES_PATCHES).?;
        var promoted: usize = 0;
        var promoted_lids: [MAX_WORK_ROWS * K_USED]u32 = undefined;
        var promoted_slots: [MAX_WORK_ROWS * K_USED]i32 = undefined;
        var touched_quads: u4 = 0;

        for (ids) |eid_i32| {
            if (eid_i32 < 0 or eid_i32 >= N_EXPERT) continue;
            const lid = layer_base_id + @as(u32, @intCast(eid_i32));
            switch (try self.pool.acquireOrEvict(lid)) {
                .hit => {},
                .miss_promote => |m| {
                    // Roll back unpinned slot via `abortPromote` if H2D fill fails (#2216 B5);
                    // mark streamer unusable if rollback itself fails (#362 B4). Pin only after fill succeeds.
                    {
                        errdefer self.pool.abortPromote(m.slot) catch |ab_err| {
                            std.log.err("quickstream(cuda): decode abortPromote({d}) failed ({s}); marking streamer unusable", .{ m.slot, @errorName(ab_err) });
                            self.unusable = true;
                        };
                        const dst_addr = self.pool.slotDeviceAddr(m.slot);
                        if (self.isHostRangeRegistered(lid, 1)) {
                            try self.dma_queue.copyH2DAsync(dst_addr, self.expertHostSlice(lid));
                        } else {
                            _ = try self.dma_queue.stageAndCopyH2DAsync(dst_addr, self.expertHostSlice(lid));
                        }
                    }
                    _ = self.pool.pin(lid);

                    // Patch evicted foreign-layer entry immediately (skip if evicted from layer `l`
                    // and we'll bulk-upload layer `l`'s full slice, or always safe to patch `-1`).
                    if (m.evicted_logical_id) |ev_id| {
                        const idx = try self.nextPatchSlot();
                        touched_quads |= (@as(u4, 1) << @intCast(idx / RES_PATCH_QUAD_SIZE));
                        patches[idx] = -1;
                        try self.dma_queue.copyH2DAsync(
                            d_res_addr + @as(u64, ev_id) * @sizeOf(i32),
                            std.mem.sliceAsBytes(patches[idx .. idx + 1]),
                        );
                    }
                    promoted_lids[promoted] = lid;
                    promoted_slots[promoted] = @intCast(m.slot);
                    promoted += 1;
                },
            }
        }

        self.decode_layer_misses += promoted;
        if (promoted > 0) {
            var used_layer_slot: ?usize = null;
            if (promoted >= 4) {
                // Bulk 1 KiB contiguous upload for layer `l`'s entire `d_res_buf` slice (1 op instead of up to 128!).
                const ls = self.res_layer_patch_cursor;
                self.res_layer_patch_cursor = (ls + 1) % LAYER_PATCH_SLOTS;
                if (self.res_layer_patch_fences[ls] != 0) {
                    try self.dma_queue.syncFence(self.res_layer_patch_fences[ls]);
                    self.res_layer_patch_fences[ls] = 0;
                }
                const all_layer = self.res_layer_patch_buf.sliceAs(i32, LAYER_PATCH_SLOTS * N_EXPERT).?;
                const dst_slice = all_layer[ls * N_EXPERT .. (ls + 1) * N_EXPERT];
                @memcpy(dst_slice, self.pool.residency[l * N_EXPERT .. (l + 1) * N_EXPERT]);
                try self.dma_queue.copyH2DAsync(
                    d_res_addr + @as(u64, layer_base_id) * @sizeOf(i32),
                    std.mem.sliceAsBytes(dst_slice),
                );
                used_layer_slot = ls;
            } else {
                for (0..promoted) |i| {
                    const idx2 = try self.nextPatchSlot();
                    touched_quads |= (@as(u4, 1) << @intCast(idx2 / RES_PATCH_QUAD_SIZE));
                    patches[idx2] = promoted_slots[i];
                    try self.dma_queue.copyH2DAsync(
                        d_res_addr + @as(u64, promoted_lids[i]) * @sizeOf(i32),
                        std.mem.sliceAsBytes(patches[idx2 .. idx2 + 1]),
                    );
                }
            }

            const fence = try self.dma_queue.recordFence();
            if (used_layer_slot) |ls| {
                self.res_layer_patch_fences[ls] = fence;
            }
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
        const res_gib = @as(f64, @floatFromInt(self.fit.pool_bytes)) / (1024.0 * 1024.0 * 1024.0);
        const total_exp_gib = @as(f64, @floatFromInt(@as(u64, TOTAL_EXPERTS) * @as(u64, self.blob_bytes))) / (1024.0 * 1024.0 * 1024.0);
        const pct = 100.0 * @as(f64, @floatFromInt(self.fit.resident_slabs)) / @as(f64, @floatFromInt(TOTAL_EXPERTS));
        const pf_mode: []const u8 = if (self.canDoubleBufferPrefill()) "double-buf 2x256" else "single-buf";
        const dma_mode: []const u8 = if (self.tail_host_reg != null) "zero-copy split HostRegistration" else "staged TransferRing";
        const sticky_g = self.prefillStickyGroupCount();
        const win_slabs = self.fit.resident_slabs -| @as(u64, sticky_g * N_EXPERT);
        std.log.info(
            "quickstream(cuda): VRAM streaming ACTIVE — {d}/{d} experts resident ({d:.1}%, {d:.2}/{d:.2} GiB VRAM; prefill sticky={d}/{d} layers + {d} window slabs [{s}], decode=global O(1) 2-bit LFU-LRU), {d} spilled ({s})",
            .{ self.fit.resident_slabs, TOTAL_EXPERTS, pct, res_gib, total_exp_gib, sticky_g, N_LAYERS, win_slabs, pf_mode, self.fit.spilled_slabs, dma_mode },
        );
    }

    pub fn logStats(self: *const CudaVramStreamer, tag: []const u8) void {
        const h2d_gib = @as(f64, @floatFromInt(self.dma_queue.telemetry.h2d_bytes)) / (1024.0 * 1024.0 * 1024.0);
        const hr_pct = 100.0 * self.pool.telemetry.hitRate();
        std.log.info(
            "quickstream(cuda)[{s}]: slab_hit_rate={d:.2}% (hits={d} misses={d} promotions={d} evictions={d}) dma_h2d={d:.2} GiB ({d} ops, ring_stalls={d}) prefill_misses={d} sparse_skipped={d} sticky_restores={d} decode_syncs={d} decode_misses={d}",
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
                self.prefill_sparse_skipped,
                self.prefill_sticky_restores,
                self.decode_layer_syncs,
                self.decode_layer_misses,
            },
        );
    }
};
