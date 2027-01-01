// SPDX-License-Identifier: Apache-2.0
//! Pool-Block GPU state layout, single-owner `quickbatch` memory-fit contract, off-step
//! `PoolAllocWorker`, per-place reset, and middle-block trim (`work/conc-full/engine-pool-blocks.md`).
//!
//! Block 0 (`P_0 = 1`) stays identical to `MetalExecutor`'s existing `state_arena` so `N = 1`
//! memory, startup time, speed, and bits are 100% unchanged. Extra blocks `k = 1..K` hold
//! `P_k` places in per-layer KV/QSA Metal buffers (`<= 8 GiB` per buffer even at `1M` context)
//! plus one compact block arena for GDN, PLE, DFlash2 rings, and per-place `logits_f32`.
//! Every place `p in 0..P_k-1` exposes a zero-copy `SlotDataflowState` view into those pooled
//! buffers, so both today's per-slot kernels (`<= 16` rows, 0-ULP vs solo) and upcoming pooled
//! GDN/QSA kernels share the exact same memory layout.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const quickbatch = @import("quickbatch");
const memory_plan = @import("memory_plan.zig");
const forward_dataflow = @import("routes/forward_dataflow.zig");
const drafter_dflash2 = @import("shared/drafter_dflash2.zig");
const quickweights = @import("shared/quickweights.zig");
const spec_decode = @import("shared/spec_decode.zig");
const ple_hash = @import("shared/ple_hash.zig");
const model_weights = @import("shared/metal_weights.zig");

const quickplan = memory_plan.quickplan;
const io = std.Io.Threaded.global_single_threaded.io();

pub const MAX_POOL_BUFFER_BYTES: u64 = 8 * 1024 * 1024 * 1024;
pub const MAX_CONCURRENT_HARD_CAP: u32 = quickbatch.MAX_BATCH_SIZE;

/// Geometry for one extra pool place (`k >= 1`), matching `SlotStateSpec`.
pub const PoolPlaceSpec = struct {
    gdn_layers: usize,
    full_attn_layers: usize,
    use_gdn_pingpong: bool,
    gdn_state_f32: bool = false,
    gdn_hv: u32,
    gdn_dk: u32,
    conv_hist: i32,
    gdn_qkv_dim: u32,
    num_key_value_heads: u32,
    kv_cap: u32,
    head_dim: u32,
    qsa_pool_blocks: u32,
    qsa_hd: u32,
    qsa_blk_sz: u32,
    has_ple_layer: bool,
    ple_state_len: u32,
    ple_c_tot: u32,
    vocab_size: u32,
    has_dflash2: bool = false,
    df2_layers: u32 = 0,
    df2_hkv: u32 = 2,
    df2_head_dim: u32 = 128,
    df2_ring_cap: u32 = 0,
    df2_sliding_window: u32 = 0,
    hc_lowrank: u32 = 256,
    num_experts_per_tok: u32 = 8,
    /// Whether the places can take part in GDN checks for many requests (`forward_dataflow.GdnRounds`).
    gdn_rounds: bool = false,
};

/// Counts what `forward_dataflow.GdnRounds.init` takes from an arena.
const LayoutSink = struct {
    layout: *quickplan.Layout,

    pub fn allocTensor(self: LayoutSink, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
        const t = try qs.Tensor.initContiguous(null, 0, null, dims, dtype);
        _ = self.layout.place(t.nbytes());
        return t;
    }
};

pub const BlockBufferSizes = struct {
    kv_k_per_layer: u64 = 0,
    kv_v_per_layer: u64 = 0,
    qsa_per_layer: u64 = 0,
    compact_arena: u64 = 0,
    max_single_buffer: u64 = 0,
    total_bytes: u64 = 0,
};

fn roundedArena(bytes: u64, page: u64) u64 {
    if (bytes == 0) return 0;
    return quickplan.arenaBytes(bytes, page) orelse bytes;
}

/// Exact page-rounded buffer sizes for an extra pool block holding `places` requests.
/// Uses `quickplan.Layout` in the exact allocation order of `PoolBlock.create` so planned
/// bytes match allocated GPU arena capacities byte-for-byte.
pub fn computeBlockBufferSizes(spec: PoolPlaceSpec, places: u32, page_size: u64) BlockBufferSizes {
    if (places == 0) return .{};
    const p: u64 = places;
    const kv_raw: u64 = p * @as(u64, spec.num_key_value_heads) * @as(u64, spec.kv_cap) * @as(u64, spec.head_dim) * 2;
    const kv_k_layer = roundedArena(kv_raw, page_size);
    const kv_v_layer = kv_k_layer;

    var qsa_layout: quickplan.Layout = .{};
    const qsa_pool_raw = p * @as(u64, spec.qsa_pool_blocks) * @as(u64, spec.qsa_hd) * 2;
    const qsa_q_raw = p * @as(u64, spec.qsa_pool_blocks) * @as(u64, spec.qsa_hd);
    const qsa_s_raw = p * @as(u64, spec.qsa_pool_blocks) * 4;
    const qsa_tail_raw = p * @as(u64, spec.qsa_blk_sz) * @as(u64, spec.qsa_hd) * 2;
    _ = qsa_layout.place(qsa_pool_raw);
    _ = qsa_layout.place(qsa_q_raw);
    _ = qsa_layout.place(qsa_s_raw);
    _ = qsa_layout.place(qsa_tail_raw);
    const qsa_layer = roundedArena(qsa_layout.end, page_size);

    var compact: quickplan.Layout = .{};
    const gdn_elem_bytes: u64 = if (spec.gdn_state_f32) 4 else 2;
    const gdn_state_raw = p * @as(u64, spec.gdn_hv) * @as(u64, spec.gdn_dk) * @as(u64, spec.gdn_dk) * gdn_elem_bytes;
    const gdn_conv_raw = p * @as(u64, @intCast(@max(spec.conv_hist, 1))) * @as(u64, spec.gdn_qkv_dim) * 2;
    for (0..spec.gdn_layers) |_| {
        _ = compact.place(gdn_state_raw);
        _ = compact.place(gdn_conv_raw);
        if (spec.use_gdn_pingpong) {
            _ = compact.place(gdn_state_raw);
            _ = compact.place(gdn_conv_raw);
        }
    }
    if (spec.gdn_rounds) _ = forward_dataflow.GdnRounds.init(LayoutSink{ .layout = &compact }, spec.gdn_layers, places) catch unreachable;
    if (spec.has_ple_layer) {
        const ple_raw = p * @as(u64, spec.ple_state_len) * @as(u64, spec.ple_c_tot) * 2;
        _ = compact.place(ple_raw);
        _ = compact.place(ple_raw);
    }
    if (spec.has_dflash2 and spec.df2_layers > 0 and spec.df2_ring_cap > 0) {
        const df2_raw = p * @as(u64, spec.df2_hkv) * @as(u64, spec.df2_ring_cap) * @as(u64, spec.df2_head_dim) * 2;
        for (0..spec.df2_layers) |_| {
            _ = compact.place(df2_raw);
            _ = compact.place(df2_raw);
        }
    }
    const logits_raw = p * @as(u64, spec_decode.MAX_VERIFY_TOKENS) * @as(u64, spec.vocab_size) * 4;
    _ = compact.place(logits_raw);

    // Per-place tiny plain-pipe buffers (`< 2 KiB/place`, matching `buildOneSlotStateWithSink`).
    const lr_bytes: u64 = @as(u64, @max(spec.hc_lowrank, 1)) * 2;
    const topk_bytes: u64 = @as(u64, @max(spec.num_experts_per_tok, 1)) * 4;
    const hist_bytes: u64 = @as(u64, ple_hash.MAX_NGRAM_SIZE - 1) * 4;
    for (0..places) |_| {
        _ = compact.place(lr_bytes); // ones_lr
        _ = compact.place(2); // two_s
        _ = compact.place(4); // qsa_pos_i32
        _ = compact.place(64 * 4); // attn_rope_probe
        _ = compact.place(topk_bytes); // moe_id_toks
        if (spec.has_ple_layer) _ = compact.place(81 * 8); // ple_params
        for (0..2) |_| {
            _ = compact.place(4); // tok_id
            _ = compact.place(4); // tok_val
            _ = compact.place(4); // nonfinite
            _ = compact.place(hist_bytes); // ple_prev_hist
        }
    }

    const compact_bytes = roundedArena(compact.end, page_size);
    const full_l: u64 = spec.full_attn_layers;
    const total = full_l * (kv_k_layer + kv_v_layer + qsa_layer) + compact_bytes;
    const max_single = @max(@max(kv_k_layer, qsa_layer), compact_bytes);
    return .{
        .kv_k_per_layer = kv_k_layer,
        .kv_v_per_layer = kv_v_layer,
        .qsa_per_layer = qsa_layer,
        .compact_arena = compact_bytes,
        .max_single_buffer = max_single,
        .total_bytes = total,
    };
}

/// Single-owner policy for pool block width `P`.
pub const PoolBlockPolicy = struct {
    pub fn targetPlacesForContext(kv_cap: u32) u32 {
        if (kv_cap <= 16_384) return 32;
        if (kv_cap <= 131_072) return 16;
        if (kv_cap <= 262_144) return 8;
        return 2;
    }

    pub fn slotsPerBlock(
        spec: PoolPlaceSpec,
        page_size: u64,
        max_buffer_bytes: u64,
        override_places: u32,
    ) u32 {
        const buf_cap: u64 = if (max_buffer_bytes > 0) @min(max_buffer_bytes, MAX_POOL_BUFFER_BYTES) else MAX_POOL_BUFFER_BYTES;
        var p: u32 = if (override_places > 0) override_places else targetPlacesForContext(spec.kv_cap);
        while (p > 1) {
            const sz = computeBlockBufferSizes(spec, p, page_size);
            if (sz.max_single_buffer <= buf_cap) break;
            p = @max(p / 2, 1);
        }
        return @max(p, 1);
    }
};

/// Single-owner `quickbatch` ABI 6 + Pool Block memory contract computed once at open.
pub const QuickbatchMemoryContract = struct {
    /// Page-rounded per-place cost (`bytes_per_page` passed to `Ledger` and `Scheduler`).
    bytes_per_page: u64,
    /// Total places that fit (`1` in Block 0 + extra blocks; `num_pages == max_batch_size`).
    num_pages: u32,
    /// `max_batch_size` passed to `Scheduler` (`== num_pages`).
    max_batch_size: u32,
    /// Budget passed to `Scheduler.memory_budget_bytes` (`num_pages * bytes_per_page`).
    memory_budget_bytes: u64,
    /// Server memory ceiling used for sizing (user budget when set, else device limit).
    effective_server_budget_bytes: u64,
    /// Full extra block width `P` (`0` when `extra_block_count == 0`).
    places_per_block: u32,
    /// Number of full-size extra blocks (`k = 1..num_full_blocks`).
    num_full_blocks: u32,
    /// Optional smaller tail block width (`0..places_per_block-1`), chosen as the largest `t`
    /// with `block_bytes(t) <= remainder`.
    tail_places: u32,
    /// Total number of extra blocks (`num_full_blocks + @intFromBool(tail_places > 0)`).
    extra_block_count: u32,
    /// Optional one-time fixed bytes reserved on the first extra block (e.g. B1 group verify captures).
    first_extra_block_fixed_bytes: u64 = 0,
    /// Exact bytes of one full extra block (`0` if `num_full_blocks == 0`).
    full_block_bytes: u64,
    /// Exact bytes of the tail block (`0` if `tail_places == 0`).
    tail_block_bytes: u64,

    pub fn placesInExtraBlock(self: QuickbatchMemoryContract, extra_idx: u32) u32 {
        if (extra_idx < self.num_full_blocks) return self.places_per_block;
        if (extra_idx == self.num_full_blocks and self.tail_places > 0) return self.tail_places;
        return 0;
    }

    pub fn bytesInExtraBlock(self: QuickbatchMemoryContract, extra_idx: u32) u64 {
        if (extra_idx < self.num_full_blocks) return self.full_block_bytes;
        if (extra_idx == self.num_full_blocks and self.tail_places > 0) return self.tail_block_bytes;
        return 0;
    }

    /// Total physical extra-block bytes across all planned extra blocks (including fixed cost if any extra block exists).
    pub fn totalExtraBlockBytes(self: QuickbatchMemoryContract) u64 {
        const blocks_bytes = @as(u64, self.num_full_blocks) * self.full_block_bytes + self.tail_block_bytes;
        return if (self.extra_block_count > 0) blocks_bytes + self.first_extra_block_fixed_bytes else 0;
    }
};

/// Single-owner planner for `bytes_per_page`, `num_pages`, `max_batch_size`,
/// `memory_budget_bytes`, and `PoolBlock` counts (`engine-pool-blocks.md` §1.2).
///
/// Whole-block fit invariant:
///   `open_load_bytes + (extra_block_count > 0 ? first_extra_block_fixed_bytes : 0)
///    + num_full_blocks * block_bytes(P) + block_bytes(tail_places) <= server_budget`
/// holds unconditionally, with `tail_places` chosen as the largest `t` whose exact per-layer-rounded
/// `computeBlockBufferSizes(spec, t, page_size).total_bytes <= remainder`.
pub fn planQuickbatchMemoryContract(
    spec: PoolPlaceSpec,
    open_load_bytes: u64,
    page_size: u64,
    user_budget_bytes: u64,
    device_limit_bytes: u64,
    max_buffer_bytes: u64,
    requested_max_concurrent: u32,
    places_per_block_override: u32,
    first_extra_block_fixed_bytes: u64,
) QuickbatchMemoryContract {
    const one_place_bytes = computeBlockBufferSizes(spec, 1, page_size).total_bytes;
    const bytes_per_page = @max(one_place_bytes, page_size);
    const server_budget: u64 = if (user_budget_bytes > 0)
        user_budget_bytes
    else if (device_limit_bytes > 0)
        device_limit_bytes
    else
        open_load_bytes;

    // Default `--max-concurrent 1` (or 0 -> 1 until default switch): Block 0 only, zero extra blocks.
    // Also respect `quickcache.Ledger`'s `2^31 - 1` total token limit (`num_pages * page_size <= i32_max`).
    const ledger_max_pages: u32 = @intCast(@min(
        @as(u64, MAX_CONCURRENT_HARD_CAP),
        @as(u64, std.math.maxInt(i32)) / @as(u64, @max(spec.kv_cap, 1)),
    ));
    const cap_places: u32 = if (requested_max_concurrent == 0)
        1
    else
        @min(requested_max_concurrent, @max(ledger_max_pages, 1));
    const fixed_first = if (first_extra_block_fixed_bytes > 0) roundedArena(first_extra_block_fixed_bytes, page_size) else 0;
    const min_extra_floor = std.math.add(u64, open_load_bytes, fixed_first) catch std.math.maxInt(u64);
    if (cap_places <= 1 or server_budget <= min_extra_floor) {
        return .{
            .bytes_per_page = bytes_per_page,
            .num_pages = 1,
            .max_batch_size = 1,
            .memory_budget_bytes = bytes_per_page,
            .effective_server_budget_bytes = server_budget,
            .places_per_block = 0,
            .num_full_blocks = 0,
            .tail_places = 0,
            .extra_block_count = 0,
            .first_extra_block_fixed_bytes = 0,
            .full_block_bytes = 0,
            .tail_block_bytes = 0,
        };
    }

    const max_extra_cap: u32 = cap_places - 1;
    const base_p = PoolBlockPolicy.slotsPerBlock(spec, page_size, max_buffer_bytes, places_per_block_override);
    const p: u32 = @min(base_p, max_extra_cap);
    const remaining_bytes: u64 = server_budget - min_extra_floor;
    const full_sz = computeBlockBufferSizes(spec, p, page_size).total_bytes;

    var num_full: u32 = 0;
    var rem_bytes: u64 = remaining_bytes;
    if (full_sz > 0 and remaining_bytes >= full_sz) {
        const raw_full: u64 = remaining_bytes / full_sz;
        const max_full_by_cap: u32 = max_extra_cap / p;
        num_full = @intCast(@min(raw_full, @as(u64, max_full_by_cap)));
        rem_bytes = remaining_bytes - @as(u64, num_full) * full_sz;
    }

    const max_tail_by_cap: u32 = max_extra_cap -| (num_full * p);
    const tail_upper: u32 = @min(p -| 1, max_tail_by_cap);
    // Exact per-layer-rounded search: largest `t` with `block_bytes(t) <= rem_bytes`.
    var tail_places: u32 = 0;
    var tail_bytes: u64 = 0;
    if (tail_upper > 0 and rem_bytes > 0) {
        var t: u32 = tail_upper;
        while (t >= 1) : (t -= 1) {
            const tb = computeBlockBufferSizes(spec, t, page_size).total_bytes;
            if (tb <= rem_bytes) {
                tail_places = t;
                tail_bytes = tb;
                break;
            }
        }
    }

    const extra_places: u32 = num_full * p + tail_places;
    const num_pages: u32 = 1 + extra_places;
    const extra_block_count: u32 = num_full + @as(u32, if (tail_places > 0) 1 else 0);
    return .{
        .bytes_per_page = bytes_per_page,
        .num_pages = num_pages,
        .max_batch_size = num_pages,
        .memory_budget_bytes = @as(u64, num_pages) * bytes_per_page,
        .effective_server_budget_bytes = server_budget,
        .places_per_block = if (extra_block_count > 0) p else 0,
        .num_full_blocks = num_full,
        .tail_places = tail_places,
        .extra_block_count = extra_block_count,
        .first_extra_block_fixed_bytes = if (extra_block_count > 0) fixed_first else 0,
        .full_block_bytes = if (num_full > 0) full_sz else 0,
        .tail_block_bytes = tail_bytes,
    };
}

fn slicePooledTensor(pool: qs.Tensor, place_idx: u32, per_place_bytes: usize, place_dims: []const i32) qs.Error!qs.Tensor {
    const off: usize = @as(usize, place_idx) * per_place_bytes;
    const base_host = pool.hostPtr();
    const host_p: ?[*]u8 = if (base_host) |hp| hp + off else null;
    var v = try qs.Tensor.initContiguous(
        pool.mtlBuf(),
        pool.byteOffset() + off,
        host_p,
        place_dims,
        pool.dtype,
    );
    v.owner = pool.owner;
    return v;
}

/// CPU 1-word-per-page write-touch across a shared-memory Metal arena so OS demand-zero
/// pages fault on `pool_alloc_worker` with zero GPU queue or `PipelineCache` contention.
fn cpuTouchArenaPages(arena: *const qs.Arena, page_size: u64) void {
    const ptr = arena.buf.ptr orelse return;
    const cap = arena.capacity();
    if (cap == 0) return;
    const step: usize = @intCast(@max(page_size, 4096));
    var off: usize = 0;
    while (off < cap) : (off += step) {
        const vp: *volatile u8 = @ptrCast(ptr + off);
        vp.* = 0;
    }
    const last: *volatile u8 = @ptrCast(ptr + cap - 1);
    last.* = 0;
}

/// Resident extra pool block (`k >= 1`) holding `places_cap` requests in pooled per-layer KV/QSA
/// Metal buffers and one compact block arena, with zero-copy `SlotDataflowState` views per place.
pub const PoolBlock = struct {
    allocator: Allocator,
    spec: PoolPlaceSpec,
    places_cap: u32,
    total_bytes: u64,
    alloc_ms: f64,

    kv_k_arenas: []qs.Arena,
    kv_v_arenas: []qs.Arena,
    qsa_arenas: []qs.Arena,
    compact_arena: qs.Arena,

    // Pooled `[P, ...]` backing tensors for upcoming 1-launch-per-block GDN/QSA kernels.
    kv_k_pools: []qs.Tensor,
    kv_v_pools: []qs.Tensor,
    qsa_k_pools: []qs.Tensor,
    qsa_k_pool_qs: []qs.Tensor,
    qsa_k_pool_ss: []qs.Tensor,
    qsa_k_raw_tails: []qs.Tensor,
    gdn_state_pools: []qs.Tensor,
    gdn_conv_pools: []qs.Tensor,
    gdn_state_alt_pools: []qs.Tensor,
    gdn_conv_alt_pools: []qs.Tensor,
    ple_conv_pool: ?qs.Tensor = null,
    ple_conv_alt_pool: ?qs.Tensor = null,
    df2_k_ring_pools: []qs.Tensor,
    df2_v_ring_pools: []qs.Tensor,
    logits_f32_pool: qs.Tensor,

    // Zero-copy per-place views (`0..places_cap-1`).
    places: []forward_dataflow.SlotDataflowState,
    df2_slots: []drafter_dflash2.DFlash2SlotState,
    in_use: []bool,
    active_places: u32 = 0,
    in_flight: u32 = 0,

    const PlaceHostArrays = struct {
        places: []forward_dataflow.SlotDataflowState,
        df2_slots: []drafter_dflash2.DFlash2SlotState,

        fn deinit(self: *PlaceHostArrays, allocator: Allocator) void {
            for (self.df2_slots) |*ds| ds.deinitSlices(allocator);
            if (self.df2_slots.len > 0) allocator.free(self.df2_slots);
            for (self.places) |*sl| freePlaceSlices(allocator, sl);
            allocator.free(self.places);
        }
    };

    /// Allocates every per-place host slice (`places[0..places_cap]` and optional `df2_slots`)
    /// with atomic per-iteration commit of `built_places` / `built_df2` so OOM at any allocation
    /// point (including `df2_slots` `k_rings`/`v_rings`) runs inner `errdefer`s without double-free (M4).
    fn allocAllPlaceHostArrays(
        allocator: Allocator,
        spec: PoolPlaceSpec,
        places_cap: u32,
        has_df2_rings: bool,
        planned_gpu_cores: u32,
    ) Allocator.Error!PlaceHostArrays {
        const places = try allocator.alloc(forward_dataflow.SlotDataflowState, places_cap);
        var built_places: usize = 0;
        errdefer {
            for (places[0..built_places]) |*sl| freePlaceSlices(allocator, sl);
            allocator.free(places);
        }

        const df2_slots: []drafter_dflash2.DFlash2SlotState = if (has_df2_rings)
            try allocator.alloc(drafter_dflash2.DFlash2SlotState, places_cap)
        else
            &.{};
        var built_df2: usize = 0;
        errdefer {
            for (df2_slots[0..built_df2]) |*ds| ds.deinitSlices(allocator);
            if (df2_slots.len > 0) allocator.free(df2_slots);
        }

        for (0..places_cap) |pi| {
            const gdn_arr = try allocator.alloc(quickweights.GdnStateDvDk, spec.gdn_layers);
            errdefer allocator.free(gdn_arr);
            const conv_arr = try allocator.alloc(qs.Tensor, spec.gdn_layers);
            errdefer allocator.free(conv_arr);
            const gdn_alt_arr: ?[]quickweights.GdnStateDvDk = if (spec.use_gdn_pingpong) try allocator.alloc(quickweights.GdnStateDvDk, spec.gdn_layers) else null;
            errdefer if (gdn_alt_arr) |a| allocator.free(a);
            const conv_alt_arr: ?[]qs.Tensor = if (spec.use_gdn_pingpong) try allocator.alloc(qs.Tensor, spec.gdn_layers) else null;
            errdefer if (conv_alt_arr) |a| allocator.free(a);

            const kvk_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
            errdefer allocator.free(kvk_arr);
            const kvv_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
            errdefer allocator.free(kvv_arr);
            const qsa_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
            errdefer allocator.free(qsa_arr);
            const qsa_q_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
            errdefer allocator.free(qsa_q_arr);
            const qsa_s_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
            errdefer allocator.free(qsa_s_arr);
            const qsa_q_len = try allocator.alloc(u32, spec.full_attn_layers);
            errdefer allocator.free(qsa_q_len);
            const qsa_tail_arr = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
            errdefer allocator.free(qsa_tail_arr);
            const qsa_tail_lens = try allocator.alloc(u32, spec.full_attn_layers);
            errdefer allocator.free(qsa_tail_lens);
            const qsa_nb_arr = try allocator.alloc(u32, spec.full_attn_layers);
            errdefer allocator.free(qsa_nb_arr);

            var df2_kr: []qs.Tensor = &.{};
            var df2_vr: []qs.Tensor = &.{};
            if (has_df2_rings) {
                df2_kr = try allocator.alloc(qs.Tensor, spec.df2_layers);
                errdefer allocator.free(df2_kr);
                df2_vr = try allocator.alloc(qs.Tensor, spec.df2_layers);
            }

            // All fallible allocations for iteration `pi` succeeded; commit infallibly.
            @memset(qsa_q_len, 0);
            @memset(qsa_tail_lens, 0);
            @memset(qsa_nb_arr, 0);
            places[pi] = .{
                .gdn_states = gdn_arr,
                .gdn_conv_states = conv_arr,
                .gdn_states_alt = gdn_alt_arr,
                .gdn_conv_states_alt = conv_alt_arr,
                .gdn_buf_idx = @splat(0),
                .kv_k_caches = kvk_arr,
                .kv_v_caches = kvv_arr,
                .qsa_k_pools = qsa_arr,
                .qsa_k_pool_q = qsa_q_arr,
                .qsa_k_pool_s = qsa_s_arr,
                .qsa_k_pool_q_len = qsa_q_len,
                .qsa_k_raw_tails = qsa_tail_arr,
                .qsa_k_tail_lens = qsa_tail_lens,
                .qsa_nb_cached = qsa_nb_arr,
                .ple_conv_state = null,
                .ple_conv_state_alt = null,
                .ple_conv_buf_idx = 0,
                .ple_conv_valid = false,
                .ple_prev_toks = @splat(0),
                .ple_prev_valid = false,
                .kv_pos = 0,
                .dirty = false,
                .logits_f32 = undefined,
                .planned_gpu_cores = planned_gpu_cores,
            };
            built_places = pi + 1;
            if (has_df2_rings) {
                df2_slots[pi] = .{
                    .k_rings = df2_kr,
                    .v_rings = df2_vr,
                    .prefill_taps = &.{},
                    .ring_cap = spec.df2_ring_cap,
                    .sliding_window = spec.df2_sliding_window,
                };
                built_df2 = pi + 1;
            }
        }
        return .{ .places = places, .df2_slots = df2_slots };
    }

    pub fn createAndPrefault(
        allocator: Allocator,
        ctx: *qs.Context,
        spec: PoolPlaceSpec,
        places_cap: u32,
        page_size: u64,
        planned_gpu_cores: u32,
        refusal_out: ?*model_weights.Refusal,
    ) qs.Error!PoolBlock {
        if (places_cap == 0) return error.InvalidShape;
        const t0: i128 = std.Io.Clock.awake.now(io).nanoseconds;
        const sizes = computeBlockBufferSizes(spec, places_cap, page_size);
        const p_i32: i32 = @intCast(places_cap);

        const kv_k_arenas = try allocator.alloc(qs.Arena, spec.full_attn_layers);
        var kv_k_built: usize = 0;
        errdefer {
            for (kv_k_arenas[0..kv_k_built]) |*a| a.deinit();
            allocator.free(kv_k_arenas);
        }
        const kv_v_arenas = try allocator.alloc(qs.Arena, spec.full_attn_layers);
        var kv_v_built: usize = 0;
        errdefer {
            for (kv_v_arenas[0..kv_v_built]) |*a| a.deinit();
            allocator.free(kv_v_arenas);
        }
        const qsa_arenas = try allocator.alloc(qs.Arena, spec.full_attn_layers);
        var qsa_built: usize = 0;
        errdefer {
            for (qsa_arenas[0..qsa_built]) |*a| a.deinit();
            allocator.free(qsa_arenas);
        }

        for (0..spec.full_attn_layers) |fi| {
            kv_k_arenas[fi] = try memory_plan.createArena(ctx, .slot_state, sizes.kv_k_per_layer, refusal_out);
            kv_k_built = fi + 1;
            _ = kv_k_arenas[fi].buf.wire();
            cpuTouchArenaPages(&kv_k_arenas[fi], page_size);

            kv_v_arenas[fi] = try memory_plan.createArena(ctx, .slot_state, sizes.kv_v_per_layer, refusal_out);
            kv_v_built = fi + 1;
            _ = kv_v_arenas[fi].buf.wire();
            cpuTouchArenaPages(&kv_v_arenas[fi], page_size);

            qsa_arenas[fi] = try memory_plan.createArena(ctx, .slot_state, sizes.qsa_per_layer, refusal_out);
            qsa_built = fi + 1;
            _ = qsa_arenas[fi].buf.wire();
            cpuTouchArenaPages(&qsa_arenas[fi], page_size);
        }

        var compact_arena = try memory_plan.createArena(ctx, .slot_state, sizes.compact_arena, refusal_out);
        errdefer compact_arena.deinit();
        _ = compact_arena.buf.wire();
        // Zero-fill compact recurrent/PLE/DFlash2/logits arena once on the worker thread.
        if (compact_arena.buf.ptr) |hp| {
            @memset(hp[0..compact_arena.capacity()], 0);
        }

        const kv_k_pools = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(kv_k_pools);
        const kv_v_pools = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(kv_v_pools);
        const qsa_k_pools = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(qsa_k_pools);
        const qsa_k_pool_qs = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(qsa_k_pool_qs);
        const qsa_k_pool_ss = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(qsa_k_pool_ss);
        const qsa_k_raw_tails = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        errdefer allocator.free(qsa_k_raw_tails);

        for (0..spec.full_attn_layers) |fi| {
            kv_k_pools[fi] = try kv_k_arenas[fi].allocTensor(&.{ p_i32, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) }, .bfloat16);
            kv_v_pools[fi] = try kv_v_arenas[fi].allocTensor(&.{ p_i32, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) }, .bfloat16);
            qsa_k_pools[fi] = try qsa_arenas[fi].allocTensor(&.{ p_i32, @intCast(spec.qsa_pool_blocks), @intCast(spec.qsa_hd) }, .bfloat16);
            qsa_k_pool_qs[fi] = try qsa_arenas[fi].allocTensor(&.{ p_i32, @intCast(spec.qsa_pool_blocks), @intCast(spec.qsa_hd) }, .int8);
            qsa_k_pool_ss[fi] = try qsa_arenas[fi].allocTensor(&.{ p_i32, @intCast(spec.qsa_pool_blocks) }, .float32);
            qsa_k_raw_tails[fi] = try qsa_arenas[fi].allocTensor(&.{ p_i32, @intCast(spec.qsa_blk_sz), @intCast(spec.qsa_hd) }, .bfloat16);
        }

        const gdn_dt: qs.DType = if (spec.gdn_state_f32) .float32 else .bfloat16;
        const gdn_state_pools = try allocator.alloc(qs.Tensor, spec.gdn_layers);
        errdefer allocator.free(gdn_state_pools);
        const gdn_conv_pools = try allocator.alloc(qs.Tensor, spec.gdn_layers);
        errdefer allocator.free(gdn_conv_pools);
        const gdn_state_alt_pools: []qs.Tensor = if (spec.use_gdn_pingpong) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
        errdefer if (gdn_state_alt_pools.len > 0) allocator.free(gdn_state_alt_pools);
        const gdn_conv_alt_pools: []qs.Tensor = if (spec.use_gdn_pingpong) try allocator.alloc(qs.Tensor, spec.gdn_layers) else &.{};
        errdefer if (gdn_conv_alt_pools.len > 0) allocator.free(gdn_conv_alt_pools);

        for (0..spec.gdn_layers) |gi| {
            gdn_state_pools[gi] = try compact_arena.allocTensor(&.{ p_i32, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk), @intCast(spec.gdn_dk) }, gdn_dt);
            gdn_conv_pools[gi] = try compact_arena.allocTensor(&.{ p_i32, spec.conv_hist, @intCast(spec.gdn_qkv_dim) }, .bfloat16);
            if (spec.use_gdn_pingpong) {
                gdn_state_alt_pools[gi] = try compact_arena.allocTensor(&.{ p_i32, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk), @intCast(spec.gdn_dk) }, gdn_dt);
                gdn_conv_alt_pools[gi] = try compact_arena.allocTensor(&.{ p_i32, spec.conv_hist, @intCast(spec.gdn_qkv_dim) }, .bfloat16);
            }
        }

        if (spec.gdn_rounds and (!spec.use_gdn_pingpong or spec.gdn_state_f32)) return error.InvalidShape;
        const gdn_rounds: ?forward_dataflow.GdnRounds = if (spec.gdn_rounds) try .init(&compact_arena, spec.gdn_layers, places_cap) else null;

        var ple_conv_pool: ?qs.Tensor = null;
        var ple_conv_alt_pool: ?qs.Tensor = null;
        if (spec.has_ple_layer) {
            ple_conv_pool = try compact_arena.allocTensor(&.{ p_i32, @intCast(spec.ple_state_len), @intCast(spec.ple_c_tot) }, .bfloat16);
            ple_conv_alt_pool = try compact_arena.allocTensor(&.{ p_i32, @intCast(spec.ple_state_len), @intCast(spec.ple_c_tot) }, .bfloat16);
        }

        const has_df2_rings = spec.has_dflash2 and spec.df2_layers > 0 and spec.df2_ring_cap > 0;
        const df2_k_ring_pools: []qs.Tensor = if (has_df2_rings) try allocator.alloc(qs.Tensor, spec.df2_layers) else &.{};
        errdefer if (df2_k_ring_pools.len > 0) allocator.free(df2_k_ring_pools);
        const df2_v_ring_pools: []qs.Tensor = if (has_df2_rings) try allocator.alloc(qs.Tensor, spec.df2_layers) else &.{};
        errdefer if (df2_v_ring_pools.len > 0) allocator.free(df2_v_ring_pools);
        if (has_df2_rings) {
            for (0..spec.df2_layers) |li| {
                df2_k_ring_pools[li] = try compact_arena.allocTensor(&.{ p_i32, @intCast(spec.df2_hkv), @intCast(spec.df2_ring_cap), @intCast(spec.df2_head_dim) }, .bfloat16);
                df2_v_ring_pools[li] = try compact_arena.allocTensor(&.{ p_i32, @intCast(spec.df2_hkv), @intCast(spec.df2_ring_cap), @intCast(spec.df2_head_dim) }, .bfloat16);
            }
        }

        const logits_f32_pool = try compact_arena.allocTensor(&.{ p_i32, @intCast(spec_decode.MAX_VERIFY_TOKENS), @intCast(spec.vocab_size) }, .float32);

        var host_arrays = try allocAllPlaceHostArrays(allocator, spec, places_cap, has_df2_rings, planned_gpu_cores);
        errdefer host_arrays.deinit(allocator);
        const places = host_arrays.places;
        const df2_slots = host_arrays.df2_slots;

        const kv_place_bytes: usize = @intCast(@as(u64, spec.num_key_value_heads) * @as(u64, spec.kv_cap) * @as(u64, spec.head_dim) * 2);
        const qsa_pool_place_bytes: usize = @intCast(@as(u64, spec.qsa_pool_blocks) * @as(u64, spec.qsa_hd) * 2);
        const qsa_q_place_bytes: usize = @intCast(@as(u64, spec.qsa_pool_blocks) * @as(u64, spec.qsa_hd));
        const qsa_s_place_bytes: usize = @intCast(@as(u64, spec.qsa_pool_blocks) * 4);
        const qsa_tail_place_bytes: usize = @intCast(@as(u64, spec.qsa_blk_sz) * @as(u64, spec.qsa_hd) * 2);
        const gdn_state_place_bytes: usize = @intCast(@as(u64, spec.gdn_hv) * @as(u64, spec.gdn_dk) * @as(u64, spec.gdn_dk) * gdn_dt.byteSize());
        const gdn_conv_place_bytes: usize = @intCast(@as(u64, @intCast(@max(spec.conv_hist, 1))) * @as(u64, spec.gdn_qkv_dim) * 2);
        const ple_place_bytes: usize = @intCast(@as(u64, spec.ple_state_len) * @as(u64, spec.ple_c_tot) * 2);
        const logits_place_bytes: usize = @intCast(@as(u64, spec_decode.MAX_VERIFY_TOKENS) * @as(u64, spec.vocab_size) * 4);
        const df2_ring_place_bytes: usize = @intCast(@as(u64, spec.df2_hkv) * @as(u64, spec.df2_ring_cap) * @as(u64, spec.df2_head_dim) * 2);

        const lr_i: i32 = @intCast(@max(spec.hc_lowrank, 1));
        const topk_i: i32 = @intCast(@max(spec.num_experts_per_tok, 1));

        for (0..places_cap) |pi| {
            const p_u32: u32 = @intCast(pi);
            const sl = &places[pi];

            for (0..spec.gdn_layers) |gi| {
                sl.gdn_states[gi] = .{ .raw = try slicePooledTensor(gdn_state_pools[gi], p_u32, gdn_state_place_bytes, &.{ 1, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk), @intCast(spec.gdn_dk) }) };
                sl.gdn_conv_states[gi] = try slicePooledTensor(gdn_conv_pools[gi], p_u32, gdn_conv_place_bytes, &.{ spec.conv_hist, @intCast(spec.gdn_qkv_dim) });
                if (spec.use_gdn_pingpong) {
                    sl.gdn_states_alt.?[gi] = .{ .raw = try slicePooledTensor(gdn_state_alt_pools[gi], p_u32, gdn_state_place_bytes, &.{ 1, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk), @intCast(spec.gdn_dk) }) };
                    sl.gdn_conv_states_alt.?[gi] = try slicePooledTensor(gdn_conv_alt_pools[gi], p_u32, gdn_conv_place_bytes, &.{ spec.conv_hist, @intCast(spec.gdn_qkv_dim) });
                }
            }

            if (gdn_rounds) |rounds| sl.gdn_round = .{
                .rounds = rounds,
                .block = @intFromPtr(gdn_state_pools.ptr),
                .place = p_u32,
                .pools = .{ .states = .{ gdn_state_pools, gdn_state_alt_pools }, .convs = .{ gdn_conv_pools, gdn_conv_alt_pools } },
            };

            for (0..spec.full_attn_layers) |fi| {
                sl.kv_k_caches[fi] = try slicePooledTensor(kv_k_pools[fi], p_u32, kv_place_bytes, &.{ 1, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) });
                sl.kv_v_caches[fi] = try slicePooledTensor(kv_v_pools[fi], p_u32, kv_place_bytes, &.{ 1, @intCast(spec.num_key_value_heads), @intCast(spec.kv_cap), @intCast(spec.head_dim) });
                sl.qsa_k_pools[fi] = try slicePooledTensor(qsa_k_pools[fi], p_u32, qsa_pool_place_bytes, &.{ @intCast(spec.qsa_pool_blocks), @intCast(spec.qsa_hd) });
                sl.qsa_k_pool_q[fi] = try slicePooledTensor(qsa_k_pool_qs[fi], p_u32, qsa_q_place_bytes, &.{ @intCast(spec.qsa_pool_blocks), @intCast(spec.qsa_hd) });
                sl.qsa_k_pool_s[fi] = try slicePooledTensor(qsa_k_pool_ss[fi], p_u32, qsa_s_place_bytes, &.{@intCast(spec.qsa_pool_blocks)});
                sl.qsa_k_raw_tails[fi] = try slicePooledTensor(qsa_k_raw_tails[fi], p_u32, qsa_tail_place_bytes, &.{ @intCast(spec.qsa_blk_sz), @intCast(spec.qsa_hd) });
            }
            if (spec.full_attn_layers > 0) {
                sl.qsa_pool = .{
                    .block_id = @intFromPtr(kv_k_pools.ptr),
                    .place = p_u32,
                    .kv_k_pools = kv_k_pools,
                    .kv_v_pools = kv_v_pools,
                    .qsa_k_pools = qsa_k_pools,
                    .qsa_k_raw_tails = qsa_k_raw_tails,
                };
            }

            sl.ple_conv_state = if (ple_conv_pool) |pp|
                try slicePooledTensor(pp, p_u32, ple_place_bytes, &.{ 1, @intCast(spec.ple_state_len), @intCast(spec.ple_c_tot) })
            else
                null;
            sl.ple_conv_state_alt = if (ple_conv_alt_pool) |pp|
                try slicePooledTensor(pp, p_u32, ple_place_bytes, &.{ 1, @intCast(spec.ple_state_len), @intCast(spec.ple_c_tot) })
            else
                null;
            sl.logits_f32 = try slicePooledTensor(logits_f32_pool, p_u32, logits_place_bytes, &.{ @intCast(spec_decode.MAX_VERIFY_TOKENS), @intCast(spec.vocab_size) });

            const pp_ones_lr = try compact_arena.allocTensor(&.{ 1, lr_i }, .bfloat16);
            const pp_two_s = try compact_arena.allocTensor(&.{1}, .bfloat16);
            const pp_qsa_pos = try compact_arena.allocTensor(&.{1}, .int32);
            const pp_rope_probe = try compact_arena.allocTensor(&.{ 1, 1, 1, 64 }, .float32);
            const pp_moe_ids = try compact_arena.allocTensor(&.{topk_i}, .uint32);
            const pp_ple_params: ?qs.Tensor = if (spec.has_ple_layer) try compact_arena.allocTensor(&.{81}, .int64) else null;
            var pp_tok_id: [2]qs.Tensor = undefined;
            var pp_tok_val: [2]qs.Tensor = undefined;
            var pp_nonfinite: [2]qs.Tensor = undefined;
            var pp_ple_hist: [2]qs.Tensor = undefined;
            for (0..2) |bi| {
                pp_tok_id[bi] = try compact_arena.allocTensor(&.{1}, .int32);
                pp_tok_val[bi] = try compact_arena.allocTensor(&.{ 1, 1 }, .float32);
                pp_nonfinite[bi] = try compact_arena.allocTensor(&.{1}, .uint32);
                pp_ple_hist[bi] = try compact_arena.allocTensor(&.{ 1, @intCast(ple_hash.MAX_NGRAM_SIZE - 1) }, .uint32);
            }

            if (has_df2_rings) {
                for (0..spec.df2_layers) |li| {
                    df2_slots[pi].k_rings[li] = try slicePooledTensor(df2_k_ring_pools[li], p_u32, df2_ring_place_bytes, &.{ @intCast(spec.df2_hkv), @intCast(spec.df2_ring_cap), @intCast(spec.df2_head_dim) });
                    df2_slots[pi].v_rings[li] = try slicePooledTensor(df2_v_ring_pools[li], p_u32, df2_ring_place_bytes, &.{ @intCast(spec.df2_hkv), @intCast(spec.df2_ring_cap), @intCast(spec.df2_head_dim) });
                }
            }

            @memset(pp_ones_lr.hostSlice(u16).?, qs.f32ToBf16(1.0));
            pp_two_s.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);
            const pr = pp_rope_probe.hostSlice(f32).?;
            @memset(pr[0..32], 1.0);
            @memset(pr[32..64], 0.0);
            const mit = pp_moe_ids.hostSlice(u32).?;
            for (0..@as(usize, @intCast(topk_i))) |idx| mit[idx] = @intCast(idx);

            sl.plain_pipe = .{
                .ones_lr = pp_ones_lr,
                .two_s = pp_two_s,
                .qsa_pos_i32 = pp_qsa_pos,
                .attn_rope_probe = pp_rope_probe,
                .moe_id_toks = pp_moe_ids,
                .ple_params = pp_ple_params,
                .ple_params_ready = false,
                .tok_id = pp_tok_id,
                .tok_val = pp_tok_val,
                .nonfinite = pp_nonfinite,
                .ple_prev_hist = pp_ple_hist,
            };
        }

        const in_use = try allocator.alloc(bool, places_cap);
        @memset(in_use, false);
        const t1: i128 = std.Io.Clock.awake.now(io).nanoseconds;
        const alloc_ms: f64 = @as(f64, @floatFromInt(@max(t1 - t0, 0))) / 1.0e6;

        return .{
            .allocator = allocator,
            .spec = spec,
            .places_cap = places_cap,
            .total_bytes = sizes.total_bytes,
            .alloc_ms = alloc_ms,
            .kv_k_arenas = kv_k_arenas,
            .kv_v_arenas = kv_v_arenas,
            .qsa_arenas = qsa_arenas,
            .compact_arena = compact_arena,
            .kv_k_pools = kv_k_pools,
            .kv_v_pools = kv_v_pools,
            .qsa_k_pools = qsa_k_pools,
            .qsa_k_pool_qs = qsa_k_pool_qs,
            .qsa_k_pool_ss = qsa_k_pool_ss,
            .qsa_k_raw_tails = qsa_k_raw_tails,
            .gdn_state_pools = gdn_state_pools,
            .gdn_conv_pools = gdn_conv_pools,
            .gdn_state_alt_pools = gdn_state_alt_pools,
            .gdn_conv_alt_pools = gdn_conv_alt_pools,
            .ple_conv_pool = ple_conv_pool,
            .ple_conv_alt_pool = ple_conv_alt_pool,
            .df2_k_ring_pools = df2_k_ring_pools,
            .df2_v_ring_pools = df2_v_ring_pools,
            .logits_f32_pool = logits_f32_pool,
            .places = places,
            .df2_slots = df2_slots,
            .in_use = in_use,
        };
    }

    pub fn deinit(self: *PoolBlock) void {
        const a = self.allocator;
        a.free(self.in_use);
        for (self.df2_slots) |*ds| ds.deinitSlices(a);
        if (self.df2_slots.len > 0) a.free(self.df2_slots);
        for (self.places) |*sl| freePlaceSlices(a, sl);
        a.free(self.places);
        if (self.df2_k_ring_pools.len > 0) a.free(self.df2_k_ring_pools);
        if (self.df2_v_ring_pools.len > 0) a.free(self.df2_v_ring_pools);
        if (self.gdn_conv_alt_pools.len > 0) a.free(self.gdn_conv_alt_pools);
        if (self.gdn_state_alt_pools.len > 0) a.free(self.gdn_state_alt_pools);
        a.free(self.gdn_conv_pools);
        a.free(self.gdn_state_pools);
        a.free(self.qsa_k_raw_tails);
        a.free(self.qsa_k_pool_ss);
        a.free(self.qsa_k_pool_qs);
        a.free(self.qsa_k_pools);
        a.free(self.kv_v_pools);
        a.free(self.kv_k_pools);
        self.compact_arena.deinit();
        for (self.qsa_arenas) |*ar| ar.deinit();
        a.free(self.qsa_arenas);
        for (self.kv_v_arenas) |*ar| ar.deinit();
        a.free(self.kv_v_arenas);
        for (self.kv_k_arenas) |*ar| ar.deinit();
        a.free(self.kv_k_arenas);
    }

    /// Resets ONLY `place_idx` inside this block using the single shared `resetSlotDataflowState`
    /// rules (Block 0 rules: skips alt/logits/ring-byte memsets; resets DFlash2 ring cursors only;
    /// never touches neighbor places `j != place_idx`).
    pub fn resetPoolPlace(self: *PoolBlock, place_idx: u32, force: bool) void {
        if (place_idx >= self.places.len) return;
        const ds: ?*drafter_dflash2.DFlash2SlotState = if (place_idx < self.df2_slots.len) &self.df2_slots[place_idx] else null;
        resetSlotDataflowState(&self.places[place_idx], ds, force);
    }

    fn freePlaceSlices(allocator: Allocator, sl: *forward_dataflow.SlotDataflowState) void {
        allocator.free(sl.gdn_states);
        allocator.free(sl.gdn_conv_states);
        if (sl.gdn_states_alt) |a| allocator.free(a);
        if (sl.gdn_conv_states_alt) |a| allocator.free(a);
        allocator.free(sl.kv_k_caches);
        allocator.free(sl.kv_v_caches);
        allocator.free(sl.qsa_k_pools);
        allocator.free(sl.qsa_k_pool_q);
        allocator.free(sl.qsa_k_pool_s);
        allocator.free(sl.qsa_k_pool_q_len);
        allocator.free(sl.qsa_k_raw_tails);
        allocator.free(sl.qsa_k_tail_lens);
        allocator.free(sl.qsa_nb_cached);
    }
};

/// Single shared reset function for ANY `SlotDataflowState` (Block 0 AND extra Pool Block places, M3).
/// Follows Block 0's rules (`qwen4#70`): zeroes primary GDN state/conv and PLE conv, resets QSA/PLE/
/// DFlash2/MTP/verify_capture cursors, and skips write-before-read alt buffers, `logits_f32`, KV/QSA
/// storage, and DFlash2 ring bytes (~90 MiB/request memset stall avoided on the step thread).
pub fn resetSlotDataflowState(
    sl: *forward_dataflow.SlotDataflowState,
    df2_slot: ?*drafter_dflash2.DFlash2SlotState,
    force: bool,
) void {
    sl.dflash2_tap_enabled = true;
    if (sl.gdn_round) |*r| r.reset();
    if (!force and !sl.dirty and sl.kv_pos == 0 and !sl.plain_pipe_discarded) return;
    for (sl.gdn_states) |st| {
        if (st.raw.hostPtr()) |hp| @memset(hp[0..st.raw.nbytes()], 0);
    }
    for (sl.gdn_conv_states) |cs| {
        if (cs.hostPtr()) |hp| @memset(hp[0..cs.nbytes()], 0);
    }
    // `gdn_states_alt` / `gdn_conv_states_alt`, `ple_conv_state_alt`, `logits_f32`, KV/QSA pools,
    // and DFlash2 `k_rings`/`v_rings` are write-before-read after cursor reset; skip host memset.
    sl.gdn_buf_idx = @splat(0);
    sl.resetQsaCursors();
    if (sl.ple_conv_state) |pcs| {
        if (pcs.hostPtr()) |hp| @memset(hp[0..pcs.nbytes()], 0);
    }
    sl.ple_conv_buf_idx = 0;
    sl.ple_conv_valid = false;
    sl.ple_prev_toks = @splat(0);
    sl.ple_prev_valid = false;
    if (sl.plain_pipe) |*pp| {
        for (0..2) |bi| {
            if (pp.tok_id[bi].hostSlice(i32)) |s| s[0] = 0;
            if (pp.tok_val[bi].hostSlice(f32)) |s| s[0] = 0.0;
            if (pp.nonfinite[bi].hostSlice(u32)) |s| s[0] = 0;
            if (pp.ple_prev_hist[bi].hostSlice(u32)) |s| @memset(s, 0);
        }
    }
    if (sl.verify_capture) |*vc| vc.clearActive();
    if (sl.mtp) |*ms| {
        ms.reset();
        @memset(ms.last_stream.hostSlice(u16).?, 0);
        @memset(ms.draft_stream.hostSlice(u16).?, 0);
        @memset(ms.draft_k.hostSlice(u16).?, 0);
        @memset(ms.draft_v.hostSlice(u16).?, 0);
        @memset(ms.draft_kraw.hostSlice(u16).?, 0);
        @memset(ms.qsa_k_raw_tail.hostSlice(u16).?, 0);
    }
    if (df2_slot) |ds| ds.reset();
    sl.dflash2_tap = null;
    sl.dflash2_tap_captured_rows = 0;
    sl.dflash2_tap_enabled = true;
    sl.mtp_observe_enabled = true;
    sl.plain_pipe_discarded = false;
    sl.kv_pos = 0;
    sl.dirty = false;
}

/// Result posted by `PoolAllocWorker` for single-thread step-boundary publication.
pub const CompletedBlock = union(enum) {
    ready: struct {
        extra_idx: u32,
        block: PoolBlock,
    },
    refused: struct {
        extra_idx: u32,
        err_name: []const u8,
    },
};

/// Dedicated background thread that ONLY builds (allocates, wires, prefaults) extra pool blocks
/// off the step thread. The step thread publishes ready blocks into `MemoryPlan` and updates
/// `quickbatch`'s ready-places gate (`engine-pool-blocks.md` §1.3.1).
pub const PoolAllocWorker = struct {
    allocator: Allocator,
    ctx: *qs.Context,
    spec: PoolPlaceSpec,
    page_size: u64,
    planned_gpu_cores: u32,
    wake_fn: ?*const fn (?*anyopaque) void = null,
    wake_ctx: ?*anyopaque = null,

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    stop: bool = false,
    in_flight: bool = false,
    req_extra_idx: ?u32 = null,
    req_places: u32 = 0,
    /// Runs once on the worker's thread, before the next block. What it makes is there when the block is.
    before_block: ?BeforeBlock = null,
    completed: ?CompletedBlock = null,
    thread: ?std.Thread = null,

    pub const BeforeBlock = struct { ctx: *anyopaque, run: *const fn (*anyopaque) void };

    pub fn start(
        allocator: Allocator,
        ctx: *qs.Context,
        spec: PoolPlaceSpec,
        page_size: u64,
        planned_gpu_cores: u32,
    ) !*PoolAllocWorker {
        const w = try allocator.create(PoolAllocWorker);
        errdefer allocator.destroy(w);
        w.* = .{
            .allocator = allocator,
            .ctx = ctx,
            .spec = spec,
            .page_size = page_size,
            .planned_gpu_cores = planned_gpu_cores,
        };
        w.thread = try std.Thread.spawn(.{}, workerMain, .{w});
        return w;
    }

    pub fn setWake(self: *PoolAllocWorker, wake_fn: ?*const fn (?*anyopaque) void, wake_ctx: ?*anyopaque) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.wake_fn = wake_fn;
        self.wake_ctx = wake_ctx;
    }

    pub fn stopAndDestroy(self: *PoolAllocWorker) void {
        {
            self.mu.lockUncancelable(io);
            self.stop = true;
            self.cond.broadcast(io);
            self.mu.unlock(io);
        }
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        if (self.completed) |*c| {
            switch (c.*) {
                .ready => |*r| r.block.deinit(),
                .refused => {},
            }
            self.completed = null;
        }
        const a = self.allocator;
        a.destroy(self);
    }

    /// Requests off-step creation of extra block `extra_idx`. Returns `true` if queued,
    /// `false` if a build is already in flight or awaiting publish.
    pub fn requestBlock(self: *PoolAllocWorker, extra_idx: u32, places: u32, before_block: ?BeforeBlock) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.stop or self.in_flight or self.req_extra_idx != null or self.completed != null) return false;
        self.before_block = before_block;
        self.req_extra_idx = extra_idx;
        self.req_places = places;
        self.in_flight = true;
        self.cond.signal(io);
        return true;
    }

    pub fn isBusy(self: *PoolAllocWorker) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.in_flight or self.req_extra_idx != null;
    }

    /// Non-blocking poll called by the step thread at step boundaries.
    pub fn takeCompleted(self: *PoolAllocWorker) ?CompletedBlock {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const out = self.completed;
        self.completed = null;
        return out;
    }

    /// Cancels any queued build, waits for an in-flight build to finish, and discards its result
    /// without publishing it (N2: ensures a mid-build block never appears after `trim`).
    pub fn waitAndDiscardInFlight(self: *PoolAllocWorker) void {
        self.mu.lockUncancelable(io);
        if (self.req_extra_idx != null) {
            self.req_extra_idx = null;
            self.req_places = 0;
            self.in_flight = false;
        }
        while (self.in_flight) {
            self.cond.waitUncancelable(io, &self.mu);
        }
        const dropped = self.completed;
        self.completed = null;
        self.mu.unlock(io);
        if (dropped) |c| {
            switch (c) {
                .ready => |r| {
                    var b = r.block;
                    b.deinit();
                },
                .refused => {},
            }
        }
    }

    fn workerMain(self: *PoolAllocWorker) void {
        while (true) {
            var extra_idx: u32 = 0;
            var places: u32 = 0;
            var before_block: ?BeforeBlock = null;
            {
                self.mu.lockUncancelable(io);
                while (!self.stop and self.req_extra_idx == null) {
                    self.cond.waitUncancelable(io, &self.mu);
                }
                if (self.stop) {
                    self.mu.unlock(io);
                    return;
                }
                extra_idx = self.req_extra_idx.?;
                places = self.req_places;
                before_block = self.before_block;
                self.req_extra_idx = null;
                self.before_block = null;
                self.mu.unlock(io);
            }
            if (before_block) |b| b.run(b.ctx);

            var refusal: model_weights.Refusal = .{};
            const built = PoolBlock.createAndPrefault(
                self.allocator,
                self.ctx,
                self.spec,
                places,
                self.page_size,
                self.planned_gpu_cores,
                &refusal,
            );

            var wake_fn_opt: ?*const fn (?*anyopaque) void = null;
            var wake_ctx_opt: ?*anyopaque = null;
            {
                self.mu.lockUncancelable(io);
                defer self.mu.unlock(io);
                self.in_flight = false;
                if (self.stop) {
                    self.cond.broadcast(io);
                    if (built) |blk_val| {
                        var b = blk_val;
                        b.deinit();
                    } else |_| {}
                    return;
                }
                self.completed = if (built) |blk_val|
                    .{ .ready = .{ .extra_idx = extra_idx, .block = blk_val } }
                else |err|
                    .{ .refused = .{ .extra_idx = extra_idx, .err_name = @errorName(err) } };
                self.cond.broadcast(io);
                wake_fn_opt = self.wake_fn;
                wake_ctx_opt = self.wake_ctx;
            }
            if (wake_fn_opt) |wf| wf(wake_ctx_opt);
        }
    }
};

/// Pure host state machine for block readiness, explicit `gpu_slot <-> (block, place)` mapping,
/// middle-block `trim()`, and OS-refusal latch (tested standalone without GPU and embedded in
/// `MetalExecutor` so runtime invariants are verified deterministically).
pub const PoolRegistry = struct {
    pub const BlockSlot = struct {
        ready: bool = false,
        places_cap: u32 = 0,
        active_places: u32 = 0,
        in_flight: u32 = 0,
        block_bytes: u64 = 0,
    };

    pub const PlaceCoord = struct {
        /// `0` = Block 0 (place 0), `1..extra_block_count` = extra block `block_idx - 1`.
        block_idx: u32,
        place_idx: u32,
    };

    allocator: Allocator,
    contract: QuickbatchMemoryContract,
    /// `extra_blocks[ei]` corresponds to `block_idx = ei + 1`.
    extra_blocks: []BlockSlot,
    /// Occupied bitmap across all `contract.num_pages` logical place handles (`0` = Block 0).
    occupied: []bool,
    ready_places: u32 = 1,
    live_extra_bytes: u64 = 0,
    peak_extra_bytes: u64 = 0,
    os_refused_latch: bool = false,
    os_refusal_retry_armed: bool = false,
    os_refusal_last_ns: i128 = 0,
    os_refusal_retry_after_ns: i128 = 30 * std.time.ns_per_s,
    os_alloc_refusals: std.atomic.Value(u64) = .init(0),
    os_refusal_retries: std.atomic.Value(u64) = .init(0),
    building_block_idx: std.atomic.Value(u32) = .init(0),
    building_bytes: std.atomic.Value(u64) = .init(0),

    pub fn init(allocator: Allocator, contract: QuickbatchMemoryContract) !PoolRegistry {
        const extra = try allocator.alloc(BlockSlot, contract.extra_block_count);
        errdefer allocator.free(extra);
        for (extra, 0..) |*eb, ei| {
            const ei_u32: u32 = @intCast(ei);
            eb.* = .{
                .ready = false,
                .places_cap = contract.placesInExtraBlock(ei_u32),
                .block_bytes = contract.bytesInExtraBlock(ei_u32),
            };
        }
        const occ = try allocator.alloc(bool, contract.num_pages);
        @memset(occ, false);
        return .{
            .allocator = allocator,
            .contract = contract,
            .extra_blocks = extra,
            .occupied = occ,
        };
    }

    pub fn deinit(self: *PoolRegistry) void {
        self.allocator.free(self.occupied);
        self.allocator.free(self.extra_blocks);
    }

    pub fn placeHandleFor(self: *const PoolRegistry, block_idx: u32, place_idx: u32) ?u32 {
        if (block_idx == 0) return if (place_idx == 0) 0 else null;
        const ei = block_idx - 1;
        if (ei >= self.extra_blocks.len) return null;
        if (place_idx >= self.extra_blocks[ei].places_cap) return null;
        return 1 + ei * self.contract.places_per_block + place_idx;
    }

    pub fn coordForHandle(self: *const PoolRegistry, gpu_slot: u32) ?PlaceCoord {
        if (gpu_slot >= self.occupied.len) return null;
        if (gpu_slot == 0) return .{ .block_idx = 0, .place_idx = 0 };
        if (self.contract.places_per_block == 0) return null;
        const rel = gpu_slot - 1;
        const ei = rel / self.contract.places_per_block;
        const pi = rel % self.contract.places_per_block;
        if (ei >= self.extra_blocks.len or pi >= self.extra_blocks[ei].places_cap) return null;
        return .{ .block_idx = ei + 1, .place_idx = pi };
    }

    pub fn isHandleReady(self: *const PoolRegistry, gpu_slot: u32) bool {
        const c = self.coordForHandle(gpu_slot) orelse return false;
        if (c.block_idx == 0) return true;
        return self.extra_blocks[c.block_idx - 1].ready;
    }

    pub fn activePlaces(self: *const PoolRegistry) u32 {
        var active: u32 = if (self.occupied[0]) 1 else 0;
        for (self.extra_blocks) |eb| {
            if (eb.ready) active += eb.active_places;
        }
        return active;
    }

    pub fn freeReadyPlaces(self: *const PoolRegistry) u32 {
        var free_cnt: u32 = if (!self.occupied[0]) 1 else 0;
        for (self.extra_blocks) |eb| {
            if (eb.ready) free_cnt += eb.places_cap -| eb.active_places;
        }
        return free_cnt;
    }

    /// Picks a free place in an **already-ready** block (lowest block index first, preferring
    /// existing blocks before opening a new one, and avoiding `avoid_slot` if another ready
    /// place exists). Never returns a place in a non-ready or trimmed block.
    pub fn pickFreeReadyPlace(self: *const PoolRegistry, avoid_slot: ?u32) ?u32 {
        var fallback: ?u32 = null;
        if (!self.occupied[0]) {
            if (avoid_slot != null and avoid_slot.? == 0) {
                fallback = 0;
            } else {
                return 0;
            }
        }
        for (self.extra_blocks, 0..) |eb, ei| {
            if (!eb.ready) continue;
            const base = 1 + @as(u32, @intCast(ei)) * self.contract.places_per_block;
            for (0..eb.places_cap) |pi| {
                const h = base + @as(u32, @intCast(pi));
                if (!self.occupied[h]) {
                    if (avoid_slot != null and avoid_slot.? == h) {
                        if (fallback == null) fallback = h;
                    } else {
                        return h;
                    }
                }
            }
        }
        return fallback;
    }

    pub fn acquirePlace(self: *PoolRegistry, gpu_slot: u32) bool {
        const c = self.coordForHandle(gpu_slot) orelse return false;
        if (c.block_idx > 0 and !self.extra_blocks[c.block_idx - 1].ready) return false;
        if (self.occupied[gpu_slot]) return false;
        self.occupied[gpu_slot] = true;
        if (c.block_idx > 0) self.extra_blocks[c.block_idx - 1].active_places += 1;
        return true;
    }

    pub fn releasePlace(self: *PoolRegistry, gpu_slot: u32) void {
        const c = self.coordForHandle(gpu_slot) orelse return;
        if (!self.occupied[gpu_slot]) return;
        self.occupied[gpu_slot] = false;
        if (c.block_idx > 0) self.extra_blocks[c.block_idx - 1].active_places -|= 1;
    }

    pub fn osAllocRefusals(self: *const PoolRegistry) u64 {
        return self.os_alloc_refusals.load(.acquire);
    }

    pub fn osRefusalRetries(self: *const PoolRegistry) u64 {
        return self.os_refusal_retries.load(.acquire);
    }

    pub fn buildingBlockIdx(self: *const PoolRegistry) u32 {
        return self.building_block_idx.load(.acquire);
    }

    pub fn buildingBytes(self: *const PoolRegistry) u64 {
        return self.building_bytes.load(.acquire);
    }

    pub fn setBuilding(self: *PoolRegistry, extra_idx: u32, block_bytes: u64) void {
        self.building_block_idx.store(extra_idx + 1, .release);
        self.building_bytes.store(block_bytes, .release);
    }

    pub fn clearBuilding(self: *PoolRegistry) void {
        self.building_block_idx.store(0, .release);
        self.building_bytes.store(0, .release);
    }

    /// Selects the lowest-index unallocated extra block to build when demand warrants it.
    /// M1: never builds while completely idle (`activePlaces() == 0 && pending_count == 0`).
    /// M5: single retry owner after OS refusal — retries once after a request ends OR after
    /// `os_refusal_retry_after_ns`, never on every step, and counts every retry.
    pub fn nextBlockToAllocate(self: *PoolRegistry, pending_count: usize) ?u32 {
        const now_ns: i128 = if (self.os_refused_latch) std.Io.Clock.awake.now(io).nanoseconds else 0;
        return self.nextBlockToAllocateAt(pending_count, now_ns);
    }

    pub fn nextBlockToAllocateAt(self: *PoolRegistry, pending_count: usize, now_ns: i128) ?u32 {
        const has_demand = (pending_count > 0) or (self.activePlaces() > 0 and self.freeReadyPlaces() <= 1);
        if (!has_demand) return null;
        var candidate: ?u32 = null;
        for (self.extra_blocks, 0..) |eb, ei| {
            if (!eb.ready) {
                candidate = @intCast(ei);
                break;
            }
        }
        const cand = candidate orelse return null;
        if (self.os_refused_latch) {
            const elapsed_ok = (now_ns - self.os_refusal_last_ns) >= self.os_refusal_retry_after_ns;
            if (!self.os_refusal_retry_armed and !elapsed_ok) return null;
            self.os_refused_latch = false;
            self.os_refusal_retry_armed = false;
            _ = self.os_refusal_retries.fetchAdd(1, .acq_rel);
        }
        return cand;
    }

    /// Step-thread publication of a completed extra block.
    pub fn publishReadyBlock(self: *PoolRegistry, extra_idx: u32, actual_bytes: u64) u32 {
        const eb = &self.extra_blocks[extra_idx];
        std.debug.assert(!eb.ready);
        eb.ready = true;
        eb.block_bytes = actual_bytes;
        self.clearBuilding();
        self.ready_places += eb.places_cap;
        self.live_extra_bytes += actual_bytes;
        if (self.live_extra_bytes > self.peak_extra_bytes) {
            self.peak_extra_bytes = self.live_extra_bytes;
        }
        return self.ready_places;
    }

    /// Step-thread record of OS allocation refusal (latches until trim, budget change,
    /// request completion, or cooldown elapsed).
    pub fn recordOsRefusal(self: *PoolRegistry) void {
        self.recordOsRefusalAt(std.Io.Clock.awake.now(io).nanoseconds);
    }

    pub fn recordOsRefusalAt(self: *PoolRegistry, now_ns: i128) void {
        self.clearBuilding();
        self.os_refused_latch = true;
        self.os_refusal_retry_armed = false;
        self.os_refusal_last_ns = now_ns;
        _ = self.os_alloc_refusals.fetchAdd(1, .acq_rel);
    }

    /// Called when a request ends so an OS refusal on Block 1 (with nothing to trim) can retry once.
    pub fn onRequestEnded(self: *PoolRegistry) void {
        if (self.os_refused_latch) self.os_refusal_retry_armed = true;
    }

    /// Clears refusal latch when budget changes.
    pub fn onBudgetChanged(self: *PoolRegistry) void {
        self.os_refused_latch = false;
        self.os_refusal_retry_armed = false;
    }

    /// Marks an empty, non-in-flight extra block trimmed (returns freed bytes, or 0 if not trimmable).
    pub fn trimExtraBlock(self: *PoolRegistry, extra_idx: u32) u64 {
        if (extra_idx >= self.extra_blocks.len) return 0;
        const eb = &self.extra_blocks[extra_idx];
        if (!eb.ready or eb.active_places != 0 or eb.in_flight != 0) return 0;
        const freed = eb.block_bytes;
        eb.ready = false;
        self.ready_places -|= eb.places_cap;
        self.live_extra_bytes -|= freed;
        self.os_refused_latch = false;
        self.os_refusal_retry_armed = false;
        return freed;
    }
};

// ── Unit Tests ──────────────────────────────────────────────────────────────

fn sampleHint8Spec(kv_cap: u32) PoolPlaceSpec {
    return .{
        .gdn_layers = 30,
        .full_attn_layers = 10,
        .use_gdn_pingpong = true,
        .gdn_state_f32 = false,
        .gdn_hv = 32,
        .gdn_dk = 128,
        .conv_hist = 3,
        .gdn_qkv_dim = 8192,
        .num_key_value_heads = 2,
        .kv_cap = kv_cap,
        .head_dim = 256,
        .qsa_pool_blocks = @max((kv_cap + 3) / 4, 16),
        .qsa_hd = 128,
        .qsa_blk_sz = 4,
        .has_ple_layer = true,
        .ple_state_len = 4,
        .ple_c_tot = 8192,
        .vocab_size = 248320,
        .has_dflash2 = true,
        .df2_layers = 5,
        .df2_hkv = 2,
        .df2_head_dim = 128,
        .df2_ring_cap = 2048,
        .df2_sliding_window = 2048,
    };
}

test "pool_blocks: every per-layer buffer stays <= 8 GiB across 16K..1M and whole-block fit holds" {
    const testing = std.testing;
    const page: u64 = 16384;
    const open_bytes: u64 = 36 * 1024 * 1024 * 1024;
    const budget_96: u64 = 96 * 1024 * 1024 * 1024;
    const budget_420: u64 = 420 * 1024 * 1024 * 1024;

    for ([_]u32{ 16_384, 131_072, 262_144, 1_048_576 }) |ctx| {
        const spec = sampleHint8Spec(ctx);
        for ([_]u64{ budget_96, budget_420 }) |budget| {
            const c = planQuickbatchMemoryContract(spec, open_bytes, page, budget, budget, 0, MAX_CONCURRENT_HARD_CAP, 0, 0);
            try testing.expect(c.num_pages >= 1);
            try testing.expectEqual(c.num_pages, c.max_batch_size);
            try testing.expectEqual(@as(u64, c.num_pages) * c.bytes_per_page, c.memory_budget_bytes);
            // Unconditional whole-block fit invariant.
            try testing.expect(open_bytes + c.totalExtraBlockBytes() <= budget);
            if (c.places_per_block > 0) {
                const sz = computeBlockBufferSizes(spec, c.places_per_block, page);
                try testing.expect(sz.max_single_buffer <= MAX_POOL_BUFFER_BYTES);
            }
        }
    }

    // N=1 default: zero extra blocks, memory_budget == 1 page, fixed_first == 0 even if B1 passes 92 MiB.
    const c1 = planQuickbatchMemoryContract(sampleHint8Spec(16_384), open_bytes, page, budget_96, budget_96, 0, 1, 0, 92 * 1024 * 1024);
    try testing.expectEqual(@as(u32, 1), c1.num_pages);
    try testing.expectEqual(@as(u32, 0), c1.extra_block_count);
    try testing.expectEqual(@as(u64, 0), c1.first_extra_block_fixed_bytes);
    try testing.expectEqual(@as(u64, 0), c1.totalExtraBlockBytes());

    // B1 fixed cost on first extra block (~92 MiB verify capture arena): whole-block fit includes it.
    const fixed_92m: u64 = 92 * 1024 * 1024;
    const c_b1 = planQuickbatchMemoryContract(sampleHint8Spec(16_384), open_bytes, page, budget_96, budget_96, 0, MAX_CONCURRENT_HARD_CAP, 0, fixed_92m);
    try testing.expect(c_b1.extra_block_count >= 1);
    try testing.expectEqual(roundedArena(fixed_92m, page), c_b1.first_extra_block_fixed_bytes);
    try testing.expect(open_bytes + c_b1.totalExtraBlockBytes() <= budget_96);
}

test "pool_blocks: tail_places rounding boundary picks largest t with block_bytes(t) <= remainder" {
    const testing = std.testing;
    const page: u64 = 16384;
    // Construct a small spec where per-layer 16 KiB rounding makes `block_bytes(t)` slightly
    // larger than `t * raw_bytes` and test `remainder = block_bytes(3) - 1`: must pick 2, not 3!
    const spec: PoolPlaceSpec = .{
        .gdn_layers = 2,
        .full_attn_layers = 1,
        .use_gdn_pingpong = false,
        .gdn_hv = 4,
        .gdn_dk = 32,
        .conv_hist = 3,
        .gdn_qkv_dim = 64,
        .num_key_value_heads = 2,
        .kv_cap = 64,
        .head_dim = 32,
        .qsa_pool_blocks = 16,
        .qsa_hd = 128,
        .qsa_blk_sz = 4,
        .has_ple_layer = false,
        .ple_state_len = 4,
        .ple_c_tot = 64,
        .vocab_size = 512,
    };
    const open_bytes: u64 = 1024 * 1024;
    const p: u32 = 4;
    const full_b = computeBlockBufferSizes(spec, p, page).total_bytes;
    const b2 = computeBlockBufferSizes(spec, 2, page).total_bytes;
    const b3 = computeBlockBufferSizes(spec, 3, page).total_bytes;
    try testing.expect(b3 > b2);

    // Remainder is 1 byte shy of `block_bytes(3)` -> tail_places MUST be 2, and invariant holds.
    const budget_under = open_bytes + full_b + (b3 - 1);
    const c_under = planQuickbatchMemoryContract(spec, open_bytes, page, budget_under, budget_under, 0, 100, p, 0);
    try testing.expectEqual(@as(u32, 1), c_under.num_full_blocks);
    try testing.expectEqual(@as(u32, 2), c_under.tail_places);
    try testing.expectEqual(b2, c_under.tail_block_bytes);

    // `first_extra_block_fixed_bytes` boundary (`1798720454088-0`): adding 1 page of fixed cost
    // pushes exactly one tail place (and one full block) out of the fit while keeping the invariant.
    const budget_exact_b3 = open_bytes + full_b + b3;
    const c_no_fixed = planQuickbatchMemoryContract(spec, open_bytes, page, budget_exact_b3, budget_exact_b3, 0, 100, p, 0);
    try testing.expectEqual(@as(u32, 1), c_no_fixed.num_full_blocks);
    try testing.expectEqual(@as(u32, 3), c_no_fixed.tail_places);
    const c_fixed_pushes_tail = planQuickbatchMemoryContract(spec, open_bytes, page, budget_exact_b3, budget_exact_b3, 0, 100, p, page);
    try testing.expectEqual(@as(u32, 1), c_fixed_pushes_tail.num_full_blocks);
    try testing.expect(c_fixed_pushes_tail.tail_places < 3);
    try testing.expect(open_bytes + c_fixed_pushes_tail.totalExtraBlockBytes() <= budget_exact_b3);

    const budget_exact_2full = open_bytes + 2 * full_b;
    const c_2full = planQuickbatchMemoryContract(spec, open_bytes, page, budget_exact_2full, budget_exact_2full, 0, 100, p, 0);
    try testing.expectEqual(@as(u32, 2), c_2full.num_full_blocks);
    try testing.expectEqual(@as(u32, 0), c_2full.tail_places);
    const c_fixed_pushes_block = planQuickbatchMemoryContract(spec, open_bytes, page, budget_exact_2full, budget_exact_2full, 0, 100, p, page);
    try testing.expectEqual(@as(u32, 1), c_fixed_pushes_block.num_full_blocks);
    try testing.expect(open_bytes + c_fixed_pushes_block.totalExtraBlockBytes() <= budget_exact_2full);
    try testing.expect(open_bytes + c_under.totalExtraBlockBytes() <= budget_under);

    // Exact `block_bytes(3)` -> tail_places MUST be 3, and invariant holds.
    const budget_exact = open_bytes + full_b + b3;
    const c_exact = planQuickbatchMemoryContract(spec, open_bytes, page, budget_exact, budget_exact, 0, 100, p, 0);
    try testing.expectEqual(@as(u32, 1), c_exact.num_full_blocks);
    try testing.expectEqual(@as(u32, 3), c_exact.tail_places);
    try testing.expectEqual(b3, c_exact.tail_block_bytes);
    try testing.expect(open_bytes + c_exact.totalExtraBlockBytes() <= budget_exact);
}

test "pool_blocks: middle-block trim (block 1 of 3) and admit P+1 never lands in freed block" {
    const testing = std.testing;
    const page: u64 = 16384;
    const spec = sampleHint8Spec(16_384);
    const open_bytes: u64 = 36 * 1024 * 1024 * 1024;
    const p: u32 = 4;
    const full_b = computeBlockBufferSizes(spec, p, page).total_bytes;
    // Budget for Block 0 (1) + 3 extra blocks of P=4 (12) = 13 places.
    const budget = open_bytes + 3 * full_b;
    const contract = planQuickbatchMemoryContract(spec, open_bytes, page, budget, budget, 0, 13, p, 0);
    try testing.expectEqual(@as(u32, 3), contract.extra_block_count);

    var reg = try PoolRegistry.init(testing.allocator, contract);
    defer reg.deinit();

    // Publish all 3 extra blocks (extra indices 0, 1, 2 -> block_idx 1, 2, 3).
    try testing.expectEqual(@as(u32, 5), reg.publishReadyBlock(0, full_b));
    try testing.expectEqual(@as(u32, 9), reg.publishReadyBlock(1, full_b));
    try testing.expectEqual(@as(u32, 13), reg.publishReadyBlock(2, full_b));

    // Trim middle extra block (extra_idx 1 = block_idx 2 -> places 5..8).
    const freed = reg.trimExtraBlock(1);
    try testing.expectEqual(full_b, freed);
    try testing.expectEqual(@as(u32, 9), reg.ready_places);
    try testing.expectEqual(2 * full_b, reg.live_extra_bytes);
    try testing.expectEqual(3 * full_b, reg.peak_extra_bytes);

    // Admit P + 1 = 5 requests (and up to all 9 ready places): NONE may land in trimmed block_idx 2!
    var admitted: [9]u32 = undefined;
    for (0..9) |i| {
        const h = reg.pickFreeReadyPlace(null) orelse return error.TestUnexpectedResult;
        try testing.expect(reg.acquirePlace(h));
        const c = reg.coordForHandle(h).?;
        try testing.expect(c.block_idx != 2);
        admitted[i] = h;
    }
    try testing.expect(reg.pickFreeReadyPlace(null) == null);
    for (admitted) |h| reg.releasePlace(h);
}

test "pool_blocks (M1): idle step after trim builds nothing; active request builds ahead" {
    const testing = std.testing;
    const page: u64 = 16384;
    const spec = sampleHint8Spec(16_384);
    const open_bytes: u64 = 36 * 1024 * 1024 * 1024;
    const p: u32 = 4;
    const full_b = computeBlockBufferSizes(spec, p, page).total_bytes;
    const contract = planQuickbatchMemoryContract(spec, open_bytes, page, open_bytes + 2 * full_b, open_bytes + 2 * full_b, 0, 9, p, 0);

    var reg = try PoolRegistry.init(testing.allocator, contract);
    defer reg.deinit();

    // Idle right after open (0 active, 0 pending): MUST build nothing.
    try testing.expectEqual(@as(?u32, null), reg.nextBlockToAllocate(0));

    // Publish block 1, use a place, release it, trim block 1 -> back to Block 0 only (free=1, active=0).
    _ = reg.publishReadyBlock(0, full_b);
    try testing.expect(reg.acquirePlace(1));
    reg.releasePlace(1);
    try testing.expectEqual(full_b, reg.trimExtraBlock(0));
    try testing.expectEqual(@as(u32, 1), reg.ready_places);
    try testing.expectEqual(@as(u32, 0), reg.activePlaces());

    // Idle step after trim (0 active, 0 pending): MUST NOT rebuild block 1!
    try testing.expectEqual(@as(?u32, null), reg.nextBlockToAllocate(0));

    // Running 1 request on Block 0 (active=1, free=0) OR pending > 0 builds ahead.
    try testing.expect(reg.acquirePlace(0));
    try testing.expectEqual(@as(?u32, 0), reg.nextBlockToAllocate(0));
    reg.releasePlace(0);
    try testing.expectEqual(@as(?u32, 0), reg.nextBlockToAllocate(1));
}

test "pool_blocks (M4): FailingAllocator sweep over partial block place+df2 build has zero double-free or leak" {
    const testing = std.testing;
    const spec = sampleHint8Spec(256);
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var fa = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_index });
        const res = PoolBlock.allocAllPlaceHostArrays(fa.allocator(), spec, 3, true, 40);
        if (res) |*arrays_const| {
            var arrays = arrays_const.*;
            arrays.deinit(fa.allocator());
            try testing.expect(fail_index > 20);
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }
}

test "pool_blocks (M5 + M6): OS refusal on Block 1 retries after cooldown or request end, never per step, and atomic building stats track in-flight block" {
    const testing = std.testing;
    const page: u64 = 16384;
    const spec = sampleHint8Spec(16_384);
    const open_bytes: u64 = 36 * 1024 * 1024 * 1024;
    const p: u32 = 4;
    const full_b = computeBlockBufferSizes(spec, p, page).total_bytes;
    const contract = planQuickbatchMemoryContract(spec, open_bytes, page, open_bytes + 2 * full_b, open_bytes + 2 * full_b, 0, 9, p, 0);

    var reg = try PoolRegistry.init(testing.allocator, contract);
    defer reg.deinit();
    reg.os_refusal_retry_after_ns = 30 * std.time.ns_per_s;

    const t0: i128 = 1_000_000_000;
    // Mark Block 1 as building -> atomic building stats show it immediately.
    reg.setBuilding(0, full_b);
    try testing.expectEqual(@as(u32, 1), reg.buildingBlockIdx());
    try testing.expectEqual(full_b, reg.buildingBytes());

    // First extra block itself refused (nothing to trim!): clears building, latches refusal.
    reg.recordOsRefusalAt(t0);
    try testing.expectEqual(@as(u32, 0), reg.buildingBlockIdx());
    try testing.expectEqual(@as(u64, 0), reg.buildingBytes());
    try testing.expectEqual(@as(u64, 1), reg.osAllocRefusals());
    try testing.expectEqual(@as(u64, 0), reg.osRefusalRetries());

    // Per-step calls within cooldown MUST return null (never retry every step!).
    try testing.expectEqual(@as(?u32, null), reg.nextBlockToAllocateAt(5, t0 + 1 * std.time.ns_per_s));
    try testing.expectEqual(@as(?u32, null), reg.nextBlockToAllocateAt(5, t0 + 29 * std.time.ns_per_s));
    try testing.expectEqual(@as(u64, 0), reg.osRefusalRetries());

    // Cooldown elapsed -> retries once and increments retry counter.
    try testing.expectEqual(@as(?u32, 0), reg.nextBlockToAllocateAt(1, t0 + 30 * std.time.ns_per_s));
    try testing.expectEqual(@as(u64, 1), reg.osRefusalRetries());

    // Second refusal -> request completion arms one retry without waiting for cooldown.
    reg.recordOsRefusalAt(t0 + 31 * std.time.ns_per_s);
    try testing.expectEqual(@as(u64, 2), reg.osAllocRefusals());
    try testing.expectEqual(@as(?u32, null), reg.nextBlockToAllocateAt(1, t0 + 32 * std.time.ns_per_s));
    reg.onRequestEnded();
    try testing.expectEqual(@as(?u32, 0), reg.nextBlockToAllocateAt(1, t0 + 32 * std.time.ns_per_s));
    try testing.expectEqual(@as(u64, 2), reg.osRefusalRetries());

    // Trim & budget change still clear the latch as well.
    reg.setBuilding(0, full_b);
    _ = reg.publishReadyBlock(0, full_b);
    try testing.expectEqual(@as(u32, 0), reg.buildingBlockIdx());
    try testing.expectEqual(@as(u64, 0), reg.buildingBytes());
    reg.recordOsRefusalAt(t0 + 40 * std.time.ns_per_s);
    try testing.expectEqual(full_b, reg.trimExtraBlock(0));
    try testing.expectEqual(@as(?u32, 0), reg.nextBlockToAllocateAt(1, t0 + 41 * std.time.ns_per_s));
    reg.recordOsRefusalAt(t0 + 42 * std.time.ns_per_s);
    reg.onBudgetChanged();
    try testing.expectEqual(@as(?u32, 0), reg.nextBlockToAllocateAt(1, t0 + 43 * std.time.ns_per_s));
}
