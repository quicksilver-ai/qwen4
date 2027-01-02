// SPDX-License-Identifier: Apache-2.0
//! Where the PLE table goes (memory or disk) and which prefill chunk a load takes. The two are one decision, because
//! the table can take the memory that a larger chunk needs (#399). Every backend gives its own numbers and does what
//! `choose` says. No backend code, no file access and no error in here.

const std = @import("std");
const quickplan = @import("quicksilver").quickplan;
const route = @import("../route.zig");
const ple_storage = @import("ple_storage.zig");

/// The table goes to disk for a larger chunk only if the chunk would be below this with the table in memory. In
/// practice that is a chunk of 512. An estimate from the README (table on disk: prompts 19 % slower, answers 6 % slower)
/// and from prompts at chunk 512 taking 2.5 times as long as at 18432: at 512 the disk wins for a long prompt with a
/// short answer. Larger chunks were not compared, so there the table stays in memory.
pub const SMALLEST_GOOD_CHUNK: u32 = 2048;

/// Separate host memory must keep this much free, because its limit is all the memory of the machine, with the system
/// in it. A first value, not measured.
pub const HOST_RESERVE_BYTES: u64 = 4 << 30;

pub const MemoryLimit = struct {
    /// 0 if no limit is known.
    bytes: u64,
    source: enum { memory_budget, device, host },

    /// The server's budget, or else the limit of the device.
    pub fn of(memory_budget_bytes: u64, device_limit_bytes: u64) MemoryLimit {
        if (memory_budget_bytes > 0) return .{ .bytes = memory_budget_bytes, .source = .memory_budget };
        return .{ .bytes = device_limit_bytes, .source = .device };
    }

    pub fn format(self: MemoryLimit, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("{s} of {d:.2} GiB", .{ switch (self.source) {
            .memory_budget => "memory budget",
            .device => "device memory limit",
            .host => "host memory",
        }, gib(self.bytes) });
        if (self.source == .host) try w.print(" ({d:.0} GiB of it stay free)", .{gib(HOST_RESERVE_BYTES)});
    }
};

/// What a load needs. With memory that the GPU and the host share, everything is in `gpu`, and `host` is 0.
pub const Need = struct { gpu: u64, host: u64 = 0 };

/// One prefill chunk that this backend can run with this pack.
pub const ChunkCost = struct {
    chunk: u32,
    /// The whole load with the table in memory.
    in_memory: Need,
    /// The whole load with the table on disk, with its row cache and its read-ahead buffer.
    on_disk: Need,

    fn need(self: ChunkCost, mode: ple_storage.PleMode) Need {
        return if (mode == .resident) self.in_memory else self.on_disk;
    }
};

pub const Request = struct {
    ple_mode: ple_storage.PleModeOption = .auto,
    /// 0 if the pack has no table.
    table_bytes: u64,
    /// Smallest first, never empty, none above the context. Only the user's chunk if the user set one.
    chunks: []const ChunkCost,
    gpu_limit: MemoryLimit,
    /// Only for host memory that the GPU does not share.
    host_limit: ?MemoryLimit = null,
};

pub const Choice = struct {
    mode: ple_storage.PleMode,
    chunk: u32,
    table_bytes: u64,
    why: union(enum) {
        no_table,
        /// `ple_mode` is set.
        option,
        no_limit,
        fits: struct { need: u64, limit: MemoryLimit },
        too_large: struct { need: u64, chunk: u32, limit: MemoryLimit },
        /// The best chunk with the table in memory.
        small_chunk: struct { chunk: u32, limit: MemoryLimit },
    },

    /// The sentence for the start line. It gives only advice that works.
    pub fn format(self: Choice, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("ple_mode={s}{s}, prefill_chunk={d}: ", .{
            self.mode.name(),
            if (self.mode == .cached) " (reading PLE table from disk, slower)" else "",
            self.chunk,
        });
        const table = gib(self.table_bytes);
        switch (self.why) {
            .no_table => try w.writeAll("the pack has no PLE table"),
            .option => try w.print("ple_mode is set, the PLE table has {d:.2} GiB", .{table}),
            .no_limit => try w.print("the PLE table ({d:.2} GiB) is in memory, because no memory limit is known", .{table}),
            .fits => |f| try w.print("with the PLE table ({d:.2} GiB) in memory the load needs {d:.2} GiB, within the {f}", .{ table, gib(f.need), f.limit }),
            .too_large => |t| try w.print("with the PLE table ({d:.2} GiB) in memory the load needs {d:.2} GiB even at chunk {d}, too much for the {f}", .{ table, gib(t.need), t.chunk, t.limit }),
            .small_chunk => |s| try w.print(
                "with the PLE table ({d:.2} GiB) in memory the {f} has room only for chunk {d}, which reads long prompts slowly; for short prompts or long answers set ple_mode=resident",
                .{ table, s.limit, s.chunk },
            ),
        }
    }
};

pub const ContextChoice = struct {
    context: u32 = 0,
    auto: bool = false,
    why: union(enum) {
        explicit,
        no_limit,
        model_cap: u32,
        auto_cap: struct { cap: u32, need: u64, limit: MemoryLimit, slots: u32 },
        memory_fit: struct { need: u64, limit: MemoryLimit, slots: u32 },
        step_down: struct { need: u64, limit: MemoryLimit },
    } = .explicit,

    pub fn format(self: ContextChoice, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("context={d}: ", .{self.context});
        switch (self.why) {
            .explicit => try w.writeAll("set explicitly"),
            .no_limit => try w.writeAll("auto default (no memory limit is known)"),
            .model_cap => |m| try w.print("auto capped by model max_position_embeddings={d}", .{m}),
            .auto_cap => |a| try w.print("auto cap {d} fits ({d:.2} GiB for {d} slot(s) within {f}; pass --context up to 1048576 for longer)", .{ a.cap, gib(a.need), a.slots, a.limit }),
            .memory_fit => |m| try w.print("auto largest that fits {f} ({d:.2} GiB for {d} slot(s), keeping ple_mode and prefill_chunk)", .{ m.limit, gib(m.need), m.slots }),
            .step_down => |s| try w.print("auto stepped down to fit {f} ({d:.2} GiB)", .{ s.limit, gib(s.need) }),
        }
    }
};

/// Pinned companion Hugging Face repositories and commits referenced by startup/refusal hints and README.md.
pub const PINNED_NGRAM_HINT4_REPO = "OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4";
pub const PINNED_NGRAM_HINT4_REV = "3693e23751847fdcdd75baa83be232c9b1d72fce";
pub const PINNED_DFLASH2_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2";
pub const PINNED_DFLASH2_REV = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8";

pub const RecommendedPack = struct {
    name: []const u8,
    /// Weight bytes compared against `current_weight_bytes` for that backend's ladder (excluding the
    /// shared NGRAM-HINT4 table and DFlash2 drafter): safetensors weight bytes on Metal
    /// (`RECOMMENDED_PACKS`), and GPU weight arena bytes `gpu_weight_bytes` on RDNA
    /// (`RDNA_RECOMMENDED_PACKS`, excluding host-resident `embed_tokens` and unloaded vision weights).
    weight_bytes: u64,
};

/// Automatic offer order from largest to smallest on Metal (same order as #482).
pub const RECOMMENDED_PACKS = [_]RecommendedPack{
    .{ .name = "Qwen4-35B-A3B-HINT8-E4-P4", .weight_bytes = 23_807_473_527 },
    .{ .name = "Qwen4-35B-A3B-HINT6-E4-P4", .weight_bytes = 23_378_693_535 },
    .{ .name = "Qwen4-35B-A3B-HINT5-E3-P4", .weight_bytes = 19_066_096_100 },
    .{ .name = "Qwen4-35B-A3B-HINT4-E2-P4", .weight_bytes = 15_256_856_230 },
};

/// AMD RDNA HINT pack ladder from largest fitting 32 GiB R9700 (`HINT8-E5-P4`) to smallest (`HINT4-E2-P4`),
/// holding exact `rdna_hint_weights.planWeights().gpu_weight_bytes` so `formatSmallerPackHint` compares
/// like-for-like against `w_plan.gpu_weight_bytes`.
pub const RDNA_RECOMMENDED_PACKS = [_]RecommendedPack{
    .{ .name = "Qwen4-35B-A3B-HINT8-E5-P4", .weight_bytes = 25_912_749_056 },
    .{ .name = "Qwen4-35B-A3B-HINT8-E4-P4", .weight_bytes = 21_886_217_216 },
    .{ .name = "Qwen4-35B-A3B-HINT6-E4-P4", .weight_bytes = 21_457_316_864 },
    .{ .name = "Qwen4-35B-A3B-HINT5-E3-P4", .weight_bytes = 17_144_851_456 },
    .{ .name = "Qwen4-35B-A3B-HINT4-E2-P4", .weight_bytes = 13_335_702_528 },
};

/// Returns the first pack in `packs` that is strictly smaller than the failed load's
/// pack weights and estimated to fit within `budget_bytes`, or `null` if none fits.
pub fn suggestSmallerPack(
    packs: []const RecommendedPack,
    current_weight_bytes: u64,
    non_weight_bytes: u64,
    ple_table_in_weights: bool,
    ple_table_bytes: u64,
    ple_mode_locked_resident: bool,
    budget_bytes: u64,
) ?RecommendedPack {
    if (budget_bytes == 0) return null;
    const current_pack_bytes = if (ple_table_in_weights)
        current_weight_bytes -| ple_table_bytes
    else
        current_weight_bytes;
    // When switching from a pack with an embedded PLE table (e.g. oQ4e) to a P4 pack, add the
    // external PLE table cost (full table if ple_mode is locked resident, else cached row-cache + read-ahead).
    const cached_ple_overhead: u64 = 1_300_000_000;
    const effective_overhead: u64 = if (ple_table_in_weights)
        non_weight_bytes +| (if (ple_mode_locked_resident) ple_table_bytes else cached_ple_overhead)
    else
        non_weight_bytes;
    const same_pack_margin: u64 = 256 << 20;
    for (packs) |cand| {
        if (!ple_table_in_weights and current_pack_bytes > 0 and cand.weight_bytes +| same_pack_margin >= current_pack_bytes) continue;
        if (cand.weight_bytes +| effective_overhead <= budget_bytes) return cand;
    }
    return null;
}

/// Never refuses. If nothing fits, the choice is the smallest load, and the budget check of the backend refuses it.
pub fn choose(r: Request) Choice {
    std.debug.assert(r.chunks.len > 0);
    const made = struct {
        fn choice(req: Request, mode: ple_storage.PleMode, why: @FieldType(Choice, "why")) Choice {
            return .{ .mode = mode, .chunk = bestChunk(req, mode).cost.chunk, .table_bytes = req.table_bytes, .why = why };
        }
    }.choice;
    switch (r.ple_mode) {
        .resident => return made(r, .resident, .option),
        .cached => return made(r, .cached, .option),
        .auto => {},
    }
    if (r.table_bytes == 0) return made(r, .resident, .no_table);

    const smallest = r.chunks[0];
    if (tooSmall(r, smallest.in_memory)) |limit| return made(r, .cached, .{ .too_large = .{
        .need = if (limit.source == .host) smallest.in_memory.host else smallest.in_memory.gpu,
        .chunk = smallest.chunk,
        .limit = limit,
    } });

    const best = bestChunk(r, .resident);
    const in_memory = best.cost;
    if (in_memory.chunk < SMALLEST_GOOD_CHUNK and bestChunk(r, .cached).cost.chunk > in_memory.chunk)
        // Only a limit can stop the chunk earlier than on disk.
        return made(r, .cached, .{ .small_chunk = .{ .chunk = in_memory.chunk, .limit = best.stopped_by.? } });
    if (r.gpu_limit.bytes == 0) return made(r, .resident, .no_limit);
    return made(r, .resident, .{ .fits = .{ .need = in_memory.in_memory.gpu, .limit = r.gpu_limit } });
}

/// The largest chunk that leaves `route.PREFILL_CHUNK_RESERVE_BYTES` of the limit free, or else the smallest one.
/// `stopped_by` is the limit that the next chunk is too large for.
fn bestChunk(r: Request, mode: ple_storage.PleMode) struct { cost: ChunkCost, stopped_by: ?MemoryLimit } {
    var best = r.chunks[0];
    for (r.chunks[1..]) |c| {
        std.debug.assert(c.chunk > best.chunk);
        if (r.gpu_limit.bytes == 0 and c.chunk > route.PREFILL_CHUNK_WITHOUT_LIMIT) break;
        const need = c.need(mode);
        if (tooSmall(r, .{ .gpu = need.gpu +| route.PREFILL_CHUNK_RESERVE_BYTES, .host = need.host })) |limit|
            return .{ .cost = best, .stopped_by = limit };
        best = c;
    }
    return .{ .cost = best, .stopped_by = null };
}

/// The limit that is too small for `need`, or null if it fits. A limit of 0 is not known, and everything fits.
fn tooSmall(r: Request, need: Need) ?MemoryLimit {
    if (!quickplan.fits(need.gpu, quickplan.budgetFromOpen(r.gpu_limit.bytes))) return r.gpu_limit;
    const limit = r.host_limit orelse return null;
    return if (quickplan.fits(need.host +| HOST_RESERVE_BYTES, quickplan.budgetFromOpen(limit.bytes))) null else limit;
}

fn gib(n: u64) f64 {
    return @as(f64, @floatFromInt(n)) / (1 << 30);
}

/// The cases that every backend must decide in the same way. The sizes are estimates of load plans, in GiB.
pub const CASES = blk: {
    const hint4_e2 = shared(27.55, 16.48);
    const hint5_e3 = shared(31.10, 20.03);
    const hint8_e5 = shared(39.27, 28.20);
    const hint8_e6 = shared(43.02, 31.95);
    const table = bytes(11.07);
    break :blk [_]struct { name: []const u8, request: Request, mode: ple_storage.PleMode, chunk: u32, says: []const u8 }{
        // Memory that the GPU and the host share.
        .{ .name = "32 GB, HINT4-E2-P4", .request = .{ .table_bytes = table, .chunks = &hint4_e2, .gpu_limit = device(28) }, .mode = .cached, .chunk = 18432, .says = "room only for chunk 512, which reads long prompts slowly; for short prompts or long answers set ple_mode=resident" },
        .{ .name = "36 GB, HINT5-E3-P4", .request = .{ .table_bytes = table, .chunks = &hint5_e3, .gpu_limit = device(31.5) }, .mode = .cached, .chunk = 18432, .says = "device memory limit of 31.50 GiB has room only for chunk 512" },
        .{ .name = "48 GB, HINT8-E5-P4: 8192 in memory is enough", .request = .{ .table_bytes = table, .chunks = &hint8_e5, .gpu_limit = device(42) }, .mode = .resident, .chunk = 8192, .says = "within the device memory limit of 42.00 GiB" },
        .{ .name = "2048 in memory is enough", .request = .{ .table_bytes = table, .chunks = &shared(26.7, 15.63), .gpu_limit = device(28) }, .mode = .resident, .chunk = 2048, .says = "within" },
        .{ .name = "4096 in memory is enough", .request = .{ .table_bytes = table, .chunks = &shared(26.5, 15.43), .gpu_limit = device(28) }, .mode = .resident, .chunk = 4096, .says = "within" },
        .{ .name = "48 GB, HINT8-E6-P4", .request = .{ .table_bytes = table, .chunks = &hint8_e6, .gpu_limit = device(42) }, .mode = .cached, .chunk = 18432, .says = "needs 43.02 GiB even at chunk 512, too much for the device memory limit of 42.00 GiB" },
        .{ .name = "64 GB, HINT8-E6-P4", .request = .{ .table_bytes = table, .chunks = &hint8_e6, .gpu_limit = device(56) }, .mode = .resident, .chunk = 18432, .says = "within" },
        .{ .name = "128 GB, HINT8-E6-P4", .request = .{ .table_bytes = table, .chunks = &hint8_e6, .gpu_limit = device(112) }, .mode = .resident, .chunk = 18432, .says = "within" },
        .{ .name = "a budget counts like a device limit", .request = .{ .table_bytes = table, .chunks = &hint4_e2, .gpu_limit = .of(bytes(28), bytes(112)) }, .mode = .cached, .chunk = 18432, .says = "memory budget of 28.00 GiB" },
        .{ .name = "nothing fits: the smallest load", .request = .{ .table_bytes = table, .chunks = &hint4_e2, .gpu_limit = device(10) }, .mode = .cached, .chunk = 512, .says = "too much" },
        .{ .name = "no known limit", .request = .{ .table_bytes = table, .chunks = &hint4_e2, .gpu_limit = device(0) }, .mode = .resident, .chunk = 2048, .says = "no memory limit is known" },
        .{ .name = "no table", .request = .{ .table_bytes = 0, .chunks = &shared(16.48, 16.48), .gpu_limit = device(28) }, .mode = .resident, .chunk = 18432, .says = "no PLE table" },
        .{ .name = "128 GiB, a load for an NVIDIA GPU that shares the memory", .request = .{ .table_bytes = table, .chunks = &.{
            .{ .chunk = 512, .in_memory = .{ .gpu = bytes(37.6) }, .on_disk = .{ .gpu = bytes(27.1) } },
            .{ .chunk = 20480, .in_memory = .{ .gpu = bytes(39.1) }, .on_disk = .{ .gpu = bytes(28.6) } },
        }, .gpu_limit = device(128) }, .mode = .resident, .chunk = 20480, .says = "within" },
        // One chunk: only the size decides.
        .{ .name = "one chunk that fits", .request = .{ .table_bytes = table, .chunks = hint4_e2[0..1], .gpu_limit = device(28) }, .mode = .resident, .chunk = 512, .says = "within" },
        .{ .name = "one chunk that does not fit", .request = .{ .table_bytes = table, .chunks = hint4_e2[3..4], .gpu_limit = device(28) }, .mode = .cached, .chunk = 8192, .says = "even at chunk 8192" },
        // The user's option wins.
        .{ .name = "ple_mode=resident", .request = .{ .ple_mode = .resident, .table_bytes = table, .chunks = &hint4_e2, .gpu_limit = device(28) }, .mode = .resident, .chunk = 512, .says = "ple_mode is set" },
        .{ .name = "ple_mode=cached", .request = .{ .ple_mode = .cached, .table_bytes = table, .chunks = &hint4_e2, .gpu_limit = device(112) }, .mode = .cached, .chunk = 18432, .says = "ple_mode is set" },
        // GPU memory of its own. The table and the staging buffer of a chunk are in host memory.
        .{ .name = "32 GiB GPU, 64 GiB host", .request = .{ .table_bytes = table, .chunks = &separate(25.8, 12.5), .gpu_limit = device(32), .host_limit = host(64) }, .mode = .resident, .chunk = 20480, .says = "within" },
        .{ .name = "32 GiB GPU, 64 GiB host, HINT8-E4-P4", .request = .{ .table_bytes = table, .chunks = &.{
            .{ .chunk = 12288, .in_memory = .{ .gpu = bytes(21.6), .host = bytes(12.4) }, .on_disk = .{ .gpu = bytes(21.6), .host = bytes(1.3) } },
        }, .gpu_limit = device(32), .host_limit = host(64) }, .mode = .resident, .chunk = 12288, .says = "within" },
        .{ .name = "32 GiB GPU, 16 GiB host", .request = .{ .table_bytes = table, .chunks = &separate(25.8, 12.5), .gpu_limit = device(32), .host_limit = host(16) }, .mode = .cached, .chunk = 20480, .says = "too much for the host memory of 16.00 GiB (4 GiB of it stay free)" },
        .{ .name = "32 GiB GPU, 16 GiB host: the host has room only for chunk 512", .request = .{ .table_bytes = table, .chunks = &separate(25.8, 11.99), .gpu_limit = device(32), .host_limit = host(16) }, .mode = .cached, .chunk = 20480, .says = "the host memory of 16.00 GiB (4 GiB of it stay free) has room only for chunk 512" },
        .{ .name = "32 GiB GPU, 16 GiB host, a load that just fits", .request = .{ .table_bytes = table, .chunks = &separate(25.8, 11.8), .gpu_limit = device(32), .host_limit = host(16) }, .mode = .resident, .chunk = 20480, .says = "within" },
        .{ .name = "a small GPU limits the chunk in both modes", .request = .{ .table_bytes = table, .chunks = &separate(25.8, 12.5), .gpu_limit = device(26.85), .host_limit = host(64) }, .mode = .resident, .chunk = 512, .says = "within" },
    };
};

fn bytes(comptime size: f64) u64 {
    return @intFromFloat(size * (1 << 30));
}

fn device(comptime size: f64) MemoryLimit {
    return .of(0, bytes(size));
}

fn host(comptime size: f64) MemoryLimit {
    return .{ .bytes = bytes(size), .source = .host };
}

/// A load that needs `in_memory` or `on_disk` at chunk 512, and 1.79 GiB more at 18432.
fn shared(comptime in_memory: f64, comptime on_disk: f64) [route.PREFILL_CHUNKS.len]ChunkCost {
    var costs: [route.PREFILL_CHUNKS.len]ChunkCost = undefined;
    for (&costs, route.PREFILL_CHUNKS) |*c, chunk| {
        const more = 1.79 * @as(f64, @floatFromInt(chunk - 512)) / (18432 - 512);
        c.* = .{ .chunk = chunk, .in_memory = .{ .gpu = bytes(in_memory + more) }, .on_disk = .{ .gpu = bytes(on_disk + more) } };
    }
    return costs;
}

/// A load that needs `gpu` at chunk 512 and 1.5 GiB more at 20480. On the host it needs `with_table` or 1.3 GiB.
fn separate(comptime gpu: f64, comptime with_table: f64) [6]ChunkCost {
    var costs: [6]ChunkCost = undefined;
    for (&costs, [_]u32{ 512, 2048, 4096, 8192, 16384, 20480 }) |*c, chunk| {
        const need = bytes(gpu + 1.5 * @as(f64, @floatFromInt(chunk - 512)) / (20480 - 512));
        const staging = @as(u64, chunk) * 2048 * 4;
        c.* = .{
            .chunk = chunk,
            .in_memory = .{ .gpu = need, .host = bytes(with_table) + staging },
            .on_disk = .{ .gpu = need, .host = bytes(1.3) + staging },
        };
    }
    return costs;
}

test "load_policy: the cases that all backends share" {
    var buf: [512]u8 = undefined;
    for (CASES) |c| {
        errdefer std.debug.print("case: {s}\n", .{c.name});
        const got = choose(c.request);
        const text = try std.fmt.bufPrint(&buf, "{f}", .{got});
        errdefer std.debug.print("{s}\n", .{text});
        try std.testing.expectEqual(c.mode, got.mode);
        try std.testing.expectEqual(c.chunk, got.chunk);
        try std.testing.expect(std.mem.indexOf(u8, text, c.says) != null);
        // No advice to set a mode that the budget check would refuse.
        if (got.why == .too_large) try std.testing.expect(std.mem.indexOf(u8, text, "ple_mode=resident") == null);
    }
}

test "load_policy: each limit holds to the byte" {
    const reserve = route.PREFILL_CHUNK_RESERVE_BYTES;
    const chunks = [_]ChunkCost{
        .{ .chunk = 512, .in_memory = .{ .gpu = 100 * reserve, .host = 9 * reserve }, .on_disk = .{ .gpu = 50 * reserve } },
        .{ .chunk = 2048, .in_memory = .{ .gpu = 101 * reserve, .host = 9 * reserve }, .on_disk = .{ .gpu = 51 * reserve } },
    };
    for ([_]struct { gpu: u64, host: ?u64 = null, mode: ple_storage.PleMode, chunk: u32 }{
        .{ .gpu = 102 * reserve, .mode = .resident, .chunk = 2048 },
        .{ .gpu = 102 * reserve - 1, .mode = .cached, .chunk = 2048 },
        .{ .gpu = 100 * reserve - 1, .mode = .cached, .chunk = 2048 },
        .{ .gpu = 52 * reserve - 1, .mode = .cached, .chunk = 512 },
        .{ .gpu = 102 * reserve, .host = 9 * reserve + HOST_RESERVE_BYTES, .mode = .resident, .chunk = 2048 },
        .{ .gpu = 102 * reserve, .host = 9 * reserve + HOST_RESERVE_BYTES - 1, .mode = .cached, .chunk = 2048 },
    }) |c| {
        const got = choose(.{
            .table_bytes = 1,
            .chunks = &chunks,
            .gpu_limit = .of(c.gpu, 0),
            .host_limit = if (c.host) |h| .{ .bytes = h, .source = .host } else null,
        });
        try std.testing.expectEqual(c.mode, got.mode);
        try std.testing.expectEqual(c.chunk, got.chunk);
    }
}

test "load_policy: suggestSmallerPack follows #482 order and picks the first smaller pack that fits" {
    const testing = std.testing;
    const overhead_cached: u64 = 4_800_000_000; // drafter + state + scratch + cached PLE
    const e6_weights: u64 = 31_860_426_204;
    const e4_weights: u64 = 23_807_473_527;
    const oq4e_weights: u64 = 35_221_032_981;
    const ngram_bytes: u64 = 12_160_333_974;

    // 32 GB Mac (28 GiB ceiling): E6 fails -> suggests HINT8-E4-P4 (Metal ladder unchanged).
    const s32 = suggestSmallerPack(&RECOMMENDED_PACKS, e6_weights, overhead_cached, false, ngram_bytes, false, bytes(28)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("Qwen4-35B-A3B-HINT8-E4-P4", s32.name);

    // 32 GiB discrete R9700 (28,546 MiB VRAM ceiling; PLE in host RAM): E6 fails -> suggests HINT8-E5-P4.
    const r9700_budget: u64 = @as(u64, 28_546) << 20;
    const r9700_non_weight: u64 = 1_293_160_448 + 511_234_048; // slot_state (ctx=32768) + scratch (chunk=2048)
    const sr9700 = suggestSmallerPack(&RDNA_RECOMMENDED_PACKS, 29_939_280_896, r9700_non_weight, false, ngram_bytes, false, r9700_budget) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("Qwen4-35B-A3B-HINT8-E5-P4", sr9700.name);

    // 24 GiB budget: E6 fails -> E4/H6-E4 too large, suggests HINT5-E3-P4.
    const s24 = suggestSmallerPack(&RECOMMENDED_PACKS, e6_weights, overhead_cached, false, ngram_bytes, false, bytes(24)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("Qwen4-35B-A3B-HINT5-E3-P4", s24.name);

    // 20 GiB budget: E4 fails -> suggests HINT4-E2-P4 (never re-suggests E4).
    const s20 = suggestSmallerPack(&RECOMMENDED_PACKS, e4_weights, overhead_cached, false, ngram_bytes, false, bytes(20)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("Qwen4-35B-A3B-HINT4-E2-P4", s20.name);

    // oQ4e (embedded PLE table) failing on 32 GB Mac (28 GiB ceiling) -> suggests HINT8-E4-P4.
    const soq = suggestSmallerPack(&RECOMMENDED_PACKS, oq4e_weights, 3_400_000_000, true, ngram_bytes, false, bytes(28)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("Qwen4-35B-A3B-HINT8-E4-P4", soq.name);

    // 16 GB Mac (12 GiB ceiling): none fits.
    try testing.expectEqual(@as(?RecommendedPack, null), suggestSmallerPack(&RECOMMENDED_PACKS, e6_weights, overhead_cached, false, ngram_bytes, false, bytes(12)));

    // Cached Choice.format explicitly says table is read from disk (slower).
    var buf: [512]u8 = undefined;
    const cached_choice = choose(CASES[0].request);
    const text = try std.fmt.bufPrint(&buf, "{f}", .{cached_choice});
    try testing.expect(std.mem.indexOf(u8, text, "reading PLE table from disk, slower") != null);
}

test "load_policy: RDNA_RECOMMENDED_PACKS uses GPU weight bytes for tight budget hints" {
    const testing = std.testing;
    const e4_gpu_weights: u64 = 21_886_217_216;
    const ngram_bytes: u64 = 12_160_274_432;

    // E4 refused at 23.5 GiB with ~3.17 GiB non-weight overhead: E4 needs 23.55 GiB (> 23.5 GiB),
    // while HINT6-E4-P4 needs 21.46 GB + 3.40 GB = 23.15 GiB (<= 23.5 GiB). Must suggest HINT6-E4-P4.
    const s235 = suggestSmallerPack(&RDNA_RECOMMENDED_PACKS, e4_gpu_weights, 3_400_000_000, false, ngram_bytes, false, bytes(23.5)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("Qwen4-35B-A3B-HINT6-E4-P4", s235.name);

    // Budget where HINT4-E2-P4 fits by real GPU weight bytes (13.34 GB + 1.90 GB = 14.19 GiB <= 14.5 GiB)
    // but would exceed budget under safetensors file size (15.26 GB + 1.90 GB = 15.98 GiB > 14.5 GiB).
    const s145 = suggestSmallerPack(&RDNA_RECOMMENDED_PACKS, e4_gpu_weights, 1_900_000_000, false, ngram_bytes, false, bytes(14.5)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("Qwen4-35B-A3B-HINT4-E2-P4", s145.name);
}
