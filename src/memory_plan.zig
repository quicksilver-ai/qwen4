// SPDX-License-Identifier: Apache-2.0
//! The memory of an open model, as one list of parts (#176). Both executors declare their sizes here, before they allocate anything.
//! `load_bytes`, the budget check, `memory_stats` and the check after loading are all read from this plan. quickplan does the sums.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const config = @import("config.zig");
const Refusal = @import("shared/metal_weights.zig").Refusal;

pub const quickplan = qs.quickplan;
pub const Error = quickplan.Error;
pub const Stats = quickplan.Stats;

/// The longest context the engine sizes its caches and scratch for. Later code converts sizes that grow with it to `i32` unchecked.
pub const MAX_CONTEXT: u32 = 1 << 20;

/// Maximum context chosen automatically when `Open.context == 0` (explicit `--context` still
/// allows up to `MAX_CONTEXT` = 1M). Capped at 256K because `state_arena` and `scratch_arena`
/// are wired into the Metal residency set as whole buffers and `verifyReady`'s QSA history limit
/// (`MAX_NB_HIST` = 65,536 blocks = 262,144 tokens) keeps speculative decoding active through 256K.
pub const AUTO_MAX_CONTEXT: u32 = 262_144;

/// Power-of-two context ladder searched when `Open.context == 0`.
pub const AUTO_CONTEXT_LADDER = [_]u32{ 2048, 4096, 8192, 16384, 32768, 65536, 131072, AUTO_MAX_CONTEXT };

/// Upper bound for automatic context sizing (`Open.context == 0`) on `cfg`.
/// When `cfg.max_position_embeddings == 0`, stays at quickplan's default (32,768).
pub fn autoContextCap(cfg: config.Config) u32 {
    if (cfg.max_position_embeddings == 0) return quickplan.contextLength(0, 0);
    return @min(cfg.max_position_embeddings, AUTO_MAX_CONTEXT);
}

/// The context length of a model (#177): the requested one, or quickplan's default if `requested` is 0, but never more than the model
/// allows. `load_bytes`, `context_for` and `open` all use it, and so does the prefill chunk.
pub fn contextLength(cfg: config.Config, requested: u32) error{ContextTooLong}!u32 {
    const context = quickplan.contextLength(requested, cfg.max_position_embeddings);
    return if (context > MAX_CONTEXT) error.ContextTooLong else context;
}

pub const Part = enum(u8) {
    weights,
    /// A PLE table from a folder of its own. A table in the checkpoint is part of `weights`.
    ple_table,
    slot_state,
    scratch,
    /// The scratch arenas for plain decode, one for each step in flight.
    plain_scratch,
    /// The scratch arenas for sparse oQ4e lazy MTP pre-draft, one for each draft in flight.
    mtp_draft,
    drafter,
    /// The state of the last conversation, for the next turn.
    kept_turn,
    /// The rows of the PLE table that cached mode keeps in memory.
    ple_cache,
    /// The rows of the next chunk, which cached mode reads ahead.
    ple_read_ahead,
    /// Host buffers for the data that goes to and from the GPU.
    staging,

    fn kind(self: Part) quickplan.Kind {
        return switch (self) {
            .weights, .ple_table, .slot_state, .scratch, .plain_scratch, .mtp_draft, .drafter => .gpu,
            .kept_turn => .gpu_cache,
            .ple_cache, .ple_read_ahead => .host_budget,
            .staging => .host,
        };
    }

    fn id(self: Part) quickplan.PartId {
        return .{ .index = @backingInt(self) };
    }
};

pub const MemoryPlan = struct {
    plan: quickplan.MemoryPlan,

    /// `page` is the page size of the device. `shared_memory` says whether the GPU uses the memory of the host.
    pub fn init(page: u64, shared_memory: bool) Error!MemoryPlan {
        var plan = try quickplan.MemoryPlan.init(page, shared_memory);
        for (std.enums.values(Part)) |part| {
            const added = try plan.addPart(@tagName(part), part.kind());
            std.debug.assert(added.index == @backingInt(part));
        }
        return .{ .plan = plan };
    }

    /// Adds one arena or buffer to a part. With 0 bytes there is no allocation, so nothing is added.
    pub fn add(self: *MemoryPlan, part: Part, size: u64) Error!void {
        if (size > 0) try self.plan.add(part.id(), size);
    }

    /// The planned size of a part. An arena that is the only allocation of its part takes this size.
    pub fn bytes(self: *const MemoryPlan, part: Part) u64 {
        return self.plan.slice()[@backingInt(part)].bytes;
    }

    /// Page-rounded bytes reserved by one arena of `size` bytes under this plan's page size
    /// (matches `MemoryPlan.add`, so `createArena` and refusal messages report the planned size).
    pub fn arenaBytes(self: *const MemoryPlan, size: u64) u64 {
        return quickplan.arenaBytes(size, self.plan.page) orelse size;
    }

    pub fn loadBytes(self: *const MemoryPlan) u64 {
        return self.plan.loadBytes();
    }

    /// `memory_budget` is `Open.memory_budget`, where 0 means "no budget".
    pub fn fits(self: *const MemoryPlan, memory_budget: u64) bool {
        return quickplan.fits(self.loadBytes(), quickplan.budgetFromOpen(memory_budget));
    }

    pub fn stats(self: *const MemoryPlan, kept_turn_held: bool) Stats {
        return self.plan.stats(kept_turn_held);
    }

    pub fn count(self: *const MemoryPlan) Reserved {
        return .{ .reserved = self.plan.count() };
    }

    /// Null if the GPU memory that was reserved is the planned one. Otherwise the first part that differs, and open must refuse.
    pub fn verify(self: *const MemoryPlan, reserved: *const Reserved) ?quickplan.Mismatch {
        return self.plan.verify(&reserved.reserved);
    }

    /// Prints the parts that are not empty, for the refusal and the log.
    pub fn format(self: MemoryPlan, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var first = true;
        for (self.plan.slice()) |p| {
            if (p.bytes == 0) continue;
            try w.print("{s}{s}={d}", .{ if (first) "" else " ", p.name, p.bytes });
            first = false;
        }
    }
};

/// For tests: the arenas of this part cannot be allocated.
pub var fail_part_for_test: ?Part = null;

/// Creates one arena of `size` bytes for `part`. If there is no memory for it, the refusal names the part and the size, and
/// the error is `ArenaOutOfMemory`, which the user sees as `too_large`. Both executors create the arenas of a load with it.
pub fn createArena(ctx: *qs.Context, part: Part, size: u64, refusal_out: ?*Refusal) qs.Error!qs.Arena {
    const created: qs.Error!qs.Arena = if (builtin.is_test and fail_part_for_test == part)
        error.BufferAllocFailed
    else
        ctx.createArena(@intCast(size));
    return created catch |err| switch (err) {
        error.BufferAllocFailed, error.OutOfMemory, error.MemoryBudgetExceeded => {
            Refusal.setOpt(refusal_out, "not enough GPU memory for the model: its part {t} needs {d} bytes ({d:.2} GiB) in one piece, and the allocation failed ({s})", .{
                part, size, @as(f64, @floatFromInt(size)) / (1 << 30), @errorName(err),
            });
            return error.ArenaOutOfMemory;
        },
        else => err,
    };
}

/// The memory that an executor really reserved.
pub const Reserved = struct {
    reserved: quickplan.Reserved,

    pub fn add(self: *Reserved, part: Part, size: u64) Error!void {
        if (size > 0) try self.reserved.add(part.id(), size);
    }
};

test "memory plan: parts add up, trim frees only the kept turn, and host staging is not in the budget" {
    const testing = std.testing;
    const page: u64 = 16384;
    var plan = try MemoryPlan.init(page, true);
    try plan.add(.weights, page + 1);
    try plan.add(.slot_state, 1);
    try plan.add(.drafter, 0); // no drafter
    try plan.add(.kept_turn, page);
    try plan.add(.ple_cache, 100);
    try plan.add(.staging, 7);
    try testing.expectEqual(2 * page, plan.bytes(.weights));
    try testing.expectEqual(@as(u64, 0), plan.bytes(.drafter));
    try testing.expectEqual(4 * page + 100, plan.loadBytes());
    try testing.expect(plan.fits(0) and plan.fits(plan.loadBytes()) and !plan.fits(plan.loadBytes() - 1));

    const held = plan.stats(true);
    const trimmed = plan.stats(false);
    try testing.expectEqual(page, held.cache);
    try testing.expectEqual(held.peak, held.active + held.cache);
    try testing.expectEqual(@as(u64, 0), trimmed.cache);
    try testing.expectEqual(held.peak - page, trimmed.active + trimmed.cache);

    var got = plan.count();
    try got.add(.weights, 2 * page);
    try got.add(.slot_state, page);
    const m = plan.verify(&got) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("kept_turn", m.part);
    try got.add(.kept_turn, page);
    try testing.expect(plan.verify(&got) == null);

    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings("weights=32768 slot_state=16384 kept_turn=16384 ple_cache=100 staging=7", try std.fmt.bufPrint(&buf, "{f}", .{plan}));
}

test "memory plan: autoContextCap bounds automatic context=0 at 256K and model max" {
    const testing = std.testing;
    var cfg: config.Config = .{};
    cfg.max_position_embeddings = 0;
    try testing.expectEqual(@as(u32, 32768), autoContextCap(cfg));
    cfg.max_position_embeddings = 4096;
    try testing.expectEqual(@as(u32, 4096), autoContextCap(cfg));
    cfg.max_position_embeddings = 131072;
    try testing.expectEqual(@as(u32, 131072), autoContextCap(cfg));
    cfg.max_position_embeddings = 262144;
    try testing.expectEqual(@as(u32, 262144), autoContextCap(cfg));
    cfg.max_position_embeddings = 1048576;
    try testing.expectEqual(AUTO_MAX_CONTEXT, autoContextCap(cfg));
    cfg.max_position_embeddings = std.math.maxInt(u32);
    try testing.expectEqual(AUTO_MAX_CONTEXT, autoContextCap(cfg));
}
