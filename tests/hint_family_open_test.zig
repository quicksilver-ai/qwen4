// SPDX-License-Identifier: Apache-2.0
//! Which packs of the HINT family open, and which are refused by name (#349).
//!
//! `load_bytes` and `planOpen` give the same answer for every pair of trunk and expert format. A refusal names the
//! format or the tensor that no kernel serves. The packs have real names, types and shapes, but no weights.
//! `open` gives that answer too where config.json decides. Without a GPU it does not read the weights at all; on a
//! GPU it calls `planOpen` first.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const hint_layout = @import("hint_pack_layout.zig");

const vt_mod = qwen4.vtable;
const Entry = hint_layout.Entry;
const EXPERTS = 256;

/// A storage format of a trunk or of the routed experts. `docs/formats/hint-v2.md` in turbonax describes them.
const Format = enum {
    hint8,
    hint4l,
    hint2,
    hint3,
    hint4,
    hint5,
    hint6,

    const TRUNKS = [_]Format{ .hint8, .hint6, .hint5, .hint4 };
    const EXPERTS_OF_A_PACK = std.enums.values(Format);

    fn name(self: Format) []const u8 {
        return switch (self) {
            .hint8 => "hint8",
            .hint4l => "hint4l-g16",
            .hint2 => "hint2v2-g8-m5",
            .hint3 => "hint3v2-g16-m8",
            .hint4 => "hint4v2-g16-m8",
            .hint5 => "hint5v2-g16-m8",
            .hint6 => "hint6v2-g16-m8",
        };
    }

    /// Null: not a format of the second version.
    fn bits(self: Format) ?u64 {
        return switch (self) {
            .hint8, .hint4l => null,
            .hint2 => 2,
            .hint3 => 3,
            .hint4 => 4,
            .hint5 => 5,
            .hint6 => 6,
        };
    }

    fn selectorBytes(self: Format) u64 {
        return if (self == .hint2) 20 else 16;
    }
};

/// What the engine serves today. A new width changes this line together with its kernels.
fn served(trunk: Format, expert: Format) bool {
    return trunk == .hint8 and (expert == .hint8 or expert == .hint4l or expert == .hint4);
}

fn quantSection(a: std.mem.Allocator, trunk: []const u8, expert: []const u8) ![]const u8 {
    const table = if (std.mem.eql(u8, expert, Format.hint4.name()))
        ",\"hint4_v2\":{\"table\":\"" ++ qwen4.config.HINT4V2_S16D16_TABLE ++ "\"}"
    else
        "";
    return std.fmt.allocPrint(a, "\"hint4l_quant\":{{\"trunk_format\":\"{s}\",\"expert_format\":\"{s}\",\"block_size\":256,\"hadamard\":256}}{s}", .{ trunk, expert, table });
}

const Pack = struct {
    config_json: []const u8,
    entries: []Entry,

    /// A pack whose weights are stored as `trunk` and `expert`. `section` is its part of config.json.
    fn init(a: std.mem.Allocator, trunk: Format, expert: Format, section: []const u8) !Pack {
        const base = try hint_layout.model(a, .{
            .experts = EXPERTS,
            .kind = if (expert == .hint4l) .hint4l else .hint8,
            .quant_section = section,
            .norms = .folded,
        });
        var l: hint_layout.List = .{ .a = a };
        for (base.entries) |e| {
            const in_bank = std.mem.indexOf(u8, e.name, ".mlp.experts.") != null;
            const format = if (in_bank) expert else trunk;
            const bits = format.bits() orelse {
                try l.items.append(a, e);
                continue;
            };
            if (in_bank) {
                // The scales are written with their weight, in the order of the rows.
                if (std.mem.endsWith(u8, e.name, ".scales")) continue;
                const n = e.shape[1];
                const k = e.shape[2];
                try l.add("{s}", .{e.name}, "U8", &.{ EXPERTS, n, k * bits / 8 });
                try l.add("{s}.mscales", .{e.name}, "U8", &.{ EXPERTS, n, k / 256 * format.selectorBytes() });
                try l.add("{s}.scales", .{e.name}, "F32", &.{ EXPERTS, n, k / 256 });
            } else if (std.mem.eql(u8, e.dtype, "I8")) {
                const n = e.shape[0];
                const k = e.shape[1];
                const matrix = e.name[0 .. e.name.len - ".weight".len];
                try l.add("{s}", .{e.name}, "U8", &.{ n, k * bits / 8 });
                try l.add("{s}.mscales", .{matrix}, "U8", &.{ k / 256 * format.selectorBytes(), n });
            } else {
                try l.items.append(a, e);
            }
        }
        return .{ .config_json = base.config_json, .entries = l.items.items };
    }

    fn entry(self: *Pack, suffix: []const u8) *Entry {
        for (self.entries) |*e| if (std.mem.endsWith(u8, e.name, suffix)) return e;
        unreachable;
    }

    /// The weights are a hole in the file, so they take no space on the disk.
    fn write(self: Pack, a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = self.config_json });
        const header = try hint_layout.header(a, self.entries);
        var len: u64 = header.len;
        for (self.entries) |e| len += hint_layout.byteLen(e);
        try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = header });
        var file = try dir.openFile(io, "model.safetensors", .{ .mode = .read_write });
        defer file.close(io);
        try file.setLength(io, len);
    }
};

/// The answers of the three ways into the engine. Null: accepted. Otherwise the reason.
const Answers = struct {
    load_bytes: ?[]const u8,
    plan_open: ?[]const u8,
    open: ?[]const u8,
    /// config.json alone was enough to refuse the pack.
    config_refused: bool,

    fn noopLog(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
    fn noopWake(_: *anyopaque) callconv(.c) void {}

    fn of(a: std.mem.Allocator, pack: Pack) !Answers {
        const io = std.Io.Threaded.global_single_threaded.io();
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try pack.write(a, io, tmp.dir);
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);

        // The same answer on every machine, also on one without a GPU.
        qwen4.gpu_device.host_test_machine = @import("host_no_device_test.zig").machine("applegpu_g17s", "Apple M5 Max", "27.2");
        defer qwen4.gpu_device.host_test_machine = null;
        var dummy: u8 = 0;
        const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = noopLog, .wake = noopWake };
        const request: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(pack.config_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":512}"),
            .host = &host,
        };
        const vt = vt_mod.loadVtableV3();
        var bytes: u64 = 0;
        const loaded = vt.load_bytes.?(&request, &bytes);
        var info: vt_mod.QsModelInfo = .{};
        var verdict: vt_mod.Verdict = .{};
        const handle = vt.open.?(&request, &info, &verdict);
        if (handle) |h| vt.close.?(h);
        return .{
            .load_bytes = if (loaded.isOk()) null else try a.dupe(u8, loaded.whySlice()),
            .plan_open = try plan(a, model_dir, pack.config_json),
            .open = if (handle != null) null else try a.dupe(u8, verdict.whySlice()),
            .config_refused = if (qwen4.config.parseConfigJson(a, pack.config_json)) |_| false else |_| true,
        };
    }

    fn plan(a: std.mem.Allocator, model_dir: []const u8, config_json: []const u8) !?[]const u8 {
        const cfg = qwen4.config.parseConfigJson(a, config_json) catch |err| return try std.fmt.allocPrint(a, "config.json: {s}", .{@errorName(err)});
        var refusal: qwen4.model_weights.Refusal = .{};
        var opened = qwen4.metal_executor.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal) catch |err|
            return try std.fmt.allocPrint(a, "{s}: {s}", .{ @errorName(err), refusal.slice() });
        opened.deinit();
        return null;
    }

    fn accepted(self: Answers) bool {
        return self.load_bytes == null and self.plan_open == null and self.open == null;
    }

    /// All refuse, and the host reads one of `names` in the reason.
    fn refusedNaming(self: Answers, names: []const []const u8) bool {
        const loaded = self.load_bytes orelse return false;
        if (self.plan_open == null) return false;
        if (self.config_refused and !std.mem.eql(u8, loaded, self.open orelse return false)) return false;
        for (names) |n| if (std.mem.indexOf(u8, loaded, n) != null) return true;
        return false;
    }

    fn show(self: Answers, comptime what: []const u8, args: anytype) void {
        std.debug.print("WRONG " ++ what ++ "\n  load_bytes: {s}\n  planOpen:   {s}\n  open:       {s}\n", args ++ .{
            self.load_bytes orelse "accepted", self.plan_open orelse "accepted", self.open orelse "accepted",
        });
    }
};

test "HINT family: every pair of trunk and expert format is served, or refused by the name of the format" {
    var wrong: usize = 0;
    for (Format.TRUNKS) |trunk| for (Format.EXPERTS_OF_A_PACK) |expert| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const got = try Answers.of(a, try .init(a, trunk, expert, try quantSection(a, trunk.name(), expert.name())));
        const right = if (served(trunk, expert)) got.accepted() else blk: {
            var names: [2][]const u8 = undefined;
            var n: usize = 0;
            if (!served(trunk, .hint8)) {
                names[n] = trunk.name();
                n += 1;
            }
            if (!served(.hint8, expert)) {
                names[n] = expert.name();
                n += 1;
            }
            break :blk got.refusedNaming(names[0..n]);
        };
        if (right) continue;
        wrong += 1;
        got.show("trunk {s}, experts {s}", .{ trunk.name(), expert.name() });
    };
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "HINT family: config.json and the weights must name the same format" {
    var wrong: usize = 0;
    const Case = struct { stored: [2]Format, named: [2]Format };
    for ([_]Case{
        .{ .stored = .{ .hint8, .hint4 }, .named = .{ .hint6, .hint4 } },
        .{ .stored = .{ .hint8, .hint4 }, .named = .{ .hint4, .hint4 } },
        .{ .stored = .{ .hint6, .hint4 }, .named = .{ .hint8, .hint4 } },
        .{ .stored = .{ .hint4, .hint4 }, .named = .{ .hint8, .hint4 } },
        .{ .stored = .{ .hint8, .hint5 }, .named = .{ .hint8, .hint4 } },
        .{ .stored = .{ .hint8, .hint8 }, .named = .{ .hint8, .hint4 } },
        .{ .stored = .{ .hint8, .hint4 }, .named = .{ .hint8, .hint8 } },
        .{ .stored = .{ .hint8, .hint4 }, .named = .{ .hint8, .hint4l } },
    }) |c| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const got = try Answers.of(a, try .init(a, c.stored[0], c.stored[1], try quantSection(a, c.named[0].name(), c.named[1].name())));
        // The reason has the format of config.json, or the first tensor that does not fit it.
        const names = if (c.stored[0] != c.named[0])
            [_][]const u8{ c.named[0].name(), "lm_head.weight" }
        else
            [_][]const u8{ c.named[1].name(), ".mlp.experts." };
        if (got.refusedNaming(&names)) continue;
        wrong += 1;
        got.show("stored {s} and {s}, named {s} and {s}", .{ c.stored[0].name(), c.stored[1].name(), c.named[0].name(), c.named[1].name() });
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "HINT family: a down_proj with a width of its own is refused by the name of the pair" {
    // No pack of #349 has one.
    var wrong: usize = 0;
    for ([_]Format{ .hint3, .hint4, .hint5, .hint6 }) |bank| for ([_]Format{ .hint3, .hint4, .hint5, .hint6 }) |down| {
        if (bank == down) continue;
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const pair = try std.fmt.allocPrint(a, "hint{d}+down{d}v2-g16-m8", .{ bank.bits().?, down.bits().? });
        const got = try Answers.of(a, try .init(a, .hint8, bank, try quantSection(a, "hint8", pair)));
        if (got.refusedNaming(&.{pair})) continue;
        wrong += 1;
        got.show("{s}", .{pair});
    };
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "HINT family: an expert tensor of HINT4 with another type or shape is refused by its name" {
    var wrong: usize = 0;
    const Case = struct { tensor: []const u8, dtype: []const u8, shape: [3]u64 };
    for ([_]Case{
        .{ .tensor = "layers.0.mlp.experts.gate_up_proj", .dtype = "I8", .shape = .{ EXPERTS, 1024, 1024 } },
        .{ .tensor = "layers.0.mlp.experts.gate_up_proj", .dtype = "U8", .shape = .{ EXPERTS, 1024, 1023 } },
        .{ .tensor = "layers.0.mlp.experts.gate_up_proj", .dtype = "U8", .shape = .{ EXPERTS, 1024, 1280 } },
        .{ .tensor = "layers.2.mlp.experts.gate_up_proj.mscales", .dtype = "U8", .shape = .{ EXPERTS, 1024, 160 } },
        .{ .tensor = "layers.2.mlp.experts.gate_up_proj.mscales", .dtype = "U8", .shape = .{ EXPERTS, 128, 1024 } },
        // Scales with rows and blocks exchanged, or in BF16, are converted exactly.
        .{ .tensor = "layers.2.mlp.experts.down_proj.scales", .dtype = "F32", .shape = .{ EXPERTS, 2048, 3 } },
        .{ .tensor = "layers.3.mlp.experts.down_proj", .dtype = "U8", .shape = .{ EXPERTS - 1, 2048, 256 } },
    }) |c| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var pack: Pack = try .init(a, .hint8, .hint4, try quantSection(a, "hint8", Format.hint4.name()));
        const e = pack.entry(c.tensor);
        e.dtype = c.dtype;
        e.shape = try a.dupe(u64, &c.shape);
        const got = try Answers.of(a, pack);
        // The experts of the layer are enough: a reason can be about a weight and its selectors and scales together.
        const bank = c.tensor[0 .. std.mem.indexOf(u8, c.tensor, ".experts").? + ".experts".len];
        if (got.refusedNaming(&.{bank})) continue;
        wrong += 1;
        got.show("{s} as {s} {any}", .{ c.tensor, c.dtype, c.shape });
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "HINT family: the engram format is read from config.json, and an unknown one is refused by name" {
    var wrong: usize = 0;
    const TABLE = qwen4.config.HINT4V2_S16D16_TABLE;
    const Case = struct { format: []const u8, lut: []const u8, ok: bool };
    for ([_]Case{
        .{ .format = "L4G16M8-B128F-V2", .lut = TABLE, .ok = true },
        .{ .format = "L4G16-B128F-V2", .lut = TABLE, .ok = false },
        .{ .format = "L5G16M8-B128F-V2", .lut = TABLE, .ok = false },
        .{ .format = "L4G16M8-B128F-V2", .lut = "halfbits-s384-o192-ns4-nd4-b3-d08-rel", .ok = false },
    }) |c| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const section = try std.fmt.allocPrint(a, "{s},\"ple_ngram_quant\":{{\"format\":\"{s}\",\"lut\":\"{s}\",\"row_bytes\":76}}", .{
            try quantSection(a, "hint8", Format.hint4.name()), c.format, c.lut,
        });
        const base = try hint_layout.model(a, .{ .experts = EXPERTS, .kind = .hint4v2_s16d16, .quant_section = section, .norms = .folded, .ple_rows = 64 });
        var pack: Pack = .{ .config_json = base.config_json, .entries = try a.dupe(Entry, base.entries) };
        const e = pack.entry(".ple.ple_embedding.weight");
        e.dtype = "U8";
        e.shape = try a.dupe(u64, &.{ 64, 76 });
        const got = try Answers.of(a, pack);
        if (if (c.ok) got.accepted() else got.refusedNaming(&.{ c.format, c.lut })) continue;
        wrong += 1;
        got.show("engrams {s} with table {s}", .{ c.format, c.lut });
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}
