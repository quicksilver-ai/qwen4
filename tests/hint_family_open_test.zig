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
                // By row, as in the experts (`-RM-V2` in the name of the layout).
                try l.add("{s}.mscales", .{matrix}, "U8", &.{ n, k / 256 * format.selectorBytes() });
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

    fn write(self: Pack, a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = self.config_json });
        try writeTensors(a, io, dir, self.entries, "");
    }
};

/// `values` are the bytes of the first tensors. The others are a hole in the file, so they take no space on the disk.
fn writeTensors(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, entries: []const Entry, values: []const u8) !void {
    const header = try hint_layout.header(a, entries);
    var len: u64 = header.len;
    for (entries) |e| len += hint_layout.byteLen(e);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try std.mem.concat(a, u8, &.{ header, values }) });
    var file = try dir.openFile(io, "model.safetensors", .{ .mode = .read_write });
    defer file.close(io);
    try file.setLength(io, len);
}

/// HINT8-E4-P4 as it is published (`OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4`, revision f45f70aa): config.json without
/// the levels of the table, the statistics and the vision part, and every tensor but the 333 of the vision part.
const Hint8E4P4 = struct {
    const CONFIG = @embedFile("hint8_e4_p4_config.json");
    const TENSORS = 1941 - 333;
    const TABLE_DIR = "Qwen4-35B-A3B-NGRAM-HINT4";
    const TABLE_SHARDS = 128;
    const TABLE_SHARD_ROWS = 1250028;
    const PLE = "model.language_model.layers.1.ple.";

    fn hyperConnection(l: *hint_layout.List, base: []const u8, with_inject: bool) !void {
        try l.add("{s}.hc_norm.weight", .{base}, "BF16", &.{8192});
        try l.hint8(try std.fmt.allocPrint(l.a, "{s}.input_mix_weight_down", .{base}), 256, 8192);
        try l.add("{s}.input_mix_weight_up.weight", .{base}, "I8", &.{ 8192, 256 });
        try l.add("{s}.input_mix_weight_up.scales", .{base}, "F32", &.{8192});
        if (with_inject) try l.add("{s}.block_inject_weight.weight", .{base}, "BF16", &.{ 4, 8192 });
    }

    fn matrix(l: *hint_layout.List, base: []const u8, name: []const u8, n: u64, k: u64) !void {
        try l.hint8(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, name }), n, k);
    }

    /// config.json of the pack with other experts. As published, HINT4 has its table in a section of its own.
    fn config(a: std.mem.Allocator, expert: Format) ![]const u8 {
        if (expert == .hint4) return CONFIG;
        const bits = expert.bits().?;
        const own = "\"hint4_v2\": {\n    \"table\": \"" ++ qwen4.config.HINT4V2_S16D16_TABLE ++ "\"\n  }";
        const layout = try std.fmt.allocPrint(a, "L{d}G16M8-H256-B256F-V2", .{bits});
        var text: []const u8 = CONFIG;
        for ([_][2][]const u8{
            .{ Format.hint4.name(), expert.name() },
            .{ "L4G16M8-H256-B256F-V2", layout },
            .{ "HINT8-E4-P4", try std.fmt.allocPrint(a, "HINT8-E{d}-P4", .{bits}) },
            .{ own, try std.fmt.allocPrint(a, "\"hint_v2\": {{\"experts\": {{\"bits\": {d}, \"format\": \"{s}\", \"layout\": \"{s}\", \"packing\": \"b256-plane\", \"emit_as_hint8\": false, \"table\": \"{s}\"}}}}", .{ bits, expert.name(), layout, tableName(expert) }) },
        }) |change| {
            try testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, change[0]));
            text = try std.mem.replaceOwned(u8, a, text, change[0], change[1]);
        }
        return text;
    }

    fn tableName(expert: Format) []const u8 {
        return switch (expert) {
            .hint5 => "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs",
            .hint6 => "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs",
            else => unreachable, // not published yet
        };
    }

    fn layer(l: *hint_layout.List, base: []const u8, full_attention: bool, expert: Format) !void {
        for ([_][]const u8{ "attn", "mlp" }) |part| try hyperConnection(l, try std.fmt.allocPrint(l.a, "{s}.{s}_hyper_connection", .{ base, part }), true);
        if (full_attention) {
            try matrix(l, base, "self_attn.q_proj", 8192, 2048);
            try matrix(l, base, "self_attn.k_proj", 512, 2048);
            try matrix(l, base, "self_attn.v_proj", 512, 2048);
            try matrix(l, base, "self_attn.o_proj", 2048, 4096);
            try matrix(l, base, "self_attn.indexer.index_qk_proj", 640, 2048);
            for ([_][]const u8{ "q_norm", "k_norm" }) |n| try l.add("{s}.self_attn.{s}.weight", .{ base, n }, "BF16", &.{256});
            for ([_][]const u8{ "q", "k" }) |n| try l.add("{s}.self_attn.indexer.{s}_layernorm.weight", .{ base, n }, "BF16", &.{128});
        } else {
            try matrix(l, base, "linear_attn.in_proj_qkv", 8192, 2048);
            try matrix(l, base, "linear_attn.in_proj_z", 4096, 2048);
            try matrix(l, base, "linear_attn.out_proj", 2048, 4096);
            for ([_][]const u8{ "a", "b" }) |n| try l.add("{s}.linear_attn.in_proj_{s}.weight", .{ base, n }, "BF16", &.{ 32, 2048 });
            try l.add("{s}.linear_attn.conv1d.weight", .{base}, "BF16", &.{ 8192, 1, 4 });
            try l.add("{s}.linear_attn.A_log", .{base}, "BF16", &.{32});
            try l.add("{s}.linear_attn.dt_bias", .{base}, "BF16", &.{32});
            try l.add("{s}.linear_attn.norm.weight", .{base}, "BF16", &.{128});
        }
        try l.add("{s}.mlp.gate.weight", .{base}, "BF16", &.{ 256, 2048 });
        for ([_][]const u8{ "gate_up_proj", "down_proj" }, [_]u64{ 1024, 2048 }, [_]u64{ 2048, 512 }) |bank, n, k| {
            const bits = expert.bits() orelse 8;
            try l.add("{s}.mlp.experts.{s}.weight", .{ base, bank }, if (bits < 8) "U8" else "I8", &.{ 256, n, k * bits / 8 });
            if (bits < 8) try l.add("{s}.mlp.experts.{s}.mscales", .{ base, bank }, "U8", &.{ 256, n, k / 256 * expert.selectorBytes() });
            try l.add("{s}.mlp.experts.{s}.scales", .{ base, bank }, "F32", &.{ 256, n, k / 256 });
        }
        try matrix(l, base, "mlp.shared_expert.gate_proj", 512, 2048);
        try matrix(l, base, "mlp.shared_expert.up_proj", 512, 2048);
        try matrix(l, base, "mlp.shared_expert.down_proj", 2048, 512);
        try l.add("{s}.mlp.shared_expert_gate.weight", .{base}, "BF16", &.{ 1, 2048 });
    }

    /// The hash of the engrams comes first, because its values are in the file.
    fn entries(a: std.mem.Allocator, expert: Format) ![]const Entry {
        var l: hint_layout.List = .{ .a = a };
        try l.add(PLE ++ "ple_embedding.layer_multipliers", .{}, "I64", &.{3});
        try l.add(PLE ++ "ple_embedding.ngram_heads_offsets", .{}, "I64", &.{16});
        try l.add(PLE ++ "ple_embedding.ngram_heads_vocab_sizes", .{}, "I64", &.{16});
        try l.hint8(PLE ++ "key_proj", 8192, 2048);
        try l.hint8(PLE ++ "value_proj", 2048, 2048);
        for ([_][]const u8{ "norm_key", "norm_query", "norm_conv" }) |n| try l.add(PLE ++ "{s}.weight", .{n}, "BF16", &.{8192});
        try l.add(PLE ++ "conv1d.weight", .{}, "BF16", &.{ 8192, 1, 4 });

        try l.add("model.language_model.embed_tokens.weight", .{}, "BF16", &.{ 248320, 2048 });
        try l.hint8("lm_head", 248320, 2048);
        try hyperConnection(&l, "model.language_model.hyper_connection_mixer", false);
        for (0..40) |i| try layer(&l, try std.fmt.allocPrint(a, "model.language_model.layers.{d}", .{i}), i % 4 == 3, expert);

        try l.hint8("mtp.fc_embedding", 2048, 2048);
        try l.hint8("mtp.fc_hidden", 2048, 2048);
        try l.add("mtp.pre_fc_norm_embedding.weight", .{}, "BF16", &.{2048});
        try l.add("mtp.pre_fc_norm_hidden.weight", .{}, "BF16", &.{8192});
        try hyperConnection(&l, "mtp.hyper_connection_mixer", false);
        try layer(&l, "mtp.layers.0", true, .hint8);
        return l.items.items;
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
        return ofFolder(a, try tmp.dir.realPathFileAlloc(io, ".", a), pack.config_json);
    }

    fn ofFolder(a: std.mem.Allocator, model_dir: []const u8, config_json: []const u8) !Answers {
        // The same answer on every machine, also on one without a GPU.
        qwen4.gpu_device.host_test_machine = @import("host_no_device_test.zig").machine("applegpu_g17s", "Apple M5 Max", "27.2");
        defer qwen4.gpu_device.host_test_machine = null;
        var dummy: u8 = 0;
        const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = noopLog, .wake = noopWake };
        const request: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(config_json),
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
            .plan_open = try plan(a, model_dir, config_json),
            .open = if (handle != null) null else try a.dupe(u8, verdict.whySlice()),
            .config_refused = if (qwen4.config.parseConfigJson(a, config_json)) |_| false else |_| true,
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

test "HINT family: the published HINT8-E4-P4 opens, with its engram table in the folder beside it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.createDirPath(io, Hint8E4P4.TABLE_DIR);
    var model = try tmp.dir.openDir(io, "model", .{});
    defer model.close(io);
    var table = try tmp.dir.openDir(io, Hint8E4P4.TABLE_DIR, .{});
    defer table.close(io);
    const model_dir = try model.realPathFileAlloc(io, ".", a);

    const cfg = try qwen4.config.parseConfigJson(a, Hint8E4P4.CONFIG);
    const hash = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    try testing.expectEqual(@as(u64, Hint8E4P4.TABLE_SHARDS * Hint8E4P4.TABLE_SHARD_ROWS), hash.total_rows);
    const values = try std.mem.concat(a, i64, &.{ hash.multipliers[0..3], hash.offsets[0..16], hash.vocab[0..16] });

    const entries = try Hint8E4P4.entries(a, .hint4);
    try testing.expectEqual(@as(usize, Hint8E4P4.TENSORS), entries.len);
    try model.writeFile(io, .{ .sub_path = "config.json", .data = Hint8E4P4.CONFIG });
    try writeTensors(a, io, model, entries, std.mem.sliceAsBytes(values));

    // Without the table the pack is refused, not opened without engrams.
    const alone = try Answers.ofFolder(a, model_dir, Hint8E4P4.CONFIG);
    errdefer alone.show("the pack without its table", .{});
    try testing.expect(alone.refusedNaming(&.{ Hint8E4P4.TABLE_DIR, "PLE", "ple" }));

    var rows: hint_layout.List = .{ .a = a };
    for (0..Hint8E4P4.TABLE_SHARDS) |i| {
        try rows.add(Hint8E4P4.PLE ++ "ple_embedding.ngram_embedding.shard_{d}.weight", .{i}, "U8", &.{ Hint8E4P4.TABLE_SHARD_ROWS, 76 });
    }
    try writeTensors(a, io, table, rows.items.items, "");
    const got = try Answers.ofFolder(a, model_dir, Hint8E4P4.CONFIG);
    errdefer got.show("the published pack", .{});
    try testing.expect(got.accepted());

    var refusal: qwen4.model_weights.Refusal = .{};
    var plan = try qwen4.metal_executor.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal);
    defer plan.deinit();
    try testing.expect(plan.verify_ready);
    try testing.expectEqual(qwen4.config.Hint8ExpertFormat.hint4v2_s16d16, plan.resolved_cfg.hint8.expert_format);
    try testing.expect(plan.memory.bytes(.ple_table) >= hash.total_rows * 76);

    // HINT8-E5-P4 and HINT8-E6-P4 as they were built for their release: the same pack and table with other experts.
    for ([_]Format{ .hint5, .hint6 }) |expert| {
        const config_json = try Hint8E4P4.config(a, expert);
        const other = try Hint8E4P4.entries(a, expert);
        try testing.expectEqual(@as(usize, Hint8E4P4.TENSORS), other.len);
        try model.writeFile(io, .{ .sub_path = "config.json", .data = config_json });
        try writeTensors(a, io, model, other, std.mem.sliceAsBytes(values));
        const answer = try Answers.ofFolder(a, model_dir, config_json);
        errdefer answer.show("the pack with {s} experts", .{expert.name()});
        try testing.expect(if (served(.hint8, expert)) answer.accepted() else answer.refusedNaming(&.{expert.name()}));
    }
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
