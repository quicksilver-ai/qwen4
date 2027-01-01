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

fn storedAs(format: Format) qwen4.config.Hint8ExpertFormat {
    return qwen4.config.Hint8ExpertFormat.hintV2OfBits(format.bits().?).?;
}

fn servedExperts(expert: Format) bool {
    return expert.bits() == null or qwen4.model_weights.servesHintV2Experts(storedAs(expert));
}

/// What the engine serves today, by the kernels in turbonax. The shared expert has the format of the trunk, and one
/// kernel computes it with the routed experts, so a packed trunk is served in pairs.
fn served(trunk: Format, expert: Format) bool {
    if (!servedExperts(expert)) return false;
    if (trunk == .hint8) return true;
    if (expert.bits() == null) return false;
    const shared = qwen4.linear_dispatch.hintTrunkFormat(storedAs(trunk)) orelse return false;
    const flow = qwen4.routes.forward_dataflow;
    return flow.isServedMoeSharedPair(flow.moeUnifiedPackFor(flow.hintPromptFormatFor(storedAs(expert)).?), shared);
}

/// The formats that a refusal of this pack may name: the experts if they have no kernels, otherwise one of the pair.
fn reasons(trunk: Format, expert: Format) [2][]const u8 {
    return .{ expert.name(), if (servedExperts(expert)) trunk.name() else expert.name() };
}

fn quantSection(a: std.mem.Allocator, trunk: []const u8, expert: []const u8) ![]const u8 {
    const table = if (std.mem.eql(u8, expert, Format.hint4.name()))
        ",\"hint4_v2\":{\"table\":\"" ++ qwen4.config.HINT4V2_S16D16_TABLE ++ "\"}"
    else
        "";
    var records: std.ArrayList(u8) = .empty;
    for (std.enums.values(Format)) |f| {
        if (f.bits() == null) continue;
        if (f != .hint4 and std.mem.eql(u8, expert, f.name())) {
            if (records.items.len > 0) try records.append(a, ',');
            try records.print(a, "{s}", .{try Hint8E4P4.section(a, "experts", f, try Hint8E4P4.layoutName(a, f, ""))});
        }
        if (std.mem.eql(u8, trunk, f.name())) {
            if (records.items.len > 0) try records.append(a, ',');
            try records.print(a, "{s}", .{try Hint8E4P4.section(a, "trunk", f, try Hint8E4P4.layoutName(a, f, "RM-"))});
        }
    }
    const hint_v2 = if (records.items.len == 0) "" else try std.fmt.allocPrint(a, ",\"hint_v2\":{{{s}}}", .{records.items});
    return std.fmt.allocPrint(a, "\"hint4l_quant\":{{\"trunk_format\":\"{s}\",\"expert_format\":\"{s}\",\"block_size\":256,\"hadamard\":256}}{s}{s}", .{ trunk, expert, table, hint_v2 });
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
                const stem = if (std.mem.endsWith(u8, e.name, ".weight")) e.name[0 .. e.name.len - ".weight".len] else e.name;
                const n = e.shape[1];
                const k = e.shape[2];
                try l.add("{s}.weight", .{stem}, "U8", &.{ EXPERTS, n, k * bits / 8 });
                try l.add("{s}.mscales", .{stem}, "U8", &.{ EXPERTS, n, k / 256 * format.selectorBytes() });
                try l.add("{s}.scales", .{stem}, "F32", &.{ EXPERTS, n, k / 256 });
            } else try addTrunk(&l, e, format);
        }
        return .{ .config_json = base.config_json, .entries = l.items.items };
    }

    /// Adds `e`, a tensor of a HINT8 trunk, as `format` stores it. Only its I8 matrices change.
    fn addTrunk(l: *hint_layout.List, e: Entry, format: Format) !void {
        const bits = format.bits() orelse return l.items.append(l.a, e);
        if (!std.mem.eql(u8, e.dtype, "I8")) return l.items.append(l.a, e);
        const n = e.shape[0];
        const k = e.shape[1];
        try l.add("{s}", .{e.name}, "U8", &.{ n, k * bits / 8 });
        // By row, as in the experts (`-RM-V2` in the name of the layout).
        try l.add("{s}.mscales", .{e.name[0 .. e.name.len - ".weight".len]}, "U8", &.{ n, k / 256 * format.selectorBytes() });
    }

    fn entry(self: *Pack, suffix: []const u8) *Entry {
        for (self.entries) |*e| if (std.mem.endsWith(u8, e.name, suffix)) return e;
        unreachable;
    }

    fn write(self: Pack, a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = self.config_json });
        try writeTensors(a, io, dir, self.entries, "");
        if (qwen4.config.parseConfigJson(a, self.config_json)) |cfg| {
            if (cfg.has_ple) {
                const nh = try qwen4.ple_hash.NgramHash.init(
                    cfg.vocab_size,
                    cfg.ple.ngram_size,
                    cfg.ple.heads_per_ngram,
                    cfg.ple.ngram_vocab_size_base,
                    cfg.ple.divisible_by,
                    cfg.ple.seed,
                    0,
                    cfg.ngram_eos,
                );
                const hdr = try hint_layout.header(a, self.entries);
                var file = try dir.openFile(io, "model.safetensors", .{ .mode = .read_write });
                defer file.close(io);
                var off: u64 = hdr.len;
                for (self.entries) |e| {
                    const n = hint_layout.byteLen(e);
                    if (std.mem.eql(u8, e.dtype, "I64")) {
                        if (std.mem.endsWith(u8, e.name, "layer_multipliers")) {
                            try file.writePositionalAll(io, std.mem.sliceAsBytes(nh.multipliers[0..nh.ngram_size]), off);
                        } else if (std.mem.endsWith(u8, e.name, "ngram_heads_offsets")) {
                            try file.writePositionalAll(io, std.mem.sliceAsBytes(nh.offsets[0..nh.n_heads]), off);
                        } else if (std.mem.endsWith(u8, e.name, "ngram_heads_vocab_sizes")) {
                            try file.writePositionalAll(io, std.mem.sliceAsBytes(nh.vocab[0..nh.n_heads]), off);
                        }
                    }
                    off += n;
                }
            }
        } else |_| {}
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
    /// The matrices that a packed trunk stores with selectors. HINT6-E4-P4 has 2366 tensors.
    const TRUNK_MATRICES = 2366 - 1941;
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

    /// config.json of the pack with another trunk and other experts. As published, HINT4 experts have their table in
    /// a section of their own, and `hint_v2` has everything else but a HINT8 trunk.
    fn config(a: std.mem.Allocator, trunk: Format, expert: Format) ![]const u8 {
        const table = "\"hint4_v2\": {\n    \"table\": \"" ++ qwen4.config.HINT4V2_S16D16_TABLE ++ "\"\n  }";
        const expert_layout = try layoutName(a, expert, "");
        const experts = if (expert == .hint4) "" else try section(a, "experts", expert, expert_layout);
        const trunk_layout = if (trunk == .hint8) "I8-H256-B256F" else try layoutName(a, trunk, "RM-");
        const own = if (trunk == .hint8) "" else try section(a, "trunk", trunk, trunk_layout);
        const sections = if (experts.len + own.len == 0) table else try std.fmt.allocPrint(a, "{s}\"hint_v2\": {{{s}{s}{s}}}", .{
            if (expert == .hint4) table ++ ", " else "", experts, if (experts.len > 0 and own.len > 0) ", " else "", own,
        });
        var text: []const u8 = CONFIG;
        for ([_][2][]const u8{
            .{ Format.hint4.name(), expert.name() },
            .{ "L4G16M8-H256-B256F-V2", expert_layout },
            .{ "\"trunk_format\": \"hint8\"", try std.fmt.allocPrint(a, "\"trunk_format\": \"{s}\"", .{trunk.name()}) },
            .{ "I8-H256-B256F", trunk_layout },
            .{ "HINT8-E4-P4", try std.fmt.allocPrint(a, "HINT{d}-E{d}-P4", .{ trunk.bits() orelse 8, expert.bits().? }) },
            .{ table, sections },
        }) |change| {
            try testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, change[0]));
            text = try std.mem.replaceOwned(u8, a, text, change[0], change[1]);
        }
        return text;
    }

    fn layoutName(a: std.mem.Allocator, format: Format, order: []const u8) ![]const u8 {
        return std.fmt.allocPrint(a, "L{d}{s}-H256-B256F-{s}V2", .{ format.bits().?, if (format == .hint2) "G8M5" else "G16M8", order });
    }

    fn section(a: std.mem.Allocator, scope: []const u8, format: Format, layout: []const u8) ![]const u8 {
        return std.fmt.allocPrint(a, "\"{s}\": {{\"bits\": {d}, \"format\": \"{s}\", \"layout\": \"{s}\", \"packing\": \"b256-plane\", \"emit_as_hint8\": false, \"table\": \"{s}\"}}", .{
            scope, format.bits().?, format.name(), layout, tableName(format),
        });
    }

    fn tableName(format: Format) []const u8 {
        return switch (format) {
            .hint2 => "halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs",
            .hint3 => "halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs",
            .hint4 => qwen4.config.HINT4V2_S16D16_TABLE,
            .hint5 => "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs",
            .hint6 => "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs",
            .hint8, .hint4l => unreachable,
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
    fn entries(a: std.mem.Allocator, trunk: Format, expert: Format) ![]const Entry {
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
        if (trunk == .hint8) return l.items.items;

        // The MTP block stays HINT8. The tool writes the scales of a packed matrix as [blocks, rows], also one block.
        var out: hint_layout.List = .{ .a = a };
        for (l.items.items) |e| {
            const in_trunk = !std.mem.startsWith(u8, e.name, "mtp.") and std.mem.indexOf(u8, e.name, ".mlp.experts.") == null;
            if (in_trunk and std.mem.endsWith(u8, e.name, ".input_mix_weight_up.scales")) {
                try out.add("{s}", .{e.name}, "F32", &.{ 1, 8192 });
            } else if (in_trunk) try Pack.addTrunk(&out, e, trunk) else try out.items.append(a, e);
        }
        return out.items.items;
    }
};

/// The folder of a published pack, beside the folder of its engram table.
const PublishedFolder = struct {
    tmp: testing.TmpDir,
    model: std.Io.Dir,
    model_dir: []const u8,
    /// The hash of the engrams, the first tensors of every pack.
    values: []const i64,
    table_rows: u64,

    fn init(a: std.mem.Allocator) !PublishedFolder {
        const io = std.Io.Threaded.global_single_threaded.io();
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.createDirPath(io, "model");
        try tmp.dir.createDirPath(io, Hint8E4P4.TABLE_DIR);
        var model = try tmp.dir.openDir(io, "model", .{});
        errdefer model.close(io);
        const cfg = try qwen4.config.parseConfigJson(a, Hint8E4P4.CONFIG);
        const hash = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
        try testing.expectEqual(@as(u64, Hint8E4P4.TABLE_SHARDS * Hint8E4P4.TABLE_SHARD_ROWS), hash.total_rows);
        return .{
            .tmp = tmp,
            .model = model,
            .model_dir = try model.realPathFileAlloc(io, ".", a),
            .values = try std.mem.concat(a, i64, &.{ hash.multipliers[0..3], hash.offsets[0..16], hash.vocab[0..16] }),
            .table_rows = hash.total_rows,
        };
    }

    fn deinit(self: *PublishedFolder) void {
        self.model.close(std.Io.Threaded.global_single_threaded.io());
        self.tmp.cleanup();
    }

    fn writeTable(self: *PublishedFolder, a: std.mem.Allocator) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var table = try self.tmp.dir.openDir(io, Hint8E4P4.TABLE_DIR, .{});
        defer table.close(io);
        var rows: hint_layout.List = .{ .a = a };
        for (0..Hint8E4P4.TABLE_SHARDS) |i| {
            try rows.add(Hint8E4P4.PLE ++ "ple_embedding.ngram_embedding.shard_{d}.weight", .{i}, "U8", &.{ Hint8E4P4.TABLE_SHARD_ROWS, 76 });
        }
        try writeTensors(a, io, table, rows.items.items, "");
        try table.writeFile(io, .{ .sub_path = "ple_ngram_table.json", .data = @embedFile("hint_ple_ngram_table.json") });
    }

    /// Writes the pack with this trunk and these experts, and asks the engine.
    fn ask(self: *PublishedFolder, a: std.mem.Allocator, trunk: Format, expert: Format) !Answers {
        const io = std.Io.Threaded.global_single_threaded.io();
        const config_json = try Hint8E4P4.config(a, trunk, expert);
        const entries = try Hint8E4P4.entries(a, trunk, expert);
        const selectors: usize = if (trunk == .hint8) 0 else Hint8E4P4.TRUNK_MATRICES;
        try testing.expectEqual(Hint8E4P4.TENSORS + selectors, entries.len);
        try self.model.writeFile(io, .{ .sub_path = "config.json", .data = config_json });
        try writeTensors(a, io, self.model, entries, std.mem.sliceAsBytes(self.values));
        return Answers.ofFolder(a, self.model_dir, config_json);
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
        if (if (served(trunk, expert)) got.accepted() else got.refusedNaming(&reasons(trunk, expert))) continue;
        wrong += 1;
        got.show("trunk {s}, experts {s}", .{ trunk.name(), expert.name() });
    };
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "HINT family: the published HINT8-E4-P4 opens, with its engram table in the folder beside it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var folder = try PublishedFolder.init(a);
    defer folder.deinit();
    try testing.expectEqualStrings(Hint8E4P4.CONFIG, try Hint8E4P4.config(a, .hint8, .hint4));

    // Without the table the pack is refused, not opened without engrams.
    const alone = try folder.ask(a, .hint8, .hint4);
    errdefer alone.show("the pack without its table", .{});
    try testing.expect(alone.refusedNaming(&.{ Hint8E4P4.TABLE_DIR, "PLE", "ple" }));

    try folder.writeTable(a);
    const got = try folder.ask(a, .hint8, .hint4);
    errdefer got.show("the published pack", .{});
    try testing.expect(got.accepted());

    const cfg = try qwen4.config.parseConfigJson(a, Hint8E4P4.CONFIG);
    var refusal: qwen4.model_weights.Refusal = .{};
    var plan = try qwen4.metal_executor.MetalExecutor.planOpen(testing.allocator, folder.model_dir, cfg,.hint8, 4096, 512, 1, 0, null, null, true, null, &refusal);
    defer plan.deinit();
    try testing.expect(plan.verify_ready);
    try testing.expectEqual(qwen4.config.Hint8ExpertFormat.hint4v2_s16d16, plan.resolved_cfg.hint8.expert_format);
    try testing.expect(plan.memory.bytes(.ple_table) >= folder.table_rows * 76);
}

/// The other packs of the family, as they were built for their release.
fn checkPublished(packs: []const [2]Format) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var folder = try PublishedFolder.init(a);
    defer folder.deinit();
    try folder.writeTable(a);
    var wrong: usize = 0;
    for (packs) |pack| {
        const trunk, const expert = pack;
        const got = try folder.ask(a, trunk, expert);
        if (if (served(trunk, expert)) got.accepted() else got.refusedNaming(&reasons(trunk, expert))) continue;
        wrong += 1;
        got.show("the pack HINT{d}-E{d}-P4", .{ trunk.bits() orelse 8, expert.bits().? });
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "HINT family: HINT8-E5-P4 and HINT8-E6-P4 open, or are refused by the name of their experts" {
    try checkPublished(&.{ .{ .hint8, .hint5 }, .{ .hint8, .hint6 } });
}

test "HINT family: HINT6-E4-P4, HINT5-E3-P4 and HINT4-E2-P4 open, or are refused by the name of a format" {
    try testing.expect(served(.hint6, .hint4));
    try checkPublished(&.{ .{ .hint6, .hint4 }, .{ .hint5, .hint3 }, .{ .hint4, .hint2 } });
}

test "HINT family: the groups of a packed trunk are joined, and one matrix that does not fit is not" {
    const mw = qwen4.model_weights;
    const LAYER = "model.language_model.layers.";
    for ([_]Format{ .hint4, .hint5, .hint6 }) |trunk| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const io = std.Io.Threaded.global_single_threaded.io();
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const entries = try a.dupe(Entry, try Hint8E4P4.entries(a, trunk, .hint4));
        try writeTensors(a, io, tmp.dir, entries, "");
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        var idx = try qwen4.checkpoint_loader.indexCheckpointDir(a, dir);
        const bits = trunk.bits().?;

        var sink = mw.WeightSink.forPlan(null);
        var count: u32 = 0;
        var bytes: u64 = 0;
        const attn = [4][]const u8{ LAYER ++ "3.self_attn.q_proj", LAYER ++ "3.self_attn.k_proj", LAYER ++ "3.self_attn.v_proj", LAYER ++ "3.self_attn.indexer.index_qk_proj" };
        const qkvi = (try mw.tryLoadJoinedHint8Group(4, &sink, &idx, attn, .{ 8192, 512, 512, 640 }, 2048, .hint8, &count, &bytes)).?;
        const all = qkvi.joined.hint_v2;
        try testing.expectEqualSlices(i32, &.{ 9856, @intCast(256 * bits) }, all.w_q.shape[0..2]);
        try testing.expectEqualSlices(i32, &.{ 9856, 128 }, all.w_m.shape[0..2]);
        try testing.expectEqualSlices(i32, &.{ 8, 9856 }, all.w_s.shape[0..2]);
        try testing.expectEqual(qwen4.config.Hint8ExpertFormat.hintV2OfBits(bits).?, all.format);
        for (qkvi.parts, [_]i32{ 8192, 512, 512, 640 }) |part, n| {
            try testing.expectEqualSlices(i32, &.{ n, @intCast(256 * bits) }, part.hint_v2.w_q.shape[0..2]);
            try testing.expectEqualSlices(i32, &.{ 8, n }, part.hint_v2.w_s.shape[0..2]);
        }
        try testing.expectEqual(@as(u32, 12), count);
        // The codes and selectors are there once, the scales twice.
        try testing.expectEqual(@as(u64, 9856 * (256 * bits + 128) + 2 * 4 * 8 * 9856), bytes);

        for ([_][2][]const u8{
            .{ LAYER ++ "0.linear_attn.in_proj_qkv", LAYER ++ "0.linear_attn.in_proj_z" },
            .{ LAYER ++ "0.mlp.shared_expert.gate_proj", LAYER ++ "0.mlp.shared_expert.up_proj" },
            .{ Hint8E4P4.PLE ++ "key_proj", Hint8E4P4.PLE ++ "value_proj" },
        }) |pair| {
            const got = try mw.tryLoadJoinedHint8Group(2, &sink, &idx, pair, null, null, .hint8, &count, &bytes);
            errdefer std.debug.print("{s} trunk: {s} is not joined\n", .{ trunk.name(), pair[0] });
            try testing.expect(got != null and got.?.joined == .hint_v2);
        }

        // A matrix of another width in the group.
        for (entries) |*e| if (std.mem.eql(u8, e.name, LAYER ++ "3.self_attn.v_proj.weight")) {
            e.shape = try a.dupe(u64, &.{ 512, 256 * @as(u64, if (bits == 4) 5 else 4) });
        };
        try writeTensors(a, io, tmp.dir, entries, "");
        var mixed = try qwen4.checkpoint_loader.indexCheckpointDir(a, dir);
        try testing.expect(try mw.tryLoadJoinedHint8Group(4, &sink, &mixed, attn, null, null, .hint8, &count, &bytes) == null);
    }
}

/// The memory plan of a pack, for prompt steps at the borders of the kernels.
const Memory = struct {
    const ROWS = [_]u32{ 1, 12, 13, 16, 17, 64, 65, 511, 512, 63488 };

    /// Bytes of the tensors in the files.
    stored: i64,
    weights: [ROWS.len]i64,
    others: [ROWS.len]i64,

    fn of(trunk: Format, expert: Format) !Memory {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const io = std.Io.Threaded.global_single_threaded.io();
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const pack: Pack = try .init(a, trunk, expert, try quantSection(a, trunk.name(), expert.name()));
        try pack.write(a, io, tmp.dir);
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, pack.config_json);
        var self: Memory = .{ .stored = 0, .weights = undefined, .others = undefined };
        for (pack.entries) |e| self.stored += @intCast(hint_layout.byteLen(e));
        for (ROWS, &self.weights, &self.others) |rows, *w, *o| {
            errdefer std.debug.print("trunk {s}, experts {s}, {d} rows\n", .{ trunk.name(), expert.name(), rows });
            var refusal: qwen4.model_weights.Refusal = .{};
            errdefer std.debug.print("refused: {s}\n", .{refusal.slice()});
            var plan = try qwen4.metal_executor.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 65536, rows, 1, 0, null, null, true, null, &refusal);
            defer plan.deinit();
            w.* = @intCast(plan.memory.bytes(.weights));
            o.* = @as(i64, @intCast(plan.memory.loadBytes())) - w.*;
        }
        std.debug.print("[HINT family] trunk {s}, experts {s}: {d} bytes in the files, {d} of weights, {any} beside them\n", .{ trunk.name(), expert.name(), self.stored, self.weights[0], self.others });
        return self;
    }
};

test "HINT family: the width of the experts changes the memory of the weights, and nothing else" {
    var first: ?Memory = null;
    for (Format.EXPERTS_OF_A_PACK) |expert| {
        if (expert.bits() == null or !served(.hint8, expert)) continue;
        const now: Memory = try .of(.hint8, expert);
        const f = first orelse {
            first = now;
            continue;
        };
        // The unpacked experts are INT8 for every width.
        try testing.expectEqual(f.others, now.others);
        // Up to the padding of the tensors and the page.
        for (now.weights, f.weights) |w, before| try testing.expect(@abs((w - before) - (now.stored - f.stored)) <= 64 * 1024);
    }
    try testing.expect(first != null);
}

test "HINT family: a packed trunk saves in memory what it saves in the files, and needs a little more scratch" {
    var compared: usize = 0;
    for (Format.TRUNKS) |trunk| for (Format.EXPERTS_OF_A_PACK) |expert| {
        if (trunk == .hint8 or !served(trunk, expert)) continue;
        compared += 1;
        const int8: Memory = try .of(.hint8, expert);
        const now: Memory = try .of(trunk, expert);
        try testing.expect(now.stored < int8.stored);
        for (Memory.ROWS, now.weights, int8.weights, now.others, int8.others) |rows, w, w8, o, o8| {
            errdefer std.debug.print("trunk {s}, {d} rows: weights {d}, the files {d}, the rest {d}\n", .{ trunk.name(), rows, w - w8, now.stored - int8.stored, o - o8 });
            // It has no more copies than a HINT8 trunk.
            try testing.expect(w - w8 <= now.stored - int8.stored + 64 * 1024);
            // One unpacked matrix. Also with short prompt steps, because every plan has room for a step of 64 rows.
            try testing.expect(o - o8 <= 25 * 1024 * 1024);
        }
    };
    try testing.expect(compared >= 1);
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
        .{ .tensor = "layers.0.mlp.experts.gate_up_proj.weight", .dtype = "I8", .shape = .{ EXPERTS, 1024, 1024 } },
        .{ .tensor = "layers.0.mlp.experts.gate_up_proj.weight", .dtype = "U8", .shape = .{ EXPERTS, 1024, 1023 } },
        .{ .tensor = "layers.0.mlp.experts.gate_up_proj.weight", .dtype = "U8", .shape = .{ EXPERTS, 1024, 1280 } },
        .{ .tensor = "layers.2.mlp.experts.gate_up_proj.mscales", .dtype = "U8", .shape = .{ EXPERTS, 1024, 160 } },
        .{ .tensor = "layers.2.mlp.experts.gate_up_proj.mscales", .dtype = "U8", .shape = .{ EXPERTS, 128, 1024 } },
        // Scales with rows and blocks exchanged, or in BF16, are converted exactly.
        .{ .tensor = "layers.2.mlp.experts.down_proj.scales", .dtype = "F32", .shape = .{ EXPERTS, 2048, 3 } },
        .{ .tensor = "layers.3.mlp.experts.down_proj.weight", .dtype = "U8", .shape = .{ EXPERTS - 1, 2048, 256 } },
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
        const base = try hint_layout.model(a, .{ .experts = EXPERTS, .kind = .hint4v2_s16d16, .quant_section = section, .norms = .folded, .ple_rows = hint_layout.PLE_ROWS });
        var pack: Pack = .{ .config_json = base.config_json, .entries = try a.dupe(Entry, base.entries) };
        const e = pack.entry(".ple.ple_embedding.weight");
        e.dtype = "U8";
        e.shape = try a.dupe(u64, &.{ hint_layout.PLE_ROWS, 76 });
        const got = try Answers.of(a, pack);
        if (if (c.ok) got.accepted() else got.refusedNaming(&.{ c.format, c.lut })) continue;
        wrong += 1;
        got.show("engrams {s} with table {s}", .{ c.format, c.lut });
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}
