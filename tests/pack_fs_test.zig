// SPDX-License-Identifier: Apache-2.0
//! `src/shared/pack_fs.zig` is the only owner of file access (#44, #45): names stay inside the model
//! folder, "missing" is never confused with "cannot be read", and no other file opens files.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const pack_fs = qwen4.pack_fs;
const loader = qwen4.checkpoint_loader;

const a = testing.allocator;
const io = std.Io.Threaded.global_single_threaded.io();

extern "c" fn chmod(path: [*:0]const u8, mode: std.c.mode_t) c_int;
extern "c" fn geteuid() std.c.uid_t;
extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
extern "c" fn usleep(usec: c_uint) c_int;

const EMPTY_HEADER = "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";

fn writeShard(dir: std.Io.Dir, name: []const u8) !void {
    var bytes: [8 + EMPTY_HEADER.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], EMPTY_HEADER.len, .little);
    @memcpy(bytes[8..][0..EMPTY_HEADER.len], EMPTY_HEADER);
    try dir.writeFile(io, .{ .sub_path = name, .data = &bytes });
}

/// A folder with a `model` folder in it, so that a test can also use the folder beside the model.
const Fixture = struct {
    tmp: testing.TmpDir,
    model_dir: []u8,

    fn init() !Fixture {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.createDirPath(io, "model");
        const root = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(root);
        return .{ .tmp = tmp, .model_dir = try std.fs.path.join(a, &.{ root, "model" }) };
    }

    fn deinit(self: *Fixture) void {
        a.free(self.model_dir);
        self.tmp.cleanup();
    }

    fn write(self: *Fixture, sub_path: []const u8, data: []const u8) !void {
        try self.tmp.dir.writeFile(io, .{ .sub_path = sub_path, .data = data });
    }

    fn setMode(self: *Fixture, sub_path: []const u8, mode: std.c.mode_t) !void {
        const root = std.fs.path.dirname(self.model_dir).?;
        const path = try std.fs.path.joinZ(a, &.{ root, sub_path });
        defer a.free(path);
        try testing.expectEqual(@as(c_int, 0), chmod(path.ptr, mode));
    }
};

fn expectPleTable(model_dir: []const u8, name: []const u8, want_marker: ?[]const u8) !void {
    var pack = (try pack_fs.openPleTable(a, model_dir, name)) orelse {
        return testing.expect(want_marker == null);
    };
    defer pack.deinit();
    const marker = (try pack.readOptional(a, "marker", 64)).?;
    defer a.free(marker);
    try testing.expectEqualStrings(want_marker orelse return error.TestUnexpectedResult, marker);
}

test "pack_fs: the PLE table folder is found inside the model folder first, then beside it" {
    var f = try Fixture.init();
    defer f.deinit();
    try expectPleTable(f.model_dir, "TABLE", null);

    try f.tmp.dir.createDirPath(io, "TABLE");
    try f.write("TABLE/marker", "beside");
    try expectPleTable(f.model_dir, "TABLE", "beside");
    const with_slash = try std.fmt.allocPrint(a, "{s}/", .{f.model_dir});
    defer a.free(with_slash);
    try expectPleTable(with_slash, "TABLE", "beside");
    const with_dot = try std.fmt.allocPrint(a, "{s}/.", .{f.model_dir});
    defer a.free(with_dot);
    try expectPleTable(with_dot, "TABLE", "beside");

    try f.tmp.dir.createDirPath(io, "model/TABLE");
    try f.write("model/TABLE/marker", "inside");
    try expectPleTable(f.model_dir, "TABLE", "inside");
}

test "pack_fs: a plain draft_model folder name is found inside the model folder first, then beside it (#482)" {
    var f = try Fixture.init();
    defer f.deinit();
    const root = std.fs.path.dirname(f.model_dir).?;
    const want_inside = try std.fs.path.join(a, &.{ f.model_dir, "DFLASH2" });
    defer a.free(want_inside);
    const want_beside = try std.fs.path.join(a, &.{ root, "DFLASH2" });
    defer a.free(want_beside);

    // Neither exists: returns the inside path so callers report the missing path consistently.
    {
        const got = (try pack_fs.resolveDraftModelDir(a, f.model_dir, "DFLASH2")).?;
        defer a.free(got);
        try testing.expectEqualStrings(want_inside, got);
    }

    // Exists beside model_dir (including with trailing `/` and `/.`): resolves to beside.
    try f.tmp.dir.createDirPath(io, "DFLASH2");
    {
        const got = (try pack_fs.resolveDraftModelDir(a, f.model_dir, "DFLASH2")).?;
        defer a.free(got);
        try testing.expectEqualStrings(want_beside, got);
    }
    const with_slash = try std.fmt.allocPrint(a, "{s}/", .{f.model_dir});
    defer a.free(with_slash);
    {
        const got = (try pack_fs.resolveDraftModelDir(a, with_slash, "DFLASH2")).?;
        defer a.free(got);
        try testing.expectEqualStrings(want_beside, got);
    }
    const with_dot = try std.fmt.allocPrint(a, "{s}/.", .{f.model_dir});
    defer a.free(with_dot);
    {
        const got = (try pack_fs.resolveDraftModelDir(a, with_dot, "DFLASH2")).?;
        defer a.free(got);
        try testing.expectEqualStrings(want_beside, got);
    }

    // Explicit relative path with `/` never falls back to beside.
    {
        const got = (try pack_fs.resolveDraftModelDir(a, f.model_dir, "./DFLASH2")).?;
        defer a.free(got);
        try testing.expectEqualStrings(want_inside, got);
    }

    // A non-directory entry inside model_dir wins over beside so broken entries fail closed.
    try f.write("model/DFLASH2", "not-a-dir");
    {
        const got = (try pack_fs.resolveDraftModelDir(a, f.model_dir, "DFLASH2")).?;
        defer a.free(got);
        try testing.expectEqualStrings(want_inside, got);
    }
}

test "pack_fs: a linked PLE table folder is followed beside the model and refused inside it" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.tmp.dir.createDirPath(io, "disk2/real");
    try f.write("disk2/real/marker", "linked");

    try f.tmp.dir.symLink(io, "disk2/real", "TABLE", .{});
    try expectPleTable(f.model_dir, "TABLE", "linked");

    try f.tmp.dir.symLink(io, "disk2/gone", "DANGLING", .{});
    try testing.expectError(error.NotDir, pack_fs.openPleTable(a, f.model_dir, "DANGLING"));

    try f.tmp.dir.symLink(io, "../disk2/real", "model/TABLE", .{});
    try testing.expectError(error.IsSymlink, pack_fs.openPleTable(a, f.model_dir, "TABLE"));
}

test "pack_fs: a name that is not one plain name is refused everywhere" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.write("secret", "outside");
    var pack = try pack_fs.ModelPack.open(a, f.model_dir);
    defer pack.deinit();

    for ([_][]const u8{ "../secret", "/etc/hosts", "a/b", "a\\b", "..", ".", "" }) |name| {
        try testing.expectError(error.PathEscape, pack.readOptional(a, name, 64));
        try testing.expectError(error.PathEscape, pack_fs.openPleTable(a, f.model_dir, name));

        const cfg = try std.fmt.allocPrint(a,
            \\{{"model_type":"qwen4_moe","vocab_size":8,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":1,
            \\"ple_ngram_table":{{"dir":{f}}}}}
        , .{std.json.fmt(name, .{})});
        defer a.free(cfg);
        if (name.len == 0) {
            _ = try qwen4.config.parseConfigJson(a, cfg);
        } else {
            try testing.expectError(error.ConfigRefused, qwen4.config.parseConfigJson(a, cfg));
        }
    }

    try f.write("model/model.safetensors.index.json", "{\"weight_map\":{\"x\":\"../secret\"}}");
    try testing.expectError(error.UnsafeShardName, loader.indexCheckpointDir(a, f.model_dir));
}

test "pack_fs: ple_ngram_table.repo requires a safe owner/repo id" {
    for ([_][]const u8{ "OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4", "org/NGRAM-TABLE", "a.b_c-1/d.e_f-2" }) |ok_repo| {
        const cfg_json = try std.fmt.allocPrint(a,
            \\{{"model_type":"qwen4_moe","vocab_size":8,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":1,
            \\"ple_ngram_table":{{"dir":"NGRAM-TABLE","repo":{f}}}}}
        , .{std.json.fmt(ok_repo, .{})});
        defer a.free(cfg_json);
        const parsed = try qwen4.config.parseConfigJson(a, cfg_json);
        try testing.expectEqualStrings(ok_repo, parsed.pleTableRepo().?);
    }

    for ([_][]const u8{ "", "null" }) |empty_case| {
        const val = if (std.mem.eql(u8, empty_case, "null")) "null" else "\"\"";
        const cfg_json = try std.fmt.allocPrint(a,
            \\{{"model_type":"qwen4_moe","vocab_size":8,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":1,
            \\"ple_ngram_table":{{"dir":"NGRAM-TABLE","repo":{s}}}}}
        , .{val});
        defer a.free(cfg_json);
        const parsed = try qwen4.config.parseConfigJson(a, cfg_json);
        try testing.expect(parsed.pleTableRepo() == null);
    }

    for ([_][]const u8{
        "no-slash",
        "/leading",
        "trailing/",
        "a/b/c",
        "../secret",
        "org/../secret",
        "org/.",
        "./repo",
        "org/bad repo",
        "org/bad\nrepo",
        "org\\repo",
        "org/bad;rm",
    }) |bad_repo| {
        const cfg_json = try std.fmt.allocPrint(a,
            \\{{"model_type":"qwen4_moe","vocab_size":8,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":1,
            \\"ple_ngram_table":{{"dir":"NGRAM-TABLE","repo":{f}}}}}
        , .{std.json.fmt(bad_repo, .{})});
        defer a.free(cfg_json);
        var pr: qwen4.config.ParseRefusal = .{};
        try testing.expectError(error.ConfigRefused, qwen4.config.parseConfigJsonWithRefusal(a, cfg_json, &pr));
        try testing.expect(std.mem.indexOf(u8, pr.slice(), "ple_ngram_table.repo") != null);
    }

    const non_str =
        \\{"model_type":"qwen4_moe","vocab_size":8,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":1,
        \\"ple_ngram_table":{"dir":"NGRAM-TABLE","repo":123}}
    ;
    var pr_non_str: qwen4.config.ParseRefusal = .{};
    try testing.expectError(error.ConfigRefused, qwen4.config.parseConfigJsonWithRefusal(a, non_str, &pr_non_str));
    try testing.expect(std.mem.indexOf(u8, pr_non_str.slice(), "ple_ngram_table.repo") != null);
}

test "pack_fs: a shard may be a link, as in a Hugging Face snapshot" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.tmp.dir.createDirPath(io, "blobs");
    try writeShard(f.tmp.dir, "blobs/abc");
    try f.tmp.dir.symLink(io, "../blobs/abc", "model/model.safetensors", .{});

    try testing.expect(try loader.probeSafetensorsWeights(a, f.model_dir));
    var idx = try loader.indexCheckpointDir(a, f.model_dir);
    defer idx.deinit();
    var value: [4]u8 = undefined;
    const rec = idx.get("x").?;
    try idx.readShard(rec.shard_index, rec.file_offset, &value);
    try testing.expectError(error.ShardReadFailed, idx.readShard(rec.shard_index, rec.file_offset + 1, &value));
    try testing.expectError(error.ShardOpenFailed, idx.readShard(1, 0, &value));
}

test "#344: a shard that was replaced or rewritten after it was indexed is refused" {
    for ([_]enum { replaced, rewritten }{ .replaced, .rewritten }) |change| {
        errdefer std.debug.print("{t}\n", .{change});
        var f = try Fixture.init();
        defer f.deinit();
        try writeShard(f.tmp.dir, "model/model.safetensors");
        var idx = try loader.indexCheckpointDir(a, f.model_dir);
        defer idx.deinit();
        const rec = idx.get("x").?;
        var value: [4]u8 = undefined;
        try idx.readShard(rec.shard_index, rec.file_offset, &value);
        var open_before = try qwen4.metal_weights.ShardFileCache.init(a, &idx);
        defer open_before.deinit();
        try open_before.readExactAt(rec.shard_index, rec.file_offset, &value);

        // The new file has the same header and size. The time tells them apart, so let the clock move.
        _ = usleep(20_000);
        switch (change) {
            .replaced => {
                try writeShard(f.tmp.dir, "model/download");
                const old = try std.fs.path.joinZ(a, &.{ f.model_dir, "download" });
                defer a.free(old);
                const new = try std.fs.path.joinZ(a, &.{ f.model_dir, "model.safetensors" });
                defer a.free(new);
                try testing.expectEqual(@as(c_int, 0), rename(old.ptr, new.ptr));
                // A file that is already open is still the indexed one.
                try open_before.readExactAt(rec.shard_index, rec.file_offset, &value);
                try open_before.finish();
            },
            .rewritten => {
                try writeShard(f.tmp.dir, "model/model.safetensors");
                try open_before.readExactAt(rec.shard_index, rec.file_offset, &value);
                try testing.expectError(error.WeightFileChanged, open_before.finish());
                // A read that fails names the change as its cause.
                try testing.expectError(error.WeightFileChanged, open_before.readExactAt(rec.shard_index, rec.file_offset + 1, &value));
            },
        }
        try testing.expectError(error.WeightFileChanged, idx.readShard(rec.shard_index, rec.file_offset, &value));
        var open_after = try qwen4.metal_weights.ShardFileCache.init(a, &idx);
        defer open_after.deinit();
        try testing.expectError(error.WeightFileChanged, open_after.readExactAt(rec.shard_index, rec.file_offset, &value));
        try testing.expectError(error.WeightFileChanged, qwen4.ple_storage.PleFileStore.open(a, &idx, &.{rec.shard_index}));
    }
}

test "#344: every ShardFileCache in src is finished" {
    var src = try std.Io.Dir.cwd().openDir(io, "src", .{ .iterate = true });
    defer src.close(io);
    var walker = try src.walk(a);
    defer walker.deinit();
    var caches: usize = 0;
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const source = try src.readFileAlloc(io, entry.path, a, .limited(16 * 1024 * 1024));
        defer a.free(source);
        errdefer std.debug.print("src/{s}\n", .{entry.path});
        const made = std.mem.count(u8, source, "ShardFileCache.init(");
        try testing.expectEqual(made, std.mem.count(u8, source, "try shard_cache.finish();") + std.mem.count(u8, source, "try cache.finish();"));
        caches += made;
    }
    try testing.expect(caches > 0);
}

test "#44: a shard that is shorter than its header says is refused at index time" {
    var f = try Fixture.init();
    defer f.deinit();
    const cases = [_]struct { len: u64, want: ?anyerror }{
        .{ .len = 8 + EMPTY_HEADER.len + 4, .want = null },
        .{ .len = 8 + EMPTY_HEADER.len + 3, .want = error.TensorOutsideFile },
        .{ .len = 8 + EMPTY_HEADER.len, .want = error.TensorOutsideFile },
        .{ .len = 8 + EMPTY_HEADER.len - 1, .want = error.TruncatedHeader },
        .{ .len = 7, .want = error.TruncatedHeader },
        .{ .len = 0, .want = error.TruncatedHeader },
    };
    for (cases) |c| {
        try writeShard(f.tmp.dir, "model/model.safetensors");
        var file = try f.tmp.dir.openFile(io, "model/model.safetensors", .{ .mode = .read_write });
        try file.setLength(io, c.len);
        file.close(io);
        errdefer std.debug.print("length {d}\n", .{c.len});
        if (c.want) |want| {
            try testing.expectError(want, loader.indexCheckpointDir(a, f.model_dir));
        } else {
            var idx = try loader.indexCheckpointDir(a, f.model_dir);
            idx.deinit();
        }
    }
}

test "#45: an unreadable file is refused, not treated as missing" {
    if (geteuid() == 0) return error.SkipZigTest; // root reads everything
    var f = try Fixture.init();
    defer f.deinit();
    // Not a served config: only the norm convention is read.
    const norm_cfg: qwen4.config.Config = .{ .norm_convention = .unknown };

    // Missing files are still "missing".
    try testing.expect(!try loader.probeSafetensorsWeights(a, f.model_dir));
    try testing.expect(!try qwen4.gguf_weights.probeGgufWeights(a, f.model_dir));
    try testing.expect((try qwen4.config.loadQuantConfigFromDir(a, f.model_dir)) == null);
    try testing.expectError(error.NoSafetensorsFound, loader.indexCheckpointDir(a, f.model_dir));

    try f.write("model/config.json", "{}");
    try f.setMode("model/config.json", 0);
    try testing.expectError(error.ConfigReadFailed, qwen4.config.loadQuantConfigFromDir(a, f.model_dir));

    try writeShard(f.tmp.dir, "model/model.safetensors");
    try f.write("model/model.safetensors.index.json", "{\"weight_map\":{\"x\":\"model.safetensors\"}}");
    try f.setMode("model/model.safetensors.index.json", 0);
    try testing.expectError(error.WeightsUnreadable, loader.probeSafetensorsWeights(a, f.model_dir));
    try testing.expectError(error.IndexFileReadFailed, loader.indexCheckpointDir(a, f.model_dir));
    try f.setMode("model/model.safetensors.index.json", 0o644);

    // The norm probe reads the shard after the index was built.
    var idx = try loader.indexCheckpointDir(a, f.model_dir);
    defer idx.deinit();
    const norm_name = "m.layers.0.attn_hyper_connection.hc_norm.weight";
    try idx.tensors.put(a, norm_name, idx.get("x").?);
    try testing.expectEqual(qwen4.config.NormConvention.delta, try qwen4.model_weights.resolveNormConvention(&idx, "m", norm_cfg));
    try f.setMode("model/model.safetensors", 0);
    try testing.expectError(error.ShardOpenFailed, qwen4.model_weights.resolveNormConvention(&idx, "m", norm_cfg));
    try testing.expectError(error.ShardReadFailed, loader.indexCheckpointDir(a, f.model_dir));

    try f.setMode("model", 0);
    defer f.setMode("model", 0o755) catch {};
    try testing.expectError(error.WeightsUnreadable, loader.probeSafetensorsWeights(a, f.model_dir));
    try testing.expectError(error.WeightsUnreadable, qwen4.gguf_weights.probeGgufWeights(a, f.model_dir));
}

test "#403: the refusal of an incomplete folder names the folder, the missing file and the count" {
    var f = try Fixture.init();
    defer f.deinit();
    const expectRefusal = struct {
        fn run(dir: []const u8, want: anyerror, comptime text: []const u8) !void {
            var r: qwen4.metal_weights.Refusal = .{};
            try testing.expectError(want, loader.indexCheckpointDirWithRefusal(a, dir, &r));
            const want_text = try std.fmt.allocPrint(a, text, .{dir});
            defer a.free(want_text);
            try testing.expectEqualStrings(want_text, r.slice());
        }
    }.run;

    // The files are there, but the index is not.
    try writeShard(f.tmp.dir, "model/1.safetensors");
    try expectRefusal(f.model_dir, error.NoSafetensorsFound, loader.NO_WEIGHTS);

    // A folder in the place of a file cannot be read by any user. It counts as there.
    try f.tmp.dir.createDirPath(io, "model/3.safetensors");
    try f.write("model/model.safetensors.index.json",
        \\{"weight_map":{"x":"1.safetensors","y":"2.safetensors","z":"3.safetensors","w":"4.safetensors"}}
    );
    try expectRefusal(f.model_dir, error.WeightFileMissing, "'{s}' is incomplete: 2.safetensors is missing (2 of 4 weight files are there); run the download again");

    try f.write("model/model.safetensors.index.json",
        \\{"weight_map":{"z":"3.safetensors","y":"2.safetensors"}}
    );
    try expectRefusal(f.model_dir, error.ShardReadFailed, "'{s}/3.safetensors' cannot be read: NotRegular");

    try f.write("model/2.safetensors", "short");
    try f.write("model/model.safetensors.index.json",
        \\{"weight_map":{"y":"2.safetensors"}}
    );
    try expectRefusal(f.model_dir, error.TruncatedHeader, "'{s}/2.safetensors' is not a valid SafeTensors file: TruncatedHeader");
}

test "#45: a folder in place of an optional file is refused, not treated as missing" {
    const readMask = struct {
        fn run(dir: []const u8) !void {
            var why: qwen4.config.ParseRefusal = .{};
            var mask = try qwen4.suppress.buildSuppressMaskFromModelDir(a, dir, "{}", &.{}, 8, false, true, &why);
            if (mask) |*m| m.deinit(a);
        }
    }.run;
    const openEngine = struct {
        fn run(dir: []const u8) !void {
            var eng = try qwen4.engine.Engine.openFromDir(a, .{ .model_dir = dir });
            eng.close();
        }
    }.run;
    const readDrafter = struct {
        fn run(dir: []const u8) !void {
            var pack = try qwen4.drafter_dflash2.openDrafterPack(a, dir, null);
            defer pack.deinit();
            _ = try qwen4.drafter_dflash2.readDrafterConfig(a, &pack, null);
        }
    }.run;
    const cases = [_]struct { name: []const u8, read: *const fn ([]const u8) anyerror!void, want: anyerror }{
        .{ .name = "tokenizer.json", .read = readMask, .want = error.TokenizerReadFailed },
        .{ .name = "tiktoken.model", .read = readMask, .want = error.TokenizerReadFailed },
        .{ .name = "chat_template.jinja", .read = readMask, .want = error.ChatTemplateReadFailed },
        .{ .name = "tokenizer_config.json", .read = readMask, .want = error.TokenizerConfigReadFailed },
        .{ .name = "generation_config.json", .read = openEngine, .want = error.ConfigReadFailed },
        .{ .name = "config.json", .read = openEngine, .want = error.ConfigReadFailed },
        .{ .name = "config.json", .read = readDrafter, .want = error.DFlash2ReadFailed },
    };
    for (cases) |c| {
        var f = try Fixture.init();
        defer f.deinit();
        if (!std.mem.eql(u8, c.name, "config.json")) {
            try f.write("model/config.json", "{\"model_type\":\"qwen4_moe\",\"vocab_size\":8,\"hidden_size\":8,\"num_hidden_layers\":1,\"num_attention_heads\":1}");
        }
        const path = try std.fs.path.join(a, &.{ "model", c.name });
        defer a.free(path);
        try f.tmp.dir.createDirPath(io, path);
        errdefer std.debug.print("{s}\n", .{c.name});
        try testing.expectError(c.want, c.read(f.model_dir));
    }

    // The same for the folders themselves.
    var f = try Fixture.init();
    defer f.deinit();
    try testing.expectError(error.DFlash2ConfigNotFound, readDrafter(f.model_dir));
    try f.write("TABLE", "a file");
    try testing.expectError(error.NotDir, pack_fs.openPleTable(a, f.model_dir, "TABLE"));
    const file_path = try std.fs.path.join(a, &.{ std.fs.path.dirname(f.model_dir).?, "TABLE" });
    defer a.free(file_path);
    try testing.expectError(error.DFlash2ReadFailed, readDrafter(file_path));
}

test "pack_fs: listBySuffix lists files and links, sorted, but no folders" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.write("blob", "x");
    try f.tmp.dir.symLink(io, "../blob", "model/b.gguf", .{});
    try f.write("model/a.gguf", "x");
    try f.write("model/a.gguf.part", "x");
    try f.tmp.dir.createDirPath(io, "model/c.gguf");
    var pack = try pack_fs.ModelPack.open(a, f.model_dir);
    defer pack.deinit();
    const names = try pack.listBySuffix(a, ".gguf");
    defer pack_fs.freeNames(a, names);
    try testing.expectEqual(@as(usize, 2), names.len);
    try testing.expectEqualStrings("a.gguf", names[0]);
    try testing.expectEqualStrings("b.gguf", names[1]);
}

test "#45: a link whose target is gone is refused, not treated as missing" {
    for ([_][]const u8{ "model.safetensors", "model.safetensors.index.json" }) |name| {
        var f = try Fixture.init();
        defer f.deinit();
        const link = try std.fs.path.join(a, &.{ "model", name });
        defer a.free(link);
        try f.tmp.dir.symLink(io, "../blobs/gone", link, .{});
        var pack = try pack_fs.ModelPack.open(a, f.model_dir);
        defer pack.deinit();
        try testing.expectError(error.NotRegular, pack.exists(name));
        try testing.expectError(error.NotRegular, pack.readOptional(a, name, 64));
        try testing.expectError(error.WeightsUnreadable, loader.probeSafetensorsWeights(a, f.model_dir));
    }
}

const RAW_FILE_CALLS = [_][]const u8{
    "Dir.cwd()",
    "openFile(",
    "openDir(",
    "openFileAbsolute(",
    "openDirAbsolute(",
    "readFileAlloc(",
    ".access(",
    "std.c.open",
    "std.posix.open",
    "std.c.fopen",
    "std.os.linux.open",
    "extern \"c\" fn open",
    "statFile(",
    "fstatat",
    "@cImport",
    ".readFile(",
    ".readLink(",
    "std.c.stat",
    "pread(",
    ".posix.open",
    "@import(\"fsopen\")",
};

fn findRawFileCall(source: []const u8) ?[]const u8 {
    for (RAW_FILE_CALLS) |call| {
        if (std.mem.indexOf(u8, source, call) != null) return call;
    }
    return null;
}

test "only src/shared/pack_fs.zig opens files" {
    try testing.expect(findRawFileCall("const f = std.Io.Dir.cwd().openFile(io, p, .{});") != null);
    for ([_][]const u8{
        "_ = try dir.statFile(io, p, .{});",
        "_ = std.c.fstatat(fd, p, &st, 0);",
        "extern \"c\" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;",
        "const fd = std.os.linux.open(p, .{}, 0);",
        "const c = @cImport(@cInclude(\"stdio.h\"));",
        "_ = try dir.readFile(io, p, &buf);",
        "_ = try dir.readLink(io, p, &buf);",
        "_ = std.c.stat(p, &st);",
        "const n = std.c.pread(fd, &buf, buf.len, 0);",
        "const fd = try @import(\"std\").posix.open(p, .{}, 0);",
    }) |line| try testing.expect(findRawFileCall(line) != null);
    try testing.expect(findRawFileCall("var shard = try idx.openShard(0);") == null);

    var src = try std.Io.Dir.cwd().openDir(io, "src", .{ .iterate = true });
    defer src.close(io);
    var walker = try src.walk(a);
    defer walker.deinit();
    var checked: usize = 0;
    var owner_seen = false;
    var bad: usize = 0;
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const source = try src.readFileAlloc(io, entry.path, a, .limited(16 * 1024 * 1024));
        defer a.free(source);
        const call = findRawFileCall(source);
        if (std.mem.eql(u8, entry.path, "shared/pack_fs.zig")) {
            owner_seen = call != null;
            continue;
        }
        checked += 1;
        if (call) |c| {
            std.debug.print("src/{s} uses '{s}'. Open files through src/shared/pack_fs.zig.\n", .{ entry.path, c });
            bad += 1;
        }
    }
    try testing.expect(owner_seen);
    try testing.expect(checked > 20);
    try testing.expectEqual(@as(usize, 0), bad);
}
