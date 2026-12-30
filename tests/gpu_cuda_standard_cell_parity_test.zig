// SPDX-License-Identifier: Apache-2.0
//! NVIDIA CUDA Blackwell canonical 16K/1024 standard-cell Basalt v0.11.0 parity gate (`p01`, `p14`,
//! `p21` = 3,072 generated tokens with MTP speculative decoding enabled).
//!
//! Separate build step (`zig build gpu-cuda-standard-cell-parity` / `-compile`) so normal test
//! suites do not require external prompt token files and no prompt/token IDs are committed to the
//! repository. Fails closed when either `QWEN4_CUDA_MODEL_DIR` or `QWEN4_CUDA_STANDARD_CELL_IDS_DIR`
//! is unset or empty.

const std = @import("std");
const qwen4 = @import("qwen4");

const vt = qwen4.vtable;
const entry = qwen4.engine_entry;
const Span = vt.Span(u32);
const io = std.Io.Threaded.global_single_threaded.io();

const MAX_OUT_TOKS: usize = 1024;

const BasaltStandardCellRef = struct {
    name: []const u8,
    prompt_tokens: usize,
    ids_sha256_hex: *const [64]u8,
};

/// Committed Basalt v0.11.0 (`--prefill 2048 --kv int8 --spec 6 --greedy --ple-io ram`)
/// SHA-256 digests of the 1,024 comma-joined generated token IDs for the three 16K/1024 prompts.
const BASALT_STANDARD_CELL_REFS = [_]BasaltStandardCellRef{
    .{
        .name = "p01",
        .prompt_tokens = 17711,
        .ids_sha256_hex = "8d30512e4908ad4f22e8b1e1dc13089f692ff097f3f2174ac4f46089694dbd25",
    },
    .{
        .name = "p14",
        .prompt_tokens = 17773,
        .ids_sha256_hex = "bcc828607b65777ee01c32903a73cf612dd96f69486f3409efc65b268f00c18d",
    },
    .{
        .name = "p21",
        .prompt_tokens = 17756,
        .ids_sha256_hex = "639ab65b756354efa5d8a3dd5cffc56552b8c4e4cc5b195f732ad295ba76a4f6",
    },
};

fn parseCommaTokenIds(alloc: std.mem.Allocator, text: []const u8) ![]u32 {
    var list: std.ArrayListUnmanaged(u32) = .empty;
    errdefer list.deinit(alloc);
    var it = std.mem.tokenizeAny(u8, text, ", \t\r\n");
    while (it.next()) |tok| {
        try list.append(alloc, try std.fmt.parseInt(u32, tok, 10));
    }
    return list.toOwnedSlice(alloc);
}

fn sha256CommaTokenIds(toks: []const u32) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [32]u8 = undefined;
    for (toks, 0..) |t, i| {
        if (i > 0) h.update(",");
        const s = std.fmt.bufPrint(&buf, "{d}", .{t}) catch unreachable;
        h.update(s);
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

const Answer = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    toks: [MAX_OUT_TOKS]u32 = @splat(0),
    len: usize = 0,
    done: bool = false,
    verdict_ok: bool = false,
    drafted: u64 = 0,
    accepted: u64 = 0,

    fn onEvent(ctx: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
        const self: *Answer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (ev.kind) {
            .tokens => {
                const ts = ev.tokensSlice();
                for (ts) |t| {
                    if (self.len < self.toks.len) self.toks[self.len] = t;
                    self.len += 1;
                }
            },
            .finished => {
                self.done = true;
                self.verdict_ok = ev.verdict.isOk();
                if (ev.has_stats != 0) {
                    self.drafted = ev.stats.drafted;
                    self.accepted = ev.stats.accepted;
                }
                self.cond.broadcast(io);
            },
            else => {},
        }
        return .go;
    }

    fn wait(self: *Answer) void {
        self.mu.lockUncancelable(io);
        while (!self.done) self.cond.waitUncancelable(io, &self.mu);
        self.mu.unlock(io);
    }

    fn slice(self: *const Answer) []const u32 {
        return self.toks[0..@min(self.len, self.toks.len)];
    }
};

fn requireEnv(name: [:0]const u8, help: []const u8, comptime err_val: anytype) ![]const u8 {
    const raw = std.c.getenv(name) orelse {
        std.debug.print("gpu-cuda-standard-cell-parity: {s}\n", .{help});
        return err_val;
    };
    const s = std.mem.span(raw);
    if (s.len == 0) {
        std.debug.print("gpu-cuda-standard-cell-parity: {s}\n", .{help});
        return err_val;
    }
    return s;
}

test "cuda standard-cell 16K/1024 parity: p01/p14/p21 (3,072 tokens) match Basalt v0.11.0 with MTP" {
    const alloc = std.testing.allocator;
    const model_dir = try requireEnv(
        "QWEN4_CUDA_MODEL_DIR",
        "set QWEN4_CUDA_MODEL_DIR to a Qwen4 35B-A3B .basalt directory",
        error.MissingCudaModelDir,
    );
    const ids_dir = try requireEnv(
        "QWEN4_CUDA_STANDARD_CELL_IDS_DIR",
        "set QWEN4_CUDA_STANDARD_CELL_IDS_DIR to the directory containing p01.ids, p14.ids, p21.ids",
        error.MissingStandardCellIdsDir,
    );

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: vt.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };

    const eng = entry.loadEngineV2();
    var info: entry.Info = .{};
    var v: entry.Verdict = .{};
    const eh = eng.open.?(&.{
        .model_dir = vt.Str.of(model_dir),
        .model_type = vt.Str.of("qwen4_moe"),
        .config_json = .{},
        .context = 32768,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = vt.Str.of("{\"route\":\"cuda\",\"prefill_chunk\":2048}"),
        .host = &host,
    }, &info, &v) orelse {
        std.debug.print("gpu-cuda-standard-cell-parity: open refused: {s}\n", .{v.whySlice()});
        return error.OpenRefused;
    };
    defer eng.close.?(eh);

    var req_id: u64 = 1;
    for (BASALT_STANDARD_CELL_REFS) |ref| {
        var fname_buf: [64]u8 = undefined;
        const fname = try std.fmt.bufPrint(&fname_buf, "{s}.ids", .{ref.name});
        const fpath = try std.fs.path.join(alloc, &.{ ids_dir, fname });
        defer alloc.free(fpath);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, fpath, alloc, .limited(8 * 1024 * 1024));
        defer alloc.free(raw);
        const prompt_ids = try parseCommaTokenIds(alloc, raw);
        defer alloc.free(prompt_ids);
        try std.testing.expectEqual(ref.prompt_tokens, prompt_ids.len);

        var ans: Answer = .{};
        const sv = eng.submit.?(eh, req_id, &.{
            .prompt = Span.of(prompt_ids),
            .max_tokens = MAX_OUT_TOKS,
            .no_drafts = false,
            .logprobs = 0,
            .eos = Span.of(&.{}),
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .top_k = 1, .top_p = 1.0, .seed = 1234, .seeded = true },
        }, .{ .ctx = @ptrCast(&ans), .event = Answer.onEvent });
        try std.testing.expect(sv.isOk());
        req_id += 1;

        ans.wait();
        try std.testing.expect(ans.verdict_ok);
        try std.testing.expectEqual(@as(usize, MAX_OUT_TOKS), ans.len);
        try std.testing.expect(ans.drafted > 0);
        const got_sha = sha256CommaTokenIds(ans.slice());
        try std.testing.expectEqualStrings(ref.ids_sha256_hex, &got_sha);
    }
}
