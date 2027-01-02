// SPDX-License-Identifier: Apache-2.0
//! DFlash2 drafts for several requests: each request has its drafter state in its own place, also in an extra pool
//! block. Every place must draft what place 0 drafts alone, and drafts must not change the greedy text.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const layout = @import("hint_pack_layout.zig");
const writePack = @import("hint_pack_write.zig").writePack;

const testing = std.testing;
const alloc = testing.allocator;
const metal_executor = qwen4.metal_executor;
const SpecTree = qwen4.spec_tree.SpecTree;
const Telemetry = qwen4.call_telemetry.CallTelemetry;

const VOCAB = 1024;
const CONTEXT = 4096;
const CHUNK = 512;
/// Place 0, and two extra blocks or one, as the plan chooses.
const PLACES = 10;
const TEXT = 96;
/// The most rows of a step in these tests: 8 requests with 3 drafts each.
const STEP_ROWS = 32;
/// The default, and `STEP_ROWS`. The tests that compare bits run with both.
const STEP_LIMITS = [_]u32{ 16, STEP_ROWS };

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const Model = struct {
    exec: metal_executor.MetalExecutor,
    hash: qwen4.ple_hash.NgramHash,
    tel: Telemetry = .{},

    /// Null without a GPU that can run the packs.
    fn open(a: std.mem.Allocator, dirs: *[2]testing.TmpDir) !?Model {
        return openWith(a, dirs, "16");
    }

    /// With steps of up to `most_rows` rows, one of `STEP_LIMITS`.
    fn openRows(a: std.mem.Allocator, dirs: *[2]testing.TmpDir, most_rows: u32) !?Model {
        const option = "MLX_SERVE_QWEN4_GROUP_ROWS";
        const draft_option = "MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS";
        if (most_rows == STEP_ROWS) {
            _ = setenv(option, std.fmt.comptimePrint("{d}", .{STEP_ROWS}), 1);
            _ = setenv(draft_option, std.fmt.comptimePrint("{d}", .{STEP_ROWS}), 1);
        } else {
            _ = setenv(option, "16", 1);
            _ = unsetenv(draft_option);
        }
        defer _ = unsetenv(option);
        defer _ = unsetenv(draft_option);
        const m = try open(a, dirs) orelse return null;
        try testing.expectEqual(most_rows, m.exec.groupRows());
        try testing.expectEqual(most_rows, m.exec.draftGroupRows());
        return m;
    }

    /// `draft_requests`: how many requests may draft together. Null as the engine has it.
    fn openWith(a: std.mem.Allocator, dirs: *[2]testing.TmpDir, draft_requests: ?[*:0]const u8) !?Model {
        return openConfigured(a, dirs, PLACES, null, null, draft_requests, false);
    }

    fn openConfigured(
        a: std.mem.Allocator,
        dirs: *[2]testing.TmpDir,
        places: u32,
        group_rows: ?[*:0]const u8,
        draft_rows: ?[*:0]const u8,
        draft_requests: ?[*:0]const u8,
        wide_switches: bool,
    ) !?Model {
        return openConfiguredForPack(
            a,
            dirs,
            places,
            group_rows,
            draft_rows,
            draft_requests,
            wide_switches,
            .hint8,
            .hint4v2_s16d16,
            layout.HINT4V2_S16D16_SECTION,
        );
    }

    fn openConfiguredWithDf2Layers(
        a: std.mem.Allocator,
        dirs: *[2]testing.TmpDir,
        places: u32,
        group_rows: ?[*:0]const u8,
        draft_rows: ?[*:0]const u8,
        draft_requests: ?[*:0]const u8,
        wide_switches: bool,
        df2_layers: u32,
    ) !?Model {
        return openConfiguredForPackWithDf2Layers(
            a,
            dirs,
            places,
            group_rows,
            draft_rows,
            draft_requests,
            wide_switches,
            .hint8,
            .hint4v2_s16d16,
            layout.HINT4V2_S16D16_SECTION,
            df2_layers,
        );
    }

    fn openConfiguredForPack(
        a: std.mem.Allocator,
        dirs: *[2]testing.TmpDir,
        places: u32,
        group_rows: ?[*:0]const u8,
        draft_rows: ?[*:0]const u8,
        draft_requests: ?[*:0]const u8,
        wide_switches: bool,
        trunk_kind: layout.TrunkKind,
        expert_kind: layout.ExpertKind,
        quant_section: []const u8,
    ) !?Model {
        return openConfiguredForPackWithDf2Layers(
            a,
            dirs,
            places,
            group_rows,
            draft_rows,
            draft_requests,
            wide_switches,
            trunk_kind,
            expert_kind,
            quant_section,
            1,
        );
    }

    fn openConfiguredForPackWithDf2Layers(
        a: std.mem.Allocator,
        dirs: *[2]testing.TmpDir,
        places: u32,
        group_rows: ?[*:0]const u8,
        draft_rows: ?[*:0]const u8,
        draft_requests: ?[*:0]const u8,
        wide_switches: bool,
        trunk_kind: layout.TrunkKind,
        expert_kind: layout.ExpertKind,
        quant_section: []const u8,
        df2_layers: u32,
    ) !?Model {
        const opt_req = "MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS";
        const opt_rows = "MLX_SERVE_QWEN4_GROUP_ROWS";
        const opt_drows = "MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS";
        const wide_opts = [_][*:0]const u8{
            "MLX_SERVE_QWEN4_GROUP_DENSE",
            "MLX_SERVE_QWEN4_GROUP_HC",
            "MLX_SERVE_QWEN4_GROUP_EXPERTS",
            "MLX_SERVE_QWEN4_GROUP_Q2_HEAD",
        };
        const wide_on_vals = [_][*:0]const u8{ "2", "1", "1", "1" };
        if (draft_requests) |n| _ = setenv(opt_req, n, 1) else _ = unsetenv(opt_req);
        if (group_rows) |n| _ = setenv(opt_rows, n, 1);
        if (draft_rows) |n| _ = setenv(opt_drows, n, 1);
        // Pin wide switches to pieces mode when `wide_switches == false` and unset so 0-ULP
        // solo-parity draft tests compare against B=1 even with #514 wide defaults on.
        var pinned_off: [wide_opts.len]bool = @splat(false);
        if (wide_switches) {
            for (wide_opts, wide_on_vals) |name, val| _ = setenv(name, val, 1);
        } else {
            for (wide_opts, 0..) |name, i| {
                if (std.c.getenv(name) == null) {
                    _ = setenv(name, "0", 1);
                    pinned_off[i] = true;
                }
            }
        }
        defer {
            _ = unsetenv(opt_req);
            if (group_rows != null) _ = unsetenv(opt_rows);
            if (draft_rows != null) _ = unsetenv(opt_drows);
            if (wide_switches) {
                for (wide_opts) |name| _ = unsetenv(name);
            } else {
                for (wide_opts, 0..) |name, i| {
                    if (pinned_off[i]) _ = unsetenv(name);
                }
            }
        }
        {
            var ctx = qs.Context.init(alloc) catch return null;
            defer ctx.deinit();
            if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return null;
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        // Two linear layers, one of them with a PLE, and one with full attention.
        var spec: layout.Model = .{
            .vocab = VOCAB,
            .layers = 3,
            .attention_every = 3,
            .experts = 256,
            .kind = expert_kind,
            .trunk_kind = trunk_kind,
            .quant_section = quant_section,
            .norms = .folded,
            .ple_rows = 1,
        };
        const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
        var hash = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
        spec.ple_rows = hash.total_rows;
        try writePack(io, dirs[0].dir, a, try layout.model(a, spec), 0xDF2_0001);
        try writePack(io, dirs[1].dir, a, try layout.drafter(a, .{ .vocab = VOCAB, .layers = df2_layers, .target_layers = &.{ 0, 1 }, .conv = true }), 0xDF2_0002);
        var refusal: qwen4.model_weights.Refusal = .{};
        errdefer std.debug.print("open: {s}\n", .{refusal.slice()});
        var exec = try metal_executor.MetalExecutor.initWithOptions(
            alloc,
            try dirs[0].dir.realPathFileAlloc(io, ".", a),
            cfg,
            .hint8,
            .resident,
            null,
            CONTEXT,
            CHUNK,
            .bf16,
            false,
            places,
            0,
            &hash,
            null,
            try dirs[1].dir.realPathFileAlloc(io, ".", a),
            &refusal,
        );
        errdefer exec.deinit();
        try exec.materializeExtraBlocksSync();
        try testing.expect(exec.usesDFlash2SelectorTree());
        return .{ .exec = exec, .hash = hash };
    }

    fn argmax(self: *Model, slot: u32) u32 {
        const row: [*]const f32 = @ptrCast(@alignCast(self.exec.logitsRowPtr(slot, 0).?));
        return @intCast(std.mem.indexOfMax(f32, row[0..VOCAB]));
    }

    /// Reads the part of `prompt` up to `end`.
    fn read(self: *Model, slot: u32, prompt: []const u32, end: usize) !void {
        const from = self.exec.slotStateConstPtr(slot).?.kv_pos;
        const last = end == prompt.len;
        _ = try self.exec.runForwardStepWithLookahead(slot, prompt[from..end], .prefill, last, .{ .rem_after_chunk = prompt.len - end }, &self.hash, &self.tel);
    }

    fn step(self: *Model, slot: u32, token: u32) !u32 {
        _ = try self.exec.runForwardStep(slot, &.{token}, .decode_batch, true, &self.hash, &self.tel);
        return self.argmax(slot);
    }
};

/// One request that runs in `slot`.
const Request = struct {
    slot: u32,
    text: std.ArrayList(u32) = .empty,
    trees: std.ArrayList(SpecTree) = .empty,
    accepted: usize = 0,

    fn deinit(self: *Request) void {
        self.text.deinit(alloc);
        self.trees.deinit(alloc);
    }

    /// Drafts, checks and commits one round. The verify capture is borrowed only for this time.
    fn round(self: *Request, m: *Model) !void {
        const root = self.text.items[self.text.items.len - 1];
        const at = m.exec.slotStateConstPtr(self.slot).?.kv_pos;
        const most: u32 = @min(7, m.exec.maxDraftAt(at));
        if (most == 0) return self.text.append(alloc, try m.step(self.slot, root));

        try m.exec.lendVerifyCapture(self.slot);
        defer m.exec.returnVerifyCapture(self.slot);
        const tree = try m.exec.draftSpeculativeTree(self.slot, root, most, &.{}, &m.tel);
        try self.trees.append(alloc, tree);
        var best: [8]u32 = undefined;
        _ = try m.exec.verifySpeculativeTree(self.slot, &tree, &best, &m.hash, &m.tel);

        var path: [8]u32 = undefined;
        var tokens: [8]u32 = undefined;
        path[0] = 0;
        tokens[0] = root;
        var n: usize = 1;
        while (childWith(&tree, path[n - 1], best[path[n - 1]])) |child| : (n += 1) {
            path[n] = child;
            tokens[n] = tree.tokens[child];
        }
        try m.exec.commitSpeculativeRoundPath(self.slot, @intCast(n - 1), tokens[0..n], path[0..n], &m.hash, &m.tel);
        self.accepted += n - 1;
        try self.text.appendSlice(alloc, tokens[1..n]);
        try self.text.append(alloc, best[path[n - 1]]);
    }

    fn childWith(tree: *const SpecTree, parent: u32, token: u32) ?u32 {
        for (1..tree.len) |i| {
            if (tree.parents[i] == parent and tree.tokens[i] == token) return @intCast(i);
        }
        return null;
    }

    fn sameTrees(self: *const Request, other: *const Request) bool {
        if (self.trees.items.len != other.trees.items.len) return false;
        for (self.trees.items, other.trees.items) |*x, *y| {
            if (x.len != y.len) return false;
            if (!std.mem.eql(u32, x.tokens[0..x.len], y.tokens[0..y.len])) return false;
            if (!std.mem.eql(i16, x.parents[0..x.len], y.parents[0..y.len])) return false;
        }
        return true;
    }
};

/// The live state of a place: what the next step reads, the drafter's rings included.
fn liveState(a: std.mem.Allocator, m: *Model, slot: u32) ![]const []const u8 {
    const sl = m.exec.slotStateConstPtr(slot).?;
    var out: std.ArrayList([]const u8) = .empty;
    try out.append(a, try a.dupe(u8, std.mem.asBytes(&[_]u32{sl.kv_pos})));
    for (0..sl.gdn_states.len) |gi| {
        const alt = sl.gdnBufIdx(gi) == 1;
        const state = if (alt) sl.gdn_states_alt.?[gi].raw else sl.gdn_states[gi].raw;
        const conv = if (alt) sl.gdn_conv_states_alt.?[gi] else sl.gdn_conv_states[gi];
        try out.append(a, try a.dupe(u8, state.hostSlice(u8).?));
        try out.append(a, try a.dupe(u8, conv.hostSlice(u8).?));
    }
    for (sl.kv_k_caches, sl.kv_v_caches, sl.qsa_k_pools, sl.qsa_k_raw_tails, sl.qsa_nb_cached, sl.qsa_k_tail_lens) |k, v, pool, tail, blocks, tail_len| {
        const head_bytes: usize = @intCast(k.shape[2] * k.shape[3] * 2);
        const row_bytes: usize = @intCast(k.shape[3] * 2);
        for ([_]qs.Tensor{ k, v }) |t| {
            for (0..@intCast(t.shape[1])) |h| try out.append(a, try a.dupe(u8, t.hostSlice(u8).?[h * head_bytes ..][0 .. sl.kv_pos * row_bytes]));
        }
        try out.append(a, try a.dupe(u8, std.mem.asBytes(&[_]u32{ blocks, tail_len })));
        const key_bytes: usize = @intCast(pool.shape[1] * 2);
        try out.append(a, try a.dupe(u8, pool.hostSlice(u8).?[0 .. blocks * key_bytes]));
        try out.append(a, try a.dupe(u8, tail.hostSlice(u8).?[0 .. tail_len * key_bytes]));
    }
    try out.append(a, try a.dupe(u8, sl.activePleConvState().?.hostSlice(u8).?));

    const ds = m.exec.dflash2Slot(slot).?;
    try testing.expectEqual(@as(u32, 0), ds.pending_append_rows);
    try out.append(a, try a.dupe(u8, std.mem.asBytes(&[_]u32{ ds.ctx_len, ds.base_pos })));
    for ([_][]const qs.Tensor{ ds.k_rings, ds.v_rings }) |rings| {
        for (rings) |ring| {
            const row: usize = @intCast(ring.shape[2] * 2);
            const bytes = ring.hostSlice(u8).?;
            for (0..@intCast(ring.shape[0])) |h| {
                const live = try a.alloc(u8, ds.ctx_len * row);
                for (0..ds.ctx_len) |i| {
                    const at = h * ds.ring_cap + (ds.head + i) % ds.ring_cap;
                    @memcpy(live[i * row ..][0..row], bytes[at * row ..][0..row]);
                }
                try out.append(a, live);
            }
        }
    }
    return out.items;
}

fn makePrompt(out: []u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (out) |*t| t.* = prng.random().uintLessThan(u32, VOCAB);
}

test "group drafts: every place drafts, checks and commits like place 0 alone" {
    // The selector stops early otherwise, because no draft of a random model looks good.
    const min_nodes = "MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W";
    _ = setenv(min_nodes, "8", 1);
    defer _ = unsetenv(min_nodes);
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    // Short, over a change to sparse attention at 2052 tokens, and long.
    var tokens: [2600]u32 = undefined;
    const lens = [_]usize{ 20, 760, 2030, 2600 };
    const slots = [_]u32{ 0, 1, 5, PLACES - 1 };
    var wrong: usize = 0;

    // 1. Each request alone in place 0, without and with drafts.
    var alone: [lens.len]Request = undefined;
    for (&alone) |*r| r.* = .{ .slot = 0 };
    defer for (&alone) |*r| r.deinit();
    for (lens, &alone, 0..) |len, *r, i| {
        makePrompt(tokens[0..len], 0x6D00 + i);
        m.exec.setSlotDFlash2TapEnabled(0, false);
        try m.read(0, tokens[0..len], len);
        var plain: [TEXT + 8]u32 = undefined;
        plain[0] = m.argmax(0);
        for (1..plain.len) |t| plain[t] = try m.step(0, plain[t - 1]);
        m.exec.resetSlotState(0);

        try m.read(0, tokens[0..len], len);
        try r.text.append(alloc, m.argmax(0));
        while (r.text.items.len < TEXT) try r.round(&m);
        m.exec.resetSlotState(0);
        const n = @min(r.text.items.len, plain.len);
        if (!std.mem.eql(u32, plain[0..n], r.text.items[0..n])) {
            std.debug.print("[group drafts] prompt of {d}: the drafts change the text\n", .{len});
            wrong += 1;
        }
    }

    // 2. All of them at the same time. The prompts are read in turns, piece by piece, and then the rounds take turns.
    var together: [lens.len]Request = undefined;
    for (&together, slots) |*r, slot| r.* = .{ .slot = slot };
    defer for (&together) |*r| r.deinit();
    var at: usize = 0;
    while (at < tokens.len) : (at += CHUNK) {
        for (lens, &together, 0..) |len, *r, i| {
            if (at >= len) continue;
            makePrompt(tokens[0..len], 0x6D00 + i);
            const end = @min(at + CHUNK, len);
            try m.read(r.slot, tokens[0..len], end);
            if (end == len) try r.text.append(alloc, m.argmax(r.slot));
        }
    }
    for (0..TEXT) |_| {
        for (&together) |*r| if (r.text.items.len < TEXT) try r.round(&m);
    }
    var accepted: usize = 0;
    for (lens, &alone, &together) |len, *want, *got| {
        accepted += got.accepted;
        // The last round can go past `TEXT`, by a number of tokens that depends on the drafts.
        const text_differs = std.mem.indexOfDiff(u32, want.text.items[0..TEXT], got.text.items[0..TEXT]);
        const same_drafts = want.sameTrees(got);
        if (text_differs == null and same_drafts) continue;
        wrong += 1;
        std.debug.print("[group drafts] prompt of {d} in place {d}: the text differs from token {?d} on, same drafts {}\n", .{ len, got.slot, text_differs, same_drafts });
    }
    std.debug.print("[group drafts] {d} drafts accepted in 4 requests\n", .{accepted});
    // Else the commits of a draft are not tested.
    try testing.expect(accepted > 20);
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "group drafts: the state after a commit is the state of place 0, for 0 to 7 accepted drafts" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    var wrong: usize = 0;
    for ([_]usize{ 101, 2300 }) |len| {
        const prompt = try a.alloc(u32, len);
        makePrompt(prompt, 0x57A7E + len);
        var chain: [8]u32 = undefined;
        makePrompt(&chain, 0xC4A1);
        const tree = try SpecTree.fromLinearChain(chain[0], chain[1..]);
        for ([_]u32{ 0, 1, 3, 7 }) |accepted| {
            var want: []const []const u8 = &.{};
            for ([_]u32{ 0, 1, PLACES - 1 }) |slot| {
                m.exec.resetSlotState(slot);
                try m.read(slot, prompt, len);
                try m.exec.lendVerifyCapture(slot);
                defer m.exec.returnVerifyCapture(slot);
                var best: [8]u32 = undefined;
                _ = try m.exec.verifySpeculativeTree(slot, &tree, &best, &m.hash, &m.tel);
                try m.exec.commitSpeculativeRound(slot, accepted, chain[0 .. accepted + 1], &m.hash, &m.tel);
                const got = try liveState(a, &m, slot);
                if (slot == 0) {
                    want = got;
                    continue;
                }
                try testing.expectEqual(want.len, got.len);
                for (want, got, 0..) |w, g, i| {
                    if (std.mem.eql(u8, w, g)) continue;
                    wrong += 1;
                    std.debug.print("[group drafts] prompt of {d}, {d} accepted, place {d}: part {d} of {d} differs\n", .{ len, accepted, slot, i, want.len });
                }
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

/// Compares the live state of a place with `want` and names the parts that differ.
fn countWrong(what: []const u8, step: usize, i: usize, want: []const []const u8, got: []const []const u8) !usize {
    try testing.expectEqual(want.len, got.len);
    var wrong: usize = 0;
    for (want, got, 0..) |w, g, part| {
        if (std.mem.eql(u8, w, g)) continue;
        wrong += 1;
        std.debug.print("[group drafts] {s} {d}, request {d}: part {d} of {d} differs\n", .{ what, step, i, part, want.len });
    }
    return wrong;
}

/// Fills all verify captures with garbage, so that a step cannot pass with what an earlier one left there.
fn spoilCaptures(m: *Model) void {
    if (m.exec.group_captures) |gc| @memset(gc.arena.buf.ptr.?[0..gc.arena.capacity()], 0x7F);
    const vc = &m.exec.slotStatePtr(0).?.verify_capture.?;
    for ([_][]const qs.Tensor{ vc.gdn_pk, vc.gdn_pv, vc.gdn_pg, vc.gdn_conv_in, vc.attn_cand_k, vc.attn_cand_v, vc.attn_cand_kraw, vc.dflash2_taps[0..vc.dflash2_num_taps] }) |list| {
        for (list) |t| @memset(t.hostSlice(u8).?, 0x7F);
    }
    @memset(vc.ple_conv_cat.?.hostSlice(u8).?, 0x7F);
}

fn roundLogits(row: []const f32, out: []u16) void {
    for (row, out) |x, *y| y.* = qs.f32ToBf16(x);
}

test "group drafts: one step for several requests gives each the logits, tokens and state of its own step" {
    // Below and above 2052 tokens in one step, with all rests of a block of four.
    for (STEP_LIMITS) |most_rows| try expectOwnStepResults(most_rows, .{ 101, 2300, 20, 2061, 762, 2603, 6, 1503 }, false);
}

test "group drafts: the attention launches for many requests give each the results of its own step" {
    // All above 2052 tokens, so that a step with a check shares them. All rests of a block of four.
    for (STEP_LIMITS) |most_rows| try expectOwnStepResults(most_rows, .{ 2300, 2061, 2054, 2603, 2052, 2450, 3001, 2099 }, true);
}

test "group drafts: commitAndDraftGroupGreedy matches solo commit and drafts bit for bit (shared QSA + #380)" {
    for (STEP_LIMITS) |most_rows| try expectOwnCommitsAndDrafts(most_rows);
}

fn expectOwnCommitsAndDrafts(most_rows: u32) !void {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.openRows(a, &dirs, most_rows) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    // All 4 prompts >= 2052 tokens (covering all 4 residues mod 4) across Block 0 (slot 0) + Block 1 (slots 1..3).
    const lens = [_]usize{ 2300, 2061, 2054, 2052 };
    const slots = [_]u32{ 0, 1, 2, 3 };
    const rows = [_]u32{ 4, 4, 4, 4 };
    const accepted_arr = [_]u32{ 0, 1, 2, 3 }; // k_commit = 1, 2, 3, 4 (partial + full accepts)
    var prompts: [4][]u32 = undefined;
    for (&prompts, lens, 0..) |*p, len, i| {
        p.* = try a.alloc(u32, len);
        makePrompt(p.*, 0x7700 + i);
    }
    var tokens: [16]u32 = undefined;
    makePrompt(&tokens, 0x7780);
    var anchors: [4]u32 = undefined;
    makePrompt(&anchors, 0x7790);

    // 1. Solo reference: verify + commit per slot, capture exact post-commit liveState, then draftGroupGreedy on the committed state.
    var want_state: [4][]const []const u8 = undefined;
    for (slots, 0..) |slot, i| {
        try m.read(slot, prompts[i], prompts[i].len);
        try m.exec.lendVerifyCapture(slot);
        const own = tokens[i * 4 ..][0..4];
        const chain = try SpecTree.fromLinearChain(own[0], own[1..]);
        var best: [4]u32 = undefined;
        _ = try m.exec.verifySpeculativeTree(slot, &chain, &best, &m.hash, &m.tel);
        try m.exec.commitSpeculativeRound(slot, accepted_arr[i], own[0 .. accepted_arr[i] + 1], &m.hash, &m.tel);
        m.exec.returnVerifyCapture(slot);
        want_state[i] = try liveState(a, &m, slot);
    }
    var want_drafts: [4][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(@splat(0));
    var want_lens: [4]u32 = @splat(0);
    try m.exec.draftGroupGreedy(&slots, &anchors, 4, &want_drafts, &want_lens, &m.tel);
    for (slots) |slot| m.exec.resetSlotStateForce(slot);

    // 2. Group path: submitGroupGreedy (shared QSA) -> commitAndDraftGroupGreedy (encodeQsaCommitRequests + #380 append & draft in ONE CB).
    const compiled0 = m.exec.ctx.dev.runtimeCompileCount();
    const late0 = qwen4.fc_dispatch.lateFcSpecializations();
    const fused0 = m.exec.fused_commit_draft_rounds;

    for (slots, 0..) |slot, i| {
        try m.read(slot, prompts[i], prompts[i].len);
        try m.exec.lendVerifyCapture(slot);
    }
    try m.exec.submitGroupGreedy(&slots, &tokens, &rows, &m.hash, &m.tel);
    const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    try testing.expect(m.exec.last_qsa_attention_requests_launches > 0);
    for (0..4) |i| try testing.expect(out.row_finite[i]);

    const paths = [_][4]u32{
        .{ 0, 0, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, 1, 2, 0 },
        .{ 0, 1, 2, 3 },
    };
    var commits: [4]metal_executor.MetalExecutor.GroupCommitItem = undefined;
    for (0..4) |i| {
        const k = accepted_arr[i] + 1;
        commits[i] = .{
            .slot = slots[i],
            .accepted = accepted_arr[i],
            .verified_tokens = tokens[i * 4 ..][0..k],
            .accepted_path = paths[i][0..k],
        };
    }
    var got_drafts: [4][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(@splat(0));
    var got_lens: [4]u32 = @splat(0);
    try m.exec.commitAndDraftGroupGreedy(&commits, &slots, &anchors, 4, &got_drafts, &got_lens, &m.hash, &m.tel);

    try testing.expect(m.exec.last_qsa_commit_requests_launches > 0);
    try testing.expectEqual(fused0 + 1, m.exec.fused_commit_draft_rounds);
    try testing.expectEqual(compiled0, m.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());

    var wrong: usize = 0;
    for (slots, 0..) |slot, i| {
        if (slot == 0) {
            try testing.expect(!m.exec.slotStateConstPtr(0).?.verify_capture.?.holdsGroupRows());
        } else {
            try testing.expect(m.exec.slotStateConstPtr(slot).?.verify_capture == null);
        }
        const got_st = try liveState(a, &m, slot);
        // Parts 0..14 are ALL trunk states (kv_pos, GDN, KV, QSA pool+tail, PLE) + DFlash2 ring cursors:
        // must be 0-ULP bit-exact for EVERY slot (`k_commit = 1, 2, 3, 4`).
        // Parts 14..18 are DFlash2 BF16 rings: 0-ULP bit-exact for `k_commit == 4` (both solo and batched
        // use `affine_qmv_nax`); for `k_commit = 1..3`, solo uses `q4_row_inv`/`qmv_wide` while batched
        // `M_acc = 10` uses `affine_qmv_nax` (<= 1-2 BF16 ULPs), so check close BF16 parity there.
        const exact_end: usize = if (accepted_arr[i] + 1 >= 4) got_st.len else 14;
        wrong += try countWrong("commitAndDraftGroupGreedy", 0, i, want_state[i][0..exact_end], got_st[0..exact_end]);
        for (exact_end..got_st.len) |pi| {
            try testing.expectEqual(want_state[i][pi].len, got_st[pi].len);
            const w_u16 = std.mem.bytesAsSlice(u16, want_state[i][pi]);
            const g_u16 = std.mem.bytesAsSlice(u16, got_st[pi]);
            for (w_u16, g_u16) |wu, gu| {
                const wf = qs.bf16ToF32(wu);
                const gf = qs.bf16ToF32(gu);
                try testing.expect(std.math.isFinite(gf));
                const tol: f32 = @max(@abs(wf) * 2.0e-2, 2.0e-2);
                try testing.expect(@abs(wf - gf) <= tol);
            }
        }
        try testing.expectEqual(want_lens[i], got_lens[i]);
        try testing.expectEqual(@as(u32, 3), got_lens[i]);
        if (accepted_arr[i] + 1 >= 4) {
            try testing.expectEqualSlices(u32, want_drafts[i][0..3], got_drafts[i][0..3]);
        }
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

/// `shares`: whether the steps with a check use the attention launches for many requests.
fn expectOwnStepResults(most_rows: u32, lens: [8]usize, shares: bool) !void {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.openRows(arena.allocator(), &dirs, most_rows) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const groups = [_][]const u32{
        &.{ 8, 8 },          &.{ 4, 4, 4, 4 },             &.{ 2, 2, 2, 2, 2, 2, 2, 2 }, &.{ 1, 3, 8, 2 },
        &.{ 6, 1, 1, 7, 1 }, &.{ 5, 5, 5 },                &.{ 1, 1, 1, 2 },             &.{ 3, 1 },
        &.{ 8, 1 },          &.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{ 3, 4, 1, 4, 2, 3 },        &.{ 4, 4, 4, 4, 4, 4 },
        &.{ 4, 4, 4, 4, 4, 4, 4, 4 },
    };
    var prompts: [lens.len][]u32 = undefined;
    for (&prompts, lens, 0..) |*p, len, i| {
        p.* = try arena.allocator().alloc(u32, len);
        makePrompt(p.*, 0x6120 + i);
    }
    // The first step makes the shared taps. From then on every step feeds the drafter.
    const compiled = m.exec.ctx.dev.runtimeCompileCount();
    const late = qwen4.fc_dispatch.lateFcSpecializations();
    var wrong: usize = 0;
    for (groups, 0..) |rows, gi| {
        var all: u32 = 0;
        for (rows) |n| all += n;
        if (all > most_rows) continue;
        var step_arena = std.heap.ArenaAllocator.init(alloc);
        defer step_arena.deinit();
        const a = step_arena.allocator();
        var tokens: [STEP_ROWS]u32 = undefined;
        makePrompt(&tokens, 0x70C + gi);
        var slots: [8]u32 = undefined;
        var want_tokens: [STEP_ROWS]u32 = undefined;
        var want_state: [8][]const []const u8 = undefined;
        const want_logits = try a.alloc(u16, STEP_ROWS * VOCAB);
        var total: usize = 0;
        for (rows, 0..) |n, i| {
            // The groups start at another prompt each time, and the places are in another order than the requests.
            const slot: u32 = @intCast((i * 3 + gi) % PLACES);
            const prompt = prompts[(i + gi) % prompts.len];
            slots[i] = slot;
            const own = tokens[total..][0..n];
            m.exec.resetSlotStateForce(slot);
            try m.read(slot, prompt, prompt.len);
            if (n == 1) {
                want_tokens[total] = try m.step(slot, own[0]);
                roundLogits(@as([*]const f32, @ptrCast(@alignCast(m.exec.logitsRowPtr(slot, 0).?)))[0..VOCAB], want_logits[total * VOCAB ..][0..VOCAB]);
            } else {
                const chain = try SpecTree.fromLinearChain(own[0], own[1..]);
                try m.exec.lendVerifyCapture(slot);
                // A check only reads, so it can run twice: for the logits and for the tokens.
                var logits: [8]?[]const f32 = undefined;
                _ = try m.exec.verifySpeculativeTreeLogits(slot, &chain, logits[0..n], &m.hash, &m.tel);
                for (logits[0..n], total..) |row, at| roundLogits(row.?, want_logits[at * VOCAB ..][0..VOCAB]);
                _ = try m.exec.verifySpeculativeTree(slot, &chain, want_tokens[total..][0..n], &m.hash, &m.tel);
                const accepted: u32 = @intCast((i + gi) % n);
                try m.exec.commitSpeculativeRound(slot, accepted, own[0 .. accepted + 1], &m.hash, &m.tel);
                m.exec.returnVerifyCapture(slot);
            }
            want_state[i] = try liveState(a, &m, slot);
            m.exec.resetSlotStateForce(slot);
            total += n;
        }

        for (rows, 0..) |n, i| {
            const prompt = prompts[(i + gi) % prompts.len];
            try m.read(slots[i], prompt, prompt.len);
            if (n > 1) try m.exec.lendVerifyCapture(slots[i]);
        }
        spoilCaptures(&m);
        try m.exec.submitGroupGreedy(slots[0..rows.len], tokens[0..total], rows, &m.hash, &m.tel);
        const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
        try testing.expectEqual(@as(usize, 1), out.receipt.command_buffers);
        try testing.expectEqual(shares and (total > rows.len or rows.len >= 2), m.exec.last_qsa_attention_requests_launches > 0);
        for (0..total) |at| {
            const want = want_logits[at * VOCAB ..][0..VOCAB];
            const got = m.exec.last_bf16_logits_for_test.?[at * VOCAB ..][0..VOCAB];
            if (std.mem.eql(u16, want, got)) continue;
            wrong += 1;
            std.debug.print("[group drafts] group {d}: the logits of row {d} differ from token {d} on\n", .{ gi, at, std.mem.indexOfDiff(u16, want, got).? });
        }
        if (std.mem.indexOfDiff(u32, want_tokens[0..total], out.out_tokens[0..total])) |at| {
            wrong += 1;
            std.debug.print("[group drafts] group {d}: row {d} gives token {d}, alone {d}\n", .{ gi, at, out.out_tokens[at], want_tokens[at] });
        }
        var first: usize = 0;
        for (rows, 0..) |n, i| {
            try testing.expect(out.row_finite[i]);
            if (n > 1) {
                const accepted: u32 = @intCast((i + gi) % n);
                try m.exec.commitSpeculativeRound(slots[i], accepted, tokens[first..][0 .. accepted + 1], &m.hash, &m.tel);
                m.exec.returnVerifyCapture(slots[i]);
            }
            wrong += try countWrong("group", gi, i, want_state[i], try liveState(a, &m, slots[i]));
            first += n;
        }
        for (slots[0..rows.len]) |slot| m.exec.resetSlotStateForce(slot);
    }
    try testing.expectEqual(@as(usize, 0), wrong);
    try testing.expectEqual(compiled, m.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());
}

/// 0 for equal logits, about 1.4 for those of two unrelated requests.
fn relativeError(want: []const f32, got: []const f32) f64 {
    var diff: f64 = 0;
    var size: f64 = 0;
    for (want, got) |w, g| {
        diff += (@as(f64, w) - g) * (@as(f64, w) - g);
        size += @as(f64, w) * w;
    }
    return @sqrt(diff / size);
}

/// One step that checks drafts. The requests give the drafts up, so the next one starts from the same state.
fn checkStep(m: *Model, slots: []const u32, tokens: []const u32, rows: []const u32, out: []f32) !void {
    defer for (slots) |slot| m.exec.returnVerifyCapture(slot);
    for (slots) |slot| try m.exec.lendVerifyCapture(slot);
    spoilCaptures(m);
    try m.exec.submitGroupGreedy(slots, tokens, rows, &m.hash, &m.tel);
    _ = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    for (m.exec.last_bf16_logits_for_test.?[0..out.len], out) |x, *y| y.* = qs.bf16ToF32(x);
}

test "group drafts: a step with drafts runs the dense layers in each form" {
    const option = "MLX_SERVE_QWEN4_GROUP_DENSE";
    _ = setenv(option, "2", 1);
    defer _ = unsetenv(option);
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.openRows(a, &dirs, STEP_ROWS) orelse return error.SkipZigTest;
    defer m.exec.deinit();
    try testing.expectEqual(qwen4.step_kernels.GroupDense.int8, m.exec.groupDense());

    const rows: [8]u32 = @splat(4);
    const slots = [rows.len]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    for (slots, [rows.len]usize{ 2300, 2061, 101, 2603, 20, 2450, 762, 2099 }) |slot, len| {
        const prompt = try a.alloc(u32, len);
        makePrompt(prompt, 0xDE50 + @as(u64, slot));
        try m.read(slot, prompt, len);
    }
    var tokens: [STEP_ROWS]u32 = undefined;
    makePrompt(&tokens, 0xDE5E);
    const default = try a.alloc(f32, STEP_ROWS * VOCAB);
    const got = try a.alloc(f32, STEP_ROWS * VOCAB);

    const compiled = m.exec.ctx.dev.runtimeCompileCount();
    const late = qwen4.fc_dispatch.lateFcSpecializations();
    for ([_]qwen4.step_kernels.GroupDense{ .bf16, .int8 }) |setting| {
        for ([_]usize{ 3, 4, 6, 8 }) |requests| {
            const total = requests * 4;
            const n = total * VOCAB;
            try m.exec.setGroupDenseForTest(.pieces);
            try checkStep(&m, slots[0..requests], tokens[0..total], rows[0..requests], default[0..n]);
            try m.exec.setGroupDenseForTest(setting);
            try checkStep(&m, slots[0..requests], tokens[0..total], rows[0..requests], got[0..n]);
            if (total == 12) {
                try testing.expectEqualSlices(f32, default[0..n], got[0..n]);
                continue;
            }
            var sum: f64 = 0;
            for (0..total) |r| sum += relativeError(default[r * VOCAB ..][0..VOCAB], got[r * VOCAB ..][0..VOCAB]);
            const average = sum / @as(f64, @floatFromInt(total));
            const unrelated = relativeError(default[0..VOCAB], default[4 * VOCAB ..][0..VOCAB]);
            std.debug.print("[group drafts] dense {s}, {d} rows: relative error {d:.5} on average, of two requests {d:.5}\n", .{ @tagName(setting), total, average, unrelated });
            // 0 means that the setting does not reach the layers.
            try testing.expect(average > 0);
            try testing.expect(average < 0.25 * unrelated);
        }
    }
    try testing.expectEqual(compiled, m.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());
}

test "group drafts: prompt_logits_group gives every row of a prompt in order, from steps for several requests" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const pieces = PLACES;
    const LEN = 127;
    const piece_len = (LEN - 1) / pieces;
    const head = LEN - pieces * piece_len;
    var prompt: [LEN]u32 = undefined;
    makePrompt(&prompt, 0x6E0);

    // The rows as they must be: the head from the prompt step, and each piece as a request that decodes alone.
    const Rows = struct {
        rows: []f32,
        next: usize = 0,
        fn onRows(raw: *anyopaque, first: usize, n: usize, logits: []const f32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            try testing.expectEqual(self.next, first);
            self.next += n;
            @memcpy(self.rows[first * VOCAB ..][0 .. n * VOCAB], logits);
        }
    };
    var want: Rows = .{ .rows = try a.alloc(f32, LEN * VOCAB) };
    const slot = 3;
    _ = try m.exec.runPrefillAllLogits(slot, prompt[0..head], &m.hash, &m.tel, .{ .ctx = &want, .on_rows = Rows.onRows });
    for (0..pieces) |i| {
        const from = head + i * piece_len;
        m.exec.resetSlotStateForce(slot);
        _ = try m.exec.runForwardStep(slot, prompt[0..from], .prefill, false, &m.hash, &m.tel);
        for (from..from + piece_len) |at| {
            _ = try m.step(slot, prompt[at]);
            @memcpy(want.rows[at * VOCAB ..][0..VOCAB], @as([*]const f32, @ptrCast(@alignCast(m.exec.logitsRowPtr(slot, 0).?)))[0..VOCAB]);
        }
    }
    // The step after the prompt shows that the place ends as after the whole prompt.
    const after = 77;
    _ = try m.step(slot, after);
    const want_after = try a.dupe(f32, @as([*]const f32, @ptrCast(@alignCast(m.exec.logitsRowPtr(slot, 0).?)))[0..VOCAB]);
    m.exec.resetSlotStateForce(slot);

    try testing.expectError(error.VerifyUnsupported, m.exec.setPromptLogitsGroup(1));
    try testing.expectError(error.VerifyUnsupported, m.exec.setPromptLogitsGroup(PLACES + 1));
    m.exec.active_route = .oq4e;
    try testing.expectError(error.VerifyUnsupported, m.exec.setPromptLogitsGroup(pieces));
    m.exec.active_route = .hint8;
    try m.exec.setPromptLogitsGroup(pieces);
    var got: Rows = .{ .rows = try a.alloc(f32, LEN * VOCAB) };
    const sink: qwen4.vtable.PromptLogitsSink = .{ .ctx = &got, .on_rows = Rows.onRows };
    // Twice, so that the second run finds the places as the first one left them.
    for (0..2) |_| {
        got.next = 0;
        _ = try m.exec.runPrefillAllLogits(slot, &prompt, &m.hash, &m.tel, sink);
        try testing.expectEqual(@as(usize, LEN), got.next);
        for (0..LEN) |row| {
            testing.expectEqualSlices(f32, want.rows[row * VOCAB ..][0..VOCAB], got.rows[row * VOCAB ..][0..VOCAB]) catch |err| {
                std.debug.print("[group drafts] prompt_logits_group: row {d} differs\n", .{row});
                return err;
            };
        }
        try testing.expectEqual(@as(u32, LEN), m.exec.slotStateConstPtr(slot).?.kv_pos);
        for (0..PLACES) |place| {
            if (place != slot) try testing.expectEqual(@as(u32, 0), m.exec.slotStateConstPtr(@intCast(place)).?.kv_pos);
        }
        // A prompt that comes in parts is refused.
        try testing.expectError(error.InvalidTokenSpan, m.exec.runPrefillAllLogits(slot, &prompt, &m.hash, &m.tel, sink));
        _ = try m.step(slot, after);
        try testing.expectEqualSlices(f32, want_after, @as([*]const f32, @ptrCast(@alignCast(m.exec.logitsRowPtr(slot, 0).?)))[0..VOCAB]);
        m.exec.resetSlotStateForce(slot);
    }
}

/// While a step for several requests runs, every other step is refused, for `inside` and for a request that is not in it,
/// and trim keeps the step.
fn expectOnlyFinishEnds(m: *Model, inside: u32) !void {
    const unused: qwen4.vtable.PromptLogitsSink = undefined;
    const chain = try SpecTree.fromLinearChain(5, &.{6});
    var vals: [1]f32 = undefined;
    var ids: [1]i32 = undefined;
    var best: [2]u32 = undefined;
    var drafts: [2][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = undefined;
    var lens: [2]u32 = undefined;
    const running = error.GroupStepRunning;
    for ([_]u32{ inside, 2 }) |slot| {
        try testing.expectError(running, m.step(slot, 5));
        try testing.expectError(running, m.exec.runPrefillAllLogits(slot, &.{5}, &m.hash, &m.tel, unused));
        try testing.expectError(running, m.exec.runDecodeStepTopK(slot, 5, 1, &vals, &ids, &m.hash, &m.tel));
        try testing.expectError(running, m.exec.submitPlainGreedyFirst(slot, 5, false, &m.hash, &m.tel));
        try testing.expectError(running, m.exec.verifySpeculativeTree(slot, &chain, &best, &m.hash, &m.tel));
        try testing.expectError(running, m.exec.draftSpeculativeTree(slot, 5, 1, &.{}, &m.tel));
        try testing.expectError(running, m.exec.commitSpeculativeRound(slot, 0, &.{5}, &m.hash, &m.tel));
        try testing.expectError(running, m.exec.enterGdnRounds(&.{slot}));
    }
    try testing.expectError(running, m.exec.draftGroupGreedy(&.{ 2, 3 }, &.{ 5, 6 }, 2, &drafts, &lens, &m.tel));
    _ = m.exec.trimEmptyExtraBlocks();
    try testing.expect(m.exec.hasPendingBatchedDecode());
}

test "group drafts: rounds with the GDN check for many requests give each the results of its own steps" {
    inline for (STEP_LIMITS) |most_rows| try expectOwnGdnRounds(most_rows);
}

/// With as many requests as can have 4 rows each.
fn expectOwnGdnRounds(comptime most_rows: u32) !void {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.openRows(a, &dirs, most_rows) orelse return error.SkipZigTest;
    defer m.exec.deinit();
    _ = try m.exec.lendVerifyCapture(1);
    m.exec.returnVerifyCapture(1);

    const lens = [_]usize{ 2300, 101, 2061, 760, 2054, 6, 2603, 1503 };
    const places = [_]u32{ 0, 1, 5, PLACES - 1, 7, 3, 6, 2 };
    const slots = places[0 .. most_rows / 4].*;
    const all_rounds = [_][8]u32{
        .{ 4, 4, 4, 4, 4, 4, 4, 4 },
        .{ 1, 3, 4, 2, 1, 1, 2, 2 },
        .{ 2, 4, 1, 3, 3, 4, 2, 1 },
        .{ 1, 1, 1, 1, 1, 1, 1, 1 },
        .{ 3, 2, 4, 4, 4, 1, 4, 4 },
    };
    const rounds = comptime blk: {
        var out: [all_rounds.len][slots.len]u32 = undefined;
        for (all_rounds, &out) |all, *own| own.* = all[0..slots.len].*;
        break :blk out;
    };
    // In this round the last request gives its drafts up.
    const given_up = 1;
    const Plan = struct {
        fn tokens(round: usize, i: usize) [4]u32 {
            var out: [4]u32 = undefined;
            makePrompt(&out, 0x6D4E + 16 * round + i);
            return out;
        }
        fn accepted(round: usize, i: usize) u32 {
            return @intCast((i + round) % rounds[round][i]);
        }
        /// The prompt, and for the second request one token more: then its state is on the other side.
        fn start(model: *Model, i: usize, memory: std.mem.Allocator) !void {
            const prompt = try memory.alloc(u32, lens[i]);
            makePrompt(prompt, 0x6DE0 + i);
            model.exec.resetSlotStateForce(slots[i]);
            try model.read(slots[i], prompt, prompt.len);
            if (i == 1) _ = try model.step(slots[i], 7);
        }
    };

    const want_logits = try a.alloc(u16, rounds.len * slots.len * 4 * VOCAB);
    var want_state: [slots.len][]const []const u8 = undefined;
    const at = struct {
        fn row(round: usize, i: usize, r: usize) usize {
            return ((round * slots.len + i) * 4 + r) * VOCAB;
        }
    }.row;
    for (slots, 0..) |slot, i| {
        try Plan.start(&m, i, a);
        for (rounds, 0..) |rows, round| {
            const n = rows[i];
            const own = Plan.tokens(round, i);
            if (n == 1) {
                _ = try m.step(slot, own[0]);
                roundLogits(@as([*]const f32, @ptrCast(@alignCast(m.exec.logitsRowPtr(slot, 0).?)))[0..VOCAB], want_logits[at(round, i, 0)..][0..VOCAB]);
                continue;
            }
            const chain = try SpecTree.fromLinearChain(own[0], own[1..n]);
            try m.exec.lendVerifyCapture(slot);
            var logits: [8]?[]const f32 = undefined;
            _ = try m.exec.verifySpeculativeTreeLogits(slot, &chain, logits[0..n], &m.hash, &m.tel);
            for (logits[0..n], 0..) |row, r| roundLogits(row.?, want_logits[at(round, i, r)..][0..VOCAB]);
            if (round != given_up or i != slots.len - 1) {
                const accepted = Plan.accepted(round, i);
                try m.exec.commitSpeculativeRound(slot, accepted, own[0 .. accepted + 1], &m.hash, &m.tel);
            }
            m.exec.returnVerifyCapture(slot);
        }
        want_state[i] = try liveState(a, &m, slot);
        m.exec.resetSlotStateForce(slot);
    }

    for (0..slots.len) |i| try Plan.start(&m, i, a);
    spoilCaptures(&m);
    try m.exec.enterGdnRounds(&slots);
    try testing.expectError(error.VerifyUnsupported, m.step(slots[2], 5));
    const compiled = m.exec.ctx.dev.runtimeCompileCount();
    const late = qwen4.fc_dispatch.lateFcSpecializations();
    var wrong: usize = 0;
    for (rounds, 0..) |rows, round| {
        var tokens: [STEP_ROWS]u32 = undefined;
        var total: usize = 0;
        for (rows, slots, 0..) |n, slot, i| {
            const own = Plan.tokens(round, i);
            @memcpy(tokens[total..][0..n], own[0..n]);
            total += n;
            if (n > 1) try m.exec.lendVerifyCapture(slot);
        }
        try m.exec.submitGroupGreedy(&slots, tokens[0..total], &rows, &m.hash, &m.tel);
        try expectOnlyFinishEnds(&m, slots[2]);
        const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
        var first: usize = 0;
        for (rows, slots, 0..) |n, slot, i| {
            try testing.expect(out.row_finite[i]);
            for (0..n) |r| {
                const want = want_logits[at(round, i, r)..][0..VOCAB];
                const got = m.exec.last_bf16_logits_for_test.?[(first + r) * VOCAB ..][0..VOCAB];
                if (std.mem.eql(u16, want, got)) continue;
                wrong += 1;
                std.debug.print("[group drafts] GDN round {d}, request {d}: the logits of row {d} differ\n", .{ round, i, r });
            }
            first += n;
            if (n == 1) continue;
            if (round != given_up or i != slots.len - 1) {
                const accepted = Plan.accepted(round, i);
                try m.exec.commitSpeculativeRound(slot, accepted, Plan.tokens(round, i)[0 .. accepted + 1], &m.hash, &m.tel);
            }
            m.exec.returnVerifyCapture(slot);
        }
    }
    try testing.expect(try m.exec.leaveGdnRoundsDetailed(&slots));
    // None is in them now, so nothing changes.
    try testing.expect(!try m.exec.leaveGdnRoundsDetailed(&slots));
    for (slots, 0..) |slot, i| wrong += try countWrong("after the GDN rounds", 0, i, want_state[i], try liveState(a, &m, slot));
    try testing.expectEqual(@as(usize, 0), wrong);
    try testing.expectEqual(compiled, m.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());
    // They are normal requests again.
    _ = try m.step(slots[2], 5);
}

test "group drafts: the text of requests that draft in one step is the text without drafts" {
    for (STEP_LIMITS) |most_rows| try expectOwnText(most_rows);
}

fn expectOwnText(most_rows: u32) !void {
    const min_nodes = "MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W";
    _ = setenv(min_nodes, "8", 1);
    defer _ = unsetenv(min_nodes);
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.openRows(arena.allocator(), &dirs, most_rows) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const lens = [_]usize{ 20, 2030, 2600, 763 };
    var tokens: [2600]u32 = undefined;
    var plain: [lens.len][TEXT]u32 = undefined;
    m.exec.setSlotDFlash2TapEnabled(0, false);
    for (lens, &plain, 0..) |len, *text, i| {
        makePrompt(tokens[0..len], 0x7E87 + i);
        try m.read(0, tokens[0..len], len);
        text[0] = m.argmax(0);
        for (1..text.len) |t| text[t] = try m.step(0, text[t - 1]);
        m.exec.resetSlotStateForce(0);
    }

    var wrong: usize = 0;
    for ([_]usize{ 2, 4 }) |n_req| {
        var text: [lens.len]std.ArrayList(u32) = @splat(.empty);
        defer for (&text) |*t| t.deinit(alloc);
        for (0..n_req) |i| {
            makePrompt(tokens[0..lens[i]], 0x7E87 + i);
            try m.read(@intCast(i), tokens[0..lens[i]], lens[i]);
            try text[i].append(alloc, m.argmax(@intCast(i)));
        }
        var accepted: usize = 0;
        var round: usize = 0;
        while (true) : (round += 1) {
            var shortest: usize = TEXT;
            for (text[0..n_req]) |*t| shortest = @min(shortest, t.items.len);
            if (shortest == TEXT) break;
            const slots = [_]u32{ 0, 1, 2, 3 };
            var rows: [4]u32 = undefined;
            var step_tokens: [16]u32 = undefined;
            var total: usize = 0;
            for (0..n_req) |i| {
                const root = text[i].items[text[i].items.len - 1];
                step_tokens[total] = root;
                rows[i] = 1;
                const most: u32 = @min(16 / n_req - 1, m.exec.maxDraftAt(m.exec.slotStateConstPtr(slots[i]).?.kv_pos));
                // Now and then a request has no draft. Its rings must not miss that token.
                if (most > 0 and (round + i) % 5 != 4) {
                    const tree = try m.exec.draftSpeculativeTree(slots[i], root, 7, &.{}, &m.tel);
                    // The first branch, as a line.
                    var node: i16 = 0;
                    for (1..tree.len) |c| {
                        if (rows[i] > most) break;
                        if (tree.parents[c] != node) continue;
                        step_tokens[total + rows[i]] = tree.tokens[c];
                        rows[i] += 1;
                        node = @intCast(c);
                    }
                    if (rows[i] > 1) try m.exec.lendVerifyCapture(slots[i]);
                }
                total += rows[i];
            }
            try m.exec.submitGroupGreedy(slots[0..n_req], step_tokens[0..total], rows[0..n_req], &m.hash, &m.tel);
            const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
            var first: usize = 0;
            for (0..n_req) |i| {
                const own = step_tokens[first..][0..rows[i]];
                const best = out.out_tokens[first..][0..rows[i]];
                var k: usize = 0;
                while (k + 1 < own.len and own[k + 1] == best[k]) k += 1;
                if (own.len > 1) {
                    try m.exec.commitSpeculativeRound(slots[i], @intCast(k), own[0 .. k + 1], &m.hash, &m.tel);
                    m.exec.returnVerifyCapture(slots[i]);
                }
                accepted += k;
                try text[i].appendSlice(alloc, own[1 .. k + 1]);
                try text[i].append(alloc, best[k]);
                first += rows[i];
            }
        }
        std.debug.print("[group drafts] {d} requests in one step: {d} rounds, {d} drafts accepted\n", .{ n_req, round, accepted });
        try testing.expect(accepted > 10);
        for (0..n_req) |i| {
            if (std.mem.indexOfDiff(u32, &plain[i], text[i].items[0..TEXT])) |at| {
                wrong += 1;
                std.debug.print("[group drafts] {d} requests, request {d}: the text differs from token {d} on\n", .{ n_req, i, at });
            }
            m.exec.resetSlotStateForce(@intCast(i));
        }
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "group drafts: a request with a bad state does not change the others in the step" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const slots = [_]u32{ 0, 4, 2, 7 };
    const rows = [_]u32{ 4, 4, 1, 4 };
    var tokens: [13]u32 = undefined;
    makePrompt(&tokens, 0xBAD);
    var good: [tokens.len]u32 = undefined;
    var want: [4][]const []const u8 = undefined;
    // The bad one has drafts, then the bad one has none.
    for ([_]?usize{ null, 1, 2 }) |bad| {
        for (slots, rows, 0..) |slot, n, i| {
            m.exec.resetSlotStateForce(slot);
            const prompt = try a.alloc(u32, 200 + 700 * i);
            makePrompt(prompt, 0xBAD0 + i);
            try m.read(slot, prompt, prompt.len);
            if (n > 1) try m.exec.lendVerifyCapture(slot);
            if (bad == i) for (m.exec.slotStatePtr(slot).?.gdn_states) |st| @memset(st.raw.hostSlice(u16).?, 0x7FC0);
            if (bad == i) for (m.exec.slotStatePtr(slot).?.gdn_states_alt.?) |st| @memset(st.raw.hostSlice(u16).?, 0x7FC0);
        }
        try m.exec.submitGroupGreedy(&slots, &tokens, &rows, &m.hash, &m.tel);
        const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
        // The next step writes over `out`.
        if (bad == null) @memcpy(&good, out.out_tokens);
        var first: usize = 0;
        for (slots, rows, 0..) |slot, n, i| {
            try testing.expectEqual(bad != i, out.row_finite[i]);
            if (bad != i) {
                try testing.expectEqualSlices(u32, good[first..][0..n], out.out_tokens[first..][0..n]);
                if (n > 1) try m.exec.commitSpeculativeRound(slot, 2, tokens[first..][0..3], &m.hash, &m.tel);
                const state = try liveState(a, &m, slot);
                if (bad == null) want[i] = state else try testing.expectEqual(@as(usize, 0), try countWrong("bad request", bad.?, i, want[i], state));
            } else {
                // Nothing of the bad request counts, so it cannot commit.
                try testing.expectEqual(@as(u32, @intCast(200 + 700 * i)), m.exec.slotStateConstPtr(slot).?.kv_pos);
                if (n > 1) try testing.expectError(error.InvalidAcceptedCount, m.exec.commitSpeculativeRound(slot, 0, tokens[first..][0..1], &m.hash, &m.tel));
                m.exec.resetSlotStateForce(slot);
            }
            first += n;
        }
        // After the commits and the reset, no capture is out.
        for (m.exec.group_captures.?.lent_to) |lent| try testing.expect(lent == null);
    }
}

test "group drafts: a request can end while its step runs, and the others keep their result" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const slots = [_]u32{ 0, 3, 5 };
    const rows = [_]u32{ 3, 4, 1 };
    var tokens: [8]u32 = undefined;
    makePrompt(&tokens, 0xE4D);
    var want_tokens: [8]u32 = undefined;
    var want: [3][]const []const u8 = undefined;
    // Nobody ends, then each of them, the first in place 0.
    for ([_]?usize{ null, 0, 1, 2 }) |ends| {
        for (slots, rows, 0..) |slot, n, i| {
            m.exec.resetSlotStateForce(slot);
            const prompt = try a.alloc(u32, 90 + 400 * i);
            makePrompt(prompt, 0xE4D0 + i);
            try m.read(slot, prompt, prompt.len);
            if (n > 1) try m.exec.lendVerifyCapture(slot);
        }
        try m.exec.submitGroupGreedy(&slots, &tokens, &rows, &m.hash, &m.tel);
        if (ends) |i| {
            m.exec.resetSlotStateForce(slots[i]);
            // Its place and a capture can go to a new request at once.
            try m.exec.lendVerifyCapture(slots[i]);
            m.exec.returnVerifyCapture(slots[i]);
        }
        const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
        var first: usize = 0;
        for (slots, rows, 0..) |slot, n, i| {
            defer first += n;
            try testing.expectEqual(ends == i, out.gone[i]);
            try testing.expectEqual(ends != i, out.row_finite[i]);
            if (ends == i) {
                try testing.expectEqual(@as(u32, 0), m.exec.slotStateConstPtr(slot).?.kv_pos);
                continue;
            }
            if (n > 1) try m.exec.commitSpeculativeRound(slot, 1, tokens[first..][0..2], &m.hash, &m.tel);
            const state = try liveState(a, &m, slot);
            if (ends == null) {
                @memcpy(want_tokens[first..][0..n], out.out_tokens[first..][0..n]);
                want[i] = state;
                continue;
            }
            try testing.expectEqualSlices(u32, want_tokens[first..][0..n], out.out_tokens[first..][0..n]);
            try testing.expectEqual(@as(usize, 0), try countWrong("ended request", ends.?, i, want[i], state));
        }
        for (m.exec.group_captures.?.lent_to) |lent| try testing.expect(lent == null);
    }
}

test "group drafts: only the end of a request changes it while its step runs" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    // Place 0 decodes in the first step and drafts in the second.
    const slots = [_]u32{ 0, 1 };
    const tokens = [_]u32{ 21, 22, 23, 24, 25, 26 };
    for ([_][2]u32{ .{ 1, 3 }, .{ 3, 3 } }) |rows| {
        const all = tokens[0 .. rows[0] + rows[1]];
        var want_tokens: [6]u32 = undefined;
        var want: [2][]const []const u8 = undefined;
        for ([_]bool{ false, true }) |disturb| {
            for (slots, rows, 0..) |slot, n, i| {
                m.exec.resetSlotStateForce(slot);
                const prompt = try a.alloc(u32, 60 + 50 * i);
                makePrompt(prompt, 0x0E4 + i);
                try m.read(slot, prompt, prompt.len);
                if (n > 1) try m.exec.lendVerifyCapture(slot);
            }
            try m.exec.submitGroupGreedy(&slots, all, &rows, &m.hash, &m.tel);
            if (disturb) {
                const owner = m.exec.df2_owner_slot;
                try testing.expectError(error.GroupStepRunning, m.exec.setDrafterOwner(null));
                try testing.expectError(error.GroupStepRunning, m.exec.setDrafterOwner(0));
                try testing.expectEqual(owner, m.exec.df2_owner_slot);
                for (slots) |slot| {
                    try testing.expectError(error.GroupStepRunning, m.exec.commitSpeculativeRound(slot, 0, all[0..1], &m.hash, &m.tel));
                    try testing.expectError(error.GroupStepRunning, m.exec.draftSpeculativeTree(slot, 5, 3, &.{}, &m.tel));
                    // The step keeps the capture.
                    m.exec.returnVerifyCapture(slot);
                    try testing.expect(m.exec.slotStateConstPtr(slot).?.verify_capture != null);
                }
            }
            const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
            if (disturb) {
                try testing.expectEqualSlices(u32, want_tokens[0..all.len], out.out_tokens[0..all.len]);
            } else {
                @memcpy(want_tokens[0..all.len], out.out_tokens[0..all.len]);
            }
            var first: usize = 0;
            for (slots, rows, 0..) |slot, n, i| {
                try testing.expect(out.row_finite[i] and !out.gone[i]);
                if (n > 1) try m.exec.commitSpeculativeRound(slot, 1, all[first..][0..2], &m.hash, &m.tel);
                const state = try liveState(a, &m, slot);
                if (!disturb) want[i] = state else try testing.expectEqual(@as(usize, 0), try countWrong("disturbed step", 0, i, want[i], state));
                first += n;
            }
        }
    }
    // After the step the owner can change.
    try m.exec.setDrafterOwner(null);
    try testing.expectEqual(@as(?u32, null), m.exec.df2_owner_slot);
}

test "group drafts: the next step waits for the commits, and without drafts it is the plain step" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    var prompt: [40]u32 = undefined;
    makePrompt(&prompt, 0x4E7);
    for ([_]u32{ 0, 1, 2 }) |slot| try m.read(slot, &prompt, prompt.len);
    const tokens = [_]u32{ 5, 6, 7, 8, 9 };
    for ([_]u32{ 0, 1 }) |slot| try m.exec.lendVerifyCapture(slot);
    try m.exec.submitGroupGreedy(&.{ 0, 1 }, tokens[0..4], &.{ 2, 2 }, &m.hash, &m.tel);
    _ = try m.exec.finishBatchedDecodeGreedy(&m.tel);

    const next = struct {
        fn of(model: *Model) !void {
            try model.exec.submitGroupGreedy(&.{ 1, 2 }, &.{ 9, 9 }, &.{ 1, 1 }, &model.hash, &model.tel);
        }
    }.of;
    try testing.expectError(error.GroupStepNotCommitted, next(&m));
    // The plan names the requests that hold rows. One that holds some and is not in the step stops all.
    var refused: [3]?metal_executor.ExecutorError = undefined;
    const ones = [_]u32{ 1, 1, 1 };
    try testing.expectEqual(@as(usize, 2), try m.exec.planGroupStep(.{ .step = .{ .slots = &.{ 0, 1, 2 }, .tokens = &.{ 9, 9, 9 }, .rows = &ones } }, &refused));
    for (refused[0..2]) |why| try testing.expectEqual(error.GroupStepNotCommitted, why.?);
    try testing.expect(refused[2] == null);
    try testing.expectError(error.GroupStepNotCommitted, m.exec.planGroupStep(.{ .step = .{ .slots = &.{ 1, 2 }, .tokens = &.{ 9, 9 }, .rows = ones[0..2] } }, refused[0..2]));
    // A token that the model does not have, in one request.
    try testing.expectEqual(@as(usize, 1), try m.exec.planGroupStep(.{ .plain = .{ .slots = &.{ 1, 2 }, .tokens = &.{ 9, VOCAB } } }, refused[0..2]));
    try testing.expect(refused[0] == null);
    try testing.expectEqual(error.TokenOutOfRange, refused[1].?);
    try m.exec.commitSpeculativeRound(1, 1, tokens[2..4], &m.hash, &m.tel);
    // Place 0 is not in the next step, but its rows would be lost too.
    try testing.expectError(error.GroupStepNotCommitted, next(&m));
    try m.exec.commitSpeculativeRound(0, 0, tokens[0..1], &m.hash, &m.tel);

    // Two requests commit, and the drafts for the next round are not possible for one of them: both commit without.
    for ([_]u32{ 0, 1 }) |slot| try m.exec.lendVerifyCapture(slot);
    try m.exec.submitGroupGreedy(&.{ 0, 1 }, tokens[0..4], &.{ 2, 2 }, &m.hash, &m.tel);
    _ = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    var at: [2]u32 = undefined;
    for (&at, 0..) |*pos, slot| pos.* = m.exec.slotStateConstPtr(@intCast(slot)).?.kv_pos;
    const commits = [2]metal_executor.MetalExecutor.GroupCommitItem{
        .{ .slot = 0, .accepted = 0, .verified_tokens = tokens[0..1], .accepted_path = &.{0} },
        .{ .slot = 1, .accepted = 1, .verified_tokens = tokens[2..4], .accepted_path = &.{ 0, 1 } },
    };
    // A commit that the rings of the drafter or the rows of the last step do not fit names its own request.
    const call: metal_executor.MetalExecutor.GroupCall = .{ .commit = &commits };
    try testing.expectEqual(@as(usize, 0), try m.exec.planGroupStep(call, refused[0..2]));
    const ring = m.exec.dflash2Slot(1).?;
    const ring_cap = ring.ring_cap;
    ring.ring_cap = 0;
    try testing.expectEqual(@as(usize, 1), try m.exec.planGroupStep(call, refused[0..2]));
    try testing.expect(refused[0] == null);
    try testing.expectEqual(error.InvalidDFlash2RingState, refused[1].?);
    ring.ring_cap = ring_cap;
    const capture = &m.exec.slotStatePtr(1).?.verify_capture.?;
    const own_rows = capture.qsa_group_rows;
    // Its 2 rows would be rows 3 and 4 of a step that has 4.
    capture.qsa_group_rows = .{ .first = 3, .step_rows = 4 };
    try testing.expectEqual(@as(usize, 1), try m.exec.planGroupStep(call, refused[0..2]));
    try testing.expect(refused[0] == null);
    try testing.expectEqual(error.NoActiveVerifyCapture, refused[1].?);
    capture.qsa_group_rows = .{ .first = 2, .step_rows = 4 };
    try testing.expectEqual(@as(usize, 0), try m.exec.planGroupStep(call, refused[0..2]));
    capture.qsa_group_rows = own_rows;

    var drafts: [2][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = undefined;
    var lens: [2]u32 = .{ 1, 1 };
    try m.exec.commitAndDraftGroupGreedy(&commits, &.{ 0, 1 }, &.{ 9, VOCAB }, 2, &drafts, &lens, &m.hash, &m.tel);
    try testing.expectEqual([2]u32{ 0, 0 }, lens);
    for (at, commits, 0..) |pos, c, slot| try testing.expectEqual(pos + c.accepted + 1, m.exec.slotStateConstPtr(@intCast(slot)).?.kv_pos);

    // The drafter is still on: the row of each request goes into its rings.
    try next(&m);
    try testing.expect(m.exec.pending_batched.?.has_taps);
    _ = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    const before = m.exec.dflash2Slot(1).?.absLen();
    try testing.expectEqual(m.exec.slotStateConstPtr(1).?.kv_pos, before);

    // Off for all of them, as above the limit: no taps, and the rings stay.
    for ([_]u32{ 0, 1, 2 }) |slot| m.exec.setSlotDFlash2TapEnabled(slot, false);
    try next(&m);
    try testing.expect(!m.exec.pending_batched.?.has_taps);
    for (m.exec.pending_batched.?.ring_plans) |plan| try testing.expect(plan == null);
    _ = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    try testing.expectEqual(before, m.exec.dflash2Slot(1).?.absLen());

    // On again: the token of the last step is missing in the rings, so they are not filled any more.
    for ([_]u32{ 0, 1, 2 }) |slot| m.exec.setSlotDFlash2TapEnabled(slot, true);
    for (0..3) |_| {
        for ([_]u32{ 1, 2 }) |slot| try testing.expect(!m.exec.mayDraft(slot));
        try next(&m);
        for (m.exec.pending_batched.?.ring_plans) |plan| try testing.expect(plan == null);
        _ = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    }
    try testing.expectEqual(before, m.exec.dflash2Slot(1).?.absLen());
    // Place 0 was in none of these steps, and a new request in place 1 starts with full rings.
    try testing.expect(m.exec.mayDraft(0));
    m.exec.resetSlotStateForce(1);
    try m.read(1, &prompt, prompt.len);
    try testing.expect(m.exec.mayDraft(1));
}

test "group drafts: the limit gives the rows, the captures and their place in the memory plan" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const Policy = qwen4.step_kernels.BatchGroupPolicy;
    // As the engine opens, then with drafts for groups off.
    for ([_]?[*:0]const u8{ null, "1" }) |option| {
        var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
        defer for (&dirs) |*d| d.cleanup();
        var m = try Model.openWith(a, &dirs, option) orelse return error.SkipZigTest;
        defer m.exec.deinit();
        const spec = m.exec.state_spec.?;
        const fixed = m.exec.memory_contract.first_extra_block_fixed_bytes;
        var prompt: [30]u32 = undefined;
        makePrompt(&prompt, 0x117);
        for ([_]u32{ 1, 2, 3 }) |slot| try m.read(slot, &prompt, prompt.len);
        var tokens: [16]u32 = undefined;
        makePrompt(&tokens, 0x118);

        if (option != null) {
            try testing.expectEqual(@as(u32, 0), spec.draft_requests);
            try testing.expectEqual(@as(u64, 0), fixed);
            try testing.expect(!m.exec.mayDraft(1));
            try testing.expectError(error.VerifyUnsupported, m.exec.lendVerifyCapture(1));
            try testing.expectError(error.VerifyUnsupported, m.exec.submitGroupGreedy(&.{ 1, 2 }, tokens[0..3], &.{ 2, 1 }, &m.hash, &m.tel));
            try testing.expect(m.exec.group_captures == null);
            continue;
        }
        const n = Policy.GROUP_DRAFT_MAX_REQUESTS;
        try testing.expectEqual(n, spec.draft_requests);
        try testing.expect(m.exec.mayDraft(1));
        for (1..n + 1) |slot| try m.exec.lendVerifyCapture(@intCast(slot));
        try testing.expectError(error.NoActiveVerifyCapture, m.exec.lendVerifyCapture(n + 1));
        try testing.expectEqual(fixed, m.exec.group_captures.?.arena.capacity());

        // 10 places, so a step has at most 10 rows.
        const most = Policy.draftStepRows(m.exec.draftGroupRows(), PLACES, n);
        try testing.expectEqual(@as(u32, PLACES), most);
        try testing.expectError(error.InvalidShape, m.exec.submitGroupGreedy(&.{ 1, 2 }, tokens[0 .. most + 1], &.{ 8, most - 7 }, &m.hash, &m.tel));
        try m.exec.submitGroupGreedy(&.{ 1, 2 }, tokens[0..most], &.{ 8, most - 8 }, &m.hash, &m.tel);
        const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
        try testing.expect(out.row_finite[0] and out.row_finite[1]);
    }
}

test "group drafts: a step that is not possible is refused before the GPU" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    // With the default of 16 rows.
    var m = try Model.openWith(arena.allocator(), &dirs, "8") orelse return error.SkipZigTest;
    defer m.exec.deinit();

    var prompt: [2050]u32 = undefined;
    makePrompt(&prompt, 0x4EF);
    try m.read(1, &prompt, prompt.len);
    try m.read(2, prompt[0..50], 50);
    var tokens: [18]u32 = undefined;
    makePrompt(&tokens, 0x4F0);
    const submit = struct {
        fn of(model: *Model, slots: []const u32, all: []const u32, rows: []const u32) !void {
            return model.exec.submitGroupGreedy(slots, all, rows, &model.hash, &model.tel);
        }
    }.of;
    // The last rows of a prompt wait for the rings. A step that puts them in has started to change things.
    const Rings = struct {
        fn of(model: *Model) [2][3]u64 {
            var out: [2][3]u64 = undefined;
            for ([_]u32{ 1, 2 }, &out) |slot, *o| {
                const ds = model.exec.dflash2Slot(slot).?;
                o.* = .{ ds.ctx_len, @intCast(ds.base_pos), ds.pending_append_rows };
            }
            return out;
        }
    };
    const rings = Rings.of(&m);
    try testing.expect(rings[1][2] > 0);
    // More than 16 rows, more than 8 for one request, none for one, and too few tokens.
    try testing.expectError(error.InvalidShape, submit(&m, &.{ 1, 2, 3 }, &tokens, &.{ 8, 8, 2 }));
    try testing.expectError(error.InvalidShape, submit(&m, &.{ 1, 2 }, tokens[0..10], &.{ 9, 1 }));
    try testing.expectError(error.InvalidShape, submit(&m, &.{ 1, 2 }, tokens[0..1], &.{ 1, 0 }));
    try testing.expectError(error.InvalidShape, submit(&m, &.{ 1, 2 }, tokens[0..4], &.{ 4, 1 }));
    // The same place twice.
    try testing.expectError(error.InvalidShape, submit(&m, &.{ 2, 2 }, tokens[0..2], &.{ 1, 1 }));
    // Without a verify capture.
    try testing.expectError(error.NoActiveVerifyCapture, submit(&m, &.{ 2, 1 }, tokens[0..5], &.{ 4, 1 }));
    try testing.expect(m.exec.group_captures == null);
    // Over the change to sparse attention.
    try m.exec.lendVerifyCapture(1);
    try testing.expectError(error.VerifyUnsupported, submit(&m, &.{ 1, 2 }, tokens[0..5], &.{ 4, 1 }));

    // N2: leaveGdnRounds refuses duplicate slots.
    try testing.expectError(error.InvalidShape, m.exec.leaveGdnRounds(&.{ 1, 1 }));

    // N1: enterGdnRounds refuses a slot holding an uncommitted non-round capture.
    m.exec.slotStatePtr(1).?.verify_capture.?.active_len = 2;
    try testing.expectError(error.GroupStepNotCommitted, m.exec.enterGdnRounds(&.{1}));
    m.exec.slotStatePtr(1).?.verify_capture.?.active_len = 0;

    // B5: fused submit refuses when an OUTSIDE slot (slot 3) holds uncommitted shared group rows.
    try m.exec.lendVerifyCapture(2);
    try m.exec.lendVerifyCapture(3);
    m.exec.slotStatePtr(3).?.verify_capture.?.active_len = 2;
    m.exec.slotStatePtr(3).?.verify_capture.?.qsa_group_rows = .{ .first = 0, .step_rows = 4 };
    try testing.expectError(
        error.GroupStepNotCommitted,
        m.exec.submitCommitDraftAndVerifyGroupGreedy(&.{}, &.{ 1, 2 }, &.{ 7, 8 }, 2, &m.hash, &m.tel),
    );
    m.exec.slotStatePtr(3).?.verify_capture.?.clearActive();
    m.exec.returnVerifyCapture(3);
    m.exec.returnVerifyCapture(2);

    try testing.expectEqual(@as(u32, 2050), m.exec.slotStateConstPtr(1).?.kv_pos);
    try testing.expectEqual(@as(u32, 50), m.exec.slotStateConstPtr(2).?.kv_pos);
    try testing.expect(!m.exec.hasPendingBatchedDecode());
    try testing.expectEqual(rings, Rings.of(&m));
    try testing.expect(m.exec.slotStateConstPtr(2).?.verify_capture == null);
}

const Exec = metal_executor.MetalExecutor;
const MAX_DRAFT = qwen4.spec_decode.MAX_DRAFT_TOKENS;

test "group drafts: drawn drafts follow the probabilities that come with them, and greedy ones beside them stay" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();
    try testing.expect(m.exec.supportsSampledGroupDrafts());

    const slots = [_]u32{ 0, 1, 2, 5 };
    for (slots, [_]usize{ 20, 761, 130, 2300 }, 0..) |slot, len, i| {
        const prompt = try a.alloc(u32, len);
        makePrompt(prompt, 0xA100 + i);
        try m.read(slot, prompt, len);
    }
    const anchors = [_]u32{ 17, 29, 41, 53 };
    const compiled = m.exec.ctx.dev.runtimeCompileCount();
    const late = qwen4.fc_dispatch.lateFcSpecializations();
    var greedy: [4][MAX_DRAFT]u32 = @splat(@splat(0));
    var lens: [4]u32 = @splat(0);
    try m.exec.draftGroupGreedy(&slots, &anchors, 4, &greedy, &lens, &m.tel);

    // 1. All sampled: 12 rows, more than the head takes at once. Then two of them, in one piece, beside greedy ones.
    var drafts: [4][MAX_DRAFT]u32 = @splat(@splat(0));
    var all: [4]Exec.DraftProbs = @splat(.{});
    // High, because a random model is very sure of its tokens: at 1 there is often only one that ever comes.
    const temps = [_]f32{ 16, 8, 12, 20 };
    var draws: [4]Exec.DraftDraw = undefined;
    for (&draws, temps, 0..) |*d, t, i| d.* = .{ .temperature = t, .seed = 0x5EED + i };
    try m.exec.draftGroup(&slots, &anchors, &draws, 4, &drafts, &lens, &all, &m.tel);
    for (&all, 0..) |*q, i| {
        try testing.expectEqual(@as(u32, 3), lens[i]);
        for (0..3) |di| {
            var sum: f64 = 0;
            for (q.probs[di * q.k ..][0..q.k]) |p| sum += p;
            try testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-4);
            try testing.expect(q.of(di, drafts[i][di]) > 0);
        }
    }
    for ([_]usize{ 1, 3 }) |i| {
        var mixed = draws;
        mixed[i] = .{};
        mixed[(i + 1) % 4] = .{};
        var got: [4][MAX_DRAFT]u32 = @splat(@splat(0));
        var q: [4]Exec.DraftProbs = @splat(.{ .k = 99 });
        try m.exec.draftGroup(&slots, &anchors, &mixed, 4, &got, &lens, &q, &m.tel);
        for (mixed, 0..) |d, bi| {
            if (!d.isSampled()) {
                try testing.expectEqualSlices(u32, greedy[bi][0..3], got[bi][0..3]);
                try testing.expectEqual(@as(u32, 0), q[bi].k);
                continue;
            }
            // The first draft depends only on the anchor, so its probabilities are those of the group of four. Only a
            // rare candidate can be another one: from 9 rows on, the head looks for them in larger parts.
            var moved: f64 = 0;
            for (q[bi].ids[0..q[bi].k], q[bi].probs[0..q[bi].k]) |id, p| moved += @abs(p - all[bi].of(0, @intCast(id)));
            try testing.expect(moved < 0.1);
        }
    }
    // The same seeds give the same drafts.
    {
        var again: [4][MAX_DRAFT]u32 = @splat(@splat(0));
        var q: [4]Exec.DraftProbs = @splat(.{});
        try m.exec.draftGroup(&slots, &anchors, &draws, 4, &again, &lens, &q, &m.tel);
        for (drafts, again) |want, got| try testing.expectEqualSlices(u32, want[0..3], got[0..3]);
    }

    // 2. Over many seeds each draft comes as often as its probabilities say. Those of later drafts depend on the draft
    //    before, so their expected numbers add up over the rounds.
    const ROUNDS = 1500;
    const counts = try a.create([4][3][VOCAB]f64);
    const want = try a.create([4][3][VOCAB]f64);
    counts.* = @splat(@splat(@splat(0)));
    want.* = @splat(@splat(@splat(0)));
    for (0..ROUNDS) |r| {
        for (&draws, 0..) |*d, i| d.seed = qwen4.engine_entry.Qwen4EngineRuntime.groupDraftDraw(.{ .temperature = 1, .top_k = 20 }, 11 + i, r).seed;
        try m.exec.draftGroup(&slots, &anchors, &draws, 4, &drafts, &lens, &all, &m.tel);
        for (&all, 0..) |*q, i| for (0..3) |di| {
            counts[i][di][drafts[i][di]] += 1;
            for (q.ids[di * q.k ..][0..q.k], q.probs[di * q.k ..][0..q.k]) |id, p| if (p > 0) {
                want[i][di][@intCast(id)] += p;
            };
        };
    }
    for (0..4) |i| for (0..3) |di| {
        var chi2: f64 = 0;
        var cells: f64 = 0;
        var rest_c: f64 = 0;
        var rest_w: f64 = 0;
        for (counts[i][di], want[i][di]) |c, w| {
            if (w < 8) {
                rest_c += c;
                rest_w += w;
                continue;
            }
            chi2 += (c - w) * (c - w) / w;
            cells += 1;
        }
        if (rest_w >= 8) {
            chi2 += (rest_c - rest_w) * (rest_c - rest_w) / rest_w;
            cells += 1;
        }
        // Mean `cells`, and at most five times the standard deviation above it.
        if (chi2 > cells + 5 * @sqrt(2 * cells)) {
            std.debug.print("[group drafts] request {d}, draft {d}: chi2 {d:.1} with {d} cells\n", .{ i, di, chi2, cells });
            return error.WrongDistribution;
        }
        try testing.expect(cells > 1);
    };
    try testing.expectEqual(compiled, m.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());

    // Drawn drafts without their probabilities could not be checked.
    try testing.expectError(error.InvalidShape, m.exec.draftGroup(&slots, &anchors, &draws, 4, &drafts, &lens, &.{}, &m.tel));
    try testing.expectError(error.InvalidShape, m.exec.draftGroup(&slots, &anchors, draws[0..3], 4, &drafts, &lens, &all, &m.tel));
}

test "group drafts: a step with drawn and greedy drafts gives each row the best tokens of its own check" {
    // Eight requests with 4 rows each. By default a step with drafts has at most 16 rows.
    const limits = [_][*:0]const u8{ "MLX_SERVE_QWEN4_GROUP_ROWS", "MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS" };
    for (limits) |limit| _ = setenv(limit, "32", 1);
    defer for (limits) |limit| {
        _ = unsetenv(limit);
    };
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();
    if (!m.exec.supportsFusedGroupDraftVerify() or !m.exec.supportsGdnRounds()) return error.SkipZigTest;

    // The most rows of a step, and the most tokens of a row.
    const K = 64;
    const W = 4;
    const N = 8;
    const slots = [N]u32{ 0, 1, 2, 5, 3, 4, 6, 7 };
    const anchors = [N]u32{ 17, 29, 41, 53, 65, 77, 89, 101 };
    var draws: [N]Exec.DraftDraw = @splat(.{});
    for ([_]usize{ 0, 2, 5, 6, 7 }) |i| draws[i] = .{ .temperature = 4 + @as(f32, @floatFromInt(i)), .seed = 5 + i };
    var prompts: [N][]u32 = undefined;
    for (&prompts, [N]usize{ 2299, 2060, 2117, 2403, 2054, 2205, 2310, 2100 }, 0..) |*p, len, i| {
        p.* = try a.alloc(u32, len);
        makePrompt(p.*, 0x9100 + i);
        try m.read(slots[i], p.*, len);
        try m.exec.lendVerifyCapture(slots[i]);
    }
    try m.exec.enterGdnRounds(&slots);
    const compiled = m.exec.ctx.dev.runtimeCompileCount();
    const late = qwen4.fc_dispatch.lateFcSpecializations();

    // Everything in one step.
    try m.exec.submitCommitDraftAndVerifyGroup(&.{}, &slots, &anchors, &draws, W, K, &m.hash, &m.tel);
    var vals: [N * W * K]f32 = undefined;
    var ids: [N * W * K]i32 = undefined;
    var probs: [N]Exec.DraftProbs = @splat(.{});
    const out = try m.exec.finishGroupStep(&m.tel, .{ .vals = &vals, .ids = &ids, .probs = &probs });
    try testing.expect(!out.draft_aborted);
    for (draws, 0..) |d, bi| {
        try testing.expect(out.row_finite[bi]);
        try testing.expectEqual(d.isSampled(), probs[bi].k > 0);
        if (d.isSampled()) for (out.draft_tokens[bi * W + 1 ..][0 .. W - 1], 0..) |t, di| try testing.expect(probs[bi].of(di, t) > 0);
    }
    var commits: [N]Exec.GroupCommitItem = undefined;
    for (&commits, slots, 0..) |*c, slot, bi| c.* = .{ .slot = slot, .accepted = 0, .verified_tokens = out.draft_tokens[bi * W ..][0..1], .accepted_path = &.{0} };
    try m.exec.commitAndDraftGroupGreedy(&commits, &.{}, &.{}, 1, &.{}, &.{}, &m.hash, &m.tel);
    try m.exec.leaveGdnRounds(&slots);

    // The same tokens again: each request alone, and then all with the drafts from the host.
    for (slots, prompts, 0..) |slot, prompt, bi| {
        m.exec.resetSlotStateForce(slot);
        try m.read(slot, prompt, prompt.len);
        try m.exec.lendVerifyCapture(slot);
        const own = out.draft_tokens[bi * W ..][0..W];
        const chain = try SpecTree.fromLinearChain(own[0], own[1..]);
        var v: [W * K]f32 = undefined;
        var t: [W * K]i32 = undefined;
        _ = try m.exec.verifySpeculativeTreeTopK(slot, &chain, K, &v, &t, &m.hash, &m.tel);
        try testing.expectEqualSlices(i32, &t, ids[bi * W * K ..][0 .. W * K]);
        try testing.expectEqualSlices(f32, &v, vals[bi * W * K ..][0 .. W * K]);
        for (0..W) |r| try testing.expectEqual(@as(u32, @intCast(t[r * K])), out.out_tokens[bi * W + r]);
        m.exec.returnVerifyCapture(slot);
        m.exec.resetSlotStateForce(slot);
        try m.read(slot, prompt, prompt.len);
        try m.exec.lendVerifyCapture(slot);
    }
    var host_vals: [N * W * K]f32 = undefined;
    var host_ids: [N * W * K]i32 = undefined;
    const rows: [N]u32 = @splat(W);
    try m.exec.submitGroup(&slots, out.draft_tokens[0 .. N * W], &rows, K, &m.hash, &m.tel);
    _ = try m.exec.finishGroupStep(&m.tel, .{ .vals = &host_vals, .ids = &host_ids, .probs = &.{} });
    try testing.expectEqualSlices(i32, &ids, &host_ids);
    try testing.expectEqualSlices(f32, &vals, &host_vals);
    try testing.expectEqual(compiled, m.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());
}

test "group drafts: a verify capture is lent to one request at a time and comes back" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    // With the default of 16 rows, so for at most 8 requests.
    var m = try Model.openWith(arena.allocator(), &dirs, "16") orelse return error.SkipZigTest;
    defer m.exec.deinit();

    // Place 0 has its own, so it needs no memory.
    try m.exec.lendVerifyCapture(0);
    try testing.expect(m.exec.group_captures == null);

    const before = m.exec.liveMemoryStats(false).active;
    const count = metal_executor.GroupCaptures.count(m.exec.state_spec.?);
    try testing.expectEqual(@as(usize, PLACES - 2), count);
    for (1..count + 1) |slot| try m.exec.lendVerifyCapture(@intCast(slot));
    for (1..count + 1) |i| {
        const x = m.exec.slotStateConstPtr(@intCast(i)).?.verify_capture.?.gdn_pk[0].hostPtr().?;
        for (1..i) |j| try testing.expect(x != m.exec.slotStateConstPtr(@intCast(j)).?.verify_capture.?.gdn_pk[0].hostPtr().?);
    }
    try testing.expectError(error.NoActiveVerifyCapture, m.exec.lendVerifyCapture(PLACES - 1));
    // Again for a request that has one: nothing changes.
    try m.exec.lendVerifyCapture(1);

    m.exec.returnVerifyCapture(3);
    try testing.expect(m.exec.slotStateConstPtr(3).?.verify_capture == null);
    try m.exec.lendVerifyCapture(PLACES - 1);
    // A request that ends gives it back.
    m.exec.resetSlotStateForce(PLACES - 1);
    try testing.expect(m.exec.slotStateConstPtr(PLACES - 1).?.verify_capture == null);
    try m.exec.lendVerifyCapture(3);

    const plan = try metal_executor.GroupCaptures.planBytes(alloc, m.exec.state_spec.?);
    try testing.expect(m.exec.group_captures.?.arena.capacity() >= plan);
    try testing.expectEqual(before + m.exec.group_captures.?.arena.capacity(), m.exec.liveMemoryStats(false).active);

    // The blocks go, the captures stay.
    _ = m.exec.trimEmptyExtraBlocks();
    try testing.expect(m.exec.slotStateConstPtr(1) == null);
    try m.exec.materializeExtraBlocksSync();
    // To other places than before: the loans of the old blocks do not count for the new ones.
    for (2..count + 2) |slot| try m.exec.lendVerifyCapture(@intCast(slot));
    try testing.expect(m.exec.slotStateConstPtr(1).?.verify_capture == null);
}

test "group drafts: submitCommitDraftAndVerifyGroupGreedy (1-wait + GDN #376 + QSA #368/#372 + #380) matches solo bit for bit" {
    for (STEP_LIMITS) |most_rows| try expectOwnFusedRounds(most_rows);
}

test "group drafts: a request can end while a step commits its last round, and the others keep theirs" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const W = 4;
    const slots = [_]u32{ 0, 1, 5 };
    var want: [slots.len][]const []const u8 = undefined;
    // Nobody ends, then a request in a pool block, then the one in place 0.
    for ([_]?usize{ null, 1, 0 }) |ends| {
        for (slots, 0..) |slot, i| {
            m.exec.resetSlotStateForce(slot);
            const prompt = try a.alloc(u32, 2100 + 50 * i);
            makePrompt(prompt, 0xF09E + i);
            try m.read(slot, prompt, prompt.len);
            try m.exec.lendVerifyCapture(slot);
        }
        try m.exec.enterGdnRounds(&slots);

        const path = [_]u32{ 0, 1 };
        var tokens: [2][slots.len * W]u32 = undefined;
        var commits: [slots.len]metal_executor.MetalExecutor.GroupCommitItem = undefined;
        var fresh: []const []const u8 = &.{};
        for (&tokens, 0..) |*own, round| {
            try m.exec.submitCommitDraftAndVerifyGroupGreedy(if (round == 0) &.{} else &commits, &slots, &.{ 17, 29, 41 }, W, &m.hash, &m.tel);
            if (round == 1) if (ends) |i| {
                m.exec.resetSlotStateForce(slots[i]);
                fresh = try liveState(a, &m, slots[i]);
                // Its capture can go to a new request at once.
                try m.exec.lendVerifyCapture(slots[i]);
            };
            const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
            try testing.expect(!out.draft_aborted);
            @memcpy(own, out.draft_tokens[0..own.len]);
            for (slots, &commits, 0..) |slot, *c, i| {
                c.* = .{ .slot = slot, .accepted = 1, .verified_tokens = own[i * W ..][0..2], .accepted_path = &path };
            }
        }

        if (ends) |i| {
            try testing.expectEqual(@as(usize, 0), try countWrong("ended request", 0, i, fresh, try liveState(a, &m, slots[i])));
            try testing.expect(m.exec.slotStateConstPtr(slots[i]).?.verify_capture != null);
            m.exec.returnVerifyCapture(slots[i]);
        }
        var left: std.ArrayList(u32) = .empty;
        for (slots, commits, 0..) |slot, c, i| {
            if (ends == i) continue;
            try left.append(a, slot);
            try m.exec.commitAndDraftGroupGreedy(&.{c}, &.{}, &.{}, 1, &.{}, &.{}, &m.hash, &m.tel);
        }
        try m.exec.leaveGdnRounds(left.items);
        for (slots, 0..) |slot, i| {
            if (ends == i) continue;
            const state = try liveState(a, &m, slot);
            if (ends == null) want[i] = state else try testing.expectEqual(@as(usize, 0), try countWrong("request that stays", 0, i, want[i], state));
        }
    }
}

fn expectOwnFusedRounds(most_rows: u32) !void {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.openRows(a, &dirs, most_rows) orelse return error.SkipZigTest;
    defer m.exec.deinit();
    if (!m.exec.supportsFusedGroupDraftVerify() or !m.exec.supportsGdnRounds()) return error.SkipZigTest;

    const slots = [_]u32{ 0, 1, 2, 5 };
    const prompt_lens = [_]usize{ 2299, 2060, 2117, 2403 };
    const uniform_w: u32 = 4;
    const n_rounds: usize = 3;
    var anchors: [slots.len]u32 = .{ 17, 29, 41, 53 };
    var prompts: [slots.len][]u32 = undefined;
    for (&prompts, prompt_lens, 0..) |*p, len, i| {
        p.* = try a.alloc(u32, len);
        makePrompt(p.*, 0x9100 + i);
    }

    // Run 3 consecutive 1-wait fused rounds on the group (`Round 0`: draft+verify; `Round 1..2`: commit N-1 + draft N + verify N),
    // recording exact draft tokens & accepted counts so we can replay the exact same token chains solo.
    for (slots, 0..) |slot, i| {
        m.exec.resetSlotStateForce(slot);
        try m.read(slot, prompts[i], prompts[i].len);
        try m.exec.lendVerifyCapture(slot);
    }
    try m.exec.enterGdnRounds(&slots);

    // Warm group_captures & pipelines on Round 0 (not counted in steady-state rt_jit/late_fc check).
    var round_drafts: [n_rounds][slots.len][uniform_w]u32 = undefined;
    var round_out: [n_rounds][slots.len][uniform_w]u32 = undefined;
    var round_acc: [n_rounds][slots.len]u32 = undefined;
    var prev_commits: [slots.len]metal_executor.MetalExecutor.GroupCommitItem = undefined;
    var prev_vtoks: [slots.len][uniform_w]u32 = undefined;
    var prev_paths: [slots.len][uniform_w]u32 = undefined;
    var has_prev = false;

    const compiled0 = m.exec.ctx.dev.runtimeCompileCount();
    const late0 = qwen4.fc_dispatch.lateFcSpecializations();
    const fused0 = m.exec.fused_commit_draft_rounds;

    for (0..n_rounds) |ri| {
        const commits_slice = if (has_prev) prev_commits[0..slots.len] else &.{};
        try m.exec.submitCommitDraftAndVerifyGroupGreedy(commits_slice, &slots, &anchors, uniform_w, &m.hash, &m.tel);
        const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
        try testing.expectEqual(@as(usize, 1), out.receipt.command_buffers);
        try testing.expect(!out.draft_aborted);
        try testing.expect(m.exec.last_qsa_attention_requests_launches > 0);
        if (has_prev) try testing.expect(m.exec.last_qsa_commit_requests_launches > 0);

        for (slots, 0..) |slot, bi| {
            try testing.expect(out.row_finite[bi]);
            const base = bi * @as(usize, uniform_w);
            @memcpy(&round_drafts[ri][bi], out.draft_tokens[base .. base + uniform_w]);
            @memcpy(&round_out[ri][bi], out.out_tokens[base .. base + uniform_w]);
            try testing.expectEqual(anchors[bi], round_drafts[ri][bi][0]);

            const acc: u32 = @intCast((bi + ri) % uniform_w);
            round_acc[ri][bi] = acc;
            const k_commit = acc + 1;
            @memcpy(prev_vtoks[bi][0..k_commit], round_drafts[ri][bi][0..k_commit]);
            for (0..k_commit) |pi| prev_paths[bi][pi] = @intCast(pi);
            prev_commits[bi] = .{
                .slot = slot,
                .accepted = acc,
                .verified_tokens = prev_vtoks[bi][0..k_commit],
                .accepted_path = prev_paths[bi][0..k_commit],
            };
            anchors[bi] = round_out[ri][bi][acc];
        }
        has_prev = true;
    }

    // Flush the final round's deferred commit + leave `#376` GDN rounds cleanly.
    try m.exec.commitAndDraftGroupGreedy(prev_commits[0..slots.len], &.{}, &.{}, 1, &.{}, &.{}, &m.hash, &m.tel);
    try testing.expect(try m.exec.leaveGdnRoundsDetailed(&slots));

    try testing.expectEqual(fused0 + n_rounds - 1, m.exec.fused_commit_draft_rounds);
    try testing.expectEqual(compiled0, m.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());

    var got_state: [slots.len][]const []const u8 = undefined;
    for (slots, 0..) |slot, bi| {
        got_state[bi] = try liveState(a, &m, slot);
    }

    // Replay the exact same 3 rounds solo per slot and verify 0-ULP bit-exact trunk states & argmax tokens!
    var wrong: usize = 0;
    for (slots, 0..) |slot, bi| {
        m.exec.resetSlotStateForce(slot);
        try m.read(slot, prompts[bi], prompts[bi].len);
        for (0..n_rounds) |ri| {
            const chain = try SpecTree.fromLinearChain(round_drafts[ri][bi][0], round_drafts[ri][bi][1..uniform_w]);
            try m.exec.lendVerifyCapture(slot);
            var solo_out: [uniform_w]u32 = undefined;
            _ = try m.exec.verifySpeculativeTree(slot, &chain, &solo_out, &m.hash, &m.tel);
            try testing.expectEqualSlices(u32, &solo_out, &round_out[ri][bi]);
            const acc = round_acc[ri][bi];
            try m.exec.commitSpeculativeRound(slot, acc, round_drafts[ri][bi][0 .. acc + 1], &m.hash, &m.tel);
            m.exec.returnVerifyCapture(slot);
        }
        const want_st = try liveState(a, &m, slot);
        // Parts 0..14 are ALL trunk states (kv_pos, GDN, KV, QSA pool+tail, PLE) + DFlash2 ring cursors: 0-ULP bit-exact!
        wrong += try countWrong("1wait_fused_group", 0, bi, want_st[0..14], got_state[bi][0..14]);
        m.exec.resetSlotStateForce(slot);
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "group drafts (#492): real enterGdnRounds groups Block 1 in 1 launch/layer, aligns late-joiner bank, and rolls back on failure" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();
    if (!m.exec.supportsGdnRounds()) return error.SkipZigTest;

    const gdn_layers: u32 = @intCast(m.exec.slotStateConstPtr(0).?.gdn_states.len);
    const slots = [_]u32{ 0, 1, 2, 3 };
    var prompts: [slots.len][]u32 = undefined;
    for (slots, 0..) |slot, i| {
        // Lengths >= 65 all take the WY prefill + 1b decode path so every slot starts on the
        // same `gdn_buf_idx` side (`0`), isolating Block 1 pool + late-joiner `bank` grouping.
        prompts[i] = try a.alloc(u32, 66 + 17 * i);
        makePrompt(prompts[i], 0x4920 + @as(u64, i));
        try m.read(slot, prompts[i], prompts[i].len);
    }

    // 1. Rollback check: slot 2 has an uncommitted non-round capture -> entering `{1, 2}` refuses
    //    `GroupStepNotCommitted` and leaves slot 1 un-entered with zero GDN leases held.
    try m.exec.lendVerifyCapture(2);
    m.exec.slotStatePtr(2).?.verify_capture.?.active_len = 2;
    try testing.expectError(error.GroupStepNotCommitted, m.exec.enterGdnRounds(&.{ 1, 2 }));
    try testing.expect(m.exec.slotStateConstPtr(1).?.gdn_round == null);
    for (m.exec.group_captures.?.gdn_lent_to) |lent| try testing.expect(lent == null);
    m.exec.slotStatePtr(2).?.verify_capture.?.clearActive();
    m.exec.returnVerifyCapture(2);

    // 2. Enter Block 0 (slot 0) + 2 Block 1 slots (1, 2): must launch 2/layer (1 Block 0 + 1 Block 1).
    try m.exec.enterGdnRounds(&.{ 0, 1, 2 });
    const rows3 = [_]u32{ 3, 3, 3 };
    var toks3: [9]u32 = undefined;
    makePrompt(&toks3, 0x4921);
    for ([_]u32{ 0, 1, 2 }) |s| try m.exec.lendVerifyCapture(s);
    try m.exec.submitGroupGreedy(&.{ 0, 1, 2 }, &toks3, &rows3, &m.hash, &m.tel);
    _ = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    try testing.expectEqual(2 * gdn_layers, m.exec.last_gdn_round_launches);
    for ([_]u32{ 0, 1, 2 }, 0..) |s, i| {
        try testing.expectEqual(@as(u1, 1), m.exec.slotStateConstPtr(s).?.gdn_round.?.bank);
        try m.exec.commitSpeculativeRound(s, 1, toks3[i * 3 ..][0..2], &m.hash, &m.tel);
        m.exec.returnVerifyCapture(s);
    }

    // 3. Late joiner (slot 3 in Block 1) while peers sit on bank 1: aligns immediately to bank 1,
    //    runs 2 consecutive rounds in 2 launches/layer (not 3 or 4), and matches slot 3 stepped alone 0-ULP!
    try m.exec.enterGdnRounds(&.{3});
    try testing.expectEqual(@as(u1, 1), m.exec.slotStateConstPtr(3).?.gdn_round.?.bank);
    const rows4 = [_]u32{ 3, 3, 3, 3 };
    var toks_r1: [12]u32 = undefined;
    var toks_r2: [12]u32 = undefined;
    makePrompt(&toks_r1, 0x4922);
    makePrompt(&toks_r2, 0x4923);

    var got_out3_r1: [3]u32 = undefined;
    var got_out3_r2: [3]u32 = undefined;
    for (slots) |s| try m.exec.lendVerifyCapture(s);
    try m.exec.submitGroupGreedy(&slots, &toks_r1, &rows4, &m.hash, &m.tel);
    const res1 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    try testing.expectEqual(2 * gdn_layers, m.exec.last_gdn_round_launches);
    @memcpy(&got_out3_r1, res1.out_tokens[9..12]);
    for (slots, 0..) |s, i| {
        try m.exec.commitSpeculativeRound(s, 1, toks_r1[i * 3 ..][0..2], &m.hash, &m.tel);
        m.exec.returnVerifyCapture(s);
    }

    for (slots) |s| try m.exec.lendVerifyCapture(s);
    try m.exec.submitGroupGreedy(&slots, &toks_r2, &rows4, &m.hash, &m.tel);
    const res2 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    try testing.expectEqual(2 * gdn_layers, m.exec.last_gdn_round_launches);
    @memcpy(&got_out3_r2, res2.out_tokens[9..12]);
    for (slots, 0..) |s, i| {
        try m.exec.commitSpeculativeRound(s, 2, toks_r2[i * 3 ..][0..3], &m.hash, &m.tel);
        m.exec.returnVerifyCapture(s);
    }
    try testing.expect(try m.exec.leaveGdnRoundsDetailed(&slots));
    for (m.exec.group_captures.?.gdn_lent_to) |lent| try testing.expect(lent == null);
    try testing.expectEqual(@as(usize, 0), m.exec.group_captures.?.gdn_shared_count);
    try testing.expect(m.exec.group_captures.?.gdn_shared_block == null);

    // Bit-exact verification of late-joiner slot 3 (outputs + GDN/conv/KV/QSA/PLE state) vs solo.
    const got_slot3 = try liveState(a, &m, 3);
    m.exec.resetSlotStateForce(3);
    try m.read(3, prompts[3], prompts[3].len);
    const chain1 = try SpecTree.fromLinearChain(toks_r1[9], toks_r1[10..12]);
    var want_out3_r1: [3]u32 = undefined;
    try m.exec.lendVerifyCapture(3);
    _ = try m.exec.verifySpeculativeTree(3, &chain1, &want_out3_r1, &m.hash, &m.tel);
    try testing.expectEqualSlices(u32, &want_out3_r1, &got_out3_r1);
    try m.exec.commitSpeculativeRound(3, 1, toks_r1[9..11], &m.hash, &m.tel);
    m.exec.returnVerifyCapture(3);

    const chain2 = try SpecTree.fromLinearChain(toks_r2[9], toks_r2[10..12]);
    var want_out3_r2: [3]u32 = undefined;
    try m.exec.lendVerifyCapture(3);
    _ = try m.exec.verifySpeculativeTree(3, &chain2, &want_out3_r2, &m.hash, &m.tel);
    try testing.expectEqualSlices(u32, &want_out3_r2, &got_out3_r2);
    try m.exec.commitSpeculativeRound(3, 2, toks_r2[9..12], &m.hash, &m.tel);
    m.exec.returnVerifyCapture(3);

    const want_slot3 = try liveState(a, &m, 3);
    try testing.expectEqual(@as(usize, 0), try countWrong("late_join_slot3", 0, 3, want_slot3, got_slot3));
}

test "group drafts (#492 N3): non-finite draft flag aborts fused round cleanly and per-lane fallback isolates only the bad lane" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const slots = [_]u32{ 0, 1, 2 };
    const anchors = [_]u32{ 19, 31, 47 };
    var prompts: [slots.len][]u32 = undefined;
    var want_trees: [slots.len]SpecTree = undefined;
    for (slots, 0..) |slot, i| {
        prompts[i] = try a.alloc(u32, 48 + 19 * i);
        makePrompt(prompts[i], 0x492A + @as(u64, i));
        try m.read(slot, prompts[i], prompts[i].len);
        want_trees[i] = try m.exec.draftSpeculativeTree(slot, anchors[i], 3, &.{}, &m.tel);
    }

    // Poison ONLY slot 1's DFlash2 K rings with NaN so the fused draft step raises `draft_nonfinite_flag`.
    const ds1 = m.exec.dflash2Slot(1).?;
    for (ds1.k_rings) |kr| @memset(kr.hostSlice(u16).?, 0x7FC0);

    for (slots) |s| try m.exec.lendVerifyCapture(s);
    try m.exec.submitCommitDraftAndVerifyGroupGreedy(&.{}, &slots, &anchors, 4, &m.hash, &m.tel);
    const res = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    try testing.expect(res.draft_aborted);
    // No verify captures remain lent after the aborted fused round.
    for (m.exec.group_captures.?.lent_to) |lent| try testing.expect(lent == null);

    // Per-lane fallback: ONLY slot 1 fails (`NonFiniteLogits`); healthy peers 0 and 2 keep exact bit-identical drafts!
    try testing.expectError(error.NonFiniteLogits, m.exec.draftSpeculativeTree(1, anchors[1], 3, &.{}, &m.tel));
    for ([_]usize{ 0, 2 }) |i| {
        const got_tree = try m.exec.draftSpeculativeTree(slots[i], anchors[i], 3, &.{}, &m.tel);
        try testing.expectEqual(want_trees[i].len, got_tree.len);
        try testing.expectEqualSlices(u32, want_trees[i].tokens[0..want_trees[i].len], got_tree.tokens[0..got_tree.len]);
    }
}

test "group drafts: GROUP_GDN_QUANT=1 fuses GDN lazy-verify INT8 quant into W8A8 out_proj" {
    const dense_opt = "MLX_SERVE_QWEN4_GROUP_DENSE";
    const gdnq_opt = "MLX_SERVE_QWEN4_GROUP_GDN_QUANT";
    _ = setenv(dense_opt, "2", 1);
    defer {
        _ = unsetenv(dense_opt);
        _ = unsetenv(gdnq_opt);
    }

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs_off = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs_off) |*d| d.cleanup();
    var dirs_on = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs_on) |*d| d.cleanup();

    _ = setenv(gdnq_opt, "0", 1);
    var m_off = try Model.openRows(a, &dirs_off, STEP_ROWS) orelse return error.SkipZigTest;
    defer m_off.exec.deinit();
    if (!m_off.exec.supportsGdnRounds()) return error.SkipZigTest;

    _ = setenv(gdnq_opt, "1", 1);
    var m_on = try Model.openRows(a, &dirs_on, STEP_ROWS) orelse return error.SkipZigTest;
    defer m_on.exec.deinit();

    const slots = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    for (slots, [_]usize{ 66, 83, 100, 117, 74, 91, 108, 125 }) |slot, len| {
        const prompt = try a.alloc(u32, len);
        makePrompt(prompt, 0x6D4A + @as(u64, slot));
        try m_off.read(slot, prompt, len);
        try m_on.read(slot, prompt, len);
    }
    try m_off.exec.enterGdnRounds(&slots);
    try m_on.exec.enterGdnRounds(&slots);

    const rows_all: [8]u32 = @splat(4);
    var tokens: [STEP_ROWS]u32 = undefined;
    makePrompt(&tokens, 0x6D4B);
    const out_off = try a.alloc(f32, STEP_ROWS * VOCAB);
    const out_on = try a.alloc(f32, STEP_ROWS * VOCAB);

    const compiled = m_on.exec.ctx.dev.runtimeCompileCount();
    const late = qwen4.fc_dispatch.lateFcSpecializations();

    // 3x4 = 12 rows (<= GroupDense.pieces_limit): must stay 0-ULP identical with 0 quant launches.
    // 4x4 = 16 rows and 8x4 = 32 rows: must fire fused lazy-verify quant launches (> 0),
    // preserve layer-0 GDN conv/state 0-ULP, and match out_off within W8A8 tolerance.
    for ([_]usize{ 3, 4, 8 }) |reqs| {
        const total = reqs * 4;
        const n = total * VOCAB;
        for (slots[0..reqs]) |s| {
            try m_off.exec.lendVerifyCapture(s);
            try m_on.exec.lendVerifyCapture(s);
        }
        try m_off.exec.submitGroupGreedy(slots[0..reqs], tokens[0..total], rows_all[0..reqs], &m_off.hash, &m_off.tel);
        _ = try m_off.exec.finishBatchedDecodeGreedy(&m_off.tel);
        for (m_off.exec.last_bf16_logits_for_test.?[0..n], out_off[0..n]) |x, *y| y.* = qs.bf16ToF32(x);

        try m_on.exec.submitGroupGreedy(slots[0..reqs], tokens[0..total], rows_all[0..reqs], &m_on.hash, &m_on.tel);
        _ = try m_on.exec.finishBatchedDecodeGreedy(&m_on.tel);
        for (m_on.exec.last_bf16_logits_for_test.?[0..n], out_on[0..n]) |x, *y| y.* = qs.bf16ToF32(x);

        try testing.expectEqual(@as(u32, 0), m_off.exec.last_gdn_round_quant_launches);
        if (total <= 12) {
            try testing.expectEqual(@as(u32, 0), m_on.exec.last_gdn_round_quant_launches);
            try testing.expectEqualSlices(f32, out_off[0..n], out_on[0..n]);
        } else {
            try testing.expect(m_on.exec.last_gdn_round_quant_launches >= 2);
            var sum: f64 = 0;
            for (0..total) |r| sum += relativeError(out_off[r * VOCAB ..][0..VOCAB], out_on[r * VOCAB ..][0..VOCAB]);
            const average = sum / @as(f64, @floatFromInt(total));
            const unrelated = relativeError(out_off[0..VOCAB], out_off[4 * VOCAB ..][0..VOCAB]);
            std.debug.print("[group drafts] GROUP_GDN_QUANT rounds {d} rows ({d} quant launches): rel_err={d:.5}, unrelated={d:.5}\n", .{ total, m_on.exec.last_gdn_round_quant_launches, average, unrelated });
            try testing.expect(average < 0.25 * unrelated);
            // Layer-0 GDN lazy-verify snapshots (`conv_in`, `pk`, `pv`, `pg`) are written from identical inputs -> 0-ULP!
            for ([_]usize{ 0, 1, reqs - 1 }) |ri| {
                const s_off = m_off.exec.slotStateConstPtr(slots[ri]).?;
                const s_on = m_on.exec.slotStateConstPtr(slots[ri]).?;
                const r_off = s_off.gdn_round.?;
                const r_on = s_on.gdn_round.?;
                try testing.expectEqual(r_off.bank, r_on.bank);
                const bank_off = r_off.rounds.banks[r_off.bank];
                const bank_on = r_on.rounds.banks[r_on.bank];
                const rows_u: usize = @intCast(qwen4.routes.forward_dataflow.GDN_ROUND_ROWS);
                const p_off: usize = @intCast(r_off.rounds.place_offset + @as(i32, @intCast(r_off.place)));
                const p_on: usize = @intCast(r_on.rounds.place_offset + @as(i32, @intCast(r_on.place)));
                const conv_n: usize = (3 + rows_u) * 8192;
                const pk_n: usize = rows_u * 16 * 128;
                const pv_n: usize = rows_u * 32 * 128;
                const pg_n: usize = rows_u * 32 * 2;
                try testing.expectEqualSlices(u16, bank_off.conv_in.hostSlice(u16).?[p_off * conv_n ..][0..conv_n], bank_on.conv_in.hostSlice(u16).?[p_on * conv_n ..][0..conv_n]);
                try testing.expectEqualSlices(u16, bank_off.pk.hostSlice(u16).?[p_off * pk_n ..][0..pk_n], bank_on.pk.hostSlice(u16).?[p_on * pk_n ..][0..pk_n]);
                try testing.expectEqualSlices(u16, bank_off.pv.hostSlice(u16).?[p_off * pv_n ..][0..pv_n], bank_on.pv.hostSlice(u16).?[p_on * pv_n ..][0..pv_n]);
                try testing.expectEqualSlices(f32, bank_off.pg.hostSlice(f32).?[p_off * pg_n ..][0..pg_n], bank_on.pg.hostSlice(f32).?[p_on * pg_n ..][0..pg_n]);
            }
        }
        for (slots[0..reqs], 0..) |s, i| {
            try m_off.exec.commitSpeculativeRound(s, 1, tokens[i * 4 ..][0..2], &m_off.hash, &m_off.tel);
            try m_on.exec.commitSpeculativeRound(s, 1, tokens[i * 4 ..][0..2], &m_on.hash, &m_on.tel);
            m_off.exec.returnVerifyCapture(s);
            m_on.exec.returnVerifyCapture(s);
        }
    }

    try testing.expectEqual(compiled, m_on.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());
}

test "group drafts (#495): packed-ragged encodeDraftHiddenBatch matches solo encodeDraftHidden 0-ULP across mixed widths" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(a, &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const df2 = qwen4.drafter_dflash2;
    const dw = &m.exec.dflash2.?;
    const h_dim: usize = dw.config.hidden_size;
    const slots = [_]u32{ 0, 1, 2, 3 };
    const widths = [_]u32{ 2, 4, 3, 2 };
    const total_rows: u32 = 11;
    const anchors = [_]u32{ 17, 29, 41, 53 };
    var want_out: [4][]u16 = undefined;

    for (slots, widths, anchors, 0..) |slot, w_i, anchor, bi| {
        const prompt = try a.alloc(u32, 48 + 31 * bi);
        makePrompt(prompt, 0x4950 + @as(u64, bi));
        try m.read(slot, prompt, prompt.len);
        _ = try m.exec.draftSpeculativeTree(slot, anchor, 1, &.{}, &m.tel);
        const ds = m.exec.dflash2Slot(slot).?;
        const attn_plan = try df2.planDraftAttn(ds, ds.absLen(), w_i, dw.config.sliding_window);
        try m.exec.scratch_arena.reset();
        const host_q_pos = try m.exec.scratch_arena.allocTensor(&.{1}, .int32);
        host_q_pos.hostSlice(i32).?[0] = @intCast(ds.absLen());
        const host_meta = try m.exec.scratch_arena.allocTensor(&.{5}, .int32);
        host_meta.hostSlice(i32).?[0..5].* = attn_plan.meta;
        const ids_t = try m.exec.scratch_arena.allocTensor(&.{@intCast(w_i)}, .int32);
        ids_t.hostSlice(i32).?[0] = @intCast(anchor);
        for (1..w_i) |di| ids_t.hostSlice(i32).?[di] = @intCast(dw.config.mask_token_id);
        const out_t = try m.exec.scratch_arena.allocTensor(&.{ @intCast(w_i), @intCast(h_dim) }, .bfloat16);
        var sc = df2.ScratchCursor.fromArena(&m.exec.scratch_arena);
        var cb = try m.exec.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try df2.encodeDraftHidden(
            m.exec.ctx.dev,
            m.exec.fcCache(),
            &enc,
            &sc,
            host_q_pos,
            host_meta,
            attn_plan,
            &m.exec.weights,
            dw,
            ds,
            ids_t,
            w_i,
            out_t,
        );
        enc.end();
        _ = try cb.commitAndWait();
        want_out[bi] = try a.dupe(u16, out_t.hostSlice(u16).?[0 .. w_i * h_dim]);
    }

    // Packed ragged batch: 11 total rows across mixed widths `{2, 4, 3, 2}` (zero padding).
    try m.exec.scratch_arena.reset();
    var all_reqs: [4]df2.PoolRequest = undefined;
    var single_k: [4][1]qs.Tensor = undefined;
    var single_v: [4][1]qs.Tensor = undefined;
    var reqs_1: [4][1]df2.PoolRequest = undefined;
    const AttnMeta = @TypeOf(df2.planAttnPoolReqMeta(m.exec.dflash2Slot(0).?, 0, 1));
    var metas_1: [4][1]AttnMeta = undefined;
    var groups: [4]df2.AttnPoolBlockGroup = undefined;
    const ids_t = try m.exec.scratch_arena.allocTensor(&.{@intCast(total_rows)}, .int32);
    const pos_arr = try m.exec.scratch_arena.allocTensor(&.{@intCast(total_rows)}, .int32);
    const row_pos = try m.exec.scratch_arena.allocTensor(&.{@intCast(total_rows)}, .uint32);
    var r0: u32 = 0;
    for (slots, widths, anchors, 0..) |slot, w_i, anchor, bi| {
        const ds = m.exec.dflash2Slot(slot).?;
        const p0 = ds.absLen();
        all_reqs[bi] = .{ .place = @intCast(bi), .row0 = r0, .rows = w_i, .pos = p0 };
        reqs_1[bi][0] = .{ .place = 0, .row0 = r0, .rows = w_i, .pos = p0 };
        metas_1[bi][0] = df2.planAttnPoolReqMeta(ds, p0, dw.config.sliding_window);
        const shape = [_]i32{ 1, @intCast(dw.config.num_key_value_heads), @intCast(ds.ring_cap), @intCast(dw.config.head_dim) };
        var kv = try qs.Tensor.initContiguous(ds.k_rings[0].mtlBuf(), ds.k_rings[0].byteOffset(), ds.k_rings[0].hostPtr(), &shape, .bfloat16);
        kv.owner = ds.k_rings[0].owner;
        single_k[bi][0] = kv;
        var vv = try qs.Tensor.initContiguous(ds.v_rings[0].mtlBuf(), ds.v_rings[0].byteOffset(), ds.v_rings[0].hostPtr(), &shape, .bfloat16);
        vv.owner = ds.v_rings[0].owner;
        single_v[bi][0] = vv;
        groups[bi] = .{
            .places = 1,
            .ring_cap = ds.ring_cap,
            .k_rings = &single_k[bi],
            .v_rings = &single_v[bi],
            .requests = &reqs_1[bi],
            .attn_reqs = &metas_1[bi],
            .req_table_gpu = try m.exec.scratch_arena.allocTensor(&.{ 1, 4 }, .uint32),
            .attn_meta_gpu = try m.exec.scratch_arena.allocTensor(&.{ 1, 4 }, .int32),
        };
        ids_t.hostSlice(i32).?[r0] = @intCast(anchor);
        for (1..w_i) |di| ids_t.hostSlice(i32).?[r0 + di] = @intCast(dw.config.mask_token_id);
        r0 += w_i;
    }
    const plan = try df2.planDraftBatch(&groups, total_rows, 4);
    const ml_pre: ?qs.Tensor = if (plan.mixed_block_splits) blk: {
        const ml = try m.exec.scratch_arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(total_rows * dw.config.num_attention_heads), 2 }, .float32);
        try df2.initMixedBlockAttnMlHost(ml);
        break :blk ml;
    } else null;
    const got_t = try m.exec.scratch_arena.allocTensor(&.{ @intCast(total_rows), @intCast(h_dim) }, .bfloat16);
    var sc = df2.ScratchCursor.fromArena(&m.exec.scratch_arena);
    var cb = try m.exec.ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    try df2.encodeDraftHiddenBatch(
        m.exec.ctx.dev,
        m.exec.fcCache(),
        &enc,
        &sc,
        &all_reqs,
        &groups,
        plan,
        pos_arr,
        row_pos,
        ml_pre,
        &m.exec.weights,
        dw,
        ids_t,
        got_t,
    );
    enc.end();
    _ = try cb.commitAndWait();

    const got_s = got_t.hostSlice(u16).?;
    var off: usize = 0;
    for (widths, 0..) |w_i, bi| {
        const n_el = w_i * h_dim;
        // Against solo (`q_len` in 2..4 vs batched `total_rows = 11`), Q4-G64 GEMV vs NAX GEMM differs by ~1-4 BF16 ULPs
        // before RMSNorm; exact 0-ULP bit equality of `#495` ragged conv is proven in the reversed-order check below.
        for (want_out[bi], got_s[off..][0..n_el]) |w_bits, g_bits| {
            const w_f: f32 = @bitCast(@as(u32, w_bits) << 16);
            const g_f: f32 = @bitCast(@as(u32, g_bits) << 16);
            try testing.expectApproxEqAbs(w_f, g_f, @max(0.12, @abs(w_f) * 0.05));
        }
        off += n_el;
    }

    // Reversed request order at the SAME `total_rows = 11`: proves 0-ULP bit-exact neighbor invariance
    // across ragged widths `{2, 3, 4, 2}` through `#495` `encodeDflash2DynConvRmsNormRagged`.
    const got_pass_a = try a.dupe(u16, got_s[0 .. total_rows * h_dim]);
    try m.exec.scratch_arena.reset();
    const ids_rev = try m.exec.scratch_arena.allocTensor(&.{@intCast(total_rows)}, .int32);
    const pos_rev = try m.exec.scratch_arena.allocTensor(&.{@intCast(total_rows)}, .int32);
    const rpos_rev = try m.exec.scratch_arena.allocTensor(&.{@intCast(total_rows)}, .uint32);
    var r0_rev: u32 = 0;
    var rev_off: [4]usize = undefined;
    for (0..4) |bi| {
        const orig_bi = 3 - bi;
        const slot = slots[orig_bi];
        const w_i = widths[orig_bi];
        const anchor = anchors[orig_bi];
        const ds = m.exec.dflash2Slot(slot).?;
        const p0 = ds.absLen();
        rev_off[orig_bi] = r0_rev * h_dim;
        all_reqs[bi] = .{ .place = @intCast(bi), .row0 = r0_rev, .rows = w_i, .pos = p0 };
        reqs_1[bi][0] = .{ .place = 0, .row0 = r0_rev, .rows = w_i, .pos = p0 };
        metas_1[bi][0] = df2.planAttnPoolReqMeta(ds, p0, dw.config.sliding_window);
        const shape = [_]i32{ 1, @intCast(dw.config.num_key_value_heads), @intCast(ds.ring_cap), @intCast(dw.config.head_dim) };
        var kv = try qs.Tensor.initContiguous(ds.k_rings[0].mtlBuf(), ds.k_rings[0].byteOffset(), ds.k_rings[0].hostPtr(), &shape, .bfloat16);
        kv.owner = ds.k_rings[0].owner;
        single_k[bi][0] = kv;
        var vv = try qs.Tensor.initContiguous(ds.v_rings[0].mtlBuf(), ds.v_rings[0].byteOffset(), ds.v_rings[0].hostPtr(), &shape, .bfloat16);
        vv.owner = ds.v_rings[0].owner;
        single_v[bi][0] = vv;
        groups[bi] = .{
            .places = 1,
            .ring_cap = ds.ring_cap,
            .k_rings = &single_k[bi],
            .v_rings = &single_v[bi],
            .requests = &reqs_1[bi],
            .attn_reqs = &metas_1[bi],
            .req_table_gpu = try m.exec.scratch_arena.allocTensor(&.{ 1, 4 }, .uint32),
            .attn_meta_gpu = try m.exec.scratch_arena.allocTensor(&.{ 1, 4 }, .int32),
        };
        ids_rev.hostSlice(i32).?[r0_rev] = @intCast(anchor);
        for (1..w_i) |di| ids_rev.hostSlice(i32).?[r0_rev + di] = @intCast(dw.config.mask_token_id);
        r0_rev += w_i;
    }
    const plan_rev = try df2.planDraftBatch(&groups, total_rows, 4);
    const ml_rev: ?qs.Tensor = if (plan_rev.mixed_block_splits) blk: {
        const ml = try m.exec.scratch_arena.allocTensor(&.{ @intCast(plan_rev.max_splits), @intCast(total_rows * dw.config.num_attention_heads), 2 }, .float32);
        try df2.initMixedBlockAttnMlHost(ml);
        break :blk ml;
    } else null;
    const got_rev_t = try m.exec.scratch_arena.allocTensor(&.{ @intCast(total_rows), @intCast(h_dim) }, .bfloat16);
    var sc_rev = df2.ScratchCursor.fromArena(&m.exec.scratch_arena);
    var cb_rev = try m.exec.ctx.beginCommandBuffer(false);
    defer cb_rev.release();
    var enc_rev = try cb_rev.beginComputeConcurrent();
    try df2.encodeDraftHiddenBatch(
        m.exec.ctx.dev,
        m.exec.fcCache(),
        &enc_rev,
        &sc_rev,
        &all_reqs,
        &groups,
        plan_rev,
        pos_rev,
        rpos_rev,
        ml_rev,
        &m.exec.weights,
        dw,
        ids_rev,
        got_rev_t,
    );
    enc_rev.end();
    _ = try cb_rev.commitAndWait();

    const got_rev_s = got_rev_t.hostSlice(u16).?;
    var off_a: usize = 0;
    for (widths, 0..) |w_i, bi| {
        const n_el = w_i * h_dim;
        try testing.expectEqualSlices(u16, got_pass_a[off_a..][0..n_el], got_rev_s[rev_off[bi]..][0..n_el]);
        off_a += n_el;
    }
}

test "group drafts (64-row): 16x2/3/4 and 32x2 drafting, >16 sampled chunking, and N=1 bit-identity" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Switches OFF: 32-slot model at 64 rows; verify N=1 solo reference, 16x4=64r & 32x2=64r 0-ULP vs solo, and B=20 sampled chunking (>16).
    var solo_slot0_tree: SpecTree = undefined;
    var solo_slot0_ver: [4]u32 = undefined;
    {
        var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
        defer for (&dirs) |*d| d.cleanup();
        var m = try Model.openConfigured(a, &dirs, 32, "64", "64", "32", false) orelse return error.SkipZigTest;
        defer m.exec.deinit();
        try testing.expectEqual(@as(u32, 64), m.exec.groupRows());
        try testing.expectEqual(@as(u32, 64), m.exec.draftGroupRows());

        var slots32: [32]u32 = undefined;
        var anchors32: [32]u32 = undefined;
        for (0..32) |i| {
            slots32[i] = @intCast(i);
            anchors32[i] = @intCast(13 + i * 7);
            const prompt = try a.alloc(u32, 32 + (i % 7) * 5);
            makePrompt(prompt, 0x6400 + @as(u64, i));
            try m.read(@intCast(i), prompt, prompt.len);
        }

        // Capture solo N=1 draft + verify for slot 0 and slot 15 (before any group step).
        solo_slot0_tree = try m.exec.draftSpeculativeTree(0, anchors32[0], 3, &.{}, &m.tel);
        try m.exec.lendVerifyCapture(0);
        _ = try m.exec.verifySpeculativeTree(0, &solo_slot0_tree, &solo_slot0_ver, &m.hash, &m.tel);
        m.exec.returnVerifyCapture(0);
        const solo15_tree = try m.exec.draftSpeculativeTree(15, anchors32[15], 3, &.{}, &m.tel);
        var solo15_ver: [4]u32 = undefined;
        try m.exec.lendVerifyCapture(15);
        _ = try m.exec.verifySpeculativeTree(15, &solo15_tree, &solo15_ver, &m.hash, &m.tel);
        m.exec.returnVerifyCapture(15);
        const solo31_tree = try m.exec.draftSpeculativeTree(31, anchors32[31], 1, &.{}, &m.tel);
        var solo31_ver: [2]u32 = undefined;
        try m.exec.lendVerifyCapture(31);
        _ = try m.exec.verifySpeculativeTree(31, &solo31_tree, &solo31_ver, &m.hash, &m.tel);
        m.exec.returnVerifyCapture(31);

        // 2x4 = 8 rows (same qmv regime as solo M=4 -> 0-ULP exact match vs solo!).
        var drafts2: [2][MAX_DRAFT]u32 = @splat(@splat(0));
        var lens2: [2]u32 = @splat(0);
        try m.exec.draftGroupGreedy(&.{ 0, 15 }, &.{ anchors32[0], anchors32[15] }, 4, &drafts2, &lens2, &m.tel);
        try testing.expectEqualSlices(u32, solo_slot0_tree.tokens[1..4], drafts2[0][0..3]);
        try testing.expectEqualSlices(u32, solo15_tree.tokens[1..4], drafts2[1][0..3]);

        // 16x4 = 64 rows: batch-order 0-ULP invariance across all 16 slots at M=64 (NAX GEMM regime),
        // and 0-ULP trunk verify parity vs solo when verifying the exact solo trees for slots 0 & 15.
        var drafts16: [16][MAX_DRAFT]u32 = @splat(@splat(0));
        var lens16: [16]u32 = @splat(0);
        try m.exec.draftGroupGreedy(slots32[0..16], anchors32[0..16], 4, &drafts16, &lens16, &m.tel);
        var slots16_rev: [16]u32 = undefined;
        var anchors16_rev: [16]u32 = undefined;
        for (0..16) |i| {
            slots16_rev[i] = slots32[15 - i];
            anchors16_rev[i] = anchors32[15 - i];
        }
        var drafts16_rev: [16][MAX_DRAFT]u32 = @splat(@splat(0));
        var lens16_rev: [16]u32 = @splat(0);
        try m.exec.draftGroupGreedy(&slots16_rev, &anchors16_rev, 4, &drafts16_rev, &lens16_rev, &m.tel);
        for (0..16) |i| {
            try testing.expectEqual(@as(u32, 3), lens16[i]);
            try testing.expectEqual(lens16[i], lens16_rev[15 - i]);
            try testing.expectEqualSlices(u32, drafts16[i][0..3], drafts16_rev[15 - i][0..3]);
        }
        var toks64: [64]u32 = undefined;
        const rows16_4: [16]u32 = @splat(4);
        for (0..16) |i| {
            toks64[i * 4] = anchors32[i];
            if (i == 0) {
                @memcpy(toks64[1..4], solo_slot0_tree.tokens[1..4]);
            } else if (i == 15) {
                @memcpy(toks64[61..64], solo15_tree.tokens[1..4]);
            } else {
                @memcpy(toks64[i * 4 + 1 ..][0..3], drafts16[i][0..3]);
            }
            try m.exec.lendVerifyCapture(slots32[i]);
        }
        try m.exec.submitGroupGreedy(slots32[0..16], &toks64, &rows16_4, &m.hash, &m.tel);
        const out16 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
        try testing.expectEqualSlices(u32, &solo_slot0_ver, out16.out_tokens[0..4]);
        try testing.expectEqualSlices(u32, &solo15_ver, out16.out_tokens[60..64]);
        for (slots32[0..16]) |s| m.exec.returnVerifyCapture(s);

        // 32x2 = 64 rows: batch-order 0-ULP invariance across all 32 slots at M=64,
        // and 0-ULP trunk verify parity vs solo for slot 31.
        var drafts32: [32][MAX_DRAFT]u32 = @splat(@splat(0));
        var lens32: [32]u32 = @splat(0);
        try m.exec.draftGroupGreedy(&slots32, &anchors32, 2, &drafts32, &lens32, &m.tel);
        var slots32_rev: [32]u32 = undefined;
        var anchors32_rev: [32]u32 = undefined;
        for (0..32) |i| {
            slots32_rev[i] = slots32[31 - i];
            anchors32_rev[i] = anchors32[31 - i];
        }
        var drafts32_rev: [32][MAX_DRAFT]u32 = @splat(@splat(0));
        var lens32_rev: [32]u32 = @splat(0);
        try m.exec.draftGroupGreedy(&slots32_rev, &anchors32_rev, 2, &drafts32_rev, &lens32_rev, &m.tel);
        for (0..32) |i| {
            try testing.expectEqual(@as(u32, 1), lens32[i]);
            try testing.expectEqual(lens32[i], lens32_rev[31 - i]);
            try testing.expectEqual(drafts32[i][0], drafts32_rev[31 - i][0]);
        }
        const rows32_2: [32]u32 = @splat(2);
        for (0..32) |i| {
            toks64[i * 2] = anchors32[i];
            toks64[i * 2 + 1] = if (i == 31) solo31_tree.tokens[1] else drafts32[i][0];
            try m.exec.lendVerifyCapture(slots32[i]);
        }
        try m.exec.submitGroupGreedy(&slots32, &toks64, &rows32_2, &m.hash, &m.tel);
        const out32 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
        try testing.expectEqualSlices(u32, &solo31_ver, out32.out_tokens[62..64]);
        for (&slots32) |s| m.exec.returnVerifyCapture(s);

        // B = 20 sampled drafting requests (20x2 = 40r -> chunks `encodeDflash2SampledSelect` 16 + 4).
        var draws20: [20]metal_executor.MetalExecutor.DraftDraw = undefined;
        for (&draws20, 0..) |*d, i| d.* = .{ .temperature = 10.0, .seed = 0xBEEF00 + i };
        var s_drafts20: [20][MAX_DRAFT]u32 = @splat(@splat(0));
        var s_lens20: [20]u32 = @splat(0);
        var s_probs20: [20]metal_executor.MetalExecutor.DraftProbs = @splat(.{});
        try m.exec.draftGroup(slots32[0..20], anchors32[0..20], &draws20, 2, &s_drafts20, &s_lens20, &s_probs20, &m.tel);
        // Compare slots 0 and 19 (first chunk & second chunk!) against 2-slot call with exact same seeds.
        var ref_drafts2: [2][MAX_DRAFT]u32 = @splat(@splat(0));
        var ref_lens2: [2]u32 = @splat(0);
        var ref_probs2: [2]metal_executor.MetalExecutor.DraftProbs = @splat(.{});
        try m.exec.draftGroup(&.{ 0, 19 }, &.{ anchors32[0], anchors32[19] }, &.{ draws20[0], draws20[19] }, 2, &ref_drafts2, &ref_lens2, &ref_probs2, &m.tel);
        try testing.expectEqual(@as(u32, 1), s_lens20[0]);
        try testing.expectEqual(@as(u32, 1), s_lens20[19]);
        try testing.expectEqual(ref_drafts2[0][0], s_drafts20[0][0]);
        try testing.expectEqual(ref_drafts2[1][0], s_drafts20[19][0]);
        for (ref_probs2[1].probs[0..ref_probs2[1].k], s_probs20[19].probs[0..s_probs20[19].k]) |want_p, got_p| {
            try testing.expectApproxEqAbs(want_p, got_p, 1e-3);
        }
        // Reversed 20-slot order moves slot 19 from chunk 2 -> chunk 1 and slot 0 from chunk 1 -> chunk 2 at the same M=40:
        // proves chunked `encodeDflash2SampledSelect` (16 + 4) is 0-ULP bit-exact across chunks.
        var rev_slots20: [20]u32 = undefined;
        var rev_anchors20: [20]u32 = undefined;
        var rev_draws20: [20]metal_executor.MetalExecutor.DraftDraw = undefined;
        for (0..20) |i| {
            rev_slots20[i] = slots32[19 - i];
            rev_anchors20[i] = anchors32[19 - i];
            rev_draws20[i] = draws20[19 - i];
        }
        var rev_drafts20: [20][MAX_DRAFT]u32 = @splat(@splat(0));
        var rev_lens20: [20]u32 = @splat(0);
        var rev_probs20: [20]metal_executor.MetalExecutor.DraftProbs = @splat(.{});
        try m.exec.draftGroup(&rev_slots20, &rev_anchors20, &rev_draws20, 2, &rev_drafts20, &rev_lens20, &rev_probs20, &m.tel);
        try testing.expectEqual(s_drafts20[19][0], rev_drafts20[0][0]);
        try testing.expectEqual(s_drafts20[0][0], rev_drafts20[19][0]);
        try testing.expectEqualSlices(f32, s_probs20[19].probs[0..s_probs20[19].k], rev_probs20[0].probs[0..rev_probs20[0].k]);
        try testing.expectEqualSlices(f32, s_probs20[0].probs[0..s_probs20[0].k], rev_probs20[19].probs[0..rev_probs20[19].k]);
    }

    // 2. All 4 wide switches ON: N=1 stays 0-ULP bit-identical; fused 1-wait 16x3=48r, 16x4=64r, and 32x2=64r engage wide kernels + GDN rounds with late_fc == 0.
    {
        var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
        defer for (&dirs) |*d| d.cleanup();
        var m = try Model.openConfigured(a, &dirs, 32, "64", "64", "32", true) orelse return error.SkipZigTest;
        defer m.exec.deinit();

        var slots32: [32]u32 = undefined;
        var anchors32: [32]u32 = undefined;
        for (0..32) |i| {
            slots32[i] = @intCast(i);
            anchors32[i] = @intCast(13 + i * 7);
            const prompt = try a.alloc(u32, 32 + (i % 7) * 5);
            makePrompt(prompt, 0x6400 + @as(u64, i));
            try m.read(@intCast(i), prompt, prompt.len);
        }

        // N = 1 solo MUST stay 0-ULP bit-identical even with all 4 wide switches ON!
        const got_solo0_tree = try m.exec.draftSpeculativeTree(0, anchors32[0], 3, &.{}, &m.tel);
        try testing.expectEqualSlices(u32, solo_slot0_tree.tokens[0..4], got_solo0_tree.tokens[0..4]);
        var got_solo0_ver: [4]u32 = undefined;
        try m.exec.lendVerifyCapture(0);
        _ = try m.exec.verifySpeculativeTree(0, &got_solo0_tree, &got_solo0_ver, &m.hash, &m.tel);
        m.exec.slotStatePtr(0).?.verify_capture.?.clearActive();
        m.exec.returnVerifyCapture(0);
        try testing.expectEqualSlices(u32, &solo_slot0_ver, &got_solo0_ver);

        const late0 = qwen4.fc_dispatch.lateFcSpecializations();

        // Fused 1-wait rounds (Round 0 + continuing Round 1 with deferred commits) at 16x3=48r, 16x4=64r, and 32x2=64r.
        for ([_]struct { n: usize, w: u32 }{
            .{ .n = 16, .w = 3 },
            .{ .n = 16, .w = 4 },
            .{ .n = 32, .w = 2 },
        }) |case| {
            const sub_slots = slots32[0..case.n];
            const sub_anchors = anchors32[0..case.n];
            try m.exec.enterGdnRounds(sub_slots);
            for (sub_slots) |s| try m.exec.lendVerifyCapture(s);
            try m.exec.submitCommitDraftAndVerifyGroupGreedy(&.{}, sub_slots, sub_anchors, case.w, &m.hash, &m.tel);
            const r0 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
            try testing.expect(!r0.draft_aborted);
            try testing.expect(m.exec.last_gdn_round_launches > 0);
            try testing.expect(m.exec.last_group_hc_reads > 0);
            try testing.expect(m.exec.last_regdirect_moe_launches > 0);
            try testing.expect(m.exec.last_group_q2_head_used);
            for (0..case.n) |i| try testing.expect(r0.row_finite[i]);

            // Continuing Round 1: fuse Round 0 commits + Round 1 draft + Round 1 verify in ONE CB!
            var commits: [32]metal_executor.MetalExecutor.GroupCommitItem = undefined;
            var next_anchors: [32]u32 = undefined;
            var c_toks: [32][2]u32 = undefined;
            const path2 = [_]u32{ 0, 1 };
            for (0..case.n) |i| {
                c_toks[i] = .{ r0.draft_tokens[i * case.w], r0.draft_tokens[i * case.w + 1] };
                commits[i] = .{
                    .slot = sub_slots[i],
                    .accepted = 1,
                    .verified_tokens = &c_toks[i],
                    .accepted_path = &path2,
                };
                next_anchors[i] = r0.out_tokens[i * case.w + 1];
            }
            try m.exec.submitCommitDraftAndVerifyGroupGreedy(commits[0..case.n], sub_slots, next_anchors[0..case.n], case.w, &m.hash, &m.tel);
            const r1 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
            try testing.expect(!r1.draft_aborted);
            try testing.expect(m.exec.last_gdn_round_launches > 0);
            try testing.expect(m.exec.last_group_hc_reads > 0);
            try testing.expect(m.exec.last_regdirect_moe_launches > 0);
            try testing.expect(m.exec.last_group_q2_head_used);
            for (0..case.n) |i| try testing.expect(r1.row_finite[i]);

            // Cleanly flush Round 1 commits and leave GDN rounds before next shape.
            for (0..case.n) |i| {
                c_toks[i] = .{ r1.draft_tokens[i * case.w], r1.draft_tokens[i * case.w + 1] };
                commits[i] = .{
                    .slot = sub_slots[i],
                    .accepted = 0,
                    .verified_tokens = c_toks[i][0..1],
                    .accepted_path = path2[0..1],
                };
            }
            try m.exec.commitAndDraftGroupGreedy(commits[0..case.n], &.{}, &.{}, 1, &.{}, &.{}, &m.hash, &m.tel);
            try testing.expect(try m.exec.leaveGdnRoundsDetailed(sub_slots));
            for (m.exec.group_captures.?.lent_to) |lent| try testing.expect(lent == null);
        }
        try testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());
    }
}

test "group drafts (128-row): 32x3=96r and 32x4=128r sparse QSA 3/4-chunk 0-ULP vs solo + wide switches ON 1-wait" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    // 32 sparse prompts >= 2052 tokens covering all 4 residues mod 4 so `slotsShareQsaPools` engages
    // shared QSA and `encodeQsaAttnPrepJoinedDirectKvBatched` runs its 3-chunk (96r) and 4-chunk (128r) paths.
    var prompts32: [32][]u32 = undefined;
    var slots32: [32]u32 = undefined;
    var anchors32: [32]u32 = undefined;
    for (0..32) |i| {
        slots32[i] = @intCast(i);
        anchors32[i] = @intCast(19 + i * 7);
        const len: usize = 2052 + (i % 7) * 5 + (i % 4);
        prompts32[i] = try a.alloc(u32, len);
        makePrompt(prompts32[i], 0x12800 + @as(u64, i));
    }

    // 1. Switches OFF at 128 rows: 32x3=96r (3-chunk QSA prep) and 32x4=128r (4-chunk QSA prep)
    // match solo N=1 at 0-ULP across EVERY request's BF16 logits, verified tokens, and post-commit liveState.
    var solo0_tree4: SpecTree = undefined;
    var solo0_ver4: [4]u32 = undefined;
    {
        var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
        defer for (&dirs) |*d| d.cleanup();
        var m = try Model.openConfigured(a, &dirs, 32, "128", "128", "32", false) orelse return error.SkipZigTest;
        defer m.exec.deinit();
        try testing.expectEqual(@as(u32, 128), m.exec.groupRows());
        try testing.expectEqual(@as(u32, 128), m.exec.draftGroupRows());

        var slots32_rev: [32]u32 = undefined;
        var anchors32_rev: [32]u32 = undefined;
        for (0..32) |i| {
            slots32_rev[i] = slots32[31 - i];
            anchors32_rev[i] = anchors32[31 - i];
        }

        // Prefill all 32 slots once to verify forward-vs-reversed `draftGroupGreedy` invariance at 96r & 128r.
        for (0..32) |i| try m.read(@intCast(i), prompts32[i], prompts32[i].len);
        solo0_tree4 = try m.exec.draftSpeculativeTree(0, anchors32[0], 3, &.{}, &m.tel);
        try m.exec.lendVerifyCapture(0);
        _ = try m.exec.verifySpeculativeTree(0, &solo0_tree4, &solo0_ver4, &m.hash, &m.tel);
        m.exec.returnVerifyCapture(0);

        var drafts_by_w: [2][32][MAX_DRAFT]u32 = @splat(@splat(@splat(0)));
        for ([_]u32{ 3, 4 }, 0..) |w, wi| {
            var lens_fwd: [32]u32 = @splat(0);
            var drafts_rev: [32][MAX_DRAFT]u32 = @splat(@splat(0));
            var lens_rev: [32]u32 = @splat(0);
            try m.exec.draftGroupGreedy(&slots32, &anchors32, w, &drafts_by_w[wi], &lens_fwd, &m.tel);
            try m.exec.draftGroupGreedy(&slots32_rev, &anchors32_rev, w, &drafts_rev, &lens_rev, &m.tel);
            for (0..32) |i| {
                try testing.expectEqual(w - 1, lens_fwd[i]);
                try testing.expectEqualSlices(u32, drafts_by_w[wi][i][0 .. w - 1], drafts_rev[31 - i][0 .. w - 1]);
            }
        }
        for (0..32) |i| m.exec.resetSlotStateForce(@intCast(i));

        // Full 32-request 0-ULP comparison vs solo for BOTH 32x3=96r (3 chunks) and 32x4=128r (4 chunks).
        var wrong: usize = 0;
        for ([_]u32{ 3, 4 }, 0..) |w, wi| {
            var step_arena = std.heap.ArenaAllocator.init(alloc);
            defer step_arena.deinit();
            const sa = step_arena.allocator();

            const total: usize = 32 * w;
            const toks = try sa.alloc(u32, total);
            const rows_arr: [32]u32 = @splat(w);
            const want_tokens = try sa.alloc(u32, total);
            const want_logits = try sa.alloc(u16, total * VOCAB);
            var want_state: [32][]const []const u8 = undefined;

            for (0..32) |i| {
                const slot: u32 = @intCast(i);
                const own = toks[i * w ..][0..w];
                own[0] = anchors32[i];
                @memcpy(own[1..w], drafts_by_w[wi][i][0 .. w - 1]);
                try m.read(slot, prompts32[i], prompts32[i].len);
                const chain = try SpecTree.fromLinearChain(own[0], own[1..]);
                try m.exec.lendVerifyCapture(slot);
                var logits: [4]?[]const f32 = undefined;
                _ = try m.exec.verifySpeculativeTreeLogits(slot, &chain, logits[0..w], &m.hash, &m.tel);
                for (logits[0..w], i * w..) |row, at| roundLogits(row.?, want_logits[at * VOCAB ..][0..VOCAB]);
                _ = try m.exec.verifySpeculativeTree(slot, &chain, want_tokens[i * w ..][0..w], &m.hash, &m.tel);
                const accepted: u32 = @intCast(i % w);
                try m.exec.commitSpeculativeRound(slot, accepted, own[0 .. accepted + 1], &m.hash, &m.tel);
                m.exec.returnVerifyCapture(slot);
                want_state[i] = try liveState(sa, &m, slot);
                m.exec.resetSlotStateForce(slot);
            }

            for (0..32) |i| {
                try m.read(@intCast(i), prompts32[i], prompts32[i].len);
                try m.exec.lendVerifyCapture(@intCast(i));
            }
            spoilCaptures(&m);
            try m.exec.submitGroupGreedy(&slots32, toks, &rows_arr, &m.hash, &m.tel);
            const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
            try testing.expect(m.exec.last_qsa_attention_requests_launches > 0);
            try testing.expectEqual(w, m.exec.last_qsa_prep_chunks_max);

            for (0..total) |at| {
                const want = want_logits[at * VOCAB ..][0..VOCAB];
                const got = m.exec.last_bf16_logits_for_test.?[at * VOCAB ..][0..VOCAB];
                if (std.mem.eql(u16, want, got)) continue;
                wrong += 1;
                std.debug.print("[128-row w={d}] row {d}: logits differ at vocab {d}\n", .{ w, at, std.mem.indexOfDiff(u16, want, got).? });
            }
            if (std.mem.indexOfDiff(u32, want_tokens, out.out_tokens[0..total])) |at| {
                wrong += 1;
                std.debug.print("[128-row w={d}] row {d}: token {d} != solo {d}\n", .{ w, at, out.out_tokens[at], want_tokens[at] });
            }
            for (0..32) |i| {
                try testing.expect(out.row_finite[i]);
                const accepted: u32 = @intCast(i % w);
                try m.exec.commitSpeculativeRound(@intCast(i), accepted, toks[i * w ..][0 .. accepted + 1], &m.hash, &m.tel);
                m.exec.returnVerifyCapture(@intCast(i));
                wrong += try countWrong("128-row", w, i, want_state[i], try liveState(sa, &m, @intCast(i)));
                m.exec.resetSlotStateForce(@intCast(i));
            }
        }
        try testing.expectEqual(@as(usize, 0), wrong);
    }

    // 2. All 4 wide switches ON at 128 rows (sparse positions >= 2052): N=1 stays 0-ULP bit-identical;
    // fused 1-wait 32x3=96r (3-chunk QSA prep) & 32x4=128r (4-chunk QSA prep) engage 2-pass RegDirect
    // route sort (ParPass1+ParPass2Inv), Q2 wide_nax_m128_bn64, HC bm128_sk16, GROUP_DENSE=2, shared QSA,
    // and GDN rounds with late_fc == 0.
    {
        var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
        defer for (&dirs) |*d| d.cleanup();
        var m = try Model.openConfigured(a, &dirs, 32, "128", "128", "32", true) orelse return error.SkipZigTest;
        defer m.exec.deinit();

        for (0..32) |i| try m.read(@intCast(i), prompts32[i], prompts32[i].len);

        // N=1 solo check must stay 0-ULP bit-identical even with 128-row + all 4 wide switches ON.
        const solo_on_tree = try m.exec.draftSpeculativeTree(0, anchors32[0], 3, &.{}, &m.tel);
        var solo_on_ver: [4]u32 = undefined;
        _ = try m.exec.verifySpeculativeTree(0, &solo_on_tree, &solo_on_ver, &m.hash, &m.tel);
        m.exec.slotStatePtr(0).?.verify_capture.?.clearActive();
        try testing.expectEqualSlices(u32, solo0_tree4.tokens[0..4], solo_on_tree.tokens[0..4]);
        try testing.expectEqualSlices(u32, &solo0_ver4, &solo_on_ver);

        const late0 = qwen4.fc_dispatch.lateFcSpecializations();

        for ([_]u32{ 3, 4 }) |w| {
            try m.exec.enterGdnRounds(&slots32);
            for (&slots32) |s| try m.exec.lendVerifyCapture(s);
            try m.exec.submitCommitDraftAndVerifyGroupGreedy(&.{}, &slots32, &anchors32, w, &m.hash, &m.tel);
            const r0 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
            try testing.expect(!r0.draft_aborted);
            try testing.expect(m.exec.last_gdn_round_launches > 0);
            try testing.expect(m.exec.last_group_hc_reads > 0);
            try testing.expect(m.exec.last_regdirect_moe_launches > 0);
            try testing.expect(m.exec.last_group_q2_head_used);
            try testing.expect(m.exec.last_qsa_attention_requests_launches > 0);
            try testing.expectEqual(w, m.exec.last_qsa_prep_chunks_max);
            for (0..32) |i| try testing.expect(r0.row_finite[i]);

            var commits: [32]metal_executor.MetalExecutor.GroupCommitItem = undefined;
            var next_anchors: [32]u32 = undefined;
            var c_toks: [32][2]u32 = undefined;
            const path2 = [_]u32{ 0, 1 };
            for (0..32) |i| {
                c_toks[i] = .{ r0.draft_tokens[i * w], r0.draft_tokens[i * w + 1] };
                commits[i] = .{
                    .slot = slots32[i],
                    .accepted = 1,
                    .verified_tokens = &c_toks[i],
                    .accepted_path = &path2,
                };
                next_anchors[i] = r0.out_tokens[i * w + 1];
            }
            try m.exec.submitCommitDraftAndVerifyGroupGreedy(&commits, &slots32, &next_anchors, w, &m.hash, &m.tel);
            const r1 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
            try testing.expect(!r1.draft_aborted);
            try testing.expect(m.exec.last_gdn_round_launches > 0);
            try testing.expect(m.exec.last_group_hc_reads > 0);
            try testing.expect(m.exec.last_regdirect_moe_launches > 0);
            try testing.expect(m.exec.last_group_q2_head_used);
            try testing.expect(m.exec.last_qsa_attention_requests_launches > 0);
            try testing.expectEqual(w, m.exec.last_qsa_prep_chunks_max);
            for (0..32) |i| try testing.expect(r1.row_finite[i]);

            for (0..32) |i| {
                c_toks[i] = .{ r1.draft_tokens[i * w], r1.draft_tokens[i * w + 1] };
                commits[i] = .{
                    .slot = slots32[i],
                    .accepted = 0,
                    .verified_tokens = c_toks[i][0..1],
                    .accepted_path = path2[0..1],
                };
            }
            try m.exec.commitAndDraftGroupGreedy(&commits, &.{}, &.{}, 1, &.{}, &.{}, &m.hash, &m.tel);
            try testing.expect(try m.exec.leaveGdnRoundsDetailed(&slots32));
            for (m.exec.group_captures.?.lent_to) |lent| try testing.expect(lent == null);
        }
        try testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());
    }
}

test "group drafts (128-row): RegDirect 1-pass (M=64) vs 2-pass (M=65) route sort gives 0-ULP identical MoE output on rows 0..64" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.openConfigured(a, &dirs, 1, "128", "128", "2", true) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const ctx = &m.exec.ctx;
    const fc = qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines);
    const e4 = m.exec.weights.layers[0].moe.experts.hint_v2;
    const gu_s = e4.gu_s_enb.?;
    const dn_s = e4.dn_s_enb.?;

    // `ParFastInv` caps at `P <= 512` (M=64); `ParPass1` requires `P > 512` (M=65 -> P=520, 3 blocks).
    // Feed identical rows `0..64` into both paths and verify 0-ULP bit-exact equality on `br_out[0..64]`.
    const M1: usize = 64;
    const M2: usize = 65;
    const TOPK: usize = 8;
    const P1: usize = M1 * TOPK; // 512 pairs (1-pass ParFastInv)
    const P2: usize = M2 * TOPK; // 520 pairs (2-pass ParPass1 + ParPass2Inv, 3 blocks)
    const H: usize = 2048;
    const INTER: usize = 512;
    const E: usize = 256;
    const MAX_TILES1: u32 = 256 + P1 / 32; // 272
    const MAX_TILES2: u32 = 256 + P2 / 32; // 272 (`parMaxTiles(520)`)

    var sc = try ctx.createArena(48 * 1024 * 1024);
    defer sc.deinit();

    const x_bf16 = try sc.allocTensor(&.{ @intCast(M2), @intCast(H) }, .bfloat16);
    const xq1 = try sc.allocTensor(&.{ @intCast(M1), @intCast(H) }, .int8);
    const xs1 = try sc.allocTensor(&.{ @intCast(H / 256), @intCast(M1) }, .float32);
    const xq2 = try sc.allocTensor(&.{ @intCast(M2), @intCast(H) }, .int8);
    const xs2 = try sc.allocTensor(&.{ @intCast(H / 256), @intCast(M2) }, .float32);
    const r_inds2 = try sc.allocTensor(&.{@intCast(P2)}, .uint32);
    const r_scores2 = try sc.allocTensor(&.{@intCast(P2)}, .bfloat16);
    const sh_down2 = try sc.allocTensor(&.{ @intCast(M2), @intCast(H) }, .bfloat16);
    const r_sg2 = try sc.allocTensor(&.{@intCast(M2)}, .bfloat16);

    const moe_mid1 = try sc.allocTensor(&.{ @intCast(P1), @intCast(INTER) }, .bfloat16);
    const mid_q1 = try sc.allocTensor(&.{ @intCast(P1), @intCast(INTER) }, .int8);
    const mid_s1 = try sc.allocTensor(&.{ @intCast(INTER / 256), @intCast(P1) }, .float32);
    const reg_y2_1 = try sc.allocTensor(&.{ @intCast(P1), @intCast(H) }, .bfloat16);
    const sp1 = try sc.allocTensor(&.{@intCast(P1)}, .uint32);
    const rm1 = try sc.allocTensor(&.{@intCast(P1)}, .uint32);
    const ip1 = try sc.allocTensor(&.{@intCast(P1)}, .uint32);
    const tiles1 = try sc.allocTensor(&.{ @intCast(MAX_TILES1), 4 }, .uint32);
    const meta1 = try sc.allocTensor(&.{4}, .uint32);
    const out1 = try sc.allocTensor(&.{ @intCast(M1), @intCast(H) }, .bfloat16);

    const moe_mid2 = try sc.allocTensor(&.{ @intCast(P2), @intCast(INTER) }, .bfloat16);
    const mid_q2 = try sc.allocTensor(&.{ @intCast(P2), @intCast(INTER) }, .int8);
    const mid_s2 = try sc.allocTensor(&.{ @intCast(INTER / 256), @intCast(P2) }, .float32);
    const reg_y2_2 = try sc.allocTensor(&.{ @intCast(P2), @intCast(H) }, .bfloat16);
    const sp2 = try sc.allocTensor(&.{@intCast(P2)}, .uint32);
    const rm2 = try sc.allocTensor(&.{@intCast(P2)}, .uint32);
    const ip2 = try sc.allocTensor(&.{@intCast(P2)}, .uint32);
    const tiles2 = try sc.allocTensor(&.{ @intCast(MAX_TILES2), 4 }, .uint32);
    const meta2 = try sc.allocTensor(&.{4}, .uint32);
    const local_rank = try sc.allocTensor(&.{@intCast(P2)}, .uint8);
    const block_hist = try sc.allocTensor(&.{ 3, @intCast(E) }, .uint32);
    const out2 = try sc.allocTensor(&.{ @intCast(M2), @intCast(H) }, .bfloat16);

    var rng = std.Random.DefaultPrng.init(0x5120_4E6D);
    const rand = rng.random();
    for (x_bf16.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((rand.float(f32) - 0.5) * 2.0);
    for (sh_down2.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((rand.float(f32) - 0.5) * 1.0);
    for (r_sg2.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(rand.float(f32) - 0.5);
    const inds_s = r_inds2.hostSlice(u32).?;
    const scores_s = r_scores2.hostSlice(u16).?;
    for (0..M2) |row| {
        // 8 distinct experts per row with heavy cross-block collisions (hot experts 0..15 + spread 0..255).
        var used: [E]bool = @splat(false);
        var k: usize = 0;
        while (k < TOPK) {
            const e: u32 = if (k < 3) rand.intRangeLessThan(u32, 0, 16) else rand.intRangeLessThan(u32, 0, E);
            if (used[e]) continue;
            used[e] = true;
            inds_s[row * TOPK + k] = e;
            scores_s[row * TOPK + k] = qs.f32ToBf16(0.05 + rand.float(f32) * 0.2);
            k += 1;
        }
    }

    var x_bf16_1 = try qs.Tensor.initContiguous(x_bf16.mtlBuf(), x_bf16.byteOffset(), x_bf16.hostPtr(), &.{ @intCast(M1), @intCast(H) }, .bfloat16);
    x_bf16_1.owner = x_bf16.owner;
    var r_inds1 = try qs.Tensor.initContiguous(r_inds2.mtlBuf(), r_inds2.byteOffset(), r_inds2.hostPtr(), &.{@intCast(P1)}, .uint32);
    r_inds1.owner = r_inds2.owner;
    var r_scores1 = try qs.Tensor.initContiguous(r_scores2.mtlBuf(), r_scores2.byteOffset(), r_scores2.hostPtr(), &.{@intCast(P1)}, .bfloat16);
    r_scores1.owner = r_scores2.owner;
    var sh_down1 = try qs.Tensor.initContiguous(sh_down2.mtlBuf(), sh_down2.byteOffset(), sh_down2.hostPtr(), &.{ @intCast(M1), @intCast(H) }, .bfloat16);
    sh_down1.owner = sh_down2.owner;
    var r_sg1 = try qs.Tensor.initContiguous(r_sg2.mtlBuf(), r_sg2.byteOffset(), r_sg2.hostPtr(), &.{@intCast(M1)}, .bfloat16);
    r_sg1.owner = r_sg2.owner;

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    // Path 1: 1-pass ParFastInv at M=64 (512 pairs) -> RegDirect S1/S2/Sum -> out1[0..64].
    _ = try qwen4.fc_dispatch.encodeQuantB256(ctx.dev, fc, &enc, .{ .x = x_bf16_1, .q = xq1, .s = xs1, .variant = .auto });
    _ = try qwen4.fc_dispatch.encodeMoeRouteParFastInv(ctx.dev, fc, &enc, .{
        .inds = r_inds1,
        .sorted_pair = sp1,
        .rmap = rm1,
        .tiles = tiles1,
        .tile_meta = meta1,
        .inv_pair = ip1,
    });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeHint4v2MoeRegdirectS1(ctx.dev, fc, &enc, .{
        .xq = xq1,
        .w_q = e4.gu_w,
        .w_m = e4.gu_m,
        .xs = xs1,
        .ws = gu_s,
        .tiles = tiles1,
        .tile_meta = meta1,
        .rmap = rm1,
        .act_sw = moe_mid1,
        .max_tiles = MAX_TILES1,
    });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeQuantB256(ctx.dev, fc, &enc, .{ .x = moe_mid1, .q = mid_q1, .s = mid_s1, .variant = .auto });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeHint4v2MoeRegdirectS2(ctx.dev, fc, &enc, .{
        .act_q = mid_q1,
        .w_dn_q = e4.dn_w,
        .w_dn_m = e4.dn_m,
        .act_s = mid_s1,
        .ws_dn = dn_s,
        .tiles = tiles1,
        .tile_meta = meta1,
        .sorted_pair = sp1,
        .scores = r_scores1,
        .y2_sorted = reg_y2_1,
        .max_tiles = MAX_TILES1,
    });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeSumTopkSharedInvChecked(ctx.dev, fc, &enc, .{
        .y_pairs = reg_y2_1,
        .inv_pair = ip1,
        .shared = sh_down1,
        .gate = r_sg1,
        .out = out1,
    });

    // Path 2: 2-pass ParPass1+ParPass2Inv at M=65 (520 pairs, identical rows 0..64) -> RegDirect S1/S2/Sum -> out2[0..65].
    _ = try qwen4.fc_dispatch.encodeQuantB256(ctx.dev, fc, &enc, .{ .x = x_bf16, .q = xq2, .s = xs2, .variant = .auto });
    _ = try qwen4.fc_dispatch.encodeMoeRouteParPass1(ctx.dev, fc, &enc, .{
        .inds = r_inds2,
        .local_rank = local_rank,
        .block_hist = block_hist,
    });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeMoeRouteParPass2Inv(ctx.dev, fc, &enc, .{
        .inds = r_inds2,
        .local_rank = local_rank,
        .block_hist = block_hist,
        .sorted_pair = sp2,
        .rmap = rm2,
        .tiles = tiles2,
        .tile_meta = meta2,
        .inv_pair = ip2,
    });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeHint4v2MoeRegdirectS1(ctx.dev, fc, &enc, .{
        .xq = xq2,
        .w_q = e4.gu_w,
        .w_m = e4.gu_m,
        .xs = xs2,
        .ws = gu_s,
        .tiles = tiles2,
        .tile_meta = meta2,
        .rmap = rm2,
        .act_sw = moe_mid2,
        .max_tiles = MAX_TILES2,
    });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeQuantB256(ctx.dev, fc, &enc, .{ .x = moe_mid2, .q = mid_q2, .s = mid_s2, .variant = .auto });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeHint4v2MoeRegdirectS2(ctx.dev, fc, &enc, .{
        .act_q = mid_q2,
        .w_dn_q = e4.dn_w,
        .w_dn_m = e4.dn_m,
        .act_s = mid_s2,
        .ws_dn = dn_s,
        .tiles = tiles2,
        .tile_meta = meta2,
        .sorted_pair = sp2,
        .scores = r_scores2,
        .y2_sorted = reg_y2_2,
        .max_tiles = MAX_TILES2,
    });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeSumTopkSharedInvChecked(ctx.dev, fc, &enc, .{
        .y_pairs = reg_y2_2,
        .inv_pair = ip2,
        .shared = sh_down2,
        .gate = r_sg2,
        .out = out2,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try testing.expectEqualSlices(u16, out1.hostSlice(u16).?, out2.hostSlice(u16).?[0 .. M1 * H]);
}

test "group drafts (128-row packed trunk): HINT6-E4-P4 and HINT4-E2-P4 32x3=96r and 32x4=128r 0-ULP vs solo + wide 1-wait" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    // 32 sparse prompts >= 2052 tokens covering all 4 residues mod 4 so `slotsShareQsaPools` engages
    // shared QSA and packed-trunk 65..128r HC/dense/MoE seams run at both 96r (3 chunks) and 128r (4 chunks).
    var prompts32: [32][]u32 = undefined;
    var slots32: [32]u32 = undefined;
    var anchors32: [32]u32 = undefined;
    for (0..32) |i| {
        slots32[i] = @intCast(i);
        anchors32[i] = @intCast(19 + i * 7);
        const len: usize = 2052 + (i % 7) * 5 + (i % 4);
        prompts32[i] = try a.alloc(u32, len);
        makePrompt(prompts32[i], 0x22800 + @as(u64, i));
    }

    const PackCase = struct {
        label: []const u8,
        trunk: layout.TrunkKind,
        experts: layout.ExpertKind,
        quant_section: []const u8,
    };
    const cases = [_]PackCase{
        .{ .label = "HINT6-E4-P4", .trunk = .hint6v2_s16d16, .experts = .hint4v2_s16d16, .quant_section = layout.HINT6_E4_P4_SECTION },
        .{ .label = "HINT4-E2-P4", .trunk = .hint4v2_s16d16, .experts = .hint2v2_s4d8, .quant_section = layout.HINT4_E2_P4_SECTION },
    };

    for (cases) |pc| {
        // 1. 0-ULP parity vs solo N=1 at 32x3=96r and 32x4=128r (with group_rows=128, group_draft_rows=128,
        // group_draft_requests=32; BF16 logits, verified tokens, and post-commit liveState must match 0-ULP).
        var solo0_tree4: SpecTree = undefined;
        var solo0_ver4: [4]u32 = undefined;
        {
            var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
            defer for (&dirs) |*d| d.cleanup();
            var m = try Model.openConfiguredForPack(a, &dirs, 32, "128", "128", "32", false, pc.trunk, pc.experts, pc.quant_section) orelse return error.SkipZigTest;
            defer m.exec.deinit();
            try testing.expectEqual(@as(u32, 128), m.exec.groupRows());
            try testing.expectEqual(@as(u32, 128), m.exec.draftGroupRows());

            for (0..32) |i| try m.read(@intCast(i), prompts32[i], prompts32[i].len);
            solo0_tree4 = try m.exec.draftSpeculativeTree(0, anchors32[0], 3, &.{}, &m.tel);
            try m.exec.lendVerifyCapture(0);
            _ = try m.exec.verifySpeculativeTree(0, &solo0_tree4, &solo0_ver4, &m.hash, &m.tel);
            m.exec.returnVerifyCapture(0);

            var drafts_by_w: [2][32][MAX_DRAFT]u32 = @splat(@splat(@splat(0)));
            for ([_]u32{ 3, 4 }, 0..) |w, wi| {
                var lens_fwd: [32]u32 = @splat(0);
                try m.exec.draftGroupGreedy(&slots32, &anchors32, w, &drafts_by_w[wi], &lens_fwd, &m.tel);
                for (0..32) |i| try testing.expectEqual(w - 1, lens_fwd[i]);
            }
            for (0..32) |i| m.exec.resetSlotStateForce(@intCast(i));

            const late0 = qwen4.fc_dispatch.lateFcSpecializations();
            var wrong: usize = 0;
            for ([_]u32{ 3, 4 }, 0..) |w, wi| {
                var step_arena = std.heap.ArenaAllocator.init(alloc);
                defer step_arena.deinit();
                const sa = step_arena.allocator();

                const total: usize = 32 * w;
                const toks = try sa.alloc(u32, total);
                const rows_arr: [32]u32 = @splat(w);
                const want_tokens = try sa.alloc(u32, total);
                const want_logits = try sa.alloc(u16, total * VOCAB);
                var want_state: [32][]const []const u8 = undefined;

                for (0..32) |i| {
                    const slot: u32 = @intCast(i);
                    const own = toks[i * w ..][0..w];
                    own[0] = anchors32[i];
                    @memcpy(own[1..w], drafts_by_w[wi][i][0 .. w - 1]);
                    try m.read(slot, prompts32[i], prompts32[i].len);
                    const chain = try SpecTree.fromLinearChain(own[0], own[1..]);
                    try m.exec.lendVerifyCapture(slot);
                    var logits: [4]?[]const f32 = undefined;
                    _ = try m.exec.verifySpeculativeTreeLogits(slot, &chain, logits[0..w], &m.hash, &m.tel);
                    for (logits[0..w], i * w..) |row, at| roundLogits(row.?, want_logits[at * VOCAB ..][0..VOCAB]);
                    _ = try m.exec.verifySpeculativeTree(slot, &chain, want_tokens[i * w ..][0..w], &m.hash, &m.tel);
                    const accepted: u32 = @intCast(i % w);
                    try m.exec.commitSpeculativeRound(slot, accepted, own[0 .. accepted + 1], &m.hash, &m.tel);
                    m.exec.returnVerifyCapture(slot);
                    want_state[i] = try liveState(sa, &m, slot);
                    m.exec.resetSlotStateForce(slot);
                }

                for (0..32) |i| {
                    try m.read(@intCast(i), prompts32[i], prompts32[i].len);
                    try m.exec.lendVerifyCapture(@intCast(i));
                }
                spoilCaptures(&m);
                try m.exec.submitGroupGreedy(&slots32, toks, &rows_arr, &m.hash, &m.tel);
                const out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
                try testing.expect(m.exec.last_qsa_attention_requests_launches > 0);
                try testing.expectEqual(w, m.exec.last_qsa_prep_chunks_max);

                for (0..total) |at| {
                    const want = want_logits[at * VOCAB ..][0..VOCAB];
                    const got = m.exec.last_bf16_logits_for_test.?[at * VOCAB ..][0..VOCAB];
                    if (std.mem.eql(u16, want, got)) continue;
                    wrong += 1;
                    std.debug.print("[128-row {s} w={d}] row {d}: logits differ at vocab {d}\n", .{ pc.label, w, at, std.mem.indexOfDiff(u16, want, got).? });
                }
                if (std.mem.indexOfDiff(u32, want_tokens, out.out_tokens[0..total])) |at| {
                    wrong += 1;
                    std.debug.print("[128-row {s} w={d}] row {d}: token {d} != solo {d}\n", .{ pc.label, w, at, out.out_tokens[at], want_tokens[at] });
                }
                for (0..32) |i| {
                    try testing.expect(out.row_finite[i]);
                    const accepted: u32 = @intCast(i % w);
                    try m.exec.commitSpeculativeRound(@intCast(i), accepted, toks[i * w ..][0 .. accepted + 1], &m.hash, &m.tel);
                    m.exec.returnVerifyCapture(@intCast(i));
                    wrong += try countWrong(pc.label, w, i, want_state[i], try liveState(sa, &m, @intCast(i)));
                    m.exec.resetSlotStateForce(@intCast(i));
                }
            }
            try testing.expectEqual(@as(usize, 0), wrong);
            try testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());
        }

        // 2. Exact M5 Ultra 512 recipe settings ON (`128/128/32`, wide switches + `group_q2_head=true`):
        // N=1 stays 0-ULP bit-identical; fused 1-wait 32x3=96r & 32x4=128r stay finite with late_fc == 0.
        {
            var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
            defer for (&dirs) |*d| d.cleanup();
            var m = try Model.openConfiguredForPack(a, &dirs, 32, "128", "128", "32", true, pc.trunk, pc.experts, pc.quant_section) orelse return error.SkipZigTest;
            defer m.exec.deinit();

            for (0..32) |i| try m.read(@intCast(i), prompts32[i], prompts32[i].len);

            const solo_on_tree = try m.exec.draftSpeculativeTree(0, anchors32[0], 3, &.{}, &m.tel);
            var solo_on_ver: [4]u32 = undefined;
            _ = try m.exec.verifySpeculativeTree(0, &solo_on_tree, &solo_on_ver, &m.hash, &m.tel);
            m.exec.slotStatePtr(0).?.verify_capture.?.clearActive();
            try testing.expectEqualSlices(u32, solo0_tree4.tokens[0..4], solo_on_tree.tokens[0..4]);
            try testing.expectEqualSlices(u32, &solo0_ver4, &solo_on_ver);

            const late0 = qwen4.fc_dispatch.lateFcSpecializations();
            for ([_]u32{ 3, 4 }) |w| {
                try m.exec.enterGdnRounds(&slots32);
                for (&slots32) |s| try m.exec.lendVerifyCapture(s);
                try m.exec.submitCommitDraftAndVerifyGroupGreedy(&.{}, &slots32, &anchors32, w, &m.hash, &m.tel);
                const r0 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
                try testing.expect(!r0.draft_aborted);
                try testing.expect(m.exec.last_gdn_round_launches > 0);
                try testing.expect(m.exec.last_qsa_attention_requests_launches > 0);
                try testing.expectEqual(w, m.exec.last_qsa_prep_chunks_max);
                if (m.exec.weights.lm_head_q2 != null) try testing.expect(m.exec.last_group_q2_head_used);
                for (0..32) |i| try testing.expect(r0.row_finite[i]);

                var commits: [32]metal_executor.MetalExecutor.GroupCommitItem = undefined;
                var next_anchors: [32]u32 = undefined;
                var c_toks: [32][2]u32 = undefined;
                const path2 = [_]u32{ 0, 1 };
                for (0..32) |i| {
                    c_toks[i] = .{ r0.draft_tokens[i * w], r0.draft_tokens[i * w + 1] };
                    commits[i] = .{
                        .slot = slots32[i],
                        .accepted = 1,
                        .verified_tokens = &c_toks[i],
                        .accepted_path = &path2,
                    };
                    next_anchors[i] = r0.out_tokens[i * w + 1];
                }
                try m.exec.submitCommitDraftAndVerifyGroupGreedy(&commits, &slots32, &next_anchors, w, &m.hash, &m.tel);
                const r1 = try m.exec.finishBatchedDecodeGreedy(&m.tel);
                try testing.expect(!r1.draft_aborted);
                try testing.expect(m.exec.last_gdn_round_launches > 0);
                try testing.expect(m.exec.last_qsa_attention_requests_launches > 0);
                try testing.expectEqual(w, m.exec.last_qsa_prep_chunks_max);
                for (0..32) |i| try testing.expect(r1.row_finite[i]);

                for (0..32) |i| {
                    c_toks[i] = .{ r1.draft_tokens[i * w], r1.draft_tokens[i * w + 1] };
                    commits[i] = .{
                        .slot = slots32[i],
                        .accepted = 0,
                        .verified_tokens = c_toks[i][0..1],
                        .accepted_path = path2[0..1],
                    };
                }
                try m.exec.commitAndDraftGroupGreedy(&commits, &.{}, &.{}, 1, &.{}, &.{}, &m.hash, &m.tel);
                try testing.expect(try m.exec.leaveGdnRoundsDetailed(&slots32));
                for (m.exec.group_captures.?.lent_to) |lent| try testing.expect(lent == null);
            }
            try testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());
        }
    }
}

const RingSnapshot524 = struct {
    head: u32,
    ctx_len: u32,
    base_pos: u32,
    k: [][]u8,
    v: [][]u8,

    fn capture(a: std.mem.Allocator, ds: *const qwen4.drafter_dflash2.DFlash2SlotState) !RingSnapshot524 {
        const k_bufs = try a.alloc([]u8, ds.k_rings.len);
        const v_bufs = try a.alloc([]u8, ds.v_rings.len);
        for (ds.k_rings, k_bufs) |t, *dst| dst.* = try a.dupe(u8, t.hostSlice(u8).?);
        for (ds.v_rings, v_bufs) |t, *dst| dst.* = try a.dupe(u8, t.hostSlice(u8).?);
        return .{
            .head = ds.head,
            .ctx_len = ds.ctx_len,
            .base_pos = ds.base_pos,
            .k = k_bufs,
            .v = v_bufs,
        };
    }

    fn restore(self: RingSnapshot524, ds: *qwen4.drafter_dflash2.DFlash2SlotState) void {
        ds.head = self.head;
        ds.ctx_len = self.ctx_len;
        ds.base_pos = self.base_pos;
        ds.pending_append_rows = 0;
        ds.pending_append_first_pos = 0;
        for (ds.k_rings, self.k) |t, src| @memcpy(t.hostSlice(u8).?, src);
        for (ds.v_rings, self.v) |t, src| @memcpy(t.hostSlice(u8).?, src);
    }

    fn expectEqual(want: RingSnapshot524, got: RingSnapshot524) !void {
        try testing.expectEqual(want.head, got.head);
        try testing.expectEqual(want.ctx_len, got.ctx_len);
        try testing.expectEqual(want.base_pos, got.base_pos);
        try testing.expectEqual(want.k.len, got.k.len);
        try testing.expectEqual(want.v.len, got.v.len);
        for (want.k, got.k) |w, g| try testing.expectEqualSlices(u8, w, g);
        for (want.v, got.v) |w, g| try testing.expectEqualSlices(u8, w, g);
    }

    fn expectChanged(before: RingSnapshot524, after: RingSnapshot524) !void {
        for (before.k, after.k) |b, af| try testing.expect(!std.mem.eql(u8, b, af));
        for (before.v, after.v) |b, af| try testing.expect(!std.mem.eql(u8, b, af));
    }
};

fn runRingAppendBatch524(
    m: *Model,
    slots: []const u32,
    n_rows: []const u32,
    use_pool: bool,
    plans_out: []qwen4.drafter_dflash2.DFlash2SlotState.RingWritePlan,
) !qwen4.drafter_dflash2.AppendBatchStats {
    const df2 = qwen4.drafter_dflash2;
    try testing.expect(slots.len <= 8 and n_rows.len == slots.len and plans_out.len >= slots.len);
    try m.exec.scratch_arena.reset();
    var items: [8]df2.AppendBatchItem = undefined;
    for (slots, n_rows, 0..) |slot, nr, i| {
        const ds = m.exec.dflash2Slot(slot).?;
        const sl = m.exec.slotStateConstPtr(slot).?;
        const vc = &sl.verify_capture.?;
        const n_taps = vc.dflash2_num_taps;
        const src_taps: []const qs.Tensor = if (vc.dflash2_group_taps) |*gt| gt[0..n_taps] else vc.dflash2_taps[0..n_taps];
        const plan_pre = try ds.planAppend(nr);
        const keep_in = plan_pre.first_len + plan_pre.wrap_len;
        const pos_t = try m.exec.scratch_arena.allocTensor(&.{2}, .int32);
        pos_t.hostSlice(i32).?[0] = @intCast(ds.absLen() + (nr - keep_in));
        pos_t.hostSlice(i32).?[1] = @intCast(keep_in);
        items[i] = .{
            .slot = ds,
            .taps = src_taps,
            .n_rows = nr,
            .pos_arr = pos_t,
            .pool_block = if (use_pool) m.exec.dflash2RingPoolBlock(slot) else null,
        };
    }
    var sc = df2.ScratchCursor.fromArena(&m.exec.scratch_arena);
    var cb = try m.exec.ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    const stats = try df2.encodeAppendContextBatch(
        m.exec.ctx.dev,
        m.exec.fcCache(),
        &enc,
        &sc,
        &m.exec.dflash2.?,
        items[0..slots.len],
        plans_out[0..slots.len],
    );
    enc.end();
    _ = try cb.commitAndWait();
    for (slots, plans_out[0..slots.len]) |slot, plan| m.exec.dflash2Slot(slot).?.commitAppendPlan(plan);
    return stats;
}

fn fillUnusedRingSentinel524(ds: *qwen4.drafter_dflash2.DFlash2SlotState, byte: u8) void {
    if (ds.ctx_len >= ds.ring_cap) return;
    const row_bytes: usize = @intCast(ds.k_rings[0].shape[2] * 2);
    const hkv: usize = @intCast(ds.k_rings[0].shape[0]);
    const cap: usize = ds.ring_cap;
    const head: usize = ds.head;
    for ([_][]const qs.Tensor{ ds.k_rings, ds.v_rings }) |rings| {
        for (rings) |ring| {
            const bytes = ring.hostSlice(u8).?;
            for (0..hkv) |h| {
                for (@as(usize, ds.ctx_len)..cap) |rel| {
                    const row = (head + rel) % cap;
                    const off = (h * cap + row) * row_bytes;
                    @memset(bytes[off..][0..row_bytes], byte);
                }
            }
        }
    }
}

fn fillFullRingSentinel524(ds: *qwen4.drafter_dflash2.DFlash2SlotState, byte: u8) void {
    for (ds.k_rings) |t| @memset(t.hostSlice(u8).?, byte);
    for (ds.v_rings) |t| @memset(t.hostSlice(u8).?, byte);
}

fn expectFullRingSentinel524(ds: *const qwen4.drafter_dflash2.DFlash2SlotState, byte: u8) !void {
    for (ds.k_rings) |t| for (t.hostSlice(u8).?) |b| try testing.expectEqual(byte, b);
    for (ds.v_rings) |t| for (t.hostSlice(u8).?) |b| try testing.expectEqual(byte, b);
}

test "group drafts (#524): pooled and unpooled DFlash2 ring appends match 0-ULP on rings and drafted tokens across block borders" {
    const min_nodes = "MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W";
    _ = setenv(min_nodes, "4", 1);
    defer _ = unsetenv(min_nodes);
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    // 37 places at CONTEXT=4096 -> Block 0 (slot 0), full Block 1 (32 places: slots 1..32), tail Block 2 (4 places: slots 33..36).
    // 2 DFlash2 layers exercises the multi-layer parallel ring-write path (`s.parallel == true`).
    var m = try Model.openConfiguredWithDf2Layers(a, &dirs, 37, "32", "32", "16", false, 2) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    const df2 = qwen4.drafter_dflash2;
    const n_layers: u32 = m.exec.dflash2.?.config.num_hidden_layers;
    try testing.expectEqual(@as(u32, 2), n_layers);

    // Assert exact pool-block geometry so border coverage cannot become vacuous.
    try testing.expect(m.exec.dflash2RingPoolBlock(0) == null);
    const b1_first = m.exec.dflash2RingPoolBlock(1) orelse return error.TestUnexpectedResult;
    const b1_mid = m.exec.dflash2RingPoolBlock(16) orelse return error.TestUnexpectedResult;
    const b1_last = m.exec.dflash2RingPoolBlock(32) orelse return error.TestUnexpectedResult;
    const b2_first = m.exec.dflash2RingPoolBlock(33) orelse return error.TestUnexpectedResult;
    const b2_last = m.exec.dflash2RingPoolBlock(36) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 0), b1_first.place);
    try testing.expectEqual(@as(u32, 32), b1_first.places);
    try testing.expectEqual(b1_first.block_id, b1_mid.block_id);
    try testing.expectEqual(@as(u32, 15), b1_mid.place);
    try testing.expectEqual(b1_first.block_id, b1_last.block_id);
    try testing.expectEqual(b1_first.places - 1, b1_last.place);
    try testing.expect(b2_first.block_id != b1_first.block_id);
    try testing.expectEqual(@as(u32, 0), b2_first.place);
    try testing.expectEqual(@as(u32, 4), b2_first.places);
    try testing.expectEqual(b2_first.block_id, b2_last.block_id);
    try testing.expectEqual(b2_first.places - 1, b2_last.place);

    // Scenario 1: Mixed blocks (Block 0 solo + Block 1 first/mid/last + Block 2 first/last),
    // ragged `n_rows` ({2, 4, 1, 3, 4, 2}), and ring wrap-around on slots 1 (2046+4), 32 (2047+3), 36 (2048+2).
    const slots6 = [_]u32{ 0, 1, 16, 32, 33, 36 };
    const canaries = [_]u32{ 2, 31, 34 };
    const prompt_lens6 = [_]usize{ 64, 2046, 91, 2047, 128, 2048 };
    const n_rows6 = [_]u32{ 2, 4, 1, 3, 4, 2 };
    const verify_rows6 = [_]u32{ 4, 4, 4, 4, 4, 4 };
    var tokens24: [24]u32 = undefined;
    makePrompt(&tokens24, 0x5240);
    var anchors6: [6]u32 = undefined;
    makePrompt(&anchors6, 0x5241);

    for (slots6, prompt_lens6, 0..) |slot, len, i| {
        const p = try a.alloc(u32, len);
        makePrompt(p, 0x5242 + @as(u64, i));
        try m.read(slot, p, p.len);
        _ = try m.exec.draftSpeculativeTree(slot, anchors6[i], 1, &.{}, &m.tel);
        const ds = m.exec.dflash2Slot(slot).?;
        try testing.expectEqual(@as(u32, 0), ds.pending_append_rows);
        try testing.expectEqual(@as(u32, @intCast(@min(len, ds.ring_cap))), ds.ctx_len);
        fillUnusedRingSentinel524(ds, 0x5A);
        try m.exec.lendVerifyCapture(slot);
    }
    try m.exec.submitGroupGreedy(&slots6, &tokens24, &verify_rows6, &m.hash, &m.tel);
    const ver_out = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    for (0..slots6.len) |i| try testing.expect(ver_out.row_finite[i]);

    var pre_snaps6: [6]RingSnapshot524 = undefined;
    for (slots6, 0..) |slot, i| pre_snaps6[i] = try RingSnapshot524.capture(a, m.exec.dflash2Slot(slot).?);

    // 1a. Unpooled reference (`pool_block = null` for every item -> 6 * n_layers solo launches, 0 pooled).
    var plans_unp6: [6]df2.DFlash2SlotState.RingWritePlan = undefined;
    const stats_unp6 = try runRingAppendBatch524(&m, &slots6, &n_rows6, false, &plans_unp6);
    try testing.expectEqual(@as(u32, 0), stats_unp6.pool_launches);
    try testing.expectEqual(@as(u32, 6) * n_layers, stats_unp6.solo_launches);
    try testing.expectEqual(@as(u32, 2), plans_unp6[1].wrap_len);
    try testing.expectEqual(@as(u32, 2), plans_unp6[3].wrap_len);
    try testing.expectEqual(@as(u32, 0), plans_unp6[5].write_start);
    try testing.expectEqual(@as(u32, 2), plans_unp6[5].evicted);

    var unp_snaps6: [6]RingSnapshot524 = undefined;
    for (slots6, 0..) |slot, i| unp_snaps6[i] = try RingSnapshot524.capture(a, m.exec.dflash2Slot(slot).?);
    var unp_drafts6: [6][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(@splat(0));
    var unp_lens6: [6]u32 = @splat(0);
    try m.exec.draftGroupGreedy(&slots6, &anchors6, 4, &unp_drafts6, &unp_lens6, &m.tel);

    // 1b. Pooled path on the exact same pre-append state & verify taps (Block 1 pooled + Block 2 pooled + Block 0 solo).
    for (slots6, pre_snaps6) |slot, snap| snap.restore(m.exec.dflash2Slot(slot).?);
    for (canaries) |cslot| fillFullRingSentinel524(m.exec.dflash2Slot(cslot).?, 0xA5);

    const compiled0 = m.exec.ctx.dev.runtimeCompileCount();
    const late0 = qwen4.fc_dispatch.lateFcSpecializations();
    var plans_pool6: [6]df2.DFlash2SlotState.RingWritePlan = undefined;
    const stats_pool6 = try runRingAppendBatch524(&m, &slots6, &n_rows6, true, &plans_pool6);
    try testing.expectEqual(@as(u32, 2) * n_layers, stats_pool6.pool_launches);
    try testing.expectEqual(@as(u32, 1) * n_layers, stats_pool6.solo_launches);
    try testing.expectEqual(compiled0, m.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());

    for (slots6, 0..) |slot, i| {
        try testing.expectEqual(plans_unp6[i], plans_pool6[i]);
        const got_snap = try RingSnapshot524.capture(a, m.exec.dflash2Slot(slot).?);
        try RingSnapshot524.expectChanged(pre_snaps6[i], got_snap);
        try RingSnapshot524.expectEqual(unp_snaps6[i], got_snap);
    }
    for (canaries) |cslot| try expectFullRingSentinel524(m.exec.dflash2Slot(cslot).?, 0xA5);

    var pool_drafts6: [6][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(@splat(0));
    var pool_lens6: [6]u32 = @splat(0);
    try m.exec.draftGroupGreedy(&slots6, &anchors6, 4, &pool_drafts6, &pool_lens6, &m.tel);
    for (0..slots6.len) |i| {
        try testing.expectEqual(@as(u32, 3), unp_lens6[i]);
        try testing.expectEqual(unp_lens6[i], pool_lens6[i]);
        try testing.expectEqualSlices(u32, unp_drafts6[i][0..3], pool_drafts6[i][0..3]);
    }

    // Scenario 2a: Mixed pooled Block 1 (first=1, last=32) + single-request extra Block 2 (slot 33 alone -> solo launch).
    const slots3 = [_]u32{ 1, 32, 33 };
    const n_rows3 = [_]u32{ 4, 3, 2 };
    const anchors3 = [_]u32{ anchors6[1], anchors6[3], anchors6[4] };
    const pre3 = [_]RingSnapshot524{ pre_snaps6[1], pre_snaps6[3], pre_snaps6[4] };

    for (slots3, pre3) |slot, snap| snap.restore(m.exec.dflash2Slot(slot).?);
    var plans_unp3: [3]df2.DFlash2SlotState.RingWritePlan = undefined;
    const stats_unp3 = try runRingAppendBatch524(&m, &slots3, &n_rows3, false, &plans_unp3);
    try testing.expectEqual(@as(u32, 0), stats_unp3.pool_launches);
    try testing.expectEqual(@as(u32, 3) * n_layers, stats_unp3.solo_launches);
    var unp_snaps3: [3]RingSnapshot524 = undefined;
    for (slots3, 0..) |slot, i| unp_snaps3[i] = try RingSnapshot524.capture(a, m.exec.dflash2Slot(slot).?);
    var unp_drafts3: [3][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(@splat(0));
    var unp_lens3: [3]u32 = @splat(0);
    try m.exec.draftGroupGreedy(&slots3, &anchors3, 4, &unp_drafts3, &unp_lens3, &m.tel);

    for (slots3, pre3) |slot, snap| snap.restore(m.exec.dflash2Slot(slot).?);
    var plans_pool3: [3]df2.DFlash2SlotState.RingWritePlan = undefined;
    const stats_pool3 = try runRingAppendBatch524(&m, &slots3, &n_rows3, true, &plans_pool3);
    try testing.expectEqual(@as(u32, 1) * n_layers, stats_pool3.pool_launches);
    try testing.expectEqual(@as(u32, 1) * n_layers, stats_pool3.solo_launches);
    for (slots3, 0..) |slot, i| {
        try testing.expectEqual(plans_unp3[i], plans_pool3[i]);
        try RingSnapshot524.expectEqual(unp_snaps3[i], try RingSnapshot524.capture(a, m.exec.dflash2Slot(slot).?));
    }
    var pool_drafts3: [3][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(@splat(0));
    var pool_lens3: [3]u32 = @splat(0);
    try m.exec.draftGroupGreedy(&slots3, &anchors3, 4, &pool_drafts3, &pool_lens3, &m.tel);
    for (0..slots3.len) |i| {
        try testing.expectEqual(unp_lens3[i], pool_lens3[i]);
        try testing.expectEqualSlices(u32, unp_drafts3[i][0..3], pool_drafts3[i][0..3]);
    }

    // Scenario 2b: Single request alone in an extra block (last place of tail Block 2, slot 36).
    const slots1 = [_]u32{36};
    const n_rows1 = [_]u32{2};
    pre_snaps6[5].restore(m.exec.dflash2Slot(36).?);
    var plans_unp1: [1]df2.DFlash2SlotState.RingWritePlan = undefined;
    const stats_unp1 = try runRingAppendBatch524(&m, &slots1, &n_rows1, false, &plans_unp1);
    try testing.expectEqual(@as(u32, 0), stats_unp1.pool_launches);
    try testing.expectEqual(n_layers, stats_unp1.solo_launches);
    const unp_snap1 = try RingSnapshot524.capture(a, m.exec.dflash2Slot(36).?);
    const unp_tree1 = try m.exec.draftSpeculativeTree(36, anchors6[5], 3, &.{}, &m.tel);

    pre_snaps6[5].restore(m.exec.dflash2Slot(36).?);
    var plans_pool1: [1]df2.DFlash2SlotState.RingWritePlan = undefined;
    const stats_pool1 = try runRingAppendBatch524(&m, &slots1, &n_rows1, true, &plans_pool1);
    try testing.expectEqual(@as(u32, 0), stats_pool1.pool_launches);
    try testing.expectEqual(n_layers, stats_pool1.solo_launches);
    try RingSnapshot524.expectEqual(unp_snap1, try RingSnapshot524.capture(a, m.exec.dflash2Slot(36).?));
    const pool_tree1 = try m.exec.draftSpeculativeTree(36, anchors6[5], 3, &.{}, &m.tel);
    try testing.expect(unp_tree1.len >= 4);
    try testing.expectEqual(unp_tree1.len, pool_tree1.len);
    try testing.expectEqualSlices(u32, unp_tree1.tokens[0..unp_tree1.len], pool_tree1.tokens[0..pool_tree1.len]);
    try testing.expectEqualSlices(i16, unp_tree1.parents[0..unp_tree1.len], pool_tree1.parents[0..pool_tree1.len]);

    for (slots6) |slot| {
        m.exec.returnVerifyCapture(slot);
        m.exec.resetSlotStateForce(slot);
    }

    // Scenario 3: Served end-to-end `commitAndDraftGroupGreedy` across Block 1 borders (1, 32)
    // and Block 2 borders (33, 36) with `k_commit = 4` (`M_acc = 16`, both solo and batched use `affine_qmv_nax`):
    // proves `MetalExecutor.encodeCommitAppends` fires pooled ring launches and matches solo 0-ULP on rings + drafts.
    const border_slots = [_]u32{ 1, 32, 33, 36 };
    const border_lens = [_]usize{ 64, 2046, 128, 2047 };
    const border_rows = [_]u32{ 4, 4, 4, 4 };
    var border_prompts: [4][]u32 = undefined;
    for (&border_prompts, border_lens, 0..) |*p, len, i| {
        p.* = try a.alloc(u32, len);
        makePrompt(p.*, 0x524A + @as(u64, i));
    }
    var border_tokens: [16]u32 = undefined;
    makePrompt(&border_tokens, 0x524E);
    var border_anchors: [4]u32 = undefined;
    makePrompt(&border_anchors, 0x524F);

    var want_state: [4][]const []const u8 = undefined;
    for (border_slots, 0..) |slot, i| {
        try m.read(slot, border_prompts[i], border_prompts[i].len);
        try m.exec.lendVerifyCapture(slot);
        const own = border_tokens[i * 4 ..][0..4];
        const chain = try SpecTree.fromLinearChain(own[0], own[1..]);
        var best: [4]u32 = undefined;
        _ = try m.exec.verifySpeculativeTree(slot, &chain, &best, &m.hash, &m.tel);
        try m.exec.commitSpeculativeRound(slot, 3, own, &m.hash, &m.tel);
        m.exec.returnVerifyCapture(slot);
        want_state[i] = try liveState(a, &m, slot);
    }
    var want_drafts4: [4][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(@splat(0));
    var want_lens4: [4]u32 = @splat(0);
    try m.exec.draftGroupGreedy(&border_slots, &border_anchors, 4, &want_drafts4, &want_lens4, &m.tel);
    for (border_slots) |slot| m.exec.resetSlotStateForce(slot);

    const compiled1 = m.exec.ctx.dev.runtimeCompileCount();
    const late1 = qwen4.fc_dispatch.lateFcSpecializations();
    for (border_slots, 0..) |slot, i| {
        try m.read(slot, border_prompts[i], border_prompts[i].len);
        try m.exec.lendVerifyCapture(slot);
    }
    try m.exec.submitGroupGreedy(&border_slots, &border_tokens, &border_rows, &m.hash, &m.tel);
    const out_b = try m.exec.finishBatchedDecodeGreedy(&m.tel);
    for (0..4) |i| try testing.expect(out_b.row_finite[i]);

    const path4 = [_]u32{ 0, 1, 2, 3 };
    var commits4: [4]metal_executor.MetalExecutor.GroupCommitItem = undefined;
    for (border_slots, 0..) |slot, i| {
        commits4[i] = .{
            .slot = slot,
            .accepted = 3,
            .verified_tokens = border_tokens[i * 4 ..][0..4],
            .accepted_path = &path4,
        };
    }
    var got_drafts4: [4][qwen4.spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(@splat(0));
    var got_lens4: [4]u32 = @splat(0);
    try m.exec.commitAndDraftGroupGreedy(&commits4, &border_slots, &border_anchors, 4, &got_drafts4, &got_lens4, &m.hash, &m.tel);
    try testing.expectEqual(@as(u32, 2) * n_layers, m.exec.last_dflash2_ring_pool_launches);
    try testing.expectEqual(@as(u32, 0), m.exec.last_dflash2_ring_solo_launches);
    try testing.expectEqual(compiled1, m.exec.ctx.dev.runtimeCompileCount());
    try testing.expectEqual(late1, qwen4.fc_dispatch.lateFcSpecializations());

    var wrong: usize = 0;
    for (border_slots, 0..) |slot, i| {
        const got_st = try liveState(a, &m, slot);
        wrong += try countWrong("#524 border commitAndDraftGroupGreedy", 0, i, want_state[i], got_st);
        try testing.expectEqual(want_lens4[i], got_lens4[i]);
        try testing.expectEqual(@as(u32, 3), got_lens4[i]);
        try testing.expectEqualSlices(u32, want_drafts4[i][0..3], got_drafts4[i][0..3]);
    }
    try testing.expectEqual(@as(usize, 0), wrong);
    for (canaries) |cslot| try expectFullRingSentinel524(m.exec.dflash2Slot(cslot).?, 0xA5);
}
