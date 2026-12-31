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

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const Model = struct {
    exec: metal_executor.MetalExecutor,
    hash: qwen4.ple_hash.NgramHash,
    tel: Telemetry = .{},

    /// Null without a GPU that can run the packs.
    fn open(a: std.mem.Allocator, dirs: *[2]testing.TmpDir) !?Model {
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
            .kind = .hint4v2_s16d16,
            .trunk_kind = .hint8,
            .quant_section = layout.HINT4V2_S16D16_SECTION,
            .norms = .folded,
            .ple_rows = 1,
        };
        const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
        var hash = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
        spec.ple_rows = hash.total_rows;
        try writePack(io, dirs[0].dir, a, try layout.model(a, spec), 0xDF2_0001);
        try writePack(io, dirs[1].dir, a, try layout.drafter(a, .{ .vocab = VOCAB, .layers = 1, .target_layers = &.{ 0, 1 }, .conv = true }), 0xDF2_0002);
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
            PLACES,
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

test "group drafts: a verify capture is lent to one request at a time and comes back" {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var dirs = [2]testing.TmpDir{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
    defer for (&dirs) |*d| d.cleanup();
    var m = try Model.open(arena.allocator(), &dirs) orelse return error.SkipZigTest;
    defer m.exec.deinit();

    // Place 0 has its own, so it needs no memory.
    try m.exec.lendVerifyCapture(0);
    try testing.expect(m.exec.group_captures == null);

    const before = m.exec.liveMemoryStats(false).active;
    const count = metal_executor.GroupCaptures.COUNT;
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
    for (1..count + 1) |slot| try m.exec.lendVerifyCapture(@intCast(slot));
}
