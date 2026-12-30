// SPDX-License-Identifier: Apache-2.0
//! Served draft rounds against plain decode, on a real pack. Both tests fail without a pack and prompts.
//!
//! - `QWEN4_REAL_PACK`: the model folder.
//! - `QWEN4_REAL_OPTIONS`: the engine options as JSON, as a server passes them (route, draft_model). Default `{}`.
//! - `QWEN4_REAL_PROMPTS`: one or more files, separated by commas. Each holds one prompt as token ids, separated by
//!   spaces, line ends or commas.
//! - `QWEN4_REAL_TOKENS`: tokens per answer, 1024 by default.
//! - `QWEN4_REAL_DRAFTER`: `none` if the pack must open without a drafter; both tests then repeat plain decode.
//!
//! The output holds positions and counts only, no text and no token ids.

const std = @import("std");
const qwen4 = @import("qwen4");

const vt = qwen4.vtable;
const entry = qwen4.engine_entry;
const Span = vt.Span(u32);
const alloc = std.testing.allocator;

const Setup = struct {
    arena: std.heap.ArenaAllocator,
    pack: []const u8,
    options: []const u8,
    prompts: [][]u32,
    n_tokens: u32,
    context: u32,
    drafter: bool,

    fn env(name: [*:0]const u8) ?[]const u8 {
        const s = std.mem.trim(u8, std.mem.span(std.c.getenv(name) orelse return null), " \t\r\n");
        return if (s.len > 0) s else null;
    }

    fn read() !Setup {
        // Not a skip: this step runs only on purpose, and a lost setting must not look like a pass.
        const pack = env("QWEN4_REAL_PACK") orelse {
            std.debug.print("[real pack] QWEN4_REAL_PACK is not set\n", .{});
            return error.NoPack;
        };
        const files = env("QWEN4_REAL_PROMPTS") orelse {
            std.debug.print("[real pack] QWEN4_REAL_PROMPTS is not set\n", .{});
            return error.NoPrompts;
        };
        var arena = std.heap.ArenaAllocator.init(alloc);
        errdefer arena.deinit();
        const a = arena.allocator();
        const n_tokens = try std.fmt.parseInt(u32, env("QWEN4_REAL_TOKENS") orelse "1024", 10);
        if (n_tokens < 16) return error.TooFewTokens;
        const drafter = env("QWEN4_REAL_DRAFTER");
        if (drafter != null and !std.mem.eql(u8, drafter.?, "none")) return error.UnknownDrafter;

        var prompts: std.ArrayList([]u32) = .empty;
        var longest: usize = 0;
        var paths = std.mem.tokenizeScalar(u8, files, ',');
        while (paths.next()) |path| {
            const text = try qwen4.pack_fs.readOperatorFile(a, path, 16 * 1024 * 1024);
            var ids: std.ArrayList(u32) = .empty;
            var it = std.mem.tokenizeAny(u8, text, " \t\r\n,");
            while (it.next()) |s| try ids.append(a, try std.fmt.parseInt(u32, s, 10));
            if (ids.items.len == 0) return error.EmptyPrompt;
            longest = @max(longest, ids.items.len);
            try prompts.append(a, ids.items);
        }
        if (prompts.items.len == 0) return error.NoPrompts;
        return .{
            .arena = arena,
            .pack = pack,
            .options = env("QWEN4_REAL_OPTIONS") orelse "{}",
            .prompts = prompts.items,
            .n_tokens = n_tokens,
            .context = @intCast(longest + n_tokens + 64),
            .drafter = drafter == null,
        };
    }

    fn deinit(self: *Setup) void {
        self.arena.deinit();
    }

    /// One slot; no memory budget, so the limit of the device holds.
    fn open(self: *const Setup) vt.Open {
        return .{
            .model_dir = vt.Str.of(self.pack),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = self.context,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of(self.options),
            .host = &host,
        };
    }
};

var host_ctx: u8 = 0;
const host: vt.Host = .{ .ctx = @ptrCast(&host_ctx), .log = noopLog, .wake = noopWake };
fn noopLog(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
fn noopWake(_: *anyopaque) callconv(.c) void {}

/// Both runs of a prompt must read it anew: a kept prompt would skip most of the second prefill.
const COLD: vt.CacheHint = .{ .keep = false, .cold = true };

fn ok(v: vt.Verdict, what: []const u8) !void {
    if (v.isOk()) return;
    std.debug.print("[real pack] {s} failed: {s}\n", .{ what, v.whySlice() });
    return error.StepRefused;
}

/// One greedy request through the engine.
const Answer = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    reason: entry.Reason = .failed,
    drafted: u64 = 0,
    accepted: u64 = 0,
    toks: []u32,
    len: usize = 0,

    fn onEvent(ctx: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
        const self: *Answer = @ptrCast(@alignCast(ctx));
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (ev.kind) {
            .tokens => for (ev.tokensSlice()) |t| {
                if (self.len < self.toks.len) self.toks[self.len] = t;
                self.len += 1;
            },
            .finished => {
                self.done = true;
                self.reason = ev.reason;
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

    fn run(self: *Answer, eng: entry.Engine, eh: *anyopaque, id: u64, prompt: []const u32, drafts: bool) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        try ok(eng.submit.?(eh, id, &.{
            .prompt = Span.of(prompt),
            .max_tokens = @intCast(self.toks.len),
            .no_drafts = !drafts,
            .cache = COLD,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(self), .event = onEvent }), "submit");
        {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            while (!self.done) self.cond.waitUncancelable(io, &self.mu);
        }
        // The engine always stops at the model's own end tokens, so an answer may be shorter than asked for.
        if (self.reason != .length and self.reason != .stop) {
            std.debug.print("[real pack] the request ended with {s}\n", .{@tagName(self.reason)});
            return error.RequestFailed;
        }
        try std.testing.expect(self.len > 0 and self.len <= self.toks.len);
    }

    fn text(self: *const Answer) []const u32 {
        return self.toks[0..self.len];
    }
};

test "real pack: greedy answers with drafts are the answers without" {
    var s = try Setup.read();
    defer s.deinit();
    const eng = entry.loadEngineV2();
    var info: entry.Info = .{};
    var v: entry.Verdict = .{};
    const eh = eng.open.?(&s.open(), &info, &v) orelse {
        std.debug.print("[real pack] open failed: {s}\n", .{v.whySlice()});
        return error.OpenFailed;
    };
    defer eng.close.?(eh);
    try std.testing.expectEqual(s.drafter, info.caps.drafts);

    const a = s.arena.allocator();
    var wrong: usize = 0;
    var drafts: u64 = 0;
    for (s.prompts, 0..) |prompt, pi| {
        var plain: Answer = .{ .toks = try a.alloc(u32, s.n_tokens) };
        try plain.run(eng, eh, 10 * pi + 1, prompt, false);
        try std.testing.expectEqual(@as(u64, 0), plain.drafted);
        for (0..2) |n| {
            var drafted: Answer = .{ .toks = try a.alloc(u32, s.n_tokens) };
            try drafted.run(eng, eh, 10 * pi + 2 + n, prompt, true);
            drafts += drafted.drafted;
            // A shorter answer differs at the length of the shorter one.
            const diff = std.mem.indexOfDiff(u32, plain.text(), drafted.text());
            const same = diff == null and plain.reason == drafted.reason;
            wrong += @intFromBool(!same);
            std.debug.print("[real pack] answer: prompt {d} of {d} tokens, run {d}: {d} of {d} drafts accepted, ", .{ pi, prompt.len, n, drafted.accepted, drafted.drafted });
            if (same) {
                std.debug.print("all {d} tokens equal, both ended with {s}\n", .{ plain.len, @tagName(plain.reason) });
            } else std.debug.print("DIFFERENT from token {d} on: plain {d} tokens, ended with {s}, with drafts {d} tokens, ended with {s}\n", .{
                diff orelse plain.len, plain.len, @tagName(plain.reason), drafted.len, @tagName(drafted.reason),
            });
        }
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
    try std.testing.expectEqual(s.drafter, drafts > 0); // the engine may choose plain decode, but not for every prompt
}

/// The best token of a row, the lowest id on a tie, and its lead over the second one.
const Best = struct {
    tok: u32,
    lead: f32,

    fn of(row: []const f32) Best {
        var tok: usize = 0;
        var second = -std.math.inf(f32);
        for (row[1..], 1..) |x, i| {
            if (x > row[tok]) {
                second = row[tok];
                tok = i;
            } else second = @max(second, x);
        }
        return .{ .tok = @intCast(tok), .lead = row[tok] - second };
    }
};

fn hashRow(row: []const f32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(row));
}

const Model = struct {
    h: *anyopaque,
    chunk: usize,
    slot: u32 = 0,

    /// Prefills `prompt` as the engine does and returns the best next token.
    fn begin(self: *Model, prompt: []const u32, drafts: bool) !u32 {
        var slot: u64 = 0;
        var cached: u32 = 0;
        try ok(vt.vtable.alloc_slot.?(self.h, 1, Span.of(prompt), &COLD, &slot, &cached), "alloc_slot");
        try std.testing.expectEqual(@as(u32, 0), cached);
        self.slot = @intCast(slot);
        vt.setSlotMtpObserveEnabled(self.h, self.slot, drafts and vt.activeDrafterKind(self.h) == .mtp);
        const window = vt.dflash2SlidingWindow(self.h);
        defer vt.drainPendingPlePrefetch(self.h);
        var row: ?[]const f32 = null;
        var pos: usize = 0;
        while (pos < prompt.len) {
            const end = @min(pos + self.chunk, prompt.len);
            const next = @min(end + self.chunk, prompt.len);
            const last = end == prompt.len;
            vt.setSlotDFlash2TapEnabled(self.h, self.slot, drafts and prompt.len - end < window);
            try ok(vt.prefillSliceAt(self.h, self.slot, prompt[pos..end], null, last, .{
                .next_tokens = prompt[end..next],
                .rem_after_chunk = prompt.len - end,
                .next_emit_logits = !last and next == prompt.len,
            }, &row), "prefill");
            pos = end;
        }
        vt.setSlotDFlash2TapEnabled(self.h, self.slot, drafts);
        return Best.of(row.?).tok;
    }

    fn finish(self: *Model) void {
        vt.discardPendingMtpLazyForSlot(self.h, self.slot);
        vt.vtable.free_slot.?(self.h, self.slot, 0, 0);
    }

    fn step(self: *Model, tok: u32) ![]const f32 {
        var row: ?[]const f32 = null;
        try ok(vt.decodeStepSlice(self.h, self.slot, tok, &row), "decode step");
        return row.?;
    }
};

/// Plain decode of one prompt: `toks[i + 1]` is the best token of the row after `toks[i]`.
const Plain = struct {
    toks: []u32,
    rows: []u64,
    leads: []f32,
};

const Counts = struct {
    rounds: usize = 0,
    plain_steps: usize = 0,
    branched: usize = 0,
    drafted: usize = 0,
    accepted: usize = 0,
    rows: usize = 0,
    /// Rows of rounds that return only the best tokens.
    best_only: usize = 0,
    /// Single-wait rounds: all, those since the last full row, and the runs of them that a full row followed.
    single_wait: usize = 0,
    run: usize = 0,
    runs_proven: usize = 0,
    wrong_rows: usize = 0,
    wrong_best: usize = 0,

    fn check(c: *Counts, p: *const Plain, at: usize, row: ?[]const f32, best: u32) void {
        const bad_row = if (row) |r| hashRow(r) != p.rows[at] else false;
        const bad_best = best != p.toks[at + 1];
        c.rows += 1;
        c.best_only += @intFromBool(row == null);
        c.wrong_rows += @intFromBool(bad_row);
        c.wrong_best += @intFromBool(bad_best);
        if (!bad_row and !bad_best) return;
        if (c.wrong_rows + c.wrong_best > 20) return;
        std.debug.print("[real pack] row after token {d}, {s} round {d}, single-wait rounds so far {d}: {s}, plain decode's best token leads by {d:.4}\n", .{
            at, if (row == null) "best-token" else "full-row", c.rounds, c.single_wait, if (bad_best) "ANOTHER BEST TOKEN" else "other bits, same best token", p.leads[at],
        });
    }
};

/// One greedy round as DFlash2 requests are served: check, commit and the next draft in one wait. It returns only the
/// best tokens, and it accepts by them, so a wrong one ends the test. Returns the rows committed.
fn singleWaitRound(m: *Model, prompt_len: usize, p: *const Plain, c: *Counts, at: usize, tree: *qwen4.spec_tree.SpecTree) !usize {
    const n = p.rows.len;
    const left = n - at;
    // Drafted ahead only if a full draft fits after any number of accepted tokens.
    const full = vt.dflash2DraftCount(m.h);
    const next = if (left > tree.len and @min(cap(m, prompt_len + at + 1, left - 1), cap(m, prompt_len + at + tree.len, left - tree.len)) >= full) full else 0;
    var res: vt.VerifyCommitAndDraftTreeResult = undefined;
    try ok(vt.verifyCommitAndDraftNextTree(m.h, m.slot, tree, &.{}, @intCast(left), @intCast(left), entry.no_token, next, false, &res), "single-wait round");
    c.single_wait += 1;
    const wrong = c.wrong_best;
    for (res.accepted_path[0..res.k_commit], 0..) |node, i| c.check(p, at + i, null, res.verify_argmax[node]);
    if (c.wrong_best != wrong) return error.SingleWaitRoundWrong;
    const k: usize = res.k_commit;
    try std.testing.expectEqualSlices(u32, p.toks[at..][0..k], res.committed_tokens[0..k]);
    try std.testing.expectEqual(p.toks[at + k], res.bonus_token);
    if (res.next_tree) |t| {
        tree.* = t;
    } else if (at + k < n) {
        try ok(vt.draftSpeculativeTree(m.h, m.slot, p.toks[at + k], cap(m, prompt_len + at + k, n - at - k), &.{}, tree), "draft");
    }
    return k;
}

/// Greedy rounds with the draft trees of DFlash2: runs of four rounds with one wait, then of four that wait twice and
/// return full rows. The first full rows after a run have the bits of plain decode only if the run left the right state.
/// In the rounds with full rows the plain answer decides what is accepted, so that one wrong row does not change the
/// rows after it.
fn treeRounds(m: *Model, prompt_len: usize, p: *const Plain, c: *Counts) !void {
    const n = p.rows.len;
    var at: usize = 0;
    var tree: qwen4.spec_tree.SpecTree = undefined;
    try ok(vt.draftSpeculativeTree(m.h, m.slot, p.toks[0], cap(m, prompt_len, n), &.{}, &tree), "draft");
    while (at < n) {
        if (tree.len < 2) {
            // No draft fits here, as just before sparse attention starts, or at the end.
            const row = try m.step(p.toks[at]);
            c.check(p, at, row, Best.of(row).tok);
            c.plain_steps += 1;
            c.runs_proven += @intFromBool(c.run > 0);
            c.run = 0;
            at += 1;
            if (at < n) try ok(vt.draftSpeculativeTree(m.h, m.slot, p.toks[at], cap(m, prompt_len + at, n - at), &.{}, &tree), "draft");
            continue;
        }
        c.rounds += 1;
        c.drafted += tree.len - 1;
        c.branched += @intFromBool(!tree.isLinearChain());
        if ((c.rounds - 1) % 8 < 4 and vt.supportsVerifyCommitAndDraftNextTree(m.h, m.slot, &tree, 0, false)) {
            const k = try singleWaitRound(m, prompt_len, p, c, at, &tree);
            c.accepted += k - 1;
            at += k;
            c.run += 1;
            continue;
        }
        var rows: [vt_max_rows]?[]const f32 = @splat(null);
        try ok(vt.verifySpeculativeTreeLogits(m.h, m.slot, &tree, rows[0..tree.len]), "check");
        c.runs_proven += @intFromBool(c.run > 0);
        c.run = 0;
        var path: [vt_max_rows]u32 = @splat(0);
        var k: usize = 0;
        var node: ?usize = 0;
        while (node) |i| {
            path[k] = @intCast(i);
            c.check(p, at + k, rows[i].?, Best.of(rows[i].?).tok);
            k += 1;
            node = null;
            if (at + k < n) for (i + 1..tree.len) |j| {
                if (tree.parents[j] == i and tree.tokens[j] == p.toks[at + k]) {
                    node = j;
                    break;
                }
            };
        }
        c.accepted += k - 1;
        const toks = p.toks[at..][0..k];
        at += k;
        try ok(vt.commitAndDraftNextTree(m.h, m.slot, @intCast(k - 1), toks, path[0..k], p.toks[at], if (at < n) cap(m, prompt_len + at, n - at) else 0, &.{}, &tree), "commit");
    }
}

/// The same with the draft chain of MTP. Rounds of one kind commit and draft in one command and are checked by their
/// logits. Rounds of the other kind are checked in that command too, as greedy requests are served; it returns only the
/// best tokens.
fn chainRounds(m: *Model, prompt_len: usize, p: *const Plain, c: *Counts) !void {
    const n = p.rows.len;
    var at: usize = 0;
    var drafts: [vt_max_rows]u32 = undefined;
    var best: [vt_max_rows]u32 = undefined;
    var n_draft: u32 = 0;
    var checked = false;
    try ok(vt.draftLinearStep(m.h, m.slot, p.toks[0], cap(m, prompt_len, n), &drafts, null, &n_draft), "draft");
    while (at < n) {
        if (n_draft == 0) {
            const row = try m.step(p.toks[at]);
            c.check(p, at, row, Best.of(row).tok);
            c.plain_steps += 1;
            at += 1;
            if (at < n) try ok(vt.draftLinearStep(m.h, m.slot, p.toks[at], cap(m, prompt_len + at, n - at), &drafts, null, &n_draft), "draft");
            checked = false;
            continue;
        }
        var rows: [vt_max_rows]?[]const f32 = @splat(null);
        if (!checked) try ok(vt.verifyLinearSlice(m.h, m.slot, p.toks[at], Span.of(drafts[0..n_draft]), &rows), "check");
        c.rounds += 1;
        c.drafted += n_draft;
        var k: usize = 0;
        while (true) {
            const row = if (checked) null else rows[k].?;
            c.check(p, at + k, row, if (row) |r| Best.of(r).tok else best[k]);
            k += 1;
            if (k > n_draft or at + k >= n or drafts[k - 1] != p.toks[at + k]) break;
        }
        c.accepted += k - 1;
        const toks = p.toks[at..][0..k];
        const path = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        at += k;
        const next = if (at < n) cap(m, prompt_len + at, n - at) else 0;
        const root = p.toks[at];
        // Runs of four rounds of each kind, so that fused checks also follow each other.
        checked = next > 0 and c.rounds % 8 >= 4;
        if (checked) {
            // As greedy requests are served: while this check runs, the round after it may be drafted already.
            try ok(vt.commitAndDraftVerifyNextMtpLazy(m.h, m.slot, @intCast(k - 1), toks, path[0..k], root, next, &.{}, at + 1 < n, drafts[0..next], best[0 .. next + 1], &n_draft), "commit, draft and check");
            checked = n_draft > 0;
        } else if (next > 0) {
            try ok(vt.commitAndDraftNextMtp(m.h, m.slot, @intCast(k - 1), toks, path[0..k], root, next, drafts[0..next], &n_draft), "commit and draft");
        } else {
            try ok(vt.commitSpeculative(m.h, m.slot, @intCast(k - 1), toks), "commit");
            n_draft = 0;
        }
    }
}

fn plainSteps(m: *Model, p: *const Plain, c: *Counts) !void {
    for (0..p.rows.len) |at| {
        const row = try m.step(p.toks[at]);
        c.check(p, at, row, Best.of(row).tok);
        c.plain_steps += 1;
    }
}

const vt_max_rows = 8;

/// The drafts that a round at `pos` may hold when `left` more rows are wanted.
fn cap(m: *const Model, pos: usize, left: usize) u32 {
    return @min(vt.maxDraftAt(m.h, @intCast(pos)), vt.internalMaxDraftTokens(m.h), vt_max_rows - 1, @as(u32, @intCast(left - 1)));
}

test "real pack: every checked row has the bits of plain decode" {
    var s = try Setup.read();
    defer s.deinit();
    var info: vt.QsModelInfo = .{};
    var v: vt.Verdict = .{};
    const h = vt.vtable.open.?(&s.open(), &info, &v) orelse {
        std.debug.print("[real pack] open failed: {s}\n", .{v.whySlice()});
        return error.OpenFailed;
    };
    defer vt.vtable.close.?(h);
    const kind = vt.activeDrafterKind(h);
    try std.testing.expectEqual(s.drafter, kind != null);
    var m: Model = .{ .h = h, .chunk = @max(info.prefill_chunk_size, 1) };

    const a = s.arena.allocator();
    var wrong: usize = 0;
    var accepted: usize = 0;
    for (s.prompts, 0..) |prompt, pi| {
        const p: Plain = .{
            .toks = try a.alloc(u32, s.n_tokens + 1),
            .rows = try a.alloc(u64, s.n_tokens),
            .leads = try a.alloc(f32, s.n_tokens),
        };
        {
            p.toks[0] = try m.begin(prompt, false);
            defer m.finish();
            for (p.rows, p.leads, 0..) |*r, *lead, i| {
                const row = try m.step(p.toks[i]);
                const best: Best = .of(row);
                r.* = hashRow(row);
                lead.* = best.lead;
                p.toks[i + 1] = best.tok;
            }
        }
        var c: Counts = .{};
        const ahead = vt.mtpLazyStats(h);
        {
            const first = try m.begin(prompt, s.drafter);
            defer m.finish();
            try std.testing.expectEqual(p.toks[0], first);
            if (!s.drafter) {
                try plainSteps(&m, &p, &c);
            } else if (vt.usesDFlash2SelectorTree(h)) {
                try treeRounds(&m, prompt.len, &p, &c);
            } else try chainRounds(&m, prompt.len, &p, &c);
        }
        std.debug.print("[real pack] rows: {s}, prompt {d} of {d} tokens: {d} rounds ({d} branched), {d} plain steps, {d} of {d} drafts accepted; {d} rows compared, {d} of them by the best token only: {d} with other bits, {d} with another best token\n", .{
            if (kind) |k| @tagName(k) else "no drafter", pi, prompt.len, c.rounds, c.branched, c.plain_steps, c.accepted, c.drafted, c.rows, c.best_only, c.wrong_rows, c.wrong_best,
        });
        if (vt.usesDFlash2SelectorTree(h)) {
            std.debug.print("[real pack] rows: prompt {d}: {d} single-wait and {d} full-row rounds; full rows checked the state after {d} runs of single-wait rounds\n", .{ pi, c.single_wait, c.rounds - c.single_wait, c.runs_proven });
            if (c.single_wait == 0) std.debug.print("[real pack] rows: this pack or its options have no single-wait rounds\n", .{});
        }
        const ahead_now = vt.mtpLazyStats(h);
        if (ahead_now.built > ahead.built) std.debug.print("[real pack] rows: prompt {d}: {d} rounds drafted ahead, {d} of them used\n", .{ pi, ahead_now.built - ahead.built, ahead_now.kept - ahead.kept });
        try std.testing.expectEqual(@as(usize, s.n_tokens), c.rows);
        try std.testing.expect(c.single_wait == 0 or c.runs_proven > 0);
        accepted += c.accepted;
        wrong += c.wrong_rows + c.wrong_best;
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
    try std.testing.expectEqual(s.drafter, accepted > 0); // a real drafter hits; without hits the commits of drafts are not tested
}

const flow = qwen4.routes.forward_dataflow;
const clock = qwen4.routes.gpu_step;

/// Tokens at the start of a run that are not counted.
const UNCOUNTED = 8;

fn median(a: std.mem.Allocator, all: []const f64) !f64 {
    const x = try a.dupe(f64, all[UNCOUNTED..]);
    std.mem.sort(f64, x, {}, std.sort.asc(f64));
    return x[x.len / 2];
}

// Where the GPU time of a plain token goes. The answer is decoded as served, split into parts, and both once more. A
// split run waits behind each part, so its parts do not overlap: compare a part between two packs, not the parts with
// the served token.
test "decode phases: the parts of a plain token, and the same bits as served" {
    var s = try Setup.read();
    defer s.deinit();
    var info: vt.QsModelInfo = .{};
    var v: vt.Verdict = .{};
    const h = vt.vtable.open.?(&s.open(), &info, &v) orelse {
        std.debug.print("[decode phases] open failed: {s}\n", .{v.whySlice()});
        return error.OpenFailed;
    };
    defer vt.vtable.close.?(h);
    var m: Model = .{ .h = h, .chunk = @max(info.prefill_chunk_size, 1) };
    const a = s.arena.allocator();
    const n = s.n_tokens;
    const counted: f64 = @floatFromInt(n - UNCOUNTED);
    var wrong: usize = 0;
    defer flow.decode_phases = null;
    for (s.prompts, 0..) |prompt, pi| {
        const toks = try a.alloc(u32, n + 1);
        const rows = try a.alloc(u64, n);
        const gpu = try a.alloc(f64, n);
        const wall = try a.alloc(f64, n);
        for (0..4) |run| {
            const split = run % 2 == 1;
            var phases: flow.DecodePhases = .{};
            const first = try m.begin(prompt, false);
            defer m.finish();
            if (run == 0) toks[0] = first else try std.testing.expectEqual(toks[0], first);
            for (gpu, wall, 0..) |*g, *w, i| {
                if (i == UNCOUNTED) phases = .{};
                flow.decode_phases = if (split) &phases else null;
                const start = clock.monotonicNowNs();
                const row = try m.step(toks[i]);
                w.* = clock.elapsedMs(start, clock.monotonicNowNs());
                flow.decode_phases = null;
                g.* = vt.lastStepGpuMs(h);
                if (run == 0) {
                    rows[i] = hashRow(row);
                    toks[i + 1] = Best.of(row).tok;
                } else wrong += @intFromBool(hashRow(row) != rows[i]);
            }
            if (!split) {
                std.debug.print("[decode phases] prompt {d} of {d} tokens, run {d}, served: median of {d} tokens: GPU {d:.3} ms, wall {d:.3} ms\n", .{
                    pi, prompt.len, run, n - UNCOUNTED, try median(a, gpu), try median(a, wall),
                });
                continue;
            }
            var sum: f64 = 0;
            for (std.enums.values(flow.DecodePhases.Part)) |part| {
                const got = phases.parts.get(part);
                sum += got.gpu_ms / counted;
                std.debug.print("[decode phases] prompt {d}, run {d}, {s}: GPU {d:.3} ms, {d:.1} dispatches, {d:.1} commits for each token\n", .{
                    pi, run, @tagName(part), got.gpu_ms / counted, @as(f64, @floatFromInt(got.dispatches)) / counted, @as(f64, @floatFromInt(got.commits)) / counted,
                });
            }
            std.debug.print("[decode phases] prompt {d}, run {d}, split: the parts together {d:.3} ms, wall {d:.3} ms\n", .{ pi, run, sum, try median(a, wall) });
        }
        std.debug.print("[decode phases] prompt {d}: {d} rows compared, {d} with other bits so far\n", .{ pi, 3 * n, wrong });
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}
