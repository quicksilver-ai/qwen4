// SPDX-License-Identifier: Apache-2.0
//! JSON output (`Request.grammar`). quickgrammar knows JSON and says which tokens can come next; the engine picks one.

const std = @import("std");
const engine_abi = @import("quickengine_abi").engine_abi;
const quickgrammar = @import("quickgrammar");
const config_refusal = @import("config_refusal.zig");
const suppress = @import("suppress.zig");

const Allocator = std.mem.Allocator;
const Verdict = engine_abi.Verdict;
const io = std.Io.Threaded.global_single_threaded.io();

pub const Error = quickgrammar.Constraint.Error || error{
    /// The step left no row of logits to apply the mask to.
    NoLogits,
};

/// The JSON state of one request. Only the thread that picks tokens uses it.
pub const Answer = struct {
    schema: quickgrammar.Schema,
    /// Borrows `schema`, so an `Answer` stays where it was made.
    constraint: quickgrammar.Constraint,

    pub fn destroy(self: *Answer, allocator: Allocator) void {
        self.constraint.deinit();
        self.schema.deinit();
        allocator.destroy(self);
    }
};

/// What the requests with JSON output of one opened model share.
pub const Rules = struct {
    /// Borrowed.
    model_dir: []const u8,
    mu: std.Io.Mutex = .init,
    /// The text of every token. The first request with JSON output makes it, because most servers never get one.
    table: ?*quickgrammar.TokenTable = null,
    /// Why this model can have no table. Kept, so that the tokenizer files are not read again for each request.
    no_table: ?Verdict = null,
    /// The mask of the token that is picked now, as long as the table. One is enough: the worker picks one token after the
    /// other.
    mask: []bool = &.{},

    pub fn deinit(self: *Rules, allocator: Allocator) void {
        if (self.table) |t| t.destroy(allocator);
        allocator.free(self.mask);
    }

    /// The JSON state of a new request, or null and the reason in `why`. Two threads can call it at once. `rows` is the
    /// number of logits of the model. A token of `end_tokens` can be outside of them.
    pub fn start(self: *Rules, allocator: Allocator, rows: usize, grammar: *const engine_abi.Grammar, end_tokens: []const i32, why: *Verdict) ?*Answer {
        return self.startOrError(allocator, rows, grammar, end_tokens, why) catch |err| {
            switch (err) {
                error.OutOfMemory => why.* = Verdict.refuse(.failed, "out of memory"),
                error.Refused => {},
            }
            return null;
        };
    }

    /// With `Refused`, `why` has the reason.
    fn startOrError(self: *Rules, allocator: Allocator, rows: usize, grammar: *const engine_abi.Grammar, end_tokens: []const i32, why: *Verdict) error{ OutOfMemory, Refused }!*Answer {
        const answer = try allocator.create(Answer);
        errdefer allocator.destroy(answer);
        var detail: quickgrammar.Detail = .{};
        answer.schema = quickgrammar.Schema.parse(allocator, if (grammar.kind == .json_object) null else grammar.text.slice(), &detail) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.SchemaRefused => {
                why.* = Verdict.named(.unsupported, detail.text());
                return error.Refused;
            },
        };
        errdefer answer.schema.deinit();
        const table = try self.tableOrError(allocator, rows, why);
        const after: ?u32 = if (grammar.after == engine_abi.no_token) null else grammar.after;
        // No end token is negative (`endTokenList`).
        answer.constraint = try .init(allocator, &table.tokens, &answer.schema, after, @ptrCast(end_tokens));
        return answer;
    }

    fn tableOrError(self: *Rules, allocator: Allocator, rows: usize, why: *Verdict) error{ OutOfMemory, Refused }!*quickgrammar.TokenTable {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.table) |t| return t;
        if (self.no_table) |v| {
            why.* = v;
            return error.Refused;
        }

        var refusal: config_refusal.Text = .{};
        return self.readTable(allocator, rows, &refusal) catch |err| {
            why.* = switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ConfigRefused => Verdict.named(.unsupported, refusal.slice()),
                error.TokenizerFileNotFound => Verdict.refuse(.unsupported, "JSON output needs tokenizer.json or tiktoken.model in the model folder"),
                error.UnsupportedTokenizer, error.MalformedRanks => Verdict.refuse(.unsupported, "JSON output is not supported with the tokenizer of this model"),
                else => Verdict.refuse(.failed, "JSON output: the tokenizer files of the model cannot be read"),
            };
            // A read can succeed the next time.
            if (why.code == .unsupported) self.no_table = why.*;
            return error.Refused;
        };
    }

    fn readTable(self: *Rules, allocator: Allocator, rows: usize, refusal: *config_refusal.Text) !*quickgrammar.TokenTable {
        const texts = try suppress.tokenTexts(allocator, self.model_dir, rows, refusal);
        defer texts.deinit(allocator);
        return self.useTexts(allocator, texts.by_id, rows);
    }

    /// Makes the table from the text of each token. Once. `start` calls it with the lock; a test calls it before the first
    /// request.
    pub fn useTexts(self: *Rules, allocator: Allocator, texts: []const ?[]const u8, rows: usize) quickgrammar.TableError!*quickgrammar.TokenTable {
        std.debug.assert(self.table == null);
        const mask = try allocator.alloc(bool, rows);
        errdefer allocator.free(mask);
        const table = try quickgrammar.TokenTable.create(allocator, texts, rows);
        self.mask = mask;
        self.table = table;
        return table;
    }
};

test "json_output (#503): a model without a usable tokenizer is refused once, and a failed read is tried again" {
    const testing = std.testing;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var rules: Rules = .{ .model_dir = path_buf[0..try tmp.dir.realPathFile(io, ".", &path_buf)] };
    defer rules.deinit(testing.allocator);
    const grammar: engine_abi.Grammar = .{ .kind = .json_object, .text = .{} };
    var why: Verdict = .{};

    try tmp.dir.createDirPath(io, "tokenizer.json"); // a folder, so the read fails
    try testing.expectEqual(null, rules.start(testing.allocator, 130, &grammar, &.{}, &why));
    try testing.expectEqual(Verdict.Code.failed, why.code);

    try tmp.dir.deleteDir(io, "tokenizer.json");
    try testing.expectEqual(null, rules.start(testing.allocator, 130, &grammar, &.{}, &why));
    try testing.expectEqual(Verdict.Code.unsupported, why.code);
    try testing.expect(std.mem.indexOf(u8, why.whySlice(), "needs tokenizer.json") != null);

    // This file would be refused with other words, so nobody has read it.
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    why = .{};
    try testing.expectEqual(null, rules.start(testing.allocator, 130, &grammar, &.{}, &why));
    try testing.expect(std.mem.indexOf(u8, why.whySlice(), "needs tokenizer.json") != null);
}
