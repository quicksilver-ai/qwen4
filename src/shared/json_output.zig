// SPDX-License-Identifier: Apache-2.0
//! JSON output (`Request.grammar`): what the engine asks of the code that knows JSON. The engine picks the tokens, and a
//! `Constraint` says which ones it may pick.

const std = @import("std");
const engine_abi = @import("quickengine_abi").engine_abi;

pub const Error = error{
    /// No token of the vocabulary can come next. The request must end: without the mask the text would not be JSON.
    NoTokenFits,
    /// `advance` got a token that the mask forbids.
    TokenNotAllowed,
    /// The step left no row of logits to apply the mask to.
    NoLogits,
};

/// The JSON state of one request. Only the thread that picks tokens uses it.
pub const Constraint = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        suppress: *const fn (*anyopaque, out: []bool) Error!void,
        advance: *const fn (*anyopaque, token: u32) Error!void,
        inJson: *const fn (*anyopaque) bool,
        deinit: *const fn (*anyopaque) void,
    };

    /// The mask for the next token: true is forbidden. Before the JSON starts, only the tokens that end the text are.
    pub fn suppress(self: Constraint, out: []bool) Error!void {
        return self.vtable.suppress(self.ctx, out);
    }

    /// For each token of the answer, in order, also those before the JSON. Not for one that ends the text.
    pub fn advance(self: Constraint, token: u32) Error!void {
        return self.vtable.advance(self.ctx, token);
    }

    /// False while the model still thinks, until `Grammar.after` has come.
    pub fn inJson(self: Constraint) bool {
        return self.vtable.inJson(self.ctx);
    }

    pub fn deinit(self: Constraint) void {
        self.vtable.deinit(self.ctx);
    }
};

/// For tests: JSON whose only text is `tokens`, and after it a token that ends the text. The tokens of each request start
/// at the first.
pub const FixedText = struct {
    allocator: std.mem.Allocator,
    tokens: []const u32,
    /// After the last token nothing fits, not even an end.
    no_end: bool = false,
    /// The constraints that exist now.
    alive: std.atomic.Value(u32) = .init(0),

    const State = struct {
        text: *FixedText,
        after: u32,
        end_tokens: []const i32,
        /// How many of `tokens` have come. Null: the JSON has not started.
        at: ?usize,
    };

    pub fn source(self: *FixedText) Source {
        return .{ .ctx = self, .make = make };
    }

    fn make(ctx: *anyopaque, grammar: *const engine_abi.Grammar, end_tokens: []const i32, why: *engine_abi.Verdict) ?Constraint {
        const self: *FixedText = @ptrCast(@alignCast(ctx));
        if (grammar.kind == .json_schema and grammar.text.len == 0) {
            why.* = engine_abi.Verdict.refuse(.unsupported, "schema is empty");
            return null;
        }
        const state = self.allocator.create(State) catch {
            why.* = engine_abi.Verdict.refuse(.failed, "out of memory");
            return null;
        };
        state.* = .{ .text = self, .after = grammar.after, .end_tokens = end_tokens, .at = if (grammar.after == engine_abi.no_token) 0 else null };
        _ = self.alive.fetchAdd(1, .monotonic);
        return .{ .ctx = state, .vtable = &.{ .suppress = suppress, .advance = advance, .inJson = inJson, .deinit = deinit } };
    }

    fn suppress(ctx: *anyopaque, out: []bool) Error!void {
        const s: *State = @ptrCast(@alignCast(ctx));
        const at = s.at orelse {
            @memset(out, false);
            setEnds(s.end_tokens, out, true);
            return;
        };
        @memset(out, true);
        if (at < s.text.tokens.len) {
            out[s.text.tokens[at]] = false;
        } else if (s.text.no_end or s.end_tokens.len == 0) {
            return error.NoTokenFits;
        } else setEnds(s.end_tokens, out, false);
    }

    fn setEnds(end_tokens: []const i32, out: []bool, forbidden: bool) void {
        for (end_tokens) |t| {
            const at: usize = @intCast(t);
            if (at < out.len) out[at] = forbidden;
        }
    }

    fn advance(ctx: *anyopaque, token: u32) Error!void {
        const s: *State = @ptrCast(@alignCast(ctx));
        const at = s.at orelse {
            if (token == s.after) s.at = 0;
            return;
        };
        if (at >= s.text.tokens.len or s.text.tokens[at] != token) return error.TokenNotAllowed;
        s.at = at + 1;
    }

    fn inJson(ctx: *anyopaque) bool {
        const s: *State = @ptrCast(@alignCast(ctx));
        return s.at != null;
    }

    fn deinit(ctx: *anyopaque) void {
        const s: *State = @ptrCast(@alignCast(ctx));
        _ = s.text.alive.fetchSub(1, .monotonic);
        s.text.allocator.destroy(s);
    }
};

/// Makes the constraints of one opened model. `make` runs on the thread that submits, and two can run at once. It may keep
/// `end_tokens`: they live longer than the constraint. Some can be outside of the vocabulary, as the model's own end token
/// with a small test model. It may not keep `grammar`.
pub const Source = struct {
    ctx: *anyopaque,
    make: *const fn (ctx: *anyopaque, grammar: *const engine_abi.Grammar, end_tokens: []const i32, why: *engine_abi.Verdict) ?Constraint,
};
