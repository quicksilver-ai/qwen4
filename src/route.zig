// SPDX-License-Identifier: Apache-2.0
//! Execution route selection and fail-closed `Open.options_json` validation for `qwen4`.
//!
//! Supported routes:
//! - `auto`  (default when `options_json` is empty or omits `"route"`): selects `hint8`
//!           for HINT8-RF / HINT4L packs and `oq4e` for MLX affine / BF16 non-INT8 packs.
//! - `hint8`: pins the Hadamard-rotated INT8 NAX + HINT4L MoE route; refuses non-HINT8 packs.
//! - `oq4e` : pins the BF16 non-INT8 affine (`q4_g64`/`q8_g64`/BF16) route; refuses HINT8 packs.
//!
//! Strict fail-closed policy:
//! - Any unknown key in `Open.options_json` is refused with `error.UnknownOptionKey`.
//! - Non-object JSON, malformed JSON, non-string `"route"`, or unknown route values are refused.
//! - Cross-route mismatches (`hint8` pin on `oq4e` pack or `oq4e` pin on `hint8` pack) are refused.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const RequestedRoute = enum {
    auto,
    hint8,
    oq4e,

    pub fn parse(s: []const u8) ?RequestedRoute {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "hint8")) return .hint8;
        if (std.mem.eql(u8, s, "oq4e")) return .oq4e;
        return null;
    }

    pub fn name(self: RequestedRoute) []const u8 {
        return switch (self) {
            .auto => "auto",
            .hint8 => "hint8",
            .oq4e => "oq4e",
        };
    }
};

pub const ActiveRoute = enum {
    hint8,
    oq4e,

    pub fn name(self: ActiveRoute) []const u8 {
        return switch (self) {
            .hint8 => "hint8",
            .oq4e => "oq4e",
        };
    }
};

pub const PackFormat = enum {
    hint8,
    oq4e,
    unknown,
};

pub const EngineOptions = struct {
    route: RequestedRoute = .auto,
};

pub const ParseError = error{
    InvalidOptionsJson,
    UnknownOptionKey,
    InvalidRouteValue,
    OutOfMemory,
};

pub const ResolveError = error{
    RoutePackMismatch,
    UnsupportedPackFormat,
};

/// Parses `Open.options_json` strictly (fail-closed on malformed JSON, non-object JSON,
/// unknown keys, or invalid `"route"` values).
pub fn parseOptionsJson(allocator: Allocator, raw: []const u8) ParseError!EngineOptions {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return .{};

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidOptionsJson,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidOptionsJson;
    const obj = parsed.value.object;

    var opts: EngineOptions = .{};
    var it = obj.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        const v = entry.value_ptr.*;
        if (std.mem.eql(u8, k, "route")) {
            if (v != .string) return error.InvalidRouteValue;
            opts.route = RequestedRoute.parse(v.string) orelse return error.InvalidRouteValue;
        } else {
            return error.UnknownOptionKey;
        }
    }
    return opts;
}

/// Resolves the active execution route given the requested route and detected pack format.
/// Never silently falls back when an explicit route pin disagrees with the pack.
pub fn resolveRoute(requested: RequestedRoute, pack: PackFormat) ResolveError!ActiveRoute {
    return switch (pack) {
        .hint8 => switch (requested) {
            .auto, .hint8 => .hint8,
            .oq4e => error.RoutePackMismatch,
        },
        .oq4e => switch (requested) {
            .auto, .oq4e => .oq4e,
            .hint8 => error.RoutePackMismatch,
        },
        .unknown => error.UnsupportedPackFormat,
    };
}

/// Formats a human-readable diagnostic explaining why `resolveRoute` failed.
pub fn mismatchReason(requested: RequestedRoute, pack: PackFormat) []const u8 {
    return switch (pack) {
        .hint8 => switch (requested) {
            .oq4e => "qwen4: route=oq4e refused HINT8/HINT4L pack (use route=hint8 or route=auto)",
            else => "qwen4: unexpected route resolution error",
        },
        .oq4e => switch (requested) {
            .hint8 => "qwen4: route=hint8 refused non-HINT8 affine/BF16 pack (use route=oq4e or route=auto)",
            else => "qwen4: unexpected route resolution error",
        },
        .unknown => "qwen4: pack has neither HINT8/HINT4L nor supported affine/BF16 Qwen4 markers",
    };
}

test "route: parseOptionsJson accepts empty, empty object, auto, hint8, oq4e" {
    const testing = std.testing;
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "")).route);
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "   \n\t ")).route);
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "{}")).route);
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "{\"route\":\"auto\"}")).route);
    try testing.expectEqual(RequestedRoute.hint8, (try parseOptionsJson(testing.allocator, "{\"route\":\"hint8\"}")).route);
    try testing.expectEqual(RequestedRoute.oq4e, (try parseOptionsJson(testing.allocator, "{\"route\":\"oq4e\"}")).route);
}

test "route: parseOptionsJson fails closed on unknown keys, bad types, bad values, malformed JSON" {
    const testing = std.testing;
    try testing.expectError(error.UnknownOptionKey, parseOptionsJson(testing.allocator, "{\"unknown\":true}"));
    try testing.expectError(error.UnknownOptionKey, parseOptionsJson(testing.allocator, "{\"route\":\"hint8\",\"extra\":1}"));
    try testing.expectError(error.InvalidRouteValue, parseOptionsJson(testing.allocator, "{\"route\":\"bf16\"}"));
    try testing.expectError(error.InvalidRouteValue, parseOptionsJson(testing.allocator, "{\"route\":123}"));
    try testing.expectError(error.InvalidOptionsJson, parseOptionsJson(testing.allocator, "[]"));
    try testing.expectError(error.InvalidOptionsJson, parseOptionsJson(testing.allocator, "{broken"));
}

test "route: resolveRoute enforces auto selection and fail-closed cross-route mismatch refusal" {
    const testing = std.testing;
    try testing.expectEqual(ActiveRoute.hint8, try resolveRoute(.auto, .hint8));
    try testing.expectEqual(ActiveRoute.hint8, try resolveRoute(.hint8, .hint8));
    try testing.expectEqual(ActiveRoute.oq4e, try resolveRoute(.auto, .oq4e));
    try testing.expectEqual(ActiveRoute.oq4e, try resolveRoute(.oq4e, .oq4e));

    try testing.expectError(error.RoutePackMismatch, resolveRoute(.hint8, .oq4e));
    try testing.expectError(error.RoutePackMismatch, resolveRoute(.oq4e, .hint8));
    try testing.expectError(error.UnsupportedPackFormat, resolveRoute(.auto, .unknown));
    try testing.expectError(error.UnsupportedPackFormat, resolveRoute(.hint8, .unknown));
    try testing.expectError(error.UnsupportedPackFormat, resolveRoute(.oq4e, .unknown));
}
