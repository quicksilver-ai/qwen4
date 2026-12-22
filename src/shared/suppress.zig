// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX reserved-token & padding-row suppression mask derivation for `quicksilver-ai/qwen4`.
//!
//! Exact mirror of `mlx-serve` `sdk/tokenizer/tokenizer.zig:reservedOutputIds`:
//! masks `special: true` added tokens minus EOS/stop ids, minus template-emitted markers,
//! minus output-only specials (`<|constrain|>`), plus media placeholders, plus padding rows
//! `[defined_vocab .. vocab_size)`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const FlaggedSpecial = struct {
    id: u32,
    content: []const u8,
};

fn isOutputOnlySpecial(content: []const u8) bool {
    return std.mem.eql(u8, content, "<|constrain|>");
}

pub fn reservedOutputIds(
    allocator: Allocator,
    flagged: []const FlaggedSpecial,
    template_source: []const u8,
    eos_ids: []const u32,
    media_placeholders: []const u32,
) Allocator.Error![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);

    for (flagged) |f| {
        if (std.mem.indexOfScalar(u32, eos_ids, f.id) != null) continue;
        if (isOutputOnlySpecial(f.content)) continue;
        if (f.content.len > 0 and template_source.len > 0 and
            std.mem.indexOf(u8, template_source, f.content) != null) continue;
        if (std.mem.indexOfScalar(u32, out.items, f.id) == null) {
            try out.append(allocator, f.id);
        }
    }
    for (media_placeholders) |ph| {
        if (ph == 0) continue;
        if (std.mem.indexOfScalar(u32, eos_ids, ph) != null) continue;
        if (std.mem.indexOfScalar(u32, out.items, ph) == null) {
            try out.append(allocator, ph);
        }
    }
    return out.toOwnedSlice(allocator);
}

pub fn fillSuppressMask(mask: []bool, reserved_ids: []const u32, defined_vocab: usize) void {
    @memset(mask, false);
    for (reserved_ids) |id| {
        if (id < mask.len) mask[id] = true;
    }
    if (defined_vocab < mask.len) {
        @memset(mask[defined_vocab..], true);
    }
}

pub fn applyHostSuppressMask(logits: []f32, mask: []const bool) void {
    const n = @min(logits.len, mask.len);
    for (0..n) |i| {
        if (mask[i]) logits[i] = -std.math.inf(f32);
    }
}

test "suppress: exact reservedOutputIds, padding rows, and host logit masking" {
    const testing = std.testing;
    const flagged = [_]FlaggedSpecial{
        .{ .id = 10, .content = "<|im_end|>" },
        .{ .id = 11, .content = "<|im_start|>" },
        .{ .id = 12, .content = "<|fim_hole|>" },
        .{ .id = 13, .content = "<|constrain|>" },
        .{ .id = 14, .content = "<|image_pad|>" },
    };
    const tpl = "<|im_start|>user\n<|image_pad|><|im_end|>";
    const eos = [_]u32{10};
    const placeholders = [_]u32{ 14, 0, 0 };
    const ids = try reservedOutputIds(testing.allocator, &flagged, tpl, &eos, &placeholders);
    defer testing.allocator.free(ids);

    try testing.expectEqual(@as(usize, 2), ids.len);
    try testing.expect(std.mem.indexOfScalar(u32, ids, 12) != null);
    try testing.expect(std.mem.indexOfScalar(u32, ids, 14) != null);

    var mask: [20]bool = undefined;
    fillSuppressMask(&mask, ids, 17);
    try testing.expect(!mask[10]);
    try testing.expect(!mask[11]);
    try testing.expect(mask[12]);
    try testing.expect(!mask[13]);
    try testing.expect(mask[14]);
    try testing.expect(!mask[16]);
    try testing.expect(mask[17]);
    try testing.expect(mask[19]);

    var logits: [20]f32 = @splat(0.0);
    logits[12] = 99.0;
    logits[19] = 100.0;
    logits[5] = 10.0;
    applyHostSuppressMask(&logits, &mask);
    try testing.expect(std.math.isNegativeInf(logits[12]));
    try testing.expect(std.math.isNegativeInf(logits[19]));
    try testing.expectEqual(@as(f32, 10.0), logits[5]);
}
