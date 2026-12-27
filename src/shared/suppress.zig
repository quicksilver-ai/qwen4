// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX reserved-token & padding-row suppression mask derivation for `quicksilver-ai/qwen4`.
//!
//! Single owner for:
//! - Load-time derivation of the `[vocab_size]bool` suppression mask from `<model_dir>/tokenizer.json`,
//!   `chat_template.jinja` / `tokenizer_config.json`, and `config.json` (zero hardcoded token IDs,
//!   never logs or embeds private chat template text).
//! - Combining the model's suppression mask with a host's constrained-output mask (`model || host`,
//!   never replacing either side).
//! - Populating the GPU `[vocab_size]u8` mask and Q2 Pass-1 `out_v` sentinel-slot mask.

const std = @import("std");
const Allocator = std.mem.Allocator;
const pack_fs = @import("pack_fs.zig");

pub const FlaggedSpecial = struct {
    id: u32,
    content: []const u8,
};

pub const SuppressMaskError = Allocator.Error || error{
    TokenizerFileNotFound,
    TokenizerReadFailed,
    InvalidTokenizerJson,
    TokenizerConfigReadFailed,
    InvalidTokenizerConfigJson,
    ChatTemplateReadFailed,
    InvalidConfigJson,
};

/// Borrowed pair of model-level suppression mask and optional host constrained-output mask.
/// A token is suppressed iff EITHER mask suppresses it (`model || host`); neither replaces the other.
pub const SuppressMaskPair = struct {
    model: ?[]const bool = null,
    host: ?[]const bool = null,

    pub fn isAnyActive(self: SuppressMaskPair) bool {
        return self.model != null or self.host != null;
    }

    pub inline fn isSuppressed(self: SuppressMaskPair, token_id: u32) bool {
        const idx: usize = token_id;
        if (self.model) |m| {
            if (idx < m.len and m[idx]) return true;
        }
        if (self.host) |h| {
            if (idx < h.len and h[idx]) return true;
        }
        return false;
    }
};

pub const ModelSuppressMask = struct {
    mask: []bool,
    reserved_count: usize,
    flagged_count: usize,
    pad_rows: usize,
    defined_vocab: usize,
    vocab_size: usize,

    pub fn deinit(self: *ModelSuppressMask, allocator: Allocator) void {
        allocator.free(self.mask);
        self.mask = &.{};
    }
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
    if (defined_vocab > 0 and defined_vocab < mask.len) {
        @memset(mask[defined_vocab..], true);
    }
}

pub fn applyHostSuppressMask(logits: []f32, mask: []const bool) void {
    const n = @min(logits.len, mask.len);
    for (0..n) |i| {
        if (mask[i]) logits[i] = -std.math.inf(f32);
    }
}

/// Combines `model_mask` and `host_mask` into `dst` via logical OR (`dst[i] = model[i] || host[i]`).
/// Neither mask ever clears or replaces tokens suppressed by the other.
pub fn combineMasksBool(dst: []bool, model_mask: ?[]const bool, host_mask: ?[]const bool) void {
    for (dst, 0..) |*d, i| {
        const m_sup = if (model_mask) |m| (i < m.len and m[i]) else false;
        const h_sup = if (host_mask) |h| (i < h.len and h[i]) else false;
        d.* = m_sup or h_sup;
    }
}

/// Combines `model_mask` (bool) and optional `host_mask` (u8, non-zero = suppressed) into
/// a GPU-ready `u8` mask (`1` = suppressed, `0` = allowed) via logical OR.
pub fn combineMasksU8(dst: []u8, model_mask: ?[]const bool, host_mask: ?[]const u8) void {
    for (dst, 0..) |*d, i| {
        const m_sup = if (model_mask) |m| (i < m.len and m[i]) else false;
        const h_sup = if (host_mask) |h| (i < h.len and h[i] != 0) else false;
        d.* = if (m_sup or h_sup) 1 else 0;
    }
}

/// Populates the per-TG top-4 sentinel mask `[num_tgs * 4]u8` for Q2 Pass-1 `out_v` non-finite checks.
/// In `Q2G64GemvTop32Core` (`bn=128`) and `Q2G64NaxSmallMCore` (`bn=64`), any TG with fewer than 4
/// unmasked rows leaves the remaining `out_v[tg*4 + k]` slots at `-INFINITY` sentinel. Marking those
/// slots `1` prevents false `NonFiniteLogits` on masked padding/constrained TGs while still checking
/// every active slot for genuine NaN/Inf.
pub fn fillQ2OutVMask(dst: []u8, mask_u8: []const u8, vocab: u32, bn: u32) void {
    if (bn == 0) return;
    const num_tgs: usize = (@as(usize, vocab) + @as(usize, bn) - 1) / @as(usize, bn);
    const v_len: usize = @intCast(vocab);
    const bn_u: usize = @intCast(bn);
    for (0..num_tgs) |tg| {
        const lo = tg * bn_u;
        const hi = @min(lo + bn_u, v_len);
        var unmasked: usize = 0;
        var idx = lo;
        while (idx < hi and unmasked < 4) : (idx += 1) {
            if (idx >= mask_u8.len or mask_u8[idx] == 0) unmasked += 1;
        }
        const base = tg * 4;
        for (0..4) |k| {
            if (base + k < dst.len) {
                dst[base + k] = if (k < unmasked) 0 else 1;
            }
        }
    }
}

pub fn isSuppressedOutputToken(token_id: u32, vocab_size: u32, mask: ?[]const bool) bool {
    if (token_id >= vocab_size) return true;
    if (mask) |m| {
        if (token_id < m.len) return m[token_id];
    }
    return false;
}

fn parseOptionalU32Field(obj: std.json.ObjectMap, key: []const u8) u32 {
    const v = obj.get(key) orelse return 0;
    return switch (v) {
        .integer => |i| if (i >= 0) std.math.cast(u32, i) orelse 0 else 0,
        else => 0,
    };
}

fn parseOptionalU32ConfigField(root: std.json.ObjectMap, text_obj: ?std.json.ObjectMap, key: []const u8) u32 {
    if (text_obj) |to| {
        const v = parseOptionalU32Field(to, key);
        if (v != 0) return v;
    }
    return parseOptionalU32Field(root, key);
}

/// Derives the model's load-time `[vocab_size]bool` suppression mask from `<model_dir>/tokenizer.json`,
/// `chat_template.jinja` / `tokenizer_config.json`, and `config_json` (zero hardcoded token IDs).
///
/// Fail-closed rules:
/// - If `tokenizer.json` exists and is unreadable or malformed, returns an error.
/// - If `tokenizer_config.json` or `chat_template.jinja` exists and is unreadable/malformed, returns an error.
/// - If `tokenizer.json` is missing (`FileNotFound`): fails closed when `require_tokenizer == true`;
///   when `require_tokenizer == false` (synthetic config-only test dirs), still masks any media
///   placeholders / `unpadded_vocab_size` declared in `config_json` and returns `null` only if none exist.
pub fn buildSuppressMaskFromModelDir(
    allocator: Allocator,
    model_dir: []const u8,
    config_json: []const u8,
    base_eos: []const u32,
    vocab_size: usize,
    require_tokenizer: bool,
) SuppressMaskError!?ModelSuppressMask {
    if (model_dir.len == 0 or vocab_size == 0) return null;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var highest_id: ?u32 = null;
    var special_lookup = std.StringHashMapUnmanaged(u32).empty;
    var flagged: std.ArrayListUnmanaged(FlaggedSpecial) = .empty;
    var has_tokenizer = false;

    var pack_opt: ?pack_fs.ModelPack = pack_fs.ModelPack.open(arena, model_dir) catch |err| switch (err) {
        error.NotFound => null,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.TokenizerReadFailed,
    };
    defer if (pack_opt) |*p| p.deinit();
    const pack: ?*const pack_fs.ModelPack = if (pack_opt) |*p| p else null;

    const tok_raw_opt: ?[]u8 = if (pack) |p| p.readOptional(arena, "tokenizer.json", 64 * 1024 * 1024) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.TokenizerReadFailed,
    } else null;
    if (tok_raw_opt == null and require_tokenizer) return error.TokenizerFileNotFound;

    if (tok_raw_opt) |tok_raw| {
        has_tokenizer = true;
        const tok_parsed = std.json.parseFromSlice(std.json.Value, arena, tok_raw, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidTokenizerJson,
        };
        if (tok_parsed.value != .object) return error.InvalidTokenizerJson;
        const tok_root = tok_parsed.value.object;

        if (tok_root.get("model")) |mv| {
            if (mv == .object) {
                if (mv.object.get("vocab")) |vv| {
                    if (vv == .object) {
                        var vit = vv.object.iterator();
                        while (vit.next()) |e| {
                            if (e.value_ptr.* == .integer and e.value_ptr.integer >= 0) {
                                const id = std.math.cast(u32, e.value_ptr.integer) orelse continue;
                                if (highest_id == null or id > highest_id.?) highest_id = id;
                            }
                        }
                    }
                }
            }
        }
        if (tok_root.get("added_tokens")) |atv| {
            if (atv == .array) {
                for (atv.array.items) |item| {
                    if (item != .object) continue;
                    const id_v = item.object.get("id") orelse continue;
                    const content_v = item.object.get("content") orelse continue;
                    if (id_v != .integer or id_v.integer < 0 or content_v != .string) continue;
                    const id = std.math.cast(u32, id_v.integer) orelse continue;
                    if (highest_id == null or id > highest_id.?) highest_id = id;
                    try special_lookup.put(arena, content_v.string, id);
                    if (item.object.get("special")) |sv| {
                        if (sv == .bool and sv.bool) {
                            try flagged.append(arena, .{ .id = id, .content = content_v.string });
                        }
                    }
                }
            }
        }
    }

    var exempt_eos: std.ArrayListUnmanaged(u32) = .empty;
    try exempt_eos.appendSlice(arena, base_eos);
    for ([_][]const u8{ "<eos>", "<|im_end|>", "<|endoftext|>", "[SEP]" }) |cand| {
        if (special_lookup.get(cand)) |id| {
            if (std.mem.indexOfScalar(u32, exempt_eos.items, id) == null) {
                try exempt_eos.append(arena, id);
            }
            break;
        }
    }

    const template_opt: ?[]u8 = if (pack) |p| p.readOptional(arena, "chat_template.jinja", 4 * 1024 * 1024) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.ChatTemplateReadFailed,
    } else null;
    var template_source: []const u8 = template_opt orelse "";

    const tc_raw_opt: ?[]u8 = if (pack) |p| p.readOptional(arena, "tokenizer_config.json", 4 * 1024 * 1024) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.TokenizerConfigReadFailed,
    } else null;
    if (tc_raw_opt) |tc_raw| {
        const tc_parsed = std.json.parseFromSlice(std.json.Value, arena, tc_raw, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidTokenizerConfigJson,
        };
        if (tc_parsed.value != .object) return error.InvalidTokenizerConfigJson;
        if (template_source.len == 0) {
            if (tc_parsed.value.object.get("chat_template")) |ctv| {
                if (ctv == .string) template_source = ctv.string;
            }
        }
        if (tc_parsed.value.object.get("eos_token")) |etv| {
            const eos_str: ?[]const u8 = switch (etv) {
                .string => |s| s,
                .object => |obj| if (obj.get("content")) |cv| (if (cv == .string) cv.string else null) else null,
                else => null,
            };
            if (eos_str) |es| {
                if (special_lookup.get(es)) |eid| {
                    if (std.mem.indexOfScalar(u32, exempt_eos.items, eid) == null) {
                        try exempt_eos.append(arena, eid);
                    }
                }
            }
        }
    }

    var placeholders = [_]u32{ 0, 0, 0 };
    var unpadded_vocab_size: usize = 0;
    if (config_json.len > 0) {
        const cfg_parsed = std.json.parseFromSlice(std.json.Value, arena, config_json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidConfigJson,
        };
        if (cfg_parsed.value != .object) return error.InvalidConfigJson;
        const co = cfg_parsed.value.object;
        const text_obj: ?std.json.ObjectMap = if (co.get("text_config")) |tc|
            (if (tc == .object) tc.object else null)
        else
            null;
        placeholders = .{
            parseOptionalU32ConfigField(co, text_obj, "image_token_id"),
            parseOptionalU32ConfigField(co, text_obj, "video_token_id"),
            parseOptionalU32ConfigField(co, text_obj, "audio_token_id"),
        };
        unpadded_vocab_size = parseOptionalU32ConfigField(co, text_obj, "unpadded_vocab_size");
    }

    const ids = try reservedOutputIds(arena, flagged.items, template_source, exempt_eos.items, &placeholders);
    const defined_vocab: usize = if (unpadded_vocab_size > 0 and unpadded_vocab_size < vocab_size)
        unpadded_vocab_size
    else if (highest_id) |h|
        @as(usize, h) + 1
    else
        0;
    const pad_rows: usize = if (defined_vocab > 0 and defined_vocab < vocab_size) vocab_size - defined_vocab else 0;
    if (ids.len == 0 and pad_rows == 0) {
        if (has_tokenizer) {
            std.debug.print(
                "[qwen4/suppress] 0 of {d} flagged specials masked from sampling; 0 padding rows of {d}\n",
                .{ flagged.items.len, vocab_size },
            );
        } else {
            std.log.warn(
                "qwen4[suppress]: tokenizer.json not found in model_dir and config declares no media placeholders or unpadded_vocab_size; suppression mask disabled",
                .{},
            );
        }
        return null;
    }

    const mask = try allocator.alloc(bool, vocab_size);
    fillSuppressMask(mask, ids, defined_vocab);
    std.debug.print(
        "[qwen4/suppress] {d} of {d} flagged specials masked from sampling (template + eos exempt); {d} padding rows past id {d} of {d}\n",
        .{ ids.len, flagged.items.len, pad_rows, defined_vocab, vocab_size },
    );
    return .{
        .mask = mask,
        .reserved_count = ids.len,
        .flagged_count = flagged.items.len,
        .pad_rows = pad_rows,
        .defined_vocab = defined_vocab,
        .vocab_size = vocab_size,
    };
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

    // defined_vocab == 0 must NOT mask all rows.
    var mask_no_pad: [20]bool = undefined;
    fillSuppressMask(&mask_no_pad, ids, 0);
    try testing.expect(!mask_no_pad[0]);
    try testing.expect(!mask_no_pad[19]);
    try testing.expect(mask_no_pad[12]);

    var logits: [20]f32 = @splat(0.0);
    logits[12] = 99.0;
    logits[19] = 100.0;
    logits[5] = 10.0;
    applyHostSuppressMask(&logits, &mask);
    try testing.expect(std.math.isNegativeInf(logits[12]));
    try testing.expect(std.math.isNegativeInf(logits[19]));
    try testing.expectEqual(@as(f32, 10.0), logits[5]);
}

test "suppress: buildSuppressMaskFromModelDir, fail-closed on malformed tokenizer, and host mask union" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Small invented vocabulary (24 rows; defined ids 0..19 -> padding rows 20..23).
    const tok_json =
        \\{
        \\  "model": { "vocab": { "alpha": 0, "beta": 1, "gamma": 2 } },
        \\  "added_tokens": [
        \\    { "id": 10, "content": "<|stop|>", "special": true },
        \\    { "id": 11, "content": "<|turn|>", "special": true },
        \\    { "id": 12, "content": "<|unused_fim|>", "special": true },
        \\    { "id": 13, "content": "<|constrain|>", "special": true },
        \\    { "id": 14, "content": "<|img_tok|>", "special": true },
        \\    { "id": 15, "content": "<|vid_tok|>", "special": true },
        \\    { "id": 16, "content": "<|aud_tok|>", "special": true },
        \\    { "id": 17, "content": "<|draft_mask|>", "special": true },
        \\    { "id": 18, "content": "<|extra_eos|>", "special": true },
        \\    { "id": 19, "content": "regular_added", "special": false }
        \\  ]
        \\}
    ;
    const tpl_text = "<|turn|>msg<|img_tok|><|stop|>";
    const tc_json = "{\"eos_token\":\"<|extra_eos|>\"}";
    const cfg_json =
        \\{"model_type":"qwen4_moe","image_token_id":14,"video_token_id":15,"audio_token_id":16,
        \\"text_config":{"vocab_size":24,"eos_token_id":10}}
    ;

    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tok_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = tpl_text });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = tc_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const dir_path = path_buf[0..dir_len];

    const base_eos = [_]u32{10};
    var built = (try buildSuppressMaskFromModelDir(testing.allocator, dir_path, cfg_json, &base_eos, 24, true)).?;
    defer built.deinit(testing.allocator);

    try testing.expectEqual(@as(usize, 20), built.defined_vocab);
    try testing.expectEqual(@as(usize, 4), built.pad_rows);
    try testing.expectEqual(@as(usize, 5), built.reserved_count); // 12, 14, 15, 16, 17
    try testing.expect(!built.mask[0]);
    try testing.expect(!built.mask[10]); // EOS exempt
    try testing.expect(!built.mask[11]); // template-emitted exempt
    try testing.expect(built.mask[12]); // unused special suppressed
    try testing.expect(!built.mask[13]); // <|constrain|> exempt
    try testing.expect(built.mask[14]); // image placeholder suppressed even if in template
    try testing.expect(built.mask[15]); // video placeholder suppressed
    try testing.expect(built.mask[16]); // audio placeholder suppressed
    try testing.expect(built.mask[17]); // drafter mask token suppressed
    try testing.expect(!built.mask[18]); // tokenizer_config eos_token exempt
    try testing.expect(!built.mask[19]); // non-special added token allowed
    for (20..24) |pad_i| try testing.expect(built.mask[pad_i]); // padding rows suppressed

    // Host constrained-output mask MUST combine via OR (never replace model mask or be replaced by it).
    var host_mask: [24]bool = @splat(false);
    host_mask[0] = true; // host forbids token 0
    host_mask[1] = true; // host forbids token 1
    var combined_bool: [24]bool = undefined;
    combineMasksBool(&combined_bool, built.mask, &host_mask);
    try testing.expect(combined_bool[0]); // from host
    try testing.expect(combined_bool[1]); // from host
    try testing.expect(!combined_bool[2]); // allowed by both
    try testing.expect(combined_bool[12]); // from model (preserved!)
    try testing.expect(combined_bool[23]); // padding from model (preserved!)

    var host_u8: [24]u8 = @splat(0);
    host_u8[1] = 1;
    var combined_u8: [24]u8 = undefined;
    combineMasksU8(&combined_u8, built.mask, &host_u8);
    try testing.expectEqual(@as(u8, 0), combined_u8[0]);
    try testing.expectEqual(@as(u8, 1), combined_u8[1]);
    try testing.expectEqual(@as(u8, 0), combined_u8[2]);
    try testing.expectEqual(@as(u8, 1), combined_u8[12]);
    try testing.expectEqual(@as(u8, 1), combined_u8[23]);

    // Q2 Pass-1 out_v sentinel mask (bn=8 -> 3 TGs: TG0=[0..7], TG1=[8..15], TG2=[16..23]).
    // In TG2: ids 16,17,20,21,22,23 suppressed -> only 2 unmasked (18, 19) -> slots 2,3 must be masked!
    var ov_mask: [3 * 4]u8 = undefined;
    fillQ2OutVMask(&ov_mask, &combined_u8, 24, 8);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, ov_mask[0..4]); // TG0: 7 unmasked >= 4
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, ov_mask[4..8]); // TG1: 5 unmasked >= 4
    try testing.expectEqualSlices(u8, &.{ 0, 0, 1, 1 }, ov_mask[8..12]); // TG2: 2 unmasked -> slots 2,3 sentinel

    // Fail-closed on malformed tokenizer.json
    var bad_tmp = testing.tmpDir(.{});
    defer bad_tmp.cleanup();
    try bad_tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{not valid json" });
    const bad_len = try bad_tmp.dir.realPathFile(io, ".", &path_buf);
    try testing.expectError(
        error.InvalidTokenizerJson,
        buildSuppressMaskFromModelDir(testing.allocator, path_buf[0..bad_len], cfg_json, &base_eos, 24, false),
    );
}
