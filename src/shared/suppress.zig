// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX reserved-token & padding-row suppression mask derivation for `quicksilver-ai/qwen4`.
//!
//! Single owner for:
//! - Load-time derivation of the `[vocab_size]bool` suppression mask from the tokenizer files that qsrv
//!   reads (`tokenizer.json`, else `tiktoken.model` with `tokenizer_config.json`), the chat template, and
//!   `config.json` (zero hardcoded token IDs, never logs template text).
//! - Combining the model's suppression mask with a host's constrained-output mask (`model || host`,
//!   never replacing either side).
//! - Populating the GPU `[vocab_size]u8` mask and Q2 Pass-1 `out_v` sentinel-slot mask.

const std = @import("std");
const Allocator = std.mem.Allocator;
const config_refusal = @import("config_refusal.zig");
const pack_fs = @import("pack_fs.zig");
const tiktoken = @import("quickformats").tiktoken;
const tokenizer_json = @import("quickformats").tokenizer_json;

pub const FlaggedSpecial = struct {
    id: u32,
    content: []const u8,
};

pub const SuppressMaskError = config_refusal.Error || error{
    TokenizerFileNotFound,
    TokenizerReadFailed,
    TokenizerConfigReadFailed,
    ChatTemplateReadFailed,
    /// Of `tiktoken.model`.
    MalformedRanks,
};

const Reader = config_refusal.Reader(*config_refusal.Text);

/// The template that qsrv uses when the model folder has no default one: the file in the top folder of this
/// package. If qsrv loads the library by its path, it has no package and refuses chat for such a model. The
/// tokens of this file are then allowed without need, which does no harm.
const PACKAGE_TEMPLATE = @embedFile("chat_template.jinja");

/// The text of every template that qsrv can take for this model folder, one after the other. The default one is
/// `chat_template.jinja`, else `chat_template` of `tokenizer_config.json`, else `PACKAGE_TEMPLATE`. The named ones
/// (such as `tool_use`, for requests with tools) are in `additional_chat_templates` and in the list form of
/// `chat_template`. Not known here: a template that the user names with `--chat-template`, and the one in the metadata
/// of a GGUF file.
fn templateTexts(arena: Allocator, pack: ?*const pack_fs.ModelPack, model_dir: []const u8, tokenizer_config: Reader) SuppressMaskError![]const u8 {
    var texts: std.ArrayListUnmanaged([]const u8) = .empty;
    var has_default = false;
    if (pack) |p| {
        if (try readTemplate(arena, p, "chat_template.jinja")) |text| {
            try texts.append(arena, text);
            has_default = true;
        }
        const dir = try std.fs.path.join(arena, &.{ model_dir, "additional_chat_templates" });
        var named = pack_fs.ModelPack.open(arena, dir) catch |err| switch (err) {
            error.NotFound => null,
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.ChatTemplateReadFailed,
        };
        defer if (named) |*n| n.deinit();
        if (named) |*n| {
            const names = n.listBySuffix(arena, ".jinja") catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.ChatTemplateReadFailed,
            };
            for (names) |name| try texts.append(arena, (try readTemplate(arena, n, name)) orelse return error.ChatTemplateReadFailed);
        }
    }
    const own = tokenizer_config.get("chat_template") orelse .null;
    switch (own) {
        .null => {},
        .string => |text| if (!has_default) {
            try texts.append(arena, text);
            has_default = true;
        },
        .array => |list| {
            const file_is_default = has_default;
            for (list.items, 0..) |item, i| {
                if (item != .object) return tokenizer_config.refuseEntry("chat_template", i, .{ .json = item }, "an object with a name and a template", .{});
                const name = item.object.get("name") orelse continue;
                const text = item.object.get("template") orelse continue;
                if (name != .string or text != .string) continue;
                if (std.mem.eql(u8, name.string, "default")) {
                    if (file_is_default) continue;
                    has_default = true;
                }
                try texts.append(arena, text.string);
            }
        },
        else => return tokenizer_config.refuseKey("chat_template", .{ .json = own }, "a text, or a list of objects with a name and a template", .{}),
    }
    if (!has_default) try texts.append(arena, PACKAGE_TEMPLATE);
    return std.mem.join(arena, "\n", texts.items);
}

fn readTemplate(arena: Allocator, pack: *const pack_fs.ModelPack, name: []const u8) SuppressMaskError!?[]const u8 {
    return pack.readOptional(arena, name, 4 * 1024 * 1024) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.ChatTemplateReadFailed,
    };
}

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

/// The tokens that a tokenizer adds to its base vocabulary, and the highest id of both together.
const Vocabulary = struct {
    arena: Allocator,
    highest_id: ?u32 = null,
    /// Every added token, also the ones that are not special.
    ids: std.StringHashMapUnmanaged(u32) = .empty,
    flagged: std.ArrayListUnmanaged(FlaggedSpecial) = .empty,

    fn sawId(self: *Vocabulary, id: u32) void {
        self.highest_id = @max(self.highest_id orelse 0, id);
    }

    fn add(self: *Vocabulary, id: u32, content: []const u8, special: ?std.json.Value) Allocator.Error!void {
        self.sawId(id);
        try self.ids.put(self.arena, content, id);
        const is_special = if (special) |s| s == .bool and s.bool else false;
        if (is_special) try self.flagged.append(self.arena, .{ .id = id, .content = content });
    }

    /// `added_tokens_decoder` of `tokenizer_config.json`: an object from the token id to the token.
    fn addDecoder(self: *Vocabulary, tokenizer_config: Reader, decoder: std.json.Value) config_refusal.Error!void {
        const r = try tokenizer_config.within("added_tokens_decoder", decoder);
        var it = r.obj.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            const id = std.fmt.parseInt(u32, key, 10) catch return refuseAddedToken(r, key);
            if (e.value_ptr.* != .object) return refuseAddedToken(r, key);
            const token = try r.within(key, e.value_ptr.*);
            const content = token.obj.get("content") orelse return token.refuseKey("content", .missing, "the text of the token", .{});
            if (content != .string) return token.refuseKey("content", .{ .json = content }, "the text of the token", .{});
            try self.add(id, content.string, token.obj.get("special"));
        }
    }
};

/// `decoder` is the object with the entry, which is no object or not under the id of a token.
fn refuseAddedToken(decoder: Reader, key: []const u8) error{ConfigRefused} {
    const v = decoder.obj.get(key).?;
    return decoder.refuseKey(key, .{ .json = v }, "{s}", .{if (v == .object) "under the id of a token, a whole number" else "an object"});
}

/// The text of the `tokenizer.json` that says the same as `ranks`, the bytes of `tiktoken.model`.
fn tokenizerJsonOfRanks(arena: Allocator, ranks: []const u8, tokenizer_config: Reader) SuppressMaskError![]const u8 {
    var diag: tiktoken.Diag = .{};
    return tiktoken.tokenizerJsonAlloc(arena, ranks, tokenizer_config.obj, &diag) catch |err| {
        const key, const allowed = switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.MalformedRanks => return error.MalformedRanks,
            error.InvalidAddedToken => {
                const decoder = try tokenizer_config.within("added_tokens_decoder", tokenizer_config.obj.get("added_tokens_decoder").?);
                return refuseAddedToken(decoder, diag.entry);
            },
            error.MissingPretokenizeRegex => .{ "pretokenize_regex", "a text, the regex that splits the input for tiktoken.model" },
            error.MissingAddedTokens => .{ "added_tokens_decoder", "an object with the special tokens for tiktoken.model" },
        };
        const v = tokenizer_config.obj.get(key);
        return tokenizer_config.refuseKey(key, if (v) |json| .{ .json = json } else .missing, "{s}", .{allowed});
    };
}

const TokenizerFiles = struct {
    source: enum { tokenizer_json, tiktoken_model, none },
    /// `tokenizer.json`, or the text that says the same as `tiktoken.model`.
    text: ?[]const u8,
    /// `tokenizer_config.json`. Empty if the folder has none.
    config: Reader,

    fn read(arena: Allocator, pack: ?*const pack_fs.ModelPack, required: bool, refusal: *config_refusal.Text) SuppressMaskError!TokenizerFiles {
        const raw: ?[]const u8 = if (pack) |p| p.readOptional(arena, "tokenizer.json", 64 * 1024 * 1024) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.TokenizerReadFailed,
        } else null;
        const ranks: ?[]const u8 = if (raw != null) null else if (pack) |p| p.readOptional(arena, "tiktoken.model", tiktoken.MAX_BYTES) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.TokenizerReadFailed,
        } else null;
        if (required and raw == null and ranks == null) return error.TokenizerFileNotFound;

        const config_raw: ?[]const u8 = if (pack) |p| p.readOptional(arena, "tokenizer_config.json", 4 * 1024 * 1024) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.TokenizerConfigReadFailed,
        } else null;
        const config: Reader = if (config_raw) |text|
            try config_refusal.parseFile(arena, "tokenizer_config.json", text, refusal)
        else
            .{ .obj = .empty, .file = "tokenizer_config.json", .sink = refusal };

        if (raw) |text| return .{ .source = .tokenizer_json, .text = text, .config = config };
        if (ranks) |r| return .{ .source = .tiktoken_model, .text = try tokenizerJsonOfRanks(arena, r, config), .config = config };
        return .{ .source = .none, .text = null, .config = config };
    }
};

/// The text of each of the `rows` tokens of a model folder, from the same files as the mask.
pub fn tokenTexts(allocator: Allocator, model_dir: []const u8, rows: usize, refusal: *config_refusal.Text) (SuppressMaskError || tokenizer_json.Error)!tokenizer_json.TokenTexts {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var pack = pack_fs.ModelPack.open(arena, model_dir) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NotFound => return error.TokenizerFileNotFound,
        else => return error.TokenizerReadFailed,
    };
    defer pack.deinit();
    const files = try TokenizerFiles.read(arena, &pack, true, refusal);
    return tokenizer_json.tokenTextsAlloc(allocator, files.text.?, rows);
}

/// Derives the model's load-time `[vocab_size]bool` suppression mask (zero hardcoded token IDs).
///
/// The special tokens and the end of the vocabulary come from the files that qsrv reads:
/// - `tokenizer.json`, if the folder has one;
/// - else `tiktoken.model` with `added_tokens_decoder` of `tokenizer_config.json`, through the reader that qsrv uses;
/// - with neither, the special tokens still come from `added_tokens_decoder`, if there is one. The end of the
///   vocabulary is then unknown: only `unpadded_vocab_size` of `config_json` can mask padding rows.
///
/// A token of a chat template stays allowed (`templateTexts`).
///
/// A request cannot allow a masked token again: the engine does not declare `Caps.logit_bias`, so it refuses a
/// request with `logit_bias`.
///
/// Fail-closed rules:
/// - A file that exists and is unreadable or malformed is an error, and so is a `tiktoken.model` without
///   `added_tokens_decoder`: the vocabulary would end too early and the mask would hide the end tokens.
/// - Without `tokenizer.json` and `tiktoken.model`: an error when `require_tokenizer == true`. Else (synthetic
///   config-only test dirs) the media placeholders of `config_json` are still masked, and the result is
///   `null` only if there is nothing to mask.
pub fn buildSuppressMaskFromModelDir(
    allocator: Allocator,
    model_dir: []const u8,
    config_json: []const u8,
    base_eos: []const u32,
    vocab_size: usize,
    require_tokenizer: bool,
    emit_logs: bool,
    refusal: *config_refusal.Text,
) SuppressMaskError!?ModelSuppressMask {
    if (model_dir.len == 0 or vocab_size == 0) return null;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var vocab: Vocabulary = .{ .arena = arena };

    var pack_opt: ?pack_fs.ModelPack = pack_fs.ModelPack.open(arena, model_dir) catch |err| switch (err) {
        error.NotFound => null,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.TokenizerReadFailed,
    };
    defer if (pack_opt) |*p| p.deinit();
    const pack: ?*const pack_fs.ModelPack = if (pack_opt) |*p| p else null;

    const files = try TokenizerFiles.read(arena, pack, require_tokenizer, refusal);
    const tokenizer_config = files.config;
    const has_tokenizer = files.source != .none;
    if (files.text) |tok_text| {
        const tok_root = (try config_refusal.parseFile(arena, "tokenizer.json", tok_text, refusal)).obj;

        if (tok_root.get("model")) |mv| {
            if (mv == .object) {
                if (mv.object.get("vocab")) |vv| {
                    if (vv == .object) {
                        var vit = vv.object.iterator();
                        while (vit.next()) |e| {
                            if (e.value_ptr.* == .integer and e.value_ptr.integer >= 0) {
                                vocab.sawId(std.math.cast(u32, e.value_ptr.integer) orelse continue);
                            }
                        }
                    }
                }
            }
        }
        if (tok_root.get("added_tokens")) |atv| {
            if (atv == .array and files.source == .tokenizer_json) {
                for (atv.array.items) |item| {
                    if (item != .object) continue;
                    const id_v = item.object.get("id") orelse continue;
                    const content_v = item.object.get("content") orelse continue;
                    if (id_v != .integer or id_v.integer < 0 or content_v != .string) continue;
                    const id = std.math.cast(u32, id_v.integer) orelse continue;
                    try vocab.add(id, content_v.string, item.object.get("special"));
                }
            }
        }
    }
    if (files.source != .tokenizer_json) {
        // Stricter than the loop above: a token without its text stops the open.
        if (tokenizer_config.obj.get("added_tokens_decoder")) |decoder| try vocab.addDecoder(tokenizer_config, decoder);
        // The added tokens alone do not say where the vocabulary ends.
        if (files.source == .none) vocab.highest_id = null;
    }

    var exempt_eos: std.ArrayListUnmanaged(u32) = .empty;
    try exempt_eos.appendSlice(arena, base_eos);
    for ([_][]const u8{ "<eos>", "<|im_end|>", "<|endoftext|>", "[SEP]" }) |cand| {
        if (vocab.ids.get(cand)) |id| {
            if (std.mem.indexOfScalar(u32, exempt_eos.items, id) == null) {
                try exempt_eos.append(arena, id);
            }
            break;
        }
    }

    const template_source = try templateTexts(arena, pack, model_dir, tokenizer_config);

    if (tokenizer_config.get("eos_token")) |etv| {
        const eos_str: ?[]const u8 = switch (etv) {
            .string => |s| s,
            .object => |obj| if (obj.get("content")) |cv| (if (cv == .string) cv.string else null) else null,
            else => null,
        };
        if (eos_str) |es| {
            if (vocab.ids.get(es)) |eid| {
                if (std.mem.indexOfScalar(u32, exempt_eos.items, eid) == null) {
                    try exempt_eos.append(arena, eid);
                }
            }
        }
    }

    var placeholders = [_]u32{ 0, 0, 0 };
    var unpadded_vocab_size: usize = 0;
    if (config_json.len > 0) {
        const co = (try config_refusal.parseFile(arena, "config.json", config_json, refusal)).obj;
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

    const ids = try reservedOutputIds(arena, vocab.flagged.items, template_source, exempt_eos.items, &placeholders);
    const defined_vocab: usize = if (unpadded_vocab_size > 0 and unpadded_vocab_size < vocab_size)
        unpadded_vocab_size
    else if (vocab.highest_id) |h|
        @as(usize, h) + 1
    else
        0;
    const pad_rows: usize = if (defined_vocab > 0 and defined_vocab < vocab_size) vocab_size - defined_vocab else 0;
    if (ids.len == 0 and pad_rows == 0) {
        if (!emit_logs) return null;
        if (has_tokenizer) {
            std.debug.print(
                "[qwen4/suppress] 0 of {d} flagged specials masked from sampling; 0 padding rows of {d}\n",
                .{ vocab.flagged.items.len, vocab_size },
            );
        } else {
            std.log.warn(
                "qwen4[suppress]: neither tokenizer.json nor tiktoken.model found in model_dir and config declares no media placeholders or unpadded_vocab_size; suppression mask disabled",
                .{},
            );
        }
        return null;
    }

    const mask = try allocator.alloc(bool, vocab_size);
    fillSuppressMask(mask, ids, defined_vocab);
    if (emit_logs) std.debug.print(
        "[qwen4/suppress] {d} of {d} flagged specials masked from sampling (template + eos exempt); {d} padding rows past id {d} of {d}\n",
        .{ ids.len, vocab.flagged.items.len, pad_rows, defined_vocab, vocab_size },
    );
    return .{
        .mask = mask,
        .reserved_count = ids.len,
        .flagged_count = vocab.flagged.items.len,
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
    var refusal: config_refusal.Text = .{};
    var built = (try buildSuppressMaskFromModelDir(testing.allocator, dir_path, cfg_json, &base_eos, 24, true, true, &refusal)).?;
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
        error.ConfigRefused,
        buildSuppressMaskFromModelDir(testing.allocator, path_buf[0..bad_len], cfg_json, &base_eos, 24, false, true, &refusal),
    );
    try testing.expect(std.mem.startsWith(u8, refusal.slice(), "tokenizer.json: the file is not valid JSON ("));
}

const TestFile = struct { name: []const u8, data: []const u8 };

/// The mask of a model folder with these files: 16 rows, end token 4, image placeholder 7.
fn testMask(files: []const TestFile) !?ModelSuppressMask {
    var refusal: config_refusal.Text = .{};
    return testMaskOrWhy(files, &refusal);
}

fn testMaskOrWhy(files: []const TestFile, refusal: *config_refusal.Text) !?ModelSuppressMask {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (files) |f| {
        if (std.fs.path.dirname(f.name)) |folder| try tmp.dir.createDirPath(io, folder);
        try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.data });
    }
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPathFile(io, ".", &path_buf)];
    return buildSuppressMaskFromModelDir(testing.allocator, dir, "{\"image_token_id\":7}", &.{4}, 16, false, true, refusal);
}

// One vocabulary in both forms: ranks 0 to 3, added tokens 4 to 11, and the rows 12 to 15 without a token.
const TEST_RANKS = "YQ== 0\nYg== 1\nYw== 2\nZA== 3\n";
const TEST_TOKENIZER_JSON =
    \\{"model":{"vocab":{"a":0,"b":1,"c":2,"d":3}},"added_tokens":[
    \\{"id":4,"content":"<|im_end|>","special":true},{"id":5,"content":"<|im_start|>","special":true},
    \\{"id":6,"content":"<|box_start|>","special":true},{"id":7,"content":"<|image_pad|>","special":true},
    \\{"id":8,"content":"<think>","special":true},{"id":9,"content":"<tool_call>","special":true},
    \\{"id":10,"content":"<|fim_pad|>","special":false},{"id":11,"content":"<tts_pad>","special":true}]}
;
const TEST_DECODER =
    \\"pretokenize_regex":"\\s+","added_tokens_decoder":{
    \\"4":{"content":"<|im_end|>","special":true},"5":{"content":"<|im_start|>","special":true},
    \\"6":{"content":"<|box_start|>","special":true},"7":{"content":"<|image_pad|>","special":true},
    \\"8":{"content":"<think>","special":true},"9":{"content":"<tool_call>","special":true},
    \\"10":{"content":"<|fim_pad|>","special":false},"11":{"content":"<tts_pad>","special":true}}
;

test "suppress (#334): a pack with tiktoken.model gets the mask of the same pack with tokenizer.json" {
    const testing = std.testing;
    const t = true;
    const f = false;
    const cases = [_]struct { template: []const TestFile, want: [16]bool }{
        // No template in the folder: the file of this package counts, which has <|im_start|>, <think> and <tool_call>.
        .{ .template = &.{}, .want = .{ f, f, f, f, f, f, t, t, f, f, f, t, t, t, t, t } },
        // The template of the folder counts alone: it has no <tool_call>.
        .{
            .template = &.{.{ .name = "chat_template.jinja", .data = "<|im_start|><think><|im_end|>" }},
            .want = .{ f, f, f, f, f, f, t, t, f, t, f, t, t, t, t, t },
        },
        .{
            .template = &.{.{ .name = "chat_template.jinja", .data = "" }},
            .want = .{ f, f, f, f, f, t, t, t, t, t, f, t, t, t, t, t },
        },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const forms = [_][]const TestFile{
            &.{.{ .name = "tokenizer.json", .data = TEST_TOKENIZER_JSON }},
            &.{ .{ .name = "tiktoken.model", .data = TEST_RANKS }, .{ .name = "tokenizer_config.json", .data = "{" ++ TEST_DECODER ++ "}" } },
        };
        for (forms) |form| {
            errdefer std.debug.print("{s}\n", .{form[0].name});
            const files = try std.mem.concat(testing.allocator, TestFile, &.{ form, c.template });
            defer testing.allocator.free(files);
            var built = (try testMask(files)).?;
            defer built.deinit(testing.allocator);
            try testing.expectEqualSlices(bool, &c.want, built.mask);
            try testing.expectEqual(@as(usize, 12), built.defined_vocab);
        }
    }

    // A template in tokenizer_config.json is a template of the folder too.
    var own = (try testMask(&.{
        .{ .name = "tiktoken.model", .data = TEST_RANKS },
        .{ .name = "tokenizer_config.json", .data = "{\"chat_template\":\"<|im_start|><think>\"," ++ TEST_DECODER ++ "}" },
    })).?;
    defer own.deinit(testing.allocator);
    try testing.expectEqualSlices(bool, &cases[1].want, own.mask);

    // tokenizer.json wins: the other two files name other tokens.
    var first = (try testMask(&.{
        .{ .name = "tokenizer.json", .data = TEST_TOKENIZER_JSON },
        .{ .name = "tiktoken.model", .data = "no ranks" },
        .{ .name = "tokenizer_config.json", .data = "{\"added_tokens_decoder\":{\"1\":{\"content\":\"<x>\",\"special\":true}}}" },
    })).?;
    defer first.deinit(testing.allocator);
    try testing.expectEqualSlices(bool, &cases[0].want, first.mask);

    // Neither file: the tokens are known, the end of the vocabulary is not.
    var neither = (try testMask(&.{.{ .name = "tokenizer_config.json", .data = "{" ++ TEST_DECODER ++ "}" }})).?;
    defer neither.deinit(testing.allocator);
    try testing.expectEqualSlices(bool, &.{ f, f, f, f, f, f, t, t, f, f, f, t, f, f, f, f }, neither.mask);
}

test "suppress (#503): the text of each token comes from tokenizer.json or tiktoken.model" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    const Want = union(enum) { texts, fails: anyerror };
    const decoder = ",\"decoder\":{\"type\":\"ByteLevel\"}}";
    for ([_]struct { files: []const TestFile, want: Want }{
        .{ .files = &.{.{ .name = "tokenizer.json", .data = TEST_TOKENIZER_JSON[0 .. TEST_TOKENIZER_JSON.len - 1] ++ decoder }}, .want = .texts },
        .{ .files = &.{ .{ .name = "tiktoken.model", .data = TEST_RANKS }, .{ .name = "tokenizer_config.json", .data = "{" ++ TEST_DECODER ++ "}" } }, .want = .texts },
        .{ .files = &.{.{ .name = "tokenizer.json", .data = TEST_TOKENIZER_JSON }}, .want = .{ .fails = error.UnsupportedTokenizer } },
        .{ .files = &.{.{ .name = "tiktoken.model", .data = TEST_RANKS }}, .want = .{ .fails = error.ConfigRefused } },
        .{ .files = &.{}, .want = .{ .fails = error.TokenizerFileNotFound } },
    }, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        for (c.files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.data });
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPathFile(io, ".", &path_buf)];
        var refusal: config_refusal.Text = .{};
        const got = tokenTexts(testing.allocator, dir, 16, &refusal);
        switch (c.want) {
            .fails => |err| try testing.expectError(err, got),
            .texts => {
                const texts = try got;
                defer texts.deinit(testing.allocator);
                for (texts.by_id, 0..) |text, id| {
                    if (id < 4) try testing.expectEqualStrings("abcd"[id..][0..1], text.?) else try testing.expectEqual(null, text);
                }
            },
        }
    }
}

test "suppress (#334): the tokens of every template that qsrv can take stay allowed" {
    const testing = std.testing;
    const box_start = 6;
    const tool_call = 9;
    const json = TestFile{ .name = "tokenizer.json", .data = TEST_TOKENIZER_JSON };
    const plain = TestFile{ .name = "chat_template.jinja", .data = "<|im_start|><think>" };
    const cases = [_]struct { files: []const TestFile, box: bool, call: bool }{
        // The list form: `tool_use` has <tool_call>, which `default` does not.
        .{ .files = &.{.{ .name = "tokenizer_config.json", .data =
        \\{"chat_template":[{"name":"default","template":"<|im_start|><think>"},{"name":"tool_use","template":"<tool_call>"}]}
        }}, .box = false, .call = true },
        // The same as a file, beside a default file.
        .{ .files = &.{ plain, .{ .name = "additional_chat_templates/tool_use.jinja", .data = "<tool_call>" } }, .box = false, .call = true },
        .{ .files = &.{ plain, .{ .name = "additional_chat_templates/README.md", .data = "<tool_call>" } }, .box = false, .call = false },
        // No default in the folder: the template of this package counts as well.
        .{ .files = &.{.{ .name = "tokenizer_config.json", .data = "{\"chat_template\":[{\"name\":\"rag\",\"template\":\"<|box_start|>\"}]}" }}, .box = true, .call = true },
        .{ .files = &.{.{ .name = "tokenizer_config.json", .data = "{\"chat_template\":null}" }}, .box = false, .call = true },
        // The default file wins over the default of the list and over a plain string.
        .{ .files = &.{ plain, .{ .name = "tokenizer_config.json", .data = "{\"chat_template\":[{\"name\":\"default\",\"template\":\"<|box_start|>\"}]}" } }, .box = false, .call = false },
        .{ .files = &.{ plain, .{ .name = "tokenizer_config.json", .data = "{\"chat_template\":\"<|box_start|>\"}" } }, .box = false, .call = false },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const files = try std.mem.concat(testing.allocator, TestFile, &.{ &.{json}, c.files });
        defer testing.allocator.free(files);
        var built = (try testMask(files)).?;
        defer built.deinit(testing.allocator);
        try testing.expectEqual(c.box, !built.mask[box_start]);
        try testing.expectEqual(c.call, !built.mask[tool_call]);
    }
    for ([_][]const u8{ "{\"chat_template\":5}", "{\"chat_template\":[\"x\"]}" }) |config| {
        try testing.expectError(error.ConfigRefused, testMask(&.{ json, .{ .name = "tokenizer_config.json", .data = config } }));
    }
}

test "suppress (#334): a tiktoken.model that qsrv refuses stops the open" {
    const testing = std.testing;
    const good = TestFile{ .name = "tokenizer_config.json", .data = "{" ++ TEST_DECODER ++ "}" };
    for ([_][]const u8{ "YQ==", "YQ== 0\nYg== 2\n", "YQ== 1\nYg== 2\n", "YQ== 0\nYg== x\n", "!!!! 0\n" }) |ranks| {
        errdefer std.debug.print("ranks: '{s}'\n", .{ranks});
        try testing.expectError(error.MalformedRanks, testMask(&.{ .{ .name = "tiktoken.model", .data = ranks }, good }));
    }
    const ranks = TestFile{ .name = "tiktoken.model", .data = TEST_RANKS };
    const no_regex = "pretokenize_regex is missing, it must be a text, the regex that splits the input for tiktoken.model";
    const special_tokens = "it must be an object with the special tokens for tiktoken.model";
    var refusal: config_refusal.Text = .{};
    try testing.expectError(error.ConfigRefused, testMaskOrWhy(&.{ranks}, &refusal));
    try testing.expectEqualStrings("tokenizer_config.json: " ++ no_regex, refusal.slice());
    const regex = "{\"pretokenize_regex\":\"x\",\"added_tokens_decoder\":";
    for ([_]struct { config: []const u8, why: []const u8 }{
        .{ .config = "{}", .why = no_regex },
        .{ .config = "{\"pretokenize_regex\":\"x\"}", .why = "added_tokens_decoder is missing, " ++ special_tokens },
        .{ .config = regex ++ "[]}", .why = "added_tokens_decoder is a list of 0 entries, " ++ special_tokens },
        .{ .config = regex ++ "{\"x\":{\"content\":\"a\"}}}", .why = "added_tokens_decoder.x is an object, it must be under the id of a token, a whole number" },
        .{ .config = regex ++ "{\"5\":\"a\"}}", .why = "added_tokens_decoder.5 is \"a\", it must be an object" },
        .{ .config = regex ++ "{\"5\":{}}}", .why = "added_tokens_decoder.5.content is missing, it must be the text of the token" },
        .{ .config = regex ++ "{\"5\":{\"content\":1}}}", .why = "added_tokens_decoder.5.content is 1, it must be the text of the token" },
    }) |c| {
        errdefer std.debug.print("config: {s}\nsaid: {s}\n", .{ c.config, refusal.slice() });
        try testing.expectError(error.ConfigRefused, testMaskOrWhy(&.{ ranks, .{ .name = "tokenizer_config.json", .data = c.config } }, &refusal));
        try testing.expectEqualStrings(c.why, refusal.slice()["tokenizer_config.json: ".len..]);
    }
}

test "suppress (#334): empty lines and line ends of Windows in tiktoken.model do not move the end of the vocabulary" {
    const good = TestFile{ .name = "tokenizer_config.json", .data = "{" ++ TEST_DECODER ++ "}" };
    for ([_][]const u8{ "YQ== 0\r\nYg== 1\r\nYw== 2\r\nZA== 3", "YQ== 0\n\nYg== 1\nYw== 2\nZA== 3\n\n" }) |ranks| {
        errdefer std.debug.print("ranks: '{s}'\n", .{ranks});
        var built = (try testMask(&.{ .{ .name = "tiktoken.model", .data = ranks }, good })).?;
        defer built.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(usize, 12), built.defined_vocab);
    }
}
