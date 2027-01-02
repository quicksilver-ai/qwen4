// SPDX-License-Identifier: Apache-2.0
//! Single-owner external PLE n-gram table loader shared by Metal (`metal_executor.zig`) and
//! AMD RDNA HINT (`shared/rdna_hint_weights.zig`) (#540).
//!
//! Opens the external PLE folder through `pack_fs` (never raw file I/O), checks the declared
//! `ple_ngram_table.sha256` manifest digest when present, and preserves distinct refusal errors
//! (`MissingPleTable`, `PleTableUnreadable`, `PleTableDigestMismatch`) so damaged folders or
//! wrong manifests are never misreported as "not found".

const std = @import("std");
const Allocator = std.mem.Allocator;
const config = @import("../config.zig");
const ckpt = @import("checkpoint_loader.zig");
const pack_fs = @import("pack_fs.zig");
const load_policy = @import("load_policy.zig");
const model_weights = @import("model_weights.zig");

pub const OpenExternalPleError = error{
    OutOfMemory,
    PleTableUnreadable,
    PleTableDigestMismatch,
    MissingPleTable,
};

/// Populates an actionable refusal message when a model with PLE layers has no usable PLE table.
/// Pass `env_dir` from `MLX_SERVE_QWEN4_NGRAM_TABLE` and `mention_env_var = true` on Metal;
/// pass `env_dir = null` and `mention_env_var = false` on routes that do not read that env var.
pub fn setMissingPleTableRefusal(
    allocator: Allocator,
    model_dir: []const u8,
    cfg: *const config.Config,
    env_dir: ?[]const u8,
    mention_env_var: bool,
    refusal_out: ?*model_weights.Refusal,
) void {
    const ple_li: u32 = cfg.ple_layer_idx orelse 1;
    if (env_dir) |ed| {
        if (cfg.pleTableRepo()) |repo| {
            model_weights.Refusal.setOpt(
                refusal_out,
                "MLX_SERVE_QWEN4_NGRAM_TABLE='{s}' has no PLE ngram embedding table for ple_layer_idx={d}; download '{s}' into it or unset MLX_SERVE_QWEN4_NGRAM_TABLE",
                .{ ed, ple_li, repo },
            );
        } else {
            model_weights.Refusal.setOpt(
                refusal_out,
                "MLX_SERVE_QWEN4_NGRAM_TABLE='{s}' has no PLE ngram embedding table for ple_layer_idx={d}",
                .{ ed, ple_li },
            );
        }
        return;
    }
    if (cfg.pleTableDir()) |dir| {
        if (pack_fs.pleTableLookupPaths(allocator, model_dir, dir)) |paths| {
            defer paths.deinit(allocator);
            if (cfg.pleTableRepo()) |repo| {
                if (std.mem.eql(u8, repo, load_policy.PINNED_NGRAM_HINT4_REPO)) {
                    if (mention_env_var) {
                        model_weights.Refusal.setOpt(
                            refusal_out,
                            "PLE table '{s}' not found in '{s}' or '{s}'; run `hf download {s} --revision {s} --local-dir {s}` or `qpk add -g hf://{s}@{s} --name {s}`, or set MLX_SERVE_QWEN4_NGRAM_TABLE",
                            .{ dir, paths.inside, paths.beside, repo, load_policy.PINNED_NGRAM_HINT4_REV, paths.beside, repo, load_policy.PINNED_NGRAM_HINT4_REV, dir },
                        );
                    } else {
                        model_weights.Refusal.setOpt(
                            refusal_out,
                            "PLE table '{s}' not found in '{s}' or '{s}'; run `hf download {s} --revision {s} --local-dir {s}` or `qpk add -g hf://{s}@{s} --name {s}`",
                            .{ dir, paths.inside, paths.beside, repo, load_policy.PINNED_NGRAM_HINT4_REV, paths.beside, repo, load_policy.PINNED_NGRAM_HINT4_REV, dir },
                        );
                    }
                } else {
                    if (mention_env_var) {
                        model_weights.Refusal.setOpt(
                            refusal_out,
                            "PLE table '{s}' not found in '{s}' or '{s}'; run `hf download {s} --local-dir {s}`, or set MLX_SERVE_QWEN4_NGRAM_TABLE",
                            .{ dir, paths.inside, paths.beside, repo, paths.beside },
                        );
                    } else {
                        model_weights.Refusal.setOpt(
                            refusal_out,
                            "PLE table '{s}' not found in '{s}' or '{s}'; run `hf download {s} --local-dir {s}`",
                            .{ dir, paths.inside, paths.beside, repo, paths.beside },
                        );
                    }
                }
            } else {
                if (mention_env_var) {
                    model_weights.Refusal.setOpt(
                        refusal_out,
                        "PLE table '{s}' not found in '{s}' or '{s}'; place it there or set MLX_SERVE_QWEN4_NGRAM_TABLE",
                        .{ dir, paths.inside, paths.beside },
                    );
                } else {
                    model_weights.Refusal.setOpt(
                        refusal_out,
                        "PLE table '{s}' not found in '{s}' or '{s}'; place it there",
                        .{ dir, paths.inside, paths.beside },
                    );
                }
            }
            return;
        } else |_| {}
    }
    if (mention_env_var) {
        model_weights.Refusal.setOpt(refusal_out, "config has PLE layers (ple_layer_idx={d}) but no PLE ngram embedding table was found", .{ple_li});
    } else {
        model_weights.Refusal.setOpt(
            refusal_out,
            "config has PLE layers (ple_layer_idx={d}) but no PLE ngram embedding table was found; run `qpk install -g --weight Qwen4-35B-A3B-NGRAM-HINT4` or place the sibling table beside the model folder",
            .{ple_li},
        );
    }
}

/// Opens the external PLE table folder from `env_dir` (when non-null), or else from `config.json`
/// via `pack_fs.openPleTable` (`<model_dir>/<dir>` then `<parent(model_dir)>/<dir>`).
/// Returns `null` if none is configured, the folder from `config.json` is absent, or `env_dir`
/// holds no weights. Enforces `config.json`'s `ple_ngram_table.sha256` against `ple_ngram_table.json`
/// and fails closed with `PleTableUnreadable` / `PleTableDigestMismatch` on damaged folders or
/// digest mismatches instead of silently falling back or reporting "not found".
pub fn openExternalPleIndex(
    allocator: Allocator,
    model_dir: []const u8,
    cfg: *const config.Config,
    env_dir: ?[]const u8,
    refusal_out: ?*model_weights.Refusal,
) OpenExternalPleError!?ckpt.CheckpointIndex {
    const shown = env_dir orelse cfg.pleTableDir() orelse return null;
    const open = struct {
        fn run(alloc: Allocator, env: ?[]const u8, model: []const u8, name: []const u8) pack_fs.Error!?pack_fs.ModelPack {
            if (env) |dir| return try pack_fs.ModelPack.open(alloc, dir);
            return pack_fs.openPleTable(alloc, model, name);
        }
    }.run;
    var pack = (open(allocator, env_dir, model_dir, shown) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        model_weights.Refusal.setOpt(refusal_out, "PLE table folder '{s}' cannot be opened: {s}", .{ shown, @errorName(err) });
        return error.PleTableUnreadable;
    }) orelse return null;
    if (cfg.pleTableSha256()) |want_hex| {
        errdefer pack.deinit();
        const manifest_bytes = (pack.readOptional(allocator, "ple_ngram_table.json", 1024 * 1024) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            model_weights.Refusal.setOpt(
                refusal_out,
                "PLE table folder '{s}': cannot read ple_ngram_table.json: {s}",
                .{ shown, @errorName(err) },
            );
            return error.PleTableUnreadable;
        }) orelse {
            model_weights.Refusal.setOpt(
                refusal_out,
                "PLE table folder '{s}': missing ple_ngram_table.json (required by config.json ple_ngram_table.sha256={s}...)",
                .{ shown, want_hex[0..@min(want_hex.len, 12)] },
            );
            return error.PleTableDigestMismatch;
        };
        defer allocator.free(manifest_bytes);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(manifest_bytes, &digest, .{});
        const got_hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &got_hex, want_hex)) {
            model_weights.Refusal.setOpt(
                refusal_out,
                "PLE table folder '{s}': ple_ngram_table.json sha256 mismatch (expected {s}..., got {s}...)",
                .{ shown, want_hex[0..@min(want_hex.len, 12)], got_hex[0..12] },
            );
            return error.PleTableDigestMismatch;
        }
    }
    var why: model_weights.Refusal = .{};
    return ckpt.indexCheckpointPack(allocator, pack, &why) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const no_weights = err == error.NoSafetensorsFound;
        // The caller has a text for a folder from the environment: it may be the wrong folder.
        if (no_weights and env_dir != null) return null;
        model_weights.Refusal.setOpt(refusal_out, "PLE table folder '{s}' cannot be used: {s}", .{ shown, if (why.len > 0) why.slice() else @errorName(err) });
        return if (no_weights) error.MissingPleTable else error.PleTableUnreadable;
    };
}
