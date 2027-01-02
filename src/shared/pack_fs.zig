// SPDX-License-Identifier: Apache-2.0
//! The only file in `src/` that opens files (#44, #45). `tests/pack_fs_test.zig` refuses raw file
//! calls anywhere else.
//!
//! A model folder is opened once as a `ModelPack`. Its files are then opened by bare name below that
//! folder, so a name from a model file cannot lead outside it. A file may be a symbolic link, because
//! Hugging Face snapshots store them so. "Not found" is `error.NotFound` or null. Every other failure
//! is a different error, and is logged here with its path.
//!
//! A path below `pack_lists.ROOT` is a pack that is not on the disk. Its files come from `pack_lists.zig`.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const pack_lists = @import("pack_lists.zig");
const logits_dump = @import("quickengine_abi").logits_dump;

const Allocator = std.mem.Allocator;

pub const Error = fsopen.Error;

/// True if `name` is one file or folder name: no separator, no `..`, no NUL.
pub const isSafeName = fsopen.isSafePathComponent;

/// True if `repo` is a safe `<owner>/<name>` repository identifier (no traversal, whitespace,
/// control characters, or extra path segments).
pub fn isSafeRepoId(repo: []const u8) bool {
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return false;
    const owner = repo[0..slash];
    const name = repo[slash + 1 ..];
    if (!isSafeRepoSegment(owner) or !isSafeRepoSegment(name)) return false;
    return true;
}

fn isSafeRepoSegment(seg: []const u8) bool {
    if (!isSafeName(seg)) return false;
    for (seg) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '.')) return false;
    }
    return true;
}

fn report(dir_path: []const u8, name: []const u8, err: Error) Error {
    if (err != error.NotFound and err != error.OutOfMemory) {
        std.log.warn("qwen4: cannot read '{s}{s}{s}': {s}", .{ dir_path, if (name.len > 0) "/" else "", name, @errorName(err) });
    }
    return err;
}

/// Which file a name led to, and its state. A file that is replaced or rewritten gets another one.
pub const FileId = struct {
    dev: u64,
    ino: u64,
    size: u64,
    mtime_ns: i128,

    /// One system call, not `fsopen.fstatFd`, which has no times.
    fn of(fd: fsopen.Fd) Error!FileId {
        if (builtin.os.tag == .linux) {
            const linux = std.os.linux;
            var stx: linux.Statx = undefined;
            if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .INO = true, .SIZE = true, .MTIME = true }, &stx)) != .SUCCESS) return error.Io;
            return .{
                .dev = @as(u64, stx.dev_major) << 32 | stx.dev_minor,
                .ino = stx.ino,
                .size = stx.size,
                .mtime_ns = @as(i128, stx.mtime.sec) * std.time.ns_per_s + stx.mtime.nsec,
            };
        }
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.Io;
        const t = st.mtime();
        return .{
            .dev = @as(u32, @bitCast(st.dev)),
            .ino = st.ino,
            .size = @intCast(st.size),
            .mtime_ns = @as(i128, t.sec) * std.time.ns_per_s + t.nsec,
        };
    }
};

/// A read-only shared memory mapping of a shard file (`MAP_SHARED`, 0 anonymous heap bytes).
/// Clean file-backed pages remain reclaimable by the OS kernel under memory pressure.
pub const MappedShard = struct {
    mapping: []align(std.heap.page_size_min) const u8 = &.{},

    pub fn bytes(self: MappedShard) []const u8 {
        return self.mapping;
    }

    /// Advises the kernel that currently-mapped file pages are not needed in process page tables
    /// (for example after a one-time prefix copy to GPU VRAM). Data stays safely readable on demand.
    pub fn releaseResident(self: MappedShard) void {
        if (self.mapping.len == 0) return;
        std.posix.madvise(@constCast(self.mapping.ptr), self.mapping.len, std.posix.MADV.DONTNEED) catch {};
    }

    pub fn deinit(self: *MappedShard) void {
        if (self.mapping.len > 0) {
            std.posix.munmap(self.mapping);
            self.mapping = &.{};
        }
    }
};

/// An open file of a pack. Borrows its names from the pack and the caller, for messages.
pub const Shard = struct {
    from: union(enum) { disk: fsopen.File, list: pack_lists.OpenFile },
    dir_path: []const u8,
    name: []const u8,

    pub fn close(self: *Shard) void {
        switch (self.from) {
            inline else => |*f| f.close(),
        }
    }

    pub fn size(self: *const Shard) u64 {
        return switch (self.from) {
            inline else => |f| f.size,
        };
    }

    /// At most `max` bytes that a reader can take from the start of the file to find its header.
    pub fn startLen(self: *const Shard, max: u64) u64 {
        return switch (self.from) {
            .disk => |f| @min(f.size, max),
            .list => |f| @min(f.head.len, max),
        };
    }

    pub fn id(self: *const Shard) Error!FileId {
        return switch (self.from) {
            .disk => |f| FileId.of(f.fd) catch |err| report(self.dir_path, self.name, err),
            // A list is a part of the engine, so it does not change.
            .list => |f| .{ .dev = 0, .ino = 0, .size = f.size, .mtime_ns = 0 },
        };
    }

    /// Turns readahead off (macOS), for a file that is read in small pieces at random offsets.
    pub fn disableReadahead(self: *const Shard) void {
        const F_RDAHEAD: c_int = 45; // <sys/fcntl.h>
        if (comptime builtin.os.tag == .macos) switch (self.from) {
            .disk => |f| _ = std.c.fcntl(f.fd, F_RDAHEAD, @as(c_int, 0)),
            .list => {},
        };
    }

    /// Maps the entire shard read-only (`PROT_READ`, `MAP_SHARED`). When `random_access` is true,
    /// advises `MADV_RANDOM` so random row lookups do not trigger kernel readahead bloat.
    pub fn mapReadOnly(self: *const Shard, random_access: bool) Error!MappedShard {
        const file = switch (self.from) {
            .disk => |f| f,
            .list => return report(self.dir_path, self.name, error.Io),
        };
        if (file.size == 0) return .{};
        const len: usize = std.math.cast(usize, file.size) orelse return report(self.dir_path, self.name, error.Io);
        const mapped = std.posix.mmap(
            null,
            len,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            file.fd,
            0,
        ) catch return report(self.dir_path, self.name, error.Io);
        if (random_access) {
            std.posix.madvise(mapped.ptr, mapped.len, std.posix.MADV.RANDOM) catch {};
        }
        return .{ .mapping = mapped };
    }

    /// Fills `dst` from `offset`. A file that ends earlier is an error.
    pub fn readAt(self: *const Shard, offset: u64, dst: []u8) Error!void {
        switch (self.from) {
            .disk => |f| fsopen.preadExact(f.fd, offset, dst) catch |err| return report(self.dir_path, self.name, err),
            .list => |f| f.readAt(offset, dst) catch return report(self.dir_path, self.name, error.Io),
        }
    }
};

pub const ModelPack = struct {
    allocator: Allocator,
    from: union(enum) { dir: fsopen.Dir, list: *const pack_lists.List },
    path: []u8,

    /// Opens a folder that the operator or the host named. Links in `path` are followed.
    pub fn open(allocator: Allocator, path: []const u8) Error!ModelPack {
        if (pack_lists.isListed(path)) {
            const list = pack_lists.find(path) orelse return error.NotFound;
            return .{ .allocator = allocator, .from = .{ .list = list }, .path = try allocator.dupe(u8, path) };
        }
        return openAt(allocator, fsopen.CWD, path, .typed, path);
    }

    fn openAt(allocator: Allocator, anchor: fsopen.Fd, name: []const u8, source: fsopen.Source, path: []const u8) Error!ModelPack {
        var dir = fsopen.openDir(allocator, anchor, name, .{ .source = source, .max_bytes = 0 }) catch |err| {
            return report(path, "", err);
        };
        errdefer dir.close();
        return .{ .allocator = allocator, .from = .{ .dir = dir }, .path = try allocator.dupe(u8, path) };
    }

    pub fn deinit(self: *ModelPack) void {
        switch (self.from) {
            .dir => |*d| d.close(),
            .list => {},
        }
        self.allocator.free(self.path);
        self.* = undefined;
    }

    pub fn openShard(self: *const ModelPack, name: []const u8) Error!Shard {
        const dir = switch (self.from) {
            .dir => |d| d,
            .list => |list| {
                const file = list.open(self.allocator, name) catch |err| return switch (err) {
                    error.InvalidList => report(self.path, name, error.Io),
                    error.NotFound, error.OutOfMemory => |e| e,
                };
                return .{ .from = .{ .list = file }, .dir_path = self.path, .name = name };
            },
        };
        const file = fsopen.openFile(self.allocator, dir.fd, name, .{
            .source = .entry,
            .max_bytes = std.math.maxInt(usize),
        }) catch |err| {
            if (err == error.NotFound) try self.refuseDanglingLink(dir, name);
            return report(self.path, name, err);
        };
        return .{ .from = .{ .disk = file }, .dir_path = self.path, .name = name };
    }

    /// Returns null only if there is no such name. The caller owns the bytes.
    pub fn readOptional(self: *const ModelPack, allocator: Allocator, name: []const u8, max_bytes: usize) Error!?[]u8 {
        const dir = switch (self.from) {
            .dir => |d| d,
            .list => {
                var shard = self.openShard(name) catch |err| return if (err == error.NotFound) null else err;
                defer shard.close();
                if (shard.size() > max_bytes) return report(self.path, name, error.Io);
                const bytes = try allocator.alloc(u8, @intCast(shard.size()));
                errdefer allocator.free(bytes);
                try shard.readAt(0, bytes);
                return bytes;
            },
        };
        const bytes = fsopen.readOptional(allocator, dir.fd, name, .{ .source = .entry, .max_bytes = max_bytes }) catch |err|
            return report(self.path, name, err);
        if (bytes == null) try self.refuseDanglingLink(dir, name);
        return bytes;
    }

    /// Call when `name` was not found. A link whose target is gone is a broken pack, not a missing file.
    fn refuseDanglingLink(self: *const ModelPack, dir: fsopen.Dir, name: []const u8) Error!void {
        const link = fsopen.statAnyOptional(self.allocator, dir.fd, name, .{ .source = .entry, .max_bytes = 0 }) catch |err|
            return report(self.path, name, err);
        if (link != null) return report(self.path, name, error.NotRegular);
    }

    /// False only if there is no such name. Opens the file, so an unreadable one is an error.
    pub fn exists(self: *const ModelPack, name: []const u8) Error!bool {
        var shard = self.openShard(name) catch |err| switch (err) {
            error.NotFound => return false,
            else => return err,
        };
        shard.close();
        return true;
    }

    /// Names of the files (or links) that end in `suffix`, sorted. Free with `freeNames`.
    pub fn listBySuffix(self: *const ModelPack, allocator: Allocator, suffix: []const u8) Error![][]u8 {
        var names: std.ArrayList([]u8) = .empty;
        errdefer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }
        switch (self.from) {
            .dir => |dir| {
                var it = fsopen.iterate(allocator, dir.fd) catch |err| return report(self.path, "", err);
                defer it.deinit();
                while (it.next() catch |err| return report(self.path, "", err)) |entry| {
                    if (entry.kind != .file and entry.kind != .symlink) continue;
                    if (!std.mem.endsWith(u8, entry.name, suffix)) continue;
                    const name = try allocator.dupe(u8, entry.name);
                    errdefer allocator.free(name);
                    try names.append(allocator, name);
                }
            },
            .list => |list| {
                var i: usize = 0;
                while (list.fileName(i)) |listed| : (i += 1) {
                    if (!std.mem.endsWith(u8, listed, suffix)) continue;
                    const name = try allocator.dupe(u8, listed);
                    errdefer allocator.free(name);
                    try names.append(allocator, name);
                }
            },
        }
        std.mem.sort([]u8, names.items, {}, struct {
            fn lessThan(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lessThan);
        return names.toOwnedSlice(allocator);
    }
};

pub fn freeNames(allocator: Allocator, names: []const []u8) void {
    for (names) |n| allocator.free(n);
    allocator.free(names);
}

pub const PleTablePaths = struct {
    inside: []u8,
    beside: []u8,

    pub fn deinit(self: PleTablePaths, allocator: Allocator) void {
        allocator.free(self.inside);
        allocator.free(self.beside);
    }
};

/// Returns the two paths `openPleTable` checks for `name`: inside `model_dir` and beside it.
pub fn pleTableLookupPaths(allocator: Allocator, model_dir: []const u8, name: []const u8) Error!PleTablePaths {
    if (!isSafeName(name)) return report(model_dir, name, error.PathEscape);
    const inside = try std.fs.path.join(allocator, &.{ model_dir, name });
    errdefer allocator.free(inside);
    const parent_path = try parentPath(allocator, model_dir);
    defer allocator.free(parent_path);
    const beside = try std.fs.path.join(allocator, &.{ parent_path, name });
    return .{ .inside = inside, .beside = beside };
}

/// Opens the PLE table folder that `config.json` names (`ple_ngram_table.dir`): first inside
/// `model_dir`, then directly beside it. Returns null if it is in neither place.
///
/// Inside, a link is refused, because that folder was downloaded. Beside, a link is followed, because
/// the user created it, for example to keep the table on another disk.
pub fn openPleTable(allocator: Allocator, model_dir: []const u8, name: []const u8) Error!?ModelPack {
    if (!isSafeName(name)) return report(model_dir, name, error.PathEscape);
    if (pack_lists.isListed(model_dir)) {
        const path = try std.fs.path.join(allocator, &.{ pack_lists.ROOT, name });
        defer allocator.free(path);
        return ModelPack.open(allocator, path) catch |err| if (err == error.NotFound) null else err;
    }

    var model = try ModelPack.open(allocator, model_dir);
    defer model.deinit();
    const inside = try std.fs.path.join(allocator, &.{ model_dir, name });
    defer allocator.free(inside);
    if (ModelPack.openAt(allocator, model.from.dir.fd, name, .field, inside)) |pack| {
        return pack;
    } else |err| if (err != error.NotFound) return err;

    const parent_path = try parentPath(allocator, model_dir);
    defer allocator.free(parent_path);
    var parent = try ModelPack.open(allocator, parent_path);
    defer parent.deinit();
    const beside = try std.fs.path.join(allocator, &.{ parent_path, name });
    defer allocator.free(beside);
    return ModelPack.openAt(allocator, parent.from.dir.fd, name, .entry, beside) catch |err| switch (err) {
        error.NotFound => {
            const link = try fsopen.statAnyOptional(allocator, parent.from.dir.fd, name, .{ .source = .entry, .max_bytes = 0 });
            // The name is there, but its target is not.
            if (link != null) return report(beside, "", error.NotDir);
            return null;
        },
        else => return err,
    };
}

/// Resolves an optional `draft_model` option string against `model_dir` (#482):
/// - Empty/whitespace-only returns `null`.
/// - Absolute paths or paths with separators (`/` or `.`/`..`) resolve lexically against `model_dir`.
/// - A plain folder name (`isSafeName(trimmed)`, e.g. `Qwen4-35B-A3B-Dflash2`) checks inside
///   `model_dir` first, then directly beside `model_dir` (matching `openPleTable`).
///   If inside exists (directory, file, symlink, or unreadable error), inside is returned so broken
///   entries fail closed instead of falling back; if inside is missing and beside exists, beside is
///   returned; if neither exists, inside is returned so callers report the missing path consistently.
pub fn resolveDraftModelDir(
    allocator: Allocator,
    model_dir: []const u8,
    raw_draft_model: ?[]const u8,
) Allocator.Error!?[]u8 {
    const raw = raw_draft_model orelse return null;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    if (std.fs.path.isAbsolute(trimmed)) {
        return try std.fs.path.resolve(allocator, &.{trimmed});
    }
    // A listed pack has no folders in it, so a plain name is beside it.
    if (pack_lists.isListed(model_dir) and isSafeName(trimmed)) return try std.fs.path.join(allocator, &.{ pack_lists.ROOT, trimmed });
    const inside = try std.fs.path.resolve(allocator, &.{ model_dir, trimmed });
    if (!isSafeName(trimmed)) return inside;
    errdefer allocator.free(inside);

    const inside_exists = blk: {
        var model = ModelPack.open(allocator, model_dir) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => break :blk true,
        };
        defer model.deinit();
        const st = fsopen.statAnyOptional(allocator, model.from.dir.fd, trimmed, .{ .source = .entry, .max_bytes = 0 }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => break :blk true,
        };
        break :blk st != null;
    };
    if (inside_exists) return inside;

    const parent_path = parentPath(allocator, model_dir) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return inside,
    };
    defer allocator.free(parent_path);

    const beside_exists = blk: {
        var parent = ModelPack.open(allocator, parent_path) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => break :blk false,
        };
        defer parent.deinit();
        const st = fsopen.statAnyOptional(allocator, parent.from.dir.fd, trimmed, .{ .source = .entry, .max_bytes = 0 }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => break :blk true,
        };
        break :blk st != null;
    };
    if (!beside_exists) return inside;

    const beside = try std.fs.path.resolve(allocator, &.{ parent_path, trimmed });
    allocator.free(inside);
    return beside;
}

/// Single-owner path resolver for an external PLE n-gram table directory (`metal_executor` and
/// `rdna_hint_weights`).
/// - When `from_env == true` (`MLX_SERVE_QWEN4_NGRAM_TABLE`), relative paths keep their CWD
///   meaning from the server working directory (preserving existing user/test behavior).
/// - When `from_env == false` (`engine_options.ngram_table` in a recipe or `--engine-options`),
///   relative paths resolve lexically against `model_dir` (and plain folder names also look
///   beside `model_dir`, matching `draft_model`).
pub fn resolveNgramTableDir(
    allocator: Allocator,
    model_dir: []const u8,
    raw_ngram_table: ?[]const u8,
    from_env: bool,
) Allocator.Error!?[]u8 {
    if (from_env) {
        const raw = raw_ngram_table orelse return null;
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len == 0) return null;
        return try allocator.dupe(u8, trimmed);
    }
    return resolveDraftModelDir(allocator, model_dir, raw_ngram_table);
}

/// The folder that holds `model_dir`, as the user wrote it. The link itself has neighbours, not its
/// target. Only a path that ends in `.` or `..` needs the real path.
fn parentPath(allocator: Allocator, model_dir: []const u8) Error![]u8 {
    const leaf = std.fs.path.basename(model_dir);
    if (leaf.len == 0 or std.mem.eql(u8, leaf, ".") or std.mem.eql(u8, leaf, "..")) {
        const real = fsopen.canonicalPath(allocator, model_dir) catch |err| switch (err) {
            error.PathTooLong => return report(model_dir, "", error.Io),
            else => |e| return report(model_dir, "", e),
        };
        defer allocator.free(real);
        return allocator.dupe(u8, std.fs.path.dirname(real) orelse "/");
    }
    return allocator.dupe(u8, std.fs.path.dirname(model_dir) orelse ".");
}

/// Reads a file that the operator named with a full path, for example in an environment variable.
pub fn readOperatorFile(allocator: Allocator, path: []const u8, max_bytes: usize) Error![]u8 {
    return fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .typed, .max_bytes = max_bytes }) catch |err| {
        if (err == error.NotFound) std.log.warn("qwen4: '{s}' does not exist", .{path});
        return report(path, "", err);
    };
}

/// Reads an optional sibling override file without logging a warning when absent.
pub fn readOptionalOperatorFile(allocator: Allocator, path: []const u8, max_bytes: usize) Error!?[]u8 {
    return fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .typed, .max_bytes = max_bytes }) catch |err| {
        if (err == error.NotFound) return null;
        return report(path, "", err);
    };
}

/// Forwards `MSLGT001` prompt-logits dump operations to `quickengine_abi.logits_dump`,
/// the single owner of the `MSLGT001` format and its `fsopen` file I/O (#64, #78).
pub fn validatePromptLogitsDumpPath(allocator: Allocator, path: []const u8) !void {
    return logits_dump.validatePath(allocator, path);
}

pub fn promptLogitsDumpSize(allocator: Allocator, path: []const u8) !u64 {
    return logits_dump.currentSize(allocator, path);
}

pub fn appendPromptLogitsDumpRows(
    allocator: Allocator,
    path: []const u8,
    rows: u32,
    vocab: u32,
    logits_f32: []const f32,
) !void {
    return logits_dump.appendRows(allocator, path, rows, vocab, logits_f32);
}

pub fn truncatePromptLogitsDump(allocator: Allocator, path: []const u8, size: u64) !void {
    return logits_dump.truncateTo(allocator, path, size);
}

pub fn readPromptLogitsDumpAlloc(allocator: Allocator, path: []const u8, max_bytes: usize) !logits_dump.LoadedDump {
    return logits_dump.readAllAlloc(allocator, path, max_bytes);
}

test "pack_fs: resolveNgramTableDir keeps env paths CWD-relative and resolves recipe paths against model_dir" {
    const a = std.testing.allocator;
    const model_dir = "/srv/models/Qwen4-35B-A3B-HINT8-E4-P4";

    try std.testing.expectEqual(@as(?[]u8, null), try resolveNgramTableDir(a, model_dir, null, false));
    try std.testing.expectEqual(@as(?[]u8, null), try resolveNgramTableDir(a, model_dir, "   ", false));
    try std.testing.expectEqual(@as(?[]u8, null), try resolveNgramTableDir(a, model_dir, null, true));
    try std.testing.expectEqual(@as(?[]u8, null), try resolveNgramTableDir(a, model_dir, " \t ", true));

    const env_rel = (try resolveNgramTableDir(a, model_dir, " .zig-cache/test-ngram ", true)).?;
    defer a.free(env_rel);
    try std.testing.expectEqualStrings(".zig-cache/test-ngram", env_rel);

    const env_abs = (try resolveNgramTableDir(a, model_dir, "/data/tables/ngram", true)).?;
    defer a.free(env_abs);
    try std.testing.expectEqualStrings("/data/tables/ngram", env_abs);

    const rec_rel = (try resolveNgramTableDir(a, model_dir, ".zig-cache/test-ngram", false)).?;
    defer a.free(rec_rel);
    try std.testing.expectEqualStrings("/srv/models/Qwen4-35B-A3B-HINT8-E4-P4/.zig-cache/test-ngram", rec_rel);

    const rec_sib = (try resolveNgramTableDir(a, model_dir, "../Qwen4-35B-A3B-NGRAM-HINT4", false)).?;
    defer a.free(rec_sib);
    try std.testing.expectEqualStrings("/srv/models/Qwen4-35B-A3B-NGRAM-HINT4", rec_sib);

    const rec_abs = (try resolveNgramTableDir(a, model_dir, "/data/tables/ngram", false)).?;
    defer a.free(rec_abs);
    try std.testing.expectEqualStrings("/data/tables/ngram", rec_abs);
}
