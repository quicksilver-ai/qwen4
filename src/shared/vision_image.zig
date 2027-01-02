// SPDX-License-Identifier: Apache-2.0
//! From the pixels of an image to the patches of the vision encoder (#504). Port of `Qwen3VLImageProcessor` of MLX-VLM
//! (`models/qwen3_vl/processing_qwen3_vl.py`, MIT) and of the 8-bit bicubic resize of Pillow (`Resample.c`, MIT-CMU),
//! which it calls. See THIRD-PARTY-VISION.txt.

const std = @import("std");
const Allocator = std.mem.Allocator;
const config_refusal = @import("config_refusal.zig");
const Refusal = @import("metal_weights.zig").Refusal;
const VisionConfig = @import("vision_weights.zig").VisionConfig;

pub const Size = struct { width: u32, height: u32 };

/// What the config of the pack says about images.
pub const ImageRule = struct {
    patch_size: u32,
    temporal_patch_size: u32,
    merge_size: u32,
    min_pixels: u64,
    max_pixels: u64,
    mean: [3]f32,
    std_dev: [3]f32,

    const MAX_ASPECT = 200;
    const RESCALE: f32 = 1.0 / 255.0;

    /// Reads `preprocessor_config.json`. Its patches must be those of `encoder`.
    pub fn parseFromJson(allocator: Allocator, json_bytes: []const u8, encoder: VisionConfig, refusal: *Refusal) config_refusal.Error!ImageRule {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const root = try config_refusal.parseFile(arena.allocator(), "preprocessor_config.json", json_bytes, refusal);

        var rule: ImageRule = undefined;
        inline for (.{ "patch_size", "temporal_patch_size", "merge_size" }, .{ "patch_size", "temporal_patch_size", "spatial_merge_size" }) |key, in_encoder| {
            const want = @field(encoder, in_encoder);
            const v = try root.number(u32, key) orelse return root.refuseKey(key, .missing, "{d}, as in vision_config", .{want});
            if (v != want) return root.refuseKey(key, .{ .int = v }, "{d}, as in vision_config", .{want});
            @field(rule, key) = v;
        }

        const size = try root.object("size") orelse return root.refuseKey("size", .missing, "an object with shortest_edge and longest_edge", .{});
        // Despite their names, both are numbers of pixels.
        const least = try size.number(u32, "shortest_edge") orelse return size.refuseKey("shortest_edge", .missing, "a number of pixels", .{});
        const most = try size.number(u32, "longest_edge") orelse return size.refuseKey("longest_edge", .missing, "a number of pixels", .{});
        if (least == 0) return size.refuseKey("shortest_edge", .{ .int = least }, "above 0", .{});
        if (most < least) return size.refuseKey("longest_edge", .{ .int = most }, "at least shortest_edge ({d})", .{least});
        rule.min_pixels = least;
        rule.max_pixels = most;

        inline for (.{ "image_mean", "image_std" }, .{ "mean", "std_dev" }) |key, field| {
            const list = try root.list(key) orelse return root.refuseKey(key, .missing, "a list of 3 numbers", .{});
            if (list.len != 3) return root.refuseKey(key, .{ .list = list.len }, "a list of 3 numbers", .{});
            for (list, 0..) |item, i| {
                const v: f32 = switch (item) {
                    .float => |f| @floatCast(f),
                    .integer => |n| @floatFromInt(n),
                    else => return root.refuseEntry(key, i, .{ .json = item }, "a number", .{}),
                };
                if (!std.math.isFinite(v) or (comptime std.mem.eql(u8, key, "image_std")) and v <= 0)
                    return root.refuseEntry(key, i, .{ .json = item }, "a 32-bit float, above 0 for image_std", .{});
                @field(rule, field)[i] = v;
            }
        }

        for ([_][]const u8{ "do_resize", "do_rescale", "do_normalize" }) |key| {
            if (try root.boolean(key) == false) return root.refuseKey(key, .{ .json = .{ .bool = false } }, "true", .{});
        }
        if (try root.number(u32, "resample")) |filter| if (filter != 3)
            return root.refuseKey("resample", .{ .int = filter }, "3, the bicubic filter", .{});
        if (try root.number(f32, "rescale_factor")) |factor| if (factor != RESCALE)
            return root.refuseKey("rescale_factor", .{ .float32 = factor }, "1/255", .{});
        return rule;
    }

    /// The size to which an image is resized, null if it has no pixels or one side is over 200 times the other.
    pub fn fit(self: ImageRule, image: Size) ?Size {
        const long = @max(image.width, image.height);
        const short = @min(image.width, image.height);
        if (short == 0 or long > @as(u64, short) * MAX_ASPECT) return null;

        const unit = self.patch_size * self.merge_size;
        const w = nearestMultiple(image.width, unit);
        const h = nearestMultiple(image.height, unit);
        const fitted_pixels = @as(u128, w) * h;
        const pixels: f64 = @floatFromInt(@as(u64, image.width) * image.height);
        if (fitted_pixels > self.max_pixels) {
            const shrink = @sqrt(pixels / @as(f64, @floatFromInt(self.max_pixels)));
            return .{
                .width = @max(unit, unit * units(@floor(asFloat(image.width) / shrink / asFloat(unit)))),
                .height = @max(unit, unit * units(@floor(asFloat(image.height) / shrink / asFloat(unit)))),
            };
        }
        if (fitted_pixels < self.min_pixels) {
            const grow = @sqrt(@as(f64, @floatFromInt(self.min_pixels)) / pixels);
            return .{
                .width = unit * units(@ceil(asFloat(image.width) * grow / asFloat(unit))),
                .height = unit * units(@ceil(asFloat(image.height) * grow / asFloat(unit))),
            };
        }
        return .{ .width = @intCast(w), .height = @intCast(h) };
    }

    pub fn patchCount(self: ImageRule, fitted: Size) usize {
        return @as(usize, fitted.width / self.patch_size) * (fitted.height / self.patch_size);
    }

    /// The rows that the image takes in the prompt.
    pub fn rowCount(self: ImageRule, fitted: Size) usize {
        return self.patchCount(fitted) / (self.merge_size * self.merge_size);
    }

    pub fn patchLen(self: ImageRule) usize {
        return 3 * @as(usize, self.temporal_patch_size) * self.patch_size * self.patch_size;
    }

    /// Fills `out` with the patches of `rgb`, which has the size `fitted`. Patches that are merged later are neighbours.
    /// One patch is `[colour, time, y, x]`; an image is the same at every time.
    pub fn writePatches(self: ImageRule, rgb: []const u8, fitted: Size, out: []f32) void {
        std.debug.assert(rgb.len == @as(usize, fitted.width) * fitted.height * 3);
        std.debug.assert(out.len == self.patchCount(fitted) * self.patchLen());
        var values: [3][256]f32 = undefined;
        for (&values, self.mean, self.std_dev) |*of_colour, mean, dev| {
            for (of_colour, 0..) |*v, byte| v.* = (@as(f32, @floatFromInt(byte)) * RESCALE - mean) / dev;
        }

        const side: usize = self.patch_size;
        const merge: usize = self.merge_size;
        const block = side * merge;
        var at: usize = 0;
        for (0..fitted.height / block) |block_y| for (0..fitted.width / block) |block_x| {
            for (0..merge) |patch_y| for (0..merge) |patch_x| {
                const top = block_y * block + patch_y * side;
                const left = block_x * block + patch_x * side;
                for (0..3) |colour| for (0..self.temporal_patch_size) |_| for (top..top + side) |y| {
                    for (left..left + side) |x| {
                        out[at] = values[colour][rgb[(y * fitted.width + x) * 3 + colour]];
                        at += 1;
                    }
                };
            };
        };
    }
};

/// The rows of one image in a prompt. `rows_y` and `rows_x` count merged patches.
pub const Span = struct {
    at: u32,
    rows_y: u32,
    rows_x: u32,

    fn len(self: Span) u32 {
        return self.rows_y * self.rows_x;
    }
};

/// Time, y and x of a row, for the angles of the text model. In text all three are the same.
pub const Position = [3]u32;

/// Port of `get_rope_index` of MLX-VLM (`models/qwen3_vl/language.py`, MIT) for images. Fills the positions of the rows
/// from `first` on. An image takes as many positions as its longer side has rows, so the text after it has lower
/// positions than its index. `images` are in the order of the prompt and do not overlap.
pub fn fillPositions(images: []const Span, first: u32, out: []Position) void {
    var row = first;
    var saved: u32 = 0;
    var next: usize = 0;
    for (out) |*position| {
        while (next < images.len and row >= images[next].at + images[next].len()) : (next += 1) saved += savedBy(images[next]);
        position.* = if (next < images.len and row >= images[next].at) inside: {
            const image = images[next];
            const start = image.at - saved;
            const n = row - image.at;
            break :inside .{ start, start + n / image.rows_x, start + n % image.rows_x };
        } else @splat(row - saved);
        row += 1;
    }
}

/// How far the position of the text after all `images` is below its index.
pub fn positionsSaved(images: []const Span) u32 {
    var saved: u32 = 0;
    for (images) |image| saved += savedBy(image);
    return saved;
}

fn savedBy(image: Span) u32 {
    return image.len() - @max(image.rows_y, image.rows_x);
}

fn asFloat(n: u32) f64 {
    return @floatFromInt(n);
}

fn units(n: f64) u32 {
    return @intFromFloat(n);
}

/// The multiple of `unit` nearest to `n`. In the middle, the even one, as `round` of Python does.
fn nearestMultiple(n: u32, unit: u32) u64 {
    const below = n / unit;
    const twice_rest = @as(u64, n % unit) * 2;
    const up = twice_rest > unit or (twice_rest == unit and below % 2 == 1);
    return @as(u64, below + @intFromBool(up)) * unit;
}

/// Resizes an RGB image, first along x and then along y. The caller owns the result.
pub fn resize(allocator: Allocator, rgb: []const u8, from: Size, to: Size) error{OutOfMemory}![]u8 {
    std.debug.assert(rgb.len == @as(usize, from.width) * from.height * 3);
    const wide = try allocator.alloc(u8, @as(usize, to.width) * from.height * 3);
    defer allocator.free(wide);
    {
        var filter = try Filter.init(allocator, from.width, to.width);
        defer filter.deinit(allocator);
        for (0..from.height) |y| filter.apply(rgb[y * from.width * 3 ..], 3, wide[y * to.width * 3 ..], 3);
    }
    const out = try allocator.alloc(u8, @as(usize, to.width) * to.height * 3);
    errdefer allocator.free(out);
    var filter = try Filter.init(allocator, from.height, to.height);
    defer filter.deinit(allocator);
    const stride = @as(usize, to.width) * 3;
    for (0..to.width) |x| filter.apply(wide[x * 3 ..], stride, out[x * 3 ..], stride);
    return out;
}

/// The weights of one direction, in fixed point.
const Filter = struct {
    inputs: []Inputs,
    weights: []i32,

    /// What one output pixel takes from the input.
    const Inputs = struct { first: usize, weights: []const i32 };
    const BITS = 32 - 8 - 2;

    fn init(allocator: Allocator, from: u32, to: u32) error{OutOfMemory}!Filter {
        const scale = asFloat(from) / asFloat(to);
        const stretch = @max(scale, 1.0);
        const support = 2.0 * stretch;
        const most = @as(usize, units(@ceil(support))) * 2 + 1;

        const inputs = try allocator.alloc(Inputs, to);
        errdefer allocator.free(inputs);
        const weights = try allocator.alloc(i32, most * to);
        errdefer allocator.free(weights);
        const exact = try allocator.alloc(f64, most);
        defer allocator.free(exact);

        for (inputs, 0..) |*input, i| {
            const centre = (@as(f64, @floatFromInt(i)) + 0.5) * scale;
            const first = units(@max(0.0, centre - support + 0.5));
            const end = @min(from, units(centre + support + 0.5));
            const own = exact[0 .. end - first];
            var sum: f64 = 0;
            for (own, 0..) |*w, k| {
                w.* = bicubic((@as(f64, @floatFromInt(first + k)) - centre + 0.5) * (1.0 / stretch));
                sum += w.*;
            }
            const fixed = weights[i * most ..][0..own.len];
            for (fixed, own) |*f, w| {
                const scaled = w / sum * (1 << BITS);
                f.* = @intFromFloat(if (scaled < 0) scaled - 0.5 else scaled + 0.5);
            }
            input.* = .{ .first = first, .weights = fixed };
        }
        return .{ .inputs = inputs, .weights = weights };
    }

    fn deinit(self: *Filter, allocator: Allocator) void {
        allocator.free(self.weights);
        allocator.free(self.inputs);
    }

    /// Filters one line of pixels. The pixels of `src` and of `dst` are this many bytes apart.
    fn apply(self: *const Filter, src: []const u8, src_step: usize, dst: []u8, dst_step: usize) void {
        for (self.inputs, 0..) |input, i| {
            for (0..3) |colour| {
                var sum: i64 = 1 << (BITS - 1);
                for (input.weights, input.first..) |w, k| sum += @as(i64, w) * src[k * src_step + colour];
                dst[i * dst_step + colour] = @intCast(std.math.clamp(sum >> BITS, 0, 255));
            }
        }
    }
};

fn bicubic(distance: f64) f64 {
    const a = -0.5;
    const x = @abs(distance);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}
