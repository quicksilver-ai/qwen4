// SPDX-License-Identifier: Apache-2.0
//! Shared by the GPU tests of HINT8 and oQ4e: the MTP drafter must know the same after a prompt, however
//! many rows one observe pass takes (#145, item 4b).

const std = @import("std");
const qwen4 = @import("qwen4");

const testing = std.testing;
const MIN_ROWS = qwen4.drafter_mtp.MIN_OBSERVE_ROWS;

pub const Compare = enum {
    /// The kernels of the pack give the same bits for every number of rows.
    same_bits,
    /// The affine kernels of oQ4e split a sum over K into 1, 2 or 4 parts, as stock MLX does, and the number
    /// depends on the rows and on the GPU. Another split can round a BF16 result to its neighbour.
    rounding,
};

/// Largest difference that `.rounding` allows, as a part of the largest value in the same vector (one key or
/// value of one head, or one pooled key). A step between BF16 neighbours is at most 2^-7 of the value. Two of
/// them: one from rounding the stored value itself, and one from inputs that were rounded the other way.
const ROUNDING_BOUND: f32 = 2.0 * (1.0 / 128.0);

const Buffer = struct { name: []const u8, bytes: []u8, vector: usize };

const Difference = struct {
    values: usize = 0,
    /// Largest difference in a vector, divided by the largest value of that vector.
    worst: f32 = 0,

    fn of(got: []const u8, want: []const u8, vector: usize) Difference {
        const g = std.mem.bytesAsSlice(u16, got);
        const w = std.mem.bytesAsSlice(u16, want);
        var out: Difference = .{};
        var at: usize = 0;
        while (at < w.len) : (at += vector) {
            var largest: f32 = 0;
            var diff: f32 = 0;
            for (g[at..][0..vector], w[at..][0..vector]) |a, b| {
                largest = @max(largest, @abs(toF32(b)));
                if (a == b) continue;
                out.values += 1;
                const d = @abs(toF32(a) - toF32(b));
                // A value that is not finite must fail, and a comparison with NaN is always false.
                diff = if (std.math.isFinite(d)) @max(diff, d) else std.math.inf(f32);
            }
            if (diff > 0) out.worst = @max(out.worst, diff / largest);
        }
        return out;
    }

    fn toF32(bits: u16) f32 {
        return @bitCast(@as(u32, bits) << 16);
    }
};

/// Reads `prompt` with passes of 256 rows and with the size that the plan chose, and compares the drafter's state
/// and its drafts. A third run with one wrong prompt token shows that the comparison sees a real error.
/// `label` names the pack in the output.
pub fn expectSameState(
    alloc: std.mem.Allocator,
    exec: *qwen4.metal_executor.MetalExecutor,
    ple: ?*const qwen4.ple_hash.NgramHash,
    prompt: []const u32,
    compare: Compare,
    label: []const u8,
) !void {
    const st = &exec.slot_states[0].mtp.?;
    const planned_rows = st.observe_rows;
    // Otherwise this test would compare 256 with 256.
    try testing.expect(planned_rows > MIN_ROWS);
    defer st.observe_rows = planned_rows;

    const buffers = [_]Buffer{
        .{ .name = "k_cache", .bytes = st.k_cache.hostSlice(u8).?, .vector = exec.cfg.head_dim },
        .{ .name = "v_cache", .bytes = st.v_cache.hostSlice(u8).?, .vector = exec.cfg.head_dim },
        .{ .name = "qsa_k_pool", .bytes = st.qsa_k_pool.hostSlice(u8).?, .vector = exec.cfg.qsa.head_dim },
        .{ .name = "qsa_k_raw_tail", .bytes = st.qsa_k_raw_tail.hostSlice(u8).?, .vector = exec.cfg.qsa.head_dim },
        .{ .name = "last_stream", .bytes = st.last_stream.hostSlice(u8).?, .vector = exec.cfg.hidden_size },
    };
    var want: [buffers.len][]u8 = undefined;
    var n_want: usize = 0;
    defer for (want[0..n_want]) |w| alloc.free(w);
    var want_cursor = st.cursorState();
    var want_drafts: [4]u32 = @splat(0);
    var want_n: u32 = 0;

    const wrong_prompt = try alloc.dupe(u32, prompt);
    defer alloc.free(wrong_prompt);
    wrong_prompt[prompt.len / 3] ^= 1;

    const compiled = exec.ctx.dev.runtimeCompileCount();
    const runs = [_]struct { rows: u32, tokens: []const u32, control: bool = false }{
        .{ .rows = MIN_ROWS, .tokens = prompt },
        .{ .rows = planned_rows, .tokens = prompt },
        .{ .rows = planned_rows, .tokens = wrong_prompt, .control = true },
    };
    for (runs, 0..) |r, run| {
        st.observe_rows = r.rows;
        exec.resetSlotState(0);
        for (buffers) |b| @memset(b.bytes, 0);
        st.chained_scratch_high_water = 0;
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, r.tokens, .prefill, true, ple, &tel);
        try testing.expect(st.chained_scratch_high_water <= exec.planned_drafter_chained_scratch);

        if (run == 0) {
            want_cursor = st.cursorState();
            for (buffers) |b| {
                want[n_want] = try alloc.dupe(u8, b.bytes);
                n_want += 1;
            }
            want_n = try exec.draftStep(0, 42, want_drafts.len, &want_drafts);
            try testing.expect(want_n > 0);
            continue;
        }

        try testing.expectEqual(want_cursor, st.cursorState());
        var values: usize = 0;
        var worst: f32 = 0;
        for (buffers, want) |b, w| {
            const d: Difference = .of(b.bytes, w, b.vector);
            std.debug.print("[mtp observe] {s}{s}: {d} rows against {d}: {s}: {d} of {d} values differ, largest {d:.5} of its vector (bound {d:.5})\n", .{
                label, if (r.control) " control, one wrong token" else "", r.rows, MIN_ROWS, b.name, d.values, b.bytes.len / 2, d.worst, ROUNDING_BOUND,
            });
            values += d.values;
            worst = @max(worst, d.worst);
        }
        if (r.control) {
            try testing.expect(worst > 4 * ROUNDING_BOUND);
            continue;
        }
        switch (compare) {
            .same_bits => try testing.expectEqual(@as(usize, 0), values),
            .rounding => try testing.expect(worst <= ROUNDING_BOUND),
        }
        var drafts: [4]u32 = @splat(0);
        try testing.expectEqual(want_n, try exec.draftStep(0, 42, drafts.len, &drafts));
        try testing.expectEqual(want_drafts, drafts);
    }
    try testing.expectEqual(compiled, exec.ctx.dev.runtimeCompileCount());
}
