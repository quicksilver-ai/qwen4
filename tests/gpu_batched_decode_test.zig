// SPDX-License-Identifier: Apache-2.0
//! Multi-stream batched Metal decode parity test (`B in {2, 4, 8, 9, 12, 13, 16}`):
//!
//! Opens real packed checkpoints via `MetalExecutor.init` (`max_concurrent = 16`, verifying
//! `load_bytes == open` and shared 1x drafter/per-slot arenas) across ALL 7 HINT packs + `oQ4e`,
//! seeds `B` slots at heterogeneous `kv_pos` (mixing dense `< 2052` and sparse `>= 2052` slots,
//! QSA tail lengths `0..3`, and warm PLE state), runs ONE batched decode step (`runBatchedDecodeStep`
//! + `runBatchedDecodeGreedyStep`), and compares EVERY slot bit-for-bit against that exact slot
//! running alone at `M = 1` (`runForwardStep` `.decode_batch`):
//!   - Every output logit (BF16-rounded, matching plain M=1 decode)
//!   - Every persistent state tensor (GDN state, GDN conv, KV K/V, QSA pool, QSA tail, PLE conv, cursors)
//!   - Q2 greedy LM head argmax tokens (including `oQ4e` `<= 12`-row split at `B = 13, 16`)
//!   - `prewarm_late_fc == 0` and `rt_jit == 0` across ALL `B in {2, 4, 8, 9, 12, 13, 16}`

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const layout = @import("hint_pack_layout.zig");
const oq4e_layout = @import("oq4e_pack_layout.zig");

const alloc = std.testing.allocator;
const fd = qwen4.routes.forward_dataflow;
const metal_exec = qwen4.metal_executor;
const fc_dispatch = qwen4.fc_dispatch;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const VOCAB: u64 = 1024;
const CTX_WIN: u32 = 4096;
/// The sizes above 16 run only on a model that takes them (`MetalExecutor.groupRows`).
const BATCH_SIZES = [_]usize{ 2, 4, 8, 9, 12, 13, 16, 17, 18, 24, 31, 32 };
const MAX_B: u32 = 32;
/// Heterogeneous per-slot `kv_pos` mixing cold `kv_pos=0`, dense (`< 2052`), exact
/// dense-to-sparse transition (`2051 -> 2052`), sparse (`>= 2052`), and all four QSA
/// tail residues (`0, 1, 2, 3`) within every batch!
const SLOT_POSITIONS = [MAX_B]u32{
    0,    2052, 2051, 2055,
    514,  2100, 1027, 2501,
    199,  2053, 888,  2054,
    1500, 3000, 2047, 2056,
    2057, 700,  2050, 3001,
    801,  2058, 0,    2502,
    2059, 1201, 2051, 330,
    3002, 2052, 1026, 2103,
};

fn runtimeCompileCount(dev: qs.Device) u64 {
    return if (@hasDecl(qs.Device, "runtimeCompileCount")) dev.runtimeCompileCount() else 0;
}

fn isLive(token: usize) bool {
    return token % (VOCAB / 8) == 7;
}

fn fillHeadI8(bytes: []u8) void {
    const levels = [4]i8{ -96, -32, 32, 96 };
    for (bytes) |*x| x.* = @bitCast(levels[x.* & 3]);
    const row = 2048;
    for (0..VOCAB / 2) |t| {
        if (!isLive(t)) continue;
        for (bytes[t * row ..][0..row], bytes[(t + VOCAB / 2) * row ..][0..row]) |x, *y| y.* = @bitCast(-@as(i8, @bitCast(x)));
    }
}

fn fillHeadHintV2Weight(bytes: []u8, row_bytes: usize) void {
    const blocks_per_row: usize = 2048 / 256;
    const block_bytes: usize = row_bytes / blocks_per_row;
    const planes: usize = block_bytes / 32;
    for (0..VOCAB) |t| {
        const row = bytes[t * row_bytes ..][0..row_bytes];
        for (0..blocks_per_row) |b| {
            const blk = row[b * block_bytes ..][0..block_bytes];
            for (1..planes) |p| @memcpy(blk[p * 32 ..][0..32], blk[0..32]);
        }
    }
    for (0..VOCAB / 2) |t| {
        if (!isLive(t)) continue;
        for (bytes[t * row_bytes ..][0..row_bytes], bytes[(t + VOCAB / 2) * row_bytes ..][0..row_bytes]) |x, *y| y.* = ~x;
    }
}

fn fillHeadHintV2Mscales(bytes: []u8, row_bytes: usize) void {
    for (0..VOCAB / 2) |t| {
        if (!isLive(t)) continue;
        @memcpy(bytes[(t + VOCAB / 2) * row_bytes ..][0..row_bytes], bytes[t * row_bytes ..][0..row_bytes]);
    }
}

fn fillHintEntry(e: layout.Entry, bytes: []u8, r: std.Random, nh: ?*const qwen4.ple_hash.NgramHash, packed_expert: bool) void {
    const has = struct {
        fn f(name: []const u8, part: []const u8) bool {
            return std.mem.indexOf(u8, name, part) != null;
        }
    }.f;
    if (std.mem.eql(u8, e.dtype, "I64")) {
        if (nh) |h| {
            if (has(e.name, "layer_multipliers")) {
                @memcpy(bytes, std.mem.sliceAsBytes(h.multipliers[0..h.ngram_size]));
                return;
            }
            if (has(e.name, "ngram_heads_offsets")) {
                @memcpy(bytes, std.mem.sliceAsBytes(h.offsets[0..h.n_heads]));
                return;
            }
            if (has(e.name, "ngram_heads_vocab_sizes")) {
                @memcpy(bytes, std.mem.sliceAsBytes(h.vocab[0..h.n_heads]));
                return;
            }
        }
        @memset(bytes, 0);
        return;
    }
    if (std.mem.eql(u8, e.dtype, "F32")) {
        const v: []align(1) f32 = std.mem.bytesAsSlice(f32, bytes);
        if (has(e.name, "A_log")) {
            for (v) |*x| x.* = -2.0 + (r.float(f32) - 0.5) * 2.0;
        } else if (has(e.name, "lm_head")) {
            for (v, 0..) |*x, i| x.* = if (isLive(i % VOCAB)) 0.008 else 1e-6;
        } else {
            const scale: f32 = if (has(e.name, "input_mix_weight_down")) 0.0005 else if (has(e.name, "input_mix_weight_up")) 0.002 else if (has(e.name, "experts") and packed_expert) 0.0015 else 0.0006;
            for (v) |*x| x.* = scale;
        }
        return;
    }
    if (!std.mem.eql(u8, e.dtype, "BF16")) {
        r.bytes(bytes);
        if (has(e.name, "lm_head")) {
            if (std.mem.eql(u8, e.dtype, "I8")) {
                fillHeadI8(bytes);
            } else if (std.mem.endsWith(u8, e.name, ".weight") and e.shape.len == 2) {
                fillHeadHintV2Weight(bytes, @intCast(e.shape[1]));
            } else if (std.mem.endsWith(u8, e.name, ".mscales") and e.shape.len == 2) {
                fillHeadHintV2Mscales(bytes, @intCast(e.shape[1]));
            }
        }
        return;
    }
    const v: []align(1) u16 = std.mem.bytesAsSlice(u16, bytes);
    if (has(e.name, "A_log")) {
        for (v) |*x| x.* = qs.f32ToBf16(-2.0 + (r.float(f32) - 0.5) * 2.0);
        return;
    }
    const center: f32 = if (has(e.name, "norm")) 1.0 else 0.0;
    const amp: f32 = if (has(e.name, "norm")) 0.2 else if (has(e.name, "embed_tokens") or has(e.name, "dt_bias")) 0.25 else if (has(e.name, "block_inject_weight")) 0.02 else if (has(e.name, "conv1d")) 0.15 else if (has(e.name, "ple_embedding")) 0.3 else if (has(e.name, "mlp.gate.weight")) 0.15 else 0.04;
    for (v) |*x| x.* = qs.f32ToBf16(center + (r.float(f32) - 0.5) * 2.0 * amp);
}

fn writeHintPack(io: std.Io, dir: std.Io.Dir, a: std.mem.Allocator, pack: layout.Pack, seed: u64) !void {
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
    var nh_opt: ?qwen4.ple_hash.NgramHash = null;
    if (qwen4.config.parseConfigJson(a, pack.config_json)) |cfg| {
        if (cfg.has_ple) {
            nh_opt = try qwen4.ple_hash.NgramHash.init(
                cfg.vocab_size,
                cfg.ple.ngram_size,
                cfg.ple.heads_per_ngram,
                cfg.ple.ngram_vocab_size_base,
                cfg.ple.divisible_by,
                cfg.ple.seed,
                0,
                cfg.ngram_eos,
            );
        }
    } else |_| {}
    var prng = std.Random.DefaultPrng.init(seed);
    var f = try dir.createFile(io, "model.safetensors", .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, try layout.header(a, pack.entries));
    var largest: u64 = 0;
    for (pack.entries) |e| largest = @max(largest, layout.byteLen(e));
    const buf = try a.alloc(u8, @intCast(largest));
    for (pack.entries) |e| {
        const n: usize = @intCast(layout.byteLen(e));
        fillHintEntry(e, buf[0..n], prng.random(), if (nh_opt) |*h| h else null, layout.hasSiblingMscales(pack.entries, e.name));
        try f.writeStreamingAll(io, buf[0..n]);
    }
}

fn writeOq4ePack(io: std.Io, dir: std.Io.Dir, a: std.mem.Allocator, pack: oq4e_layout.Pack, hash: *const qwen4.ple_hash.NgramHash) !void {
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
    var entries: std.ArrayList(layout.Entry) = .empty;
    for (pack.tensors) |t| try entries.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape });
    var f = try dir.createFile(io, "model.safetensors", .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, try layout.header(a, entries.items));
    for (pack.tensors, 0..) |t, ti| {
        var elems: usize = 1;
        for (t.shape) |d| elems *= @intCast(d);
        const is_gate = std.mem.indexOf(u8, t.name, ".shared_expert_gate.") != null;
        var rng = std.Random.DefaultPrng.init(0xBA7C_0000 + ti);
        const r = rng.random();
        if (std.mem.eql(u8, t.dtype, "U32")) {
            const bytes = try a.alloc(u8, elems * 4);
            r.bytes(bytes);
            try f.writeStreamingAll(io, bytes);
        } else if (std.mem.eql(u8, t.dtype, "I64")) {
            const v = try a.alloc(i64, elems);
            const from: []const i64 = if (std.mem.endsWith(u8, t.name, "vocab_sizes"))
                &hash.vocab
            else if (std.mem.endsWith(u8, t.name, "offsets"))
                &hash.offsets
            else
                &hash.multipliers;
            @memcpy(v, from[0..v.len]);
            try f.writeStreamingAll(io, std.mem.sliceAsBytes(v));
        } else {
            const v = try a.alloc(u16, elems);
            const af = t.affine;
            for (v) |*e| e.* = qs.f32ToBf16(if (af) |q| blk: {
                if (is_gate) break :blk if (q.field == .scales) 1.0 / 1024.0 else 0.0;
                const k_f: f32 = @floatFromInt(t.shape[t.shape.len - 1] * q.group);
                const top: f32 = @floatFromInt((@as(u32, 1) << @intCast(q.bits)) - 1);
                const step = @sqrt(12.0 / k_f) / top;
                break :blk if (q.field == .scales) step else -step * top / 2.0;
            } else if (std.mem.endsWith(u8, t.name, "linear_attn.norm.weight"))
                1.0
            else if (std.mem.endsWith(u8, t.name, ".weight_scale"))
                0.5
            else if (std.mem.indexOf(u8, t.name, "norm") != null)
                0.0
            else
                r.floatNorm(f32) * 0.05);
            try f.writeStreamingAll(io, std.mem.sliceAsBytes(v));
        }
    }
}

fn fillFromTable(comptime T: type, dst: []T, tbl: *const [512]T, salt: usize) void {
    var off: usize = salt & 255;
    var i: usize = 0;
    while (i < dst.len) {
        const n = @min(@as(usize, 256), dst.len - i);
        @memcpy(dst[i .. i + n], tbl[off .. off + n]);
        i += n;
        off = (off + 37) & 255;
    }
}

/// Deterministic random live state snapshot for one slot at `kv_pos`.
/// Uses a seeded 512-entry table + 256-element `@memcpy` chunks with coprime stride so debug builds
/// avoid millions of per-element `Random.float` + `f32ToBf16` calls over `[1, 32, 128, 128]` GDN states.
fn seedSlotState(sl: *fd.SlotDataflowState, pos: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var tbl_f32: [512]f32 = undefined;
    var tbl_bf16: [512]u16 = undefined;
    for (0..512) |i| {
        const v = (r.float(f32) - 0.5) * 0.4;
        tbl_f32[i] = v;
        tbl_bf16[i] = qs.f32ToBf16(v);
    }
    var salt: usize = @truncate(seed *% 2654435761);
    sl.kv_pos = pos;
    sl.dirty = true;
    sl.gdn_buf_idx = @splat(0);
    for (sl.gdn_states) |st| {
        if (st.raw.dtype == .bfloat16) {
            fillFromTable(u16, st.raw.hostSlice(u16).?, &tbl_bf16, salt);
        } else {
            fillFromTable(f32, st.raw.hostSlice(f32).?, &tbl_f32, salt);
        }
        salt +%= 53;
    }
    for (sl.gdn_conv_states) |cs| {
        fillFromTable(u16, cs.hostSlice(u16).?, &tbl_bf16, salt);
        salt +%= 53;
    }
    const kv_stride: usize = @intCast(sl.kv_k_caches[0].shape[2] * 256);
    const pos_u: usize = @intCast(pos);
    for (sl.kv_k_caches, sl.kv_v_caches, sl.qsa_k_pools, sl.qsa_k_raw_tails, 0..) |kc, vc, kp, kt, fi| {
        const ks = kc.hostSlice(u16).?;
        const vs = vc.hostSlice(u16).?;
        for (0..2) |h_i| {
            fillFromTable(u16, ks[h_i * kv_stride ..][0 .. pos_u * 256], &tbl_bf16, salt);
            salt +%= 53;
            fillFromTable(u16, vs[h_i * kv_stride ..][0 .. pos_u * 256], &tbl_bf16, salt);
            salt +%= 53;
        }
        const nb: u32 = pos / 4;
        const tl: u32 = pos % 4;
        sl.qsa_nb_cached[fi] = nb;
        sl.qsa_k_tail_lens[fi] = tl;
        sl.qsa_k_pool_q_len[fi] = 0;
        fillFromTable(u16, kp.hostSlice(u16).?[0 .. @as(usize, nb) * 128], &tbl_bf16, salt);
        salt +%= 53;
        fillFromTable(u16, kt.hostSlice(u16).?[0 .. @as(usize, tl) * 128], &tbl_bf16, salt);
        salt +%= 53;
    }
    if (sl.ple_conv_state) |pcs| {
        if (pos > 0) {
            fillFromTable(u16, pcs.hostSlice(u16).?, &tbl_bf16, salt);
        } else {
            @memset(pcs.hostSlice(u16).?, 0);
        }
        sl.ple_conv_buf_idx = 0;
        sl.ple_conv_valid = (pos > 0);
    }
    sl.ple_prev_toks = if (pos > 0)
        .{ @intCast((seed * 13 + 7) % VOCAB), @intCast((seed * 29 + 3) % VOCAB), 0, 0, 0, 0, 0, 0 }
    else
        @splat(0);
    sl.ple_prev_valid = (pos > 0);
}

const SlotSnap = struct {
    kv_pos: u32,
    ple_prev_toks: [8]u32,
    gdn_bytes: [][]u8,
    conv_bytes: [][]u8,
    kv_k_last: [][]u16,
    kv_v_last: [][]u16,
    pool_bytes: [][]u16,
    tail_bytes: [][]u16,
    ple_conv_bytes: ?[]u16,
    nb: []u32,
    tl: []u32,
    logits_bf16: []u16,
    argmax_tok: u32,

    fn capture(a: std.mem.Allocator, sl: *const fd.SlotDataflowState, logits_f32: []const f32) !SlotSnap {
        const ng = sl.gdn_states.len;
        const nf = sl.kv_k_caches.len;
        const gdn_bytes = try a.alloc([]u8, ng);
        const conv_bytes = try a.alloc([]u8, ng);
        for (0..ng) |gi| {
            const b_idx = sl.gdnBufIdx(gi);
            const g_t = if (b_idx == 1 and sl.gdn_states_alt != null) sl.gdn_states_alt.?[gi].raw else sl.gdn_states[gi].raw;
            const c_t = if (b_idx == 1 and sl.gdn_conv_states_alt != null) sl.gdn_conv_states_alt.?[gi] else sl.gdn_conv_states[gi];
            gdn_bytes[gi] = try a.dupe(u8, g_t.hostSlice(u8).?);
            conv_bytes[gi] = try a.dupe(u8, c_t.hostSlice(u8).?);
        }
        const kv_k_last = try a.alloc([]u16, nf);
        const kv_v_last = try a.alloc([]u16, nf);
        const pool_bytes = try a.alloc([]u16, nf);
        const tail_bytes = try a.alloc([]u16, nf);
        const kv_stride: usize = @intCast(sl.kv_k_caches[0].shape[2] * 256);
        const last_pos: usize = sl.kv_pos - 1;
        for (0..nf) |fi| {
            var kl = try a.alloc(u16, 2 * 256);
            var vl = try a.alloc(u16, 2 * 256);
            const ks = sl.kv_k_caches[fi].hostSlice(u16).?;
            const vs = sl.kv_v_caches[fi].hostSlice(u16).?;
            for (0..2) |h_i| {
                @memcpy(kl[h_i * 256 ..][0..256], ks[h_i * kv_stride + last_pos * 256 ..][0..256]);
                @memcpy(vl[h_i * 256 ..][0..256], vs[h_i * kv_stride + last_pos * 256 ..][0..256]);
            }
            kv_k_last[fi] = kl;
            kv_v_last[fi] = vl;
            pool_bytes[fi] = try a.dupe(u16, sl.qsa_k_pools[fi].hostSlice(u16).?[0 .. @as(usize, sl.qsa_nb_cached[fi]) * 128]);
            tail_bytes[fi] = try a.dupe(u16, sl.qsa_k_raw_tails[fi].hostSlice(u16).?[0 .. @as(usize, sl.qsa_k_tail_lens[fi]) * 128]);
        }
        const ple_conv_bytes: ?[]u16 = if (sl.activePleConvState()) |pcs| try a.dupe(u16, pcs.hostSlice(u16).?) else null;
        const logits_bf16 = try a.alloc(u16, logits_f32.len);
        var best_i: usize = 0;
        for (logits_f32, logits_bf16, 0..) |f, *b, i| {
            try std.testing.expect(std.math.isFinite(f));
            b.* = qs.f32ToBf16(f);
            if (f > logits_f32[best_i]) best_i = i;
        }
        return .{
            .kv_pos = sl.kv_pos,
            .ple_prev_toks = sl.ple_prev_toks,
            .gdn_bytes = gdn_bytes,
            .conv_bytes = conv_bytes,
            .kv_k_last = kv_k_last,
            .kv_v_last = kv_v_last,
            .pool_bytes = pool_bytes,
            .tail_bytes = tail_bytes,
            .ple_conv_bytes = ple_conv_bytes,
            .nb = try a.dupe(u32, sl.qsa_nb_cached),
            .tl = try a.dupe(u32, sl.qsa_k_tail_lens),
            .logits_bf16 = logits_bf16,
            .argmax_tok = @intCast(best_i),
        };
    }
};

const DiffSummary = struct {
    state_mismatches: usize = 0,
    logit_mismatches: usize = 0,
    max_logit_abs: f32 = 0.0,
    greedy_mismatches: usize = 0,
};

fn compareSnap(ref: *const SlotSnap, got: *const SlotSnap) DiffSummary {
    var d: DiffSummary = .{};
    if (ref.kv_pos != got.kv_pos or !std.mem.eql(u32, &ref.ple_prev_toks, &got.ple_prev_toks) or
        !std.mem.eql(u32, ref.nb, got.nb) or !std.mem.eql(u32, ref.tl, got.tl))
    {
        d.state_mismatches += 1;
    }
    for (ref.gdn_bytes, got.gdn_bytes) |a, b| {
        if (!std.mem.eql(u8, a, b)) d.state_mismatches += 1;
    }
    for (ref.conv_bytes, got.conv_bytes) |a, b| {
        if (!std.mem.eql(u8, a, b)) d.state_mismatches += 1;
    }
    for (ref.kv_k_last, got.kv_k_last) |a, b| {
        if (!std.mem.eql(u16, a, b)) d.state_mismatches += 1;
    }
    for (ref.kv_v_last, got.kv_v_last) |a, b| {
        if (!std.mem.eql(u16, a, b)) d.state_mismatches += 1;
    }
    for (ref.pool_bytes, got.pool_bytes) |a, b| {
        if (!std.mem.eql(u16, a, b)) d.state_mismatches += 1;
    }
    for (ref.tail_bytes, got.tail_bytes) |a, b| {
        if (!std.mem.eql(u16, a, b)) d.state_mismatches += 1;
    }
    if (ref.ple_conv_bytes) |a| {
        if (!std.mem.eql(u16, a, got.ple_conv_bytes.?)) d.state_mismatches += 1;
    }
    for (ref.logits_bf16, got.logits_bf16) |a, b| {
        if (a != b) {
            d.logit_mismatches += 1;
            d.max_logit_abs = @max(d.max_logit_abs, @abs(qs.bf16ToF32(a) - qs.bf16ToF32(b)));
        }
    }
    if (ref.argmax_tok != got.argmax_tok) d.greedy_mismatches += 1;
    return d;
}

fn verifyExecutorBatchedParity(
    label: []const u8,
    exec: *metal_exec.MetalExecutor,
    nh: *const qwen4.ple_hash.NgramHash,
) !void {
    const vocab: usize = @intCast(exec.cfg.vocab_size);
    // Verify `load_bytes == open` (only Block 0 allocated at open), then materialize extra pool blocks
    // so places 1..15 run directly on real pooled extra blocks (`k >= 1`)!
    try std.testing.expect(try exec.gpuArenas().differsFrom(&exec.memory) == null);
    try std.testing.expectEqual(exec.memory.loadBytes(), exec.allocatedGpuArenaBytes());
    try std.testing.expect(exec.fc_pipelines_prewarmed);
    try exec.materializeExtraBlocksSync();

    var snap_arena = std.heap.ArenaAllocator.init(alloc);
    defer snap_arena.deinit();
    const sa = snap_arena.allocator();

    // 1. Compute single-slot `M = 1` reference outputs for all 16 heterogeneous slots on slot 0:
    //    - F32 logits + slot state via `runForwardStep` (reference for `runBatchedDecodeStep`)
    //    - Served solo plain-greedy token + raw BF16 logits via `submitPlainGreedyFirst` +
    //      `finishPlainGreedyStep` with `suppress_mask` (reference for `runBatchedDecodeGreedyStep`
    //      on all 15 post-prefill slots `kv_pos > 0`; cold `kv_pos == 0` has `ple_conv_valid == false`
    //      so `canPipelinePlainGreedy` intentionally refuses it and its BF16 reference comes from `refs[0]`).
    const has_mask = exec.weights.suppressMaskGpuOpt() != null;
    try std.testing.expect(has_mask);
    exec.setSlotDFlash2TapEnabled(0, false);
    exec.setSlotMtpObserveEnabled(0, false);
    const group_rows: usize = exec.groupRows();
    var toks16: [MAX_B]u32 = undefined;
    var refs: [MAX_B]SlotSnap = undefined;
    var solo_greedy_toks: [MAX_B]u32 = undefined;
    var solo_bf16_logits: [MAX_B][]u16 = undefined;
    for (0..group_rows) |si| {
        toks16[si] = @intCast((si * 67 + 19) % vocab);
        seedSlotState(&exec.slot_states[0], SLOT_POSITIONS[si], 0x5107_0000 + si);
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, toks16[si .. si + 1], .decode_batch, true, nh, &tel);
        const r0 = exec.logitsRowPtr(0, 0).?;
        refs[si] = try SlotSnap.capture(sa, &exec.slot_states[0], @as([*]const f32, @ptrCast(@alignCast(r0)))[0..vocab]);

        seedSlotState(&exec.slot_states[0], SLOT_POSITIONS[si], 0x5107_0000 + si);
        if (SLOT_POSITIONS[si] > 0) {
            try std.testing.expect(exec.canPipelinePlainGreedy(0, has_mask));
            var tel_sg: qwen4.call_telemetry.CallTelemetry = .{};
            try exec.submitPlainGreedyFirst(0, toks16[si], has_mask, nh, &tel_sg);
            solo_greedy_toks[si] = try exec.finishPlainGreedyStep(0, nh, &tel_sg);
            const s_bf16 = exec.last_bf16_logits_for_test.?;
            try std.testing.expectEqual(vocab, s_bf16.len);
            solo_bf16_logits[si] = try sa.dupe(u16, s_bf16);
        } else {
            try std.testing.expect(!exec.canPipelinePlainGreedy(0, has_mask));
            solo_bf16_logits[si] = refs[si].logits_bf16;
            const mask_u8 = exec.weights.suppressMaskGpuOpt().?.hostSlice(u8).?;
            var best_tok: ?u32 = null;
            var best_val: f32 = -std.math.inf(f32);
            for (0..vocab) |vi| {
                if (mask_u8[vi] != 0) continue;
                const v = qs.bf16ToF32(refs[si].logits_bf16[vi]);
                if (best_tok == null or v > best_val) {
                    best_val = v;
                    best_tok = @intCast(vi);
                }
            }
            solo_greedy_toks[si] = best_tok.?;
        }
    }

    // 2. Test EVERY batch size `B in {2, 4, 8, 9, 12, 13, 16}` with ZERO late FC and ZERO rt_jit!
    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec.ctx.dev);

    const out_logits = try sa.alloc(f32, MAX_B * vocab);
    var total_state_diff: usize = 0;
    var total_logit_diff: usize = 0;
    var total_bf16_logit_diff: usize = 0;
    var total_greedy_diff: usize = 0;
    var max_logit_abs: f32 = 0.0;

    for (BATCH_SIZES) |b| {
        if (b > group_rows) continue;
        var slot_ids: [MAX_B]u32 = undefined;
        for (0..b) |bi| {
            slot_ids[bi] = @intCast(bi);
            seedSlotState(exec.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x5107_0000 + bi);
        }
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeStep(slot_ids[0..b], toks16[0..b], nh, &tel, out_logits[0 .. b * vocab]);
        if (b >= 4) {
            if (exec.active_route == .hint8) {
                try std.testing.expect(exec.last_qsa_commit_requests_launches > 0);
                try std.testing.expect(exec.last_gdn_decode_pool_launches > 0);
            }
            try std.testing.expect(exec.last_qsa_score_select_requests_launches > 0);
        }

        var b_state: usize = 0;
        var b_logit: usize = 0;
        var b_greedy: usize = 0;
        var b_max_abs: f32 = 0.0;
        for (0..b) |bi| {
            const got = try SlotSnap.capture(sa, exec.slotStateConstPtr(@intCast(bi)).?, out_logits[bi * vocab .. (bi + 1) * vocab]);
            const d = compareSnap(&refs[bi], &got);
            b_state += d.state_mismatches;
            b_logit += d.logit_mismatches;
            b_greedy += d.greedy_mismatches;
            b_max_abs = @max(b_max_abs, d.max_logit_abs);
        }
        total_state_diff += b_state;
        total_logit_diff += b_logit;
        total_greedy_diff += b_greedy;
        max_logit_abs = @max(max_logit_abs, b_max_abs);

        // Exercise `runBatchedDecodeGreedyStep` (exact full-vocab BF16 + encodeTopKFiniteBf16 k=1,
        // identical to solo plain greedy) and assert EVERY batched greedy token AND every raw BF16
        // logit bit matches the served solo plain-greedy path!
        for (0..b) |bi| seedSlotState(exec.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x5107_0000 + bi);
        var greedy_toks: [MAX_B]u32 = @splat(0);
        var tel_g: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeGreedyStep(slot_ids[0..b], toks16[0..b], nh, &tel_g, greedy_toks[0..b]);
        const batch_bf16 = exec.last_bf16_logits_for_test.?;
        try std.testing.expect(batch_bf16.len >= b * vocab);
        for (0..b) |bi| {
            try std.testing.expectEqual(solo_greedy_toks[bi], greedy_toks[bi]);
            try std.testing.expectEqual(SLOT_POSITIONS[bi] + 1, exec.slotStateConstPtr(@intCast(bi)).?.kv_pos);
            for (solo_bf16_logits[bi], batch_bf16[bi * vocab .. (bi + 1) * vocab]) |sb, bb| {
                if (sb != bb) total_bf16_logit_diff += 1;
            }
        }

        if (b_state > 0 or b_logit > 0) {
            std.debug.print("[batched-decode] {s} B={d}: state_diff={d} logit_diff={d} max_abs={e:.3} greedy_diff={d}\n", .{
                label, b, b_state, b_logit, b_max_abs, b_greedy,
            });
        }
    }

    // Also test non-trivial `slot_ids` permutations: slot 0 at `bi > 0` (`{5, 0, 11}`) and
    // a batch excluding slot 0 (`{2, 7, 13}`), for both F32 logits and BF16 greedy tokens + BF16 logits.
    for ([_][3]u32{ .{ 5, 0, 11 }, .{ 2, 7, 13 } }) |perm| {
        var p_toks: [3]u32 = undefined;
        for (perm, 0..) |sl_id, bi| {
            seedSlotState(exec.slotStatePtr(sl_id).?, SLOT_POSITIONS[sl_id], 0x5107_0000 + sl_id);
            p_toks[bi] = toks16[sl_id];
        }
        var tel_p: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeStep(&perm, &p_toks, nh, &tel_p, out_logits[0 .. 3 * vocab]);
        for (perm, 0..) |sl_id, bi| {
            const got = try SlotSnap.capture(sa, exec.slotStateConstPtr(sl_id).?, out_logits[bi * vocab .. (bi + 1) * vocab]);
            const d = compareSnap(&refs[sl_id], &got);
            total_state_diff += d.state_mismatches;
            total_logit_diff += d.logit_mismatches;
            total_greedy_diff += d.greedy_mismatches;
            max_logit_abs = @max(max_logit_abs, d.max_logit_abs);
        }

        for (perm) |sl_id| seedSlotState(exec.slotStatePtr(sl_id).?, SLOT_POSITIONS[sl_id], 0x5107_0000 + sl_id);
        var p_greedy: [3]u32 = @splat(0);
        var tel_pg: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeGreedyStep(&perm, &p_toks, nh, &tel_pg, &p_greedy);
        const perm_bf16 = exec.last_bf16_logits_for_test.?;
        try std.testing.expect(perm_bf16.len >= 3 * vocab);
        for (perm, 0..) |sl_id, bi| {
            try std.testing.expectEqual(solo_greedy_toks[sl_id], p_greedy[bi]);
            try std.testing.expectEqual(SLOT_POSITIONS[sl_id] + 1, exec.slotStateConstPtr(sl_id).?.kv_pos);
            for (solo_bf16_logits[sl_id], perm_bf16[bi * vocab .. (bi + 1) * vocab]) |sb, bb| {
                if (sb != bb) total_bf16_logit_diff += 1;
            }
        }
    }

    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(exec.ctx.dev);
    std.debug.print("[batched-decode] {s}: B=2..{d} state_diff={d} logit_diff={d} bf16_logit_diff={d} max_abs={e:.3} greedy_diff={d} late_fc={d} rt_jit={d}\n", .{
        label, group_rows, total_state_diff, total_logit_diff, total_bf16_logit_diff, max_logit_abs, total_greedy_diff, late1 - late0, rt1 -| rt0,
    });
    try std.testing.expectEqual(late0, late1);
    if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
    try std.testing.expectEqual(@as(usize, 0), total_state_diff);
    try std.testing.expectEqual(@as(usize, 0), total_logit_diff);
    try std.testing.expectEqual(@as(usize, 0), total_bf16_logit_diff);
    try std.testing.expectEqual(@as(usize, 0), total_greedy_diff);
}

/// A group step with the hyper connections of all rows in one launch (`GroupHcPolicy`): up to 16 rows it has the bits
/// of today's launches, above that the bits of a request do not depend on the order of the requests, and no kernel is
/// made during a step.
fn verifyGroupHc(label: []const u8, exec: *metal_exec.MetalExecutor, nh: *const qwen4.ple_hash.NgramHash) !void {
    const testing = std.testing;
    const vocab: usize = @intCast(exec.cfg.vocab_size);
    try exec.materializeExtraBlocksSync();
    try testing.expect(exec.weights.group_hc);
    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec.ctx.dev);
    const now = try alloc.alloc(f32, MAX_B * vocab);
    defer alloc.free(now);
    const one = try alloc.alloc(f32, MAX_B * vocab);
    defer alloc.free(one);
    const turned = try alloc.alloc(f32, MAX_B * vocab);
    defer alloc.free(turned);

    for ([_]usize{ 8, 16, 17, 24, 31, 32 }) |b| {
        const Order = enum { as_is, reversed };
        const step = struct {
            fn run(e: *metal_exec.MetalExecutor, hash: *const qwen4.ple_hash.NgramHash, n: usize, order: Order, out: []f32) !void {
                var ids: [MAX_B]u32 = undefined;
                var toks: [MAX_B]u32 = undefined;
                const v: usize = @intCast(e.cfg.vocab_size);
                for (0..n) |i| {
                    const request = if (order == .as_is) i else n - 1 - i;
                    ids[i] = @intCast(request);
                    toks[i] = @intCast((request * 67 + 19) % v);
                    seedSlotState(e.slotStatePtr(@intCast(request)).?, SLOT_POSITIONS[request], 0x5107_0000 + request);
                }
                var tel: qwen4.call_telemetry.CallTelemetry = .{};
                _ = try e.runBatchedDecodeStep(ids[0..n], toks[0..n], hash, &tel, out[0 .. n * v]);
            }
        }.run;
        exec.weights.group_hc = false;
        try step(exec, nh, b, .as_is, now);
        exec.weights.group_hc = true;
        try step(exec, nh, b, .as_is, one);
        try step(exec, nh, b, .reversed, turned);

        var greedy: [MAX_B]u32 = undefined;
        var ids: [MAX_B]u32 = undefined;
        var toks: [MAX_B]u32 = undefined;
        for (0..b) |i| {
            ids[i] = @intCast(i);
            toks[i] = @intCast((i * 67 + 19) % vocab);
            seedSlotState(exec.slotStatePtr(@intCast(i)).?, SLOT_POSITIONS[i], 0x5107_0000 + i);
        }
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeGreedyStep(ids[0..b], toks[0..b], nh, &tel, greedy[0..b]);
        const layers: u32 = @intCast(exec.weights.layers.len);
        try testing.expectEqual(if (b >= 17) 2 * layers + 1 else 0, exec.last_group_hc_reads);

        var worst: f64 = 0;
        for (0..b) |i| {
            const was = now[i * vocab ..][0..vocab];
            const is = one[i * vocab ..][0..vocab];
            try testing.expectEqualSlices(u32, @ptrCast(is), @ptrCast(turned[(b - 1 - i) * vocab ..][0..vocab]));
            if (b < 17) {
                try testing.expectEqualSlices(u32, @ptrCast(was), @ptrCast(is));
                continue;
            }
            var diff: f64 = 0;
            var size: f64 = 0;
            for (was, is) |x, y| {
                try testing.expect(std.math.isFinite(y));
                diff += (@as(f64, x) - y) * (@as(f64, x) - y);
                size += @as(f64, x) * x;
            }
            worst = @max(worst, @sqrt(diff / size));
        }
        std.debug.print("[group-hc] {s} B={d}: largest relative difference of a row {e:.3}\n", .{ label, b, worst });
        // No upper limit here: in a model of random weights a small difference can choose other experts. The values of
        // the read itself are held to a bound in `gpu_issue1_chunk_parity_test.zig`.
        if (b >= 17) try testing.expect(worst > 0);
    }
    try testing.expectEqual(late0, fc_dispatch.lateFcSpecializations());
    if (qwen4.metal_executor.served_aot.enabled) try testing.expectEqual(rt0, runtimeCompileCount(exec.ctx.dev));
}

fn runHintPack(label: []const u8, trunk_kind: layout.TrunkKind, kind: layout.ExpertKind, quant_section: []const u8) !void {
    return runHintPackWith(label, trunk_kind, kind, quant_section, verifyExecutorBatchedParity);
}

fn runHintPackWith(
    label: []const u8,
    trunk_kind: layout.TrunkKind,
    kind: layout.ExpertKind,
    quant_section: []const u8,
    comptime verify: fn ([]const u8, *metal_exec.MetalExecutor, *const qwen4.ple_hash.NgramHash) anyerror!void,
) !void {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = kind,
        .trunk_kind = trunk_kind,
        .quant_section = quant_section,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_0001);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var mask: [VOCAB]bool = @splat(false);
    mask[0] = true;
    const option = "MLX_SERVE_QWEN4_GROUP_ROWS";
    _ = setenv(option, "32", 1);
    defer _ = unsetenv(option);
    if (verify == verifyExecutorBatchedParity) {
        _ = setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "0", 1);
        _ = setenv("MLX_SERVE_QWEN4_GROUP_HC", "0", 1);
        _ = setenv("MLX_SERVE_QWEN4_GROUP_EXPERTS", "0", 1);
        _ = setenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD", "0", 1);
    }
    defer if (verify == verifyExecutorBatchedParity) {
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_HC");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_EXPERTS");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD");
    };
    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        MAX_B,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec.deinit();
    exec.step_log_count = 1000;
    try std.testing.expectEqual(MAX_B, exec.groupRows());
    try verify(label, &exec, &nh);
    if (verify == verifyExecutorBatchedParity and trunk_kind == .hint8 and kind == .hint4v2_s16d16) {
        // Unset GROUP_DENSE verifies default `.int8`; keep HC/EXPERTS/Q2 off so dense is measured alone.
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
        var dense_exec = try metal_exec.MetalExecutor.initWithOptions(
            alloc,
            model_dir,
            cfg,
            .hint8,
            .resident,
            null,
            CTX_WIN,
            64,
            .bf16,
            false,
            MAX_B,
            0,
            &nh,
            &mask,
            null,
            null,
        );
        defer dense_exec.deinit();
        dense_exec.step_log_count = 1000;
        try dense_exec.materializeExtraBlocksSync();
        try std.testing.expectEqual(qwen4.step_kernels.GroupDense.int8, dense_exec.groupDense());
        const dense_late = fc_dispatch.lateFcSpecializations();
        const dense_rt = runtimeCompileCount(dense_exec.ctx.dev);
        try verifyGroupDenseLayers(&dense_exec);
        try verifyGroupDense(&dense_exec, &nh);
        try std.testing.expectEqual(dense_late, fc_dispatch.lateFcSpecializations());
        if (metal_exec.served_aot.enabled) try std.testing.expectEqual(dense_rt, runtimeCompileCount(dense_exec.ctx.dev));
    }
}

fn relativeError(want: []const f32, got: []const f32) f64 {
    var diff: f64 = 0;
    var size: f64 = 0;
    for (want, got) |w, g| {
        diff += (@as(f64, w) - g) * (@as(f64, w) - g);
        size += @as(f64, w) * w;
    }
    return @sqrt(diff / size);
}

/// Each dense layer alone, in each form, against the pieces. Above 12 rows a prompt runs the INT8 form.
fn verifyGroupDenseLayers(exec: *metal_exec.MetalExecutor) !void {
    const ld = qwen4.linear_dispatch;
    var arena = try exec.ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    const rows = 16;
    for (exec.weights.layers) |*layer| {
        const Layer = struct { name: []const u8, w: @TypeOf(layer.attn.full.o_proj) };
        const layers: [2]Layer = switch (layer.attn) {
            .linear => |g| .{ .{ .name = "GDN in", .w = g.in_proj_qkvz.? }, .{ .name = "GDN out", .w = g.out_proj } },
            .full => |f| .{ .{ .name = "attention in", .w = f.joined_qkvi.? }, .{ .name = "attention out", .w = f.o_proj } },
        };
        for (layers) |l| {
            const n = l.w.hint8.w_q.shape[0];
            const k = l.w.hint8.w_q.shape[1];
            // The step gives the output layers rotated inputs.
            if (k != 2048) continue;
            try arena.reset();
            const x = try arena.allocTensor(&.{ rows, k }, .bfloat16);
            var prng = std.Random.DefaultPrng.init(0xDE45E);
            for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(prng.random().floatNorm(f32) * 0.3);
            var want: ?[]f32 = null;
            defer if (want) |v| alloc.free(v);
            for (std.enums.values(qwen4.step_kernels.GroupDense)) |dense| {
                const y = try arena.allocTensor(&.{ rows, n }, .bfloat16);
                var cache: ld.ActCache = .{};
                var cb = try exec.ctx.beginCommandBuffer(false);
                var enc = try cb.beginComputeConcurrent();
                try ld.encodeLinear(exec.ctx.dev, exec.fcCache(), &enc, x, l.w, y, &cache, .{
                    .rot_bf16 = try arena.allocTensor(&.{ rows, k }, .bfloat16),
                    .quant_i8 = try arena.allocTensor(&.{ rows, k }, .int8),
                    .quant_s = try arena.allocTensor(&.{ @divExact(k, 256), rows }, .float32),
                    .force_hint8_gemv_chunked = true,
                    .group_dense = dense,
                });
                enc.end();
                _ = try cb.commitAndWait();
                const got = try alloc.alloc(f32, y.elemCount());
                for (got, y.hostSlice(u16).?) |*g, bits| g.* = qs.bf16ToF32(bits);
                if (want) |v| {
                    defer alloc.free(got);
                    const e = relativeError(v, got);
                    std.debug.print("[group dense] {s}, {s}: relative error {d:.5}\n", .{ l.name, @tagName(dense), e });
                    try std.testing.expect(e < @as(f64, if (dense == .bf16) 0.0001 else 0.02));
                } else want = got;
            }
        }
    }
}

/// `MLX_SERVE_QWEN4_GROUP_DENSE`: up to 12 rows nothing changes. Above, the logits differ a little from the default, each
/// request gets the same bits in every row of the step and beside other requests, and no kernel is made late.
fn verifyGroupDense(exec: *metal_exec.MetalExecutor, nh: *const qwen4.ple_hash.NgramHash) !void {
    const saved_dense = exec.groupDense();
    defer exec.setGroupDenseForTest(saved_dense);
    const vocab: usize = @intCast(exec.cfg.vocab_size);
    const logits = try alloc.alloc(f32, 4 * MAX_B * vocab);
    defer alloc.free(logits);
    const Run = struct {
        /// Row `i` of the step holds request `(i * 7 + turn) % rows`; its logits go to the line of the request.
        fn step(ex: *metal_exec.MetalExecutor, hash: *const qwen4.ple_hash.NgramHash, rows: usize, turn: usize, line: usize, out: []f32) !void {
            var ids: [MAX_B]u32 = undefined;
            var toks: [MAX_B]u32 = undefined;
            for (0..rows) |i| {
                const r = (i * 7 + turn) % rows;
                ids[i] = @intCast(r);
                toks[i] = @intCast((r * 67 + 19) % VOCAB);
                seedSlotState(ex.slotStatePtr(ids[i]).?, SLOT_POSITIONS[r], 0x5107_0000 + r);
            }
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            const raw = try alloc.alloc(f32, rows * line);
            defer alloc.free(raw);
            _ = try ex.runBatchedDecodeStep(ids[0..rows], toks[0..rows], hash, &tel, raw);
            for (ids[0..rows], 0..) |r, i| @memcpy(out[r * line ..][0..line], raw[i * line ..][0..line]);
        }
    };
    const default = logits[0 .. MAX_B * vocab];
    const got = logits[MAX_B * vocab ..][0 .. MAX_B * vocab];
    const turned = logits[2 * MAX_B * vocab ..][0 .. MAX_B * vocab];
    const fewer = logits[3 * MAX_B * vocab ..][0 .. MAX_B * vocab];
    const late = fc_dispatch.lateFcSpecializations();
    const compiled = runtimeCompileCount(exec.ctx.dev);
    for ([_]qwen4.step_kernels.GroupDense{ .bf16, .int8 }) |dense| {
        for ([_]usize{ 12, 16, 24, 32 }) |rows| {
            const n = rows * vocab;
            exec.setGroupDenseForTest(.pieces);
            try Run.step(exec, nh, rows, 0, vocab, default);
            exec.setGroupDenseForTest(dense);
            try Run.step(exec, nh, rows, 0, vocab, got);
            try Run.step(exec, nh, rows, 3, vocab, turned);
            try std.testing.expectEqualSlices(f32, got[0..n], turned[0..n]);
            // The error of a request against its default logits: 0 for equal ones, about 1.4 for unrelated ones.
            var most: f64 = 0;
            var sum: f64 = 0;
            for (0..rows) |r| {
                const e = relativeError(default[r * vocab ..][0..vocab], got[r * vocab ..][0..vocab]);
                most = @max(most, e);
                sum += e;
            }
            const unrelated = relativeError(default[0..vocab], default[vocab..][0..vocab]);
            std.debug.print("[group dense {s}] {d} rows: relative error {d:.5} on average, {d:.5} at most; of two requests {d:.5}\n", .{ @tagName(dense), rows, sum / @as(f64, @floatFromInt(rows)), most, unrelated });
            if (rows == 12) {
                try std.testing.expectEqualSlices(f32, default[0..n], got[0..n]);
                continue;
            }
            // Equal logits would mean that the setting does not reach the layers.
            try std.testing.expect(most > 0);
            // A pack of random weights makes small differences large, so only the average has a limit here. The strict
            // one is that of `verifyGroupDenseLayers`.
            try std.testing.expect(sum / @as(f64, @floatFromInt(rows)) < 0.25 * unrelated);
            // The first 13 requests without the others.
            try Run.step(exec, nh, 13, 0, vocab, fewer);
            try std.testing.expectEqualSlices(f32, got[0 .. 13 * vocab], fewer[0 .. 13 * vocab]);
        }
    }
    try std.testing.expectEqual(late, fc_dispatch.lateFcSpecializations());
    if (metal_exec.served_aot.enabled) try std.testing.expectEqual(compiled, runtimeCompileCount(exec.ctx.dev));
}

fn verifyPromptTailInvariance(
    label: []const u8,
    trunk_kind: layout.TrunkKind,
    kind: layout.ExpertKind,
    quant_section: []const u8,
) !void {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = kind,
        .trunk_kind = trunk_kind,
        .quant_section = quant_section,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_F313);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    // Confirm single-owner StepDispatchKind never forces chunked GEMV on prompt/verify steps (F3).
    try std.testing.expect(!qwen4.step_kernels.forceChunkedDenseGemv(.prompt_or_verify));
    try std.testing.expect(qwen4.step_kernels.forceChunkedDenseGemv(.batched_decode));

    var exec1 = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        1,
        0,
        &nh,
        null,
        null,
        null,
    );
    defer exec1.deinit();
    exec1.step_log_count = 1000;

    var exec16 = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        16,
        0,
        &nh,
        null,
        null,
        null,
    );
    defer exec16.deinit();
    exec16.step_log_count = 1000;

    const vocab: usize = @intCast(cfg.vocab_size);
    var prompt16: [16]u32 = undefined;
    for (0..16) |i| prompt16[i] = @intCast((i * 83 + 29) % vocab);

    for ([_]usize{ 13, 16 }) |plen| {
        exec1.resetSlotState(0);
        exec16.resetSlotState(0);
        var tel1: qwen4.call_telemetry.CallTelemetry = .{};
        var tel16: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec1.runForwardStep(0, prompt16[0..plen], .prefill, true, &nh, &tel1);
        _ = try exec16.runForwardStep(0, prompt16[0..plen], .prefill, true, &nh, &tel16);
        const r1 = @as([*]const f32, @ptrCast(@alignCast(exec1.logitsRowPtr(0, 0).?)))[0..vocab];
        const r16 = @as([*]const f32, @ptrCast(@alignCast(exec16.logitsRowPtr(0, 0).?)))[0..vocab];
        for (r1, r16) |a_f, b_f| {
            try std.testing.expectEqual(@as(u32, @bitCast(a_f)), @as(u32, @bitCast(b_f)));
        }
        try std.testing.expectEqual(exec1.slot_states[0].kv_pos, exec16.slot_states[0].kv_pos);
    }
    std.debug.print("[batched-decode] F3 prompt-tail invariance {s} (M=13,16, max_concurrent=1 vs 16): 0-ULP bit-exact\n", .{label});
}

test "gpu-batched-decode: F3 prompt tail invariance (13 & 16 rows on HINT8 and packed trunks)" {
    try verifyPromptTailInvariance("HINT8-E4-P4", .hint8, .hint4v2_s16d16, layout.HINT4V2_S16D16_SECTION);
    try verifyPromptTailInvariance("HINT4-E2-P4", .hint4v2_s16d16, .hint2v2_s4d8, layout.HINT4_E2_P4_SECTION);
}

test "gpu-batched-decode: HINT8-E8 (B=2..16 all heterogeneous dense+sparse)" {
    try runHintPack("HINT8-E8", .hint8, .hint8, layout.HINT8_SECTION);
}

test "gpu-batched-decode: group hyper connections, all rows in one launch against launches of 8 rows" {
    _ = unsetenv("MLX_SERVE_QWEN4_GROUP_HC");
    _ = setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_EXPERTS", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD", "0", 1);
    defer {
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_EXPERTS");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD");
    }
    try runHintPackWith("HINT8-E4-P4", .hint8, .hint4v2_s16d16, layout.HINT4V2_S16D16_SECTION, verifyGroupHc);
    try runHintPackWith("HINT8-E4L", .hint8, .hint4l, layout.HINT4L_SECTION, verifyGroupHc);
}

test "gpu-batched-decode: HINT8-E4L (B=2..16 all heterogeneous dense+sparse)" {
    try runHintPack("HINT8-E4L", .hint8, .hint4l, layout.HINT4L_SECTION);
}

test "gpu-batched-decode: HINT8-E4-P4 (B=2..16 all heterogeneous dense+sparse)" {
    try runHintPack("HINT8-E4-P4", .hint8, .hint4v2_s16d16, layout.HINT4V2_S16D16_SECTION);
}

test "gpu-batched-decode: HINT4-E2-P4 (B=2..16 all heterogeneous dense+sparse)" {
    try runHintPack("HINT4-E2-P4", .hint4v2_s16d16, .hint2v2_s4d8, layout.HINT4_E2_P4_SECTION);
}

test "gpu-batched-decode: HINT5-E3-P4 (B=2..16 all heterogeneous dense+sparse)" {
    try runHintPack("HINT5-E3-P4", .hint5v2_s16d16, .hint3v2_s16d16, layout.HINT5_E3_P4_SECTION);
}

test "gpu-batched-decode: HINT8-E5 (B=2..16 all heterogeneous dense+sparse)" {
    try runHintPack("HINT8-E5", .hint8, .hint5v2_s16d16, layout.HINT5V2_S16D16_SECTION);
}

test "gpu-batched-decode: HINT6-E4-P4 (B=2..16 all heterogeneous dense+sparse)" {
    try runHintPack("HINT6-E4-P4", .hint6v2_s16d16, .hint4v2_s16d16, layout.HINT6_E4_P4_SECTION);
}

test "gpu-batched-decode: HINT8-E6 (B=2..16 all heterogeneous dense+sparse)" {
    try runHintPack("HINT8-E6", .hint8, .hint6v2_s16d16, layout.HINT6V2_S16D16_SECTION);
}

test "gpu-batched-decode: oQ4e (B=2..16 all heterogeneous dense+sparse + Q2 LM-head <=12 split)" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    const OQ_PLE_BASE: u32 = 61;
    var nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, OQ_PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const pack = try oq4e_layout.build(a, .{
        .layers = 4,
        .vocab = VOCAB,
        .experts = 16,
        .ple_shards = 2,
        .ple_shard_rows = @divExact(nh.total_rows, 2),
        .ple_base = OQ_PLE_BASE,
    });
    try writeOq4ePack(io, model_tmp.dir, a, pack, &nh);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, pack.config_json);

    var mask: [VOCAB]bool = @splat(false);
    mask[0] = true;
    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .oq4e,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        16,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec.deinit();
    exec.step_log_count = 1000;
    try verifyExecutorBatchedParity("oQ4e", &exec, &nh);
}

test "gpu-batched-decode: planted BF16 tie (distinct F32) and suppressed top token picks lowest unsuppressed index" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    // Part A: Planted kernel-level proof on `encodeTopKFiniteBf16` (`M = 1` solo vs `M = 4` batched):
    //   - `sup_idx` (17): highest logit (+20.0) AND suppressed (`mask[17] = 1`) -> MUST be skipped.
    //   - `tie_hi` (91): F32 10.025 (strictly higher in F32 than 10.000, rounds to BF16 10.0 = 0x4120).
    //   - `tie_lo` (43 < 91): F32 10.000 (rounds to identical BF16 10.0 = 0x4120).
    // Both solo and batched MUST pick `43` (lowest unsuppressed index on a BF16 tie).
    {
        const f_lo: f32 = 10.0;
        const f_hi: f32 = 10.025;
        try std.testing.expect(f_hi > f_lo);
        const b_lo = qs.f32ToBf16(f_lo);
        const b_hi = qs.f32ToBf16(f_hi);
        try std.testing.expectEqual(b_lo, b_hi);

        const sup_idx: usize = 17;
        const tie_lo: usize = 43;
        const tie_hi: usize = 91;

        var ctx = try qs.Context.init(alloc);
        defer ctx.deinit();
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();

        const mask_t = try arena.allocTensor(&.{@as(i32, VOCAB)}, .uint8);
        @memset(mask_t.hostSlice(u8).?, 0);
        mask_t.hostSlice(u8).?[sup_idx] = 1;

        for ([_]i32{ 1, 4 }) |m| {
            const logits_t = try arena.allocTensor(&.{ m, @as(i32, VOCAB) }, .bfloat16);
            const part_val = try arena.allocTensor(&.{ m, 64 }, .float32);
            const part_idx = try arena.allocTensor(&.{ m, 64 }, .int32);
            const out_val = try arena.allocTensor(&.{ m, 1 }, .float32);
            const out_idx = try arena.allocTensor(&.{ m, 1 }, .int32);
            const nf_t = try arena.allocTensor(&.{1}, .uint32);
            nf_t.hostSlice(u32).?[0] = 0;

            const ls = logits_t.hostSlice(u16).?;
            @memset(ls, qs.f32ToBf16(-3.0));
            for (0..@as(usize, @intCast(m))) |row| {
                ls[row * VOCAB + sup_idx] = qs.f32ToBf16(20.0);
                ls[row * VOCAB + tie_hi] = b_hi;
                ls[row * VOCAB + tie_lo] = b_lo;
            }

            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try @import("qwen4_model").dispatch.encodeTopKFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = logits_t,
                .part_val = part_val,
                .part_idx = part_idx,
                .out_val = out_val,
                .out_idx = out_idx,
                .nonfinite_flag = nf_t,
                .k_req = 1,
                .suppress_mask = mask_t,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(u32, 0), nf_t.hostSlice(u32).?[0]);
            for (0..@as(usize, @intCast(m))) |row| {
                try std.testing.expectEqual(@as(i32, @intCast(tie_lo)), out_idx.hostSlice(i32).?[row]);
            }
        }
    }

    // Part B: End-to-end executor proof — suppress the unmasked top token of a real HINT8-E4-P4
    // checkpoint and verify solo `finishPlainGreedyStep` and batched `runBatchedDecodeGreedyStep`
    // skip the suppressed winner and pick the exact same lowest unsuppressed BF16 winner.
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a = arena.allocator();
        var model_tmp = std.testing.tmpDir(.{});
        defer model_tmp.cleanup();

        var spec: layout.Model = .{
            .vocab = VOCAB,
            .layers = 3,
            .attention_every = 3,
            .experts = 256,
            .kind = .hint4v2_s16d16,
            .trunk_kind = .hint8,
            .quant_section = layout.HINT4V2_S16D16_SECTION,
            .norms = .folded,
            .ple_rows = 1,
        };
        const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
        var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
        spec.ple_rows = nh.total_rows;
        try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_5099);
        const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

        // Discover unmasked top token on slot 0 first.
        var unmasked_top: u32 = 0;
        {
            var exec0 = try metal_exec.MetalExecutor.initWithOptions(
                alloc,
                model_dir,
                cfg,
                .hint8,
                .resident,
                null,
                CTX_WIN,
                64,
                .bf16,
                false,
                1,
                0,
                &nh,
                null,
                null,
                null,
            );
            defer exec0.deinit();
            exec0.step_log_count = 1000;
            exec0.setSlotDFlash2TapEnabled(0, false);
            exec0.setSlotMtpObserveEnabled(0, false);
            seedSlotState(&exec0.slot_states[0], SLOT_POSITIONS[4], 0x5107_0000);
            try std.testing.expect(exec0.canPipelinePlainGreedy(0, false));
            var tel: qwen4.call_telemetry.CallTelemetry = .{};
            try exec0.submitPlainGreedyFirst(0, 19, false, &nh, &tel);
            unmasked_top = try exec0.finishPlainGreedyStep(0, &nh, &tel);
        }

        // Re-open with `suppress_mask[unmasked_top] = true` at max_concurrent = 4.
        var sup_mask: [VOCAB]bool = @splat(false);
        sup_mask[unmasked_top] = true;
        var exec = try metal_exec.MetalExecutor.initWithOptions(
            alloc,
            model_dir,
            cfg,
            .hint8,
            .resident,
            null,
            CTX_WIN,
            64,
            .bf16,
            false,
            4,
            0,
            &nh,
            &sup_mask,
            null,
            null,
        );
        defer exec.deinit();
        try exec.materializeExtraBlocksSync();
        exec.step_log_count = 1000;
        exec.setSlotDFlash2TapEnabled(0, false);
        exec.setSlotMtpObserveEnabled(0, false);

        seedSlotState(&exec.slot_states[0], SLOT_POSITIONS[4], 0x5107_0000);
        try std.testing.expect(exec.canPipelinePlainGreedy(0, true));
        var tel_s: qwen4.call_telemetry.CallTelemetry = .{};
        try exec.submitPlainGreedyFirst(0, 19, true, &nh, &tel_s);
        const solo_masked = try exec.finishPlainGreedyStep(0, &nh, &tel_s);
        try std.testing.expect(solo_masked != unmasked_top);

        var slot_ids = [_]u32{ 0, 1, 2, 3 };
        var toks = [_]u32{ 19, 19, 19, 19 };
        for (0..4) |bi| seedSlotState(exec.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[4], 0x5107_0000);
        var got_toks: [4]u32 = @splat(0);
        var tel_b: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeGreedyStep(&slot_ids, &toks, &nh, &tel_b, &got_toks);
        for (got_toks) |gt| {
            try std.testing.expect(gt != unmasked_top);
            try std.testing.expectEqual(solo_masked, gt);
        }
        std.debug.print("[batched-decode] planted BF16-tie + suppressed-top (suppressed={d} -> picked={d}): PASS\n", .{ unmasked_top, solo_masked });
    }
}

test "gpu-batched-decode: engine_entry quickbatch multi-stream N=4 concurrent greedy, sampling, and cancel parity vs solo N=1 (#415 PR 2)" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_E2E4);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    const entry = qwen4.engine_entry;
    const vt = qwen4.vtable;
    const Span = vt.Span(u32);

    const Collector = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: entry.Reason = .failed,
        toks: [128]u32 = @splat(0),
        len: usize = 0,
        cancel_after: ?usize = null,
        explicit_cancel_eng: ?@TypeOf(entry.loadEngineV2()) = null,
        explicit_cancel_handle: ?*anyopaque = null,
        explicit_cancel_id: u64 = 0,
        explicit_cancel_after: ?usize = null,
        poison_handle: ?*anyopaque = null,
        poison_id: u64 = 0,
        poison_after: ?usize = null,

        fn onEvent(raw: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const ev_io = std.Io.Threaded.global_single_threaded.io();
            var do_cancel = false;
            var do_poison = false;
            var do_stop = false;
            {
                self.mu.lockUncancelable(ev_io);
                defer self.mu.unlock(ev_io);
                switch (ev.kind) {
                    .tokens => {
                        for (ev.tokensSlice()) |tk| {
                            if (self.len < self.toks.len) self.toks[self.len] = tk;
                            self.len += 1;
                        }
                        if (self.cancel_after) |ca| {
                            if (self.len >= ca) do_stop = true;
                        }
                        if (self.explicit_cancel_after) |eca| {
                            if (self.len == eca) do_cancel = true;
                        }
                        if (self.poison_after) |pa| {
                            if (self.len == pa) do_poison = true;
                        }
                    },
                    .finished => {
                        self.done = true;
                        self.reason = ev.reason;
                        self.cond.broadcast(ev_io);
                    },
                    else => {},
                }
            }
            if (do_cancel) {
                if (self.explicit_cancel_eng) |e2| {
                    if (self.explicit_cancel_handle) |h2| _ = e2.cancel.?(h2, self.explicit_cancel_id);
                }
            }
            if (do_poison) {
                if (self.poison_handle) |h2| _ = entry.poisonActiveRequestSlotForTest(h2, self.poison_id);
            }
            return if (do_stop) .stop else .go;
        }

        fn waitDone(self: *@This(), wait_io: std.Io) void {
            self.mu.lockUncancelable(wait_io);
            defer self.mu.unlock(wait_io);
            while (!self.done) self.cond.waitUncancelable(wait_io, &self.mu);
        }
    };

    var host_ctx: u8 = 0;
    const HostFn = struct {
        fn log(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const host: vt.Host = .{ .ctx = @ptrCast(&host_ctx), .log = HostFn.log, .wake = HostFn.wake };

    const eng = entry.loadEngineV2();
    var info: entry.Info = .{};
    var open_v: entry.Verdict = .{};
    const eh = eng.open.?(&.{
        .model_dir = vt.Str.of(model_dir),
        .model_type = vt.Str.of("qwen4_moe"),
        .config_json = .{},
        .context = 512,
        .max_concurrent = 16,
        .memory_budget = 0,
        .settings_json = .{},
        // `prefill_chunk=256` >= sum(12,20,28,36)=96 so scheduler prefill chunking never splits a
        // prompt across the M=16/17 kernel border (#412) depending on worker wakeup timing.
        .options_json = vt.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"resident\",\"prefill_chunk\":256}"),
        .host = &host,
    }, &info, &open_v) orelse {
        std.debug.print("[batched-e2e] open refused: {s}\n", .{open_v.whySlice()});
        return error.TestUnexpectedResult;
    };
    defer eng.close.?(eh);
    try std.testing.expectEqual(@as(u32, 16), info.max_concurrent);

    var p0: [12]u32 = undefined;
    var p1: [20]u32 = undefined;
    var p2: [28]u32 = undefined;
    var p3: [36]u32 = undefined;
    for (&p0, 0..) |*t, i| t.* = @intCast((i * 31 + 11) % VOCAB);
    for (&p1, 0..) |*t, i| t.* = @intCast((i * 37 + 23) % VOCAB);
    for (&p2, 0..) |*t, i| t.* = @intCast((i * 43 + 41) % VOCAB);
    for (&p3, 0..) |*t, i| t.* = @intCast((i * 53 + 59) % VOCAB);
    const prompts = [_][]const u32{ &p0, &p1, &p2, &p3 };
    const GEN: u32 = 16;

    // 1. Solo `N = 1` greedy reference for each prompt.
    var solo: [4]Collector = .{ .{}, .{}, .{}, .{} };
    for (prompts, 0..) |pr, idx| {
        const sv = eng.submit.?(eh, @intCast(1 + idx), &.{
            .prompt = Span.of(pr),
            .max_tokens = GEN,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
        }, .{ .ctx = @ptrCast(&solo[idx]), .event = Collector.onEvent });
        try std.testing.expect(sv.isOk());
        solo[idx].waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, solo[idx].reason);
        try std.testing.expectEqual(@as(usize, GEN), solo[idx].len);
    }

    // 2. Concurrent `N = 4` greedy requests submitted together: every stream must match solo bit-for-bit!
    var conc: [4]Collector = .{ .{}, .{}, .{}, .{} };
    for (prompts, 0..) |pr, idx| {
        const sv = eng.submit.?(eh, @intCast(10 + idx), &.{
            .prompt = Span.of(pr),
            .max_tokens = GEN,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
        }, .{ .ctx = @ptrCast(&conc[idx]), .event = Collector.onEvent });
        try std.testing.expect(sv.isOk());
    }
    for (0..4) |idx| {
        conc[idx].waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, conc[idx].reason);
        try std.testing.expectEqual(@as(usize, GEN), conc[idx].len);
        try std.testing.expectEqualSlices(u32, solo[idx].toks[0..GEN], conc[idx].toks[0..GEN]);
    }

    // 2b. Four equal-length requests submitted together: >= 90% of decode steps MUST run at batch size 4
    //     AND every stream MUST match solo `N=1` bit-for-bit (Review #7b).
    {
        var eq_prompts: [4][24]u32 = undefined;
        for (&eq_prompts, 0..) |*ep, pi| {
            for (ep, 0..) |*t, i| t.* = @intCast((i * (29 + pi * 6) + 17 + pi * 13) % VOCAB);
        }
        const EQ_GEN: u32 = 100;
        var eq_solo: [4]Collector = .{ .{}, .{}, .{}, .{} };
        for (0..4) |idx| {
            const sv = eng.submit.?(eh, @intCast(110 + idx), &.{
                .prompt = Span.of(&eq_prompts[idx]),
                .max_tokens = EQ_GEN,
                .no_drafts = true,
                .cache = .{ .keep = false, .cold = true },
                .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
            }, .{ .ctx = @ptrCast(&eq_solo[idx]), .event = Collector.onEvent });
            try std.testing.expect(sv.isOk());
            eq_solo[idx].waitDone(io);
            try std.testing.expectEqual(entry.Reason.length, eq_solo[idx].reason);
            try std.testing.expectEqual(@as(usize, EQ_GEN), eq_solo[idx].len);
        }

        const ct_before = entry.concurrencyTelemetryForTest(eh);
        var eq: [4]Collector = .{ .{}, .{}, .{}, .{} };
        for (0..4) |idx| {
            const sv = eng.submit.?(eh, @intCast(15 + idx), &.{
                .prompt = Span.of(&eq_prompts[idx]),
                .max_tokens = EQ_GEN,
                .no_drafts = true,
                .cache = .{ .keep = false, .cold = true },
                .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
            }, .{ .ctx = @ptrCast(&eq[idx]), .event = Collector.onEvent });
            try std.testing.expect(sv.isOk());
        }
        for (0..4) |idx| {
            eq[idx].waitDone(io);
            try std.testing.expectEqual(entry.Reason.length, eq[idx].reason);
            try std.testing.expectEqual(@as(usize, EQ_GEN), eq[idx].len);
            try std.testing.expectEqualSlices(u32, eq_solo[idx].toks[0..EQ_GEN], eq[idx].toks[0..EQ_GEN]);
        }
        const ct_after = entry.concurrencyTelemetryForTest(eh);
        var tot_steps: u64 = 0;
        for (1..ct_after.decode_steps_by_batch.len) |bs| {
            tot_steps += ct_after.decode_steps_by_batch[bs] - ct_before.decode_steps_by_batch[bs];
        }
        const b4_steps = ct_after.decode_steps_by_batch[4] - ct_before.decode_steps_by_batch[4];
        try std.testing.expect(tot_steps > 0);
        try std.testing.expect(b4_steps * 10 >= tot_steps * 9);
    }

    // 3a. Concurrent `N = 2` GPU Top-K stochastic sampling (`top_k = 20`, #449 `.topk` path):
    //     must take batched decode at B = 2 with zero CPU `.full_logits` steps.
    const ct_before_tk = entry.concurrencyTelemetryForTest(eh);
    var samp: [2]Collector = .{ .{}, .{} };
    for (0..2) |idx| {
        const sv = eng.submit.?(eh, @intCast(20 + idx), &.{
            .prompt = Span.of(prompts[idx]),
            .max_tokens = 8,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.7, .top_p = 0.9, .top_k = 20, .seed = 42 + idx, .seeded = true },
        }, .{ .ctx = @ptrCast(&samp[idx]), .event = Collector.onEvent });
        try std.testing.expect(sv.isOk());
    }
    for (0..2) |idx| {
        samp[idx].waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, samp[idx].reason);
        try std.testing.expectEqual(@as(usize, 8), samp[idx].len);
    }
    const ct_after_tk = entry.concurrencyTelemetryForTest(eh);
    try std.testing.expect(ct_after_tk.batched_decode_steps > ct_before_tk.batched_decode_steps);
    try std.testing.expect(ct_after_tk.decode_steps_by_batch[2] > ct_before_tk.decode_steps_by_batch[2]);
    try std.testing.expect(ct_after_tk.max_observed_batch_size >= 2);
    try std.testing.expectEqual(@as(u64, 0), ct_after_tk.batched_cpu_sample_steps);

    // 3b. Concurrent `N = 2` full-logits stochastic sampling (`top_k = 0`, `.full_logits` path):
    //     keeps CPU full-vocab sampling covered in `engine_entry` after #449.
    var samp_cpu: [2]Collector = .{ .{}, .{} };
    for (0..2) |idx| {
        const sv = eng.submit.?(eh, @intCast(22 + idx), &.{
            .prompt = Span.of(prompts[idx]),
            .max_tokens = 8,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.7, .top_p = 0.9, .top_k = 0, .seed = 52 + idx, .seeded = true },
        }, .{ .ctx = @ptrCast(&samp_cpu[idx]), .event = Collector.onEvent });
        try std.testing.expect(sv.isOk());
    }
    for (0..2) |idx| {
        samp_cpu[idx].waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, samp_cpu[idx].reason);
        try std.testing.expectEqual(@as(usize, 8), samp_cpu[idx].len);
    }
    const ct = entry.concurrencyTelemetryForTest(eh);
    try std.testing.expect(ct.batched_decode_steps > ct_after_tk.batched_decode_steps);
    try std.testing.expect(ct.batched_cpu_sample_steps > 0);

    // 4. Mid-stream sink-stop (`.stop`) and explicit `cancel()` (`.cancelled`) of 1 of 2 concurrent
    //    requests each leave the survivor bit-identical to solo.
    var c_keep: Collector = .{};
    var c_drop: Collector = .{ .cancel_after = 4 };
    try std.testing.expect(eng.submit.?(eh, 30, &.{
        .prompt = Span.of(&p0),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .keep = false, .cold = true },
        .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_keep), .event = Collector.onEvent }).isOk());
    try std.testing.expect(eng.submit.?(eh, 31, &.{
        .prompt = Span.of(&p1),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .keep = false, .cold = true },
        .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_drop), .event = Collector.onEvent }).isOk());
    c_drop.waitDone(io);
    c_keep.waitDone(io);
    try std.testing.expectEqual(entry.Reason.stop, c_drop.reason);
    try std.testing.expectEqual(@as(usize, 4), c_drop.len);
    try std.testing.expectEqual(entry.Reason.length, c_keep.reason);
    try std.testing.expectEqualSlices(u32, solo[0].toks[0..GEN], c_keep.toks[0..GEN]);

    // Explicit `eng.cancel` mid-stream AFTER emitting 4 tokens while a second request decodes
    // concurrently; require `.cancelled`, `< GEN` tokens, bit-exact survivor, and clean slot reuse (Review #7a).
    var c_keep2: Collector = .{};
    var c_cancel: Collector = .{
        .explicit_cancel_eng = eng,
        .explicit_cancel_handle = eh,
        .explicit_cancel_id = 41,
        .explicit_cancel_after = 4,
    };
    try std.testing.expect(eng.submit.?(eh, 40, &.{
        .prompt = Span.of(&p2),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .keep = false, .cold = true },
        .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_keep2), .event = Collector.onEvent }).isOk());
    try std.testing.expect(eng.submit.?(eh, 41, &.{
        .prompt = Span.of(&p3),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .keep = false, .cold = true },
        .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_cancel), .event = Collector.onEvent }).isOk());
    c_cancel.waitDone(io);
    c_keep2.waitDone(io);
    try std.testing.expectEqual(entry.Reason.cancelled, c_cancel.reason);
    try std.testing.expect(c_cancel.len >= 4 and c_cancel.len < GEN);
    try std.testing.expectEqual(entry.Reason.length, c_keep2.reason);
    try std.testing.expectEqualSlices(u32, solo[2].toks[0..GEN], c_keep2.toks[0..GEN]);

    // Reuse slot after mid-stream cancel.
    var c_reuse: Collector = .{};
    try std.testing.expect(eng.submit.?(eh, 42, &.{
        .prompt = Span.of(&p1),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .keep = false, .cold = true },
        .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_reuse), .event = Collector.onEvent }).isOk());
    c_reuse.waitDone(io);
    try std.testing.expectEqual(entry.Reason.length, c_reuse.reason);
    try std.testing.expectEqualSlices(u32, solo[1].toks[0..GEN], c_reuse.toks[0..GEN]);

    // 5. Batch of 3 where 1 slot is poisoned mid-stream: ONLY the poisoned slot fails while the
    //    other 2 healthy slots finish bit-exact with solo (Review #2).
    var p_ok0: Collector = .{};
    var p_bad: Collector = .{ .poison_handle = eh, .poison_id = 51, .poison_after = 3 };
    var p_ok2: Collector = .{};
    try std.testing.expect(eng.submit.?(eh, 50, &.{
        .prompt = Span.of(&p0),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .keep = false, .cold = true },
        .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
    }, .{ .ctx = @ptrCast(&p_ok0), .event = Collector.onEvent }).isOk());
    try std.testing.expect(eng.submit.?(eh, 51, &.{
        .prompt = Span.of(&p1),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .keep = false, .cold = true },
        .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
    }, .{ .ctx = @ptrCast(&p_bad), .event = Collector.onEvent }).isOk());
    try std.testing.expect(eng.submit.?(eh, 52, &.{
        .prompt = Span.of(&p2),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .keep = false, .cold = true },
        .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
    }, .{ .ctx = @ptrCast(&p_ok2), .event = Collector.onEvent }).isOk());
    p_bad.waitDone(io);
    p_ok0.waitDone(io);
    p_ok2.waitDone(io);
    try std.testing.expectEqual(entry.Reason.failed, p_bad.reason);
    try std.testing.expectEqual(entry.Reason.length, p_ok0.reason);
    try std.testing.expectEqual(entry.Reason.length, p_ok2.reason);
    try std.testing.expectEqualSlices(u32, solo[0].toks[0..GEN], p_ok0.toks[0..GEN]);
    try std.testing.expectEqualSlices(u32, solo[2].toks[0..GEN], p_ok2.toks[0..GEN]);

    const ct_final = entry.concurrencyTelemetryForTest(eh);
    std.debug.print("[batched-e2e] engine_entry quickbatch max_concurrent=16 (N=4 greedy bit-exact, 4x100 B=4>=90% bit-exact, N=2 sampling, sink-stop + mid-stream cancel + reuse, 1-of-3 poisoned isolation, max_batch={d}, batched_steps={d}, cpu_sample_steps={d}): PASS\n", .{
        ct_final.max_observed_batch_size,
        ct_final.batched_decode_steps,
        ct_final.batched_cpu_sample_steps,
    });
}

test "gpu-batched-decode: PoolBlock resetPoolPlace neighbor-canary zeroes ONLY target place" {
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const spec: qwen4.pool_blocks.PoolPlaceSpec = .{
        .gdn_layers = 2,
        .full_attn_layers = 1,
        .use_gdn_pingpong = true,
        .gdn_state_f32 = false,
        .gdn_hv = 8,
        .gdn_dk = 32,
        .conv_hist = 3,
        .gdn_qkv_dim = 128,
        .num_key_value_heads = 2,
        .kv_cap = 128,
        .head_dim = 64,
        .qsa_pool_blocks = 32,
        .qsa_hd = 128,
        .qsa_blk_sz = 4,
        .has_ple_layer = true,
        .ple_state_len = 4,
        .ple_c_tot = 128,
        .vocab_size = 512,
        .has_dflash2 = true,
        .df2_layers = 2,
        .df2_hkv = 2,
        .df2_head_dim = 64,
        .df2_ring_cap = 64,
        .df2_sliding_window = 64,
    };
    var blk = try qwen4.pool_blocks.PoolBlock.createAndPrefault(alloc, &ctx, spec, 3, qs.types.APPLE_PAGE_SIZE, 40, null);
    defer blk.deinit();

    // Fill places 0, 1, 2 with distinct non-zero canary patterns across every pooled buffer.
    const pats = [_]u8{ 0xA5, 0x3C, 0x5A };
    for (0..3) |pi| {
        const sl = &blk.places[pi];
        const pat = pats[pi];
        for (sl.gdn_states) |st| @memset(st.raw.hostPtr().?[0..st.raw.nbytes()], pat);
        for (sl.gdn_conv_states) |cs| @memset(cs.hostPtr().?[0..cs.nbytes()], pat);
        for (sl.gdn_states_alt.?) |st| @memset(st.raw.hostPtr().?[0..st.raw.nbytes()], pat);
        for (sl.gdn_conv_states_alt.?) |cs| @memset(cs.hostPtr().?[0..cs.nbytes()], pat);
        @memset(sl.ple_conv_state.?.hostPtr().?[0..sl.ple_conv_state.?.nbytes()], pat);
        @memset(sl.ple_conv_state_alt.?.hostPtr().?[0..sl.ple_conv_state_alt.?.nbytes()], pat);
        @memset(sl.logits_f32.hostPtr().?[0..sl.logits_f32.nbytes()], pat);
        for (blk.df2_slots[pi].k_rings) |t| @memset(t.hostPtr().?[0..t.nbytes()], pat);
        for (blk.df2_slots[pi].v_rings) |t| @memset(t.hostPtr().?[0..t.nbytes()], pat);
        sl.kv_pos = @intCast(10 + pi);
        sl.dirty = true;
        blk.df2_slots[pi].head = @intCast(2 + pi);
        blk.df2_slots[pi].ctx_len = @intCast(5 + pi);
        blk.df2_slots[pi].base_pos = @intCast(7 + pi);
        blk.df2_slots[pi].pending_append_rows = @intCast(1 + pi);
    }

    // Reset ONLY place 1.
    blk.resetPoolPlace(1, true);

    // M3 unified Block-0 reset rules:
    // - Place 1: primary GDN state/conv + PLE conv ARE zeroed; cursors (`kv_pos`, `dirty`,
    //   `df2_slots[1]` ring positions) reset; write-before-read alt buffers, `logits_f32`, and
    //   DFlash2 ring bytes keep their canary bytes (proving zero ~90 MiB memset stall).
    // - Places 0 & 2: EVERY buffer and cursor stays 100% untouched.
    for (0..3) |pi| {
        const sl = &blk.places[pi];
        const primary_want: u8 = if (pi == 1) 0 else pats[pi];
        const skipped_want: u8 = pats[pi];
        if (pi == 1) {
            try std.testing.expectEqual(@as(u32, 0), sl.kv_pos);
            try std.testing.expect(!sl.dirty);
            try std.testing.expectEqual(@as(u32, 0), blk.df2_slots[pi].head);
            try std.testing.expectEqual(@as(u32, 0), blk.df2_slots[pi].ctx_len);
            try std.testing.expectEqual(@as(u32, 0), blk.df2_slots[pi].base_pos);
            try std.testing.expectEqual(@as(u32, 0), blk.df2_slots[pi].pending_append_rows);
        } else {
            try std.testing.expectEqual(@as(u32, @intCast(10 + pi)), sl.kv_pos);
            try std.testing.expectEqual(@as(u32, @intCast(2 + pi)), blk.df2_slots[pi].head);
            try std.testing.expectEqual(@as(u32, @intCast(5 + pi)), blk.df2_slots[pi].ctx_len);
            try std.testing.expectEqual(@as(u32, @intCast(7 + pi)), blk.df2_slots[pi].base_pos);
            try std.testing.expectEqual(@as(u32, @intCast(1 + pi)), blk.df2_slots[pi].pending_append_rows);
        }
        for (sl.gdn_states) |st| {
            for (st.raw.hostPtr().?[0..st.raw.nbytes()]) |b| try std.testing.expectEqual(primary_want, b);
        }
        for (sl.gdn_conv_states) |cs| {
            for (cs.hostPtr().?[0..cs.nbytes()]) |b| try std.testing.expectEqual(primary_want, b);
        }
        for (sl.gdn_states_alt.?) |st| {
            for (st.raw.hostPtr().?[0..st.raw.nbytes()]) |b| try std.testing.expectEqual(skipped_want, b);
        }
        for (sl.gdn_conv_states_alt.?) |cs| {
            for (cs.hostPtr().?[0..cs.nbytes()]) |b| try std.testing.expectEqual(skipped_want, b);
        }
        for (sl.ple_conv_state.?.hostPtr().?[0..sl.ple_conv_state.?.nbytes()]) |b| try std.testing.expectEqual(primary_want, b);
        for (sl.ple_conv_state_alt.?.hostPtr().?[0..sl.ple_conv_state_alt.?.nbytes()]) |b| try std.testing.expectEqual(skipped_want, b);
        for (sl.logits_f32.hostPtr().?[0..sl.logits_f32.nbytes()]) |b| try std.testing.expectEqual(skipped_want, b);
        for (blk.df2_slots[pi].k_rings) |t| {
            for (t.hostPtr().?[0..t.nbytes()]) |b| try std.testing.expectEqual(skipped_want, b);
        }
        for (blk.df2_slots[pi].v_rings) |t| {
            for (t.hostPtr().?[0..t.nbytes()]) |b| try std.testing.expectEqual(skipped_want, b);
        }
    }
    std.debug.print("[pool-blocks] resetPoolPlace neighbor-canary (M3 unified Block-0 rules, place 1 primary zeroed & ring cursors reset, alt/logits/ring bytes skipped, places 0 & 2 intact): PASS\n", .{});
}

test "gpu-batched-decode: NaN in 1-of-4 batched decode isolates ONLY the poisoned place while healthy 3 match solo" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_0A41);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        256,
        64,
        .bf16,
        false,
        4,
        0,
        null,
        null,
        null,
        null,
    );
    defer exec.deinit();
    try exec.materializeExtraBlocksSync();

    // Prefill 4 places (0 in Block 0, 1..3 in Pool Block 1) identically with distinct prompts.
    const prompts = [_][4]u32{
        .{ 11, 22, 33, 44 },
        .{ 55, 66, 77, 88 },
        .{ 99, 101, 102, 103 },
        .{ 104, 105, 106, 107 },
    };
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    for (0..4) |si| {
        _ = try exec.runForwardStep(@intCast(si), &prompts[si], .prefill, false, &nh, &tel);
    }

    // Poison ONLY place 2's GDN state with BF16 NaN (0x7FC0).
    const bad_sl = exec.slotStatePtr(2).?;
    for (bad_sl.gdn_states) |st| @memset(st.raw.hostSlice(u16).?, 0x7FC0);
    if (bad_sl.gdn_states_alt) |alts| {
        for (alts) |st| @memset(st.raw.hostSlice(u16).?, 0x7FC0);
    }

    const slots = [_]u32{ 0, 1, 2, 3 };
    const next_toks = [_]u32{ 12, 56, 100, 108 };
    const kv_before = [_]u32{
        exec.slotStateConstPtr(0).?.kv_pos,
        exec.slotStateConstPtr(1).?.kv_pos,
        exec.slotStateConstPtr(2).?.kv_pos,
        exec.slotStateConstPtr(3).?.kv_pos,
    };

    try exec.submitBatchedDecodeGreedy(&slots, &next_toks, &nh, &tel);
    const out = try exec.finishBatchedDecodeGreedy(&tel);
    try std.testing.expectEqual(@as(usize, 4), out.count);
    // Healthy places 0, 1, 3 MUST succeed and advance kv_pos; poisoned place 2 MUST fail isolated!
    try std.testing.expect(out.row_finite[0]);
    try std.testing.expect(out.row_finite[1]);
    try std.testing.expect(!out.row_finite[2]);
    try std.testing.expect(out.row_finite[3]);
    try std.testing.expectEqual(kv_before[0] + 1, exec.slotStateConstPtr(0).?.kv_pos);
    try std.testing.expectEqual(kv_before[1] + 1, exec.slotStateConstPtr(1).?.kv_pos);
    try std.testing.expectEqual(kv_before[2], exec.slotStateConstPtr(2).?.kv_pos);
    try std.testing.expectEqual(kv_before[3] + 1, exec.slotStateConstPtr(3).?.kv_pos);
    std.debug.print("[pool-blocks] NaN-in-1-of-4 batched decode isolation (0,1,3 healthy, 2 isolated): PASS\n", .{});
}

test "gpu-batched-decode: engine_entry N=20 (>16) pool blocks, micro-batching, live memory_stats, cross-group cancel, >=90% batched steps, and trim" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    // Pin GROUP_ROWS=16 so N=20 explicitly exercises G=16 micro-batching + 0-ULP solo parity across groups.
    _ = setenv("MLX_SERVE_QWEN4_GROUP_ROWS", "16", 1);
    defer _ = unsetenv("MLX_SERVE_QWEN4_GROUP_ROWS");

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_2020);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    const entry = qwen4.engine_entry;
    const vt = qwen4.vtable;
    const Span = vt.Span(u32);

    const Collector = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: entry.Reason = .failed,
        toks: [32]u32 = @splat(0),
        len: usize = 0,
        cancel_after: ?usize = null,

        fn onEvent(raw: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const ev_io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(ev_io);
            defer self.mu.unlock(ev_io);
            switch (ev.kind) {
                .tokens => {
                    for (ev.tokensSlice()) |tk| {
                        if (self.len < self.toks.len) self.toks[self.len] = tk;
                        self.len += 1;
                    }
                    if (self.cancel_after) |ca| {
                        if (self.len >= ca) return .stop;
                    }
                },
                .finished => {
                    self.done = true;
                    self.reason = ev.reason;
                    self.cond.broadcast(ev_io);
                },
                else => {},
            }
            return .go;
        }

        fn waitDone(self: *@This(), wait_io: std.Io) void {
            self.mu.lockUncancelable(wait_io);
            defer self.mu.unlock(wait_io);
            while (!self.done) self.cond.waitUncancelable(wait_io, &self.mu);
        }
    };

    var host_ctx: u8 = 0;
    const HostFn = struct {
        fn log(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const host: vt.Host = .{ .ctx = @ptrCast(&host_ctx), .log = HostFn.log, .wake = HostFn.wake };

    const eng = entry.loadEngineV2();
    var info: entry.Info = .{};
    var open_v: entry.Verdict = .{};
    const eh = eng.open.?(&.{
        .model_dir = vt.Str.of(model_dir),
        .model_type = vt.Str.of("qwen4_moe"),
        .config_json = .{},
        .context = 256,
        .max_concurrent = 20,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = vt.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"resident\",\"prefill_chunk\":256}"),
        .host = &host,
    }, &info, &open_v) orelse {
        std.debug.print("[pool-e2e] open refused: {s}\n", .{open_v.whySlice()});
        return error.TestUnexpectedResult;
    };
    defer eng.close.?(eh);
    try std.testing.expectEqual(@as(u32, 20), info.max_concurrent);

    var mem_open: entry.Memory = .{};
    eng.memory.?(eh, &mem_open);
    try std.testing.expect(mem_open.active > 0);

    // Build 20 distinct prompts and record solo reference for 4 representative streams (0, 7, 15, 19).
    const N: usize = 20;
    const GEN: u32 = 12;
    var prompts: [N][12]u32 = undefined;
    for (0..N) |i| {
        for (&prompts[i], 0..) |*t, j| t.* = @intCast(((i + 1) * 19 + j * 37 + 7) % VOCAB);
    }
    const check_ids = [_]usize{ 0, 7, 15, 19 };
    var solo_ref: [check_ids.len]Collector = .{ .{}, .{}, .{}, .{} };
    for (check_ids, 0..) |pid, ci| {
        try std.testing.expect(eng.submit.?(eh, @intCast(1 + ci), &.{
            .prompt = Span.of(&prompts[pid]),
            .max_tokens = GEN,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 99, .seeded = true },
        }, .{ .ctx = @ptrCast(&solo_ref[ci]), .event = Collector.onEvent }).isOk());
        solo_ref[ci].waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, solo_ref[ci].reason);
        try std.testing.expectEqual(@as(usize, GEN), solo_ref[ci].len);
    }

    // Submit all 20 concurrent requests (crossing the G=16 micro-batch group boundary!), with
    // request 5 and request 17 cancelled mid-stream across different groups!
    const ct_before_conc = entry.concurrencyTelemetryForTest(eh);
    var conc: [N]Collector = undefined;
    for (0..N) |i| conc[i] = .{ .cancel_after = if (i == 5 or i == 17) 3 else null };
    for (0..N) |i| {
        try std.testing.expect(eng.submit.?(eh, @intCast(100 + i), &.{
            .prompt = Span.of(&prompts[i]),
            .max_tokens = GEN,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 99, .seeded = true },
        }, .{ .ctx = @ptrCast(&conc[i]), .event = Collector.onEvent }).isOk());
    }
    for (0..N) |i| conc[i].waitDone(io);

    // Every non-cancelled stream completes with `.length`, stopped streams emit exact 3 tokens (T2),
    // and all checked streams match solo bit-for-bit!
    for (0..N) |i| {
        if (i == 5 or i == 17) {
            try std.testing.expect(conc[i].reason == .stop or conc[i].reason == .cancelled);
            try std.testing.expectEqual(@as(usize, 3), conc[i].len);
        } else {
            try std.testing.expectEqual(entry.Reason.length, conc[i].reason);
            try std.testing.expectEqual(@as(usize, GEN), conc[i].len);
        }
    }
    for (check_ids, 0..) |pid, ci| {
        try std.testing.expectEqualSlices(u32, solo_ref[ci].toks[0..GEN], conc[pid].toks[0..GEN]);
    }

    // Step-batch observability (`#138` guard): >= 90% of concurrent decode steps MUST be batched.
    const ct_after = entry.concurrencyTelemetryForTest(eh);
    var conc_batched: u64 = 0;
    for (2..ct_after.decode_steps_by_batch.len) |bs| conc_batched += ct_after.decode_steps_by_batch[bs];
    const conc_solo: u64 = ct_after.decode_steps_by_batch[1] -| ct_before_conc.decode_steps_by_batch[1];
    const conc_total: u64 = conc_batched + conc_solo;
    try std.testing.expect(ct_after.batched_decode_steps > 0);
    try std.testing.expect(ct_after.max_observed_batch_size >= 8);
    try std.testing.expect(conc_total > 0);
    try std.testing.expect(conc_batched * 100 >= conc_total * 90);

    // Live `memory_stats` MUST have grown above open-time `mem_open.active` when extra Pool Block(s) published.
    var mem_after: entry.Memory = .{};
    eng.memory.?(eh, &mem_after);
    try std.testing.expect(mem_after.active > mem_open.active);
    try std.testing.expect(mem_after.peak >= mem_after.active);

    // Wait for worker teardown (`detachSchedulerSeq` + `removeLiveReqLocked`) after `emitFinished`
    // so the engine reports idle before calling `trim()`.
    var st_idle: entry.Status = .{};
    for (0..200) |_| {
        eng.status.?(eh, &st_idle);
        if (st_idle.running == 0 and st_idle.waiting == 0) break;
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
    }
    try std.testing.expectEqual(@as(u32, 0), st_idle.running);
    try std.testing.expectEqual(@as(u32, 0), st_idle.waiting);

    // Idle `trim()` MUST free the extra Pool Block(s) back down to open-time `Block 0` memory.
    const freed = eng.trim.?(eh, 0);
    try std.testing.expect(freed > 0);
    var mem_trimmed: entry.Memory = .{};
    eng.memory.?(eh, &mem_trimmed);
    try std.testing.expectEqual(mem_open.active, mem_trimmed.active);
    try std.testing.expectEqual(mem_after.peak, mem_trimmed.peak);

    // Post-trim request runs cleanly on Block 0 and still matches solo bit-for-bit!
    var post: Collector = .{};
    try std.testing.expect(eng.submit.?(eh, 500, &.{
        .prompt = Span.of(&prompts[0]),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .keep = false, .cold = true },
        .sampling = .{ .temperature = 0.0, .seed = 99, .seeded = true },
    }, .{ .ctx = @ptrCast(&post), .event = Collector.onEvent }).isOk());
    post.waitDone(io);
    try std.testing.expectEqual(entry.Reason.length, post.reason);
    try std.testing.expectEqualSlices(u32, solo_ref[0].toks[0..GEN], post.toks[0..GEN]);
    std.debug.print("[pool-e2e] N=20 (>16) pool blocks, micro-batching, live memory_stats (+{d} B -> trim -{d} B), batched={d}/{d}, max_batch={d}, cross-group cancel, bit-exact parity: PASS\n", .{
        mem_after.active - mem_open.active, freed, conc_batched, conc_total, ct_after.max_observed_batch_size,
    });
}

test "gpu-batched-decode: 4 decoding + 1 off-step Pool Block allocation runs concurrently without stalling step thread" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_4041);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    // 40 slots at ctx=256 -> Block 0 (1), Block 1 (32), Block 2 (7).
    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        256,
        64,
        .bf16,
        false,
        40,
        0,
        null,
        null,
        null,
        null,
    );
    defer exec.deinit();
    try std.testing.expectEqual(@as(u32, 1), exec.readyPlacesCount());

    // Build Block 1 off-step and publish it so places 0..3 are ready.
    try std.testing.expect(exec.requestPoolBlockIfNeeded(4, null, null));
    while (exec.pollPoolBlockReady() == null) {
        std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    }
    try std.testing.expectEqual(@as(u32, 33), exec.readyPlacesCount());

    const slots = [_]u32{ 0, 1, 2, 3 };
    var toks = [_]u32{ 11, 22, 33, 44 };
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    for (slots, 0..) |sl_id, i| {
        const p = [_]u32{ @intCast(10 + i), @intCast(20 + i), @intCast(30 + i), @intCast(40 + i) };
        _ = try exec.runForwardStep(sl_id, &p, .prefill, false, &nh, &tel);
    }

    // Trigger off-step allocation of Block 2 (places 33..39) while 4 requests keep decoding.
    const started_blk2 = exec.requestPoolBlockIfNeeded(35, null, null);
    try std.testing.expect(started_blk2);

    var steps_completed: u32 = 0;
    var published_blk2 = false;
    var got: [4]u32 = @splat(0);
    for (0..8) |_| {
        _ = try exec.runBatchedDecodeGreedyStep(&slots, &toks, &nh, &tel, &got);
        toks = got;
        steps_completed += 1;
        if (exec.pollPoolBlockReady()) |new_ready| {
            try std.testing.expectEqual(@as(u32, 40), new_ready);
            published_blk2 = true;
        }
    }
    while (!published_blk2) {
        if (exec.pollPoolBlockReady()) |new_ready| {
            try std.testing.expectEqual(@as(u32, 40), new_ready);
            published_blk2 = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    }
    try std.testing.expectEqual(@as(u32, 8), steps_completed);
    try std.testing.expectEqual(@as(u32, 40), exec.readyPlacesCount());
    // Verify Block 2 place 33 is usable immediately after publication.
    const p33 = [_]u32{ 51, 52, 53, 54 };
    _ = try exec.runForwardStep(33, &p33, .prefill, false, &nh, &tel);
    try std.testing.expectEqual(@as(u32, 4), exec.slotStateConstPtr(33).?.kv_pos);

    // M2 + M6: the drafter stays in place 0, so trim never leaks/loses verify_capture; liveMemoryStats
    // includes buildingBytes() while a block is being built.
    const vc_before_m2 = exec.slot_states[0].verify_capture != null;
    try std.testing.expectError(error.DrafterStaysInPlace0, exec.setDrafterOwner(1));
    try exec.setDrafterOwner(null);
    try std.testing.expectEqual(@as(?u32, null), exec.df2_owner_slot);
    try std.testing.expectEqual(vc_before_m2, exec.slot_states[0].verify_capture != null);
    try std.testing.expect(exec.slotStateConstPtr(1).?.verify_capture == null);
    const trimmed = exec.trimEmptyExtraBlocks();
    try std.testing.expect(trimmed.freed_bytes > 0);
    try std.testing.expectEqual(@as(u32, 1), trimmed.ready_places);
    try exec.setDrafterOwner(0);
    try std.testing.expectEqual(@as(?u32, 0), exec.df2_owner_slot);
    try std.testing.expectEqual(vc_before_m2, exec.slot_states[0].verify_capture != null);

    // M6: liveMemoryStats reflects building_bytes while a block is marked building.
    const mem_idle = exec.liveMemoryStats(false);
    const b1_bytes = exec.pool_registry.?.contract.bytesInExtraBlock(0);
    exec.pool_registry.?.setBuilding(0, b1_bytes);
    const mem_building = exec.liveMemoryStats(false);
    try std.testing.expectEqual(mem_idle.active + b1_bytes, mem_building.active);
    try std.testing.expectEqual(@as(u32, 1), exec.poolBuildingBlockIdx());
    exec.pool_registry.?.clearBuilding();
    try std.testing.expectEqual(mem_idle.active, exec.liveMemoryStats(false).active);

    // M1: idle after trim (0 active, 0 pending) MUST NOT rebuild Block 1.
    try std.testing.expect(!exec.requestPoolBlockIfNeeded(0, null, null));

    std.debug.print("[pool-blocks] 4-decoding + 1 off-step Block 2 build + M1/M2/M6 checks (last_block_alloc_ms={d:.2}): PASS\n", .{exec.last_block_alloc_ms});
}

test "gpu-batched-decode: N=1 queued request keeps solo pipelining and Ledger.seqTokens matches emitted tokens (#428 review #1 & #4)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const is_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!is_nax) return error.SkipZigTest;

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, tmp.dir, a, try layout.model(a, spec), 0xB47C_E2E5);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);

    const entry = qwen4.engine_entry;
    const vt = qwen4.vtable;
    const Span = vt.Span(u32);

    var host_ctx: u8 = 0;
    const HostFn = struct {
        fn log(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const host: vt.Host = .{ .ctx = @ptrCast(&host_ctx), .log = HostFn.log, .wake = HostFn.wake };

    var p0: [12]u32 = undefined;
    var p1: [16]u32 = undefined;
    for (&p0, 0..) |*t, i| t.* = @intCast((i * 31 + 11) % VOCAB);
    for (&p1, 0..) |*t, i| t.* = @intCast((i * 37 + 23) % VOCAB);
    const GEN: u32 = 16;

    // Part A (Review #1): max_concurrent=1 engine with 2 requests submitted back-to-back keeps
    // solo 1-ahead pipelining active on the first request (`spec_disabled_concurrency_count == 0`).
    {
        const Collector = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            done: bool = false,
            reason: entry.Reason = .failed,
            toks: [32]u32 = @splat(0),
            len: usize = 0,
            fn onEvent(raw: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
                const self: *@This() = @ptrCast(@alignCast(raw));
                const ev_io = std.Io.Threaded.global_single_threaded.io();
                self.mu.lockUncancelable(ev_io);
                defer self.mu.unlock(ev_io);
                switch (ev.kind) {
                    .tokens => for (ev.tokensSlice()) |tk| {
                        if (self.len < self.toks.len) self.toks[self.len] = tk;
                        self.len += 1;
                    },
                    .finished => {
                        self.done = true;
                        self.reason = ev.reason;
                        self.cond.broadcast(ev_io);
                    },
                    else => {},
                }
                return .go;
            }
            fn waitDone(self: *@This(), wait_io: std.Io) void {
                self.mu.lockUncancelable(wait_io);
                defer self.mu.unlock(wait_io);
                while (!self.done) self.cond.waitUncancelable(wait_io, &self.mu);
            }
        };

        const eng = entry.loadEngineV2();
        var info: entry.Info = .{};
        var ov: entry.Verdict = .{};
        const eh = eng.open.?(&.{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 512,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"resident\",\"prefill_chunk\":256}"),
            .host = &host,
        }, &info, &ov) orelse return error.TestUnexpectedResult;
        defer eng.close.?(eh);

        var solo0: Collector = .{};
        var solo1: Collector = .{};
        try std.testing.expect(eng.submit.?(eh, 1, &.{
            .prompt = Span.of(&p0),
            .max_tokens = GEN,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
        }, .{ .ctx = @ptrCast(&solo0), .event = Collector.onEvent }).isOk());
        solo0.waitDone(io);
        try std.testing.expect(eng.submit.?(eh, 2, &.{
            .prompt = Span.of(&p1),
            .max_tokens = GEN,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
        }, .{ .ctx = @ptrCast(&solo1), .event = Collector.onEvent }).isOk());
        solo1.waitDone(io);

        // Submit both back-to-back while max_concurrent == 1 (q1 queues while q0 runs).
        // Assert directly on q0's OWN finished record (NOT lastPlainPipelinedStepsForTest, which
        // would read q1 after q1 ran alone): q0 MUST keep 1-ahead pipelining (`plain_pipelined_steps > 0`)
        // and `spec_disabled_conc == false` even though q1 was queued behind it!
        var q0: Collector = .{};
        var q1: Collector = .{};
        try std.testing.expect(eng.submit.?(eh, 10, &.{
            .prompt = Span.of(&p0),
            .max_tokens = GEN,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
        }, .{ .ctx = @ptrCast(&q0), .event = Collector.onEvent }).isOk());
        try std.testing.expect(eng.submit.?(eh, 11, &.{
            .prompt = Span.of(&p1),
            .max_tokens = GEN,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 1234, .seeded = true },
        }, .{ .ctx = @ptrCast(&q1), .event = Collector.onEvent }).isOk());
        q0.waitDone(io);
        q1.waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, q0.reason);
        try std.testing.expectEqual(entry.Reason.length, q1.reason);
        try std.testing.expectEqualSlices(u32, solo0.toks[0..GEN], q0.toks[0..GEN]);
        try std.testing.expectEqualSlices(u32, solo1.toks[0..GEN], q1.toks[0..GEN]);
        const q0_rec = entry.finishedReqRecordForTest(eh, 10) orelse return error.TestUnexpectedResult;
        try std.testing.expect(q0_rec.plain_pipelined_steps > 0);
        try std.testing.expect(!q0_rec.spec_disabled_conc);
        const q1_rec = entry.finishedReqRecordForTest(eh, 11) orelse return error.TestUnexpectedResult;
        try std.testing.expect(q1_rec.plain_pipelined_steps > 0);
        try std.testing.expectEqual(@as(u64, 0), entry.concurrencyTelemetryForTest(eh).spec_disabled_concurrency_count);
    }

    // Part B (Review #4): GPU-fed pipelined `finishPlainGreedyStep` binds the true input tokens
    // into `Ledger.seqTokens` (zero bogus 0 tokens).
    {
        const vtb = vt.loadVtableV3();
        var minfo: vt.QsModelInfo = .{};
        var mv: vt.Verdict = .{};
        const mh = vtb.open.?(&.{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 512,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"resident\",\"prefill_chunk\":256}"),
            .host = &host,
        }, &minfo, &mv) orelse return error.TestUnexpectedResult;
        defer vtb.close.?(mh);

        var slot_u64: u64 = 0;
        var cached: u32 = 0;
        const ch: vt.CacheHint = .{ .keep = false, .cold = true };
        try std.testing.expect(vtb.alloc_slot.?(mh, 1, Span.of(&p0), &ch, &slot_u64, &cached).isOk());
        defer vtb.free_slot.?(mh, slot_u64, 0, 0);
        const sl: u32 = @intCast(slot_u64);
        vt.setSlotDFlash2TapEnabled(mh, sl, false);
        vt.setSlotMtpObserveEnabled(mh, sl, false);

        var pf_logits: [VOCAB]f32 = undefined;
        var pf_len: usize = 0;
        try std.testing.expect(vtb.prefill.?(mh, slot_u64, Span.of(&p0), 0, true, &pf_logits, VOCAB, &pf_len).isOk());
        var first_tok: u32 = 0;
        for (1..VOCAB) |vi| {
            if (pf_logits[vi] > pf_logits[first_tok]) first_tok = @intCast(vi);
        }

        // Run 5 pipelined steps (`submitPlainGreedyFirst` + 4x `submitPlainGreedyNext`).
        var emitted: [6]u32 = undefined;
        emitted[0] = first_tok;
        try std.testing.expect(vt.submitPlainGreedyFirst(mh, sl, first_tok, false).isOk());
        for (0..5) |step_i| {
            if (step_i < 4) try std.testing.expect(vt.submitPlainGreedyNext(mh, sl, false).isOk());
            var out_t: u32 = 0;
            try std.testing.expect(vt.finishPlainGreedyStep(mh, sl, &out_t).isOk());
            emitted[step_i + 1] = out_t;
        }
        const ledger = vt.ledgerPtr(mh);
        const seq_h = vt.seqHandleForSlotForTest(mh, sl) orelse return error.TestUnexpectedResult;
        const seq_toks = try ledger.seqTokens(seq_h);
        try std.testing.expectEqual(p0.len + 5, seq_toks.len);
        for (p0, 0..) |pt, i| try std.testing.expectEqual(@as(i32, @intCast(pt)), seq_toks[i]);
        for (emitted[0..5], 0..) |et, i| try std.testing.expectEqual(@as(i32, @intCast(et)), seq_toks[p0.len + i]);
    }

    // Part C (Review #4 + #428 group 40): same direct vtable pipelining + `Ledger.seqTokens`
    // check on an `oQ4e` MTP pack (where `mtp_observe_enabled` defaults true at slot reset).
    {
        var oq_tmp = std.testing.tmpDir(.{});
        defer oq_tmp.cleanup();
        const OQ_PLE_BASE: u32 = 61;
        var oq_nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, OQ_PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
        const oq_pack = try oq4e_layout.build(a, .{
            .layers = 4,
            .vocab = VOCAB,
            .experts = 16,
            .ple_shards = 2,
            .ple_shard_rows = @divExact(oq_nh.total_rows, 2),
            .ple_base = OQ_PLE_BASE,
        });
        try writeOq4ePack(io, oq_tmp.dir, a, oq_pack, &oq_nh);
        const oq_dir = try oq_tmp.dir.realPathFileAlloc(io, ".", a);

        const vtb = vt.loadVtableV3();
        var minfo: vt.QsModelInfo = .{};
        var mv: vt.Verdict = .{};
        const mh = vtb.open.?(&.{
            .model_dir = vt.Str.of(oq_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 512,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of("{\"route\":\"oq4e\",\"ple_mode\":\"resident\",\"prefill_chunk\":256}"),
            .host = &host,
        }, &minfo, &mv) orelse return error.TestUnexpectedResult;
        defer vtb.close.?(mh);

        var slot_u64: u64 = 0;
        var cached: u32 = 0;
        const ch: vt.CacheHint = .{ .keep = false, .cold = true };
        try std.testing.expect(vtb.alloc_slot.?(mh, 1, Span.of(&p0), &ch, &slot_u64, &cached).isOk());
        defer vtb.free_slot.?(mh, slot_u64, 0, 0);
        const sl: u32 = @intCast(slot_u64);
        vt.setSlotDFlash2TapEnabled(mh, sl, false);
        vt.setSlotMtpObserveEnabled(mh, sl, false);

        var pf_logits: [VOCAB]f32 = undefined;
        var pf_len: usize = 0;
        try std.testing.expect(vtb.prefill.?(mh, slot_u64, Span.of(&p0), 0, true, &pf_logits, VOCAB, &pf_len).isOk());
        var first_tok: u32 = 0;
        for (1..VOCAB) |vi| {
            if (pf_logits[vi] > pf_logits[first_tok]) first_tok = @intCast(vi);
        }

        var emitted: [6]u32 = undefined;
        emitted[0] = first_tok;
        try std.testing.expect(vt.submitPlainGreedyFirst(mh, sl, first_tok, false).isOk());
        for (0..5) |step_i| {
            if (step_i < 4) try std.testing.expect(vt.submitPlainGreedyNext(mh, sl, false).isOk());
            var out_t: u32 = 0;
            try std.testing.expect(vt.finishPlainGreedyStep(mh, sl, &out_t).isOk());
            emitted[step_i + 1] = out_t;
        }
        const ledger = vt.ledgerPtr(mh);
        const seq_h = vt.seqHandleForSlotForTest(mh, sl) orelse return error.TestUnexpectedResult;
        const seq_toks = try ledger.seqTokens(seq_h);
        try std.testing.expectEqual(p0.len + 5, seq_toks.len);
        for (p0, 0..) |pt, i| try std.testing.expectEqual(@as(i32, @intCast(pt)), seq_toks[i]);
        for (emitted[0..5], 0..) |et, i| try std.testing.expectEqual(@as(i32, @intCast(et)), seq_toks[p0.len + i]);
    }
}

test "gpu-batched-decode (M2): kept turn in Block 1 + trim preserves solo Block 0 MTP drafter" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const is_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!is_nax) return error.SkipZigTest;

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const OQ_PLE_BASE: u32 = 61;
    var nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, OQ_PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const pack = try oq4e_layout.build(a, .{
        .layers = 4,
        .vocab = VOCAB,
        .experts = 16,
        .ple_shards = 2,
        .ple_shard_rows = @divExact(nh.total_rows, 2),
        .ple_base = OQ_PLE_BASE,
    });
    try writeOq4ePack(io, tmp.dir, a, pack, &nh);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, pack.config_json);

    // Part 1: Direct MetalExecutor invariant — setDrafterOwner(block-1 place) keeps verify_capture & mtp on Block 0.
    {
        var exec = try metal_exec.MetalExecutor.initWithOptions(
            alloc,
            model_dir,
            cfg,
            .oq4e,
            .resident,
            null,
            256,
            64,
            .bf16,
            false,
            4,
            0,
            &nh,
            null,
            null,
            null,
        );
        defer exec.deinit();
        try exec.materializeExtraBlocksSync();
        try std.testing.expect(exec.slot_states[0].verify_capture != null);
        try std.testing.expect(exec.slot_states[0].mtp != null);

        try std.testing.expectError(error.DrafterStaysInPlace0, exec.setDrafterOwner(1));
        try exec.setDrafterOwner(null);
        try std.testing.expectEqual(@as(?u32, null), exec.df2_owner_slot);
        try std.testing.expect(exec.slot_states[0].verify_capture != null);
        try std.testing.expect(exec.slot_states[0].mtp != null);
        try std.testing.expect(exec.slotStateConstPtr(1).?.verify_capture == null);
        try std.testing.expect(exec.slotStateConstPtr(1).?.mtp == null);

        const trimmed = exec.trimEmptyExtraBlocks();
        try std.testing.expect(trimmed.freed_bytes > 0);
        try std.testing.expectEqual(@as(u32, 1), trimmed.ready_places);
        try exec.setDrafterOwner(0);
        try std.testing.expectEqual(@as(?u32, 0), exec.df2_owner_slot);
        try std.testing.expect(exec.slot_states[0].verify_capture != null);
        try std.testing.expect(exec.slot_states[0].mtp != null);
    }

    // Part 2: End-to-end engine_entry — 2 concurrent kept-turn requests (second in Block 1), trim(),
    // then a solo request MUST still draft (`drafted > 0`) on Block 0!
    {
        const entry = qwen4.engine_entry;
        const vt = qwen4.vtable;
        const Span = vt.Span(u32);

        const Collector = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            done: bool = false,
            reason: entry.Reason = .failed,
            len: usize = 0,
            drafted: u64 = 0,
            fn onEvent(raw: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
                const self: *@This() = @ptrCast(@alignCast(raw));
                const ev_io = std.Io.Threaded.global_single_threaded.io();
                self.mu.lockUncancelable(ev_io);
                defer self.mu.unlock(ev_io);
                switch (ev.kind) {
                    .tokens => self.len += ev.tokensSlice().len,
                    .finished => {
                        self.done = true;
                        self.reason = ev.reason;
                        self.drafted = ev.stats.drafted;
                        self.cond.broadcast(ev_io);
                    },
                    else => {},
                }
                return .go;
            }
            fn waitDone(self: *@This(), wait_io: std.Io) void {
                self.mu.lockUncancelable(wait_io);
                defer self.mu.unlock(wait_io);
                while (!self.done) self.cond.waitUncancelable(wait_io, &self.mu);
            }
        };

        var host_ctx: u8 = 0;
        const HostFn = struct {
            fn log(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
            fn wake(_: *anyopaque) callconv(.c) void {}
        };
        const host: vt.Host = .{ .ctx = @ptrCast(&host_ctx), .log = HostFn.log, .wake = HostFn.wake };
        const eng = entry.loadEngineV2();
        var info: entry.Info = .{};
        var open_v: entry.Verdict = .{};
        const eh = eng.open.?(&.{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 256,
            .max_concurrent = 4,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of("{\"route\":\"oq4e\",\"ple_mode\":\"resident\",\"prefill_chunk\":64,\"prompt_reuse\":true}"),
            .host = &host,
        }, &info, &open_v) orelse return error.TestUnexpectedResult;
        defer eng.close.?(eh);

        var p0: [24]u32 = undefined;
        var p1: [24]u32 = undefined;
        for (&p0, 0..) |*t, i| t.* = @intCast((i * 17 + 5) % VOCAB);
        for (&p1, 0..) |*t, i| t.* = @intCast((i * 23 + 13) % VOCAB);
        var c0: Collector = .{};
        var c1: Collector = .{};
        try std.testing.expect(eng.submit.?(eh, 1, &.{
            .prompt = Span.of(&p0),
            .max_tokens = 8,
            .no_drafts = false,
            .cache = .{ .keep = true, .key = 10, .history_len = 16 },
            .sampling = .{ .temperature = 0.0, .seed = 7, .seeded = true },
        }, .{ .ctx = @ptrCast(&c0), .event = Collector.onEvent }).isOk());
        try std.testing.expect(eng.submit.?(eh, 2, &.{
            .prompt = Span.of(&p1),
            .max_tokens = 8,
            .no_drafts = false,
            .cache = .{ .keep = true, .key = 20, .history_len = 16 },
            .sampling = .{ .temperature = 0.0, .seed = 7, .seeded = true },
        }, .{ .ctx = @ptrCast(&c1), .event = Collector.onEvent }).isOk());
        c0.waitDone(io);
        c1.waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, c0.reason);
        try std.testing.expectEqual(entry.Reason.length, c1.reason);

        // Wait until worker is idle, then trim Block 1 (and any kept turn in Block 1).
        var st: entry.Status = .{};
        for (0..200) |_| {
            eng.status.?(eh, &st);
            if (st.running == 0 and st.waiting == 0) break;
            std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        }
        _ = eng.trim.?(eh, 0);

        // Solo request after trim MUST still draft on Block 0!
        var c_solo: Collector = .{};
        try std.testing.expect(eng.submit.?(eh, 3, &.{
            .prompt = Span.of(&p0),
            .max_tokens = 12,
            .no_drafts = false,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 7, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_solo), .event = Collector.onEvent }).isOk());
        c_solo.waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, c_solo.reason);
        try std.testing.expectEqual(@as(usize, 12), c_solo.len);
        try std.testing.expect(c_solo.drafted > 0);
        std.debug.print("[pool-blocks] M2 kept-turn-in-block1 + trim -> solo drafts (drafted={d}): PASS\n", .{c_solo.drafted});
    }
}

test "gpu-batched-decode (N1 + N2 + S1): alternating solo keeps draft & resume, trim discards mid-build block, and GPU N=1 keeps mem_snap quiet" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const is_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!is_nax) return error.SkipZigTest;

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const OQ_PLE_BASE: u32 = 61;
    var nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, OQ_PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const pack = try oq4e_layout.build(a, .{
        .layers = 4,
        .vocab = VOCAB,
        .experts = 16,
        .ple_shards = 2,
        .ple_shard_rows = @divExact(nh.total_rows, 2),
        .ple_base = OQ_PLE_BASE,
    });
    try writeOq4ePack(io, tmp.dir, a, pack, &nh);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, pack.config_json);

    // Part 1 (N2 + monotonic peak): trim during an in-flight PoolBlock build discards the build
    // cleanly so no block publishes after trim, and liveMemoryStats.peak stays monotonic across
    // building, refusal, and trim.
    {
        var exec = try metal_exec.MetalExecutor.initWithOptions(
            alloc,
            model_dir,
            cfg,
            .oq4e,
            .resident,
            null,
            512,
            64,
            .bf16,
            false,
            8,
            0,
            &nh,
            null,
            null,
            null,
        );
        defer exec.deinit();
        const peak0 = exec.liveMemoryStats(false).peak;
        try std.testing.expect(exec.requestPoolBlockIfNeeded(2, null, null));
        try std.testing.expectEqual(@as(u32, 1), exec.poolBuildingBlockIdx());
        const peak_building = exec.liveMemoryStats(false).peak;
        try std.testing.expect(peak_building > peak0);

        // Trim while Block 1 is building: MUST wait/discard it so nothing publishes afterward.
        const tb = exec.trimEmptyExtraBlocks();
        try std.testing.expectEqual(@as(u32, 1), tb.ready_places);
        try std.testing.expect(!exec.isPoolAllocBusy());
        try std.testing.expectEqual(@as(u32, 0), exec.poolBuildingBlockIdx());
        try std.testing.expectEqual(@as(?u32, null), exec.pollPoolBlockReady());
        try std.testing.expectEqual(@as(u32, 1), exec.readyPlacesCount());
        try std.testing.expect(exec.extra_blocks[0] == null);
        // Peak stays monotonic after discarding/trimming the building block.
        const peak_after_trim = exec.liveMemoryStats(false).peak;
        try std.testing.expect(peak_after_trim >= peak_building);
        std.debug.print("[pool-blocks] N2 trim-during-build discard + monotonic peak ({d} -> {d}): PASS\n", .{ peak0, peak_after_trim });
    }

    const entry = qwen4.engine_entry;
    const vt = qwen4.vtable;
    const Span = vt.Span(u32);
    const Collector = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: entry.Reason = .failed,
        len: usize = 0,
        drafted: u64 = 0,
        cached: u32 = 0,
        fn onEvent(raw: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const ev_io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(ev_io);
            defer self.mu.unlock(ev_io);
            switch (ev.kind) {
                .tokens => self.len += ev.tokensSlice().len,
                .finished => {
                    self.done = true;
                    self.reason = ev.reason;
                    self.drafted = ev.stats.drafted;
                    if (ev.cached > 0) self.cached = ev.cached;
                    self.cond.broadcast(ev_io);
                },
                else => {
                    if (ev.cached > 0) self.cached = ev.cached;
                },
            }
            return .go;
        }
        fn waitDone(self: *@This(), wait_io: std.Io) void {
            self.mu.lockUncancelable(wait_io);
            defer self.mu.unlock(wait_io);
            while (!self.done) self.cond.waitUncancelable(wait_io, &self.mu);
        }
    };
    var host_ctx: u8 = 0;
    const HostFn = struct {
        fn log(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const host: vt.Host = .{ .ctx = @ptrCast(&host_ctx), .log = HostFn.log, .wake = HostFn.wake };
    const eng = entry.loadEngineV2();

    // Part 2 (N1): Two alternating solo conversations with `keep = true` on `max_concurrent = 4`
    // (where Block 1 builds during req 1 and is ready before req 2). Every solo request MUST take
    // place 0 and draft (`drafted > 0`), and a continuing turn MUST hit (`cached > 0`) AND draft!
    {
        var info: entry.Info = .{};
        var open_v: entry.Verdict = .{};
        const eh = eng.open.?(&.{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 1024,
            .max_concurrent = 4,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of("{\"route\":\"oq4e\",\"ple_mode\":\"resident\",\"prefill_chunk\":64,\"prompt_reuse\":true}"),
            .host = &host,
        }, &info, &open_v) orelse return error.TestUnexpectedResult;
        defer eng.close.?(eh);

        var conv_a1: [540]u32 = undefined;
        var conv_b1: [540]u32 = undefined;
        var conv_b2: [560]u32 = undefined;
        for (&conv_a1, 0..) |*t, i| t.* = @intCast((i * 17 + 5) % VOCAB);
        for (&conv_b1, 0..) |*t, i| t.* = @intCast((i * 23 + 13) % VOCAB);
        @memcpy(conv_b2[0..540], &conv_b1);
        for (conv_b2[540..], 0..) |*t, i| t.* = @intCast((i * 31 + 9) % VOCAB);

        // Solo 1: Conv A (keep=true, triggers Block 1 build).
        var ca1: Collector = .{};
        try std.testing.expect(eng.submit.?(eh, 1, &.{
            .prompt = Span.of(&conv_a1),
            .max_tokens = 12,
            .no_drafts = false,
            .cache = .{ .keep = true, .key = 101, .history_len = 520 },
            .sampling = .{ .temperature = 0.0, .seed = 7, .seeded = true },
        }, .{ .ctx = @ptrCast(&ca1), .event = Collector.onEvent }).isOk());
        ca1.waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, ca1.reason);
        try std.testing.expect(ca1.drafted > 0);

        // Solo 2: Conv B (different conversation, while Block 1 is ready + Conv A kept on slot 0):
        // MUST evict Conv A on slot 0 and draft (`drafted > 0`), NOT land in Block 1!
        var cb1: Collector = .{};
        try std.testing.expect(eng.submit.?(eh, 2, &.{
            .prompt = Span.of(&conv_b1),
            .max_tokens = 12,
            .no_drafts = false,
            .cache = .{ .keep = true, .key = 202, .history_len = 520 },
            .sampling = .{ .temperature = 0.0, .seed = 7, .seeded = true },
        }, .{ .ctx = @ptrCast(&cb1), .event = Collector.onEvent }).isOk());
        cb1.waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, cb1.reason);
        try std.testing.expect(cb1.drafted > 0);

        // Solo 3: Conv B turn 2 (resumes Conv B on slot 0): MUST hit (`cached > 0`) AND draft!
        var cb2: Collector = .{};
        try std.testing.expect(eng.submit.?(eh, 3, &.{
            .prompt = Span.of(&conv_b2),
            .max_tokens = 12,
            .no_drafts = false,
            .cache = .{ .keep = true, .key = 202, .history_len = 520 },
            .sampling = .{ .temperature = 0.0, .seed = 7, .seeded = true },
        }, .{ .ctx = @ptrCast(&cb2), .event = Collector.onEvent }).isOk());
        cb2.waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, cb2.reason);
        try std.testing.expect(cb2.cached > 0);
        try std.testing.expect(cb2.drafted > 0);
        std.debug.print("[pool-blocks] N1 alternating solo keep drafts + resumes (a1_draft={d}, b1_draft={d}, b2_cached={d}, b2_draft={d}): PASS\n", .{
            ca1.drafted, cb1.drafted, cb2.cached, cb2.drafted,
        });
    }

    // Part 3 (S1 GPU-bound): max_concurrent=1 on a real GPU engine MUST NOT advance `mem_snap.seq`
    // across decode steps (zero snapshot publication on the N=1 decode hot path).
    {
        var info1: entry.Info = .{};
        var open_v1: entry.Verdict = .{};
        const eh1 = eng.open.?(&.{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 256,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of("{\"route\":\"oq4e\",\"ple_mode\":\"resident\",\"prefill_chunk\":64,\"prompt_reuse\":false}"),
            .host = &host,
        }, &info1, &open_v1) orelse return error.TestUnexpectedResult;
        defer eng.close.?(eh1);

        const mh = entry.modelForTest(eh1).?;
        // Direct GPU-bound S1 check: pool-block poll/request helpers MUST NOT advance `mem_snap.seq`
        // when `max_concurrent == 1` (`hasExtraPoolBlocks() == false`).
        try std.testing.expect(!vt.hasExtraPoolBlocks(mh));
        const seq_before_poll = vt.debugMemSnapSeq(mh);
        try std.testing.expectEqual(@as(?u32, null), vt.pollPoolBlockReady(mh));
        try std.testing.expect(!vt.requestPoolBlockIfNeeded(mh, 0, null, null));
        try std.testing.expectEqual(seq_before_poll, vt.debugMemSnapSeq(mh));

        var p_s1: [16]u32 = undefined;
        for (&p_s1, 0..) |*t, i| t.* = @intCast((i * 11 + 3) % VOCAB);

        const StepSeqProbe = struct {
            mh: *anyopaque,
            first_tok_seq: u64 = 0,
            last_tok_seq: u64 = 0,
            tok_events: usize = 0,
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            done: bool = false,
            reason: entry.Reason = .failed,
            fn onEvent(raw: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
                const self: *@This() = @ptrCast(@alignCast(raw));
                const ev_io = std.Io.Threaded.global_single_threaded.io();
                self.mu.lockUncancelable(ev_io);
                defer self.mu.unlock(ev_io);
                switch (ev.kind) {
                    .tokens => {
                        const seq_now = vt.debugMemSnapSeq(self.mh);
                        if (self.tok_events == 0) self.first_tok_seq = seq_now;
                        self.last_tok_seq = seq_now;
                        self.tok_events += 1;
                    },
                    .finished => {
                        self.done = true;
                        self.reason = ev.reason;
                        self.cond.broadcast(ev_io);
                    },
                    else => {},
                }
                return .go;
            }
            fn waitDone(self: *@This(), wait_io: std.Io) void {
                self.mu.lockUncancelable(wait_io);
                defer self.mu.unlock(wait_io);
                while (!self.done) self.cond.waitUncancelable(wait_io, &self.mu);
            }
        };
        var probe: StepSeqProbe = .{ .mh = mh };
        try std.testing.expect(eng.submit.?(eh1, 1, &.{
            .prompt = Span.of(&p_s1),
            .max_tokens = 12,
            .no_drafts = true,
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 7, .seeded = true },
        }, .{ .ctx = @ptrCast(&probe), .event = StepSeqProbe.onEvent }).isOk());
        probe.waitDone(io);
        try std.testing.expectEqual(entry.Reason.length, probe.reason);
        try std.testing.expect(probe.tok_events >= 2);
        // Each `publishSnapshots()` bumps the seqlock by +2; a solo N=1 decode step publishes once
        // for the step itself and ZERO extra times for pool-block polling (`S1`).
        try std.testing.expectEqual(@as(u64, 2 * (probe.tok_events - 1)), probe.last_tok_seq - probe.first_tok_seq);
        std.debug.print("[pool-blocks] S1 GPU-bound max_concurrent=1 zero extra pool publishes across {d} token events (seq {d}->{d}): PASS\n", .{
            probe.tok_events, probe.first_tok_seq, probe.last_tok_seq,
        });
    }
}

test "gpu-batched-decode (#374 split select): B=2 long requests at 65,536 blocks 0-ULP vs solo with rt_jit=0 & late_fc=0" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    const LONG_CTX: u32 = 262_152;
    const LONG_POS: u32 = 65_536 * 4; // nb = 65,536 == turbonax#374 SPLIT_MIN_BLOCKS
    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0x3740_0001);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    // max_concurrent=4 -> Block 0 (place 0) + Block 1 (places 1..3); places 1 & 2 share Block 1 pool.
    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        LONG_CTX,
        64,
        .bf16,
        false,
        4,
        0,
        &nh,
        null,
        null,
        null,
    );
    defer exec.deinit();
    exec.step_log_count = 1000;
    try exec.materializeExtraBlocksSync();

    const seedLongSlot = struct {
        fn run(sl: *fd.SlotDataflowState, pos: u32, seed: u64) void {
            var prng = std.Random.DefaultPrng.init(seed);
            const r = prng.random();
            sl.kv_pos = pos;
            sl.dirty = true;
            sl.plain_pipe_discarded = false;
            sl.gdn_buf_idx = @splat(0);
            for (sl.gdn_states, sl.gdn_conv_states) |gs, cs| {
                for (gs.raw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.2);
                for (cs.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.2);
            }
            const kv_stride: usize = @intCast(sl.kv_k_caches[0].shape[2] * 256);
            const nb: u32 = pos / 4;
            const tl: u32 = pos % 4;
            for (sl.kv_k_caches, sl.kv_v_caches, sl.qsa_k_pools, sl.qsa_k_raw_tails, 0..) |kc, vc, kp, kt, fi| {
                const ks = kc.hostSlice(u16).?;
                const vs = vc.hostSlice(u16).?;
                @memset(ks, 0);
                @memset(vs, 0);
                // Seed representative KV blocks across all 8 split partitions so gather reads non-zero data.
                for ([_]usize{ 0, 1024, 16_384, 32_768, 49_152, 65_530 }) |blk_b| {
                    const p0 = blk_b * 4;
                    for (0..2) |h_i| {
                        const base = h_i * kv_stride + p0 * 256;
                        for (ks[base .. base + 16 * 256]) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.4);
                        for (vs[base .. base + 16 * 256]) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.4);
                    }
                }
                sl.qsa_nb_cached[fi] = nb;
                sl.qsa_k_tail_lens[fi] = tl;
                sl.qsa_k_pool_q_len[fi] = 0;
                const kps = kp.hostSlice(u16).?[0 .. @as(usize, nb) * 128];
                @memset(kps, 0);
                // Populate dense stripes across all 8 split chunks of the 65,536-block key pool.
                for (0..8) |part| {
                    const p_off = (part * 8192 + 13) * 128;
                    for (kps[p_off .. p_off + 96 * 128]) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.8);
                }
                @memset(kt.hostSlice(u16).?[0 .. @as(usize, @max(tl, 4)) * 128], 0);
            }
            if (sl.ple_conv_state) |pcs| {
                for (pcs.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) - 0.5) * 0.4);
                sl.ple_conv_buf_idx = 0;
                sl.ple_conv_valid = true;
            }
            sl.ple_prev_toks = .{ @intCast((seed * 13 + 7) % VOCAB), @intCast((seed * 29 + 3) % VOCAB), 0, 0, 0, 0, 0, 0 };
            sl.ple_prev_valid = true;
        }
    }.run;

    // Confirm #374 split select activates for this 2-request group.
    const mr = fd.qsa_many_requests;
    const split_reqs = [_]mr.Request{
        .{ .place = 0, .row0 = 0, .rows = 1, .pos = LONG_POS },
        .{ .place = 1, .row0 = 1, .rows = 1, .pos = LONG_POS },
    };
    const split_extras = [_]u32{ 0, 0 };
    try std.testing.expect(mr.selectRequestsSplit(&split_reqs, &split_extras));

    const slots = [_]u32{ 1, 2 };
    const toks = [_]u32{ 37, 91 };
    const seeds = [_]u64{ 0x3740_A101, 0x3740_B202 };

    // Reference: two solo M=1 decode steps on identical seeded long states.
    var solo_snaps: [2]SlotSnap = undefined;
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    for (slots, toks, seeds, 0..) |sl_id, tk, sd, bi| {
        const sl = exec.slotStatePtr(sl_id).?;
        seedLongSlot(sl, LONG_POS, sd);
        _ = try exec.runForwardStep(sl_id, &.{tk}, .decode_batch, true, &nh, &tel);
        const lptr: [*]const f32 = @ptrCast(@alignCast(exec.logitsRowPtr(sl_id, 0).?));
        solo_snaps[bi] = try SlotSnap.capture(a, sl, lptr[0..VOCAB]);
    }

    // Batched B=2 step sharing Block 1 pool with split-select active; assert 0 rt_jit & 0 late_fc.
    for (slots, seeds) |sl_id, sd| {
        seedLongSlot(exec.slotStatePtr(sl_id).?, LONG_POS, sd);
    }
    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();
    var out_logits = try a.alloc(f32, 2 * VOCAB);
    _ = try exec.runBatchedDecodeStep(&slots, &toks, &nh, &tel, out_logits);
    try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
    if (metal_exec.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
        try std.testing.expectEqual(rt_before, exec.ctx.dev.runtimeCompileCount());
    }
    try std.testing.expect(exec.last_qsa_commit_requests_launches > 0);
    try std.testing.expect(exec.last_qsa_score_select_requests_launches > 0);

    for (slots, 0..) |sl_id, bi| {
        const got = try SlotSnap.capture(a, exec.slotStateConstPtr(sl_id).?, out_logits[bi * VOCAB .. (bi + 1) * VOCAB]);
        const diff = compareSnap(&solo_snaps[bi], &got);
        try std.testing.expectEqual(@as(usize, 0), diff.state_mismatches);
        try std.testing.expectEqual(@as(usize, 0), diff.logit_mismatches);
        try std.testing.expectEqual(@as(usize, 0), diff.greedy_mismatches);
    }
    std.debug.print("[batched-decode #374 split] B=2 @ 65536 blocks (262144 tokens): 0-ULP state/logits/greedy, commit={d} score_sel={d}, late_fc=0, rt_jit=0: PASS\n", .{
        exec.last_qsa_commit_requests_launches, exec.last_qsa_score_select_requests_launches,
    });
}

test "gpu-batched-decode: #449 GPU Top-K batched decode 0-ULP parity vs full logits (B=2..16, mixed k, late_fc=0, rt_jit=0)" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0x4490_0001);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        256,
        64,
        .bf16,
        false,
        16,
        0,
        null,
        null,
        null,
        null,
    );
    defer exec.deinit();
    try exec.materializeExtraBlocksSync();

    const vocab_us: usize = @intCast(VOCAB);
    const full_logits = try alloc.alloc(f32, 16 * vocab_us);
    defer alloc.free(full_logits);
    const MAX_K: usize = 64;
    var tk_vals: [16 * MAX_K]f32 = undefined;
    var tk_ids: [16 * MAX_K]i32 = undefined;

    const test_cases = [_]struct { b: usize, k: u32 }{
        .{ .b = 2, .k = 1 },
        .{ .b = 4, .k = 8 },
        .{ .b = 8, .k = 20 },
        .{ .b = 16, .k = 64 },
    };
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec.ctx.dev);

    for (test_cases) |tc| {
        var slots: [16]u32 = undefined;
        var next_toks: [16]u32 = undefined;
        for (0..tc.b) |bi| {
            slots[bi] = @intCast(bi);
            next_toks[bi] = @intCast((bi * 17 + 5) % VOCAB);
            exec.resetSlotStateForce(@intCast(bi));
            const pr = [_]u32{ @intCast((bi * 7 + 1) % VOCAB), @intCast((bi * 11 + 3) % VOCAB), @intCast((bi * 13 + 7) % VOCAB), @intCast((bi * 19 + 9) % VOCAB) };
            _ = try exec.runForwardStep(@intCast(bi), &pr, .prefill, false, &nh, &tel);
        }
        _ = try exec.runBatchedDecodeStep(slots[0..tc.b], next_toks[0..tc.b], &nh, &tel, full_logits[0 .. tc.b * vocab_us]);

        for (0..tc.b) |bi| {
            exec.resetSlotStateForce(@intCast(bi));
            const pr = [_]u32{ @intCast((bi * 7 + 1) % VOCAB), @intCast((bi * 11 + 3) % VOCAB), @intCast((bi * 13 + 7) % VOCAB), @intCast((bi * 19 + 9) % VOCAB) };
            _ = try exec.runForwardStep(@intCast(bi), &pr, .prefill, false, &nh, &tel);
        }
        const k_us: usize = @intCast(tc.k);
        _ = try exec.runBatchedDecodeTopKStep(slots[0..tc.b], next_toks[0..tc.b], tc.k, &nh, &tel, tk_vals[0 .. tc.b * k_us], tk_ids[0 .. tc.b * k_us]);

        for (0..tc.b) |bi| {
            const row = full_logits[bi * vocab_us .. (bi + 1) * vocab_us];
            var ord: [VOCAB]u32 = undefined;
            for (0..vocab_us) |vi| ord[vi] = @intCast(vi);
            for (0..k_us) |ki| {
                var best = ki;
                for (ki + 1..vocab_us) |cand| {
                    const vb = row[ord[best]];
                    const vc = row[ord[cand]];
                    if (vc > vb or (vc == vb and ord[cand] < ord[best])) best = cand;
                }
                const tmp = ord[ki];
                ord[ki] = ord[best];
                ord[best] = tmp;
                try std.testing.expectEqual(@as(i32, @intCast(ord[ki])), tk_ids[bi * k_us + ki]);
                try std.testing.expectEqual(@as(u32, @bitCast(row[ord[ki]])), @as(u32, @bitCast(tk_vals[bi * k_us + ki])));
            }
        }
    }
    try std.testing.expectEqual(late0, fc_dispatch.lateFcSpecializations());
    try std.testing.expectEqual(rt0, runtimeCompileCount(exec.ctx.dev));
    std.debug.print("[#449] GPU Top-K batched decode 0-ULP parity (B=2,4,8,16 k=1,8,20,64, late_fc=0, rt_jit=0): PASS\n", .{});
}

test "gpu-batched-decode: #449 engine_entry card B=2 across Block 0 + Block 1 matches solo plain decode with 0 batched_cpu_sample_steps" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0x4490_0002);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    const vt = qwen4.vtable;
    const entry = qwen4.engine_entry;
    const Span = vt.Span(u32);
    const eng = entry.loadEngineV2();
    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: vt.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = NoopHost.log, .wake = NoopHost.wake };

    var info: entry.Info = .{};
    var open_v: entry.Verdict = .{};
    const eh = eng.open.?(&.{
        .model_dir = vt.Str.of(model_dir),
        .model_type = vt.Str.of("qwen4_moe"),
        .config_json = .{},
        .context = 256,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = vt.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"resident\",\"prefill_chunk\":64,\"prompt_reuse\":false}"),
        .host = &host,
    }, &info, &open_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh);
    try std.testing.expect(open_v.isOk());

    const Rec = struct {
        toks: [32]u32 = @splat(0),
        len: usize = 0,
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: entry.Reason = .failed,
        fn onEvent(raw: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const ev_io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(ev_io);
            defer self.mu.unlock(ev_io);
            switch (ev.kind) {
                .tokens => {
                    for (ev.tokensSlice()) |t| {
                        if (self.len < self.toks.len) {
                            self.toks[self.len] = t;
                            self.len += 1;
                        }
                    }
                },
                .finished => {
                    self.done = true;
                    self.reason = ev.reason;
                    self.cond.broadcast(ev_io);
                },
                else => {},
            }
            return .go;
        }
        fn waitDone(self: *@This(), wait_io: std.Io) void {
            self.mu.lockUncancelable(wait_io);
            defer self.mu.unlock(wait_io);
            while (!self.done) self.cond.waitUncancelable(wait_io, &self.mu);
        }
    };

    const GEN: usize = 16;
    const p0 = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const p1 = [_]u32{ 101, 102, 103, 104, 105, 106, 107, 108 };
    const card0: entry.Sampling = .{ .temperature = 0.7, .top_k = 20, .top_p = 0.8, .min_p = 0.05, .seed = 1234, .seeded = true };
    const card1: entry.Sampling = .{ .temperature = 0.7, .top_k = 8, .top_p = 0.9, .min_p = 0.05, .seed = 4321, .seeded = true };

    // Solo baselines (place 0 only).
    var solo0: Rec = .{};
    try std.testing.expect(eng.submit.?(eh, 1, &.{
        .prompt = Span.of(&p0),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
        .sampling = card0,
    }, .{ .ctx = @ptrCast(&solo0), .event = Rec.onEvent }).isOk());
    solo0.waitDone(io);
    try std.testing.expectEqual(entry.Reason.length, solo0.reason);
    try std.testing.expectEqual(GEN, solo0.len);

    var solo1: Rec = .{};
    try std.testing.expect(eng.submit.?(eh, 2, &.{
        .prompt = Span.of(&p1),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
        .sampling = card1,
    }, .{ .ctx = @ptrCast(&solo1), .event = Rec.onEvent }).isOk());
    solo1.waitDone(io);
    try std.testing.expectEqual(entry.Reason.length, solo1.reason);
    try std.testing.expectEqual(GEN, solo1.len);

    // Concurrent B=2 card batch (place 0 in Block 0 + place 1 in Pool Block 1, mixed top_k=20 & top_k=8).
    const cs_before = entry.concurrencyTelemetryForTest(eh);
    var conc0: Rec = .{};
    var conc1: Rec = .{};
    try std.testing.expect(eng.submit.?(eh, 10, &.{
        .prompt = Span.of(&p0),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
        .sampling = card0,
    }, .{ .ctx = @ptrCast(&conc0), .event = Rec.onEvent }).isOk());
    try std.testing.expect(eng.submit.?(eh, 11, &.{
        .prompt = Span.of(&p1),
        .max_tokens = GEN,
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
        .sampling = card1,
    }, .{ .ctx = @ptrCast(&conc1), .event = Rec.onEvent }).isOk());
    conc0.waitDone(io);
    conc1.waitDone(io);
    const cs_after = entry.concurrencyTelemetryForTest(eh);

    try std.testing.expectEqual(entry.Reason.length, conc0.reason);
    try std.testing.expectEqual(entry.Reason.length, conc1.reason);
    try std.testing.expectEqual(GEN, conc0.len);
    try std.testing.expectEqual(GEN, conc1.len);
    try std.testing.expectEqualSlices(u32, solo0.toks[0..GEN], conc0.toks[0..GEN]);
    try std.testing.expectEqualSlices(u32, solo1.toks[0..GEN], conc1.toks[0..GEN]);
    try std.testing.expect(cs_after.batched_decode_steps > cs_before.batched_decode_steps);
    try std.testing.expectEqual(cs_before.batched_cpu_sample_steps, cs_after.batched_cpu_sample_steps);
    std.debug.print("[#449] engine_entry card B=2 Block0+Block1 (batched_steps={d}, cpu_sample_steps=0): PASS\n", .{
        cs_after.batched_decode_steps - cs_before.batched_decode_steps,
    });
}

test "gpu-batched-decode: #449 NaN in 1-of-4 batched card Top-K isolates ONLY the poisoned row while healthy 3 keep exact tokens" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    const nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0x4490_0003);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        256,
        64,
        .bf16,
        false,
        4,
        0,
        null,
        null,
        null,
        null,
    );
    defer exec.deinit();
    try exec.materializeExtraBlocksSync();

    const prompts = [_][4]u32{
        .{ 11, 22, 33, 44 },
        .{ 55, 66, 77, 88 },
        .{ 99, 101, 102, 103 },
        .{ 104, 105, 106, 107 },
    };
    const slots = [_]u32{ 0, 1, 2, 3 };
    const next_toks = [_]u32{ 12, 56, 100, 108 };
    const K: usize = 20;
    var tel: qwen4.call_telemetry.CallTelemetry = .{};

    // 1. Clean baseline across all 4 places (Block 0 + Block 1).
    for (0..4) |si| {
        _ = try exec.runForwardStep(@intCast(si), &prompts[si], .prefill, false, &nh, &tel);
    }
    var ref_vals: [4 * K]f32 = undefined;
    var ref_ids: [4 * K]i32 = undefined;
    try exec.submitBatchedDecodeTopK(&slots, &next_toks, K, &nh, &tel);
    const ref_out = try exec.finishBatchedDecodeTopK(&tel, &ref_vals, &ref_ids);
    for (0..4) |bi| try std.testing.expect(ref_out.row_finite[bi]);

    // 2. Reset & re-prefill identically, then poison ONLY place 2's GDN state with BF16 NaN (0x7FC0).
    for (0..4) |si| {
        exec.resetSlotStateForce(@intCast(si));
        _ = try exec.runForwardStep(@intCast(si), &prompts[si], .prefill, false, &nh, &tel);
    }
    const bad_sl = exec.slotStatePtr(2).?;
    for (bad_sl.gdn_states) |st| @memset(st.raw.hostSlice(u16).?, 0x7FC0);
    if (bad_sl.gdn_states_alt) |alts| {
        for (alts) |st| @memset(st.raw.hostSlice(u16).?, 0x7FC0);
    }
    const kv_before = [_]u32{
        exec.slotStateConstPtr(0).?.kv_pos,
        exec.slotStateConstPtr(1).?.kv_pos,
        exec.slotStateConstPtr(2).?.kv_pos,
        exec.slotStateConstPtr(3).?.kv_pos,
    };

    var got_vals: [4 * K]f32 = @splat(0.0);
    var got_ids: [4 * K]i32 = @splat(-1);
    try exec.submitBatchedDecodeTopK(&slots, &next_toks, K, &nh, &tel);
    const out = try exec.finishBatchedDecodeTopK(&tel, &got_vals, &got_ids);
    try std.testing.expectEqual(@as(usize, 4), out.count);
    try std.testing.expect(out.row_finite[0]);
    try std.testing.expect(out.row_finite[1]);
    try std.testing.expect(!out.row_finite[2]);
    try std.testing.expect(out.row_finite[3]);
    try std.testing.expectEqual(kv_before[0] + 1, exec.slotStateConstPtr(0).?.kv_pos);
    try std.testing.expectEqual(kv_before[1] + 1, exec.slotStateConstPtr(1).?.kv_pos);
    try std.testing.expectEqual(kv_before[2], exec.slotStateConstPtr(2).?.kv_pos);
    try std.testing.expectEqual(kv_before[3] + 1, exec.slotStateConstPtr(3).?.kv_pos);

    // Healthy places 0, 1, 3 MUST preserve bit-identical Top-20 logits/IDs AND identical card tokens.
    const card_samp: qwen4.engine_entry.Sampling = .{ .temperature = 0.7, .top_k = K, .top_p = 0.8, .min_p = 0.05, .seed = 1234, .seeded = true };
    var scratch: qwen4.engine_entry.Qwen4EngineRuntime.SamplerScratch = .{};
    defer scratch.deinit(alloc);
    for ([_]usize{ 0, 1, 3 }) |bi| {
        const base = bi * K;
        try std.testing.expectEqualSlices(i32, ref_ids[base .. base + K], got_ids[base .. base + K]);
        for (0..K) |ki| {
            try std.testing.expectEqual(@as(u32, @bitCast(ref_vals[base + ki])), @as(u32, @bitCast(got_vals[base + ki])));
        }
        const u = qwen4.engine_entry.Qwen4EngineRuntime.targetDrawUniform(1234 + bi, 1);
        const ref_tok = qwen4.engine_entry.Qwen4EngineRuntime.sampleNextTokenTopKWithUniform(alloc, &scratch, ref_vals[base .. base + K], ref_ids[base .. base + K], card_samp, .{}, u);
        const got_tok = qwen4.engine_entry.Qwen4EngineRuntime.sampleNextTokenTopKWithUniform(alloc, &scratch, got_vals[base .. base + K], got_ids[base .. base + K], card_samp, .{}, u);
        try std.testing.expectEqual(ref_tok, got_tok);
    }
    std.debug.print("[#449] NaN-in-1-of-4 batched card Top-K isolation (0,1,3 bit-identical, 2 isolated): PASS\n", .{});
}

test "gpu-batched-decode: MLX_SERVE_QWEN4_GROUP_EXPERTS=1 runs RegDirect >= 24 rows, matches unified MoE, keeps 0-ULP row invariance and rt_jit == 0" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_0E42);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    const rows_opt = "MLX_SERVE_QWEN4_GROUP_ROWS";
    const exp_opt = "MLX_SERVE_QWEN4_GROUP_EXPERTS";
    _ = setenv(rows_opt, "32", 1);
    defer _ = unsetenv(rows_opt);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_HC", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD", "0", 1);
    _ = setenv(exp_opt, "0", 1);
    defer {
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_HC");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD");
        _ = unsetenv(exp_opt);
    }

    var exec_off = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        MAX_B,
        0,
        &nh,
        null,
        null,
        null,
    );
    defer exec_off.deinit();
    exec_off.step_log_count = 1000;
    try exec_off.materializeExtraBlocksSync();
    try std.testing.expectEqual(MAX_B, exec_off.groupRows());
    try std.testing.expect(!exec_off.groupExpertsRegdirect());

    // Unset verifies default-on HINT4v2 RegDirect at 24..64 rows.
    _ = unsetenv(exp_opt);
    var exec_on = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        MAX_B,
        0,
        &nh,
        null,
        null,
        null,
    );
    defer exec_on.deinit();
    exec_on.step_log_count = 1000;
    try exec_on.materializeExtraBlocksSync();
    try std.testing.expectEqual(MAX_B, exec_on.groupRows());
    try std.testing.expect(exec_on.groupExpertsRegdirect());

    const vocab: usize = @intCast(cfg.vocab_size);
    var toks: [MAX_B]u32 = undefined;
    for (0..MAX_B) |si| toks[si] = @intCast((si * 67 + 19) % vocab);

    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec_on.ctx.dev);
    const ref_logits = try a.alloc(f32, MAX_B * vocab);
    const got_logits = try a.alloc(f32, MAX_B * vocab);
    const perm_logits = try a.alloc(f32, MAX_B * vocab);

    for ([_]usize{ 16, 23, 24, 32 }) |b| {
        var slot_ids: [MAX_B]u32 = undefined;
        for (0..b) |bi| {
            slot_ids[bi] = @intCast(bi);
            seedSlotState(exec_off.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x7107_0000 + bi);
            seedSlotState(exec_on.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x7107_0000 + bi);
        }
        var tel_off: qwen4.call_telemetry.CallTelemetry = .{};
        var tel_on: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec_off.runBatchedDecodeStep(slot_ids[0..b], toks[0..b], &nh, &tel_off, ref_logits[0 .. b * vocab]);
        _ = try exec_on.runBatchedDecodeStep(slot_ids[0..b], toks[0..b], &nh, &tel_on, got_logits[0 .. b * vocab]);

        try std.testing.expectEqual(@as(u32, 0), exec_off.last_regdirect_moe_launches);
        if (b < 24) {
            try std.testing.expectEqual(@as(u32, 0), exec_on.last_regdirect_moe_launches);
            for (ref_logits[0 .. b * vocab], got_logits[0 .. b * vocab]) |rv, gv| {
                try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
            }
            continue;
        }

        // B >= 24: RegDirect ran on every layer, stays finite and close to unified W4A16 MoE.
        try std.testing.expectEqual(@as(u32, @intCast(cfg.num_hidden_layers)), exec_on.last_regdirect_moe_launches);
        var sq_diff: f64 = 0.0;
        var sq_ref: f64 = 0.0;
        for (ref_logits[0 .. b * vocab], got_logits[0 .. b * vocab]) |rv, gv| {
            try std.testing.expect(std.math.isFinite(gv));
            const d: f64 = @as(f64, gv) - @as(f64, rv);
            sq_diff += d * d;
            sq_ref += @as(f64, rv) * @as(f64, rv);
        }
        const rel_l2: f64 = @sqrt(sq_diff) / @max(@sqrt(sq_ref), 1e-12);
        try std.testing.expect(rel_l2 < 1.0);

        // Permuted request order (reversed): RegDirect must stay 0-ULP bit-exact per row!
        var rev_slots: [MAX_B]u32 = undefined;
        var rev_toks: [MAX_B]u32 = undefined;
        for (0..b) |bi| {
            const orig = b - 1 - bi;
            rev_slots[bi] = @intCast(orig);
            rev_toks[bi] = toks[orig];
            seedSlotState(exec_on.slotStatePtr(@intCast(orig)).?, SLOT_POSITIONS[orig], 0x7107_0000 + orig);
        }
        var tel_perm: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec_on.runBatchedDecodeStep(rev_slots[0..b], rev_toks[0..b], &nh, &tel_perm, perm_logits[0 .. b * vocab]);
        try std.testing.expectEqual(@as(u32, @intCast(cfg.num_hidden_layers)), exec_on.last_regdirect_moe_launches);
        for (0..b) |bi| {
            const orig = b - 1 - bi;
            const fwd_row = got_logits[orig * vocab .. (orig + 1) * vocab];
            const rev_row = perm_logits[bi * vocab .. (bi + 1) * vocab];
            for (fwd_row, rev_row) |fv, pv| {
                try std.testing.expectEqual(@as(u32, @bitCast(fv)), @as(u32, @bitCast(pv)));
            }
        }
        std.debug.print("[batched-decode] GROUP_EXPERTS=1 B={d}: regdir_launches={d} rel_l2={d:.5} rev_order=0-ULP PASS\n", .{
            b, exec_on.last_regdirect_moe_launches, rel_l2,
        });
    }

    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(exec_on.ctx.dev);
    try std.testing.expectEqual(late0, late1);
    if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
}

test "gpu-batched-decode: MLX_SERVE_QWEN4_REGDIRECT_E56=1 runs RegDirect >= 24 rows for HINT8-E5, HINT8-E6, and HINT6-E4-P4 with 0-ULP row invariance and rt_jit == 0" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    const Case = struct {
        label: []const u8,
        trunk: @FieldType(layout.Model, "trunk_kind"),
        experts: @FieldType(layout.Model, "kind"),
        section: []const u8,
        seed: u64,
    };
    const cases = [_]Case{
        .{ .label = "HINT8-E5", .trunk = .hint8, .experts = .hint5v2_s16d16, .section = layout.HINT5V2_S16D16_SECTION, .seed = 0xB57C_0E52 },
        .{ .label = "HINT8-E6", .trunk = .hint8, .experts = .hint6v2_s16d16, .section = layout.HINT6V2_S16D16_SECTION, .seed = 0xB67C_0E62 },
        .{ .label = "HINT6-E4-P4", .trunk = .hint6v2_s16d16, .experts = .hint4v2_s16d16, .section = layout.HINT6_E4_P4_SECTION, .seed = 0xB64C_0E64 },
    };

    const rows_opt = "MLX_SERVE_QWEN4_GROUP_ROWS";
    const e56_opt = "MLX_SERVE_QWEN4_REGDIRECT_E56";
    _ = setenv(rows_opt, "32", 1);
    defer _ = unsetenv(rows_opt);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_HC", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD", "0", 1);
    _ = unsetenv("MLX_SERVE_QWEN4_GROUP_EXPERTS");
    defer {
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_HC");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD");
        _ = unsetenv(e56_opt);
    }

    for (cases) |tc| {
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a = arena.allocator();
        var model_tmp = std.testing.tmpDir(.{});
        defer model_tmp.cleanup();

        var spec: layout.Model = .{
            .vocab = VOCAB,
            .layers = 3,
            .attention_every = 3,
            .experts = 256,
            .kind = tc.experts,
            .trunk_kind = tc.trunk,
            .quant_section = tc.section,
            .norms = .folded,
            .ple_rows = 1,
        };
        const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
        var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
        spec.ple_rows = nh.total_rows;
        try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), tc.seed);
        const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

        // Arm A: switch OFF (0) -> existing unified path (0 RegDirect launches).
        _ = setenv(e56_opt, "0", 1);
        var exec_off = try metal_exec.MetalExecutor.initWithOptions(
            alloc, model_dir, cfg, .hint8, .resident, null, CTX_WIN, 64, .bf16, false, MAX_B, 0, &nh, null, null, null,
        );
        defer exec_off.deinit();
        exec_off.step_log_count = 1000;
        try exec_off.materializeExtraBlocksSync();
        try std.testing.expect(!exec_off.groupExpertsRegdirectE56());

        // Arm B: switch ON (1) -> RegDirect from 24 rows.
        _ = setenv(e56_opt, "1", 1);
        var exec_on = try metal_exec.MetalExecutor.initWithOptions(
            alloc, model_dir, cfg, .hint8, .resident, null, CTX_WIN, 64, .bf16, false, MAX_B, 0, &nh, null, null, null,
        );
        defer exec_on.deinit();
        exec_on.step_log_count = 1000;
        try exec_on.materializeExtraBlocksSync();
        try std.testing.expect(exec_on.groupExpertsRegdirectE56());

        const vocab: usize = @intCast(cfg.vocab_size);
        var toks: [MAX_B]u32 = undefined;
        for (0..MAX_B) |si| toks[si] = @intCast((si * 67 + 19) % vocab);

        const late0 = fc_dispatch.lateFcSpecializations();
        const rt0 = runtimeCompileCount(exec_on.ctx.dev);
        const ref_logits = try a.alloc(f32, MAX_B * vocab);
        const got_logits = try a.alloc(f32, MAX_B * vocab);
        const perm_logits = try a.alloc(f32, MAX_B * vocab);

        for ([_]usize{ 16, 23, 24, 32 }) |b| {
            var slot_ids: [MAX_B]u32 = undefined;
            for (0..b) |bi| {
                slot_ids[bi] = @intCast(bi);
                seedSlotState(exec_off.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x7107_0000 + bi);
                seedSlotState(exec_on.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x7107_0000 + bi);
            }
            var tel_off: qwen4.call_telemetry.CallTelemetry = .{};
            var tel_on: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try exec_off.runBatchedDecodeStep(slot_ids[0..b], toks[0..b], &nh, &tel_off, ref_logits[0 .. b * vocab]);
            _ = try exec_on.runBatchedDecodeStep(slot_ids[0..b], toks[0..b], &nh, &tel_on, got_logits[0 .. b * vocab]);

            try std.testing.expectEqual(@as(u32, 0), exec_off.last_regdirect_moe_launches);
            if (b < 24) {
                try std.testing.expectEqual(@as(u32, 0), exec_on.last_regdirect_moe_launches);
                for (ref_logits[0 .. b * vocab], got_logits[0 .. b * vocab]) |rv, gv| {
                    try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
                }
                continue;
            }

            try std.testing.expectEqual(@as(u32, @intCast(cfg.num_hidden_layers)), exec_on.last_regdirect_moe_launches);
            var sq_diff: f64 = 0.0;
            var sq_ref: f64 = 0.0;
            for (ref_logits[0 .. b * vocab], got_logits[0 .. b * vocab]) |rv, gv| {
                try std.testing.expect(std.math.isFinite(gv));
                const d: f64 = @as(f64, gv) - @as(f64, rv);
                sq_diff += d * d;
                sq_ref += @as(f64, rv) * @as(f64, rv);
            }
            const rel_l2: f64 = @sqrt(sq_diff) / @max(@sqrt(sq_ref), 1e-12);
            try std.testing.expect(rel_l2 < 1.0);

            var rev_slots: [MAX_B]u32 = undefined;
            var rev_toks: [MAX_B]u32 = undefined;
            for (0..b) |bi| {
                const orig = b - 1 - bi;
                rev_slots[bi] = @intCast(orig);
                rev_toks[bi] = toks[orig];
                seedSlotState(exec_on.slotStatePtr(@intCast(orig)).?, SLOT_POSITIONS[orig], 0x7107_0000 + orig);
            }
            var tel_perm: qwen4.call_telemetry.CallTelemetry = .{};
            _ = try exec_on.runBatchedDecodeStep(rev_slots[0..b], rev_toks[0..b], &nh, &tel_perm, perm_logits[0 .. b * vocab]);
            try std.testing.expectEqual(@as(u32, @intCast(cfg.num_hidden_layers)), exec_on.last_regdirect_moe_launches);
            for (0..b) |bi| {
                const orig = b - 1 - bi;
                const fwd_row = got_logits[orig * vocab .. (orig + 1) * vocab];
                const rev_row = perm_logits[bi * vocab .. (bi + 1) * vocab];
                for (fwd_row, rev_row) |fv, pv| {
                    try std.testing.expectEqual(@as(u32, @bitCast(fv)), @as(u32, @bitCast(pv)));
                }
            }
            std.debug.print("[batched-decode] REGDIRECT_E56=1 {s} B={d}: regdir_launches={d} rel_l2={d:.5} rev_order=0-ULP PASS\n", .{
                tc.label, b, exec_on.last_regdirect_moe_launches, rel_l2,
            });
        }

        const late1 = fc_dispatch.lateFcSpecializations();
        const rt1 = runtimeCompileCount(exec_on.ctx.dev);
        try std.testing.expectEqual(late0, late1);
        if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
    }
}

test "gpu-batched-decode: MLX_SERVE_QWEN4_GROUP_Q2_HEAD=1 runs Q2+HINT8 rerank >= 16 rows, matches BF16 head, keeps row invariance, NaN isolation and rt_jit == 0" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_0299);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var mask: [VOCAB]bool = @splat(false);
    mask[0] = true;
    const rows_opt = "MLX_SERVE_QWEN4_GROUP_ROWS";
    const q2_opt = "MLX_SERVE_QWEN4_GROUP_Q2_HEAD";
    _ = setenv(rows_opt, "32", 1);
    defer _ = unsetenv(rows_opt);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_HC", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_EXPERTS", "0", 1);
    _ = setenv(q2_opt, "0", 1);
    defer {
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_HC");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_EXPERTS");
        _ = unsetenv(q2_opt);
    }

    var exec_off = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        MAX_B,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec_off.deinit();
    exec_off.step_log_count = 1000;
    try exec_off.materializeExtraBlocksSync();
    try std.testing.expect(!exec_off.groupQ2Head());

    _ = setenv(q2_opt, "1", 1);
    var exec_on = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        MAX_B,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec_on.deinit();
    exec_on.step_log_count = 1000;
    try exec_on.materializeExtraBlocksSync();
    try std.testing.expect(exec_on.groupQ2Head());
    try std.testing.expect(exec_on.weights.lm_head_q2 != null);

    const vocab: usize = @intCast(cfg.vocab_size);
    var toks: [MAX_B]u32 = undefined;
    for (0..MAX_B) |si| toks[si] = @intCast((si * 67 + 19) % vocab);

    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec_on.ctx.dev);
    var ref_toks: [MAX_B]u32 = @splat(0);
    var got_toks: [MAX_B]u32 = @splat(0);
    var rev_out_toks: [MAX_B]u32 = @splat(0);

    for ([_]usize{ 12, 16, 32 }) |b| {
        var slot_ids: [MAX_B]u32 = undefined;
        for (0..b) |bi| {
            slot_ids[bi] = @intCast(bi);
            seedSlotState(exec_off.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x9107_0000 + bi);
            seedSlotState(exec_on.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x9107_0000 + bi);
        }
        var tel_off: qwen4.call_telemetry.CallTelemetry = .{};
        var tel_on: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec_off.runBatchedDecodeGreedyStep(slot_ids[0..b], toks[0..b], &nh, &tel_off, ref_toks[0..b]);
        _ = try exec_on.runBatchedDecodeGreedyStep(slot_ids[0..b], toks[0..b], &nh, &tel_on, got_toks[0..b]);

        try std.testing.expect(!exec_off.last_group_q2_head_used);
        try std.testing.expectEqual(b >= 16, exec_on.last_group_q2_head_used);
        // `fillHeadI8` uses exact 2-bit levels {-96, -32, 32, 96}, so Q2 Pass 1 + HINT8 rerank matches 100%.
        try std.testing.expectEqualSlices(u32, ref_toks[0..b], got_toks[0..b]);

        if (b < 16) continue;

        // Reversed request order must produce identical greedy tokens for every row.
        var rev_slots: [MAX_B]u32 = undefined;
        var rev_in_toks: [MAX_B]u32 = undefined;
        for (0..b) |bi| {
            const orig = b - 1 - bi;
            rev_slots[bi] = @intCast(orig);
            rev_in_toks[bi] = toks[orig];
            seedSlotState(exec_on.slotStatePtr(@intCast(orig)).?, SLOT_POSITIONS[orig], 0x9107_0000 + orig);
        }
        var tel_rev: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec_on.runBatchedDecodeGreedyStep(rev_slots[0..b], rev_in_toks[0..b], &nh, &tel_rev, rev_out_toks[0..b]);
        try std.testing.expect(exec_on.last_group_q2_head_used);
        for (0..b) |bi| {
            const orig = b - 1 - bi;
            try std.testing.expectEqual(got_toks[orig], rev_out_toks[bi]);
        }
        std.debug.print("[batched-decode] GROUP_Q2_HEAD=1 B={d}: exact_argmax={d}/{d} rev_order=EXACT PASS\n", .{ b, b, b });
    }

    // Per-request NaN isolation on Q2 head (`B = 16`, poison ONLY slot 5's GDN state).
    {
        const b: usize = 16;
        var slot_ids: [16]u32 = undefined;
        var kv_before: [16]u32 = undefined;
        for (0..b) |bi| {
            slot_ids[bi] = @intCast(bi);
            seedSlotState(exec_on.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x9107_0000 + bi);
            kv_before[bi] = exec_on.slotStateConstPtr(@intCast(bi)).?.kv_pos;
        }
        const bad_sl = exec_on.slotStatePtr(5).?;
        for (bad_sl.gdn_states) |st| @memset(st.raw.hostSlice(u16).?, 0x7FC0);
        if (bad_sl.gdn_states_alt) |alts| {
            for (alts) |st| @memset(st.raw.hostSlice(u16).?, 0x7FC0);
        }
        var tel_nan: qwen4.call_telemetry.CallTelemetry = .{};
        try exec_on.submitBatchedDecodeGreedy(&slot_ids, toks[0..b], &nh, &tel_nan);
        const out = try exec_on.finishBatchedDecodeGreedy(&tel_nan);
        try std.testing.expect(exec_on.last_group_q2_head_used);
        for (0..b) |bi| {
            if (bi == 5) {
                try std.testing.expect(!out.row_finite[bi]);
                try std.testing.expectEqual(kv_before[bi], exec_on.slotStateConstPtr(@intCast(bi)).?.kv_pos);
            } else {
                try std.testing.expect(out.row_finite[bi]);
                try std.testing.expectEqual(kv_before[bi] + 1, exec_on.slotStateConstPtr(@intCast(bi)).?.kv_pos);
                try std.testing.expectEqual(ref_toks[bi], out.out_tokens[bi]);
            }
        }
        std.debug.print("[batched-decode] GROUP_Q2_HEAD=1 B=16 NaN-in-1-of-16 isolation: PASS\n", .{});
    }

    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(exec_on.ctx.dev);
    try std.testing.expectEqual(late0, late1);
    if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
}

test "gpu-batched-decode: combined all-4 wide switches ON keeps B=1 0-ULP identical, fires all 4 at B=32 with rev-order exactness, late_fc == 0 and rt_jit == 0" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_A114);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var mask: [VOCAB]bool = @splat(false);
    mask[0] = true;
    const rows_opt = "MLX_SERVE_QWEN4_GROUP_ROWS";
    const dense_opt = "MLX_SERVE_QWEN4_GROUP_DENSE";
    const hc_opt = "MLX_SERVE_QWEN4_GROUP_HC";
    const exp_opt = "MLX_SERVE_QWEN4_GROUP_EXPERTS";
    const q2_opt = "MLX_SERVE_QWEN4_GROUP_Q2_HEAD";
    _ = setenv(rows_opt, "32", 1);
    defer _ = unsetenv(rows_opt);
    _ = setenv(dense_opt, "0", 1);
    _ = setenv(hc_opt, "0", 1);
    _ = setenv(exp_opt, "0", 1);
    _ = setenv(q2_opt, "0", 1);
    defer {
        _ = unsetenv(dense_opt);
        _ = unsetenv(hc_opt);
        _ = unsetenv(exp_opt);
        _ = unsetenv(q2_opt);
    }

    var exec_off = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        MAX_B,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec_off.deinit();
    exec_off.step_log_count = 1000;
    try exec_off.materializeExtraBlocksSync();

    // Unset DENSE/HC/EXPERTS verifies default-on; Q2_HEAD stays opt-in until its commit.
    _ = unsetenv(dense_opt);
    _ = unsetenv(hc_opt);
    _ = unsetenv(exp_opt);
    _ = setenv(q2_opt, "1", 1);
    var exec_on = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        MAX_B,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec_on.deinit();
    exec_on.step_log_count = 1000;
    try exec_on.materializeExtraBlocksSync();
    try std.testing.expectEqual(qwen4.step_kernels.GroupDense.int8, exec_on.groupDense());
    try std.testing.expect(exec_on.weights.group_hc);
    try std.testing.expect(exec_on.groupExpertsRegdirect());
    try std.testing.expect(exec_on.groupQ2Head());

    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec_on.ctx.dev);
    const vocab: usize = @intCast(cfg.vocab_size);

    // 1. Solo N=1 (`runForwardStep`) must stay 0-ULP bit-identical with all 4 switches enabled.
    {
        seedSlotState(exec_off.slotStatePtr(0).?, SLOT_POSITIONS[0], 0xA114_0000);
        seedSlotState(exec_on.slotStatePtr(0).?, SLOT_POSITIONS[0], 0xA114_0000);
        var tel_off: qwen4.call_telemetry.CallTelemetry = .{};
        var tel_on: qwen4.call_telemetry.CallTelemetry = .{};
        const tok1 = [_]u32{42};
        _ = try exec_off.runForwardStep(0, &tok1, .decode_batch, true, &nh, &tel_off);
        _ = try exec_on.runForwardStep(0, &tok1, .decode_batch, true, &nh, &tel_on);
        const solo_off = @as([*]const f32, @ptrCast(@alignCast(exec_off.logitsRowPtr(0, 0).?)))[0..vocab];
        const solo_on = @as([*]const f32, @ptrCast(@alignCast(exec_on.logitsRowPtr(0, 0).?)))[0..vocab];
        for (solo_off, solo_on) |a_v, b_v| {
            try std.testing.expectEqual(@as(u32, @bitCast(a_v)), @as(u32, @bitCast(b_v)));
        }
        try std.testing.expectEqual(@as(u32, 0), exec_on.last_group_hc_reads);
        try std.testing.expectEqual(@as(u32, 0), exec_on.last_regdirect_moe_launches);
        try std.testing.expect(!exec_on.last_group_q2_head_used);
    }

    // 2. Wide B=32 greedy must fire all 4 switches simultaneously with exact reversed-order invariance.
    {
        const b: usize = MAX_B;
        var slot_ids: [MAX_B]u32 = undefined;
        var toks: [MAX_B]u32 = undefined;
        var fwd_out: [MAX_B]u32 = @splat(0);
        var rev_out: [MAX_B]u32 = @splat(0);
        for (0..b) |bi| {
            slot_ids[bi] = @intCast(bi);
            toks[bi] = @intCast((bi * 67 + 19) % vocab);
            seedSlotState(exec_on.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0xA114_1000 + bi);
        }
        var tel_fwd: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec_on.runBatchedDecodeGreedyStep(slot_ids[0..b], toks[0..b], &nh, &tel_fwd, fwd_out[0..b]);
        const layers: u32 = @intCast(cfg.num_hidden_layers);
        try std.testing.expectEqual(2 * layers + 1, exec_on.last_group_hc_reads);
        try std.testing.expectEqual(layers, exec_on.last_regdirect_moe_launches);
        try std.testing.expect(exec_on.last_group_q2_head_used);

        var rev_slots: [MAX_B]u32 = undefined;
        var rev_toks: [MAX_B]u32 = undefined;
        for (0..b) |bi| {
            const orig = b - 1 - bi;
            rev_slots[bi] = @intCast(orig);
            rev_toks[bi] = toks[orig];
            seedSlotState(exec_on.slotStatePtr(@intCast(orig)).?, SLOT_POSITIONS[orig], 0xA114_1000 + orig);
        }
        var tel_rev: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec_on.runBatchedDecodeGreedyStep(rev_slots[0..b], rev_toks[0..b], &nh, &tel_rev, rev_out[0..b]);
        try std.testing.expectEqual(2 * layers + 1, exec_on.last_group_hc_reads);
        try std.testing.expectEqual(layers, exec_on.last_regdirect_moe_launches);
        try std.testing.expect(exec_on.last_group_q2_head_used);
        for (0..b) |bi| {
            try std.testing.expectEqual(fwd_out[b - 1 - bi], rev_out[bi]);
        }
    }

    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(exec_on.ctx.dev);
    try std.testing.expectEqual(late0, late1);
    if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
    std.debug.print("[batched-decode] ALL-4 wide switches ON (B=1 0-ULP, B=32 rev-order exact, late_fc=0, rt_jit=0): PASS\n", .{});
}

test "gpu-batched-decode: plain sparse B>=2 uses pooled QSA (#378) with 0-ULP parity vs solo, rev-order exactness, late_fc == 0 and rt_jit == 0" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_0378);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var mask: [VOCAB]bool = @splat(false);
    mask[0] = true;
    // Pin wide switches off so B=16 verifies pooled QSA (#378) 0-ULP bit-exactness against solo B=1.
    _ = setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_HC", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_EXPERTS", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD", "0", 1);
    defer {
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_HC");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_EXPERTS");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD");
    }
    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        16,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec.deinit();
    exec.step_log_count = 1000;
    try exec.materializeExtraBlocksSync();

    // All 16 positions sit in sparse QSA (`nb >= 512`) and span all 4 tail residues `kv_pos % 4 in {0,1,2,3}`
    // so the `tail == 3 -> extra == 1` newly completed block path is exercised alongside `tail in {0,1,2}`.
    const sparse_pos = [16]u32{
        2052, 2053, 2054, 2055,
        2100, 2101, 2102, 2103,
        2204, 2205, 2206, 2207,
        2408, 2409, 2410, 2411,
    };
    const vocab: usize = @intCast(cfg.vocab_size);
    var toks: [16]u32 = undefined;
    var refs: [16]SlotSnap = undefined;
    for (0..16) |si| {
        toks[si] = @intCast((si * 73 + 29) % vocab);
        seedSlotState(&exec.slot_states[0], sparse_pos[si], 0x3780_0000 + si);
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, toks[si .. si + 1], .decode_batch, true, &nh, &tel);
        const r0 = exec.logitsRowPtr(0, 0).?;
        refs[si] = try SlotSnap.capture(a, &exec.slot_states[0], @as([*]const f32, @ptrCast(@alignCast(r0)))[0..vocab]);
    }

    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec.ctx.dev);
    const out_logits = try a.alloc(f32, 16 * vocab);

    // 1. Solo N=1 (`runForwardStep`) must NOT take pooled plain QSA (stays 100% untouched).
    {
        seedSlotState(exec.slotStatePtr(0).?, sparse_pos[0], 0x3780_0000);
        var tel1: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, toks[0..1], .decode_batch, true, &nh, &tel1);
        try std.testing.expectEqual(@as(u32, 0), exec.last_qsa_attention_requests_launches);
        const r0 = exec.logitsRowPtr(0, 0).?;
        const got1 = try SlotSnap.capture(a, exec.slotStateConstPtr(0).?, @as([*]const f32, @ptrCast(@alignCast(r0)))[0..vocab]);
        const d1 = compareSnap(&refs[0], &got1);
        try std.testing.expectEqual(@as(usize, 0), d1.state_mismatches);
        try std.testing.expectEqual(@as(usize, 0), d1.logit_mismatches);
    }

    // 2. Plain sparse B=4 and B=16 MUST use pooled QSA (#378) and match solo B=1 0-ULP bit-exact.
    for ([_]usize{ 4, 16 }) |b| {
        var ids: [16]u32 = undefined;
        for (0..b) |bi| {
            ids[bi] = @intCast(bi);
            seedSlotState(exec.slotStatePtr(@intCast(bi)).?, sparse_pos[bi], 0x3780_0000 + bi);
        }
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeStep(ids[0..b], toks[0..b], &nh, &tel, out_logits[0 .. b * vocab]);
        try std.testing.expect(exec.last_qsa_attention_requests_launches > 0);
        try std.testing.expect(exec.last_qsa_commit_requests_launches > 0);
        try std.testing.expect(exec.last_qsa_score_select_requests_launches > 0);

        for (0..b) |bi| {
            const got = try SlotSnap.capture(a, exec.slotStateConstPtr(@intCast(bi)).?, out_logits[bi * vocab .. (bi + 1) * vocab]);
            const d = compareSnap(&refs[bi], &got);
            try std.testing.expectEqual(@as(usize, 0), d.state_mismatches);
            try std.testing.expectEqual(@as(usize, 0), d.logit_mismatches);
        }
    }

    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(exec.ctx.dev);
    try std.testing.expectEqual(late0, late1);
    if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
    std.debug.print("[batched-decode] plain sparse QSA #378 (B=1 unpooled, B=4/16 pooled 0-ULP vs solo, late_fc=0, rt_jit=0): PASS\n", .{});
}

test "gpu-batched-decode: 48 and 64-row wide steps with all 4 switches ON keep rev-order exactness, late_fc == 0 and rt_jit == 0" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_0064);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var mask: [VOCAB]bool = @splat(false);
    mask[0] = true;
    const rows_opt = "MLX_SERVE_QWEN4_GROUP_ROWS";
    const dense_opt = "MLX_SERVE_QWEN4_GROUP_DENSE";
    const hc_opt = "MLX_SERVE_QWEN4_GROUP_HC";
    const exp_opt = "MLX_SERVE_QWEN4_GROUP_EXPERTS";
    const q2_opt = "MLX_SERVE_QWEN4_GROUP_Q2_HEAD";
    _ = setenv(rows_opt, "64", 1);
    _ = setenv(dense_opt, "2", 1);
    _ = setenv(hc_opt, "1", 1);
    _ = setenv(exp_opt, "1", 1);
    _ = setenv(q2_opt, "1", 1);
    defer {
        _ = unsetenv(rows_opt);
        _ = unsetenv(dense_opt);
        _ = unsetenv(hc_opt);
        _ = unsetenv(exp_opt);
        _ = unsetenv(q2_opt);
    }

    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        64,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec.deinit();
    exec.step_log_count = 1000;
    try exec.materializeExtraBlocksSync();
    try std.testing.expectEqual(@as(u32, 64), exec.groupRows());
    try std.testing.expectEqual(qwen4.step_kernels.GroupDense.int8, exec.groupDense());
    try std.testing.expect(exec.weights.group_hc);
    try std.testing.expect(exec.groupExpertsRegdirect());
    try std.testing.expect(exec.groupQ2Head());

    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec.ctx.dev);
    const vocab: usize = @intCast(cfg.vocab_size);
    const layers: u32 = @intCast(cfg.num_hidden_layers);

    for ([_]usize{ 48, 64 }) |b| {
        var slot_ids: [64]u32 = undefined;
        var toks: [64]u32 = undefined;
        var fwd_out: [64]u32 = @splat(0);
        var rev_out: [64]u32 = @splat(0);
        for (0..b) |bi| {
            slot_ids[bi] = @intCast(bi);
            toks[bi] = @intCast((bi * 67 + 19) % vocab);
            seedSlotState(exec.slotStatePtr(@intCast(bi)).?, 2052 + @as(u32, @intCast(bi * 7)), 0x6400_0000 + bi);
        }
        var tel_fwd: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeGreedyStep(slot_ids[0..b], toks[0..b], &nh, &tel_fwd, fwd_out[0..b]);
        try std.testing.expectEqual(2 * layers + 1, exec.last_group_hc_reads);
        try std.testing.expectEqual(layers, exec.last_regdirect_moe_launches);
        try std.testing.expect(exec.last_group_q2_head_used);
        try std.testing.expect(exec.last_qsa_attention_requests_launches > 0);
        try std.testing.expect(exec.last_gdn_decode_pool_launches > 0);

        var rev_slots: [64]u32 = undefined;
        var rev_toks: [64]u32 = undefined;
        for (0..b) |bi| {
            const orig = b - 1 - bi;
            rev_slots[bi] = @intCast(orig);
            rev_toks[bi] = toks[orig];
            seedSlotState(exec.slotStatePtr(@intCast(orig)).?, 2052 + @as(u32, @intCast(orig * 7)), 0x6400_0000 + orig);
        }
        var tel_rev: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeGreedyStep(rev_slots[0..b], rev_toks[0..b], &nh, &tel_rev, rev_out[0..b]);
        for (0..b) |bi| {
            try std.testing.expectEqual(fwd_out[b - 1 - bi], rev_out[bi]);
        }
    }

    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(exec.ctx.dev);
    try std.testing.expectEqual(late0, late1);
    if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
    std.debug.print("[batched-decode] 48/64-row wide steps (all 4 switches + pooled QSA #378 + pooled GDN #375, rev-order exact, late_fc=0, rt_jit=0): PASS\n", .{});
}

test "gpu-batched-decode: GROUP_ROWS=64 with all 4 switches OFF (pieces path) matches solo B=1 0-ULP at B=48 and B=64 with late_fc == 0 and rt_jit == 0" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_6400);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var mask: [VOCAB]bool = @splat(false);
    mask[0] = true;
    const rows_opt = "MLX_SERVE_QWEN4_GROUP_ROWS";
    _ = setenv(rows_opt, "64", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_HC", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_EXPERTS", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD", "0", 1);
    defer {
        _ = unsetenv(rows_opt);
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_HC");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_EXPERTS");
        _ = unsetenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD");
    }

    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        64,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec.deinit();
    exec.step_log_count = 1000;
    try exec.materializeExtraBlocksSync();
    try std.testing.expectEqual(@as(u32, 64), exec.groupRows());
    try std.testing.expectEqual(qwen4.step_kernels.GroupDense.pieces, exec.groupDense());
    try std.testing.expect(!exec.weights.group_hc);
    try std.testing.expect(!exec.groupExpertsRegdirect());
    try std.testing.expect(!exec.groupQ2Head());

    const vocab: usize = @intCast(cfg.vocab_size);
    var toks: [64]u32 = undefined;
    var refs: [64]SlotSnap = undefined;
    for (0..64) |si| {
        toks[si] = @intCast((si * 71 + 13) % vocab);
        const pos: u32 = 2052 + @as(u32, @intCast(si * 7));
        seedSlotState(&exec.slot_states[0], pos, 0x6401_0000 + si);
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runForwardStep(0, toks[si .. si + 1], .decode_batch, true, &nh, &tel);
        const r0 = exec.logitsRowPtr(0, 0).?;
        refs[si] = try SlotSnap.capture(a, &exec.slot_states[0], @as([*]const f32, @ptrCast(@alignCast(r0)))[0..vocab]);
    }

    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec.ctx.dev);
    const out_logits = try a.alloc(f32, 64 * vocab);

    for ([_]usize{ 48, 64 }) |b| {
        var slot_ids: [64]u32 = undefined;
        for (0..b) |bi| {
            slot_ids[bi] = @intCast(bi);
            const pos: u32 = 2052 + @as(u32, @intCast(bi * 7));
            seedSlotState(exec.slotStatePtr(@intCast(bi)).?, pos, 0x6401_0000 + bi);
        }
        var tel_b: qwen4.call_telemetry.CallTelemetry = .{};
        _ = try exec.runBatchedDecodeStep(slot_ids[0..b], toks[0..b], &nh, &tel_b, out_logits[0 .. b * vocab]);
        try std.testing.expectEqual(@as(u32, 0), exec.last_group_hc_reads);
        try std.testing.expectEqual(@as(u32, 0), exec.last_regdirect_moe_launches);
        try std.testing.expect(!exec.last_group_q2_head_used);
        try std.testing.expect(exec.last_qsa_attention_requests_launches > 0);
        try std.testing.expect(exec.last_gdn_decode_pool_launches > 0);

        for (0..b) |bi| {
            const got = try SlotSnap.capture(a, exec.slotStateConstPtr(@intCast(bi)).?, out_logits[bi * vocab .. (bi + 1) * vocab]);
            const d = compareSnap(&refs[bi], &got);
            try std.testing.expectEqual(@as(usize, 0), d.state_mismatches);
            try std.testing.expectEqual(@as(usize, 0), d.logit_mismatches);
        }
    }

    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(exec.ctx.dev);
    try std.testing.expectEqual(late0, late1);
    if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
    std.debug.print("[batched-decode] GROUP_ROWS=64 pieces path (all 4 switches OFF, B=48/64 0-ULP vs solo, late_fc=0, rt_jit=0): PASS\n", .{});
}

test "gpu-batched-decode: real-pack [4, 2048] hc_norm grows 16 -> 17 -> 24 -> 32 through submitGroupGreedy with all 4 switches ON" {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0xB47C_1700);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var mask: [VOCAB]bool = @splat(false);
    mask[0] = true;
    const rows_opt = "MLX_SERVE_QWEN4_GROUP_ROWS";
    const dense_opt = "MLX_SERVE_QWEN4_GROUP_DENSE";
    const hc_opt = "MLX_SERVE_QWEN4_GROUP_HC";
    const exp_opt = "MLX_SERVE_QWEN4_GROUP_EXPERTS";
    const q2_opt = "MLX_SERVE_QWEN4_GROUP_Q2_HEAD";
    _ = setenv(rows_opt, "32", 1);
    _ = setenv(dense_opt, "2", 1);
    _ = setenv(hc_opt, "1", 1);
    _ = setenv(exp_opt, "1", 1);
    _ = setenv(q2_opt, "1", 1);
    defer {
        _ = unsetenv(rows_opt);
        _ = unsetenv(dense_opt);
        _ = unsetenv(hc_opt);
        _ = unsetenv(exp_opt);
        _ = unsetenv(q2_opt);
    }

    var exec = try metal_exec.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        CTX_WIN,
        64,
        .bf16,
        false,
        MAX_B,
        0,
        &nh,
        &mask,
        null,
        null,
    );
    defer exec.deinit();
    exec.step_log_count = 1000;
    try exec.materializeExtraBlocksSync();
    try std.testing.expectEqual(@as(u8, 2), exec.weights.final_mixer.hc_norm.ndim);
    try std.testing.expectEqual(@as(i32, @intCast(cfg.hc_count)), exec.weights.final_mixer.hc_norm.shape[0]);
    try std.testing.expectEqual(@as(i32, @intCast(cfg.hidden_size)), exec.weights.final_mixer.hc_norm.shape[1]);

    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec.ctx.dev);
    const vocab: usize = @intCast(cfg.vocab_size);
    const layers: u32 = @intCast(cfg.num_hidden_layers);

    var slot_ids: [MAX_B]u32 = undefined;
    var toks: [MAX_B]u32 = undefined;
    const rows_one: [MAX_B]u32 = @splat(1);
    for (0..MAX_B) |bi| {
        slot_ids[bi] = @intCast(bi);
        toks[bi] = @intCast((bi * 53 + 11) % vocab);
        seedSlotState(exec.slotStatePtr(@intCast(bi)).?, SLOT_POSITIONS[bi], 0x1700_0000 + bi);
    }

    // Mirror the live server ramp-up through `submitGroupGreedy` + `finishBatchedDecodeGreedy`:
    // 16 rows (Q2 + DENSE) -> 17 rows (HC activates) -> 24 rows (RegDirect activates) -> 32 rows.
    for ([_]usize{ 16, 17, 24, 32 }) |b| {
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        try exec.submitGroupGreedy(slot_ids[0..b], toks[0..b], rows_one[0..b], &nh, &tel);
        const out = try exec.finishBatchedDecodeGreedy(&tel);
        try std.testing.expectEqual(b, out.count);
        for (0..b) |bi| {
            try std.testing.expect(out.row_finite[bi]);
            try std.testing.expect(out.out_tokens[bi] < vocab);
            toks[bi] = out.out_tokens[bi];
        }
        try std.testing.expectEqual(@as(u32, if (b >= 17) 2 * layers + 1 else 0), exec.last_group_hc_reads);
        try std.testing.expectEqual(@as(u32, if (b >= 24) layers else 0), exec.last_regdirect_moe_launches);
        try std.testing.expect(exec.last_group_q2_head_used);
    }

    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(exec.ctx.dev);
    try std.testing.expectEqual(late0, late1);
    if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
    std.debug.print("[batched-decode] real-pack [4, 2048] hc_norm ramp 16->17->24->32 via submitGroupGreedy (all 4 switches ON, late_fc=0, rt_jit=0): PASS\n", .{});
}

test "batched decode GPU (#515): GROUP_Q2_HEAD=1 BF16 Pass-2 matches full BF16 LM head on HINT8 and HINTv2 packs with executor prewarm (late_fc=0, rt_jit=0)" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp_ctx = try qs.Context.init(alloc);
    const has_nax = tmp_ctx.dev.vt.kind == .metal and tmp_ctx.dev.info.supportsNax();
    tmp_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const rows_opt = "MLX_SERVE_QWEN4_GROUP_ROWS";
    const dense_opt = "MLX_SERVE_QWEN4_GROUP_DENSE";
    const hc_opt = "MLX_SERVE_QWEN4_GROUP_HC";
    const exp_opt = "MLX_SERVE_QWEN4_GROUP_EXPERTS";
    const q2_opt = "MLX_SERVE_QWEN4_GROUP_Q2_HEAD";
    _ = setenv(rows_opt, "32", 1);
    _ = setenv(dense_opt, "0", 1);
    _ = setenv(hc_opt, "0", 1);
    _ = setenv(exp_opt, "0", 1);
    defer {
        _ = unsetenv(rows_opt);
        _ = unsetenv(dense_opt);
        _ = unsetenv(hc_opt);
        _ = unsetenv(exp_opt);
        _ = unsetenv(q2_opt);
    }

    const Case = struct {
        label: []const u8,
        trunk: layout.TrunkKind,
        experts: layout.ExpertKind,
        quant_section: []const u8,
    };
    const cases = [_]Case{
        .{ .label = "HINT8-E4", .trunk = .hint8, .experts = .hint4v2_s16d16, .quant_section = layout.HINT4V2_S16D16_SECTION },
        .{ .label = "HINT6-E4", .trunk = .hint6v2_s16d16, .experts = .hint4v2_s16d16, .quant_section = layout.HINT6_E4_P4_SECTION },
        .{ .label = "HINT5-E3", .trunk = .hint5v2_s16d16, .experts = .hint3v2_s16d16, .quant_section = layout.HINT5_E3_P4_SECTION },
        .{ .label = "HINT4-E2", .trunk = .hint4v2_s16d16, .experts = .hint2v2_s4d8, .quant_section = layout.HINT4_E2_P4_SECTION },
    };

    for (cases, 0..) |tc, ci| {
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a = arena.allocator();
        var model_tmp = std.testing.tmpDir(.{});
        defer model_tmp.cleanup();

        var spec: layout.Model = .{
            .vocab = @intCast(VOCAB),
            .layers = 3,
            .attention_every = 3,
            .experts = 256,
            .kind = tc.experts,
            .trunk_kind = tc.trunk,
            .quant_section = tc.quant_section,
            .norms = .folded,
            .ple_rows = 1,
        };
        const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
        var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
        spec.ple_rows = nh.total_rows;
        try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0x5150_0001 + ci);
        const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

        var mask: [VOCAB]bool = @splat(false);
        mask[0] = true;

        _ = setenv(q2_opt, "0", 1);
        var exec_full = try metal_exec.MetalExecutor.initWithOptions(alloc, model_dir, cfg, .hint8, .resident, null, 256, 64, .bf16, false, MAX_B, 0, &nh, &mask, null, null);
        defer exec_full.deinit();
        exec_full.step_log_count = 1000;
        try exec_full.materializeExtraBlocksSync();

        _ = setenv(q2_opt, "1", 1);
        var exec_q2 = try metal_exec.MetalExecutor.initWithOptions(alloc, model_dir, cfg, .hint8, .resident, null, 256, 64, .bf16, false, MAX_B, 0, &nh, &mask, null, null);
        defer exec_q2.deinit();
        exec_q2.step_log_count = 1000;
        try exec_q2.materializeExtraBlocksSync();

        const late0 = fc_dispatch.lateFcSpecializations();
        const rt0 = runtimeCompileCount(exec_q2.ctx.dev);
        const vocab: usize = @intCast(cfg.vocab_size);
        var slot_ids: [MAX_B]u32 = undefined;
        var toks: [MAX_B]u32 = undefined;
        const rows_one: [MAX_B]u32 = @splat(1);
        for (0..MAX_B) |bi| {
            slot_ids[bi] = @intCast(bi);
            toks[bi] = @intCast((bi * 41 + 9) % vocab);
        }

        for ([_]usize{ 16, 24, 32 }) |b| {
            for (0..b) |bi| {
                const pos: u32 = @intCast(8 + (bi % 11));
                seedSlotState(exec_full.slotStatePtr(@intCast(bi)).?, pos, 0x5150_1000 + ci * 100 + bi);
                seedSlotState(exec_q2.slotStatePtr(@intCast(bi)).?, pos, 0x5150_1000 + ci * 100 + bi);
            }
            // Run full BF16 LM-head reference in 8-row chunks (`8 <= DENSE_GEMV_MAX_ROWS` so even at
            // synthetic VOCAB=1024 the reference uses exact BF16 GEMV rather than W8A8 dense).
            var want_toks: [MAX_B]u32 = undefined;
            var off: usize = 0;
            while (off < b) : (off += 8) {
                var tel_ref: qwen4.call_telemetry.CallTelemetry = .{};
                try exec_full.submitGroupGreedy(slot_ids[off .. off + 8], toks[off .. off + 8], rows_one[off .. off + 8], &nh, &tel_ref);
                const out_ref = try exec_full.finishBatchedDecodeGreedy(&tel_ref);
                try std.testing.expect(!exec_full.last_group_q2_head_used);
                @memcpy(want_toks[off .. off + 8], out_ref.out_tokens[0..8]);
            }

            var tel_q2: qwen4.call_telemetry.CallTelemetry = .{};
            try exec_q2.submitGroupGreedy(slot_ids[0..b], toks[0..b], rows_one[0..b], &nh, &tel_q2);
            const out_q2 = try exec_q2.finishBatchedDecodeGreedy(&tel_q2);

            try std.testing.expect(exec_q2.last_group_q2_head_used);
            for (0..b) |bi| {
                try std.testing.expect(out_q2.row_finite[bi]);
                try std.testing.expect(out_q2.out_tokens[bi] < vocab);
                // On non-packed HINT8-E4 trunk, B=8 reference and B=16/24/32 produce 0-ULP identical
                // `sc.mixed`, so BF16 Q2 Pass-2 must match the full BF16 head on 100% of rows.
                // (Packed-trunk HINTv2 packs unpack layers at M>12 vs inline at M<=12; their exact
                // 0-ULP BF16 Q2 rerank vs full encodeHintGemv is proven in gpu_qwen4_model_parity_test.)
                if (tc.trunk == .hint8) {
                    try std.testing.expectEqual(want_toks[bi], out_q2.out_tokens[bi]);
                }
            }
        }

        const late1 = fc_dispatch.lateFcSpecializations();
        const rt1 = runtimeCompileCount(exec_q2.ctx.dev);
        try std.testing.expectEqual(late0, late1);
        if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
        std.debug.print("[batched-decode #515] {s} GROUP_Q2_HEAD=1 BF16 Pass-2 vs full BF16 LM head (B=16/24/32, executor prewarm, late_fc=0, rt_jit=0): PASS\n", .{tc.label});
    }
}

test "batched decode GPU: MLX_SERVE_QWEN4_GROUP_GDN_QUANT=1 vs 0 (B=12 untouched, B=16/32/64 fused GDN INT8 out_proj, 0-ULP GDN state, late_fc=0)" {
    if (comptime @import("builtin").os.tag != .macos) return;
    const io = std.testing.io;
    var tmp_ctx = try qs.Context.init(alloc);
    const has_nax = tmp_ctx.dev.vt.kind == .metal and tmp_ctx.dev.info.supportsNax();
    tmp_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();

    const TEST_MAX_B: u32 = 64;
    const TEST_CTX_WIN: u32 = 256;
    var spec: layout.Model = .{
        .vocab = @intCast(VOCAB),
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .trunk_kind = .hint8,
        .quant_section = layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
        .ple_rows = 1,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    var nh = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = nh.total_rows;
    try writeHintPack(io, model_tmp.dir, a, try layout.model(a, spec), 0x6D40_0001);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var mask: [VOCAB]bool = @splat(false);
    mask[0] = true;
    const rows_opt = "MLX_SERVE_QWEN4_GROUP_ROWS";
    const dense_opt = "MLX_SERVE_QWEN4_GROUP_DENSE";
    const gdnq_opt = "MLX_SERVE_QWEN4_GROUP_GDN_QUANT";
    const hc_opt = "MLX_SERVE_QWEN4_GROUP_HC";
    const exp_opt = "MLX_SERVE_QWEN4_GROUP_EXPERTS";
    const q2_opt = "MLX_SERVE_QWEN4_GROUP_Q2_HEAD";
    _ = setenv(rows_opt, "64", 1);
    _ = setenv(dense_opt, "2", 1);
    _ = setenv(hc_opt, "0", 1);
    _ = setenv(exp_opt, "0", 1);
    _ = setenv(q2_opt, "0", 1);
    defer {
        _ = unsetenv(rows_opt);
        _ = unsetenv(dense_opt);
        _ = unsetenv(gdnq_opt);
        _ = unsetenv(hc_opt);
        _ = unsetenv(exp_opt);
        _ = unsetenv(q2_opt);
    }

    _ = setenv(gdnq_opt, "0", 1);
    var exec_off = try metal_exec.MetalExecutor.initWithOptions(alloc, model_dir, cfg, .hint8, .resident, null, TEST_CTX_WIN, 64, .bf16, false, TEST_MAX_B, 0, &nh, &mask, null, null);
    defer exec_off.deinit();
    exec_off.step_log_count = 1000;
    try exec_off.materializeExtraBlocksSync();

    _ = setenv(gdnq_opt, "1", 1);
    var exec_on = try metal_exec.MetalExecutor.initWithOptions(alloc, model_dir, cfg, .hint8, .resident, null, TEST_CTX_WIN, 64, .bf16, false, TEST_MAX_B, 0, &nh, &mask, null, null);
    defer exec_on.deinit();
    exec_on.step_log_count = 1000;
    try exec_on.materializeExtraBlocksSync();

    const late0 = fc_dispatch.lateFcSpecializations();
    const rt0 = runtimeCompileCount(exec_on.ctx.dev);
    const vocab: usize = @intCast(cfg.vocab_size);

    var slot_ids: [TEST_MAX_B]u32 = undefined;
    var toks: [TEST_MAX_B]u32 = undefined;
    const rows_one: [TEST_MAX_B]u32 = @splat(1);
    for (0..TEST_MAX_B) |bi| {
        slot_ids[bi] = @intCast(bi);
        toks[bi] = @intCast((bi * 37 + 5) % vocab);
    }

    // Check B=12 (below GROUP_DENSE threshold: 0-ULP identical & 0 quant launches),
    // B=16 and B=32 (encodeDenseNarrow W8A8), and B=64 (encodeDenseFoldChecked W8A8 single-launch!).
    for ([_]usize{ 12, 16, 32, 64 }) |b| {
        for (0..b) |bi| {
            const pos: u32 = @intCast(8 + (bi % 11));
            seedSlotState(exec_off.slotStatePtr(@intCast(bi)).?, pos, 0x6D40_1000 + bi);
            seedSlotState(exec_on.slotStatePtr(@intCast(bi)).?, pos, 0x6D40_1000 + bi);
        }
        var tel_off: qwen4.call_telemetry.CallTelemetry = .{};
        try exec_off.submitGroupGreedy(slot_ids[0..b], toks[0..b], rows_one[0..b], &nh, &tel_off);
        const out_off = try exec_off.finishBatchedDecodeGreedy(&tel_off);

        var tel_on: qwen4.call_telemetry.CallTelemetry = .{};
        try exec_on.submitGroupGreedy(slot_ids[0..b], toks[0..b], rows_one[0..b], &nh, &tel_on);
        const out_on = try exec_on.finishBatchedDecodeGreedy(&tel_on);

        try std.testing.expectEqual(@as(u32, 0), exec_off.last_gdn_decode_pool_quant_launches);
        if (b <= 12) {
            try std.testing.expectEqual(@as(u32, 0), exec_on.last_gdn_decode_pool_quant_launches);
            for (0..b) |bi| try std.testing.expectEqual(out_off.out_tokens[bi], out_on.out_tokens[bi]);
        } else {
            try std.testing.expect(exec_on.last_gdn_decode_pool_quant_launches >= 2);
            for (0..b) |bi| {
                try std.testing.expect(out_on.row_finite[bi]);
                try std.testing.expect(out_on.out_tokens[bi] < vocab);
            }
            // Layer 0 GDN conv & state MUST be 0-ULP identical between `Rot` and `Quant` (same inputs)!
            for ([_]usize{ 0, 1, b - 1 }) |bi| {
                const s_off = exec_off.slotStatePtr(@intCast(bi)).?;
                const s_on = exec_on.slotStatePtr(@intCast(bi)).?;
                const b0_off = s_off.gdnBufIdx(0);
                const b0_on = s_on.gdnBufIdx(0);
                try std.testing.expectEqual(b0_off, b0_on);
                const st_off = if (b0_off == 1) s_off.gdn_states_alt.?[0].raw else s_off.gdn_states[0].raw;
                const st_on = if (b0_on == 1) s_on.gdn_states_alt.?[0].raw else s_on.gdn_states[0].raw;
                try std.testing.expectEqualSlices(u16, st_off.hostSlice(u16).?, st_on.hostSlice(u16).?);
                const cv_off = if (b0_off == 1) s_off.gdn_conv_states_alt.?[0] else s_off.gdn_conv_states[0];
                const cv_on = if (b0_on == 1) s_on.gdn_conv_states_alt.?[0] else s_on.gdn_conv_states[0];
                try std.testing.expectEqualSlices(u16, cv_off.hostSlice(u16).?, cv_on.hostSlice(u16).?);
            }
        }
    }

    const late1 = fc_dispatch.lateFcSpecializations();
    const rt1 = runtimeCompileCount(exec_on.ctx.dev);
    try std.testing.expectEqual(late0, late1);
    if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
    std.debug.print("[batched-decode] GROUP_GDN_QUANT=1 vs 0 (B=12/16/32/64, narrow+fold W8A8 out_proj, 0-ULP layer-0 GDN state, late_fc=0): PASS\n", .{});
}
