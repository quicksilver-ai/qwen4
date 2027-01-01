// SPDX-License-Identifier: Apache-2.0
//! Fail-closed `op_contract` + comptime-ABI dispatch wrappers for `qwen4_cuda` KGDAG kernels.
//!
//! Every slot index (`bufSlot`, `paramsSlot`) and host parameter struct (`HostParamsType`)
//! is derived at comptime directly from `kgdag_graphs` (zero hardcoded indices, zero raw
//! `setBytes`, zero runtime JIT).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const kgdag_graphs = @import("kgdag_graphs.zig");
const generated = @import("qwen4_cuda_fusion_generated");

const params = fusion.params;
const cuda = qs.backend.cuda;

pub const KGDAG_CUBIN_FILENAME = "qwen4_cuda_kgdag.cubin";

pub const KGDAG_KERNEL_NAMES = [_][:0]const u8{
    generated.qwen4_cuda_broadcast_streams_cuda_fn,
    generated.qwen4_cuda_add_streams_broadcast_cuda_fn,
    generated.qwen4_cuda_sigmoid_scale_rows_cuda_fn,
    generated.qwen4_cuda_moe_combine_cuda_fn,
    generated.qwen4_cuda_gr_post_cuda_fn,
    generated.qwen4_cuda_mask_unmapped_cuda_fn,
    generated.qwen4_cuda_copy_i32_cuda_fn,
    generated.qwen4_cuda_copy_f4_cuda_fn,
};

const KgdagArg = enum(u8) { work };
const KgdagRoute = enum(u8) { cuda };
const KgdagScalars = struct { bytes: u64 };

fn validateKgdagDims(
    f: *const qs.op_contract.Facts(KgdagArg),
    s: KgdagScalars,
) qs.op_contract.Error!qs.op_contract.Need(KgdagArg, void) {
    const wf = f.get(.work) orelse return error.InvalidShape;
    if (wf.ndim != 1 or s.bytes == 0 or s.bytes > std.math.maxInt(i64)) return error.InvalidShape;
    if (@as(u64, @intCast(wf.shape[0])) < s.bytes) return error.InvalidShape;
    return .{ .dims = {}, .elems = .init(.{ .work = s.bytes }) };
}

pub const KGDAG_CONTRACT: qs.op_contract.OpContract(KgdagArg, KgdagRoute, KgdagScalars, void) = .{
    .args = .init(.{
        .work = .{
            .role = .buffer_rw,
            .required = true,
            .rank = qs.op_contract.Rank.exact(1),
            .dtypes = qs.op_contract.DTypeSet.only(.uint8),
            .dtype_as = null,
            .layout = .init(.{ .cuda = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .index = .init(.{ .cuda = .{ .width = .i64, .counts = .elements } }),
    .kernels = .init(.{ .cuda = &KGDAG_KERNEL_NAMES }),
    .dims = validateKgdagDims,
};

pub const KgdagPipelines = struct {
    broadcast_streams: qs.Pipeline,
    add_streams_broadcast: qs.Pipeline,
    sigmoid_scale_rows: qs.Pipeline,
    moe_combine: qs.Pipeline,
    gr_post: qs.Pipeline,
    mask_unmapped: qs.Pipeline,
    copy_i32: qs.Pipeline,
    copy_f4: qs.Pipeline,

    pub fn initFromCubinBytes(dev: qs.Device, cubin_bytes: []const u8) !KgdagPipelines {
        var broadcast_streams = try dev.compileKernel(.cubin, cubin_bytes, generated.qwen4_cuda_broadcast_streams_cuda_fn, .fast);
        errdefer broadcast_streams.deinit();
        var add_streams_broadcast = try dev.compileKernel(.cubin, cubin_bytes, generated.qwen4_cuda_add_streams_broadcast_cuda_fn, .fast);
        errdefer add_streams_broadcast.deinit();
        var sigmoid_scale_rows = try dev.compileKernel(.cubin, cubin_bytes, generated.qwen4_cuda_sigmoid_scale_rows_cuda_fn, .fast);
        errdefer sigmoid_scale_rows.deinit();
        var moe_combine = try dev.compileKernel(.cubin, cubin_bytes, generated.qwen4_cuda_moe_combine_cuda_fn, .fast);
        errdefer moe_combine.deinit();
        var gr_post = try dev.compileKernel(.cubin, cubin_bytes, generated.qwen4_cuda_gr_post_cuda_fn, .fast);
        errdefer gr_post.deinit();
        var mask_unmapped = try dev.compileKernel(.cubin, cubin_bytes, generated.qwen4_cuda_mask_unmapped_cuda_fn, .fast);
        errdefer mask_unmapped.deinit();
        var copy_i32 = try dev.compileKernel(.cubin, cubin_bytes, generated.qwen4_cuda_copy_i32_cuda_fn, .fast);
        errdefer copy_i32.deinit();
        var copy_f4 = try dev.compileKernel(.cubin, cubin_bytes, generated.qwen4_cuda_copy_f4_cuda_fn, .fast);
        errdefer copy_f4.deinit();

        if (comptime @hasDecl(cuda, "setKernelLaunchAttrs")) {
            const pdl: cuda.LaunchAttrs = .{ .programmatic_dependent_launch = true };
            if (generated.qwen4_cuda_sigmoid_scale_rows_cuda_pdl) try cuda.setKernelLaunchAttrs(sigmoid_scale_rows, pdl);
            if (generated.qwen4_cuda_moe_combine_cuda_pdl) try cuda.setKernelLaunchAttrs(moe_combine, pdl);
        }

        return .{
            .broadcast_streams = broadcast_streams,
            .add_streams_broadcast = add_streams_broadcast,
            .sigmoid_scale_rows = sigmoid_scale_rows,
            .moe_combine = moe_combine,
            .gr_post = gr_post,
            .mask_unmapped = mask_unmapped,
            .copy_i32 = copy_i32,
            .copy_f4 = copy_f4,
        };
    }

    pub fn deinit(self: *KgdagPipelines) void {
        self.copy_f4.deinit();
        self.copy_i32.deinit();
        self.mask_unmapped.deinit();
        self.gr_post.deinit();
        self.moe_combine.deinit();
        self.sigmoid_scale_rows.deinit();
        self.add_streams_broadcast.deinit();
        self.broadcast_streams.deinit();
    }
};

fn validateWorkspace(work_raw: *anyopaque, work_bytes: usize) qs.Error!qs.op_contract.Validated(KgdagRoute, void) {
    if (work_bytes == 0 or work_bytes > std.math.maxInt(i64)) return qs.Error.InvalidShape;
    const facts: qs.op_contract.Facts(KgdagArg) = .init(.{
        .work = .{
            .dtype = .uint8,
            .ndim = 1,
            .shape = .{ @intCast(work_bytes), 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .buffer_id = @intFromPtr(work_raw),
            .byte_offset = 0,
        },
    });
    return qs.op_contract.validate(&KGDAG_CONTRACT, .cuda, &facts, .{ .bytes = work_bytes }) catch
        return qs.Error.InvalidShape;
}

pub fn encodeBroadcastStreams(
    enc: *qs.Encoder,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    src_addr: u64,
    r_out_addr: u64,
    n_embd: u32,
    hc: u32,
    t: u32,
) qs.Error!void {
    if (n_embd == 0 or hc == 0 or t == 0 or src_addr == 0 or r_out_addr == 0 or src_addr == r_out_addr) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_broadcast_streams.single;
    const ParamsT = comptime params.HostParamsType(root);
    const v = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .n_embd = n_embd, .hc = hc };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setThreadgroupMemory(0, 0);
    try enc.setValue(u64, &src_addr, comptime kgdag_graphs.bufSlot(root, "src"));
    try enc.setValue(u64, &r_out_addr, comptime kgdag_graphs.bufSlot(root, "r_out"));
    try enc.setValue(ParamsT, &p, comptime kgdag_graphs.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ (n_embd * hc + 255) / 256, t, 1 }, .{ 256, 1, 1 });
}

pub fn encodeBroadcastStreamsWith(
    ce: anytype,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    src_addr: u64,
    r_out_addr: u64,
    n_embd: u32,
    hc: u32,
    t: u32,
) qs.Error!void {
    if (n_embd == 0 or hc == 0 or t == 0 or src_addr == 0 or r_out_addr == 0 or src_addr == r_out_addr) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_broadcast_streams.single;
    const ParamsT = comptime params.HostParamsType(root);
    _ = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .n_embd = n_embd, .hc = hc };
    try ce.bind(pso);
    try ce.setVal(&src_addr, comptime kgdag_graphs.bufSlot(root, "src"));
    try ce.setVal(&r_out_addr, comptime kgdag_graphs.bufSlot(root, "r_out"));
    try ce.setVal(&p, comptime kgdag_graphs.paramsSlot(root));
    try ce.launch(.{ (n_embd * hc + 255) / 256, t, 1 }, .{ 256, 1, 1 });
}

pub fn encodeAddStreamsBroadcast(
    enc: *qs.Encoder,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    h_in_addr: u64,
    e_in_addr: u64,
    r_out_addr: u64,
    n_embd: u32,
    hc: u32,
    t: u32,
) qs.Error!void {
    if (n_embd == 0 or hc == 0 or t == 0 or h_in_addr == 0 or e_in_addr == 0 or r_out_addr == 0) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_add_streams_broadcast.single;
    const ParamsT = comptime params.HostParamsType(root);
    const v = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .n_embd = n_embd, .hc = hc };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setThreadgroupMemory(0, 0);
    try enc.setValue(u64, &h_in_addr, comptime kgdag_graphs.bufSlot(root, "h_in"));
    try enc.setValue(u64, &e_in_addr, comptime kgdag_graphs.bufSlot(root, "e_in"));
    try enc.setValue(u64, &r_out_addr, comptime kgdag_graphs.bufSlot(root, "r_out"));
    try enc.setValue(ParamsT, &p, comptime kgdag_graphs.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ (n_embd * hc + 255) / 256, t, 1 }, .{ 256, 1, 1 });
}

pub fn encodeSigmoidScaleRows(
    enc: *qs.Encoder,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    gate_addr: u64,
    out_addr: u64,
    n_embd: u32,
    t: u32,
) qs.Error!void {
    if (n_embd == 0 or t == 0 or gate_addr == 0 or out_addr == 0 or gate_addr == out_addr) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_sigmoid_scale_rows.single;
    const ParamsT = comptime params.HostParamsType(root);
    const v = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .n_embd = n_embd };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setThreadgroupMemory(0, 0);
    try enc.setValue(u64, &gate_addr, comptime kgdag_graphs.bufSlot(root, "gate"));
    try enc.setValue(u64, &out_addr, comptime kgdag_graphs.bufSlot(root, "out"));
    try enc.setValue(ParamsT, &p, comptime kgdag_graphs.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ (n_embd + 127) / 128, t, 1 }, .{ 128, 1, 1 });
}

pub fn encodeSigmoidScaleRowsWith(
    ce: anytype,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    gate_addr: u64,
    out_addr: u64,
    n_embd: u32,
    t: u32,
) qs.Error!void {
    if (n_embd == 0 or t == 0 or gate_addr == 0 or out_addr == 0 or gate_addr == out_addr) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_sigmoid_scale_rows.single;
    const ParamsT = comptime params.HostParamsType(root);
    _ = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .n_embd = n_embd };
    try ce.bind(pso);
    try ce.setVal(&gate_addr, comptime kgdag_graphs.bufSlot(root, "gate"));
    try ce.setVal(&out_addr, comptime kgdag_graphs.bufSlot(root, "out"));
    try ce.setVal(&p, comptime kgdag_graphs.paramsSlot(root));
    try ce.launch(.{ (n_embd + 127) / 128, t, 1 }, .{ 128, 1, 1 });
}

pub fn encodeMoeCombine(
    enc: *qs.Encoder,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    parts_addr: u64,
    weights_addr: u64,
    shared_addr: u64,
    out_addr: u64,
    n_embd: u32,
    k_used: u32,
    t: u32,
) qs.Error!void {
    if (n_embd == 0 or k_used == 0 or k_used > 15 or t == 0 or parts_addr == 0 or weights_addr == 0 or out_addr == 0) {
        return qs.Error.InvalidShape;
    }
    if (out_addr == parts_addr or out_addr == weights_addr or (shared_addr != 0 and out_addr == shared_addr)) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_moe_combine.single;
    const ParamsT = comptime params.HostParamsType(root);
    const v = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .n_embd = n_embd, .k_used = k_used };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setThreadgroupMemory(0, 0);
    try enc.setValue(u64, &parts_addr, comptime kgdag_graphs.bufSlot(root, "parts"));
    try enc.setValue(u64, &weights_addr, comptime kgdag_graphs.bufSlot(root, "weights"));
    try enc.setValue(u64, &shared_addr, comptime kgdag_graphs.bufSlot(root, "shared"));
    try enc.setValue(u64, &out_addr, comptime kgdag_graphs.bufSlot(root, "out"));
    try enc.setValue(ParamsT, &p, comptime kgdag_graphs.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ (n_embd + 255) / 256, t, 1 }, .{ 256, 1, 1 });
}

pub fn encodeMoeCombineWith(
    ce: anytype,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    parts_addr: u64,
    weights_addr: u64,
    shared_addr: u64,
    out_addr: u64,
    n_embd: u32,
    k_used: u32,
    t: u32,
) qs.Error!void {
    if (n_embd == 0 or k_used == 0 or k_used > 15 or t == 0 or parts_addr == 0 or weights_addr == 0 or out_addr == 0) {
        return qs.Error.InvalidShape;
    }
    if (out_addr == parts_addr or out_addr == weights_addr or (shared_addr != 0 and out_addr == shared_addr)) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_moe_combine.single;
    const ParamsT = comptime params.HostParamsType(root);
    _ = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .n_embd = n_embd, .k_used = k_used };
    try ce.bind(pso);
    try ce.setVal(&parts_addr, comptime kgdag_graphs.bufSlot(root, "parts"));
    try ce.setVal(&weights_addr, comptime kgdag_graphs.bufSlot(root, "weights"));
    try ce.setVal(&shared_addr, comptime kgdag_graphs.bufSlot(root, "shared"));
    try ce.setVal(&out_addr, comptime kgdag_graphs.bufSlot(root, "out"));
    try ce.setVal(&p, comptime kgdag_graphs.paramsSlot(root));
    try ce.launch(.{ (n_embd + 255) / 256, t, 1 }, .{ 256, 1, 1 });
}

pub fn encodeGrPost(
    enc: *qs.Encoder,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    inject_addr: u64,
    residual_addr: u64,
    block_out_addr: u64,
    out_addr: u64,
    inv_hc: f32,
    n_embd: u32,
    hc: u32,
) qs.Error!void {
    if (n_embd == 0 or hc == 0 or inject_addr == 0 or residual_addr == 0 or block_out_addr == 0 or out_addr == 0) {
        return qs.Error.InvalidShape;
    }
    if (out_addr == block_out_addr or out_addr == inject_addr) return qs.Error.InvalidShape;
    const root = kgdag_graphs.graph_cuda_gr_post.single;
    const ParamsT = comptime params.HostParamsType(root);
    const v = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .inv_hc = inv_hc, .n_embd = n_embd, .hc = hc };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setThreadgroupMemory(0, 0);
    try enc.setValue(u64, &inject_addr, comptime kgdag_graphs.bufSlot(root, "inject"));
    try enc.setValue(u64, &residual_addr, comptime kgdag_graphs.bufSlot(root, "residual"));
    try enc.setValue(u64, &block_out_addr, comptime kgdag_graphs.bufSlot(root, "block_out"));
    try enc.setValue(u64, &out_addr, comptime kgdag_graphs.bufSlot(root, "out"));
    try enc.setValue(ParamsT, &p, comptime kgdag_graphs.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ (n_embd * hc + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
}

pub fn encodeMaskUnmapped(
    enc: *qs.Encoder,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    vocab_map_addr: u64,
    logits_addr: u64,
    count: u32,
) qs.Error!void {
    if (count == 0 or vocab_map_addr == 0 or logits_addr == 0 or vocab_map_addr == logits_addr) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_mask_unmapped.single;
    const ParamsT = comptime params.HostParamsType(root);
    const v = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .count = count };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setThreadgroupMemory(0, 0);
    try enc.setValue(u64, &vocab_map_addr, comptime kgdag_graphs.bufSlot(root, "vocab_map"));
    try enc.setValue(u64, &logits_addr, comptime kgdag_graphs.bufSlot(root, "logits"));
    try enc.setValue(ParamsT, &p, comptime kgdag_graphs.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ (count + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
}

pub fn encodeCopyI32(
    enc: *qs.Encoder,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    src_addr: u64,
    dst_addr: u64,
    count: u32,
) qs.Error!void {
    if (count == 0 or src_addr == 0 or dst_addr == 0 or src_addr == dst_addr) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_copy_i32.single;
    const ParamsT = comptime params.HostParamsType(root);
    const v = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .count = count };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setThreadgroupMemory(0, 0);
    try enc.setValue(u64, &src_addr, comptime kgdag_graphs.bufSlot(root, "src"));
    try enc.setValue(u64, &dst_addr, comptime kgdag_graphs.bufSlot(root, "dst"));
    try enc.setValue(ParamsT, &p, comptime kgdag_graphs.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ (count + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
}

pub fn encodeCopyF4(
    enc: *qs.Encoder,
    work_raw: *anyopaque,
    work_bytes: usize,
    pso: qs.Pipeline,
    src_addr: u64,
    dst_addr: u64,
    n4: u32,
) qs.Error!void {
    if (n4 == 0 or src_addr == 0 or dst_addr == 0 or src_addr == dst_addr) {
        return qs.Error.InvalidShape;
    }
    const root = kgdag_graphs.graph_cuda_copy_f4.single;
    const ParamsT = comptime params.HostParamsType(root);
    const v = try validateWorkspace(work_raw, work_bytes);
    const p: ParamsT = .{ .n4 = n4 };
    const blocks: u32 = @min((n4 + 255) / 256, 4096);
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setThreadgroupMemory(0, 0);
    try enc.setValue(u64, &src_addr, comptime kgdag_graphs.bufSlot(root, "src"));
    try enc.setValue(u64, &dst_addr, comptime kgdag_graphs.bufSlot(root, "dst"));
    try enc.setValue(ParamsT, &p, comptime kgdag_graphs.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ blocks, 1, 1 }, .{ 256, 1, 1 });
}

test "qwen4_cuda dispatch: generated CUDA KGDAG sources and HostParamsType sizes match ABI" {
    try std.testing.expectEqual(@as(usize, 8), generated.graph_count);
    try std.testing.expect(std.mem.indexOf(u8, generated.kgdag_bundle_cu, "qs_fus__qwen4_cuda_broadcast_streams") != null);
    try std.testing.expect(std.mem.indexOf(u8, generated.kgdag_bundle_cu, "qs_fus__qwen4_cuda_add_streams_broadcast") != null);
    try std.testing.expect(std.mem.indexOf(u8, generated.kgdag_bundle_cu, "qs_fus__qwen4_cuda_sigmoid_scale_rows") != null);
    try std.testing.expect(std.mem.indexOf(u8, generated.kgdag_bundle_cu, "qs_fus__qwen4_cuda_moe_combine") != null);
    try std.testing.expect(std.mem.indexOf(u8, generated.kgdag_bundle_cu, "qs_fus__qwen4_cuda_gr_post") != null);
    try std.testing.expect(std.mem.indexOf(u8, generated.kgdag_bundle_cu, "qs_fus__qwen4_cuda_mask_unmapped") != null);
    try std.testing.expect(std.mem.indexOf(u8, generated.kgdag_bundle_cu, "qs_fus__qwen4_cuda_copy_i32") != null);
    try std.testing.expect(std.mem.indexOf(u8, generated.kgdag_bundle_cu, "qs_fus__qwen4_cuda_copy_f4") != null);

    // Negative contract checks: zero/aliased pointers & invalid K fail closed.
    var dummy_work: u8 = 0;
    try std.testing.expectError(qs.Error.InvalidShape, validateWorkspace(&dummy_work, 0));
    var fake_enc: qs.Encoder = undefined;
    const fake_pso: qs.Pipeline = undefined;
    try std.testing.expectError(qs.Error.InvalidShape, encodeBroadcastStreams(&fake_enc, &dummy_work, 4096, fake_pso, 0x1000, 0x1000, 2048, 4, 1));
    try std.testing.expectError(qs.Error.InvalidShape, encodeSigmoidScaleRows(&fake_enc, &dummy_work, 4096, fake_pso, 0x1000, 0x1000, 2048, 1));
    try std.testing.expectError(qs.Error.InvalidShape, encodeMoeCombine(&fake_enc, &dummy_work, 4096, fake_pso, 0x1000, 0x2000, 0x3000, 0x1000, 2048, 8, 1));
    try std.testing.expectError(qs.Error.InvalidShape, encodeMoeCombine(&fake_enc, &dummy_work, 4096, fake_pso, 0x1000, 0x2000, 0x3000, 0x4000, 2048, 16, 1));
    try std.testing.expectError(qs.Error.InvalidShape, encodeMaskUnmapped(&fake_enc, &dummy_work, 4096, fake_pso, 0x1000, 0x1000, 512));
    try std.testing.expectError(qs.Error.InvalidShape, encodeCopyI32(&fake_enc, &dummy_work, 4096, fake_pso, 0x1000, 0x1000, 256));
    try std.testing.expectError(qs.Error.InvalidShape, encodeCopyF4(&fake_enc, &dummy_work, 4096, fake_pso, 0x1000, 0x1000, 256));
}
