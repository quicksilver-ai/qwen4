// SPDX-License-Identifier: Apache-2.0
//! 100% Composable DAG Anti-Stub-Hook Audit for `quicksilver-ai/qwen4` (`groups/qwen4_model/`).
//!
//! Enforces the same non-negotiable invariant as `davidtai/turbonax`:
//! Every `struct *Core` in `groups/qwen4_model/kernels/*.qkh.hpp` MUST genuinely invoke
//! `Binding::` hooks (zero dummy stub hooks, zero MLX includes). Includes a red-first
//! mutant proving a stub core without `Binding::` fails closed.

const std = @import("std");
const testing = std.testing;

const MODEL_KERNEL_UNITS = [_][]const u8{
    "groups/qwen4_model/kernels/ple_gather.qkh.hpp",
    "groups/qwen4_model/kernels/ple_gate_sig.qkh.hpp",
    "groups/qwen4_model/kernels/ple_tree_conv_add.qkh.hpp",
    "groups/qwen4_model/kernels/dflash2_dyn_conv.qkh.hpp",
    "groups/qwen4_model/kernels/dflash2_target_tap.qkh.hpp",
    "groups/qwen4_model/kernels/moe_route_sort.qkh.hpp",
    "groups/qwen4_model/kernels/moe_router_topk_mlx.qkh.hpp",
    "groups/qwen4_model/kernels/gdn_prep.qkh.hpp",
    "groups/qwen4_model/kernels/qkvi_split.qkh.hpp",
    "groups/qwen4_model/kernels/quant_bf16_to_q4_g64.qkh.hpp",
    "groups/qwen4_model/kernels/q4_g64_moe_decode.qkh.hpp",
    "groups/qwen4_model/kernels/argmax_finite_f32.qkh.hpp",
    "groups/qwen4_model/kernels/spec_commit_gather.qkh.hpp",
};

fn auditCoresInSource(src: []const u8) !usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, "struct ")) |s_idx| {
        const name_start = s_idx + "struct ".len;
        var name_end = name_start;
        while (name_end < src.len and (std.ascii.isAlphanumeric(src[name_end]) or src[name_end] == '_')) {
            name_end += 1;
        }
        const name = src[name_start..name_end];
        pos = name_end;
        if (!std.mem.endsWith(u8, name, "Core")) continue;

        var brace_idx = name_end;
        while (brace_idx < src.len and std.ascii.isWhitespace(src[brace_idx])) brace_idx += 1;
        if (brace_idx >= src.len or src[brace_idx] != '{') continue;

        var depth: usize = 0;
        var cur = brace_idx;
        while (cur < src.len) : (cur += 1) {
            if (src[cur] == '{') {
                depth += 1;
            } else if (src[cur] == '}') {
                depth -= 1;
                if (depth == 0) break;
            }
        }
        if (depth != 0) return error.UnbalancedBraces;
        const body = src[brace_idx .. cur + 1];
        pos = cur + 1;

        if (std.mem.indexOf(u8, body, "Binding::") == null) {
            return error.StubHookCoreDetected;
        }
        count += 1;
    }
    return count;
}

test "qwen4_model: 100% of model kernel cores invoke real Binding:: hooks and have zero MLX references" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var total_cores: usize = 0;
    for (MODEL_KERNEL_UNITS) |rel| {
        const bytes = try cwd.readFileAlloc(io, rel, testing.allocator, .limited(2 * 1024 * 1024));
        defer testing.allocator.free(bytes);
        try testing.expect(std.mem.indexOf(u8, bytes, "mlx/") == null);
        try testing.expect(std.mem.indexOf(u8, bytes, "mlx_array") == null);
        const n = try auditCoresInSource(bytes);
        try testing.expect(n > 0);
        total_cores += n;
    }
    try testing.expectEqual(@as(usize, 19), total_cores); // PleGatherCore, PleGateSigCore, PleTreeConvAddCore, Dflash2DynConvCore, Dflash2DynConvRmsNormCore, Dflash2TargetTapCore, MoeRouteSortCore, GdnConvQkNormCore, GdnDecayBetaCore, GdnStockLinearCore, QkviSplitCore, QuantBf16ToQ4G64Core, Q4G64MoeDecodeS1SwigluCore, Q4G64MoeDecodeS2SumSharedCore, ArgmaxFiniteF32Stage1Core, ArgmaxFiniteF32Stage2Core, RowGather2dCore, KvPathGatherAppendCore, MoeRouterTopkMlxCore
}

test "qwen4_model: red-first mutant catches stub core omitting Binding::" {
    const stub =
        \\namespace qs_cores {
        \\struct FakeModelStubCore {
        \\    template <typename Binding, typename Bindings, typename Params>
        \\    static void run(Bindings b, Params p) { (void)b; (void)p; }
        \\};
        \\}
    ;
    try testing.expectError(error.StubHookCoreDetected, auditCoresInSource(stub));
}
