// SPDX-License-Identifier: Apache-2.0
//! Route-agnostic Qwen4 KV cache, GDN recurrent-state, and QSA pooled-K geometry & byte accounting.
//!
//! Used by both `routes/hint8` (INT8 NAX) and `routes/oq4e` (BF16 affine) to compute exact
//! per-slot GPU residency budgets and validate `Open.memory_budget` fail-closed before allocation.

const std = @import("std");
const config = @import("config.zig");

pub const SlotBudget = struct {
    full_attn_layers: u32,
    gdn_layers: u32,
    kv_cache_bytes: u64,
    gdn_state_bytes: u64,
    qsa_pool_bytes: u64,

    pub fn totalBytes(self: SlotBudget) u64 {
        return self.kv_cache_bytes +| self.gdn_state_bytes +| self.qsa_pool_bytes;
    }
};

/// Computes exact per-slot GPU state bytes for a Qwen4 configuration at `context_window`.
/// - Full attention layers store K & V `[hkv, context_window, head_dim]` in BF16 (2 B/elem)
///   plus compressed QSA pooled K `[context_window / compress_ratio, indexer_head_dim]` in BF16.
/// - GDN layers store recurrent state `[hv, dk, dv]` in F32 (4 B/elem) or BF16 (2 B/elem)
///   plus conv1d ring buffer `[conv_k - 1, qkv_dim]`.
pub fn estimateSlotBudget(cfg: config.Config, context_window: u32) SlotBudget {
    var full_layers: u32 = 0;
    var gdn_layers: u32 = 0;
    for (0..cfg.num_hidden_layers) |li| {
        if (cfg.isFullAttnLayer(@intCast(li))) {
            full_layers += 1;
        } else {
            gdn_layers += 1;
        }
    }

    const ctx: u64 = context_window;
    const hkv: u64 = cfg.num_key_value_heads;
    const hd: u64 = cfg.head_dim;
    // K + V in BF16 (2 bytes each)
    const kv_per_layer: u64 = 2 * hkv * ctx * hd * 2;
    const kv_total: u64 = @as(u64, full_layers) * kv_per_layer;

    // QSA pooled K: [ctx / compress_ratio, indexer_head_dim] in BF16 (2 bytes)
    const comp: u64 = @max(cfg.qsa.compress_ratio, 1);
    const qsa_blocks: u64 = (ctx + comp - 1) / comp;
    const qsa_per_layer: u64 = qsa_blocks * @as(u64, cfg.qsa.head_dim) * 2;
    const qsa_total: u64 = @as(u64, full_layers) * qsa_per_layer;

    // GDN recurrent state: hv = num_attention_heads * 2 (Qwen4 default 32), dk = dv = 128.
    const hv: u64 = @as(u64, cfg.num_attention_heads) * 2;
    const gdn_elem_bytes: u64 = if (cfg.gdn_state_f32) 4 else 2;
    const gdn_per_layer: u64 = hv * 128 * 128 * gdn_elem_bytes;
    const gdn_total: u64 = @as(u64, gdn_layers) * gdn_per_layer;

    return .{
        .full_attn_layers = full_layers,
        .gdn_layers = gdn_layers,
        .kv_cache_bytes = kv_total,
        .gdn_state_bytes = gdn_total,
        .qsa_pool_bytes = qsa_total,
    };
}

test "kv_cache: exact 40-layer Qwen4 hybrid split (10 full attn + 30 GDN) and memory scaling" {
    const testing = std.testing;
    const cfg: config.Config = .{
        .vocab_size = 248320,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .gdn_state_f32 = true,
    };
    const b16 = estimateSlotBudget(cfg, 16384);
    const b32 = estimateSlotBudget(cfg, 32768);
    try testing.expectEqual(@as(u32, 10), b16.full_attn_layers);
    try testing.expectEqual(@as(u32, 30), b16.gdn_layers);
    try testing.expectEqual(b16.kv_cache_bytes * 2, b32.kv_cache_bytes);
    try testing.expectEqual(b16.gdn_state_bytes, b32.gdn_state_bytes);
    try testing.expect(b32.totalBytes() > b16.totalBytes());
}
