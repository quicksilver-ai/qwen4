// SPDX-License-Identifier: Apache-2.0
//! Route-agnostic speculative decoding tree & partial-accept rewind contract for
//! `quicksilver-ai/qwen4`.
//!
//! Unifies DFlash2 branching verify trees (`buildBestFirstTreeEv`) and in-checkpoint
//! Lightning MTP / ParallelDraft chains under ONE tree representation (a linear chain
//! of length `K` is the branching-factor-1 linked-list special case `parent[i] = i - 1`).
//! Plugs directly into `quickdraft` (#1100) and mirrors `plugins/plugins/qwen4_hint8/src/mtp.zig`.

const std = @import("std");

pub const MAX_TREE_NODES: usize = 64;
pub const ROOT_PARENT: i16 = -1;

pub const TreeError = error{
    EmptyTree,
    TreeTooLarge,
    InvalidRoot,
    InvalidParentIndex,
    InvalidDepth,
    InvalidAcceptedPath,
};

pub const SpecTree = struct {
    len: u16,
    max_depth: u16 = 0,
    tokens: [MAX_TREE_NODES]u32,
    parents: [MAX_TREE_NODES]i16,
    depths: [MAX_TREE_NODES]u16,
    /// Per-node ancestor bitmask (`bit j == 1` iff node `j` lies on root..node inclusive).
    /// Matches `plugins/plugins/qwen4_hint8/src/mtp.zig` `TreeSpec.anc_masks` and
    /// `turbonax_qsa.verify_tree_sdpa` `ancb` (`len <= 32`).
    anc_masks: [MAX_TREE_NODES]u32 = @splat(0),

    /// Builds a linear chain (ParallelDraft / MTP linked-list special case of a tree):
    /// `root_token` at node 0 (`parent = -1, depth = 0`), followed by `draft_tokens[i]`
    /// at node `i + 1` (`parent = i, depth = i + 1`).
    pub fn fromLinearChain(root_token: u32, draft_tokens: []const u32) TreeError!SpecTree {
        const total = 1 + draft_tokens.len;
        if (total > MAX_TREE_NODES) return error.TreeTooLarge;
        var t: SpecTree = .{
            .len = @intCast(total),
            .max_depth = @intCast(draft_tokens.len),
            .tokens = @splat(0),
            .parents = @splat(ROOT_PARENT),
            .depths = @splat(0),
            .anc_masks = @splat(0),
        };
        t.tokens[0] = root_token;
        t.parents[0] = ROOT_PARENT;
        t.depths[0] = 0;
        t.anc_masks[0] = 1;
        for (draft_tokens, 0..) |tok, i| {
            const idx = i + 1;
            t.tokens[idx] = tok;
            t.parents[idx] = @intCast(i);
            t.depths[idx] = @intCast(idx);
            if (idx < 32) {
                t.anc_masks[idx] = t.anc_masks[i] | (@as(u32, 1) << @intCast(idx));
            }
        }
        return t;
    }

    /// Builds a general branching tree (DFlash2 or branching MTP) and validates topological
    /// ordering (`parent[0] == -1`, `0 <= parent[i] < i`, `depth[i] == depth[parent[i]] + 1`).
    pub fn fromNodes(tokens: []const u32, parents: []const i16) TreeError!SpecTree {
        if (tokens.len == 0 or tokens.len != parents.len) return error.EmptyTree;
        if (tokens.len > MAX_TREE_NODES) return error.TreeTooLarge;
        if (parents[0] != ROOT_PARENT) return error.InvalidRoot;

        var t: SpecTree = .{
            .len = @intCast(tokens.len),
            .max_depth = 0,
            .tokens = @splat(0),
            .parents = @splat(ROOT_PARENT),
            .depths = @splat(0),
            .anc_masks = @splat(0),
        };
        t.tokens[0] = tokens[0];
        t.parents[0] = ROOT_PARENT;
        t.depths[0] = 0;
        t.anc_masks[0] = 1;

        var md: u16 = 0;
        for (1..tokens.len) |i| {
            const p = parents[i];
            if (p < 0 or @as(usize, @intCast(p)) >= i) return error.InvalidParentIndex;
            const pu: usize = @intCast(p);
            t.tokens[i] = tokens[i];
            t.parents[i] = p;
            t.depths[i] = t.depths[pu] + 1;
            if (t.depths[i] > md) md = t.depths[i];
            if (i < 32) {
                t.anc_masks[i] = t.anc_masks[pu] | (@as(u32, 1) << @intCast(i));
            }
        }
        t.max_depth = md;
        return t;
    }

    /// Returns true iff the tree is a single linear chain `parents[0] == -1`, `parents[i] == i - 1`.
    pub fn isLinearChain(self: *const SpecTree) bool {
        if (self.len == 0 or self.parents[0] != ROOT_PARENT) return false;
        for (1..self.len) |i| {
            if (self.parents[i] != @as(i16, @intCast(i - 1))) return false;
        }
        return true;
    }

    /// Walks `hops` ancestor steps upward from `node`, returning `null` if walking past root.
    pub fn ancestorAt(self: *const SpecTree, node: u16, hops: u16) ?u16 {
        if (node >= self.len) return null;
        var cur: i16 = @intCast(node);
        var rem: u16 = hops;
        while (rem > 0) : (rem -= 1) {
            if (cur < 0) return null;
            cur = self.parents[@intCast(cur)];
        }
        if (cur < 0) return null;
        return @intCast(cur);
    }

    /// Returns true iff `ancestor` lies on the path from root (0) to `node` (inclusive).
    /// Defines the exact causal tree attention mask `mask[node, ancestor]`.
    pub fn isAncestor(self: *const SpecTree, node: u16, ancestor: u16) bool {
        if (node >= self.len or ancestor >= self.len) return false;
        if (self.len <= 32) {
            return ((self.anc_masks[node] >> @intCast(ancestor)) & 1) != 0;
        }
        var cur: i16 = @intCast(node);
        while (cur >= 0) {
            if (@as(u16, @intCast(cur)) == ancestor) return true;
            cur = self.parents[@intCast(cur)];
        }
        return false;
    }

    /// Fills the `[6 * TL]` i32 packed table required by `turbonax_gdn.encodeVerify1DispTree`:
    ///   - `[0 .. TL)`:      parent index (`-1` for root `0`, else `0..t-1`)
    ///   - `[TL .. 5*TL)`:   4 conv1d tap rows for each node `t` (`0..2` = `conv_state`, `3..3+TL-1` = `3 + ancestor`)
    ///   - `[5*TL .. 6*TL)`: keep flag (`1` if any later node `u > t` has `parents[u] == t` with `u != t + 1`, else `0`)
    /// Matches `gdn_verify_1disp_core.qkh.hpp:238-242` and `:456-489` bit-for-bit.
    pub fn fillGdnTreeTable(self: *const SpecTree, out: []i32) void {
        const tl: usize = self.len;
        std.debug.assert(out.len >= 6 * tl);
        for (0..tl) |t| {
            out[t] = @intCast(self.parents[t]);
        }
        for (0..tl) |t| {
            const dt: u16 = self.depths[t];
            for (0..4) |k| {
                const dist: u16 = @intCast(3 - k);
                const tap_row: i32 = if (dt >= dist)
                    3 + @as(i32, @intCast(self.ancestorAt(@intCast(t), dist).?))
                else
                    3 - @as(i32, @intCast(dist - dt));
                out[tl + t * 4 + k] = tap_row;
            }
        }
        for (0..tl) |t| {
            var keep: i32 = 0;
            for (t + 1..tl) |u| {
                if (self.parents[u] == @as(i16, @intCast(t)) and u != t + 1) {
                    keep = 1;
                    break;
                }
            }
            out[5 * tl + t] = keep;
        }
    }

    /// Fills `[W * k_size]` i32 row indices into `conv_cat = [prev_state (state_len), gvn (W)]`
    /// for branching-tree PLE dilated conv (matches `plugins/plugins/qwen4_hint8/src/mtp.zig:5319-5335`).
    pub fn fillPleConvTaps(self: *const SpecTree, out: []i32, state_len: u32, k_size: u32, dilation: u32) void {
        const wu: usize = self.len;
        const ku: usize = k_size;
        std.debug.assert(out.len >= wu * ku);
        const st_i: i32 = @intCast(state_len);
        const dil_i: i32 = @intCast(dilation);
        for (0..wu) |r| {
            const dr: i32 = @intCast(self.depths[r]);
            for (0..ku) |tap| {
                const dist: i32 = @as(i32, @intCast(ku - 1 - tap)) * dil_i;
                if (dr >= dist) {
                    const anc = self.ancestorAt(@intCast(r), @intCast(dist)).?;
                    out[r * ku + tap] = st_i + @as(i32, @intCast(anc));
                } else {
                    out[r * ku + tap] = st_i - (dist - dr);
                }
            }
        }
    }

    /// Fills `gids [n_extra * W * ratio]` and `vflags [n_extra * W]` for `turbonax_qsa.encodeScoreDecodeExtra`
    /// under an arbitrary branching tree (matches `plugins/plugins/qwen4_hint8/src/mtp.zig:2950-2982`).
    pub fn fillQsaScoreExtraTables(
        self: *const SpecTree,
        gids_dst: []i32,
        vflags_dst: []i32,
        n_htail: u32,
        n_extra: u32,
        ratio: u32,
    ) void {
        const wu: usize = self.len;
        const n_ex_u: usize = n_extra;
        const ratio_u: usize = ratio;
        std.debug.assert(vflags_dst.len >= n_ex_u * wu);
        std.debug.assert(gids_dst.len >= n_ex_u * wu * ratio_u);

        var path_buf: [MAX_TREE_NODES]u16 = @splat(0);
        for (0..n_ex_u) |bi| {
            const start_pos: u32 = @intCast(bi * ratio_u);
            const end_pos: u32 = @intCast((bi + 1) * ratio_u);
            for (0..wu) |r| {
                const vis_idx = bi * wu + r;
                const vis_len: u32 = n_htail + @as(u32, self.depths[r]) + 1;
                const dst = gids_dst[vis_idx * ratio_u .. (vis_idx + 1) * ratio_u];
                if (end_pos <= vis_len) {
                    vflags_dst[vis_idx] = 1;
                    const plen = self.acceptedPath(@intCast(r), &path_buf) catch unreachable;
                    for (0..ratio_u) |j| {
                        const pos: u32 = start_pos + @as(u32, @intCast(j));
                        if (pos < n_htail) {
                            dst[j] = @intCast(pos);
                        } else {
                            const local_j: usize = @intCast(pos - n_htail);
                            std.debug.assert(local_j < plen);
                            dst[j] = @intCast(n_htail + @as(u32, path_buf[local_j]));
                        }
                    }
                } else {
                    vflags_dst[vis_idx] = 0;
                    @memset(dst, 0);
                }
            }
        }
    }

    /// Fills `[W, kv_pos + W]` BF16 additive mask (`0.0` visible, `-inf` `0xFF80` masked)
    /// for dense branching-tree SDPA (matches `plugins/plugins/qwen4_hint8/src/mtp.zig:2140-2172`).
    pub fn fillDenseSdpaTreeMaskBf16(self: *const SpecTree, out_u16: []u16, kv_pos: u32) void {
        const wu: usize = self.len;
        const p0: usize = kv_pos;
        const kv_tot: usize = p0 + wu;
        std.debug.assert(out_u16.len >= wu * kv_tot);
        const neg_inf_bf16: u16 = 0xFF80;
        for (0..wu) |r| {
            const row = out_u16[r * kv_tot .. (r + 1) * kv_tot];
            @memset(row[0..p0], 0);
            for (0..wu) |c| {
                row[p0 + c] = if (self.isAncestor(@intCast(r), @intCast(c))) 0 else neg_inf_bf16;
            }
        }
    }

    /// Reconstructs the accepted path from root (0) to `leaf_node` into `out_nodes`
    /// in root-to-leaf order and returns the accepted path length (including root).
    pub fn acceptedPath(self: *const SpecTree, leaf_node: u16, out_nodes: []u16) TreeError!usize {
        if (leaf_node >= self.len) return error.InvalidAcceptedPath;
        const path_len: usize = @as(usize, self.depths[leaf_node]) + 1;
        if (out_nodes.len < path_len) return error.InvalidAcceptedPath;
        var cur: i16 = @intCast(leaf_node);
        var pos: usize = path_len;
        while (pos > 0) {
            pos -= 1;
            if (cur < 0) return error.InvalidAcceptedPath;
            out_nodes[pos] = @intCast(cur);
            cur = self.parents[@intCast(cur)];
        }
        return path_len;
    }

    /// Computes greedy exact-match acceptance along the tree from `target_argmax[0..len]`
    /// (where `target_argmax[i]` is the target model's greedy next token at node `i`):
    /// starts at root (0), follows the child matching `target_argmax[cur]` (lowest index on tie),
    /// and returns `(accepted_leaf_node, bonus_token, accepted_draft_count)`.
    pub fn verifyGreedy(
        self: *const SpecTree,
        target_argmax: []const u32,
    ) TreeError!struct { leaf_node: u16, bonus_token: u32, accepted_drafts: u16 } {
        if (target_argmax.len < self.len) return error.InvalidAcceptedPath;
        var cur: u16 = 0;
        var accepted: u16 = 0;
        while (true) {
            const want = target_argmax[cur];
            var next_child: ?u16 = null;
            for (@as(usize, cur) + 1..self.len) |cand| {
                if (self.parents[cand] == @as(i16, @intCast(cur)) and self.tokens[cand] == want) {
                    next_child = @intCast(cand);
                    break;
                }
            }
            if (next_child) |child| {
                cur = child;
                accepted += 1;
            } else {
                return .{
                    .leaf_node = cur,
                    .bonus_token = want,
                    .accepted_drafts = accepted,
                };
            }
        }
    }
};

test "spec_tree: branching tree anc_masks, GDN tree_table, PLE taps, QSA extra tables, and dense SDPA mask" {
    const testing = std.testing;
    // Exact reference branching tree from `plugins/plugins/qwen4_hint8/src/gpu_tests.zig:5205`
    const toks = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    const pars = [_]i16{ -1, 0, 0, 1, 1, 2, 3, 5 };
    const t = try SpecTree.fromNodes(&toks, &pars);
    try testing.expect(!t.isLinearChain());
    try testing.expectEqual(@as(u16, 3), t.max_depth);
    // Node 7 path is [0, 2, 5, 7] -> bits 0, 2, 5, 7 = 0b10100101 = 0xA5
    try testing.expectEqual(@as(u32, 0xA5), t.anc_masks[7]);
    // Node 6 path is [0, 1, 3, 6] -> bits 0, 1, 3, 6 = 0b01001011 = 0x4B
    try testing.expectEqual(@as(u32, 0x4B), t.anc_masks[6]);

    // GDN [6*8] table: node 7 conv taps = [3+0, 3+2, 3+5, 3+7] = [3, 5, 8, 10];
    // keep flags: node 0 has child 2 (u!=1), node 1 has child 3 (u!=2), node 2 has child 5 (u!=3),
    // node 3 has child 6 (u!=4), node 5 has child 7 (u!=6).
    var gdn_tbl: [6 * 8]i32 = @splat(0);
    t.fillGdnTreeTable(&gdn_tbl);
    try testing.expectEqualSlices(i32, &.{ 3, 5, 8, 10 }, gdn_tbl[8 + 7 * 4 .. 8 + 8 * 4]);
    try testing.expectEqualSlices(i32, &.{ 1, 2, 3, 5 }, gdn_tbl[8 + 2 * 4 .. 8 + 3 * 4]);
    try testing.expectEqualSlices(i32, &.{ 1, 1, 1, 1, 0, 1, 0, 0 }, gdn_tbl[40..48]);

    // PLE taps (`state_len=25, k_size=6, dilation=5`): for node 7 (depth 3 < 5), taps 0..4 read state, tap 5 reads 25+7=32.
    var ple_taps: [8 * 6]i32 = @splat(0);
    t.fillPleConvTaps(&ple_taps, 25, 6, 5);
    try testing.expectEqualSlices(i32, &.{ 3, 8, 13, 18, 23, 32 }, ple_taps[7 * 6 .. 8 * 6]);

    // QSA extra tables (`n_htail=2, n_extra=1, ratio=4`): nodes with depth+1+2 >= 4 -> depth >= 1 (nodes 1..7)
    var gids: [1 * 8 * 4]i32 = @splat(0);
    var vflags: [1 * 8]i32 = @splat(0);
    t.fillQsaScoreExtraTables(&gids, &vflags, 2, 1, 4);
    try testing.expectEqual(@as(i32, 0), vflags[0]);
    try testing.expectEqual(@as(i32, 1), vflags[7]);
    // Node 7 block 0 uses [tail0, tail1, node0, node2] -> [0, 1, 2+0, 2+2] = [0, 1, 2, 4]
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 4 }, gids[7 * 4 .. 8 * 4]);

    // Dense SDPA mask (`kv_pos=2`, `kv_tot=10`): row 7 visible at [0,1] (hist) and [2+0, 2+2, 2+5, 2+7] = [2,4,7,9]
    var mask: [8 * 10]u16 = @splat(0);
    t.fillDenseSdpaTreeMaskBf16(&mask, 2);
    const r7 = mask[7 * 10 .. 8 * 10];
    try testing.expectEqualSlices(u16, &.{ 0, 0, 0, 0xFF80, 0, 0xFF80, 0xFF80, 0, 0xFF80, 0 }, r7);
}
