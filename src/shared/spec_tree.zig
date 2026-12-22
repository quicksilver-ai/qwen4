// SPDX-License-Identifier: Apache-2.0
//! Route-agnostic speculative decoding tree & partial-accept rewind contract for
//! `quicksilver-ai/qwen4`.
//!
//! Unifies DFlash2 branching verify trees and in-checkpoint Lightning MTP / ParallelDraft
//! chains under ONE tree representation (a linear chain of length `K` is the branching-factor-1
//! linked-list special case `parent[i] = i - 1`). Plugs directly into `quickdraft` (#1100).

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
    tokens: [MAX_TREE_NODES]u32,
    parents: [MAX_TREE_NODES]i16,
    depths: [MAX_TREE_NODES]u16,

    /// Builds a linear chain (ParallelDraft / MTP linked-list special case of a tree):
    /// `root_token` at node 0 (`parent = -1, depth = 0`), followed by `draft_tokens[i]`
    /// at node `i + 1` (`parent = i, depth = i + 1`).
    pub fn fromLinearChain(root_token: u32, draft_tokens: []const u32) TreeError!SpecTree {
        const total = 1 + draft_tokens.len;
        if (total > MAX_TREE_NODES) return error.TreeTooLarge;
        var t: SpecTree = .{
            .len = @intCast(total),
            .tokens = @splat(0),
            .parents = @splat(ROOT_PARENT),
            .depths = @splat(0),
        };
        t.tokens[0] = root_token;
        t.parents[0] = ROOT_PARENT;
        t.depths[0] = 0;
        for (draft_tokens, 0..) |tok, i| {
            const idx = i + 1;
            t.tokens[idx] = tok;
            t.parents[idx] = @intCast(i);
            t.depths[idx] = @intCast(idx);
        }
        return t;
    }

    /// Builds a general branching tree (DFlash2) and validates topological ordering
    /// (`parent[0] == -1`, `0 <= parent[i] < i`, `depth[i] == depth[parent[i]] + 1`).
    pub fn fromNodes(tokens: []const u32, parents: []const i16) TreeError!SpecTree {
        if (tokens.len == 0 or tokens.len != parents.len) return error.EmptyTree;
        if (tokens.len > MAX_TREE_NODES) return error.TreeTooLarge;
        if (parents[0] != ROOT_PARENT) return error.InvalidRoot;

        var t: SpecTree = .{
            .len = @intCast(tokens.len),
            .tokens = @splat(0),
            .parents = @splat(ROOT_PARENT),
            .depths = @splat(0),
        };
        t.tokens[0] = tokens[0];
        t.parents[0] = ROOT_PARENT;
        t.depths[0] = 0;

        for (1..tokens.len) |i| {
            const p = parents[i];
            if (p < 0 or @as(usize, @intCast(p)) >= i) return error.InvalidParentIndex;
            t.tokens[i] = tokens[i];
            t.parents[i] = p;
            t.depths[i] = t.depths[@intCast(p)] + 1;
        }
        return t;
    }

    /// Returns true iff `ancestor` lies on the path from root (0) to `node` (inclusive).
    /// Defines the exact causal tree attention mask `mask[node, ancestor]`.
    pub fn isAncestor(self: *const SpecTree, node: u16, ancestor: u16) bool {
        if (node >= self.len or ancestor >= self.len) return false;
        var cur: i16 = @intCast(node);
        while (cur >= 0) {
            if (@as(u16, @intCast(cur)) == ancestor) return true;
            cur = self.parents[@intCast(cur)];
        }
        return false;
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
