// SPDX-License-Identifier: Apache-2.0
//! Tests for unified SpecTree (MTP linear chain + DFlash2 branching tree + greedy verify)
//! and PLE runtime storage policy + speculative history rewind.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const spec_tree = qwen4.spec_tree;
const ple_storage = qwen4.ple_storage;

test "spec_tree: linear MTP chain is branching-factor-1 special case of tree + greedy verify" {
    const chain = try spec_tree.SpecTree.fromLinearChain(100, &.{ 200, 300, 400 });
    try testing.expectEqual(@as(u16, 4), chain.len);
    try testing.expect(chain.isAncestor(3, 0));
    try testing.expect(chain.isAncestor(3, 2));
    try testing.expect(!chain.isAncestor(1, 2));

    // Partial accept: matches 200 and 300, diverges at 300 -> bonus 999
    const v = try chain.verifyGreedy(&.{ 200, 300, 999, 500 });
    try testing.expectEqual(@as(u16, 2), v.leaf_node);
    try testing.expectEqual(@as(u32, 999), v.bonus_token);
    try testing.expectEqual(@as(u16, 2), v.accepted_drafts);

    var path: [8]u16 = undefined;
    const plen = try chain.acceptedPath(v.leaf_node, &path);
    try testing.expectEqualSlices(u16, &.{ 0, 1, 2 }, path[0..plen]);
}

test "spec_tree: branching DFlash2 tree causal mask, verifyGreedy, and fail-closed validation" {
    // Tree: 0(root=10) -> 1(20) -> 3(40)
    //                  -> 2(30) -> 4(50)
    const tree = try spec_tree.SpecTree.fromNodes(
        &.{ 10, 20, 30, 40, 50 },
        &.{ -1, 0, 0, 1, 2 },
    );
    try testing.expect(tree.isAncestor(4, 2));
    try testing.expect(tree.isAncestor(4, 0));
    try testing.expect(!tree.isAncestor(4, 1));
    try testing.expect(!tree.isAncestor(3, 2));

    // Target chooses branch 0 -> 2(30) -> 4(50) -> bonus 77
    const v = try tree.verifyGreedy(&.{ 30, 40, 50, 11, 77 });
    try testing.expectEqual(@as(u16, 4), v.leaf_node);
    try testing.expectEqual(@as(u32, 77), v.bonus_token);
    try testing.expectEqual(@as(u16, 2), v.accepted_drafts);

    var path: [8]u16 = undefined;
    const plen = try tree.acceptedPath(v.leaf_node, &path);
    try testing.expectEqualSlices(u16, &.{ 0, 2, 4 }, path[0..plen]);

    // Reject non-topological parent
    try testing.expectError(error.InvalidParentIndex, spec_tree.SpecTree.fromNodes(&.{ 1, 2 }, &.{ -1, 1 }));
    try testing.expectError(error.InvalidRoot, spec_tree.SpecTree.fromNodes(&.{ 1 }, &.{0}));
}

test "ple_storage: 70% physical memory auto policy and exact speculative snapshot/restore" {
    try testing.expectEqual(ple_storage.PleRuntimeMode.mmap, try ple_storage.parsePleMode("ssd_mmap"));
    try testing.expectError(error.InvalidPleMode, ple_storage.parsePleMode("invalid"));

    const ram_512g: u64 = 512 * 1024 * 1024 * 1024;
    try testing.expectEqual(ple_storage.ResolvedPleMode.resident, ple_storage.resolvePleMode(.auto, 40 * 1024 * 1024 * 1024, ram_512g));
    try testing.expectEqual(ple_storage.ResolvedPleMode.mmap, ple_storage.resolvePleMode(.auto, 400 * 1024 * 1024 * 1024, ram_512g));
    try testing.expectEqual(ple_storage.ResolvedPleMode.resident, ple_storage.resolvePleMode(.resident, 400 * 1024 * 1024 * 1024, ram_512g));

    // Exact speculative history snapshot & restore
    var tracker = ple_storage.PleHistoryTracker.init(4, 151645);
    var w0: [4]u32 = undefined;
    var w1: [4]u32 = undefined;
    tracker.pushAndWindow(11, &w0);
    try testing.expectEqualSlices(u32, &.{ 11, 151645, 151645, 151645 }, &w0);
    tracker.pushAndWindow(22, &w1);
    try testing.expectEqualSlices(u32, &.{ 22, 11, 151645, 151645 }, &w1);

    const snap = tracker.snapshot();
    var w_spec: [4]u32 = undefined;
    tracker.pushAndWindow(33, &w_spec);
    tracker.pushAndWindow(44, &w_spec);
    try testing.expectEqual(@as(u32, 4), tracker.seq_len);

    // Partial-accept rewind restores exact pre-speculative state
    tracker.restore(snap);
    try testing.expectEqual(@as(u32, 2), tracker.seq_len);
    var w_after: [4]u32 = undefined;
    tracker.pushAndWindow(99, &w_after);
    try testing.expectEqualSlices(u32, &.{ 99, 22, 11, 151645 }, &w_after);
}
