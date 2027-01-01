// SPDX-License-Identifier: Apache-2.0
//! Live AMD RDNA HINT2–8 (`rdna_hint`) GPU suppress-mask (#243) parity test.
//!
//! Proves on real `gfx1151` / `gfx1201` hardware that masking winning tokens in `suppress_mask`
//! is enforced consistently across:
//!   1. Plain greedy decode (`decodeStepTopK`)
//!   2. Standalone MTP drafting (`draftStep` via `runGreedySpeculativeRound`)
//!   3. Batched verify (`runVerifyChain` via `runGreedySpeculativeRound` & `verifyLinearChainGreedy`)
//!   4. Fused commit + next-round MTP drafting (`commitAndDraftNextMtp`)
//!
//! Every drafted token must respect `suppress_mask` (`!mask[tok]`), and the full speculative
//! greedy trajectory must match masked plain `decodeStepTopK` token-for-token.
//!
//! Run on an AMD RDNA box:
//!   QWEN4_RDNA_HINT_MODEL_DIR=/path/to/HINT8-E4-P4 zig build gpu-rdna-hint-suppress -Doptimize=ReleaseFast -Dprecompile-metal=false

const std = @import("std");
const qwen4 = @import("qwen4");
const engine_mod = qwen4.engine;
const pack_config = qwen4.pack_config;
const rdna_exec = qwen4.rdna_executor;
const rdna_hint = qwen4.rdna_hint_executor;

test "gpu rdna_hint suppress mask (#243): plain decodeStepTopK vs MTP verify and draft parity" {
    const model_dir_z = std.c.getenv("QWEN4_RDNA_HINT_MODEL_DIR") orelse return error.SkipZigTest;
    const model_dir = std.mem.span(model_dir_z);

    const alloc = std.testing.allocator;
    const opts_json = "{\"route\":\"auto\",\"prefill_chunk\":512}";

    var cfg_diag: pack_config.PackConfigDiag = .{};
    var eng = try engine_mod.Engine.openFromDirWithDiag(alloc, .{
        .model_dir = model_dir,
        .host_config_json = "",
        .options_json = opts_json,
        .context_window = 8192,
        .max_concurrent = 1,
        .backend = .rdna,
    }, &cfg_diag);
    defer eng.close();
    try std.testing.expectEqual(qwen4.route.ActiveRoute.rdna_hint, eng.active_route);

    var refusal: qwen4.model_weights.Refusal = .{};
    var exec = try rdna_hint.RdnaHintExecutor.init(
        alloc,
        model_dir,
        eng.cfg,
        eng.ple_ngram,
        eng.ple_mode,
        eng.ple_cache_mb,
        eng.context_window,
        eng.prefill_chunk,
        1,
        0,
        eng.suppress_mask,
        &refusal,
    );
    defer exec.deinit();
    try std.testing.expect(exec.maxDraftTokens() >= 1);

    const vocab: usize = @intCast(exec.cfg.vocab_size);
    const n_steps: usize = 16;
    const max_draft: u32 = @min(exec.maxDraftTokens(), 3);
    const orig_mask = exec.suppress_mask;
    defer exec.suppress_mask = orig_mask;

    const prompt = try alloc.alloc(u32, 64);
    defer alloc.free(prompt);
    for (prompt, 0..) |*p, i| {
        p.* = 200 + @as(u32, @intCast((i * 131 + 7) % 10000));
    }

    // 1. Unmasked plain greedy trajectory (16 tokens) + unmasked MTP rounds (both `draftStep`
    //    and `commitAndDraftNextMtp`) so we collect real winning tokens to mask.
    exec.suppress_mask = null;
    try exec.resetSlot(0);
    exec.setSlotMtpObserveEnabled(0, false);
    const pf_unmasked = try exec.prefill(0, prompt, 0, true);
    var unmasked_plain: [n_steps + 1]u32 = undefined;
    unmasked_plain[0] = try rdna_exec.selectGreedyTokenFromLogits(pf_unmasked, null);
    for (0..n_steps) |s| {
        var v_arr: [1]f32 = undefined;
        var id_arr: [1]i32 = undefined;
        try exec.decodeStepTopK(0, unmasked_plain[s], 1, &v_arr, &id_arr);
        unmasked_plain[s + 1] = @intCast(id_arr[0]);
    }

    try exec.resetSlot(0);
    exec.setSlotMtpObserveEnabled(0, true);
    const pf_unmasked_spec = try exec.prefill(0, prompt, 0, true);
    const unmasked_root = try rdna_exec.selectGreedyTokenFromLogits(pf_unmasked_spec, null);
    var unmasked_draft0: [3]u32 = undefined;
    var unmasked_verify0: [4]u32 = undefined;
    const n_u0 = try exec.runGreedySpeculativeRound(0, unmasked_root, max_draft, &unmasked_draft0, &unmasked_verify0);
    try std.testing.expect(n_u0 >= 1);

    var u_acc0: u32 = 0;
    while (u_acc0 < n_u0 and unmasked_verify0[u_acc0] == unmasked_draft0[u_acc0]) : (u_acc0 += 1) {}
    var unmasked_draft1: [3]u32 = undefined;
    const n_u1 = try exec.commitAndDraftNextMtp(
        0,
        u_acc0,
        unmasked_verify0[0 .. u_acc0 + 1],
        unmasked_verify0[u_acc0],
        max_draft,
        &unmasked_draft1,
    );

    // 2. Build extended suppress mask: mask winning tokens from plain steps 1..n_steps and both
    //    unmasked MTP draft/verify rounds (keeping root token `unmasked_plain[0]` unmasked so
    //    both plain and speculative trajectories begin from the same root).
    const extended_mask = try alloc.alloc(bool, vocab);
    defer alloc.free(extended_mask);
    if (orig_mask) |om| {
        @memcpy(extended_mask[0..@min(vocab, om.len)], om[0..@min(vocab, om.len)]);
        if (om.len < vocab) @memset(extended_mask[om.len..], false);
    } else {
        @memset(extended_mask, false);
    }
    const maskToken = struct {
        fn set(mask: []bool, tok: u32, keep: u32) void {
            if (tok < mask.len and tok != keep) mask[tok] = true;
        }
    }.set;
    for (unmasked_plain[1..]) |tok| maskToken(extended_mask, tok, unmasked_plain[0]);
    for (unmasked_draft0[0..n_u0]) |tok| maskToken(extended_mask, tok, unmasked_plain[0]);
    for (unmasked_verify0[0 .. n_u0 + 1]) |tok| maskToken(extended_mask, tok, unmasked_plain[0]);
    for (unmasked_draft1[0..n_u1]) |tok| maskToken(extended_mask, tok, unmasked_plain[0]);

    exec.suppress_mask = extended_mask;

    // 3. Masked plain greedy (`decodeStepTopK`): every token must be unmasked and step 1 must
    //    differ from the masked unmasked_plain[1] winner (if unmasked_plain[1] != root).
    try exec.resetSlot(0);
    exec.setSlotMtpObserveEnabled(0, false);
    const pf_plain_m = try exec.prefill(0, prompt, 0, true);
    var masked_plain: [n_steps + 1]u32 = undefined;
    masked_plain[0] = try rdna_exec.selectGreedyTokenFromLogits(pf_plain_m, exec.suppress_mask);
    try std.testing.expect(!extended_mask[masked_plain[0]]);
    var displaced_count: usize = 0;
    for (0..n_steps) |s| {
        var v_arr: [1]f32 = undefined;
        var id_arr: [1]i32 = undefined;
        try exec.decodeStepTopK(0, masked_plain[s], 1, &v_arr, &id_arr);
        const tok: u32 = @intCast(id_arr[0]);
        try std.testing.expect(!extended_mask[tok]);
        if (tok != unmasked_plain[s + 1]) displaced_count += 1;
        masked_plain[s + 1] = tok;
    }
    try std.testing.expect(displaced_count > 0);

    // 4. Masked MTP speculative trajectory exercising `draftStep`, `runVerifyChain`, and
    //    `commitAndDraftNextMtp`: every drafted token must be unmasked, and every verified
    //    token must match `masked_plain` token-for-token.
    try exec.resetSlot(0);
    exec.setSlotMtpObserveEnabled(0, true);
    const pf_spec_m = try exec.prefill(0, prompt, 0, true);
    var cur_root = try rdna_exec.selectGreedyTokenFromLogits(pf_spec_m, exec.suppress_mask);
    try std.testing.expectEqual(masked_plain[0], cur_root);

    var masked_spec: [n_steps + 1]u32 = undefined;
    masked_spec[0] = cur_root;
    var step: usize = 0;
    var draft_buf: [3]u32 = undefined;
    var verify_buf: [4]u32 = undefined;
    var n_draft: u32 = 0;
    var used_fused_commit_draft = false;

    while (step < n_steps) {
        if (step == 0) {
            n_draft = try exec.runGreedySpeculativeRound(0, cur_root, max_draft, &draft_buf, &verify_buf);
            try std.testing.expect(n_draft >= 1);
            for (draft_buf[0..n_draft]) |d| {
                try std.testing.expect(!extended_mask[d]);
            }
        } else {
            try exec.verifyLinearChainGreedy(0, cur_root, draft_buf[0..n_draft], verify_buf[0 .. n_draft + 1]);
        }

        for (verify_buf[0 .. n_draft + 1]) |v| {
            try std.testing.expect(!extended_mask[v]);
        }

        var accepted: u32 = 0;
        while (accepted < n_draft and verify_buf[accepted] == draft_buf[accepted]) : (accepted += 1) {}
        const emitted: u32 = accepted + 1;
        for (0..emitted) |j| {
            if (step + 1 + j <= n_steps) {
                masked_spec[step + 1 + j] = verify_buf[j];
                try std.testing.expectEqual(masked_plain[step + 1 + j], verify_buf[j]);
            }
        }
        step += emitted;
        cur_root = verify_buf[accepted];

        if (step < n_steps) {
            var next_draft: [3]u32 = undefined;
            const n_next = try exec.commitAndDraftNextMtp(
                0,
                accepted,
                verify_buf[0..emitted],
                cur_root,
                max_draft,
                &next_draft,
            );
            try std.testing.expect(n_next >= 1);
            for (next_draft[0..n_next]) |d| {
                try std.testing.expect(!extended_mask[d]);
            }
            @memcpy(draft_buf[0..n_next], next_draft[0..n_next]);
            n_draft = n_next;
            used_fused_commit_draft = true;
        } else {
            try exec.commitSpeculativeRound(0, accepted, verify_buf[0..emitted]);
        }
    }

    try std.testing.expect(used_fused_commit_draft);
    try std.testing.expectEqualSlices(u32, &masked_plain, &masked_spec);
    std.debug.print(
        "[gpu-rdna-hint-suppress] PASS: {d} masked steps bit-exact vs plain decode (displaced={d}, draft+verify+commitAndDraftNextMtp all respected suppress_mask)\n",
        .{ n_steps, displaced_count },
    );
}
