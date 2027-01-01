// SPDX-License-Identifier: Apache-2.0
//! Native CUDA HINT8 MTP (Multi-Token Prediction) speculative drafter for Qwen4 35B-A3B
//! HINT2–HINT8 packs on Blackwell (`sm_120`).
//!
//! Loads the 49 `mtp.*` HINT8 tensors (~832 MiB VRAM) from the model's safetensors checkpoint,
//! maintains a single-layer INT8 sliding-window KV ring (`drafter_window`), prefills the MTP
//! KV ring from the main executor's post-Layer-39 residual `R`, and runs CUDA-Graph-captured
//! catch-up (`n_keep = 1..8`) + chain draft steps gated by `DraftCumAdapt`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const cuda = qs.backend.cuda;
const ckpt = @import("shared/checkpoint_loader.zig");
const cuda_exec = @import("cuda_executor.zig");
const cond_graph = @import("cuda_cond_graph.zig");
const cuda_mtp = @import("cuda_mtp.zig");
const hint_exec = @import("cuda_hint_executor.zig");
const cuda_plan = @import("routes/cuda/plan.zig");

pub const DraftCumAdapt = cuda_mtp.DraftCumAdapt;

const StepEndCond = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    h: [16]u64 = @splat(0),
};
comptime {
    std.debug.assert(@sizeOf(StepEndCond) == 128);
}
const ROW_WORDS: usize = 40;

const MAX_VERIFY_T = hint_exec.MAX_VERIFY_T;
const N_EMBD: usize = 2048;
const HC: usize = 4;
const HC_DIM: usize = N_EMBD * HC;
const HC_LR: usize = 256;
const N_EXPERT: usize = 256;
const K_USED: usize = 8;
const FF_EXP: usize = 512;
const FF_SHARED: usize = 512;
const N_VOCAB: usize = 248320;
// Wave 10i: 24,576 base BPE merges + 1,024 dynamic context ring = 25,600 rows;
// `fast_1row` SMEM-cached `mapped_w4` runs 25.6K rows in 17.98 us (1,520 GB/s) while keeping
// full 77-79% MTP acceptance on p14/p21 (vs 16K which dropped p14 hit rate by -4.6%).
const TIER0_BASE: usize = 24576;
const DRAFT_CTX_ROWS: usize = 1024;
const DRAFT_CTX_PROMPT_ROWS: usize = 768;
const TIER0_MAP: usize = TIER0_BASE + DRAFT_CTX_ROWS;
const RMS_EPS: f32 = 1.0e-6;

const QSA_NH: usize = cuda_exec.QSA_NH;
const QSA_NKV: usize = cuda_exec.QSA_NKV;
const QSA_HD: usize = cuda_exec.QSA_HD;
const QSA_N_ROT: usize = cuda_exec.QSA_N_ROT;
const QSA_PAGE_SIZE: usize = cuda_exec.QSA_PAGE_SIZE;
const QSA_STEP_COUNT: usize = cuda_exec.QSA_STEP_COUNT;
const QSA_ATTN_SCALE: f32 = cuda_exec.QSA_ATTN_SCALE;
const DRAFT_ATTN_SMEM: usize = 79424;

const PREFILL_SUB_BATCH: usize = 1024;

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn maxDraftChunks(cap: usize) usize {
    const tiles = (cap + 63) / 64;
    const m1: usize = if (tiles < 95) tiles else 95;
    const m2: usize = if (tiles >= 96) ((if (tiles < 255) tiles else 255) + 1) / 2 else 0;
    const m4: usize = if (tiles >= 256) (tiles + 3) / 4 else 0;
    return @max(@as(usize, 1), @max(m1, @max(m2, m4)));
}

const MtpWeights = struct {
    pre_fc_norm_emb: u64, // [2048] bf16
    pre_fc_norm_hid: u64, // [8192] bf16
    fc_embedding: hint_exec.DenseWeight, // [2048, 2048]
    fc_hidden: hint_exec.DenseWeight, // [2048, 2048]
    attn_hc: hint_exec.HcBlock,
    q_proj: hint_exec.DenseWeight, // [8192, 2048]
    k_proj: hint_exec.DenseWeight, // [512, 2048]
    v_proj: hint_exec.DenseWeight, // [512, 2048]
    o_proj: hint_exec.DenseWeight, // [2048, 4096]
    q_norm_f32: u64, // [256] f32
    k_norm_f32: u64, // [256] f32
    mlp_hc: hint_exec.HcBlock,
    router_w: u64, // [256, 2048] bf16
    shared_gate_w: u64, // [1, 2048] bf16
    shared_gate: hint_exec.DenseWeight, // [512, 2048]
    shared_up: hint_exec.DenseWeight, // [512, 2048]
    shared_down: hint_exec.DenseWeight, // [2048, 512]
    experts_gu: hint_exec.MoeWeight, // [256, 1024, 2048]
    experts_dn: hint_exec.MoeWeight, // [256, 2048, 512]
    final_mixer: hint_exec.HcBlock,
};

const MtpWorkOffsets = struct {
    stage_base: usize,
    tok: usize, // [2 * MAX_VERIFY_T] i32
    step: usize, // [2 * MAX_VERIFY_T * 4] i32
    pos_q: usize, // [2 * MAX_VERIFY_T * QSA_NH] i32
    pos_k: usize, // [2 * MAX_VERIFY_T * QSA_NKV] i32
    row: usize, // [40] i32 ([0, 0, 0, th_bits, DraftRule(35)=0, cap])
    stage_bytes: usize,
    tok_chain: usize, // [1] i32 (written by mtp_step_end, read by chain step j)
    out_id_dev: usize, // [1] i32 (written by sampler_greedy_top_prob)
    out_prob_dev: usize, // [1] f32 (written by sampler_greedy_top_prob)

    r_in: usize, // [MAX_VERIFY_T, 8192] f32 (staged main residuals)
    r_chain: usize, // [8192] f32 (chain residual between steps j-1 -> j)
    r_mtp: usize, // [PREFILL_SUB_BATCH, 8192] f32
    emb_norm: usize, // [PREFILL_SUB_BATCH, 2048] f32
    hid_norm: usize, // [PREFILL_SUB_BATCH * 4, 2048] f32
    e2: usize, // [PREFILL_SUB_BATCH, 2048] f32
    h2: usize, // [PREFILL_SUB_BATCH * 4, 2048] f32

    mixed: usize, // [PREFILL_SUB_BATCH, 2048] f32
    br_out: usize, // [MAX_VERIFY_T, 2048] f32
    inj: usize, // [PREFILL_SUB_BATCH, 4] f32
    n_flat: usize, // [PREFILL_SUB_BATCH, 8192] f32
    hc_down: usize, // [PREFILL_SUB_BATCH, 256] f32
    hc_up: usize, // [PREFILL_SUB_BATCH, 8192] f32
    hc_inj_part: usize, // [PREFILL_SUB_BATCH, 4, 4] f32

    x_q: usize, // max(PREFILL_SUB_BATCH * 8192, MAX_VERIFY_T * 8 * 512) i8
    x_s_bm: usize, // PREFILL_SUB_BATCH * 32 f32
    x_s_rm: usize, // PREFILL_SUB_BATCH * 32 f32

    qfull: usize, // [MAX_VERIFY_T, 8192] f32
    qcur: usize, // [MAX_VERIFY_T, 4096] f32
    kcur: usize, // [PREFILL_SUB_BATCH, 512] f32
    vcur: usize, // [PREFILL_SUB_BATCH, 512] f32
    attn_scratch: usize, // attn_scratch_stride * 4
    attn_o: usize, // [QSA_NH * QSA_HD] f32
    attn_gated: usize, // [QSA_NH * QSA_HD] f32

    router_logits: usize, // [N_EXPERT] f32
    sg_logit: usize, // [1] f32
    exp_ids: usize, // [K_USED] i32
    exp_wts: usize, // [K_USED] f32
    u_exp: usize, // [64] i32
    u_off: usize, // [65] i32
    u_pair: usize, // [64] i32
    u_count: usize, // [1] i32
    sh_gate: usize, // [FF_SHARED] f32
    sh_up: usize, // [FF_SHARED] f32
    sh_down: usize, // [N_EMBD] f32
    moe_gu: usize, // [K_USED * 2 * FF_EXP] f32
    moe_dn: usize, // [K_USED * N_EMBD] f32

    logits: usize, // [N_VOCAB] f32
    prefill_tok: usize, // [PREFILL_SUB_BATCH] i32

    total: usize,

    fn compute(attn_scratch_stride: usize) MtpWorkOffsets {
        var cur: usize = 0;
        const take = struct {
            fn f(c: *usize, bytes: usize) usize {
                const off = c.*;
                c.* = alignUp(off + bytes, 256);
                return off;
            }
        }.f;

        var o: MtpWorkOffsets = undefined;
        o.stage_base = cur;
        o.tok = take(&cur, 2 * MAX_VERIFY_T * @sizeOf(i32));
        o.step = take(&cur, 2 * MAX_VERIFY_T * QSA_STEP_COUNT * @sizeOf(i32));
        o.pos_q = take(&cur, 2 * MAX_VERIFY_T * QSA_NH * @sizeOf(i32));
        o.pos_k = take(&cur, 2 * MAX_VERIFY_T * QSA_NKV * @sizeOf(i32));
        o.row = take(&cur, 256);
        o.stage_bytes = cur - o.stage_base;
        o.tok_chain = take(&cur, 256);
        o.out_id_dev = take(&cur, 256);
        o.out_prob_dev = take(&cur, 256);

        o.r_in = take(&cur, MAX_VERIFY_T * HC_DIM * @sizeOf(f32));
        o.r_chain = take(&cur, HC_DIM * @sizeOf(f32));
        o.r_mtp = take(&cur, PREFILL_SUB_BATCH * HC_DIM * @sizeOf(f32));
        o.emb_norm = take(&cur, PREFILL_SUB_BATCH * N_EMBD * @sizeOf(f32));
        o.hid_norm = take(&cur, PREFILL_SUB_BATCH * HC_DIM * @sizeOf(f32));
        o.e2 = take(&cur, PREFILL_SUB_BATCH * N_EMBD * @sizeOf(f32));
        o.h2 = take(&cur, PREFILL_SUB_BATCH * HC_DIM * @sizeOf(f32));

        o.mixed = take(&cur, PREFILL_SUB_BATCH * N_EMBD * @sizeOf(f32));
        o.br_out = take(&cur, MAX_VERIFY_T * N_EMBD * @sizeOf(f32));
        o.inj = take(&cur, PREFILL_SUB_BATCH * HC * @sizeOf(f32));
        o.n_flat = take(&cur, PREFILL_SUB_BATCH * HC_DIM * @sizeOf(f32));
        o.hc_down = take(&cur, PREFILL_SUB_BATCH * HC_LR * @sizeOf(f32));
        o.hc_up = take(&cur, PREFILL_SUB_BATCH * HC_DIM * @sizeOf(f32));
        o.hc_inj_part = take(&cur, PREFILL_SUB_BATCH * HC * HC * @sizeOf(f32));

        o.x_q = take(&cur, PREFILL_SUB_BATCH * HC_DIM);
        o.x_s_bm = take(&cur, PREFILL_SUB_BATCH * 32 * @sizeOf(f32));
        o.x_s_rm = take(&cur, PREFILL_SUB_BATCH * 32 * @sizeOf(f32));

        o.qfull = take(&cur, MAX_VERIFY_T * QSA_NH * 2 * QSA_HD * @sizeOf(f32));
        o.qcur = take(&cur, MAX_VERIFY_T * QSA_NH * QSA_HD * @sizeOf(f32));
        o.kcur = take(&cur, PREFILL_SUB_BATCH * QSA_NKV * QSA_HD * @sizeOf(f32));
        o.vcur = take(&cur, PREFILL_SUB_BATCH * QSA_NKV * QSA_HD * @sizeOf(f32));
        o.attn_scratch = take(&cur, attn_scratch_stride * @sizeOf(f32));
        o.attn_o = take(&cur, QSA_NH * QSA_HD * @sizeOf(f32));
        o.attn_gated = take(&cur, QSA_NH * QSA_HD * @sizeOf(f32));

        o.router_logits = take(&cur, N_EXPERT * @sizeOf(f32));
        o.sg_logit = take(&cur, @sizeOf(f32));
        o.exp_ids = take(&cur, K_USED * @sizeOf(i32));
        o.exp_wts = take(&cur, K_USED * @sizeOf(f32));
        o.u_exp = take(&cur, 64 * @sizeOf(i32));
        o.u_off = take(&cur, 65 * @sizeOf(i32));
        o.u_pair = take(&cur, 64 * @sizeOf(i32));
        o.u_count = take(&cur, @sizeOf(i32));
        o.sh_gate = take(&cur, FF_SHARED * @sizeOf(f32));
        o.sh_up = take(&cur, FF_SHARED * @sizeOf(f32));
        o.sh_down = take(&cur, N_EMBD * @sizeOf(f32));
        o.moe_gu = take(&cur, K_USED * 2 * FF_EXP * @sizeOf(f32));
        o.moe_dn = take(&cur, K_USED * N_EMBD * @sizeOf(f32));

        o.logits = take(&cur, N_VOCAB * @sizeOf(f32));
        o.prefill_tok = take(&cur, PREFILL_SUB_BATCH * @sizeOf(i32));

        o.total = alignUp(cur, 4096);
        return o;
    }
};

pub const HintMtpDrafter = struct {
    alloc: Allocator,
    exec: *hint_exec.CudaHintExecutor,
    w: MtpWeights,
    weight_bufs: std.ArrayListUnmanaged(qs.Buffer) = .empty,

    // Single-layer INT8 sliding-window KV ring
    window: usize,
    ring_cells: usize,
    cap: usize,
    n_draft_chunks: usize,
    attn_scratch_stride: usize,
    kv_buf: qs.Buffer,
    kv_k_q: u64,
    kv_v_q: u64,
    kv_k_s: u64,
    kv_v_s: u64,
    page_table_buf: qs.Buffer,
    page_table_addr: u64,
    ident_buf: qs.Buffer,
    ident_addr: u64,

    // Dedicated MTP scratch + pinned host I/O + completion event
    wo: MtpWorkOffsets,
    work_buf: qs.Buffer,
    work_addr: u64,
    host_io: qs.Buffer,
    host_io_addr: u64,
    hio_out_ids: usize,
    hio_out_probs: usize,
    hio_total: usize,
    step_done_ev: cuda.GpuEvent,

    // Captured CUDA Graphs per tier (0 = 24.5K+1K dynamic mapped shortlist lm_head, 1 = full 248K lm_head):
    //   `round_graphs[tier][n_keep - 1]` for `n_keep = 1..8`: stages `n_keep` accepted rows, appends K/V, drafts token 0
    //   `chain_graphs[tier][j]` for `j = 1..7`: 1-row chain draft step `j` reading `r_chain` + `out_id[j - 1]`
    dvocab_buf: qs.Buffer = undefined,
    dvocab_addr: u64 = 0,
    in_sub: []u8 = &.{},
    xlist: [DRAFT_CTX_ROWS]i32 = @splat(-1),
    n_xused: usize = 0,
    tier: usize = 0,
    tier1_recent: usize = 0,
    cond_runner: ?cond_graph.CondGraphRunner = null,
    cond_execs: [2][MAX_VERIFY_T]cond_graph.CUgraphExec = .{ @splat(null), @splat(null) },
    inflight_active: bool = false,
    inflight_t: usize = 0,
    inflight_pos: usize = 0,
    inflight_accepted: usize = 0,
    inflight_max_steps: usize = 0,
    inflight_root_tok: u32 = 0,
    inflight_cum_cur: f32 = 0.0,
    round_graphs: [2][MAX_VERIFY_T]?qs.ReplayGraph = .{ @splat(null), @splat(null) },
    chain_graphs: [2][MAX_VERIFY_T]?qs.ReplayGraph = .{ @splat(null), @splat(null) },

    total_vram_bytes: u64 = 0,

    pub fn initIfPresent(
        alloc: Allocator,
        exec: *hint_exec.CudaHintExecutor,
        model_dir: []const u8,
        drafter_window_opt: ?u32,
    ) !?*HintMtpDrafter {
        if (!exec.hasDecodeVerify()) return null;
        if (std.c.getenv("QS_CUDA_HINT_DISABLE_MTP")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return null;
        }

        var idx = ckpt.indexCheckpointDir(alloc, model_dir) catch return null;
        defer idx.deinit();

        // Check for MTP weights in checkpoint (absent => cleanly return null).
        if (idx.get("mtp.fc_embedding.weight") == null) return null;

        // Check headroom before allocating ~895 MiB VRAM.
        const mem_info = cuda.memGetInfo(exec.dev) catch return null;
        if (mem_info.free_bytes < (1024 << 20)) {
            std.log.warn("qwen4 cuda-hint mtp: skipping MTP (only {d} MiB VRAM free)", .{mem_info.free_bytes >> 20});
            return null;
        }

        const self = try alloc.create(HintMtpDrafter);
        errdefer alloc.destroy(self);

        const eff_win: u32 = try cuda_plan.resolveDrafterWindow(drafter_window_opt, exec.max_ctx);
        const window: usize = eff_win;
        const ring_cells: usize = cuda_plan.mtpRingCells(exec.max_ctx, eff_win);
        const ring_pages: usize = (ring_cells + QSA_PAGE_SIZE - 1) / QSA_PAGE_SIZE;
        const kv_code_bytes = alignUp(ring_pages * QSA_NKV * QSA_PAGE_SIZE * QSA_HD, 256);
        const kv_scale_bytes = alignUp(ring_pages * QSA_NKV * QSA_PAGE_SIZE * (QSA_HD / 64) * 2, 256);
        const kv_total = alignUp(2 * kv_code_bytes + 2 * kv_scale_bytes, 4096);

        var kv_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, kv_total, .device_local, exec.hc);
        errdefer kv_buf.deinit();
        const kv_base = try cuda.bufferDeviceAddress(kv_buf);
        const zero_tmp = try alloc.alloc(u8, 4 << 20);
        defer alloc.free(zero_tmp);
        @memset(zero_tmp, 0);
        {
            var off: usize = 0;
            while (off < kv_buf.len) {
                const chunk = @min(zero_tmp.len, kv_buf.len - off);
                try cuda.copyH2DAsync(exec.stream, kv_buf, off, zero_tmp[0..chunk]);
                off += chunk;
            }
        }

        const logical_pages: usize = (@as(usize, exec.max_ctx) + QSA_PAGE_SIZE - 1) / QSA_PAGE_SIZE;
        var page_table_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, alignUp(logical_pages * @sizeOf(i32), 256), .device_local, exec.hc);
        errdefer page_table_buf.deinit();
        {
            const pt = try alloc.alloc(i32, logical_pages);
            defer alloc.free(pt);
            for (0..logical_pages) |p| pt[p] = @intCast(p % ring_pages);
            try cuda.copyH2DAsync(exec.stream, page_table_buf, 0, std.mem.sliceAsBytes(pt));
        }
        const page_table_addr = try cuda.bufferDeviceAddress(page_table_buf);

        const cap_basis: usize = if (window > 0) window else exec.max_ctx;
        const cap: usize = @max(@as(usize, 8192), (cap_basis + 63) & ~@as(usize, 63));
        const n_draft_chunks = maxDraftChunks(cap);
        const attn_scratch_stride = ((cap + 63) / 64) * QSA_NH * (QSA_HD + 2);

        var ident_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, alignUp(cap * @sizeOf(i32), 256), .device_local, exec.hc);
        errdefer ident_buf.deinit();
        {
            const ids = try alloc.alloc(i32, cap);
            defer alloc.free(ids);
            for (0..cap) |i| ids[i] = @intCast(i);
            try cuda.copyH2DAsync(exec.stream, ident_buf, 0, std.mem.sliceAsBytes(ids));
        }
        const ident_addr = try cuda.bufferDeviceAddress(ident_buf);

        const wo = MtpWorkOffsets.compute(attn_scratch_stride);
        var work_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, wo.total, .device_local, exec.hc);
        errdefer work_buf.deinit();
        const work_addr = try cuda.bufferDeviceAddress(work_buf);
        {
            var off: usize = 0;
            while (off < work_buf.len) {
                const chunk = @min(zero_tmp.len, work_buf.len - off);
                try cuda.copyH2DAsync(exec.stream, work_buf, off, zero_tmp[0..chunk]);
                off += chunk;
            }
        }

        const hio_out_ids: usize = alignUp(wo.stage_bytes, 64);
        const hio_out_probs: usize = alignUp(hio_out_ids + MAX_VERIFY_T * @sizeOf(i32), 64);
        const hio_total: usize = alignUp(hio_out_probs + MAX_VERIFY_T * @sizeOf(f32), 4096);
        var host_io = try qs.Buffer.allocDomainWithHoldContext(exec.dev, hio_total, .host_pinned, exec.host_hc);
        errdefer host_io.deinit();
        const host_io_addr = try cuda.bufferDeviceAddress(host_io);
        @memset(host_io.sliceAs(u8, hio_total).?, 0);

        var step_done_ev = try cuda.GpuEvent.init(exec.dev);
        errdefer step_done_ev.deinit();

        try cuda.streamSynchronize(exec.stream);

        self.* = .{
            .alloc = alloc,
            .exec = exec,
            .w = undefined,
            .window = window,
            .ring_cells = ring_cells,
            .cap = cap,
            .n_draft_chunks = n_draft_chunks,
            .attn_scratch_stride = attn_scratch_stride,
            .kv_buf = kv_buf,
            .kv_k_q = kv_base,
            .kv_v_q = kv_base + kv_code_bytes,
            .kv_k_s = kv_base + 2 * kv_code_bytes,
            .kv_v_s = kv_base + 2 * kv_code_bytes + kv_scale_bytes,
            .page_table_buf = page_table_buf,
            .page_table_addr = page_table_addr,
            .ident_buf = ident_buf,
            .ident_addr = ident_addr,
            .wo = wo,
            .work_buf = work_buf,
            .work_addr = work_addr,
            .host_io = host_io,
            .host_io_addr = host_io_addr,
            .hio_out_ids = hio_out_ids,
            .hio_out_probs = hio_out_probs,
            .hio_total = hio_total,
            .step_done_ev = step_done_ev,
            .total_vram_bytes = kv_buf.len + page_table_buf.len + ident_buf.len + work_buf.len,
        };
        errdefer self.deinit();

        // Load all 49 `mtp.*` weights:
        // - Keep all 48 MB L2-resident dense MTP weights lossless `.b8` by default (zero decode ALU!).
        // - Repack DRAM-bound `experts_gu` + `experts_dn` (768 MB -> 432 MB, -336 MiB VRAM, -55 us/rd)
        //   to `.b4` on GPU at load time by default (`QWEN4_MTP_EXPERTS_B4=0` to keep `.b8`).
        const staging = try alloc.alloc(u8, 64 << 20);
        defer alloc.free(staging);
        const repack_dense_b4: bool = if (std.c.getenv("QWEN4_MTP_REPACK_B4")) |v| (v[0] != 0 and v[0] != '0') else false;
        const repack_exp_b4: bool = if (std.c.getenv("QWEN4_MTP_EXPERTS_B4")) |v| (v[0] != 0 and v[0] != '0') else true;
        const vram_before = exec.total_vram_bytes;
        const add_one = (exec.delta_one != 0);

        const gu_rec = idx.get("mtp.layers.0.mlp.experts.gate_up_proj.weight") orelse return error.MissingRequiredWeight;
        const dn_rec = idx.get("mtp.layers.0.mlp.experts.down_proj.weight") orelse return error.MissingRequiredWeight;
        const gu_src_w = try hint_exec.checkedExpertWidth(gu_rec.entry.ndim, &gu_rec.entry.shape, 2 * FF_EXP, N_EMBD);
        const dn_src_w = try hint_exec.checkedExpertWidth(dn_rec.entry.ndim, &dn_rec.entry.shape, N_EMBD, FF_EXP);

        self.w = .{
            .pre_fc_norm_emb = try exec.allocAndUploadChecked(&idx, "mtp.pre_fc_norm_embedding.weight", N_EMBD * @sizeOf(u16), staging),
            .pre_fc_norm_hid = try exec.allocAndUploadChecked(&idx, "mtp.pre_fc_norm_hidden.weight", HC_DIM * @sizeOf(u16), staging),
            .fc_embedding = try self.loadMtpDense(&idx, "mtp.fc_embedding", N_EMBD, N_EMBD, staging, repack_dense_b4),
            .fc_hidden = try self.loadMtpDense(&idx, "mtp.fc_hidden", N_EMBD, N_EMBD, staging, repack_dense_b4),
            .attn_hc = try self.loadMtpHc(&idx, "mtp.layers.0.attn_hyper_connection", true, staging, repack_dense_b4),
            .q_proj = try self.loadMtpDense(&idx, "mtp.layers.0.self_attn.q_proj", QSA_NH * 2 * QSA_HD, N_EMBD, staging, repack_dense_b4),
            .k_proj = try self.loadMtpDense(&idx, "mtp.layers.0.self_attn.k_proj", QSA_NKV * QSA_HD, N_EMBD, staging, repack_dense_b4),
            .v_proj = try self.loadMtpDense(&idx, "mtp.layers.0.self_attn.v_proj", QSA_NKV * QSA_HD, N_EMBD, staging, repack_dense_b4),
            .o_proj = try self.loadMtpDense(&idx, "mtp.layers.0.self_attn.o_proj", N_EMBD, QSA_NH * QSA_HD, staging, repack_dense_b4),
            .q_norm_f32 = try exec.allocAndUploadF32FromBf16(&idx, "mtp.layers.0.self_attn.q_norm.weight", QSA_HD, add_one),
            .k_norm_f32 = try exec.allocAndUploadF32FromBf16(&idx, "mtp.layers.0.self_attn.k_norm.weight", QSA_HD, add_one),
            .mlp_hc = try self.loadMtpHc(&idx, "mtp.layers.0.mlp_hyper_connection", true, staging, repack_dense_b4),
            .router_w = try exec.allocAndUploadChecked(&idx, "mtp.layers.0.mlp.gate.weight", N_EXPERT * N_EMBD * @sizeOf(u16), staging),
            .shared_gate_w = try exec.allocAndUploadChecked(&idx, "mtp.layers.0.mlp.shared_expert_gate.weight", N_EMBD * @sizeOf(u16), staging),
            .shared_gate = try self.loadMtpDense(&idx, "mtp.layers.0.mlp.shared_expert.gate_proj", FF_SHARED, N_EMBD, staging, repack_dense_b4),
            .shared_up = try self.loadMtpDense(&idx, "mtp.layers.0.mlp.shared_expert.up_proj", FF_SHARED, N_EMBD, staging, repack_dense_b4),
            .shared_down = try self.loadMtpDense(&idx, "mtp.layers.0.mlp.shared_expert.down_proj", N_EMBD, FF_SHARED, staging, repack_dense_b4),
            .experts_gu = try self.loadMtpMoe(&idx, "mtp.layers.0.mlp.experts.gate_up_proj", gu_src_w, 2 * FF_EXP, N_EMBD, staging, repack_exp_b4),
            .experts_dn = try self.loadMtpMoe(&idx, "mtp.layers.0.mlp.experts.down_proj", dn_src_w, N_EMBD, FF_EXP, staging, repack_exp_b4),
            .final_mixer = try self.loadMtpHc(&idx, "mtp.hyper_connection_mixer", false, staging, repack_dense_b4),
        };
        const gu_w = self.w.experts_gu.width;
        const dn_w = self.w.experts_dn.width;

        // Build 100 KiB mapped Tier-0 draft vocabulary (`TIER0_BASE = 24576` base BPE merges +
        // `DRAFT_CTX_ROWS = 1024` dynamic prompt/completion context slots -> 0 extra `lm_head` weight VRAM!).
        {
            const map_bytes = alignUp(TIER0_MAP * @sizeOf(i32), 256);
            var dv_buf = try qs.Buffer.allocDomainWithHoldContext(exec.dev, map_bytes, .device_local, exec.hc);
            errdefer dv_buf.deinit();
            const dv_addr = try cuda.bufferDeviceAddress(dv_buf);
            const init_ids = try alloc.alloc(i32, TIER0_MAP);
            defer alloc.free(init_ids);
            for (0..TIER0_BASE) |i| init_ids[i] = @intCast(i);
            @memset(init_ids[TIER0_BASE..TIER0_MAP], -1);
            try cuda.copyH2DAsync(exec.stream, dv_buf, 0, std.mem.sliceAsBytes(init_ids));
            try cuda.streamSynchronize(exec.stream);
            const in_sub = try alloc.alloc(u8, N_VOCAB);
            @memset(in_sub[0..TIER0_BASE], 1);
            @memset(in_sub[TIER0_BASE..N_VOCAB], 0);
            self.dvocab_buf = dv_buf;
            self.dvocab_addr = dv_addr;
            self.in_sub = in_sub;
            self.n_xused = 0;
            self.total_vram_bytes += map_bytes;
        }

        const w_vram = exec.total_vram_bytes - vram_before;
        self.total_vram_bytes += w_vram;

        if (cond_graph.CondGraphRunner.init(alloc, exec.dev) catch null) |cr_init| {
            var cr = cr_init;
            if (exec.registerMtpCondKernels(&cr)) |_| {
                self.cond_runner = cr;
            } else |err| {
                std.log.warn("qwen4 cuda-hint mtp: cond kernel registration failed ({s}); using per-step graphs", .{@errorName(err)});
                cr.deinit();
            }
        }

        std.log.info(
            "qwen4 cuda-hint mtp: loaded native HINT8 MTP drafter (exp_gu={s} exp_dn={s} window={d} ring={d} tier0={d}+{d} cond={} vram={d:.1} MiB)",
            .{ @tagName(gu_w), @tagName(dn_w), window, ring_cells, TIER0_BASE, DRAFT_CTX_ROWS, self.cond_runner != null, @as(f64, @floatFromInt(self.total_vram_bytes)) / (1024.0 * 1024.0) },
        );
        self.warmDraftGraphs() catch {};
        return self;
    }

    fn uploadToTempAndRepackB4(
        self: *HintMtpDrafter,
        idx: *const ckpt.CheckpointIndex,
        w_name: []const u8,
        total_elems: usize,
        staging: []u8,
    ) !struct { codes: u64, mscales: u64 } {
        const rec = idx.get(w_name) orelse return error.MissingRequiredWeight;
        if (@as(usize, @intCast(rec.entry.byteLen())) != total_elems) return error.InvalidShape;

        const src_alloc = alignUp(total_elems, 256);
        var tmp_src = try qs.Buffer.allocDomainWithHoldContext(self.exec.dev, src_alloc, .device_local, self.exec.hc);
        defer tmp_src.deinit();
        const tmp_src_addr = try cuda.bufferDeviceAddress(tmp_src);

        var off: usize = 0;
        while (off < total_elems) {
            const chunk = @min(staging.len, total_elems - off);
            try idx.readShard(rec.shard_index, rec.file_offset + off, staging[0..chunk]);
            try cuda.copyH2DAsync(self.exec.stream, tmp_src, off, staging[0..chunk]);
            try cuda.streamSynchronize(self.exec.stream);
            off += chunk;
        }

        const c_bytes = alignUp(total_elems / 2, 256);
        const m_bytes = alignUp(total_elems / 16, 256);
        var dst_c = try qs.Buffer.allocDomainWithHoldContext(self.exec.dev, c_bytes, .device_local, self.exec.hc);
        errdefer dst_c.deinit();
        var dst_m = try qs.Buffer.allocDomainWithHoldContext(self.exec.dev, m_bytes, .device_local, self.exec.hc);
        errdefer dst_m.deinit();
        const dst_c_addr = try cuda.bufferDeviceAddress(dst_c);
        const dst_m_addr = try cuda.bufferDeviceAddress(dst_m);

        try self.exec.repackB8ToB4(tmp_src_addr, dst_c_addr, dst_m_addr, total_elems, dst_c);
        try self.weight_bufs.append(self.alloc, dst_c);
        try self.weight_bufs.append(self.alloc, dst_m);
        self.total_vram_bytes += c_bytes + m_bytes;
        return .{ .codes = dst_c_addr, .mscales = dst_m_addr };
    }

    fn loadMtpDense(
        self: *HintMtpDrafter,
        idx: *const ckpt.CheckpointIndex,
        base: []const u8,
        expected_n: i32,
        expected_k: i32,
        staging: []u8,
        repack_b4: bool,
    ) !hint_exec.DenseWeight {
        if (!repack_b4) return self.exec.loadDenseWeight(idx, base, expected_n, expected_k, staging);
        var wb: [320]u8 = undefined;
        var sb: [320]u8 = undefined;
        const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return error.MissingRequiredWeight;
        const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingRequiredWeight;
        const w_rec = idx.get(w_name) orelse return error.MissingRequiredWeight;
        const width = try hint_exec.checkedDenseWidth(w_rec.entry.ndim, &w_rec.entry.shape, expected_n, expected_k);
        if (width != .b8) return self.exec.loadDenseWeight(idx, base, expected_n, expected_k, staging);

        const n_u: usize = @intCast(expected_n);
        const k_u: usize = @intCast(expected_k);
        const nb: usize = k_u / 256;
        const rep = try self.uploadToTempAndRepackB4(idx, w_name, n_u * k_u, staging);
        const scales_addr = try self.exec.allocAndUploadChecked(idx, s_name, n_u * nb * @sizeOf(f32), staging);
        return .{
            .width = .b4,
            .n_out = expected_n,
            .k_in = expected_k,
            .codes = rep.codes,
            .mscales = rep.mscales,
            .scales = scales_addr,
        };
    }

    fn loadMtpHc(
        self: *HintMtpDrafter,
        idx: *const ckpt.CheckpointIndex,
        base: []const u8,
        has_inject: bool,
        staging: []u8,
        repack_b4: bool,
    ) !hint_exec.HcBlock {
        if (!repack_b4) return self.exec.loadHcBlock(idx, base, has_inject, staging);
        var nb: [320]u8 = undefined;
        const norm_name = std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base}) catch return error.MissingRequiredWeight;
        const norm = try self.exec.allocAndUploadChecked(idx, norm_name, HC_DIM * @sizeOf(u16), staging);
        const down_base = std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base}) catch return error.MissingRequiredWeight;
        const down = try self.loadMtpDense(idx, down_base, HC_LR, HC_DIM, staging, true);
        const up_base = std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base}) catch return error.MissingRequiredWeight;
        const up = try self.loadMtpDense(idx, up_base, HC_DIM, HC_LR, staging, true);
        const inj: u64 = if (has_inject) blk: {
            const inj_name = std.fmt.bufPrint(&nb, "{s}.block_inject_weight.weight", .{base}) catch return error.MissingRequiredWeight;
            break :blk try self.exec.allocAndUploadChecked(idx, inj_name, HC * HC_DIM * @sizeOf(u16), staging);
        } else 0;
        return .{ .norm = norm, .down = down, .up = up, .inject = inj };
    }

    fn loadMtpMoe(
        self: *HintMtpDrafter,
        idx: *const ckpt.CheckpointIndex,
        base: []const u8,
        src_w: hint_exec.MoeWidth,
        n_out: i32,
        k_in: i32,
        staging: []u8,
        repack_b4: bool,
    ) !hint_exec.MoeWeight {
        var wb: [320]u8 = undefined;
        var mb: [320]u8 = undefined;
        var sb: [320]u8 = undefined;
        const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return error.MissingRequiredWeight;
        const m_name = std.fmt.bufPrint(&mb, "{s}.mscales", .{base}) catch return error.MissingRequiredWeight;
        const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingRequiredWeight;
        const n_u: usize = @intCast(n_out);
        const k_u: usize = @intCast(k_in);
        const nb: usize = k_u / 256;
        const sc_bytes: usize = N_EXPERT * n_u * nb * @sizeOf(f32);
        const scales_addr = try self.exec.allocAndUploadChecked(idx, s_name, sc_bytes, staging);
        if (repack_b4 and src_w == .b8) {
            const rep = try self.uploadToTempAndRepackB4(idx, w_name, N_EXPERT * n_u * k_u, staging);
            return .{
                .width = .b4,
                .n_out = n_out,
                .k_in = k_in,
                .codes = rep.codes,
                .mscales = rep.mscales,
                .scales = scales_addr,
            };
        }
        const code_bytes: usize = N_EXPERT * n_u * nb * src_w.codeBytesPerBlock();
        const ms_bytes: usize = N_EXPERT * n_u * nb * src_w.mscalesBytesPerBlock();
        return .{
            .width = src_w,
            .n_out = n_out,
            .k_in = k_in,
            .codes = try self.exec.allocAndUploadChecked(idx, w_name, code_bytes, staging),
            .mscales = if (src_w == .b8) 0 else try self.exec.allocAndUploadChecked(idx, m_name, ms_bytes, staging),
            .scales = scales_addr,
        };
    }

    pub fn warmDraftGraphs(self: *HintMtpDrafter) !void {
        if (self.cond_runner != null) {
            var cond_ok = true;
            for (1..MAX_VERIFY_T + 1) |nk| {
                if (self.cond_execs[0][nk - 1] == null) {
                    self.cond_execs[0][nk - 1] = self.captureCondGraph(nk, 0) catch |err| blk: {
                        std.log.warn("qwen4 cuda-hint mtp: conditional graph capture failed ({s}); falling back to per-step graphs", .{@errorName(err)});
                        cond_ok = false;
                        break :blk null;
                    };
                }
                if (!cond_ok) break;
            }
            if (cond_ok) return;
            if (self.cond_runner) |*cr| {
                for (&self.cond_execs) |*row| {
                    for (row) |*ex| {
                        cr.destroyExec(ex.*);
                        ex.* = null;
                    }
                }
                cr.deinit();
                self.cond_runner = null;
            }
        }
        for (1..MAX_VERIFY_T + 1) |nk| {
            if (self.round_graphs[0][nk - 1] == null) {
                self.round_graphs[0][nk - 1] = try self.captureRoundGraph(nk, 0);
            }
        }
        for (1..MAX_VERIFY_T - 1) |j| {
            if (self.chain_graphs[0][j] == null) {
                self.chain_graphs[0][j] = try self.captureChainGraph(j, 0);
            }
        }
    }

    fn preuploadGraph(self: *HintMtpDrafter, g: *const qs.ReplayGraph) !void {
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try g.replay(&enc, &.{});
        enc.end();
    }

    pub fn deinit(self: *HintMtpDrafter) void {
        const alloc = self.alloc;
        if (self.cond_runner) |*cr| {
            cr.syncIfBusy() catch {};
            for (&self.cond_execs) |*tier_g| {
                for (tier_g) |*ex| {
                    cr.destroyExec(ex.*);
                    ex.* = null;
                }
            }
            cr.deinit();
            self.cond_runner = null;
        }
        cuda.streamSynchronize(self.exec.stream) catch {};
        for (&self.round_graphs) |*tier_g| {
            for (tier_g) |*g| {
                if (g.*) |*rg| rg.deinit();
                g.* = null;
            }
        }
        for (&self.chain_graphs) |*tier_g| {
            for (tier_g) |*g| {
                if (g.*) |*cg| cg.deinit();
                g.* = null;
            }
        }
        if (self.dvocab_addr != 0) self.dvocab_buf.deinit();
        if (self.in_sub.len > 0) alloc.free(self.in_sub);
        self.step_done_ev.deinit();
        self.host_io.deinit();
        self.work_buf.deinit();
        self.ident_buf.deinit();
        self.page_table_buf.deinit();
        self.kv_buf.deinit();
        for (self.weight_bufs.items) |*b| b.deinit();
        self.weight_bufs.deinit(alloc);
        alloc.destroy(self);
    }

    pub fn reset(self: *HintMtpDrafter) !void {
        self.inflight_active = false;
        if (self.cond_runner) |*cr| try cr.syncIfBusy();
        self.tier = 0;
        self.tier1_recent = 0;
        if (self.n_xused > 0) {
            for (0..self.n_xused) |i| {
                const tok = self.xlist[i];
                if (tok >= 0 and tok < N_VOCAB) self.in_sub[@intCast(tok)] = 0;
                self.xlist[i] = -1;
            }
            try cuda.copyH2DAsync(self.exec.stream, self.dvocab_buf, TIER0_BASE * @sizeOf(i32), std.mem.sliceAsBytes(self.xlist[0..self.n_xused]));
            self.n_xused = 0;
        }
        const zero_tmp = try self.alloc.alloc(u8, 4 << 20);
        defer self.alloc.free(zero_tmp);
        @memset(zero_tmp, 0);
        var off: usize = 0;
        while (off < self.kv_buf.len) {
            const chunk = @min(zero_tmp.len, self.kv_buf.len - off);
            try cuda.copyH2DAsync(self.exec.stream, self.kv_buf, off, zero_tmp[0..chunk]);
            off += chunk;
        }
        try cuda.streamSynchronize(self.exec.stream);
    }

    inline fn wptr(self: *const HintMtpDrafter, off: usize) u64 {
        return self.work_addr + off;
    }

    inline fn hptr(self: *const HintMtpDrafter, off: usize) u64 {
        return self.host_io_addr + off;
    }

    fn spinWaitResult(self: *HintMtpDrafter, slot_ptr: *const i32) qs.Error!i32 {
        return cuda_exec.spinWaitNonNegWithEvent(slot_ptr, &self.step_done_ev);
    }

    /// Encode fused PDL MTP HC read (FP32 `r_addr` -> `mixed_addr`, `inj_addr` + optional FWHT quant) using `self.work_buf`.
    /// When `br_in != 0`, fuses `hc_write(r_addr += br_in * inj_in)` directly into `hc_write_norm_fwht_inj_bf16`!
    fn encodeMtpHcRead(
        self: *const HintMtpDrafter,
        ce: hint_exec.HintEnc,
        hc_blk: hint_exec.HcBlock,
        r_addr: u64,
        br_in: u64,
        inj_in: u64,
        mixed_addr: u64,
        inj_addr: u64,
        m: i32,
        want_fwht_bm: bool,
        want_fwht_rm: bool,
    ) !void {
        const d_nf = self.wptr(self.wo.n_flat);
        const d_xq = self.wptr(self.wo.x_q);
        const d_xs = self.wptr(self.wo.x_s_bm);
        const d_xs_rm = self.wptr(self.wo.x_s_rm);
        const d_down = self.wptr(self.wo.hc_down);
        const d_up = self.wptr(self.wo.hc_up);
        const eps: f32 = RMS_EPS;
        const d1: i32 = self.exec.delta_one;
        const inv_hc: f32 = 0.25;
        const zero64: u64 = 0;

        const want_inj = (hc_blk.inject != 0 and inj_addr != 0);
        const d_inj_part: u64 = if (want_inj) self.wptr(self.wo.hc_inj_part) else 0;
        const w_inj_p: u64 = if (want_inj) hc_blk.inject else 0;

        // 1. Fused optional hc_write + RMSNorm + BF16 n_flat + in-register FWHT quant + optional w_inj partial dot (PDL!)
        try ce.bind(self.exec.kernels.hc_write_norm_fwht_inj_bf16);
        try ce.setVal(&r_addr, 0);
        try ce.setVal(&br_in, 1);
        try ce.setVal(&inj_in, 2);
        try ce.setVal(&hc_blk.norm, 3);
        try ce.setVal(&w_inj_p, 4);
        try ce.setVal(&d_nf, 5);
        try ce.setVal(&d_xq, 6);
        try ce.setVal(&d_xs, 7);
        try ce.setVal(&d_inj_part, 8);
        try ce.setVal(&m, 9);
        try ce.setVal(&eps, 10);
        try ce.setVal(&d1, 11);
        try ce.launch(.{ HC, @intCast(m), 1 }, .{ 256, 1, 1 });

        const inj_out_p: u64 = if (want_inj) inj_addr else 0;
        const use_sk8_mix = (m >= 1 and m <= 8 and !self.exec.use_wmma and
            (hc_blk.down.width == .b4 or hc_blk.down.width == .b8) and
            hc_blk.down.n_out == HC_LR and hc_blk.down.k_in == HC_DIM and
            (hc_blk.up.width == .b4 or hc_blk.up.width == .b8) and hc_blk.up.k_in == HC_LR and hc_blk.up.n_out == HC_DIM);
        if (use_sk8_mix) {
            const dn_pipe = if (hc_blk.down.width == .b4) self.exec.kernels.hc_down_imma_sk8_w4 else self.exec.kernels.hc_down_imma_sk8_w8;
            try ce.bind(dn_pipe);
            try ce.setVal(&d_xq, 0);
            try ce.setVal(&d_xs, 1);
            try ce.setVal(&hc_blk.down.codes, 2);
            try ce.setVal(&hc_blk.down.mscales, 3);
            try ce.setVal(&hc_blk.down.scales, 4);
            try ce.setVal(&d_down, 5);
            try ce.setVal(&m, 6);
            try ce.setVal(&hc_blk.down.n_out, 7);
            try ce.setVal(&hc_blk.down.k_in, 8);
            try ce.launch(.{ @intCast(@divTrunc(hc_blk.down.n_out + 15, 16)), 8, 1 }, .{ 128, 1, 1 });

            const d_mid_xq = self.exec.sptr(self.exec.o.hc_mid_xq);
            const d_mid_xs = self.exec.sptr(self.exec.o.hc_mid_xs);
            const d_sig_lut = self.exec.sptr(self.exec.o.bf16_sig_lut);
            const d_blk_cnt = self.exec.sptr(self.exec.o.hc_blk_cnt);
            try ce.bind(self.exec.kernels.hc_red_silu_fwht_sk8);
            try ce.setVal(&d_down, 0);
            try ce.setVal(&d_inj_part, 1);
            try ce.setVal(&inj_out_p, 2);
            try ce.setVal(&d_mid_xq, 3);
            try ce.setVal(&d_mid_xs, 4);
            try ce.setVal(&m, 5);
            try ce.setVal(&inv_hc, 6);
            try ce.launch(.{ @intCast(m), 1, 1 }, .{ 32, 1, 1 });

            const out_xq: u64 = if (want_fwht_bm or want_fwht_rm) d_xq else 0;
            const out_bm: u64 = if (want_fwht_bm) d_xs else 0;
            const out_rm: u64 = if (want_fwht_rm) d_xs_rm else 0;
            const up_a128 = if (hc_blk.up.width == .b4) self.exec.kernels.hc_up_mix_fwht_a128_w4 else self.exec.kernels.hc_up_mix_fwht_a128_w8;
            try ce.bind(up_a128);
            try ce.setVal(&d_mid_xq, 0);
            try ce.setVal(&d_mid_xs, 1);
            try ce.setVal(&d_nf, 2);
            try ce.setVal(&hc_blk.up.codes, 3);
            try ce.setVal(&hc_blk.up.mscales, 4);
            try ce.setVal(&hc_blk.up.scales, 5);
            try ce.setVal(&d_sig_lut, 6);
            try ce.setVal(&mixed_addr, 7);
            try ce.setVal(&out_xq, 8);
            try ce.setVal(&out_bm, 9);
            try ce.setVal(&out_rm, 10);
            try ce.setVal(&d_blk_cnt, 11);
            try ce.setVal(&m, 12);
            try ce.setVal(&inv_hc, 13);
            try ce.launch(.{ N_EMBD / 16, 1, 1 }, .{ 128, 1, 1 });
            return;
        }

        // 2. hc_down -> Wave 8 fused `hc_silu_up_{w4,w8}_bf16` (eliminates `hc_silu` launch + global `x_q/x_s`!)
        try self.exec.encodeDenseLinear(ce, d_xq, d_xs, hc_blk.down, d_down, m);

        if (m >= 1 and m <= 8 and !self.exec.use_wmma and (hc_blk.up.width == .b4 or hc_blk.up.width == .b8) and hc_blk.up.k_in == 256) {
            const pipe = if (hc_blk.up.width == .b4) self.exec.kernels.hc_silu_up_w4_bf16 else self.exec.kernels.hc_silu_up_w8_bf16;
            try ce.bind(pipe);
            try ce.setVal(&d_down, 0);
            try ce.setVal(&d_inj_part, 1);
            try ce.setVal(&inj_out_p, 2);
            try ce.setVal(&hc_blk.up.codes, 3);
            try ce.setVal(&hc_blk.up.mscales, 4);
            try ce.setVal(&hc_blk.up.scales, 5);
            try ce.setVal(&d_up, 6);
            try ce.setVal(&m, 7);
            try ce.setVal(&hc_blk.up.n_out, 8);
            try ce.setVal(&inv_hc, 9);
            try ce.launch(.{ @intCast(@divTrunc(hc_blk.up.n_out + 127, 128)), 1, 1 }, .{ 256, 1, 1 });
        } else {
            try ce.bind(self.exec.kernels.hc_silu_scale_fwht_f32);
            try ce.setVal(&d_down, 0);
            try ce.setVal(&d_xq, 1);
            try ce.setVal(&d_xs, 2);
            try ce.setVal(&d_inj_part, 3);
            try ce.setVal(&inj_out_p, 4);
            try ce.setVal(&m, 5);
            try ce.setVal(&inv_hc, 6);
            if (m <= 16) {
                try ce.launch(.{ @intCast(m), 1, 1 }, .{ 32, 1, 1 });
            } else {
                try ce.launch(.{ @intCast(@divTrunc(m + 3, 4)), 1, 1 }, .{ 32, 4, 1 });
            }
            try self.exec.encodeDenseLinearBf16(ce, d_xq, d_xs, hc_blk.up, d_up, m);
        }

        // 3. Fused HC stream mix + optional direct FWHT quant (PDL!)
        const out_xq: u64 = if (want_fwht_bm or want_fwht_rm) d_xq else 0;
        const out_bm: u64 = if (want_fwht_bm) d_xs else 0;
        const out_rm: u64 = if (want_fwht_rm) d_xs_rm else 0;
        try ce.bind(self.exec.kernels.hc_mix_fwht_bf16);
        try ce.setVal(&d_up, 0);
        try ce.setVal(&d_nf, 1);
        try ce.setVal(&mixed_addr, 2);
        try ce.setVal(&zero64, 3);
        try ce.setVal(&out_xq, 4);
        try ce.setVal(&out_bm, 5);
        try ce.setVal(&out_rm, 6);
        try ce.setVal(&m, 7);
        try ce.setVal(&inv_hc, 8);
        if (m <= 16) {
            try ce.launch(.{ N_EMBD / 256, @intCast(m), 1 }, .{ 32, 1, 1 });
        } else {
            try ce.launch(.{ N_EMBD / 256, @intCast(@divTrunc(m + 3, 4)), 1 }, .{ 32, 4, 1 });
        }
    }

    /// Encode MTP `pre_fc_norm` + `fc_embedding` + `fc_hidden` + `combine_r` for `m` rows.
    /// Wave 8: fuses `pre_fc_norm + fwht256_quant` AND overlaps `fc_embedding` (Lane 1) || `fc_hidden` (Lane 0)!
    /// Wave 10c: when `pre_hidden == true` (`m == 1`), `d_h2` was already precomputed on Lane 1 beside the
    /// previous step's `lm_head`, so only the embedding branch + `mtp_combine_r` run!
    fn encodeMtpPreLayer(
        self: *const HintMtpDrafter,
        ce: hint_exec.HintEnc,
        tok_addr: u64,
        r_prev_addr: u64,
        r_mtp_out: u64,
        m: i32,
        r_is_bf16: i32,
        pre_hidden: bool,
        rg_opt: ?*qs.ReplayGraph,
        lanes_opt: ?*std.ArrayListUnmanaged(cuda.GraphLaneSpan),
    ) !void {
        const d_e2 = self.wptr(self.wo.e2);
        const d_h2 = self.wptr(self.wo.h2);
        const h_i32: i32 = N_EMBD;
        const hc_i32: i32 = HC;
        const n_hot: i32 = @intCast(cuda_plan.EMB_HOT_ROWS);
        const eps: f32 = RMS_EPS;
        const m_hc: i32 = m * hc_i32;

        // Disjoint quantized buffers reusing `emb_norm` (for emb xq/xs) and `hid_norm` (for hid xq/xs)!
        const emb_xq = self.wptr(self.wo.emb_norm);
        const emb_xs = emb_xq + alignUp(@as(usize, @intCast(m)) * N_EMBD, 256);
        const hid_xq = self.wptr(self.wo.hid_norm);
        const hid_xs = hid_xq + alignUp(@as(usize, @intCast(m_hc)) * N_EMBD, 256);

        const zero64: u64 = 0;
        const arg_hid_xq: u64 = if (pre_hidden) zero64 else hid_xq;
        const arg_hid_xs: u64 = if (pre_hidden) zero64 else hid_xs;
        try ce.bind(self.exec.kernels.mtp_pre_fc_norm_fwht);
        try ce.setVal(&self.exec.embed_host_dev, 0);
        try ce.setVal(&self.exec.emb_hot_dev, 1);
        try ce.setVal(&tok_addr, 2);
        try ce.setVal(&r_prev_addr, 3);
        try ce.setVal(&self.w.pre_fc_norm_emb, 4);
        try ce.setVal(&self.w.pre_fc_norm_hid, 5);
        try ce.setVal(&emb_xq, 6);
        try ce.setVal(&emb_xs, 7);
        try ce.setVal(&arg_hid_xq, 8);
        try ce.setVal(&arg_hid_xs, 9);
        try ce.setVal(&m, 10);
        try ce.setVal(&n_hot, 11);
        try ce.setVal(&eps, 12);
        try ce.setVal(&self.exec.delta_one, 13);
        try ce.setVal(&r_is_bf16, 14);
        try ce.launch(.{ if (pre_hidden) @as(u32, 1) else @as(u32, 2), @intCast(m), 1 }, .{ 256, 1, 1 });

        if (pre_hidden) {
            try self.exec.encodeDenseLinear(ce, emb_xq, emb_xs, self.w.fc_embedding, d_e2, m);
        } else {
            const fc_fork: u32 = ce.cmdCount(rg_opt);
            const emb_start: u32 = fc_fork;
            try self.exec.encodeDenseLinear(ce, emb_xq, emb_xs, self.w.fc_embedding, d_e2, m);
            const emb_end: u32 = ce.cmdCount(rg_opt);
            try self.exec.encodeDenseLinear(ce, hid_xq, hid_xs, self.w.fc_hidden, d_h2, m_hc);
            if (lanes_opt) |lanes| {
                if (rg_opt != null or ce.raw_rec != null) {
                    const fc_join: u32 = ce.cmdCount(rg_opt);
                    try lanes.append(self.alloc, .{
                        .fork_before_cmd = fc_fork,
                        .start_cmd = emb_start,
                        .end_cmd = emb_end,
                        .join_before_cmd = fc_join,
                        .lane = 1,
                        .disable_pdl = false,
                    });
                }
            }
        }

        try ce.bind(self.exec.kernels.mtp_combine_r);
        try ce.setVal(&d_e2, 0);
        try ce.setVal(&d_h2, 1);
        try ce.setVal(&r_mtp_out, 2);
        try ce.setVal(&m, 3);
        try ce.setVal(&h_i32, 4);
        try ce.setVal(&hc_i32, 5);
        try ce.launch(.{ @intCast(@divTrunc(m * @as(i32, HC_DIM) + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
    }

    /// Encode full 1-token MTP decode + attention + MoE + final_mixer + shared `lm_head` + `sampler_greedy_top_prob_cluster`.
    /// Expects `r_row_addr` (`[8192] f32`), `mixed_row_addr` (`[2048] f32`), `inj_row_addr` (`[4] f32`), and
    /// `kcur`/`vcur` ALREADY appended to KV ring for `step_row_idx`.
    fn encodeMtpDraftStepTail(
        self: *const HintMtpDrafter,
        ce: hint_exec.HintEnc,
        dec: *const hint_exec.Sm120DecodeKernels,
        r_row_addr: u64,
        mixed_row_addr: u64,
        inj_row_addr: u64,
        step_row_idx: usize,
        j: usize,
        cond_handles: []const u64,
        tier: usize,
        reuse_xq: bool,
        kv_span_opt: ?cuda.GraphLaneSpan,
        rg_opt: ?*qs.ReplayGraph,
        lanes_opt: ?*std.ArrayListUnmanaged(cuda.GraphLaneSpan),
    ) !void {
        const d_xq = self.wptr(self.wo.x_q);
        const d_xs_bm = self.wptr(self.wo.x_s_bm);
        const d_xs_rm = self.wptr(self.wo.x_s_rm);
        const d_qfull = self.wptr(self.wo.qfull);
        const d_qcur = self.wptr(self.wo.qcur);
        const d_br = self.wptr(self.wo.br_out);
        const d_r_chain = self.wptr(self.wo.r_chain);
        const d_mixed = self.wptr(self.wo.mixed);
        const d_inj = self.wptr(self.wo.inj);
        const step_p = self.wptr(self.wo.step + step_row_idx * QSA_STEP_COUNT * @sizeOf(i32));
        const pos_q_p = self.wptr(self.wo.pos_q + step_row_idx * QSA_NH * @sizeOf(i32));
        const one_i32: i32 = 1;
        const h_i32: i32 = N_EMBD;
        const hc_i32: i32 = HC;

        const rope: cuda_exec.RopeArgs = .{ .theta_scale = self.exec.rope_theta_scale };

        // 1. Q projection + Q post (norm + RoPE) on Lane 0 (runs in parallel with K+V on Lane 1!)
        // When `reuse_xq` (`n_keep == 1`), `d_xq/d_xs_bm` ALREADY holds quantized `mixed_row_addr` (read-only)!
        // When `!reuse_xq` (`n_keep > 1`), quantize into disjoint `wo.hc_up` so K+V on Lane 1 can read `d_xq/d_xs_bm` safely!
        const q_xq = if (reuse_xq) d_xq else self.wptr(self.wo.hc_up);
        const q_xs = if (reuse_xq) d_xs_bm else (q_xq + 4096);
        if (!reuse_xq) {
            try self.exec.encodeFwhtQuant(ce, mixed_row_addr, q_xq, q_xs, 0, one_i32, N_EMBD);
        }
        try self.exec.encodeDenseLinear(ce, q_xq, q_xs, self.w.q_proj, d_qfull, one_i32);
        {
            const qp: cuda_exec.QsaDecQPost = .{
                .q_full = d_qfull,
                .qcur = d_qcur,
                .pos_q = pos_q_p,
                .q_norm = self.w.q_norm_f32,
                .q_idx = 0,
                .pos_i = 0,
                .idx_q_norm = 0,
                .eps = RMS_EPS,
                .rot = 0,
                .part = 1,
            };
            const n_head: i32 = QSA_NH;
            const idx_heads: i32 = 0;
            try ce.bind(dec.qsa_q_post);
            try ce.setVal(&qp, 0);
            try ce.setVal(&one_i32, 1);
            try ce.setVal(&n_head, 2);
            try ce.setVal(&idx_heads, 3);
            try ce.setVal(&rope, 4);
            try ce.launch(.{ QSA_NH, 1, 1 }, .{ 256, 1, 1 });
        }

        // Join deferred K+V Lane 1 before dense attention reads the updated KV ring!
        if (kv_span_opt) |kv_in| {
            if (lanes_opt) |lanes| {
                if (rg_opt != null or ce.raw_rec != null) {
                    var kv_sp = kv_in;
                    kv_sp.join_before_cmd = ce.cmdCount(rg_opt);
                    try lanes.append(self.alloc, kv_sp);
                }
            }
        }

        // 2. Dense Sliding-Window Draft Attention (`window_ids` + `draft_attn_chunk` + `draft_merge`)
        if (self.window > 0) {
            const win_i32: i32 = @intCast(self.window);
            const cap_i64: i64 = @intCast(self.cap);
            try ce.bind(dec.window_ids);
            try ce.setVal(&step_p, 0);
            try ce.setVal(&win_i32, 1);
            try ce.setVal(&self.ident_addr, 2);
            try ce.setVal(&cap_i64, 3);
            try ce.launch(.{ 8, 1, 1 }, .{ 256, 1, 1 });
        }
        {
            const aa: cuda_exec.AttnArgs = .{
                .q = d_qcur,
                .p = .{
                    .k_q = self.kv_k_q,
                    .v_q = self.kv_v_q,
                    .k_scale = self.kv_k_s,
                    .v_scale = self.kv_v_s,
                    .page_table = self.page_table_addr,
                },
                .ids = self.ident_addr,
                .steps = step_p,
                .n_kv_heads = QSA_NKV,
                .page_size = QSA_PAGE_SIZE,
                .n_chunks = @intCast(self.n_draft_chunks),
                .cap = @intCast(self.cap),
                .chunk = 0,
                .stride = @intCast(self.attn_scratch_stride),
                .scale = QSA_ATTN_SCALE,
                .scratch = self.wptr(self.wo.attn_scratch),
                .attn = self.wptr(self.wo.attn_o),
                .q_full = d_qfull,
                .attn_gated = self.wptr(self.wo.attn_gated),
                .xq = d_xq,
                .n_rows = 1,
                .rot = 0,
            };
            try ce.bind(dec.draft_attn_chunk);
            try ce.setVal(&aa, 0);
            try ce.setShared(DRAFT_ATTN_SMEM);
            try ce.launch(.{ @intCast(self.n_draft_chunks), QSA_NKV, 1 }, .{ 256, 1, 1 });

            // Wave 12e: Fused QSA draft merge + gate + H256 FWHT quant (eliminates MTP `fwht256_quant` launches!)
            const merge_smem = 2 * self.n_draft_chunks * @sizeOf(f32);
            try ce.bind(self.exec.kernels.qsa_draft_merge_fwht);
            try ce.setVal(&aa.scratch, 0);
            try ce.setVal(&aa.steps, 1);
            try ce.setVal(&aa.q_full, 2);
            try ce.setVal(&d_xq, 3);
            try ce.setVal(&d_xs_bm, 4);
            try ce.setVal(&aa.n_kv_heads, 5);
            try ce.setVal(&aa.n_chunks, 6);
            try ce.setVal(&aa.stride, 7);
            try ce.setVal(&one_i32, 8);
            try ce.setShared(merge_smem);
            try ce.launch(.{ QSA_NH, 1, 1 }, .{ 256, 1, 1 });
        }

        // 3. o_proj -> `d_br` (`d_xq/d_xs_bm` already produced by fused `qsa_draft_merge_fwht`!)
        try self.exec.encodeDenseLinear(ce, d_xq, d_xs_bm, self.w.o_proj, d_br, one_i32);

        // 4+5. Fused residual write (`r_row_addr` + `d_br * inj_row_addr` -> `d_r_chain`) + MLP HC read -> `d_mixed` + `d_xq/d_xs_bm/d_xs_rm`
        if (r_row_addr != d_r_chain) {
            const stage_r: cuda_exec.MtpStageArgs = .{
                .ns = 0,
                .fdst = d_r_chain,
                .fsrc = r_row_addr,
                .n4 = HC_DIM / 4,
            };
            try ce.bind(dec.mtp_stage);
            try ce.setVal(&stage_r, 0);
            try ce.launch(.{ 8, 1, 1 }, .{ 256, 1, 1 });
        }
        try self.encodeMtpHcRead(ce, self.w.mlp_hc, d_r_chain, d_br, inj_row_addr, d_mixed, d_inj, one_i32, true, true);

        // 6. Router + MoE (grouped GEMV) + Shared Expert + Combine -> `d_br`
        {
            const d_rl = self.wptr(self.wo.router_logits);
            const d_sg = self.wptr(self.wo.sg_logit);
            const d_ewts = self.wptr(self.wo.exp_wts);
            const d_u_exp = self.wptr(self.wo.u_exp);
            const d_u_off = self.wptr(self.wo.u_off);
            const d_u_pair = self.wptr(self.wo.u_pair);
            const d_u_cnt = self.wptr(self.wo.u_count);
            const d_sh_g = self.wptr(self.wo.sh_gate);
            const d_sh_u = self.wptr(self.wo.sh_up);
            const d_sh_d = self.wptr(self.wo.sh_down);
            const d_mgu = self.wptr(self.wo.moe_gu);
            const d_mdn = self.wptr(self.wo.moe_dn);
            const kt_i32: i32 = K_USED;

            // 2-lane overlap inside MTP MoE: run Router + TopK8 uncontested first, then fork Lane 1 Shared Expert
            // behind routed experts so 1024-CTA `shared_gate+up` never starves 1-CTA `topk8_group`!
            const d_sh_xq = self.wptr(self.wo.hc_up);
            const d_sh_xs = d_sh_xq + 4096;
            const d_rt_xq = d_sh_xq + 8192;
            const d_rt_xs = d_sh_xq + 40960;

            try self.exec.encodeBf16RouterSg(ce, d_mixed, self.w.router_w, self.w.shared_gate_w, d_rl, d_sg, one_i32, N_EXPERT, N_EMBD);

            try ce.bind(self.exec.kernels.moe_router_topk8_group);
            try ce.setVal(&d_rl, 0);
            try ce.setVal(&d_ewts, 1);
            try ce.setVal(&d_u_exp, 2);
            try ce.setVal(&d_u_off, 3);
            try ce.setVal(&d_u_pair, 4);
            try ce.setVal(&d_u_cnt, 5);
            try ce.setVal(&one_i32, 6);
            try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            const moe_fork: u32 = ce.cmdCount(rg_opt);

            {
                const gu_n: i32 = 2 * FF_EXP;
                const gu_k: i32 = N_EMBD;
                const sh3: i32 = 3;
                const nb_gu: i32 = N_EMBD / 256;
                const use_coal_w4 = (!self.exec.use_wmma and self.w.experts_gu.width == .b4);
                try ce.bind(if (use_coal_w4) self.exec.kernels.moe_coal_w4_k2048 else self.exec.kernels.moe_gemv_grouped[@backingInt(self.w.experts_gu.width)]);
                try ce.setVal(&d_xq, 0);
                try ce.setVal(&d_xs_rm, 1);
                try ce.setVal(&self.w.experts_gu.codes, 2);
                try ce.setVal(&self.w.experts_gu.mscales, 3);
                try ce.setVal(&self.w.experts_gu.scales, 4);
                try ce.setVal(&d_u_exp, 5);
                try ce.setVal(&d_u_off, 6);
                try ce.setVal(&d_u_pair, 7);
                try ce.setVal(&d_u_cnt, 8);
                try ce.setVal(&d_mgu, 9);
                try ce.setVal(&gu_n, 10);
                try ce.setVal(&gu_k, 11);
                try ce.setVal(&sh3, 12);
                try ce.setVal(&nb_gu, 13);
                try ce.setVal(&one_i32, 14);
                if (use_coal_w4) {
                    try ce.launch(.{ K_USED, (2 * FF_EXP + 15) / 16, 1 }, .{ 256, 1, 1 });
                } else {
                    try ce.launch(.{ (2 * FF_EXP + 7) / 8, K_USED, 1 }, .{ 256, 1, 1 });
                }
            }
            {
                const ff_i32: i32 = FF_EXP;
                const zero64: u64 = 0;
                try ce.bind(self.exec.kernels.swiglu_fwht_quant);
                try ce.setVal(&d_mgu, 0);
                try ce.setVal(&zero64, 1);
                try ce.setVal(&d_rt_xq, 2);
                try ce.setVal(&zero64, 3);
                try ce.setVal(&d_rt_xs, 4);
                try ce.setVal(&kt_i32, 5);
                try ce.setVal(&ff_i32, 6);
                try ce.launch(.{ FF_EXP / 256, 2, 1 }, .{ 32, 4, 1 });
            }
            {
                const dn_n: i32 = N_EMBD;
                const dn_k: i32 = FF_EXP;
                const sh0: i32 = 0;
                const nb_dn: i32 = FF_EXP / 256;
                const use_coal_w4 = (!self.exec.use_wmma and self.w.experts_dn.width == .b4);
                try ce.bind(if (use_coal_w4) self.exec.kernels.moe_coal_w4_k512 else self.exec.kernels.moe_gemv_grouped[@backingInt(self.w.experts_dn.width)]);
                try ce.setVal(&d_rt_xq, 0);
                try ce.setVal(&d_rt_xs, 1);
                try ce.setVal(&self.w.experts_dn.codes, 2);
                try ce.setVal(&self.w.experts_dn.mscales, 3);
                try ce.setVal(&self.w.experts_dn.scales, 4);
                try ce.setVal(&d_u_exp, 5);
                try ce.setVal(&d_u_off, 6);
                try ce.setVal(&d_u_pair, 7);
                try ce.setVal(&d_u_cnt, 8);
                try ce.setVal(&d_mdn, 9);
                try ce.setVal(&dn_n, 10);
                try ce.setVal(&dn_k, 11);
                try ce.setVal(&sh0, 12);
                try ce.setVal(&nb_dn, 13);
                try ce.setVal(&one_i32, 14);
                if (use_coal_w4) {
                    try ce.launch(.{ K_USED, (N_EMBD + 15) / 16, 1 }, .{ 256, 1, 1 });
                } else {
                    try ce.launch(.{ (N_EMBD + 7) / 8, K_USED, 1 }, .{ 256, 1, 1 });
                }
            }

            // Lane 1: Entire shared expert (`gate+up` -> `swiglu` -> `shared_down`)
            const sh_start: u32 = ce.cmdCount(rg_opt);
            try self.exec.encodeDenseLinearDualSmallN(ce, d_xq, d_xs_bm, self.w.shared_gate, d_sh_g, self.w.shared_up, d_sh_u, one_i32);
            {
                const sh_ff: i32 = FF_SHARED;
                const zero64: u64 = 0;
                try ce.bind(self.exec.kernels.swiglu_fwht_quant);
                try ce.setVal(&d_sh_g, 0);
                try ce.setVal(&d_sh_u, 1);
                try ce.setVal(&d_sh_xq, 2);
                try ce.setVal(&d_sh_xs, 3);
                try ce.setVal(&zero64, 4);
                try ce.setVal(&one_i32, 5);
                try ce.setVal(&sh_ff, 6);
                try ce.launch(.{ FF_SHARED / 256, 1, 1 }, .{ 32, 4, 1 });
            }
            try self.exec.encodeDenseLinear(ce, d_sh_xq, d_sh_xs, self.w.shared_down, d_sh_d, one_i32);
            if (lanes_opt) |lanes| {
                if (rg_opt != null or ce.raw_rec != null) {
                    const sh_end: u32 = ce.cmdCount(rg_opt);
                    try lanes.append(self.alloc, .{
                        .fork_before_cmd = moe_fork,
                        .start_cmd = sh_start,
                        .end_cmd = sh_end,
                        .join_before_cmd = sh_end,
                        .lane = 1,
                        .disable_pdl = false,
                    });
                }
            }

            try ce.bind(self.exec.kernels.moe_combine);
            try ce.setVal(&d_mdn, 0);
            try ce.setVal(&d_ewts, 1);
            try ce.setVal(&d_sh_d, 2);
            try ce.setVal(&d_sg, 3);
            try ce.setVal(&d_br, 4);
            try ce.setVal(&one_i32, 5);
            try ce.setVal(&h_i32, 6);
            try ce.setVal(&kt_i32, 7);
            try ce.launch(.{ N_EMBD / 256, 1, 1 }, .{ 256, 1, 1 });
        }

        // 7. Residual write into `d_r_chain` (input to next chain step `j + 1`!)
        try ce.bind(self.exec.kernels.hc_write);
        try ce.setVal(&d_r_chain, 0);
        try ce.setVal(&d_br, 1);
        try ce.setVal(&d_inj, 2);
        try ce.setVal(&one_i32, 3);
        try ce.setVal(&h_i32, 4);
        try ce.setVal(&hc_i32, 5);
        try ce.launch(.{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });

        // 8. Wave 10c: On steps `j < MAX_VERIFY_T - 2`, precompute next step's hidden branch (`pre_fc_norm_hid + fc_hidden -> d_h2`)
        //    on Lane 1 concurrently with `final_mixer + lm_head + sampler` on Lane 0 (`wo.hid_norm` & `wo.h2` are 100% disjoint!).
        const pre_next = (j + 1 < MAX_VERIFY_T - 1);
        const head_fork: u32 = ce.cmdCount(rg_opt);
        var nh_start: u32 = 0;
        var nh_end: u32 = 0;
        if (pre_next) {
            nh_start = head_fork;
            const hid_xq = self.wptr(self.wo.hid_norm);
            const hid_xs = hid_xq + alignUp(@as(usize, HC) * N_EMBD, 256);
            const d_h2 = self.wptr(self.wo.h2);
            const zero64: u64 = 0;
            const zero_i32: i32 = 0;
            const n_hot: i32 = @intCast(cuda_plan.EMB_HOT_ROWS);
            const eps: f32 = RMS_EPS;
            try ce.bind(self.exec.kernels.mtp_pre_fc_norm_fwht);
            try ce.setVal(&self.exec.embed_host_dev, 0);
            try ce.setVal(&self.exec.emb_hot_dev, 1);
            try ce.setVal(&zero64, 2);
            try ce.setVal(&d_r_chain, 3);
            try ce.setVal(&self.w.pre_fc_norm_emb, 4);
            try ce.setVal(&self.w.pre_fc_norm_hid, 5);
            try ce.setVal(&zero64, 6); // emb_xq == nullptr => hidden-only!
            try ce.setVal(&zero64, 7);
            try ce.setVal(&hid_xq, 8);
            try ce.setVal(&hid_xs, 9);
            try ce.setVal(&one_i32, 10);
            try ce.setVal(&n_hot, 11);
            try ce.setVal(&eps, 12);
            try ce.setVal(&self.exec.delta_one, 13);
            try ce.setVal(&zero_i32, 14);
            try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            try self.exec.encodeDenseLinear(ce, hid_xq, hid_xs, self.w.fc_hidden, d_h2, hc_i32);
            nh_end = ce.cmdCount(rg_opt);
        }

        // Final mixer -> Tier-0 (24.5K+1K mapped shortlist) or Tier-1 (248K full) `lm_head`
        // -> `sampler_greedy_top_prob_cluster` -> `mtp_step_end` (host publish + __threadfence_system + conditional handle)
        try self.encodeMtpHcRead(ce, self.w.final_mixer, d_r_chain, 0, 0, d_mixed, 0, one_i32, true, false);
        const d_logits = self.wptr(self.wo.logits);
        const d_oid = self.wptr(self.wo.out_id_dev);
        const d_oprob = self.wptr(self.wo.out_prob_dev);
        if (self.exec.use_draft_lmhead_1b and self.exec.lm_head_1b_bits != 0) {
            try self.exec.encodeLmHead1bMtp(
                ce,
                d_xq,
                d_xs_bm,
                d_logits,
                self.dvocab_addr,
                tier,
                @intCast(TIER0_BASE),
                @intCast(TIER0_MAP),
                d_oid,
                d_oprob,
            );
        } else if (tier == 0) {
            const nv_i32: i32 = @intCast(TIER0_MAP);
            try self.exec.encodeDenseLinearMapped(ce, d_xq, d_xs_bm, self.exec.lm_head, self.dvocab_addr, d_logits, nv_i32);
            try ce.bind(dec.sampler_greedy_top_prob);
            try ce.setVal(&d_logits, 0);
            try ce.setVal(&nv_i32, 1);
            try ce.setVal(&self.dvocab_addr, 2);
            try ce.setVal(&d_oid, 3);
            try ce.setVal(&d_oprob, 4);
            try ce.launch(.{ 8, 1, 1 }, .{ 1024, 1, 1 });
        } else {
            try self.exec.encodeDenseLinear(ce, d_xq, d_xs_bm, self.exec.lm_head, d_logits, one_i32);
            const nv_i32: i32 = self.exec.lm_head.n_out;
            const zero64: u64 = 0;
            try ce.bind(dec.sampler_greedy_top_prob);
            try ce.setVal(&d_logits, 0);
            try ce.setVal(&nv_i32, 1);
            try ce.setVal(&zero64, 2);
            try ce.setVal(&d_oid, 3);
            try ce.setVal(&d_oprob, 4);
            try ce.launch(.{ 8, 1, 1 }, .{ 1024, 1, 1 });
        }
        if (pre_next) {
            if (lanes_opt) |lanes| {
                if (rg_opt != null or ce.raw_rec != null) {
                    try lanes.append(self.alloc, .{
                        .fork_before_cmd = head_fork,
                        .start_cmd = nh_start,
                        .end_cmd = nh_end,
                        .join_before_cmd = ce.cmdCount(rg_opt),
                        .lane = 1,
                        .disable_pdl = false,
                    });
                }
            }
        }
        {
            const row_zero = self.wptr(self.wo.row) + 4; // row[1] == 0
            const tok_dst = self.wptr(self.wo.tok_chain);
            const m_out = self.hptr(self.hio_out_ids);
            const j_i32: i32 = @intCast(j);
            const m_prob = self.hptr(self.hio_out_probs);
            var cond: StepEndCond = .{};
            const n_c: usize = @min(cond_handles.len, cond.h.len);
            for (0..n_c) |k| cond.h[k] = cond_handles[k];
            const n_cond: i32 = @intCast(n_c);
            const th_bits: u64 = if (n_c > 0) self.wptr(self.wo.row) + 12 else 0; // &row[3]
            const hist: u64 = if (n_c > 0) m_prob else 0;

            try ce.bind(dec.mtp_step_end);
            try ce.setVal(&d_oid, 0);
            try ce.setVal(&row_zero, 1);
            try ce.setVal(&tok_dst, 2);
            try ce.setVal(&m_out, 3);
            try ce.setVal(&j_i32, 4);
            try ce.setVal(&d_oprob, 5);
            try ce.setVal(&m_prob, 6);
            try ce.setVal(&cond, 7);
            try ce.setVal(&n_cond, 8);
            try ce.setVal(&th_bits, 9);
            try ce.setVal(&hist, 10);
            try ce.launch(.{ 1, 1, 1 }, .{ 1, 1, 1 });
        }
    }

    fn encodeRoundBody(
        self: *HintMtpDrafter,
        ce: hint_exec.HintEnc,
        dec: *const hint_exec.Sm120DecodeKernels,
        n_keep: usize,
        tier: usize,
        cond_handles: []const u64,
        g_opt: ?*qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
    ) !void {
        const nk_i32: i32 = @intCast(n_keep);
        const nk_u32: u32 = @intCast(n_keep);

        // 0. Stage pinned host headers + copy `n_keep` accepted main residual rows `exec.lastResidualAddr() -> wo.r_in`
        {
            const n4: usize = (n_keep * HC_DIM) / 4;
            var stage: cuda_exec.MtpStageArgs = .{
                .ns = 1,
                .fdst = self.wptr(self.wo.r_in),
                .fsrc = self.exec.lastResidualAddr(),
                .n4 = @intCast(n4),
            };
            stage.s[0] = .{
                .dst = self.wptr(self.wo.stage_base),
                .src = self.host_io_addr,
                .n = @intCast(self.wo.stage_bytes / 4),
            };
            const fb: u32 = @intCast(@min((n4 + 255) / 256, 30));
            try ce.bind(dec.mtp_stage);
            try ce.setVal(&stage, 0);
            try ce.launch(.{ 1 + @max(fb, 1), 1, 1 }, .{ 256, 1, 1 });
        }

        // 1. Pre-layer (`n_keep` rows) + attn HC read (`n_keep` rows) + K/V projection + `qsa_kv_post` (`n_keep` rows)
        const d_rm = self.wptr(self.wo.r_mtp);
        const d_mixed = self.wptr(self.wo.mixed);
        const d_inj = self.wptr(self.wo.inj);
        const d_xq = self.wptr(self.wo.x_q);
        const d_xs_bm = self.wptr(self.wo.x_s_bm);
        const d_kcur = self.wptr(self.wo.kcur);
        const d_vcur = self.wptr(self.wo.vcur);

        try self.encodeMtpPreLayer(ce, self.wptr(self.wo.tok), self.wptr(self.wo.r_in), d_rm, nk_i32, 0, false, g_opt, lanes);
        try self.encodeMtpHcRead(ce, self.w.attn_hc, d_rm, 0, 0, d_mixed, d_inj, nk_i32, true, false);
        const kv_start: u32 = ce.cmdCount(g_opt);
        try self.exec.encodeDenseLinearDualSmallN(ce, d_xq, d_xs_bm, self.w.k_proj, d_kcur, self.w.v_proj, d_vcur, nk_i32);

        {
            const rope: cuda_exec.RopeArgs = .{ .theta_scale = self.exec.rope_theta_scale };
            const kp: cuda_exec.QsaDecKvPost = .{
                .kcur = d_kcur,
                .vcur = d_vcur,
                .pos_k = self.wptr(self.wo.pos_k),
                .pos_stride = 0,
                .k_norm = self.w.k_norm_f32,
                .steps = self.wptr(self.wo.step),
                .k_q = self.kv_k_q,
                .v_q = self.kv_v_q,
                .k_scale = self.kv_k_s,
                .v_scale = self.kv_v_s,
                .page_table = self.page_table_addr,
                .idx_raw = 0,
                .idx_k_norm = 0,
                .tail = 0,
                .dead = 0,
                .pooled = 0,
                .block_pos = 0,
                .tail_snap = 0,
                .max_cells = @intCast(self.exec.max_ctx),
                .pooled_stride = 0,
                .eps = RMS_EPS,
                .part = 1,
            };
            const n_kv: i32 = QSA_NKV;
            const pg: i32 = QSA_PAGE_SIZE;
            try ce.bind(dec.qsa_kv_post);
            try ce.setVal(&kp, 0);
            try ce.setVal(&nk_i32, 1);
            try ce.setVal(&n_kv, 2);
            try ce.setVal(&pg, 3);
            try ce.setVal(&rope, 4);
            try ce.launch(.{ nk_u32 * @as(u32, QSA_NKV), 1, 1 }, .{ 256, 1, 1 });
        }
        const kv_end: u32 = ce.cmdCount(g_opt);
        const kv_span: cuda.GraphLaneSpan = .{
            .fork_before_cmd = kv_start,
            .start_cmd = kv_start,
            .end_cmd = kv_end,
            .join_before_cmd = kv_end,
            .lane = 1,
            .disable_pdl = false,
        };

        // 2. Draft step 0 from row `last = n_keep - 1` (Q overlaps K+V on Lane 1!)
        const last = n_keep - 1;
        try self.encodeMtpDraftStepTail(
            ce,
            dec,
            d_rm + last * HC_DIM * @sizeOf(f32),
            d_mixed + last * N_EMBD * @sizeOf(f32),
            d_inj + last * HC * @sizeOf(f32),
            last,
            0,
            cond_handles,
            tier,
            n_keep == 1,
            kv_span,
            g_opt,
            lanes,
        );
    }

    fn encodeChainStepBody(
        self: *HintMtpDrafter,
        ce: hint_exec.HintEnc,
        dec: *const hint_exec.Sm120DecodeKernels,
        j: usize,
        tier: usize,
        cond_handles: []const u64,
        g_opt: ?*qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
    ) !void {
        const row_idx: usize = MAX_VERIFY_T + j - 1;
        const one_i32: i32 = 1;
        const d_r_chain = self.wptr(self.wo.r_chain);
        const d_mixed = self.wptr(self.wo.mixed);
        const d_inj = self.wptr(self.wo.inj);
        const d_xq = self.wptr(self.wo.x_q);
        const d_xs_bm = self.wptr(self.wo.x_s_bm);
        const d_kcur = self.wptr(self.wo.kcur);
        const d_vcur = self.wptr(self.wo.vcur);
        const prev_tok_addr = self.wptr(self.wo.tok_chain);

        // 1. Pre-layer (`1` row: `r_chain` + `tok_chain`, `pre_hidden=true` since step `j-1` precomputed `d_h2` beside `lm_head`!)
        try self.encodeMtpPreLayer(ce, prev_tok_addr, d_r_chain, d_r_chain, one_i32, 0, true, g_opt, lanes);
        try self.encodeMtpHcRead(ce, self.w.attn_hc, d_r_chain, 0, 0, d_mixed, d_inj, one_i32, true, false);
        const kv_start: u32 = ce.cmdCount(g_opt);
        try self.exec.encodeDenseLinearDualSmallN(ce, d_xq, d_xs_bm, self.w.k_proj, d_kcur, self.w.v_proj, d_vcur, one_i32);

        {
            const rope: cuda_exec.RopeArgs = .{ .theta_scale = self.exec.rope_theta_scale };
            const kp: cuda_exec.QsaDecKvPost = .{
                .kcur = d_kcur,
                .vcur = d_vcur,
                .pos_k = self.wptr(self.wo.pos_k + row_idx * QSA_NKV * @sizeOf(i32)),
                .pos_stride = 0,
                .k_norm = self.w.k_norm_f32,
                .steps = self.wptr(self.wo.step + row_idx * QSA_STEP_COUNT * @sizeOf(i32)),
                .k_q = self.kv_k_q,
                .v_q = self.kv_v_q,
                .k_scale = self.kv_k_s,
                .v_scale = self.kv_v_s,
                .page_table = self.page_table_addr,
                .idx_raw = 0,
                .idx_k_norm = 0,
                .tail = 0,
                .dead = 0,
                .pooled = 0,
                .block_pos = 0,
                .tail_snap = 0,
                .max_cells = @intCast(self.exec.max_ctx),
                .pooled_stride = 0,
                .eps = RMS_EPS,
                .part = 1,
            };
            const n_kv: i32 = QSA_NKV;
            const pg: i32 = QSA_PAGE_SIZE;
            try ce.bind(dec.qsa_kv_post);
            try ce.setVal(&kp, 0);
            try ce.setVal(&one_i32, 1);
            try ce.setVal(&n_kv, 2);
            try ce.setVal(&pg, 3);
            try ce.setVal(&rope, 4);
            try ce.launch(.{ QSA_NKV, 1, 1 }, .{ 256, 1, 1 });
        }
        const kv_end: u32 = ce.cmdCount(g_opt);
        const kv_span: cuda.GraphLaneSpan = .{
            .fork_before_cmd = kv_start,
            .start_cmd = kv_start,
            .end_cmd = kv_end,
            .join_before_cmd = kv_end,
            .lane = 1,
            .disable_pdl = false,
        };

        try self.encodeMtpDraftStepTail(
            ce,
            dec,
            d_r_chain,
            d_mixed,
            d_inj,
            row_idx,
            j,
            cond_handles,
            tier,
            true,
            kv_span,
            g_opt,
            lanes,
        );
    }

    fn captureCondGraph(self: *HintMtpDrafter, n_keep: usize, tier: usize) !cond_graph.CUgraphExec {
        const cr = &(self.cond_runner orelse return error.UnsupportedOperation);
        const sk = &(self.exec.sm120_attn orelse return error.UnsupportedBackend);
        const dec = &(sk.dec orelse return error.UnsupportedBackend);
        const validated = try hint_exec.validateHintStepContract(self.work_buf.raw, self.work_buf.len, self.wo.total);
        const Ctx = struct {
            d: *HintMtpDrafter,
            dec: *const hint_exec.Sm120DecodeKernels,
            n_keep: usize,
            tier: usize,
            validated: qs.op_contract.Validated(hint_exec.HintStepRoute, void),
        };
        var ctx: Ctx = .{ .d = self, .dec = dec, .n_keep = n_keep, .tier = tier, .validated = validated };
        const cb: cond_graph.CondGraphRunner.SegmentCallback = .{
            .ctx = @ptrCast(&ctx),
            .recordRound = struct {
                fn f(raw_ctx: *anyopaque, rec: *cond_graph.Recorder, lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan), handles: []const u64) anyerror!void {
                    const c: *Ctx = @ptrCast(@alignCast(raw_ctx));
                    var dummy_enc: qs.Encoder = .{ .vt = c.d.exec.stream.vt, .raw = null };
                    const ce = hint_exec.HintEnc.initRecorder(&dummy_enc, c.validated, rec);
                    try c.d.encodeRoundBody(ce, c.dec, c.n_keep, c.tier, handles, null, lanes);
                }
            }.f,
            .recordStep = struct {
                fn f(raw_ctx: *anyopaque, j: usize, rec: *cond_graph.Recorder, lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan), next_handle: u64) anyerror!void {
                    const c: *Ctx = @ptrCast(@alignCast(raw_ctx));
                    var dummy_enc: qs.Encoder = .{ .vt = c.d.exec.stream.vt, .raw = null };
                    const ce = hint_exec.HintEnc.initRecorder(&dummy_enc, c.validated, rec);
                    const h_arr = [_]u64{next_handle};
                    try c.d.encodeChainStepBody(ce, c.dec, j, c.tier, if (next_handle != 0) h_arr[0..1] else &.{}, null, lanes);
                }
            }.f,
        };
        return cr.captureConditional(MAX_VERIFY_T - 1, cb);
    }

    fn captureRoundGraph(self: *HintMtpDrafter, n_keep: usize, tier: usize) !qs.ReplayGraph {
        const sk = &(self.exec.sm120_attn orelse return error.UnsupportedBackend);
        const dec = &(sk.dec orelse return error.UnsupportedBackend);
        const validated = try hint_exec.validateHintStepContract(self.work_buf.raw, self.work_buf.len, self.wo.total);

        var g = qs.ReplayGraph.init(self.alloc);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.alloc);
        var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = hint_exec.HintEnc.init(&rec_enc, validated);

        try self.encodeRoundBody(ce, dec, n_keep, tier, &.{}, &g, &lanes);

        try g.bakeReplayBatch();
        if (lanes.items.len > 0) {
            try cuda.setNextReplayGraphLanes(self.exec.stream, lanes.items);
            errdefer cuda.setNextReplayGraphLanes(self.exec.stream, &.{}) catch {};
        }
        try self.preuploadGraph(&g);
        return g;
    }

    fn captureChainGraph(self: *HintMtpDrafter, j: usize, tier: usize) !qs.ReplayGraph {
        const sk = &(self.exec.sm120_attn orelse return error.UnsupportedBackend);
        const dec = &(sk.dec orelse return error.UnsupportedBackend);
        const validated = try hint_exec.validateHintStepContract(self.work_buf.raw, self.work_buf.len, self.wo.total);

        var g = qs.ReplayGraph.init(self.alloc);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.alloc);
        var rec_enc: qs.Encoder = .{ .vt = self.exec.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = hint_exec.HintEnc.init(&rec_enc, validated);

        try self.encodeChainStepBody(ce, dec, j, tier, &.{}, &g, &lanes);

        try g.bakeReplayBatch();
        if (lanes.items.len > 0) {
            try cuda.setNextReplayGraphLanes(self.exec.stream, lanes.items);
            errdefer cuda.setNextReplayGraphLanes(self.exec.stream, &.{}) catch {};
        }
        try self.preuploadGraph(&g);
        return g;
    }

    /// Populates the MTP KV ring from the main executor's post-Layer-39 residual `R` right after
    /// main prefill finishes, and stages the final prompt token's FP32 residual into `exec.lastResidualAddr()`
    /// row 0 so Round 0's `draft()` works identically to subsequent rounds.
    pub fn prefillFromExec(
        self: *HintMtpDrafter,
        tokens: []const u32,
        pos0: usize,
    ) !void {
        if (self.cond_runner) |*cr| try cr.syncIfBusy();
        const m_tot = tokens.len;
        if (m_tot == 0) return;
        const sk = &(self.exec.sm120_attn orelse return error.UnsupportedBackend);
        const dec = &(sk.dec orelse return error.UnsupportedBackend);

        const r_base = self.exec.lastResidualAddr();
        const r_is_bf16 = self.exec.lastResidualIsBf16();
        const r_row_bytes: usize = HC_DIM * (if (r_is_bf16) @as(usize, @sizeOf(u16)) else @as(usize, @sizeOf(f32)));

        self.inflight_active = false;
        if (self.cond_runner) |*cr| try cr.syncIfBusy();
        // Seed up to `DRAFT_CTX_PROMPT_ROWS` distinct prompt tokens >= TIER0_BASE (most recent first, matching Basalt).
        if (self.dvocab_addr != 0 and self.in_sub.len == N_VOCAB) {
            if (self.n_xused > 0) {
                for (0..self.n_xused) |i| {
                    const t_old = self.xlist[i];
                    if (t_old >= 0 and t_old < N_VOCAB) self.in_sub[@intCast(t_old)] = 0;
                    self.xlist[i] = -1;
                }
                self.n_xused = 0;
            }
            var idx_p: usize = m_tot;
            while (idx_p > 0 and self.n_xused < DRAFT_CTX_PROMPT_ROWS) {
                idx_p -= 1;
                const tok = tokens[idx_p];
                if (tok < N_VOCAB and self.in_sub[tok] == 0) {
                    self.in_sub[tok] = 1;
                    self.xlist[self.n_xused] = @intCast(tok);
                    self.n_xused += 1;
                }
            }
            try cuda.copyH2DAsync(self.exec.stream, self.dvocab_buf, TIER0_BASE * @sizeOf(i32), std.mem.sliceAsBytes(&self.xlist));
        }

        // Populate MTP KV ring for the last `min(m_tot - 1, window)` prompt positions (pairing `R[i]` with `tokens[i + 1]`).
        if (m_tot > 1) {
            const avail = m_tot - 1;
            const take_n: usize = if (self.window > 0) @min(avail, self.window) else avail;
            const start_i: usize = avail - take_n;
            const validated = try hint_exec.validateHintStepContract(self.work_buf.raw, self.work_buf.len, self.wo.total);

            var tok_tmp: [PREFILL_SUB_BATCH]i32 = undefined;
            var off_i: usize = 0;
            while (off_i < take_n) : (off_i += PREFILL_SUB_BATCH) {
                const nb = @min(PREFILL_SUB_BATCH, take_n - off_i);
                const nb_i32: i32 = @intCast(nb);
                for (0..nb) |k| {
                    tok_tmp[k] = @intCast(tokens[start_i + off_i + k + 1]);
                }
                try cuda.copyH2DAsync(self.exec.stream, self.work_buf, self.wo.prefill_tok, std.mem.sliceAsBytes(tok_tmp[0..nb]));

                var cb = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
                defer cb.release();
                var enc = try cb.beginCompute();
                const ce = hint_exec.HintEnc.init(&enc, validated);

                const src_r = r_base + (start_i + off_i) * r_row_bytes;
                const d_rm = self.wptr(self.wo.r_mtp);
                const d_mixed = self.wptr(self.wo.mixed);
                const d_xq = self.wptr(self.wo.x_q);
                const d_xs_bm = self.wptr(self.wo.x_s_bm);
                const d_kc = self.wptr(self.wo.kcur);
                const d_vc = self.wptr(self.wo.vcur);

                try self.encodeMtpPreLayer(ce, self.wptr(self.wo.prefill_tok), src_r, d_rm, nb_i32, if (r_is_bf16) 1 else 0, false, null, null);
                try self.encodeMtpHcRead(ce, self.w.attn_hc, d_rm, 0, 0, d_mixed, 0, nb_i32, true, false);
                try self.exec.encodeDenseLinear(ce, d_xq, d_xs_bm, self.w.k_proj, d_kc, nb_i32);
                try self.exec.encodeDenseLinear(ce, d_xq, d_xs_bm, self.w.v_proj, d_vc, nb_i32);

                // K norm + RoPE (FP32)
                const c0: i64 = @intCast(pos0 + start_i + off_i);
                {
                    const rows_u32: u32 = @intCast(nb * QSA_NKV);
                    const stride_i64: i64 = QSA_NKV * QSA_HD;
                    const hd_i64: i64 = QSA_HD;
                    const heads_i64: i64 = QSA_NKV;
                    const eps: f32 = RMS_EPS;
                    const theta_scale: f32 = self.exec.rope_theta_scale;
                    const freq_scale: f32 = 1.0;
                    const zero_f32: f32 = 0.0;
                    const mscale: f32 = 1.0;
                    const null64: u64 = 0;
                    const rt: cuda_exec.RopeTab = .{};
                    const dim_i32: i32 = QSA_HD;
                    try ce.bind(sk.norm_rope_f32);
                    try ce.setVal(&d_kc, 0);
                    try ce.setVal(&stride_i64, 1);
                    try ce.setVal(&hd_i64, 2);
                    try ce.setVal(&d_kc, 3);
                    try ce.setVal(&stride_i64, 4);
                    try ce.setVal(&hd_i64, 5);
                    try ce.setVal(&self.w.k_norm_f32, 6);
                    try ce.setVal(&heads_i64, 7);
                    try ce.setVal(&eps, 8);
                    try ce.setVal(&c0, 9);
                    try ce.setVal(&theta_scale, 10);
                    try ce.setVal(&freq_scale, 11);
                    try ce.setVal(&zero_f32, 12);
                    try ce.setVal(&zero_f32, 13);
                    try ce.setVal(&zero_f32, 14);
                    try ce.setVal(&mscale, 15);
                    try ce.setVal(&null64, 16);
                    try ce.setVal(&rt, 17);
                    try ce.setVal(&dim_i32, 18);
                    try ce.setVal(&rows_u32, 19);
                    try ce.launch(.{ 1 + (rows_u32 - 1) / 4, 1, 1 }, .{ 128, 1, 1 });
                }

                // Append FP32 K/V -> INT8 MTP KV ring
                {
                    const ps_i64: i64 = QSA_PAGE_SIZE;
                    const zero64: u64 = 0;
                    const empty_host: cuda_exec.KvHostPools = .{};
                    const nkv_i32: i32 = QSA_NKV;
                    try ce.bind(dec.kv_append_f32);
                    try ce.setVal(&d_kc, 0);
                    try ce.setVal(&d_vc, 1);
                    try ce.setVal(&c0, 2);
                    try ce.setVal(&self.page_table_addr, 3);
                    try ce.setVal(&ps_i64, 4);
                    try ce.setVal(&zero64, 5);
                    try ce.setVal(&zero64, 6);
                    try ce.setVal(&self.kv_k_q, 7);
                    try ce.setVal(&self.kv_v_q, 8);
                    try ce.setVal(&self.kv_k_s, 9);
                    try ce.setVal(&self.kv_v_s, 10);
                    try ce.setVal(&empty_host, 11);
                    try ce.setVal(&empty_host, 12);
                    try ce.setVal(&nkv_i32, 13);
                    try ce.launch(.{ @intCast(nb), QSA_NKV, 8 }, .{ 64, 1, 1 });
                }

                enc.end();
                try cb.commitAsync();
            }
        }

        // Stage the final prompt token's residual `R[m_tot - 1]` as FP32 into `exec.lastResidualAddr()` row 0
        // so Round 0's `draft(n_keep = 1)` reads FP32 `R` identically to subsequent verify rounds!
        {
            const validated = try hint_exec.validateHintStepContract(self.exec.scratch_buf.raw, self.exec.scratch_buf.len, self.exec.o.total_bytes);
            var cb = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cb.release();
            var enc = try cb.beginCompute();
            const ce = hint_exec.HintEnc.init(&enc, validated);

            const last_src = r_base + (m_tot - 1) * r_row_bytes;
            if (r_is_bf16) {
                // Convert last BF16 row into `wo.r_chain` first (disjoint from `r_base`), then copy to `r_base` row 0.
                const d_tmp = self.wptr(self.wo.r_chain);
                const n_u64: u64 = HC_DIM;
                try ce.bind(self.exec.kernels.bf16_to_f32);
                try ce.setVal(&last_src, 0);
                try ce.setVal(&d_tmp, 1);
                try ce.setVal(&n_u64, 2);
                try ce.launch(.{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });

                const stage_back: cuda_exec.MtpStageArgs = .{
                    .ns = 0,
                    .fdst = r_base,
                    .fsrc = d_tmp,
                    .n4 = HC_DIM / 4,
                };
                try ce.bind(dec.mtp_stage);
                try ce.setVal(&stage_back, 0);
                try ce.launch(.{ 8, 1, 1 }, .{ 256, 1, 1 });
            } else if (m_tot > 1) {
                const stage_back: cuda_exec.MtpStageArgs = .{
                    .ns = 0,
                    .fdst = r_base,
                    .fsrc = last_src,
                    .n4 = HC_DIM / 4,
                };
                try ce.bind(dec.mtp_stage);
                try ce.setVal(&stage_back, 0);
                try ce.launch(.{ 8, 1, 1 }, .{ 256, 1, 1 });
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        self.exec.last_r_is_bf16 = false;
        self.exec.last_r_rows = 1;
    }

    fn spinWaitCond(cr: *cond_graph.CondGraphRunner, slot_ptr: *const i32) qs.Error!i32 {
        var spins: u32 = 0;
        while (true) {
            const v = @atomicLoad(i32, slot_ptr, .acquire);
            if (v >= 0) return v;
            spins +%= 1;
            if (spins < 10_000) {
                std.atomic.spinLoopHint();
            } else {
                std.Thread.yield() catch {};
            }
            const mask: u32 = if (spins < 10_000) 1023 else 63;
            if ((spins & mask) == 0) {
                if (try cr.streamDone()) {
                    return @atomicLoad(i32, slot_ptr, .acquire);
                }
            }
        }
    }

    /// Drafts `1..max_steps` speculative tokens using ONE CUDA 12.4 Conditional Graph gated by
    /// `DraftCumAdapt` (zero inter-step host round trips, zero wasted steps).
    /// Wave 10h: Launches the CUDA 12.4 Conditional Graph MTP draft asynchronously at the end of
    /// `commitSpeculative` so MTP runs on the GPU WHILE `qsrv` detokenizes and streams SSE chunks
    /// on the CPU (eliminates the ~150-210 us post-verify idle bubble every round, 100% bit-exact!).
    pub fn prefetchDraftAsync(
        self: *HintMtpDrafter,
        t: usize,
        tokens: []const u32,
        pos: usize,
        accepted: usize,
        max_steps_in: usize,
        cum: *const DraftCumAdapt,
    ) void {
        if (self.cond_runner == null) return;
        if (t < 1 or t > MAX_VERIFY_T or accepted >= t or tokens.len < accepted + 1) return;
        const max_steps: usize = @min(MAX_VERIFY_T - 1, max_steps_in);
        if (max_steps == 0) return;
        const n_keep: usize = accepted + 1;
        if (pos + n_keep + max_steps > self.exec.max_ctx) return;

        self.launchCondDraftInternal(t, tokens, pos, accepted, max_steps, cum) catch {
            self.inflight_active = false;
            return;
        };
        self.inflight_active = true;
        self.inflight_t = t;
        self.inflight_pos = pos;
        self.inflight_accepted = accepted;
        self.inflight_max_steps = max_steps;
        self.inflight_root_tok = tokens[accepted];
        self.inflight_cum_cur = cum.cur;
    }

    fn launchCondDraftInternal(
        self: *HintMtpDrafter,
        t: usize,
        tokens: []const u32,
        pos: usize,
        accepted: usize,
        max_steps: usize,
        cum: *const DraftCumAdapt,
    ) !void {
        _ = t;
        const n_keep: usize = accepted + 1;
        const cr = &(self.cond_runner orelse return error.UnsupportedOperation);
        if (self.dvocab_addr != 0 and self.in_sub.len == N_VOCAB) {
            var add_buf: [MAX_VERIFY_T]i32 = undefined;
            var n_add: usize = 0;
            const start_x = self.n_xused;
            for (0..n_keep) |i| {
                const tok = tokens[i];
                if (tok < N_VOCAB and self.in_sub[tok] == 0) {
                    if (self.n_xused < DRAFT_CTX_ROWS) {
                        self.in_sub[tok] = 1;
                        self.xlist[self.n_xused] = @intCast(tok);
                        add_buf[n_add] = @intCast(tok);
                        self.n_xused += 1;
                        n_add += 1;
                    } else {
                        self.tier1_recent = 16;
                    }
                }
            }
            if (n_add > 0) {
                try cuda.copyH2DAsync(self.exec.stream, self.dvocab_buf, (TIER0_BASE + start_x) * @sizeOf(i32), std.mem.sliceAsBytes(add_buf[0..n_add]));
                try cuda.streamSynchronize(self.exec.stream);
            }
        }
        self.tier = if (self.tier1_recent > 0) 1 else 0;
        if (self.tier1_recent > 0) self.tier1_recent -= 1;
        const tier = self.tier;

        try cr.syncIfBusy();

        const hio_i32 = self.host_io.sliceAs(i32, self.hio_total / 4).?;
        const base = self.wo.stage_base;
        const off_tok = (self.wo.tok - base) / 4;
        const off_step = (self.wo.step - base) / 4;
        const off_pq = (self.wo.pos_q - base) / 4;
        const off_pk = (self.wo.pos_k - base) / 4;
        const off_row = (self.wo.row - base) / 4;

        const putRow = struct {
            fn f(sb: []i32, pq: []i32, pk: []i32, row: usize, cell_u: usize) void {
                const cell: i32 = @intCast(cell_u);
                sb[row * QSA_STEP_COUNT + 0] = cell;
                sb[row * QSA_STEP_COUNT + 1] = cell + 1;
                sb[row * QSA_STEP_COUNT + 2] = @divTrunc(cell + 1, 4);
                sb[row * QSA_STEP_COUNT + 3] = cell + 1;
                @memset(pq[row * QSA_NH ..][0..QSA_NH], cell);
                @memset(pk[row * QSA_NKV ..][0..QSA_NKV], cell);
            }
        }.f;

        for (0..n_keep) |i| {
            hio_i32[off_tok + i] = @intCast(tokens[i]);
            putRow(hio_i32[off_step..], hio_i32[off_pq..], hio_i32[off_pk..], i, pos + i);
        }
        for (1..max_steps) |j| {
            putRow(hio_i32[off_step..], hio_i32[off_pq..], hio_i32[off_pk..], MAX_VERIFY_T + j - 1, pos + accepted + j);
        }
        for (0..max_steps) |j| {
            @atomicStore(i32, &hio_i32[self.hio_out_ids / 4 + j], -1, .release);
        }
        @memset(hio_i32[off_row..][0..ROW_WORDS], 0);
        hio_i32[off_row + 3] = @bitCast(cum.cur);
        hio_i32[off_row + 39] = @intCast(max_steps);
        @atomicStore(i32, &hio_i32[off_row + 1], 0, .seq_cst);

        if (self.cond_execs[tier][n_keep - 1] == null) {
            self.cond_execs[tier][n_keep - 1] = try self.captureCondGraph(n_keep, tier);
        }
        try cr.launchAsync(self.cond_execs[tier][n_keep - 1]);
        self.exec.beginPlePrefetch(tokens[accepted]);
    }

    pub fn draft(
        self: *HintMtpDrafter,
        t: usize,
        tokens: []const u32,
        pos: usize,
        accepted: usize,
        out_drafts: []u32,
        out_probs: []f32,
        cum: *const DraftCumAdapt,
    ) !usize {
        if (t < 1 or t > MAX_VERIFY_T or accepted >= t) return error.InvalidShape;
        const max_steps: usize = @min(MAX_VERIFY_T - 1, @min(out_drafts.len, out_probs.len));
        if (max_steps == 0) return 0;
        const n_keep: usize = accepted + 1;
        if (pos + n_keep + max_steps > self.exec.max_ctx) return 0;

        // Fast path: ONE CUDA 12.4 Conditional Graph launch covering steps 0..max_steps-1,
        // reusing the in-flight graph launched in `commitSpeculative` whenever inputs match!
        if (self.cond_runner) |*cr| {
            const hit = self.inflight_active and
                self.inflight_t == t and
                self.inflight_pos == pos and
                self.inflight_accepted == accepted and
                self.inflight_max_steps == max_steps and
                self.inflight_root_tok == tokens[accepted] and
                self.inflight_cum_cur == cum.cur;
            self.inflight_active = false;
            if (!hit) {
                try self.launchCondDraftInternal(t, tokens, pos, accepted, max_steps, cum);
            }
            const hio_i32 = self.host_io.sliceAs(i32, self.hio_total / 4).?;
            const hio_f32 = self.host_io.sliceAs(f32, self.hio_total / 4).?;
            const d0 = try spinWaitCond(cr, &hio_i32[self.hio_out_ids / 4 + 0]);
            if (d0 < 0) {
                try cr.syncIfBusy();
                return error.CommandBufferExecutionFailed;
            }
            out_drafts[0] = @intCast(d0);
            out_probs[0] = @atomicLoad(f32, &hio_f32[self.hio_out_probs / 4 + 0], .acquire);
            self.exec.prefetchPleRow(out_drafts[0]);
            var n_drafts: usize = 1;

            var j: usize = 1;
            while (j < max_steps and cum.keep(out_probs[0..n_drafts], j - 1)) : (j += 1) {
                const dj = try spinWaitCond(cr, &hio_i32[self.hio_out_ids / 4 + j]);
                if (dj < 0) {
                    try cr.syncIfBusy();
                    return error.CommandBufferExecutionFailed;
                }
                out_drafts[j] = @intCast(dj);
                out_probs[j] = @atomicLoad(f32, &hio_f32[self.hio_out_probs / 4 + j], .acquire);
                self.exec.prefetchPleRow(out_drafts[j]);
                n_drafts += 1;
            }
            return n_drafts;
        }

        // Dynamically admit any newly accepted tokens >= TIER0_BASE into the 1024-slot context map;
        // only fall back to Tier-1 (248K) if all 1024 dynamic context slots are full and an unmapped token appears!
        if (self.dvocab_addr != 0 and self.in_sub.len == N_VOCAB) {
            var add_buf: [MAX_VERIFY_T]i32 = undefined;
            var n_add: usize = 0;
            const start_x = self.n_xused;
            for (0..n_keep) |i| {
                const tok = tokens[i];
                if (tok < N_VOCAB and self.in_sub[tok] == 0) {
                    if (self.n_xused < DRAFT_CTX_ROWS) {
                        self.in_sub[tok] = 1;
                        self.xlist[self.n_xused] = @intCast(tok);
                        add_buf[n_add] = @intCast(tok);
                        self.n_xused += 1;
                        n_add += 1;
                    } else {
                        self.tier1_recent = 16;
                    }
                }
            }
            if (n_add > 0) {
                try cuda.copyH2DAsync(self.exec.stream, self.dvocab_buf, (TIER0_BASE + start_x) * @sizeOf(i32), std.mem.sliceAsBytes(add_buf[0..n_add]));
            }
        }
        self.tier = if (self.tier1_recent > 0) 1 else 0;
        if (self.tier1_recent > 0) self.tier1_recent -= 1;
        const tier = self.tier;

        const hio_i32 = self.host_io.sliceAs(i32, self.hio_total / 4).?;
        const hio_f32 = self.host_io.sliceAs(f32, self.hio_total / 4).?;
        const base = self.wo.stage_base;
        const off_tok = (self.wo.tok - base) / 4;
        const off_step = (self.wo.step - base) / 4;
        const off_pq = (self.wo.pos_q - base) / 4;
        const off_pk = (self.wo.pos_k - base) / 4;
        const off_row = (self.wo.row - base) / 4;

        const putRow = struct {
            fn f(sb: []i32, pq: []i32, pk: []i32, row: usize, cell_u: usize) void {
                const cell: i32 = @intCast(cell_u);
                sb[row * QSA_STEP_COUNT + 0] = cell;
                sb[row * QSA_STEP_COUNT + 1] = cell + 1;
                sb[row * QSA_STEP_COUNT + 2] = @divTrunc(cell + 1, 4);
                sb[row * QSA_STEP_COUNT + 3] = cell + 1;
                @memset(pq[row * QSA_NH ..][0..QSA_NH], cell);
                @memset(pk[row * QSA_NKV ..][0..QSA_NKV], cell);
            }
        }.f;

        for (0..n_keep) |i| {
            hio_i32[off_tok + i] = @intCast(tokens[i]);
            putRow(hio_i32[off_step..], hio_i32[off_pq..], hio_i32[off_pk..], i, pos + i);
        }
        for (1..max_steps) |j| {
            putRow(hio_i32[off_step..], hio_i32[off_pq..], hio_i32[off_pk..], MAX_VERIFY_T + j - 1, pos + accepted + j);
        }
        for (0..max_steps) |j| {
            @atomicStore(i32, &hio_i32[self.hio_out_ids / 4 + j], -1, .release);
        }
        @memset(hio_i32[off_row..][0..ROW_WORDS], 0);
        hio_i32[off_row + 3] = @bitCast(cum.cur);
        hio_i32[off_row + 39] = @intCast(max_steps);
        @atomicStore(i32, &hio_i32[off_row + 1], 0, .seq_cst);

        // Fallback: per-step CUDA Graphs (used only if CUDA 12.4 conditional graphs are unavailable)
        if (self.round_graphs[tier][n_keep - 1] == null) {
            self.round_graphs[tier][n_keep - 1] = try self.captureRoundGraph(n_keep, tier);
        }
        for (1..max_steps) |j| {
            if (self.chain_graphs[tier][j] == null) {
                self.chain_graphs[tier][j] = try self.captureChainGraph(j, tier);
            }
        }
        {
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.round_graphs[tier][n_keep - 1].?.replay(&enc, &.{});
            enc.end();
            try cmd.commitAsync();
            try self.step_done_ev.record(self.exec.stream);
        }
        out_drafts[0] = @intCast(try self.spinWaitResult(&hio_i32[self.hio_out_ids / 4 + 0]));
        out_probs[0] = @atomicLoad(f32, &hio_f32[self.hio_out_probs / 4 + 0], .acquire);
        var n_drafts: usize = 1;

        var j: usize = 1;
        while (j < max_steps and cum.keep(out_probs[0..n_drafts], j - 1)) : (j += 1) {
            var cmd = try qs.CommandBuffer.beginWithHoldContext(self.exec.stream, false, self.exec.hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try self.chain_graphs[tier][j].?.replay(&enc, &.{});
            enc.end();
            try cmd.commitAsync();
            try self.step_done_ev.record(self.exec.stream);

            out_drafts[j] = @intCast(try self.spinWaitResult(&hio_i32[self.hio_out_ids / 4 + j]));
            out_probs[j] = @atomicLoad(f32, &hio_f32[self.hio_out_probs / 4 + j], .acquire);
            n_drafts += 1;
        }

        return n_drafts;
    }
};
