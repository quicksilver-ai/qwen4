// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX `quicksilver-ai/qwen4` engine lifecycle, dual-route (`hint8` + `oq4e`) opener,
//! slot manager, and per-layer KGDAG execution descriptor.
//!
//! Designed to plug directly into `quickengine`'s `QsModelVtable` C ABI with zero MLX,
//! zero hidden GPU allocations, and strict fail-closed validation on `options_json`,
//! `config.json` and pack format. The executors check the memory budget (`memory_plan.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const config = @import("config.zig");
const route = @import("route.zig");
const memory_plan = @import("memory_plan.zig");
const routes = @import("routes/root.zig");
const ple_hash = @import("shared/ple_hash.zig");
const ple_storage = @import("shared/ple_storage.zig");
const pack_config = @import("shared/pack_config.zig");
const served_model = @import("shared/served_model.zig");
const suppress = @import("shared/suppress.zig");
const call_telemetry = @import("shared/call_telemetry.zig");

pub const OpenParams = struct {
    model_dir: []const u8,
    host_config_json: []const u8 = "",
    options_json: []const u8 = "",
    /// The requested length, or 0. `Engine.context_window` is the one in use.
    context_window: u32 = 0,
    max_concurrent: u32 = 1,
    /// Active hardware backend from `gpu_device.probeBackendKind()` (`.cpu` for host-only unit tests).
    backend: route.BackendKind = .cpu,
    /// When true (the served `engine_entry` path), clamps `slots.len` to `active_route.maxConcurrent()`.
    clamp_to_route_max_concurrent: bool = false,
};

pub const SlotState = struct {
    in_use: bool = false,
    usable: bool = false,
    req_id: u64 = 0,
    seq_len: u32 = 0,
};

pub const RewindAction = enum {
    noop,
    full_reset,
};

pub const ProbeResult = struct {
    supported: bool,
    pack_format: route.PackFormat,
    model_type: []const u8,
};

pub const OpenError = pack_config.LoadError || route.ParseError || route.ResolveError || ple_storage.ResolveModeError || routes.types.ValidationError || routes.decoder_profile.PrecisionError || suppress.SuppressMaskError || error{
    ContextTooLong,
    InvalidConcurrency,
    InvalidQwen4NgramSize,
    InvalidQwen4NgramHeads,
    InvalidQwen4NgramVocab,
};

pub const SlotError = error{
    NoFreeSlots,
    InvalidSlot,
    InvalidRewindLength,
    SlotUnusable,
    PositionMismatch,
    ContextOverflow,
};

pub const Engine = struct {
    allocator: Allocator,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    /// The option after the route check. `MetalExecutor.ple_mode` has the mode that `auto` chose.
    ple_mode: ple_storage.PleModeOption = .auto,
    ple_cache_mb: ?u32 = null,
    summary: routes.types.RouteManifestSummary,
    context_window: u32,
    /// The chunk that the options ask for. If it is null, the Metal load plan picks the chunk.
    prefill_chunk_requested: ?u32,
    /// The chunk in use. `open` replaces it with the chunk of the Metal load plan.
    prefill_chunk: u32,
    /// `draft_model` as the user wrote it. `MetalExecutor.planOpen` resolves it against `model_dir`;
    /// resolving it here too would join a relative `model_dir` twice.
    draft_model: ?[]u8 = null,
    /// Optional cap on the drafter's KV/attention window (`null` = drafter's configured window).
    drafter_window: ?u32 = null,
    prefill_router_requested: ?route.PrefillRouter = null,
    prefill_router: route.PrefillRouter = route.DEFAULT_PREFILL_ROUTER,
    prompt_reuse: bool = true,
    slots: []SlotState,
    ple_ngram: ?ple_hash.NgramHash,
    basalt_sections: ?@import("shared/basalt_pack.zig").SectionBytes = null,
    suppress_mask: ?[]bool = null,
    telemetry: call_telemetry.CallTelemetry = .{},

    /// Lightweight discovery probe matching `QsModelVtable.probe`, delegating to single-owner
    /// `pack_config.loadPackConfig` (#111).
    pub fn probePack(allocator: Allocator, model_dir: []const u8, host_config_json: []const u8, diag: *pack_config.PackConfigDiag) ProbeResult {
        var loaded = pack_config.loadPackConfig(allocator, model_dir, host_config_json, diag) catch {
            return .{ .supported = false, .pack_format = .unknown, .model_type = "" };
        };
        defer loaded.deinit(allocator);
        return .{
            .supported = loaded.cfg.pack_format != .unknown,
            .pack_format = loaded.cfg.pack_format,
            .model_type = loaded.cfg.model_type,
        };
    }

    /// Lightweight discovery probe over raw `config.json` bytes (no `model_dir`).
    pub fn probeConfigJson(allocator: Allocator, config_json: []const u8) ProbeResult {
        var diag: pack_config.PackConfigDiag = .{ .emit_logs = false };
        return probePack(allocator, "", config_json, &diag);
    }

    /// Opens a Qwen4 engine from `params.model_dir`, calling single-owner `pack_config.loadPackConfig`
    /// once per open and resolving the execution route (`auto`, `hint8`, `oq4e`, or `rdna_gguf`)
    /// fail-closed.
    pub fn openFromDir(allocator: Allocator, params: OpenParams) OpenError!Engine {
        var diag: pack_config.PackConfigDiag = .{};
        return openFromDirWithDiag(allocator, params, &diag);
    }

    pub fn openFromDirWithDiag(allocator: Allocator, params: OpenParams, diag: *pack_config.PackConfigDiag) OpenError!Engine {
        if (params.max_concurrent == 0) return error.InvalidConcurrency;

        var opts = try route.parseOptionsJson(allocator, params.options_json);
        defer opts.deinit(allocator);

        var loaded = try pack_config.loadPackConfig(allocator, params.model_dir, params.host_config_json, diag);
        defer loaded.deinit(allocator);
        var cfg = loaded.cfg;

        const active_route = route.resolveRoute(opts.route, cfg.pack_format, params.backend) catch |err| {
            diag.setRefusalFmt("{s}", .{route.refusalReason(opts.route, cfg.pack_format, params.backend)});
            return err;
        };
        cfg.gdn_state_f32 = active_route.settings().gdn_state_f32;
        var prec_diag: [256]u8 = @splat(0);
        _ = routes.decoder_profile.DecoderProfile.resolveAndValidatePrecision(active_route, cfg, opts, &prec_diag) catch |err| {
            const msg = std.mem.sliceTo(&prec_diag, 0);
            if (msg.len > 0) diag.setRefusalFmt("{s}", .{msg});
            return err;
        };
        const ple_mode = try ple_storage.pleModeForRoute(opts.ple_mode, active_route);
        const resolved_context = try memory_plan.contextLength(cfg, params.context_window);
        const raw_chunk = route.resolvePrefillChunk(opts.prefill_chunk, resolved_context);
        const resolved_chunk = if (active_route == .rdna_gguf)
            @min(raw_chunk, routes.rdna.MAX_PREFILL_CHUNK)
        else if (active_route == .cuda)
            @min(raw_chunk, routes.cuda.MAX_PREFILL_CHUNK)
        else
            raw_chunk;

        const summary = routes.validateAndSummarizeRoute(active_route, cfg) catch |err| {
            var why: [160]u8 = undefined;
            if (active_route == .rdna_gguf) {
                diag.setRefusalFmt("{s}", .{routes.rdna.unsupportedValue(cfg, &why)});
            } else if (err == error.InvalidLayerGeometry) {
                if (served_model.firstUnserved(&cfg)) |unserved| diag.setRefusalFmt("config.json: {f}", .{unserved});
            }
            return err;
        };

        var suppress_built = try suppress.buildSuppressMaskFromModelDir(
            allocator,
            params.model_dir,
            loaded.raw_config_json,
            cfg.eos_token_ids[0..cfg.num_eos_tokens],
            cfg.vocab_size,
            false,
        );
        errdefer if (suppress_built) |*sb| sb.deinit(allocator);

        const effective_conc: u32 = if (params.clamp_to_route_max_concurrent)
            @min(params.max_concurrent, active_route.maxConcurrent())
        else
            params.max_concurrent;
        const slots = try allocator.alloc(SlotState, effective_conc);
        @memset(slots, .{});

        const draft_model = opts.draft_model;
        opts.draft_model = null;

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .active_route = active_route,
            .ple_mode = ple_mode,
            .ple_cache_mb = opts.ple_cache_mb,
            .summary = summary,
            .context_window = resolved_context,
            .prefill_chunk_requested = opts.prefill_chunk,
            .prefill_chunk = resolved_chunk,
            .draft_model = draft_model,
            .drafter_window = opts.drafter_window,
            .prefill_router_requested = opts.prefill_router,
            .prefill_router = opts.effectivePrefillRouter(),
            .prompt_reuse = opts.prompt_reuse,
            .slots = slots,
            .ple_ngram = loaded.ple_ngram,
            .basalt_sections = loaded.basalt_sections,
            .suppress_mask = if (suppress_built) |sb| sb.mask else null,
        };
    }

    pub fn close(self: *Engine) void {
        if (self.suppress_mask) |sm| {
            self.allocator.free(sm);
            self.suppress_mask = null;
        }
        if (self.draft_model) |p| {
            self.allocator.free(p);
            self.draft_model = null;
        }
        self.allocator.free(self.slots);
        self.slots = &.{};
    }

    pub fn allocSlot(self: *Engine, req_id: u64) SlotError!u32 {
        return self.allocSlotAvoiding(req_id, null);
    }

    /// Takes the slot `avoid` only if no other one is free.
    pub fn allocSlotAvoiding(self: *Engine, req_id: u64, avoid: ?u32) SlotError!u32 {
        var found: ?u32 = null;
        for (self.slots, 0..) |sl, idx| {
            if (sl.in_use) continue;
            found = @intCast(idx);
            if (avoid != found) break;
        }
        const slot = found orelse return error.NoFreeSlots;
        try self.allocSlotAt(req_id, slot, 0);
        return slot;
    }

    /// Takes a free slot that already holds the state after `seq_len` tokens.
    pub fn allocSlotAt(self: *Engine, req_id: u64, slot: u32, seq_len: u32) SlotError!void {
        if (slot >= self.slots.len or self.slots[slot].in_use) return error.InvalidSlot;
        if (seq_len > self.context_window) return error.ContextOverflow;
        self.slots[slot] = .{ .in_use = true, .usable = true, .req_id = req_id, .seq_len = seq_len };
    }

    /// Validates that `slot` is allocated, usable, at `expected_pos` (when provided), and has
    /// room for `delta_tokens` WITHOUT mutating `usable` or `seq_len`.
    /// Called by pre-GPU refusal guards and by `beginStep` so clean refusals never poison a slot.
    pub fn checkStep(self: *const Engine, slot: u32, expected_pos: ?u32, delta_tokens: u32) SlotError!void {
        if (slot >= self.slots.len or !self.slots[slot].in_use) return error.InvalidSlot;
        const sl = self.slots[slot];
        if (!sl.usable) return error.SlotUnusable;
        if (expected_pos) |exp| {
            if (exp != sl.seq_len) return error.PositionMismatch;
        }
        if (@as(u64, sl.seq_len) + @as(u64, delta_tokens) > @as(u64, self.context_window)) {
            return error.ContextOverflow;
        }
    }

    /// Validates that `slot` is allocated, usable, at `expected_pos` (when provided), and has
    /// room for `delta_tokens`, then marks `usable = false` until `commitStep` or a full reset.
    /// Validation errors return BEFORE mutating `usable` or `seq_len`.
    pub fn beginStep(self: *Engine, slot: u32, expected_pos: ?u32, delta_tokens: u32) SlotError!void {
        try self.checkStep(slot, expected_pos, delta_tokens);
        self.slots[slot].usable = false;
    }

    /// Completes a step started by `beginStep`, advancing `seq_len` by `delta_tokens` and
    /// restoring `usable = true`.
    pub fn commitStep(self: *Engine, slot: u32, delta_tokens: u32) SlotError!u32 {
        if (slot >= self.slots.len or !self.slots[slot].in_use) return error.InvalidSlot;
        const sl = &self.slots[slot];
        if (sl.usable) return error.SlotUnusable;
        const next_u64 = @as(u64, sl.seq_len) + @as(u64, delta_tokens);
        if (next_u64 > @as(u64, self.context_window)) return error.ContextOverflow;
        sl.seq_len = @intCast(next_u64);
        sl.usable = true;
        return sl.seq_len;
    }

    /// Validates a rewind request against the single-owner slot contract (qwen4#14):
    /// - `new_len == 0`: full reset (always accepted on an allocated slot, even when `!usable`).
    /// - `!usable` with `new_len != 0`: refused (`error.SlotUnusable`).
    /// - `new_len == seq_len`: no-op (`.noop`).
    /// - Anything else (`0 < new_len < seq_len` or `new_len > seq_len`): refused
    ///   (`error.InvalidRewindLength`) with zero state mutation.
    pub fn planRewind(self: *const Engine, slot: u32, new_len: u32) SlotError!RewindAction {
        if (slot >= self.slots.len or !self.slots[slot].in_use) return error.InvalidSlot;
        const sl = self.slots[slot];
        if (new_len == 0) return .full_reset;
        if (!sl.usable) return error.SlotUnusable;
        if (new_len == sl.seq_len) return .noop;
        return error.InvalidRewindLength;
    }

    /// Completes a full reset to position 0, restoring `usable = true`.
    pub fn finishFullReset(self: *Engine, slot: u32) SlotError!void {
        if (slot >= self.slots.len or !self.slots[slot].in_use) return error.InvalidSlot;
        self.slots[slot].seq_len = 0;
        self.slots[slot].usable = true;
    }

    pub fn advanceSlot(self: *Engine, slot: u32, delta_tokens: u32) SlotError!u32 {
        try self.beginStep(slot, null, delta_tokens);
        return self.commitStep(slot, delta_tokens);
    }

    pub fn rewindSlot(self: *Engine, slot: u32, new_len: u32) SlotError!void {
        switch (try self.planRewind(slot, new_len)) {
            .noop => {},
            .full_reset => try self.finishFullReset(slot),
        }
    }

    pub fn freeSlot(self: *Engine, slot: u32) SlotError!void {
        if (slot >= self.slots.len or !self.slots[slot].in_use) return error.InvalidSlot;
        self.slots[slot] = .{};
    }

    pub fn layerPlan(self: *const Engine, layer_idx: u32, is_prefill: bool) routes.types.LayerGraphBinding {
        return routes.layerPlanForRoute(self.active_route, self.cfg, layer_idx, is_prefill);
    }

    pub fn isTokenSuppressed(self: *const Engine, token_id: u32) bool {
        return suppress.isSuppressedOutputToken(token_id, self.cfg.vocab_size, self.suppress_mask);
    }
};

test "engine: openFromDir loads generation_config.json EOS stop id while keeping ngram_eos unchanged" {
    const testing = std.testing;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"eos_token_id":248044,
        \\"ple_layer_ids":[2],"ngram_size":5,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    const gen_json = "{\"eos_token_id\":[248046,248044]}";

    const io = std.Io.Threaded.global_single_threaded.io();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = gen_json });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const dir_path = path_buf[0..dir_len];

    var eng = try Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .options_json = "",
        .context_window = 32768,
        .max_concurrent = 1,
    });
    defer eng.close();

    // Stop set MUST contain BOTH 248044 (config.json) and 248046 (<|im_end|> from generation_config.json).
    try testing.expect(eng.cfg.isEos(248044));
    try testing.expect(eng.cfg.isEos(248046));
    // PLE n-gram EOS MUST remain 248044 (from text_config), NEVER overwritten by generation_config.json!
    try testing.expectEqual(@as(u32, 248044), eng.cfg.ngram_eos);
    try testing.expectEqual(@as(u32, 248044), eng.ple_ngram.?.eos);
    try testing.expect(!eng.isTokenSuppressed(10));
    try testing.expect(eng.isTokenSuppressed(eng.cfg.vocab_size));

    // #111 review (g): openFromDir clamps requested context_window to max_position_embeddings.
    const cfg_short =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":8192,"eos_token_id":248044},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_short });
    var eng_clamped = try Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .options_json = "",
        .context_window = 65536,
        .max_concurrent = 1,
    });
    defer eng_clamped.close();
    try testing.expectEqual(@as(u32, 8192), eng_clamped.context_window);
}
