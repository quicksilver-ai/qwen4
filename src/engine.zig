// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX `quicksilver-ai/qwen4` engine lifecycle, dual-route (`hint8` + `oq4e`) opener,
//! slot manager, and per-layer KGDAG execution descriptor.
//!
//! Designed to plug directly into `quickengine`'s `QsModelVtable` C ABI with zero MLX,
//! zero hidden GPU allocations, and strict fail-closed validation on `options_json`,
//! `config.json` and pack format. The executors check the memory budget (`memory_plan.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const quickcache = @import("quickcache");
const config = @import("config.zig");
const route = @import("route.zig");
const memory_plan = @import("memory_plan.zig");
const routes = @import("routes/root.zig");
const ple_hash = @import("shared/ple_hash.zig");
const ple_storage = @import("shared/ple_storage.zig");
const pack_config = @import("shared/pack_config.zig");
const suppress = @import("shared/suppress.zig");
const step_kernels = @import("shared/step_kernels.zig");
const draft_options = @import("shared/draft_options.zig");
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
    /// When true (the served `engine_entry` path), clamps `max_concurrent` to `active_route.maxConcurrent()`.
    clamp_to_route_max_concurrent: bool = false,
};

pub const ProbeResult = struct {
    supported: bool,
    pack_format: route.PackFormat,
    model_type: []const u8,
};

pub const OpenError = pack_config.LoadError || route.ParseError || route.ResolveError || route.OffRouteError || ple_storage.ResolveModeError || routes.types.ValidationError || routes.decoder_profile.PrecisionError || suppress.SuppressMaskError || step_kernels.GroupOptionError || draft_options.DraftOptionError || quickcache.Error || error{
    ContextTooLong,
    InvalidConcurrency,
    InvalidQwen4NgramSize,
    InvalidQwen4NgramHeads,
    InvalidQwen4NgramVocab,
};

fn estimatePerSlotKvBytes(cfg: config.Config, summary: routes.types.RouteManifestSummary, context_window: u32) u64 {
    const kv_elems = @as(u64, summary.full_attn_layers) * 2 * @as(u64, cfg.num_key_value_heads) * @as(u64, context_window) * @as(u64, cfg.head_dim);
    return @max(@as(u64, 1), kv_elems * 2);
}

pub const Engine = struct {
    allocator: Allocator,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    /// The option after the route check. `MetalExecutor.ple_mode` has the mode that `auto` chose.
    ple_mode: ple_storage.PleModeOption = .auto,
    ple_cache_mb: ?u32 = null,
    summary: routes.types.RouteManifestSummary,
    /// Original requested context from `Open.context` (0 = auto-size to fit device/budget up to 256K).
    context_requested: u32 = 0,
    context_window: u32,
    max_concurrent: u32,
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
    decode_precision: route.DecodePrecision = .auto,
    prefill_interleave: route.PrefillInterleave = route.DEFAULT_PREFILL_INTERLEAVE,
    prompt_reuse: bool = true,
    requested_route: route.RequestedRoute = .auto,
    options_present: route.OptionPresence = route.OptionPresence.empty,
    group_options: route.GroupEngineOptions = .{},
    draft_options: draft_options.DraftEngineOptions = .{},
    /// Single-owner slot and KV-sequence state shared by `vtable` and `quickbatch.Scheduler`.
    ledger: quickcache.Ledger,
    ple_ngram: ?ple_hash.NgramHash,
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
        var off_route_buf: [256]u8 = @splat(0);
        var off_route_why: []const u8 = "";
        route.checkPinnedOffRoute(opts.route, opts.present, active_route, &off_route_buf, &off_route_why) catch |err| {
            if (off_route_why.len > 0) diag.setRefusalFmt("{s}", .{off_route_why});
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
        var group_why: []const u8 = "";
        _ = step_kernels.resolveGroupOptions(active_route, opts.group, &group_why) catch |err| {
            if (group_why.len > 0) diag.setRefusalFmt("{s}", .{group_why});
            return err;
        };
        var draft_why: []const u8 = "";
        _ = draft_options.resolveDraftLoadOptions(active_route, opts.draft.borrow(), &draft_why) catch |err| {
            if (draft_why.len > 0) diag.setRefusalFmt("{s}", .{draft_why});
            return err;
        };
        const resolved_context = try memory_plan.contextLength(cfg, params.context_window);
        const raw_chunk = route.resolvePrefillChunk(opts.prefill_chunk, resolved_context);
        const resolved_chunk = if (active_route == .rdna_gguf)
            @min(raw_chunk, routes.rdna.MAX_PREFILL_CHUNK)
        else
            raw_chunk;

        const summary = routes.validateAndSummarizeRoute(active_route, cfg) catch |err| {
            var why: [160]u8 = undefined;
            diag.setRefusalFmt("{s}", .{routes.refusedValue(active_route, cfg, &why)});
            return err;
        };

        var suppress_built = try suppress.buildSuppressMaskFromModelDir(
            allocator,
            params.model_dir,
            loaded.raw_config_json,
            cfg.eos_token_ids[0..cfg.num_eos_tokens],
            cfg.vocab_size,
            false,
            diag.emit_logs,
            &diag.refusal_text,
        );
        errdefer if (suppress_built) |*sb| sb.deinit(allocator);

        // qsrv opens the engine with `max_concurrent` 1 when it writes prompt logits. The steps of `prompt_logits_group`
        // need a place for each of their requests, so the option asks for them itself.
        const effective_conc: u32 = active_route.effectiveMaxConcurrent(
            @max(params.max_concurrent, opts.prompt_logits_group),
            params.clamp_to_route_max_concurrent,
        );
        // Single owner (`hunt-1231nr`): `quickcache.Ledger` caps total tokens (`num_pages * page_size`)
        // at `maxInt(i32)`, matching `planQuickbatchMemoryContract` (`MetalExecutor` then reconfigures
        // the ledger to the exact memory-fitted count via `reconfigureLedger`).
        const ledger_pages: u32 = @intCast(@max(
            @min(
                @as(u64, effective_conc),
                @as(u64, std.math.maxInt(i32)) / @as(u64, @max(resolved_context, 1)),
            ),
            1,
        ));
        var ledger = try quickcache.Ledger.init(allocator, .{
            .max_slots = ledger_pages,
            .num_pages = ledger_pages,
            .page_size = resolved_context,
            .bytes_per_page = estimatePerSlotKvBytes(cfg, summary, resolved_context),
            .state_kinds = .hybrid,
            .contiguous_mode = true,
            .enforce_owner_thread = true,
        });
        errdefer ledger.deinit();

        const draft_model = opts.draft_model;
        opts.draft_model = null;
        const draft_opts = opts.draft;
        opts.draft = .{};

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .active_route = active_route,
            .ple_mode = ple_mode,
            .ple_cache_mb = opts.ple_cache_mb,
            .summary = summary,
            .context_requested = params.context_window,
            .context_window = resolved_context,
            .max_concurrent = ledger_pages,
            .prefill_chunk_requested = opts.prefill_chunk,
            .prefill_chunk = resolved_chunk,
            .draft_model = draft_model,
            .drafter_window = opts.drafter_window,
            .prefill_router_requested = opts.prefill_router,
            .decode_precision = opts.decode_precision,
            .prefill_router = opts.effectivePrefillRouter(),
            .prefill_interleave = opts.prefill_interleave,
            .prompt_reuse = opts.prompt_reuse,
            .requested_route = opts.route,
            .options_present = opts.present,
            .group_options = opts.group,
            .draft_options = draft_opts,
            .ledger = ledger,
            .ple_ngram = loaded.ple_ngram,
            .suppress_mask = if (suppress_built) |sb| sb.mask else null,
        };
    }

    /// Reconfigures the single-owner `Ledger` from `MetalExecutor`'s `planQuickbatchMemoryContract`
    /// right after `MetalExecutor.init` succeeds (before any slot is opened or Scheduler attaches).
    pub fn reconfigureLedger(self: *Engine, num_pages: u32, bytes_per_page: u64) quickcache.Error!void {
        const eff_pages: u32 = @max(num_pages, 1);
        var next = try quickcache.Ledger.init(self.allocator, .{
            .max_slots = eff_pages,
            .num_pages = eff_pages,
            .page_size = self.context_window,
            .bytes_per_page = @max(bytes_per_page, 1),
            .state_kinds = .hybrid,
            .contiguous_mode = true,
            .enforce_owner_thread = true,
        });
        errdefer next.deinit();
        self.ledger.close() catch {};
        self.ledger.deinit();
        self.ledger = next;
        self.max_concurrent = eff_pages;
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
        self.draft_options.deinit(self.allocator);
        self.ledger.close() catch {};
        self.ledger.deinit();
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
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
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
    try testing.expectEqual(@as(u32, 1), eng.max_concurrent);

    // `prompt_logits_group` raises `max_concurrent` to its value and never lowers it.
    for ([_][2]u32{ .{ 1, 32 }, .{ 48, 48 } }) |c| {
        var eng_group = try Engine.openFromDir(testing.allocator, .{
            .model_dir = dir_path,
            .options_json = "{\"prompt_logits_group\":32}",
            .context_window = 32768,
            .max_concurrent = c[0],
            .clamp_to_route_max_concurrent = true,
        });
        defer eng_group.close();
        try testing.expectEqual(c[1], eng_group.max_concurrent);
    }

    // #111 review (g): openFromDir clamps requested context_window to max_position_embeddings.
    const cfg_short =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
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

    // hunt-1231nr: context=1M with max_concurrent=2048 MUST cap initial Ledger to maxInt(i32)/ctx (2047)
    // instead of failing open with unnamed error.InvalidConfig.
    const cfg_1m =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":1048576,"eos_token_id":248044},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_1m });
    var eng_1m = try Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .options_json = "",
        .context_window = 1_048_576,
        .max_concurrent = 2048,
    });
    defer eng_1m.close();
    try testing.expectEqual(@as(u32, 1_048_576), eng_1m.context_window);
    try testing.expectEqual(@as(u32, 2047), eng_1m.max_concurrent);
}
