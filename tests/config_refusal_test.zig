// SPDX-License-Identifier: Apache-2.0
//! A value of a config file that is refused, with the text that the user reads (#411): the file, the whole key, the value
//! and what is allowed. One row for every place that refuses. The rows for the list of tensors in `quantization` and for
//! the draft model need weights and are in `plan_open_test.zig`.

const std = @import("std");
const qwen4 = @import("qwen4");
const abi = qwen4.vtable;

const testing = std.testing;
const io = std.Io.Threaded.global_single_threaded.io();

const HEAD = "{\"model_type\":\"qwen4_moe\",";
const SIZES = "\"vocab_size\":512,\"hidden_size\":2048,\"num_hidden_layers\":4,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256";
const BASE = HEAD ++ SIZES ++ ",";
const PLE = BASE ++ "\"ple_layer_ids\":[1],";
const HINT = BASE ++ "\"hint4l_quant\":";
const HINT8 = "{\"expert_format\":\"hint8\"}";
const HINT4V2 = "{\"expert_format\":\"hint4v2-g16-m8\"}";
const HINT5V2 = "{\"expert_format\":\"hint5v2-g16-m8\"}";

const TABLE4 = "\"halfbits-s384-o192-ns16-nd16-b13-d18-abs\"";
const TABLE5 = "\"halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs\"";
const EXPERT_FORMATS = "\"hint8\", \"hint4l-g16\", \"hint2v2-g8-m5\", or \"hint3v2-g16-m8\" to \"hint6v2-g16-m8\"";
const TRUNK_FORMATS = "\"hint8\", or \"hint4v2-g16-m8\" to \"hint6v2-g16-m8\"";
const PLE_FORMATS = "\"L4G16M8-B128F-V2\", \"L4G16-B128F\" or \"L4G16M8-B128F\"";
const MODEL_TYPES = "one of \"qwen4\", \"qwen4_moe\", \"qwen4_moe_text\", \"qwen4_dense\"";
const JSON_OBJECT = "it must be one JSON object, without a key that is there twice";
const U32 = "it must be a whole number from 0 to 4294967295";
const F32 = "it must be a number in the range of a 32-bit float";
const EOS = "it must be a whole number up to 4294967295, or a list of them";

const Row = struct {
    /// The text of the file.
    json: []const u8,
    /// The refusal after the name of the file.
    why: []const u8,
};

const CONFIG = [_]Row{
    // The file and the kind of model.
    .{ .json = "{bad", .why = "the file is not valid JSON (SyntaxError), " ++ JSON_OBJECT },
    .{ .json = BASE ++ "\"hidden_size\":4096}", .why = "the file is not valid JSON (DuplicateField), " ++ JSON_OBJECT },
    .{ .json = "[]", .why = "the file is a list of 0 entries, it must be one JSON object" },
    .{ .json = "{}", .why = "model_type is missing, it must be " ++ MODEL_TYPES },
    .{ .json = "{\"model_type\":5}", .why = "model_type is 5, it must be " ++ MODEL_TYPES },
    .{ .json = "{\"model_type\":\"llama\"}", .why = "model_type is \"llama\", it must be " ++ MODEL_TYPES },
    .{ .json = BASE ++ "\"text_config\":\"x\"}", .why = "text_config is \"x\", it must be an object" },
    // Numbers.
    .{ .json = BASE ++ "\"hc_count\":-1}", .why = "hc_count is -1, " ++ U32 },
    .{ .json = BASE ++ "\"rms_norm_eps\":\"1e-5\"}", .why = "rms_norm_eps is \"1e-5\", " ++ F32 },
    .{ .json = BASE ++ "\"seed\":true}", .why = "seed is true, it must be a whole number from 0 to 18446744073709551615" },
    .{ .json = BASE ++ "\"rope_parameters\":{\"rope_theta\":\"1e7\"}}", .why = "rope_parameters.rope_theta is \"1e7\", " ++ F32 },
    .{ .json = BASE ++ "\"rope_scaling\":\"yarn\"}", .why = "rope_scaling is \"yarn\", it must be an object" },
    .{ .json = BASE ++ "\"ple_layer_ids\":2}", .why = "ple_layer_ids is 2, it must be a list" },
    .{ .json = HEAD ++ "\"vocab_size\":null}", .why = "vocab_size is missing, it must be a whole number above 0" },
    .{ .json = HEAD ++ "\"vocab_size\":512,\"hidden_size\":0,\"num_hidden_layers\":4,\"num_attention_heads\":16}", .why = "hidden_size is 0, it must be above 0" },
    .{ .json = HEAD ++ "\"vocab_size\":512,\"hidden_size\":2048,\"num_hidden_layers\":4,\"num_attention_heads\":3,\"num_key_value_heads\":2}", .why = "num_attention_heads is 3, it must be a multiple of num_key_value_heads (2)" },
    // Lists.
    .{ .json = BASE ++ "\"layer_types\":[\"full_attention\",2]}", .why = "layer_types[1] is 2, it must be the name of a kind of layer, for example \"full_attention\"" },
    .{ .json = BASE ++ "\"eos_token_id\":[7,\"8\"]}", .why = "eos_token_id[1] is \"8\", " ++ EOS },
    .{ .json = BASE ++ "\"eos_token_id\":4294967296}", .why = "eos_token_id is 4294967296, " ++ EOS },
    .{ .json = BASE ++ "\"ple_layer_ids\":[5]}", .why = "ple_layer_ids[0] is 5, it must be a layer from 1 to num_hidden_layers (4)" },
    .{ .json = BASE ++ "\"ple_conv_kernel_size\":0}", .why = "ple_conv_kernel_size is 0, it must be above 0" },
    // The table of the PLE.
    .{ .json = BASE ++ "\"ple_ngram_table\":\"x\"}", .why = "ple_ngram_table is \"x\", it must be an object" },
    .{ .json = BASE ++ "\"ple_ngram_table\":{\"dir\":\"../x\"}}", .why = "ple_ngram_table.dir is \"../x\", it must be one plain folder name" },
    .{ .json = BASE ++ "\"ple_ngram_table\":{\"dir\":5}}", .why = "ple_ngram_table.dir is 5, it must be one plain folder name" },
    .{ .json = BASE ++ "\"ple_ngram_table\":{\"repo\":\"a/b/c\"}}", .why = "ple_ngram_table.repo is \"a/b/c\", it must be one owner/repo id" },
    .{ .json = BASE ++ "\"ple_ngram_table\":{\"repo\":5}}", .why = "ple_ngram_table.repo is 5, it must be one owner/repo id" },
    .{ .json = BASE ++ "\"ple_ngram_table\":{\"sha256\":\"deadbeef\"}}", .why = "ple_ngram_table.sha256 is \"deadbeef\", it must be 64 hex characters" },
    .{ .json = BASE ++ "\"ple_ngram_table\":{\"sha256\":12345}}", .why = "ple_ngram_table.sha256 is 12345, it must be 64 hex characters" },
    .{ .json = BASE ++ "\"num_nextn_predict_layers\":0,\"mtp_num_hidden_layers\":2}", .why = "num_nextn_predict_layers is 0, it must be the same as mtp_num_hidden_layers (2)" },
    // The format of the PLE.
    .{ .json = BASE ++ "\"ple_ngram_quant\":null}", .why = "ple_ngram_quant is null, it must be an object" },
    .{ .json = BASE ++ "\"ple_ngram_quant\":{}}", .why = "ple_ngram_quant.format is missing, it must be " ++ PLE_FORMATS },
    .{ .json = BASE ++ "\"ple_ngram_quant\":{\"format\":\"L4G16-B128F-V2\"}}", .why = "ple_ngram_quant.format is \"L4G16-B128F-V2\", it must be " ++ PLE_FORMATS },
    .{ .json = BASE ++ "\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F-V2\"}}", .why = "ple_ngram_quant.lut is missing, it must be " ++ TABLE4 ++ " for the format \"L4G16M8-B128F-V2\"" },
    .{ .json = BASE ++ "\"ple_ngram_quant\":{\"format\":\"L4G16-B128F\",\"lut\":4}}", .why = "ple_ngram_quant.lut is 4, it must be \"HINT4_LUT_G16\" for the format \"L4G16-B128F\"" },
    .{ .json = BASE ++ "\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F\",\"row_bytes\":72}}", .why = "ple_ngram_quant.row_bytes is 72, it must be 76 for the format \"L4G16M8-B128F\"" },
    .{ .json = HINT ++ HINT5V2 ++ ",\"hint_v2\":{\"experts\":{\"format\":\"hint5v2-g16-m8\",\"layout\":\"L5G16M8-H256-B256F-V2\",\"table\":" ++ TABLE5 ++ "}},\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F\"}}", .why = "ple_ngram_quant.format is \"L4G16M8-B128F\", it must be \"L4G16M8-B128F-V2\", because hint4l_quant.expert_format is \"hint5v2-g16-m8\"" },
    // The format of a HINT pack.
    .{ .json = HINT ++ "null}", .why = "hint4l_quant is null, it must be an object" },
    .{ .json = HINT ++ "{}}", .why = "hint4l_quant.expert_format is missing, it must be " ++ EXPERT_FORMATS },
    .{ .json = HINT ++ "{\"expert_format\":4}}", .why = "hint4l_quant.expert_format is 4, it must be " ++ EXPERT_FORMATS },
    .{ .json = BASE ++ "\"hint8_quant\":{\"expert_format\":\"hint4l-g32\"}}", .why = "hint8_quant.expert_format is \"hint4l-g32\", it must be " ++ EXPERT_FORMATS },
    .{ .json = BASE ++ "\"hint8_quant\":\"x\"}", .why = "hint8_quant is \"x\", it must be an object" },
    .{ .json = HINT ++ HINT8 ++ ",\"hint8_quant\":{\"expert_format\":\"hint4l-g16\"}}", .why = "hint8_quant.expert_format is \"hint4l-g16\", it must be the same as hint4l_quant.expert_format (\"hint8\")" },
    .{ .json = HINT ++ "{\"expert_format\":\"hint8\",\"block_size\":\"256\"}}", .why = "hint4l_quant.block_size is \"256\", " ++ U32 },
    .{ .json = BASE ++ "\"hint8_quant\":{\"hadamard\":-1}}", .why = "hint8_quant.hadamard is -1, " ++ U32 },
    .{ .json = HINT ++ "{\"expert_format\":\"hint8\",\"trunk_format\":\"hint3v2-g16-m8\"}}", .why = "hint4l_quant.trunk_format is \"hint3v2-g16-m8\", it must be " ++ TRUNK_FORMATS },
    .{ .json = HINT ++ HINT4V2 ++ "}", .why = "hint4_v2.table is missing, it must be " ++ TABLE4 ++ ", because hint4l_quant.expert_format is \"hint4v2-g16-m8\"" },
    .{ .json = HINT ++ HINT4V2 ++ ",\"hint4_v2\":42}", .why = "hint4_v2 is 42, it must be an object" },
    .{ .json = HINT ++ HINT4V2 ++ ",\"hint4_v2\":{}}", .why = "hint4_v2.table is missing, it must be " ++ TABLE4 },
    .{ .json = HINT ++ HINT4V2 ++ ",\"hint4_v2\":{\"table\":\"b11\"}}", .why = "hint4_v2.table is \"b11\", it must be " ++ TABLE4 },
    .{ .json = HINT ++ HINT8 ++ ",\"hint4_v2\":{\"table\":" ++ TABLE4 ++ "}}", .why = "hint4_v2.table is " ++ TABLE4 ++ ", it must be absent, because hint4l_quant.expert_format is \"hint8\"" },
    .{ .json = BASE ++ "\"hint4_v2\":{\"table\":" ++ TABLE4 ++ "}}", .why = "hint4_v2.table is " ++ TABLE4 ++ ", it must be absent, because no expert_format is set" },
    .{ .json = HINT ++ HINT8 ++ ",\"hint_v2\":5}", .why = "hint_v2 is 5, it must be an object" },
    .{ .json = HINT ++ HINT5V2 ++ "}", .why = "hint_v2.experts is missing, it must be an object with the format, the layout and the table, because the format of the experts is \"hint5v2-g16-m8\"" },
    .{ .json = HINT ++ HINT5V2 ++ ",\"hint_v2\":{\"experts\":5}}", .why = "hint_v2.experts is 5, it must be an object" },
    .{ .json = HINT ++ HINT8 ++ ",\"hint_v2\":{\"trunk\":{}}}", .why = "hint_v2.trunk is an object, it must be absent, because the format of the trunk is \"hint8\"" },
    .{ .json = HINT ++ HINT5V2 ++ ",\"hint_v2\":{\"experts\":{\"format\":\"hint5v2-g16-m8\"}}}", .why = "hint_v2.experts.layout is missing, it must be \"L5G16M8-H256-B256F-V2\" for \"hint5v2-g16-m8\"" },
    .{ .json = HINT ++ HINT5V2 ++ ",\"hint_v2\":{\"experts\":{\"format\":5}}}", .why = "hint_v2.experts.format is 5, it must be \"hint5v2-g16-m8\" for \"hint5v2-g16-m8\"" },
    .{ .json = HINT ++ HINT5V2 ++ ",\"hint_v2\":{\"experts\":{\"bits\":4,\"format\":\"hint5v2-g16-m8\",\"layout\":\"L5G16M8-H256-B256F-V2\",\"table\":" ++ TABLE5 ++ "}}}", .why = "hint_v2.experts.bits is 4, it must be 5 for \"hint5v2-g16-m8\"" },
    .{ .json = HINT ++ HINT8 ++ ",\"hint_v2\":{\"down_proj\":{}}}", .why = "hint_v2.down_proj is an object, it must be absent: this engine knows only experts and trunk" },
    // The format of an MLX pack. The same value has four places.
    .{ .json = BASE ++ "\"quantization\":null}", .why = "quantization is null, it must be an object" },
    .{ .json = BASE ++ "\"quantization_config\":\"x\"}", .why = "quantization_config is \"x\", it must be an object" },
    .{ .json = BASE ++ "\"quantization_config\":{\"bits\":\"4\"}}", .why = "quantization_config.bits is \"4\", " ++ U32 },
    .{ .json = HEAD ++ "\"text_config\":{" ++ SIZES ++ ",\"quantization\":{\"group_size\":-1}}}", .why = "text_config.quantization.group_size is -1, " ++ U32 },
    .{ .json = HEAD ++ "\"text_config\":{" ++ SIZES ++ ",\"quantization_config\":{\"mode\":\"mxfp4\"}}}", .why = "text_config.quantization_config.mode is \"mxfp4\", it must be \"affine\"" },
    // Values that later code cannot use.
    .{ .json = HEAD ++ "\"vocab_size\":512,\"hidden_size\":2048,\"num_attention_heads\":16,\"num_hidden_layers\":257}", .why = "num_hidden_layers is 257, it must be at most 256" },
    .{ .json = HEAD ++ "\"vocab_size\":512,\"hidden_size\":2048,\"num_attention_heads\":16,\"num_hidden_layers\":129,\"layer_types\":[\"linear_attention\"]}", .why = "num_hidden_layers is 129, it must be at most 128 with layer_types" },
    .{ .json = HEAD ++ "\"vocab_size\":512,\"hidden_size\":2048,\"num_attention_heads\":16,\"num_hidden_layers\":129,\"full_attention_interval\":1}", .why = "full_attention_interval is 1, it must be large enough for at most 128 full-attention layers (129 of 129 layers are)" },
    .{ .json = BASE ++ "\"partial_rotary_factor\":-0.5}", .why = "partial_rotary_factor is -0.5, it must be from 0 to 1" },
    .{ .json = BASE ++ "\"rms_norm_eps\":0}", .why = "rms_norm_eps is 0, it must be above 0" },
    .{ .json = BASE ++ "\"rope_theta\":1e300}", .why = "rope_theta is 1e300, " ++ F32 },
    .{ .json = BASE ++ "\"hc_count\":4294967295}", .why = "hc_count is 4294967295, it must be at most 8192 for hidden_size 2048" },
    .{ .json = BASE ++ "\"num_experts\":8,\"num_experts_per_tok\":9}", .why = "num_experts_per_tok is 9, it must be at most num_experts (8)" },
    .{ .json = PLE ++ "\"ngram_size\":9}", .why = "ngram_size is 9, it must be from 2 to 8" },
    .{ .json = PLE ++ "\"heads_per_ngram\":17}", .why = "heads_per_ngram is 17, it must be from 1 to 16 for ngram_size 3" },
    .{ .json = PLE ++ "\"ngram_vocab_size_base\":1}", .why = "ngram_vocab_size_base is 1, it must be from 2 to 4294967295" },
    .{ .json = PLE ++ "\"make_ngram_vocab_size_divisible_by\":0}", .why = "make_ngram_vocab_size_divisible_by is 0, it must be from 1 to 4294967295" },
};

const GENERATION = [_]Row{
    .{ .json = "{bad", .why = "the file is not valid JSON (SyntaxError), " ++ JSON_OBJECT },
    .{ .json = "[]", .why = "the file is a list of 0 entries, it must be one JSON object" },
    .{ .json = "{\"eos_token_id\":[7,\"8\"]}", .why = "eos_token_id[1] is \"8\", " ++ EOS },
    .{ .json = "{\"eos_token_id\":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33]}", .why = "eos_token_id is a list of 33 entries, it must be at most 32 different tokens, in config.json and generation_config.json together" },
};

const TOKENIZER_CONFIG = [_]Row{
    .{ .json = "{bad", .why = "the file is not valid JSON (SyntaxError), " ++ JSON_OBJECT },
    .{ .json = "[]", .why = "the file is a list of 0 entries, it must be one JSON object" },
    .{ .json = "{\"chat_template\":5}", .why = "chat_template is 5, it must be a text, or a list of objects with a name and a template" },
    .{ .json = "{\"chat_template\":[\"x\"]}", .why = "chat_template[0] is \"x\", it must be an object with a name and a template" },
    .{ .json = "{\"added_tokens_decoder\":[]}", .why = "added_tokens_decoder is a list of 0 entries, it must be an object" },
    .{ .json = "{\"added_tokens_decoder\":{\"x\":{}}}", .why = "added_tokens_decoder.x is an object, it must be under the id of a token, a whole number" },
    .{ .json = "{\"added_tokens_decoder\":{\"5\":{}}}", .why = "added_tokens_decoder.5.content is missing, it must be the text of the token" },
};

const TOKENIZER = [_]Row{
    .{ .json = "{bad", .why = "the file is not valid JSON (SyntaxError), " ++ JSON_OBJECT },
    .{ .json = "[]", .why = "the file is a list of 0 entries, it must be one JSON object" },
};

/// `tokenizer_config.json` beside a `tiktoken.model`, which needs more of it.
const TIKTOKEN = [_]Row{
    .{ .json = "{}", .why = "pretokenize_regex is missing, it must be a text, the regex that splits the input for tiktoken.model" },
    .{ .json = "{\"pretokenize_regex\":5}", .why = "pretokenize_regex is 5, it must be a text, the regex that splits the input for tiktoken.model" },
    .{ .json = "{\"pretokenize_regex\":\"x\"}", .why = "added_tokens_decoder is missing, it must be an object with the special tokens for tiktoken.model" },
    .{ .json = "{\"pretokenize_regex\":\"x\",\"added_tokens_decoder\":{\"x\":{}}}", .why = "added_tokens_decoder.x is an object, it must be under the id of a token, a whole number" },
};

test "config refusal (#411, #418): load_bytes and open name the file, the key, the value and what is allowed" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Host = struct {
        fn log(_: *anyopaque, _: *const abi.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: abi.Host = .{ .ctx = @ptrCast(&dummy), .log = Host.log, .wake = Host.wake };
    const vt = abi.loadVtableV3();
    const served = HINT ++ "{\"expert_format\":\"hint8\"},\"num_experts\":8,\"num_experts_per_tok\":8,\"moe_intermediate_size\":512,\"shared_expert_intermediate_size\":512}";

    var wrong: u32 = 0;
    for ([_]struct { file: []const u8, rows: []const Row, ranks: bool = false }{
        .{ .file = "config.json", .rows = &CONFIG },
        .{ .file = "generation_config.json", .rows = &GENERATION },
        .{ .file = "tokenizer_config.json", .rows = &TOKENIZER_CONFIG },
        .{ .file = "tokenizer_config.json", .rows = &TIKTOKEN, .ranks = true },
        .{ .file = "tokenizer.json", .rows = &TOKENIZER },
    }) |f| for (f.rows) |row| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = served });
        if (f.ranks) try tmp.dir.writeFile(io, .{ .sub_path = "tiktoken.model", .data = "YQ== 0\nYg== 1\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = f.file, .data = row.json });
        const args: abi.Open = .{
            .model_dir = abi.Str.of(try tmp.dir.realPathFileAlloc(io, ".", a)),
            .model_type = abi.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = .{},
            .host = &host,
        };
        const want = try std.fmt.allocPrint(a, "{s}: {s}", .{ f.file, row.why });
        var bytes: u64 = 0;
        var info: abi.QsModelInfo = .{};
        var opened: abi.Verdict = .{};
        if (vt.open.?(&args, &info, &opened)) |h| vt.close.?(h);
        const loaded = vt.load_bytes.?(&args, &bytes);
        for ([_]*const abi.Verdict{ &loaded, &opened }, [_][]const u8{ "load_bytes", "open" }) |verdict, call| {
            if (verdict.code == .unsupported and std.mem.eql(u8, verdict.whySlice(), want)) continue;
            std.debug.print("{s} of {s}\nwant: {s}\ngot:  {s}: {s}\n", .{ call, row.json, want, @tagName(verdict.code), verdict.whySlice() });
            wrong += 1;
        }
    };
    try testing.expectEqual(@as(u32, 0), wrong);

    // What is wrong with the call, or with a file that is not JSON, is the same for both, too.
    for ([_]struct { settings: []const u8 = "", options: []const u8 = "", ranks: []const u8 = "", why: []const u8 }{
        .{ .settings = "{}", .why = "settings_json" },
        .{ .options = "{\"route\":5}", .why = "route" },
        .{ .options = "{\"ple_mode\":\"disk\"}", .why = "ple_mode" },
        .{ .ranks = "no ranks", .why = "malformed tiktoken.model" },
    }) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        // Both name the call before they read the folder.
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = if (c.ranks.len > 0) served else "{bad" });
        if (c.ranks.len > 0) {
            try tmp.dir.writeFile(io, .{ .sub_path = "tiktoken.model", .data = c.ranks });
            try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"pretokenize_regex\":\"x\",\"added_tokens_decoder\":{\"5\":{\"content\":\"a\"}}}" });
        }
        const args: abi.Open = .{
            .model_dir = abi.Str.of(try tmp.dir.realPathFileAlloc(io, ".", a)),
            .model_type = abi.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = abi.Str.of(c.settings),
            .options_json = abi.Str.of(c.options),
            .host = &host,
        };
        var bytes: u64 = 0;
        var info: abi.QsModelInfo = .{};
        var opened: abi.Verdict = .{};
        try testing.expect(vt.open.?(&args, &info, &opened) == null);
        const loaded = vt.load_bytes.?(&args, &bytes);
        try testing.expect(std.mem.indexOf(u8, opened.whySlice(), c.why) != null);
        try testing.expectEqualStrings(opened.whySlice(), loaded.whySlice());
        try testing.expectEqual(opened.code, loaded.code);
    }
}

test "config refusal (#411): one function returns the error" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var src = try std.Io.Dir.cwd().openDir(io, "src", .{ .iterate = true });
    defer src.close(io);
    var files = try src.walk(a);
    var found: u32 = 0;
    while (try files.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const text = try src.readFileAlloc(io, entry.path, a, .limited(4 << 20));
        var in_test = false;
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |line| {
            if (std.mem.startsWith(u8, line, "test ")) in_test = true;
            if (std.mem.eql(u8, line, "}")) in_test = false;
            if (std.mem.startsWith(u8, std.mem.trimStart(u8, line, " "), "//")) continue;
            const name = "error.ConfigRefused";
            const at = std.mem.indexOf(u8, line, name) orelse continue;
            // A comparison and an arm of a switch only read the error.
            if (in_test or std.mem.endsWith(u8, line[0..at], "!= ") or std.mem.startsWith(u8, line[at + name.len ..], " =>")) continue;
            found += 1;
            if (!std.mem.eql(u8, entry.path, "shared/config_refusal.zig")) std.debug.print("src/{s}: {s}\n", .{ entry.path, line });
        }
    }
    try testing.expectEqual(@as(u32, 1), found);
}
