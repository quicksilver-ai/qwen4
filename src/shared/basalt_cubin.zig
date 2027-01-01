// SPDX-License-Identifier: Apache-2.0
//! CUDA `.cubin` symbol resolver and SHA-256 manifest verifier for Basalt kernels.
//!
//! - Uses the single shared `elf64.zig` ELF64 reader (no duplicate header/section walks).
//! - Pins every loaded `.cubin` against `cubin.manifest` (Basalt commit `14a54d72`, GPU SM
//!   architecture `sm_120`/`sm_120a`/`sm_121`/`sm_121a`, and per-file SHA-256 digest).
//! - Strips file-private (`namespace {}`) nvcc anonymous-namespace hashes when resolving
//!   `STT_FUNC` symbols inside verified cubins.

const std = @import("std");
const elf = std.elf;
const elf64 = @import("elf64.zig");

pub const EXPECTED_BASALT_COMMIT = "14a54d72";
pub const MANIFEST_FILENAME = "cubin.manifest";
pub const MANIFEST_HEADER = "# qwen4-cuda-cubin-manifest v1";

pub const Error = error{
    InvalidCubin,
    SymbolNotFound,
    AmbiguousSymbol,
    InvalidCubinManifest,
    CubinArchMismatch,
    UnpinnedCubin,
    CubinChecksumMismatch,
    OutOfMemory,
};

/// Returns true if `mangled` matches `needle` after stripping any `_GLOBAL__N__<digits/hex/ident>`
/// or `_NV_ANON_NAMESPACE` anonymous-namespace length-prefixed component from both strings.
pub fn matchesNormalized(mangled: []const u8, needle: []const u8) bool {
    if (std.mem.eql(u8, mangled, needle)) return true;
    var mi: usize = 0;
    var ni: usize = 0;
    while (true) {
        while (mi < mangled.len) {
            if (skipAnonComponent(mangled, mi)) |next_mi| {
                mi = next_mi;
                continue;
            }
            break;
        }
        while (ni < needle.len) {
            if (skipAnonComponent(needle, ni)) |next_ni| {
                ni = next_ni;
                continue;
            }
            break;
        }
        if (mi >= mangled.len or ni >= needle.len) return mi == mangled.len and ni == needle.len;
        if (mangled[mi] != needle[ni]) return false;
        mi += 1;
        ni += 1;
    }
}

fn skipAnonComponent(s: []const u8, at: usize) ?usize {
    if (at >= s.len or s[at] < '1' or s[at] > '9') return null;
    var i = at;
    var comp_len: usize = 0;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {
        comp_len = std.math.mul(usize, comp_len, 10) catch return null;
        comp_len = std.math.add(usize, comp_len, s[i] - '0') catch return null;
        if (comp_len > s.len) return null;
    }
    if (i == at or comp_len > s.len - i) return null;
    const comp = s[i .. i + comp_len];
    if (std.mem.startsWith(u8, comp, "_GLOBAL__N__") or
        std.mem.eql(u8, comp, "_NV_ANON_NAMESPACE"))
    {
        return i + comp_len;
    }
    return null;
}

fn findUniqueFunc(
    cubin: []const u8,
    ctx: anytype,
    comptime matches: fn (@TypeOf(ctx), [:0]const u8) bool,
) Error![:0]const u8 {
    const parsed = elf64.Elf64.parse(cubin) catch return error.InvalidCubin;
    const State = struct {
        user_ctx: @TypeOf(ctx),
        found: ?[:0]const u8 = null,

        fn onFunc(self: *@This(), name_z: [:0]const u8, _: elf.Elf64_Sym) anyerror!void {
            if (matches(self.user_ctx, name_z)) {
                if (self.found != null) return error.AmbiguousSymbol;
                self.found = name_z;
            }
        }
    };
    var st: State = .{ .user_ctx = ctx };
    parsed.forEachFuncSymbol(elf.SHT_SYMTAB, &st, State.onFunc) catch |err| switch (err) {
        error.AmbiguousSymbol => return error.AmbiguousSymbol,
        else => return error.InvalidCubin,
    };
    return st.found orelse error.SymbolNotFound;
}

/// Finds the exact null-terminated mangled `STT_FUNC` symbol inside `cubin` matching `needle`
/// (exact or normalized with anonymous-namespace hashes removed).
pub fn findFunctionSymbol(cubin: []const u8, needle: []const u8) Error![:0]const u8 {
    const Ctx = struct {
        needle: []const u8,
        fn match(c: @This(), name_z: [:0]const u8) bool {
            return matchesNormalized(name_z, c.needle);
        }
    };
    return findUniqueFunc(cubin, Ctx{ .needle = needle }, Ctx.match);
}

/// Finds the unique `STT_FUNC` symbol inside `cubin` whose name contains all substrings in
/// `parts` in order.
pub fn findFunctionContaining(cubin: []const u8, parts: []const []const u8) Error![:0]const u8 {
    const Ctx = struct {
        parts: []const []const u8,
        fn match(c: @This(), name_z: [:0]const u8) bool {
            var pos: usize = 0;
            for (c.parts) |part| {
                const idx = std.mem.indexOfPos(u8, name_z, pos, part) orelse return false;
                pos = idx + part.len;
            }
            return true;
        }
    };
    return findUniqueFunc(cubin, Ctx{ .parts = parts }, Ctx.match);
}

pub const RefDigest = struct {
    name: []const u8,
    sha256_hex: *const [64]u8,
};

/// Committed reference SHA-256 digests for all 37 cubins (36 Basalt v0.11.0 `14a54d72` +
/// `qwen4_cuda_kgdag.cubin`, CUDA 13.2 `V13.2.78`) targeting `sm_120a`.
pub const REF_DIGESTS_SM120A = [_]RefDigest{
    .{ .name = "dense_sk.cubin", .sha256_hex = "1f0224866cdcad35a7de26416c843ce96ef7eea6db5b237cf6a83009cfb03e54" },
    .{ .name = "dense_w8a8.cubin", .sha256_hex = "d430bdc0079d8c166b800bbc1c7ff7ef37431f45051a734dbef20328f860915e" },
    .{ .name = "fp8_gemm.cubin", .sha256_hex = "676509b5c0576801dbfd25d7a49b9bee73408313103cf90e63ca449501faa23d" },
    .{ .name = "gdn_prompt.cubin", .sha256_hex = "ff91fdf2d3dfa67a24812329afbb3f225e24b583353e8268c25f9eae6a6bda6a" },
    .{ .name = "gdn_window.cubin", .sha256_hex = "b62b69a3e28bb5b2f0a33690358c92ac351ee99cf50e2a4f4018bae8945c571f" },
    .{ .name = "gemm.cubin", .sha256_hex = "11fde02818492dd26e2ab93436584c8e7a431d05f01a6e26966ab813a59828d1" },
    .{ .name = "hc_fp8_mix.cubin", .sha256_hex = "33d55594c294216f971b8d36648b643d929d342acfb5a84ce3f437ea2a23e149" },
    .{ .name = "i8_gemm.cubin", .sha256_hex = "f0c5b9ab0fdf7b846fa264c1f8b3e90e988b2028005b8a6c6ecd891fe2142c47" },
    .{ .name = "i8p_head.cubin", .sha256_hex = "0f86b0093d8621f38a6cfff8e6be391d27e33a96e1d47d178bfc347a2f2254e7" },
    .{ .name = "iq_kernels.cubin", .sha256_hex = "77ecffc9b26811b3d481ca2d087ae1ad21feabb6b26e4ccc3a05bf57d502fecb" },
    .{ .name = "kernels.cubin", .sha256_hex = "60e8bb1f69c12cff7fd8712a954e4aaa42811088755d51c01f1100ad9f60c61a" },
    .{ .name = "mid_chain_a3b.cubin", .sha256_hex = "d446c74c5f679411c34d261b9796a1d116cd9a3fcbb6fbf6944fcaad1cf7fb49" },
    .{ .name = "mmq_q8_0.cubin", .sha256_hex = "14893c97a172a4cfcc5f4f277d78e25b99f06d97a4401e2520edcf93d66a6d10" },
    .{ .name = "moe_fp4.cubin", .sha256_hex = "0b431055e6fb3c326405e536b18d3d2b867476900d22c6a2789ffa01b232171f" },
    .{ .name = "moe_fused.cubin", .sha256_hex = "e56499d2a18a37d7725b2b0397aa1d2294e80dc550126411e16c6cef7ed168f3" },
    .{ .name = "moe_tile.cubin", .sha256_hex = "adede74203bddeffc391d980c65a8959a4f6de8a5f40d88c75d3e54caba87102" },
    .{ .name = "native_bf16.cubin", .sha256_hex = "638d6f13f989712c5bd365df3daacafd26f81ac1ca7dafb4d3e26b98403aff55" },
    .{ .name = "native_gr_postops.cubin", .sha256_hex = "2445745858837b60e837b167a54dc07988ee4bcb0453e04a62e39107ca2c2cac" },
    .{ .name = "native_mmvq.cubin", .sha256_hex = "6a44b47bf13225007e06632a2152379a6cdbde3ba6e6290fa45b23b1e049de15" },
    .{ .name = "native_moe.cubin", .sha256_hex = "b50e4a07ed07e2c14e3d9a37a586e9c5ef0611f4f2bdbf2d8f013691a99164f2" },
    .{ .name = "native_ple_postops.cubin", .sha256_hex = "e5739c11eb66a832ee351f22c1e68d8d3547c12367cde0ef9f1704932d0ea3f6" },
    .{ .name = "native_qsa.cubin", .sha256_hex = "aeb7ebb8b51573534852a2fe344c56d61dead8c3080cf246a4e89dcf2316570b" },
    .{ .name = "native_qsa_indexer.cubin", .sha256_hex = "a40b58e230cc9cf5b7f6c2eea0edb37fd71e6116b6d1aea9f7df1dce8dbbd693" },
    .{ .name = "native_router.cubin", .sha256_hex = "fa78bac894a47a51e1467982a0f944c2e6c20729ca133aa6641eaed3a87c19ef" },
    .{ .name = "q5k_head.cubin", .sha256_hex = "8120c41b8593e5da367355c28b7b285b43151d6e1348aa0ea95f4a7bb74c85a0" },
    .{ .name = "qsa_dec_attn.cubin", .sha256_hex = "2808e3a3172a7cc6309390a0e6446fb02688efbe8ab90601b6a53e2a885b0af3" },
    .{ .name = "qsa_dec_fused.cubin", .sha256_hex = "8c6835c99dae906ef2f1346951ce40544cdfe943be3031d87d5f77efaecb93c8" },
    .{ .name = "qsa_prompt_union.cubin", .sha256_hex = "6b74f67faa547d7efaae380513e317dfecdd4845bacae1c7cea7bdd1b21bbd8a" },
    .{ .name = "qsa_select.cubin", .sha256_hex = "62cd4e4575d4a4f95ef2126b15fca38ce9048a4c13fc10ab35f67dd43f316ebd" },
    .{ .name = "qsa_topk_part.cubin", .sha256_hex = "552446d1b94ef56c7adcd9d74295db7589cefa9cb36960685400cb6b099b105b" },
    .{ .name = "quantize.cubin", .sha256_hex = "9cc5008dbeb6fb1db181e5090124e0c4956d0c3fd71d97470ad214f9605f6d3f" },
    .{ .name = "quantize_act.cubin", .sha256_hex = "6e8973604bd55df1371ea2f927a318173a2b39516e3a4d9dd9f825af1cd0595a" },
    .{ .name = "qwen4_cuda_kgdag.cubin", .sha256_hex = "7e6e7829fc28af009f00bf950485bdf9c1ccee7ca99c1de8d4b94aececa01cc6" },
    .{ .name = "s2_expert_grouped.cubin", .sha256_hex = "db2adde9ab0ce167be6e054b0625549ba6fcd573a24528e4c474e3a765c3544b" },
    .{ .name = "sampler.cubin", .sha256_hex = "5c30260afc96e404ab29fe3a6e0519622597e8863613080ccf99b2c0bb5103a4" },
    .{ .name = "shared_expert.cubin", .sha256_hex = "f70021a615d9e6e9697272f74a03454e094f979670b22ba3fc8345c1bd12f995" },
    .{ .name = "verify_kernels.cubin", .sha256_hex = "19bd7c6f72d30cac069eb8366a39189e2ab0e5c3515d1deb6242e25cc1a58264" },
};

/// Committed reference SHA-256 digests for all 37 cubins (36 Basalt v0.11.0 `14a54d72` +
/// `qwen4_cuda_kgdag.cubin`, CUDA 13.2 `V13.2.78`) targeting `sm_121a` (GB10 DGX Spark).
pub const REF_DIGESTS_SM121A = [_]RefDigest{
    .{ .name = "dense_sk.cubin", .sha256_hex = "b699500dde33a34699adc3dd32c2d61ed66c0d559ccc3b6200666f5f7a190749" },
    .{ .name = "dense_w8a8.cubin", .sha256_hex = "5e7395a20e8bf6bf9ed1fa68ccf4b4bece9c3347d7a2774af9d59e6d588ebcbf" },
    .{ .name = "fp8_gemm.cubin", .sha256_hex = "9b6ec124f0d9de2c06a216025a99146584d7ae9936c80771340d19d65aaeb4fa" },
    .{ .name = "gdn_prompt.cubin", .sha256_hex = "8354ccbdceabcb380e52d577d78f31114c4463d2f62ce756320b458964a205c0" },
    .{ .name = "gdn_window.cubin", .sha256_hex = "c4c6b7f7660f5b583dd2b2de78949a2486b3f22fbdbd52549ac4bb4657998d58" },
    .{ .name = "gemm.cubin", .sha256_hex = "6c28274f309ef2b0318851b97dee2502d76020a121b0b8826e6953505fc5b5d5" },
    .{ .name = "hc_fp8_mix.cubin", .sha256_hex = "82a50c5e78dc384e8b0a26e720891269b5d6fbf38011013141cddae7253f95c3" },
    .{ .name = "i8_gemm.cubin", .sha256_hex = "f509777ecc415d50d6adf6b5e4a458a1e2e545a81f59c1f5b8d3ceb0c8d3964b" },
    .{ .name = "i8p_head.cubin", .sha256_hex = "3659e63a74268bc0e96873a0cdb08500f6ba69c07602b6d39138097ee60b0a7d" },
    .{ .name = "iq_kernels.cubin", .sha256_hex = "3d203c63d4e599d6c9f0ca7102bf02b86759e373eff943e99c355bab710c819e" },
    .{ .name = "kernels.cubin", .sha256_hex = "695e9b465e33f165b51a493d78205e710cf9b2a94bd3119b58dc7131fb9e8852" },
    .{ .name = "mid_chain_a3b.cubin", .sha256_hex = "4e6f186866f40d3938eb0e897827d0783fca373d7a1e0fb5c4f9099ac42cfec9" },
    .{ .name = "mmq_q8_0.cubin", .sha256_hex = "448999fb4455ae7af34a6d8b76a36fb3be5355332f86af5fdb228fe560e0d650" },
    .{ .name = "moe_fp4.cubin", .sha256_hex = "81741ce84ae02160705b2bcc1e8e79c34f2e10c815ee835ea86d9d659dc0ece7" },
    .{ .name = "moe_fused.cubin", .sha256_hex = "6917394f230b953f7e23f7e9675883dae04b190374c0911c335c5d311348e24d" },
    .{ .name = "moe_tile.cubin", .sha256_hex = "4f3ea4c6c05712750a5eb49adbadda3dc388da5070fad2ff661e737477bcaf89" },
    .{ .name = "native_bf16.cubin", .sha256_hex = "a7232029526189beb9474b009356725d9e1b1974faf5e6971d6b6e1cb8409130" },
    .{ .name = "native_gr_postops.cubin", .sha256_hex = "56eedd1434abc27b5634598d8a9117405ac1307e3b623dc9bb81a398b1bf9ed0" },
    .{ .name = "native_mmvq.cubin", .sha256_hex = "b9845bc32b9051ccfce1cd72068a9b8c5518c18197c8b47be3e792ce3c52b10d" },
    .{ .name = "native_moe.cubin", .sha256_hex = "083898e7cacf3edb99e6c678d9b06f0b00400f528a04e36245b38e7f3dae01b7" },
    .{ .name = "native_ple_postops.cubin", .sha256_hex = "e0d55f8b9018634772c9fbd809b23344b34a04d9ac0a038bb5896ddbacca0062" },
    .{ .name = "native_qsa.cubin", .sha256_hex = "397c5ac4ea1659e652e70a4ce3d30d5f8ec4e0842f7ddecfc565429d00992556" },
    .{ .name = "native_qsa_indexer.cubin", .sha256_hex = "3661f5ebd1cf7a38153f56bef5c8f69ea10badf39779ffeda88f84bbd8e6020e" },
    .{ .name = "native_router.cubin", .sha256_hex = "10dbac084aafee5e1c0cc741f9d9253461ebcda4ce340325bb5fe377e9fce767" },
    .{ .name = "q5k_head.cubin", .sha256_hex = "a43fbb0a1ea57c5495a89ef0e685b8078b50dfe9ff329d7c0f5b878b04bf6468" },
    .{ .name = "qsa_dec_attn.cubin", .sha256_hex = "2ea2ca1c7c20b08ae31aaba67751e8ed86e679512047957ce36565167a15e20d" },
    .{ .name = "qsa_dec_fused.cubin", .sha256_hex = "2b6bca18ea497d0f383ef557c13d22b6dd0da727d921ac67a9811a568bef5dc8" },
    .{ .name = "qsa_prompt_union.cubin", .sha256_hex = "cc1fbd80a3876a767ad63ee02e4360a441630d1f979c7bf915272cbbe2d0cb7e" },
    .{ .name = "qsa_select.cubin", .sha256_hex = "d679351ba24147b2b4f31c2134d2770abc8eee7537cf126d0a452b00eb507d35" },
    .{ .name = "qsa_topk_part.cubin", .sha256_hex = "5280228c0c5d0c161ed076abdce544b566fcb11eface9afe863ce53f5a76d066" },
    .{ .name = "quantize.cubin", .sha256_hex = "82723fef98147b12c7f8ba6a23613c99eb495255fd90dc572af6eb8ba46256b3" },
    .{ .name = "quantize_act.cubin", .sha256_hex = "9fb5ae0dc4813fd282797be7946b33f76276bb1855a72a9afa5cb9db9ddf0440" },
    .{ .name = "qwen4_cuda_kgdag.cubin", .sha256_hex = "4bae73429ffe26e471e584ec4208a04e40db6bd2a00f02b2a32569424ba63330" },
    .{ .name = "s2_expert_grouped.cubin", .sha256_hex = "709884f41c5a83ea57ad6ae9c8312a0fe5674bf81acd3418ad619ea42077f6cf" },
    .{ .name = "sampler.cubin", .sha256_hex = "6a9c5a7de2df09fb987c1c75d9251a7ad1975d98fdb5fb3572976b04eff9286d" },
    .{ .name = "shared_expert.cubin", .sha256_hex = "e8fe7ebab46d05b1828371f65488e8cba44d707e3eadc1ca0f59a97d417b1bee" },
    .{ .name = "verify_kernels.cubin", .sha256_hex = "59ddfc6da3f438c12f8163e17b62e906339d258ca67c8022a0d3efe8a86dbd62" },
};

pub fn referenceDigestsForArch(arch: []const u8) ?[]const RefDigest {
    if (std.mem.eql(u8, arch, "sm_120a") or std.mem.eql(u8, arch, "sm_120")) return &REF_DIGESTS_SM120A;
    if (std.mem.eql(u8, arch, "sm_121a") or std.mem.eql(u8, arch, "sm_121")) return &REF_DIGESTS_SM121A;
    return null;
}

/// Pinned SHA-256 + Basalt version + SM architecture manifest (`cubin.manifest`).
pub const Manifest = struct {
    gpa: std.mem.Allocator,
    basalt_commit: []u8,
    arch: []u8,
    digests: std.StringHashMapUnmanaged([32]u8) = .empty,

    pub fn deinit(self: *Manifest) void {
        var it = self.digests.iterator();
        while (it.next()) |e| self.gpa.free(e.key_ptr.*);
        self.digests.deinit(self.gpa);
        self.gpa.free(self.basalt_commit);
        self.gpa.free(self.arch);
        self.* = undefined;
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) Error!Manifest {
        var lines = std.mem.tokenizeAny(u8, text, "\r\n");
        const first = std.mem.trim(u8, lines.next() orelse "", " \t");
        if (!std.mem.eql(u8, first, MANIFEST_HEADER)) return error.InvalidCubinManifest;

        var commit: ?[]const u8 = null;
        var arch: ?[]const u8 = null;
        var digests: std.StringHashMapUnmanaged([32]u8) = .empty;
        errdefer {
            var it = digests.iterator();
            while (it.next()) |e| gpa.free(e.key_ptr.*);
            digests.deinit(gpa);
        }

        while (lines.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t");
            if (line.len == 0 or line[0] == '#') continue;
            if (std.mem.startsWith(u8, line, "basalt_commit ")) {
                const v = std.mem.trim(u8, line["basalt_commit ".len..], " \t");
                if (v.len == 0 or commit != null) return error.InvalidCubinManifest;
                commit = v;
                continue;
            }
            if (std.mem.startsWith(u8, line, "arch ")) {
                const v = std.mem.trim(u8, line["arch ".len..], " \t");
                if (v.len == 0 or arch != null) return error.InvalidCubinManifest;
                arch = v;
                continue;
            }
            var parts = std.mem.tokenizeAny(u8, line, " \t");
            const hex = parts.next() orelse return error.InvalidCubinManifest;
            const file_name = parts.next() orelse return error.InvalidCubinManifest;
            if (parts.next() != null) return error.InvalidCubinManifest;
            if (hex.len != 64 or file_name.len == 0) return error.InvalidCubinManifest;
            if (std.mem.indexOfAny(u8, file_name, "/\\") != null) return error.InvalidCubinManifest;
            var digest: [32]u8 = undefined;
            _ = std.fmt.hexToBytes(&digest, hex) catch return error.InvalidCubinManifest;
            if (digests.contains(file_name)) return error.InvalidCubinManifest;
            const key = try gpa.dupe(u8, file_name);
            errdefer gpa.free(key);
            try digests.put(gpa, key, digest);
        }

        const c = commit orelse return error.InvalidCubinManifest;
        const a = arch orelse return error.InvalidCubinManifest;
        if (!std.mem.eql(u8, c, EXPECTED_BASALT_COMMIT)) return error.InvalidCubinManifest;
        if (digests.count() == 0) return error.InvalidCubinManifest;

        const commit_dup = try gpa.dupe(u8, c);
        errdefer gpa.free(commit_dup);
        const arch_dup = try gpa.dupe(u8, a);
        return .{
            .gpa = gpa,
            .basalt_commit = commit_dup,
            .arch = arch_dup,
            .digests = digests,
        };
    }

    /// Checks that the manifest's `arch` (`sm_<major><minor>` or `sm_<major><minor>a`) matches the
    /// active CUDA device's compute capability (refuses e.g. `sm_120a` cubins on `sm_121` GB10).
    pub fn verifyArchForDevice(self: *const Manifest, cc_major: u32, cc_minor: u32) Error!void {
        var plain_buf: [16]u8 = undefined;
        var accel_buf: [16]u8 = undefined;
        const plain = std.fmt.bufPrint(&plain_buf, "sm_{d}{d}", .{ cc_major, cc_minor }) catch return error.CubinArchMismatch;
        const accel = std.fmt.bufPrint(&accel_buf, "sm_{d}{d}a", .{ cc_major, cc_minor }) catch return error.CubinArchMismatch;
        if (!std.mem.eql(u8, self.arch, plain) and !std.mem.eql(u8, self.arch, accel)) {
            return error.CubinArchMismatch;
        }
    }

    /// Verifies that every pinned Basalt `14a54d72` cubin in the manifest matches the committed
    /// per-architecture reference SHA-256 table, refusing cubins compiled from a different Basalt
    /// checkout even if `basalt_commit 14a54d72` was forged in `cubin.manifest`.
    pub fn verifyAgainstCommittedReference(self: *const Manifest) Error!void {
        const refs = referenceDigestsForArch(self.arch) orelse return error.CubinArchMismatch;
        if (self.digests.count() != refs.len) return error.UnpinnedCubin;
        for (refs) |ref| {
            const actual = self.digests.get(ref.name) orelse return error.UnpinnedCubin;
            var expected: [32]u8 = undefined;
            _ = std.fmt.hexToBytes(&expected, ref.sha256_hex) catch return error.InvalidCubinManifest;
            if (!std.mem.eql(u8, &actual, &expected)) return error.CubinChecksumMismatch;
        }
    }

    /// Verifies this on-disk manifest against the build-time embedded `cubin.manifest` text(s)
    /// produced by `zig build -Dprecompile-cuda=true` from the content-hashed `.basalt` tarball.
    /// Fails closed if `self.arch` has no embedded manifest, any cubin is missing/extra, or any
    /// SHA-256 digest differs from the build-time embedded manifest.
    pub fn verifyAgainstEmbeddedManifests(self: *const Manifest, embedded_texts: []const []const u8) Error!void {
        for (embedded_texts) |text| {
            var emb = try Manifest.parse(self.gpa, text);
            defer emb.deinit();
            if (!std.mem.eql(u8, emb.arch, self.arch)) continue;
            if (!std.mem.eql(u8, emb.basalt_commit, self.basalt_commit)) return error.InvalidCubinManifest;
            var it = emb.digests.iterator();
            while (it.next()) |entry| {
                const actual = self.digests.get(entry.key_ptr.*) orelse return error.UnpinnedCubin;
                if (!std.mem.eql(u8, &actual, entry.value_ptr)) return error.CubinChecksumMismatch;
            }
            if (self.digests.count() != emb.digests.count()) return error.UnpinnedCubin;
            return;
        }
        return error.CubinArchMismatch;
    }

    /// Verifies that `file_name` is pinned in the manifest and `bytes` matches its SHA-256 digest.
    pub fn verifyFile(self: *const Manifest, file_name: []const u8, bytes: []const u8) Error!void {
        const expected = self.digests.get(file_name) orelse return error.UnpinnedCubin;
        var actual: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &actual, .{});
        if (!std.mem.eql(u8, &actual, &expected)) return error.CubinChecksumMismatch;
    }
};

test "basalt_cubin: strips anonymous namespace hash component" {
    try std.testing.expect(matchesNormalized(
        "_ZN6basalt7kernels44_GLOBAL__N__a2569b2d_11_i8p_head_cu_9d73f7da15i8p_pack_kernelEPhl",
        "_ZN6basalt7kernels15i8p_pack_kernelEPhl",
    ));
    try std.testing.expect(matchesNormalized(
        "_ZN6basalt7kernels44_GLOBAL__N__a2569b2d_11_i8p_head_cu_9d73f7da15i8p_pack_kernelEPhl",
        "_ZN6basalt7kernels44_GLOBAL__N__deadbeef_11_i8p_head_cu_1234567815i8p_pack_kernelEPhl",
    ));
    try std.testing.expect(!matchesNormalized(
        "_ZN6basalt7kernels44_GLOBAL__N__a2569b2d_11_i8p_head_cu_9d73f7da15i8p_pack_kernelEPhl",
        "_ZN6basalt7kernels15i8p_rows_kernelEPhl",
    ));
    try std.testing.expect(matchesNormalized(
        "_ZN9mkmid_a3b5k_midILi1ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
        "_ZN9mkmid_a3b5k_midILi1ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    ));
}

test "basalt_cubin: manifest pins commit, SM arch, and per-file SHA-256 fail-closed" {
    const gpa = std.testing.allocator;
    const payload = "synthetic-cubin-bytes";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);

    const text = try std.fmt.allocPrint(
        gpa,
        "{s}\nbasalt_commit {s}\narch sm_121a\n{s}  dense_sk.cubin\n",
        .{ MANIFEST_HEADER, EXPECTED_BASALT_COMMIT, &hex },
    );
    defer gpa.free(text);

    var m = try Manifest.parse(gpa, text);
    defer m.deinit();
    try m.verifyArchForDevice(12, 1);
    try std.testing.expectError(error.CubinArchMismatch, m.verifyArchForDevice(12, 0));
    try m.verifyFile("dense_sk.cubin", payload);
    try std.testing.expectError(error.CubinChecksumMismatch, m.verifyFile("dense_sk.cubin", "tampered"));
    try std.testing.expectError(error.UnpinnedCubin, m.verifyFile("other.cubin", payload));

    const bad_commit = try std.fmt.allocPrint(
        gpa,
        "{s}\nbasalt_commit deadbeef\narch sm_120a\n{s}  dense_sk.cubin\n",
        .{ MANIFEST_HEADER, &hex },
    );
    defer gpa.free(bad_commit);
    try std.testing.expectError(error.InvalidCubinManifest, Manifest.parse(gpa, bad_commit));
}

test "basalt_cubin: verifyAgainstCommittedReference accepts pinned sm_120a/sm_121a and refuses forged Basalt builds" {
    const gpa = std.testing.allocator;
    for ([_][]const u8{ "sm_120a", "sm_121a" }) |arch| {
        const refs = referenceDigestsForArch(arch).?;
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(gpa);
        try buf.appendSlice(gpa, MANIFEST_HEADER ++ "\nbasalt_commit " ++ EXPECTED_BASALT_COMMIT ++ "\narch ");
        try buf.appendSlice(gpa, arch);
        try buf.appendSlice(gpa, "\n");
        for (refs) |r| {
            try buf.appendSlice(gpa, r.sha256_hex);
            try buf.appendSlice(gpa, "  ");
            try buf.appendSlice(gpa, r.name);
            try buf.appendSlice(gpa, "\n");
        }
        var m = try Manifest.parse(gpa, buf.items);
        defer m.deinit();
        try m.verifyAgainstCommittedReference();

        // Forge one cubin digest (simulating another Basalt checkout with a forged commit header).
        var forged = try gpa.dupe(u8, buf.items);
        defer gpa.free(forged);
        const pos = std.mem.indexOf(u8, forged, refs[0].sha256_hex).?;
        forged[pos] = if (forged[pos] == '0') '1' else '0';
        var m_forged = try Manifest.parse(gpa, forged);
        defer m_forged.deinit();
        try std.testing.expectError(error.CubinChecksumMismatch, m_forged.verifyAgainstCommittedReference());

        // Omit the last cubin -> UnpinnedCubin.
        const last_nl = std.mem.lastIndexOfScalar(u8, buf.items[0 .. buf.items.len - 1], '\n').?;
        var m_missing = try Manifest.parse(gpa, buf.items[0 .. last_nl + 1]);
        defer m_missing.deinit();
        try std.testing.expectError(error.UnpinnedCubin, m_missing.verifyAgainstCommittedReference());

        // Extra unpinned cubin -> UnpinnedCubin.
        const extra = try std.fmt.allocPrint(gpa, "{s}dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd  extra.cubin\n", .{buf.items});
        defer gpa.free(extra);
        var m_extra = try Manifest.parse(gpa, extra);
        defer m_extra.deinit();
        try std.testing.expectError(error.UnpinnedCubin, m_extra.verifyAgainstCommittedReference());
    }
}

test "basalt_cubin: verifyAgainstEmbeddedManifests enforces exact match per arch fail-closed" {
    const gpa = std.testing.allocator;
    const m120 = MANIFEST_HEADER ++ "\nbasalt_commit " ++ EXPECTED_BASALT_COMMIT ++ "\narch sm_120a\n" ++
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  a.cubin\n" ++
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  b.cubin\n";
    const m121 = MANIFEST_HEADER ++ "\nbasalt_commit " ++ EXPECTED_BASALT_COMMIT ++ "\narch sm_121a\n" ++
        "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc  a.cubin\n";
    const embedded = [_][]const u8{ m120, m121 };

    var ok = try Manifest.parse(gpa, m120);
    defer ok.deinit();
    try ok.verifyAgainstEmbeddedManifests(&embedded);

    const forged = MANIFEST_HEADER ++ "\nbasalt_commit " ++ EXPECTED_BASALT_COMMIT ++ "\narch sm_120a\n" ++
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab  a.cubin\n" ++
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  b.cubin\n";
    var m_forged = try Manifest.parse(gpa, forged);
    defer m_forged.deinit();
    try std.testing.expectError(error.CubinChecksumMismatch, m_forged.verifyAgainstEmbeddedManifests(&embedded));

    const extra = m120 ++ "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd  c.cubin\n";
    var m_extra = try Manifest.parse(gpa, extra);
    defer m_extra.deinit();
    try std.testing.expectError(error.UnpinnedCubin, m_extra.verifyAgainstEmbeddedManifests(&embedded));

    const wrong_arch = MANIFEST_HEADER ++ "\nbasalt_commit " ++ EXPECTED_BASALT_COMMIT ++ "\narch sm_100a\n" ++
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  a.cubin\n";
    var m_arch = try Manifest.parse(gpa, wrong_arch);
    defer m_arch.deinit();
    try std.testing.expectError(error.CubinArchMismatch, m_arch.verifyAgainstEmbeddedManifests(&embedded));
}
