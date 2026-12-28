// SPDX-License-Identifier: Apache-2.0
//! A gate that measured nothing must not report a pass. The rules are in turbonax, `tools/gate_audit.zig`.
//! The audit finds the test binaries of build.zig by the text `addStrictTest(b,`, so the helper must keep that name.

const std = @import("std");
const gate_audit = @import("gate_audit");

const config: gate_audit.Config = .{ .min_strict_tests = 25, .min_test_files = 40 };

test "gate audit: every test binary in build.zig has a named test runner" {
    try gate_audit.expectStrictRunners(std.testing.allocator, std.testing.io, config);
}

test "gate audit: no test returns early without an error because of the device or the environment" {
    try gate_audit.expectNoSilentReturns(std.testing.allocator, std.testing.io, config);
}
