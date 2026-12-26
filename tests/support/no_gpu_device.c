// SPDX-License-Identifier: Apache-2.0
// Linked into every host test binary (`addHostTest` in build.zig, #107). A definition in the binary
// wins over the one in Metal.framework, so every way to open a Metal device ends here: aliases,
// helpers and dependencies too. It stops the process instead of returning NULL, because a test
// that does `Context.init(...) catch return` would otherwise pass without running.

#include <unistd.h>

static void *refuse(void) {
    static const char msg[] =
        "error: a host test opens a GPU device. `zig build test` opens none: put the test in "
        "tests/gpu_*.zig, so that `zig build gpu-test` runs it. The engine opens devices through "
        "src/shared/gpu_device.zig.\n";
    (void)!write(STDERR_FILENO, msg, sizeof(msg) - 1);
    _exit(86);
}

void *MTLCreateSystemDefaultDevice(void) { return refuse(); }
void *MTLCopyAllDevices(void) { return refuse(); }
