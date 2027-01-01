// SPDX-License-Identifier: Apache-2.0
//! Module root for `served_capture` so relative imports stay under `src/`.
const impl = @import("shared/served_capture.zig");

pub const CapturedKernel = impl.CapturedKernel;
pub const collectServedKernels = impl.collectServedKernels;
pub const freeCaptured = impl.freeCaptured;
pub const warmServedPipelines = impl.warmServedPipelines;
pub const warmServedPipelinesForGroupRows = impl.warmServedPipelinesForGroupRows;
