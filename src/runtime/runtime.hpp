/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */

#ifndef FLAGCV_SRC_RUNTIME_RUNTIME_HPP_
#define FLAGCV_SRC_RUNTIME_RUNTIME_HPP_

#include <flagcv/handle.hpp>
#include <flagcv/types.hpp>

#include "src/lowering/lowering.hpp"

#include <string>

namespace flagcv {

namespace detail {
Handle& currentHandle();
}  // namespace detail

// The caller validates operands even on cache hits. Launch enqueues work
// on the supplied stream without synchronizing.
void launch(Handle& handle, LoweredOp op, Stream stream);

// Optional synchronized readback. Preflight the capability before enqueuing.
void require_readback(Handle& handle);
void read_device(Handle& handle, const void* source, void* host, std::size_t size, Stream stream);

/* Preserve the operand ordering used by arithmetic and bitwise lowering. */
void launch_pointwise(Handle& handle, const GpuMat& src1, const GpuMat& src2,
                      const GpuMat& dst, const GpuMat* mask,
                      PointwiseMode mode, Stream stream, double scale = 1.0);

// Platform registrations take precedence. Their dispatch layer must check
// layout constraints because failures never fall back to the common kernel.
struct ResolvedKernel {
  std::string source;
  std::string function;
  bool from_platform_registry = false;
  std::string plan;
};

ResolvedKernel resolve_kernel(const std::string& backend,
                              const std::string& kernel);

}  // namespace flagcv

#endif  // FLAGCV_SRC_RUNTIME_RUNTIME_HPP_
