// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Cache validated invocations, including argument values, before lowering.
// The handle owns one latest plan per entry point. Streams and pixel contents
// are deliberately absent: execution always uses the caller's current data.
#include "src/runtime/runtime.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace flagcv {
struct InvocationKey {
  explicit InvocationKey(std::string_view name) : operation(name) {}
  std::string_view operation;
  std::array<std::uint64_t, 64> values{};
  std::size_t size = 0;

  template <class T>
  void add(T value) {
    static_assert(std::is_arithmetic_v<T> || std::is_enum_v<T> ||
                  std::is_pointer_v<T>);
    static_assert(sizeof(T) <= sizeof(std::uint64_t));
    if (size == values.size()) throw Error("flagcv: invocation key too large");
    // Field-wise encoding excludes struct padding and preserves signed zero.
    std::memcpy(&values[size++], &value, sizeof(value));
  }
  void add(const GpuMat& image) {
    add(image.data());
    add(image.width());
    add(image.height());
    add(image.depth());
    add(image.channels());
    add(image.row_pitch());
  }
  template <class T, std::size_t N>
  void add(const std::array<T, N>& values) {
    for (const auto& value : values) add(value);
  }
  bool operator==(const InvocationKey& other) const {
    return operation == other.operation && size == other.size &&
           std::equal(values.begin(), values.begin() + size, other.values.begin());
  }
};

using PlanBuilder = std::vector<LoweredOp> (*)(void*);
void execute_cached(Handle& handle, Stream stream, const InvocationKey& key,
                    PlanBuilder build, void* context);

inline std::vector<LoweredOp> execution_stages(LoweredOp op) {
  std::vector<LoweredOp> stages;
  stages.push_back(std::move(op));
  return stages;
}
inline std::vector<LoweredOp> execution_stages(std::vector<LoweredOp> stages) {
  return stages;
}

// List every semantic operand beside its lowering call. Changed metadata or
// scalars take the ordinary validation path; an exact hit reuses that result.
template <class Builder, class... Args>
void execute(Handle& handle, Stream stream, std::string_view operation,
             Builder&& builder, const Args&... args) {
  InvocationKey key(operation);
  (key.add(args), ...);
  execute_cached(handle, stream, key, [](void* context) {
    return execution_stages((*static_cast<std::remove_reference_t<Builder>*>(context))());
  }, &builder);
}
}  // namespace flagcv
