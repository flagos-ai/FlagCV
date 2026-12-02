// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Optional graph execution for ordered kernel sequences. The V2 launch ABI is
// unchanged, and no operator or image layout is known to this backend feature.
namespace {
int graph_error(CUresult result) {
  if (result == CUDA_SUCCESS) return 0;
  const char* message = nullptr;
  cuGetErrorString(result, &message);
  return flagcv::driver::fail("nvidia graph", message ? message : "CUDA error");
}
int graph_create(void* context, const FlagcvKernelCall* calls, size_t count,
                 void** output) {
  auto* ctx = static_cast<flagcv::driver::Context<NvidiaApi>*>(context);
  flagcv::driver::Scope<NvidiaApi> scope(ctx->context);
  if (!scope.ok())
    return flagcv::driver::fail("nvidia graph", "invalid context");
  CUgraph graph = nullptr;
  auto status = cuGraphCreate(&graph, 0);
  if (status != CUDA_SUCCESS) return graph_error(status);
  CUgraphNode previous = nullptr;
  for (size_t i = 0; i < count && status == CUDA_SUCCESS; ++i) {
    const auto& call = calls[i];
    if (!call.grid[0] || !call.grid[1] || !call.grid[2]) continue;
    auto* kernel = static_cast<flagcv::driver::Kernel<NvidiaApi>*>(call.kernel);
    CUDA_KERNEL_NODE_PARAMS params{};
    params.func = kernel->function;
    params.gridDimX = call.grid[0];
    params.gridDimY = call.grid[1];
    params.gridDimZ = call.grid[2];
    params.blockDimX = call.block_threads;
    params.blockDimY = 1;
    params.blockDimZ = 1;
    params.sharedMemBytes = call.shared_bytes;
    params.kernelParams = call.args;
    CUgraphNode node = nullptr;
    status = cuGraphAddKernelNode(&node, graph, previous ? &previous : nullptr,
                                  previous ? 1 : 0, &params);
    previous = node;
  }
  CUgraphExec executable = nullptr;
  if (status == CUDA_SUCCESS)
    status = cuGraphInstantiate(&executable, graph, 0);
  cuGraphDestroy(graph);
  if (status != CUDA_SUCCESS) return graph_error(status);
  *output = executable;
  return 0;
}
int graph_launch(void* context, void* graph, void* stream) {
  auto* ctx = static_cast<flagcv::driver::Context<NvidiaApi>*>(context);
  flagcv::driver::Scope<NvidiaApi> scope(ctx->context);
  if (!scope.ok())
    return flagcv::driver::fail("nvidia graph", "invalid context");
  return graph_error(cuGraphLaunch(static_cast<CUgraphExec>(graph),
                                   static_cast<CUstream>(stream)));
}
void graph_destroy(void* context, void* graph) {
  auto* ctx = static_cast<flagcv::driver::Context<NvidiaApi>*>(context);
  flagcv::driver::Scope<NvidiaApi> scope(ctx->context);
  cuGraphExecDestroy(static_cast<CUgraphExec>(graph));
}
}  // namespace

extern "C" __attribute__((visibility("default"))) const FlagcvGraphV1*
flagcv_backend_graph_v1() {
  static const FlagcvGraphV1 api = {1, graph_create, graph_launch,
                                    graph_destroy};
  return &api;
}
