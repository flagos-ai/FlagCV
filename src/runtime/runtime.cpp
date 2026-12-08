/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */

#include "src/runtime/runtime.hpp"
#include "src/runtime/execution.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <map>
#include <mutex>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "backends/backend.hpp"
#include "src/runtime/compiler_client.hpp"
#include "src/runtime/json.hpp"
#include "src/runtime/paths.hpp"

namespace flagcv {

namespace {

const char* depth_name(Depth depth) {
  switch (depth) {
    case Depth::k8U:
      return "8U";
    case Depth::k8S:
      return "8S";
    case Depth::k16U:
      return "16U";
    case Depth::k16S:
      return "16S";
    case Depth::k32S:
      return "32S";
    case Depth::k16F:
      return "16F";
    case Depth::k32F:
      return "32F";
    case Depth::k64F:
      return "64F";
  }
  throw Error("flagcv: unknown pixel depth");
}

/*
 * A loaded plugin. Plugins are opened once per process and never closed:
 * unloading a vendor runtime while its threads or atexit handlers are live is
 * a common source of shutdown crashes, and the mapping is small.
 */
const FlagcvBackendV2& load_plugin(const std::string& backend) {
  if (backend == "hip")
    throw Error(
        "flagcv: the hip backend was removed; select amd (ROCm) or hygon "
        "(DTK).");
  static std::mutex mutex;
  static std::map<std::string, const FlagcvBackendV2*> plugins;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = plugins.find(backend);
  if (it != plugins.end()) return *it->second;

  if (backend.empty() || backend.find_first_not_of('_') == std::string::npos)
    throw Error("flagcv: invalid backend name '" + backend + "'");
  for (char c : backend) {
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) {
      throw Error("flagcv: invalid backend name '" + backend + "'");
    }
  }
  const std::string path = plugin_path(backend);
  void* library = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    throw Error("flagcv: cannot load backend plugin " + path + ": " +
                ::dlerror() + " (set FLAGCV_PLUGIN_DIR to override)");
  }
  auto entry = reinterpret_cast<FlagcvBackendEntry>(
      ::dlsym(library, FLAGCV_BACKEND_ENTRY));
  if (entry == nullptr) {
    ::dlclose(library);
    throw Error("flagcv: " + path + " does not export " FLAGCV_BACKEND_ENTRY);
  }
  const FlagcvBackendV2* table = entry();
  if (table == nullptr || table->version != FLAGCV_BACKEND_VERSION) {
    ::dlclose(library);
    throw Error("flagcv: " + path +
                " was built against a different plugin interface version");
  }
  if ((table->graph_create != nullptr) != (table->graph_launch != nullptr) ||
      (table->graph_create != nullptr) != (table->graph_destroy != nullptr)) {
    ::dlclose(library);
    throw Error("flagcv: " + path + " has incomplete graph callbacks");
  }
  plugins.emplace(backend, table);
  return *table;
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw Error("flagcv: cannot read " + path);
  return std::string(std::istreambuf_iterator<char>(in),
                     std::istreambuf_iterator<char>());
}

/* One grid dimension: a fixed extent, or ceil(product of params / block). */
struct GridDim {
  std::int64_t fixed = 1;
  std::vector<std::size_t> product;
  std::int64_t block = 1;
  std::int64_t limit = std::numeric_limits<std::int64_t>::max();
};

struct LoadedKernel {
  std::string_view name;
  std::vector<std::int64_t> signature;
  void* kernel = nullptr;
  unsigned int block_threads = 0;
  unsigned int shared_bytes = 0;
  GridDim grid[3];
  bool appends_scratch_args = false;
};

/* Compiler identity per backend, asked once per process. */
const std::string& compiler_identity(const std::string& backend) {
  static std::mutex mutex;
  static std::map<std::string, std::string> identities;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = identities.find(backend);
  if (it == identities.end()) {
    json::Value reply = CompilerClient::instance().request(
        "\"op\":\"identify\",\"backend\":" + json::quote(backend));
    it = identities.emplace(backend, reply.at("identity").as_string()).first;
  }
  return it->second;
}

bool aligned16(std::uint64_t address) { return address % 16 == 0; }

bool fits_i32(std::int64_t value) {
  return value >= std::numeric_limits<std::int32_t>::min() &&
         value <= std::numeric_limits<std::int32_t>::max();
}

/* Runtime params are specialised on width, and on divisibility by 16 when
 * the lowering asked for it (LoweredOp::Param::divisibility_hint). */
const char* runtime_type(std::int64_t value) {
  return fits_i32(value) ? "i32" : "i64";
}
bool divisible16(const LoweredOp::Param& param) {
  return param.divisibility_hint && param.value % 16 == 0;
}

std::int64_t signature_value(const ImageSpec& image) {
  return (std::int64_t{image.channels} << 8) |
         (static_cast<int>(image.depth) << 1) | aligned16(image.address);
}

std::int64_t signature_value(const LoweredOp::Param& param) {
  // For each registry name, the ordering and constexpr positions are fixed
  // by lowering. Runtime values contribute their ABI and alignment only.
  if (param.scalar_type == LoweredOp::Param::ScalarType::kFloat64) return 4;
  if (param.scalar_type == LoweredOp::Param::ScalarType::kFloat32) return 5;
  return param.compile_time ? param.value
                            : (fits_i32(param.value) << 1) | divisible16(param);
}

using Device = std::pair<std::string, int>;

struct ThreadDevices {
  std::map<Device, Handle> handles;
  Handle* current = nullptr;
};

thread_local ThreadDevices thread_devices;

}  // namespace

namespace {
// Own argument storage until the native launch or graph construction copies it.
// Single launches use stack-backed PMR storage; graph preparation uses the
// heap.
struct PreparedLaunch {
  explicit PreparedLaunch(std::pmr::memory_resource* memory)
      : device_ptrs(memory),
        wide(memory),
        narrow(memory),
        scalars(memory),
        float_scalars(memory),
        args(memory),
        kinds(memory) {}
  PreparedLaunch(PreparedLaunch&&) = default;
  PreparedLaunch(const PreparedLaunch&) = delete;
  FlagcvKernelCall call{};
  std::pmr::vector<std::uint64_t> device_ptrs;
  std::pmr::vector<std::int64_t> wide;
  std::pmr::vector<std::int32_t> narrow;
  std::pmr::vector<double> scalars;
  std::pmr::vector<float> float_scalars;
  std::pmr::vector<void*> args;
  std::pmr::vector<unsigned int> kinds;
};
}  // namespace

struct ExecutionPlan {
  explicit ExecutionPlan(const InvocationKey& value) : key(value) {}
  ~ExecutionPlan() {
    if (graph) plugin->graph_destroy(context, graph);
  }
  InvocationKey key;
  std::vector<PreparedLaunch> launches;
  const FlagcvBackendV2* plugin = nullptr;
  void* context = nullptr;
  void* graph = nullptr;
};

struct Handle::State {
  std::string backend;
  int device = 0;
  const FlagcvBackendV2* plugin = nullptr;
  void* context = nullptr;
  std::string device_id;
  std::string target;
  std::string compiler_identity;  // fetched on the first launch
  std::unordered_multimap<std::size_t, LoadedKernel> kernels;
  std::unordered_map<std::string_view, std::unique_ptr<ExecutionPlan>> plans;
  std::string graph_key;
  std::unique_ptr<ExecutionPlan> sequence;  // Latest explicit lowered sequence.

  ~State() {
    // The cache goes before the plugin context it was loaded into.
    if (plugin == nullptr) return;
    plans.clear();
    sequence.reset();
    for (auto& entry : kernels) plugin->unload(context, entry.second.kernel);
    kernels.clear();
    if (context != nullptr) plugin->destroy_context(context);
  }
};

struct HandleAccess {
  static Handle::State& state(Handle& handle) {
    if (!handle.state_) throw Error("flagcv: handle was moved from");
    return *handle.state_;
  }
};

Handle::Handle(const std::string& backend, int device) : state_(new State) {
  state_->backend = backend;
  state_->device = device;
  state_->plugin = &load_plugin(backend);
  const FlagcvBackendV2& plugin = *state_->plugin;
  if (plugin.create_context(device, &state_->context) != 0) {
    state_->plugin = nullptr;  // nothing to release
    throw Error(std::string("flagcv: ") + plugin.last_error());
  }
  char buffer[256];
  if (plugin.target(state_->context, buffer, sizeof(buffer)) != 0)
    throw Error(plugin.last_error());
  state_->target = buffer;
  if (plugin.device_id(state_->context, buffer, sizeof(buffer)) != 0)
    throw Error(plugin.last_error());
  state_->device_id = buffer;
}

Handle::~Handle() = default;
Handle::Handle(Handle&&) noexcept = default;
Handle& Handle::operator=(Handle&&) noexcept = default;

const std::string& Handle::backend() const {
  if (!state_) throw Error("flagcv: handle was moved from");
  return state_->backend;
}

void setDevice(const std::string& backend, int device) {
  auto handle = thread_devices.handles.try_emplace(Device{backend, device},
                                                  backend, device);
  thread_devices.current = &handle.first->second;
}

Handle& detail::currentHandle() {
  if (thread_devices.current == nullptr)
    throw Error("flagcv: call setDevice() before using a device on this thread");
  return *thread_devices.current;
}

ResolvedKernel resolve_kernel(const std::string& backend,
                              const std::string& kernel) {
  const std::string root = data_dir();
  const struct {
    std::string dir;
    bool platform;
  } tiers[] = {{root + "/backends/" + backend + "/kernels", true},
               {root + "/kernels", false}};

  for (const auto& tier : tiers) {
    const std::string registry_path = tier.dir + "/registry.json";
    std::error_code inspection_error;
    const auto status = std::filesystem::symlink_status(registry_path, inspection_error);
    if (status.type() == std::filesystem::file_type::not_found && tier.platform)
      continue;
    if (inspection_error) {
      throw Error("flagcv: cannot inspect kernel registry " + registry_path +
                  ": " + inspection_error.message());
    }
    json::Value registry = json::Value::parse(read_file(registry_path));
    for (const json::Value& entry : registry.at("kernels").as_array()) {
      if (entry.at("name").as_string() != kernel) continue;
      // Platform registration is exclusive: the first tier that names the
      // kernel wins, and its failures are never retried against the next.
      return ResolvedKernel{tier.dir + "/" + entry.at("source").as_string(),
                            entry.at("function").as_string(), tier.platform,
                            entry.has("plan") ? entry.at("plan").as_string() : ""};
    }
  }
  throw Error("flagcv: no kernel registered for '" + kernel + "' on backend '" +
              backend + "'");
}

void launch_pointwise(Handle& handle, const GpuMat& src1, const GpuMat& src2,
                      const GpuMat& dst, const GpuMat* mask, PointwiseMode mode,
                      Stream stream, double scale) {
  execute(handle, stream, "pointwise", [&] {
    return lower_pointwise(src1, src2, dst, mask, mode, scale);
  }, src1, src2, dst, mask != nullptr, mask ? *mask : GpuMat{}, mode, scale);
}

static PreparedLaunch prepare_launch(Handle& handle, const LoweredOp& op,
                                     std::pmr::memory_resource* memory) {
  auto& state = HandleAccess::state(handle);
  const FlagcvBackendV2& plugin = *state.plugin;
  if (state.compiler_identity.empty())
    state.compiler_identity = compiler_identity(state.backend);

  // Per-handle variants share the device, provider and compiler identity.
  // Use scratch storage for the lookup and keep an owned signature on misses.
  std::byte lookup_storage[256];
  std::pmr::monotonic_buffer_resource lookup_memory(lookup_storage, sizeof(lookup_storage));
  std::pmr::vector<std::int64_t> signature(&lookup_memory);
  signature.reserve(op.images.size() + op.params.size());
  const std::string_view kernel_name(op.kernel);
  std::size_t hash = std::hash<std::string_view>{}(kernel_name);
  auto add_signature = [&](std::int64_t value) {
    signature.push_back(value);
    hash ^= std::hash<std::int64_t>{}(value) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
  };
  for (const auto& image : op.images) add_signature(signature_value(image));
  for (const auto& param : op.params) add_signature(signature_value(param));

  auto [it, end] = state.kernels.equal_range(hash);
  for (; it != end; ++it) {
    const auto& candidate = it->second;
    if (candidate.name == kernel_name &&
        std::equal(signature.begin(), signature.end(),
                   candidate.signature.begin(), candidate.signature.end()))
      break;
  }
  if (it == end) {
    const ResolvedKernel resolved = resolve_kernel(state.backend, op.kernel);
    std::ostringstream body;
    body << "\"op\":\"compile\",\"backend\":" << json::quote(state.backend)
         << ",\"target\":" << json::quote(state.target)
         << ",\"kernel\":" << json::quote(op.kernel)
         << ",\"source\":" << json::quote(resolved.source)
         << ",\"function\":" << json::quote(resolved.function)
         << ",\"plan\":" << json::quote(resolved.plan)
         << ",\"from_platform_registry\":"
         << (resolved.from_platform_registry ? "true" : "false")
         << ",\"images\":[";
    for (std::size_t i = 0; i < op.images.size(); ++i) {
      const ImageSpec& image = op.images[i];
      body << (i ? "," : "") << "{\"name\":" << json::quote(image.name)
           << ",\"depth\":\"" << depth_name(image.depth)
           << "\",\"channels\":" << image.channels
           << ",\"aligned16\":" << (aligned16(image.address) ? "true" : "false")
           << "}";
    }
    body << "],\"params\":[";
    for (std::size_t i = 0; i < op.params.size(); ++i) {
      const auto& param = op.params[i];
      body << (i ? "," : "") << "{\"name\":" << json::quote(param.name);
      if (param.scalar_type == LoweredOp::Param::ScalarType::kFloat64)
        body << ",\"type\":\"fp64\"}";
      else if (param.scalar_type == LoweredOp::Param::ScalarType::kFloat32)
        body << ",\"type\":\"fp32\"}";
      else if (param.compile_time)
        body << ",\"type\":\"constexpr\",\"value\":" << param.value << "}";
      else
        body << ",\"type\":\"" << runtime_type(param.value)
             << "\",\"div16\":" << (divisible16(param) ? "true" : "false")
             << "}";
    }
    body << "]";

    json::Value reply = CompilerClient::instance().request(body.str());
    const int expected_scratch_args = plugin.appends_scratch_args ? 2 : 0;
    if (!reply.has("scratch_args") || !reply.at("scratch_args").is_number() ||
        reply.at("scratch_args").as_number() != expected_scratch_args)
      throw Error("flagcv: compiler scratch ABI does not match backend '" +
                  state.backend + "'");
    const std::string binary = read_file(reply.at("artifact").as_string());

    LoadedKernel loaded;
    loaded.name = kernel_name;
    loaded.signature.assign(signature.begin(), signature.end());
    loaded.appends_scratch_args = expected_scratch_args != 0;
    const std::int64_t warp_size =
        std::stoll(state.target.substr(state.target.rfind(':') + 1));
    loaded.block_threads =
        static_cast<unsigned int>(reply.at("num_warps").as_int() * warp_size);
    loaded.shared_bytes =
        static_cast<unsigned int>(reply.at("shared").as_int());
    const auto& grid = reply.at("grid").as_array();
    if (grid.size() != 3)
      throw Error("flagcv: compiler returned a grid without three dimensions");
    for (int d = 0; d < 3; ++d) {
      if (grid[d].is_number()) {
        loaded.grid[d].fixed = grid[d].as_int();
        continue;
      }
      for (const auto& item : grid[d].at("product").as_array()) {
        const auto name = item.as_string();
        auto param = std::find_if(op.params.begin(), op.params.end(),
                                  [&](const auto& p) { return p.name == name; });
        if (param == op.params.end())
          throw Error("flagcv: grid refers to unknown param '" + name + "'");
        loaded.grid[d].product.push_back(std::distance(op.params.begin(), param));
      }
      loaded.grid[d].block = grid[d].at("block").as_int();
      if (grid[d].has("limit")) loaded.grid[d].limit = grid[d].at("limit").as_int();
    }
    const unsigned int flags =
        reply.has("load_flags")
            ? static_cast<unsigned int>(reply.at("load_flags").as_int())
            : 0u;
    const auto function = reply.at("function").as_string();
    it = state.kernels.emplace(hash, std::move(loaded));
    if (plugin.load(state.context, binary.data(), binary.size(), function.c_str(),
                    it->second.shared_bytes, flags, &it->second.kernel) != 0) {
      state.kernels.erase(it);
      throw Error(plugin.last_error());
    }
  }
  const LoadedKernel& kernel = it->second;

  unsigned int grid[3];
  for (int d = 0; d < 3; ++d) {
    std::int64_t extent = kernel.grid[d].fixed;
    if (!kernel.grid[d].product.empty()) {
      std::int64_t total = 1;
      for (const auto index : kernel.grid[d].product) {
        const auto value = op.params[index].value;
        if (value <= 0 || total > std::numeric_limits<std::int64_t>::max() / value)
          throw Error("flagcv: invalid launch grid parameter");
        total *= value;
      }
      const auto block = kernel.grid[d].block;
      if (block <= 0) throw Error("flagcv: invalid launch grid block size");
      extent = std::min(total / block + (total % block != 0),
                        kernel.grid[d].limit);
    }
    if (extent <= 0 || extent > std::numeric_limits<unsigned int>::max()) {
      throw Error("flagcv: launch grid dimension out of range");
    }
    grid[d] = static_cast<unsigned int>(extent);
  }

  // Native launch convention: one pointer per kernel argument, to its value.
  // `kinds` records each argument's width in the same order: 0 for an 8-byte
  // value (pointer, i64 or fp64), 1 for a 4-byte one (i32 or fp32). Only
  // Ascend's packed launch needs it; the others launch from the pointer array
  // alone.
  PreparedLaunch prepared(memory);
  prepared.device_ptrs.resize(op.images.size() + 2, 0);
  auto& device_ptrs = prepared.device_ptrs;
  auto& wide = prepared.wide;
  auto& narrow = prepared.narrow;
  auto& scalars = prepared.scalars;
  scalars.reserve(op.params.size());
  auto& float_scalars = prepared.float_scalars;
  float_scalars.reserve(op.params.size());
  wide.reserve(op.params.size());
  narrow.reserve(op.params.size());
  auto& args = prepared.args;
  auto& kinds = prepared.kinds;
  args.reserve(op.images.size() + op.params.size() + 2);
  kinds.reserve(args.capacity());
  for (std::size_t i = 0; i < op.images.size(); ++i) {
    device_ptrs[i] = op.images[i].address;
    args.push_back(&device_ptrs[i]);
    kinds.push_back(0);
  }
  for (const auto& param : op.params) {
    if (param.compile_time) continue;  // baked into the binary, not an argument
    if (param.scalar_type == LoweredOp::Param::ScalarType::kFloat32) {
      float_scalars.push_back(static_cast<float>(param.real_value));
      args.push_back(&float_scalars.back());
      kinds.push_back(1);
    } else if (param.scalar_type == LoweredOp::Param::ScalarType::kFloat64) {
      scalars.push_back(param.real_value);
      args.push_back(&scalars.back());
      kinds.push_back(0);
    } else if (fits_i32(param.value)) {
      narrow.push_back(static_cast<std::int32_t>(param.value));
      args.push_back(&narrow.back());
      kinds.push_back(1);
    } else {
      wide.push_back(param.value);
      args.push_back(&wide.back());
      kinds.push_back(0);
    }
  }
  if (kernel.appends_scratch_args) {
    // Triton's ABI ends with two scratch pointers. The compiler rejects any
    // kernel that needs real scratch memory, so null is correct here.
    args.push_back(&device_ptrs[op.images.size()]);
    args.push_back(&device_ptrs[op.images.size() + 1]);
    kinds.push_back(0);
    kinds.push_back(0);
  }

  prepared.call.kernel = kernel.kernel;
  std::copy_n(grid, 3, prepared.call.grid);
  prepared.call.block_threads = kernel.block_threads;
  prepared.call.shared_bytes = kernel.shared_bytes;
  prepared.call.args = args.data();
  prepared.call.kinds = kinds.data();
  prepared.call.num_args = static_cast<unsigned int>(args.size());
  return prepared;
}

void launch(Handle& handle, LoweredOp op, Stream stream) {
  std::byte storage[1024];
  std::pmr::monotonic_buffer_resource memory(storage, sizeof(storage));
  auto prepared = prepare_launch(handle, op, &memory);
  const auto& call = prepared.call;
  auto& state = HandleAccess::state(handle);
  if (state.plugin->launch(state.context, call.kernel, call.grid,
                           call.block_threads, call.shared_bytes, stream,
                           call.args, call.kinds, call.num_args) != 0)
    throw Error(state.plugin->last_error());
}

static std::unique_ptr<ExecutionPlan> prepare_plan(
    Handle& handle, const InvocationKey& key, const std::vector<LoweredOp>& stages) {
  auto& state = HandleAccess::state(handle);
  auto plan = std::make_unique<ExecutionPlan>(key);
  plan->launches.reserve(stages.size());
  for (const auto& stage : stages)
    plan->launches.push_back(
        prepare_launch(handle, stage, std::pmr::get_default_resource()));
  if (stages.size() > 1 && state.plugin->graph_create) {
    plan->plugin = state.plugin;
    plan->context = state.context;
    std::vector<FlagcvKernelCall> calls;
    for (const auto& launch : plan->launches) calls.push_back(launch.call);
    if (state.plugin->graph_create(state.context, calls.data(), calls.size(),
                                   &plan->graph) != 0)
      throw Error(state.plugin->last_error());
  }
  return plan;
}

static void run_plan(Handle& handle, const ExecutionPlan& plan, Stream stream) {
  auto& state = HandleAccess::state(handle);
  if (plan.graph) {
    if (state.plugin->graph_launch(state.context, plan.graph, stream) != 0)
      throw Error(state.plugin->last_error());
    return;
  }
  for (const auto& prepared : plan.launches) {
    const auto& call = prepared.call;
    if (state.plugin->launch(state.context, call.kernel, call.grid,
                            call.block_threads, call.shared_bytes, stream,
                            call.args, call.kinds, call.num_args) != 0)
      throw Error(state.plugin->last_error());
  }
}

void execute_cached(Handle& handle, Stream stream, const InvocationKey& key,
                    PlanBuilder build, void* context) {
  auto& state = HandleAccess::state(handle);
  auto found = state.plans.find(key.operation);
  if (found == state.plans.end() || !(found->second->key == key)) {
    // Validate and prepare the replacement before discarding a valid plan.
    auto plan = prepare_plan(handle, key, build(context));
    state.plans[key.operation] = std::move(plan);
    found = state.plans.find(key.operation);
  }
  run_plan(handle, *found->second, stream);
}

void launch_sequence(Handle& handle, const std::vector<LoweredOp>& stages,
                     Stream stream) {
  auto& state = HandleAccess::state(handle);
  // Graphs bind argument VALUES, unlike compiled-kernel caches. Include
  // addresses, all scalar values and metadata so changed buffers or parameters
  // cannot replay a stale call. Pixel contents are deliberately absent: kernels
  // reread them.
  std::string key;
  auto append = [&](const auto& value) {
    key.append(reinterpret_cast<const char*>(&value), sizeof(value));
  };
  auto name = [&](std::string_view value) {
    append(value.size());
    key += value;
  };
  append(stages.size());
  for (const auto& stage : stages) {
    name(stage.kernel);
    append(stage.images.size());
    for (const auto& image : stage.images) {
      name(image.name);
      append(image.address);
      append(image.depth);
      append(image.channels);
      append(image.width);
      append(image.height);
      append(image.row_stride);
    }
    append(stage.params.size());
    for (const auto& param : stage.params) {
      name(param.name);
      append(param.value);
      append(param.real_value);
      append(param.scalar_type);
      append(param.compile_time);
      append(param.divisibility_hint);
    }
  }
  if (!state.sequence || key != state.graph_key) {
    auto plan = prepare_plan(handle, InvocationKey("sequence"), stages);
    state.sequence = std::move(plan);
    state.graph_key = std::move(key);
  }
  run_plan(handle, *state.sequence, stream);
}

}  // namespace flagcv
