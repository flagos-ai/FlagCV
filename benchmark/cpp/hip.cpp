// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <optional>
#include <string_view>
#include <vector>

#include "tests/cpp/common/device_image.hpp"
#include "workloads/image_data.hpp"
#include "benchmark/protocol.hpp"

namespace {
using namespace flagcv_test;

class Event {
 public:
  Event() { cuda_check(cudaEventCreate(&event_)); }
  ~Event() { (void)cudaEventDestroy(event_); }
  void record(cudaStream_t stream) {
    cuda_check(cudaEventRecord(event_, stream));
  }
  void wait() const { cuda_check(cudaEventSynchronize(event_)); }
  double elapsed(const Event& end) const {
    float ms = 0;
    cuda_check(cudaEventElapsedTime(&ms, event_, end.event_));
    return ms;
  }

 private:
  cudaEvent_t event_;
};

struct Case {
  Op op;
  int height, width, depth, channels, code;
  bool roi;
  const char* input_domain;
  const char* id;
  const char* spec;
};

#include "core_cases.hpp"

struct Samples {
  std::vector<double> device, api, submit, batch;
};

template <typename Run>
void measure(Run run, const Stream& stream, Event& start, Event& end,
             Samples& samples, bool diagnostics, void* cache) {
  using Clock = std::chrono::steady_clock;
  using Microseconds = std::chrono::duration<double, std::micro>;
  const int iterations = flagcv_benchmark::setting("iterations");
  double device_sum = 0, api_sum = 0, submit_sum = 0;
  const auto clear = [&] {
    cuda_check(cudaMemsetAsync(
        cache, 0, flagcv_benchmark::setting("cache_bytes"), stream.value));
    stream.wait();
  };
  for (int i = 0; i < iterations; ++i) {
    clear();
    start.record(stream.value);
    run();
    end.record(stream.value);
    end.wait();
    device_sum += 1000 * start.elapsed(end);

    clear();
    const auto api_start = Clock::now();
    run();
    const auto submit_end = diagnostics ? Clock::now() : api_start;
    stream.wait();
    api_sum += Microseconds(Clock::now() - api_start).count();
    if (diagnostics) submit_sum += Microseconds(submit_end - api_start).count();
  }
  samples.device.push_back(device_sum / iterations);
  samples.api.push_back(api_sum / iterations);
  if (diagnostics) {
    samples.submit.push_back(submit_sum / iterations);
    const auto batch_start = Clock::now();
    for (int i = 0; i < iterations; ++i) run();
    stream.wait();
    samples.batch.push_back(Microseconds(Clock::now() - batch_start).count() /
                            iterations);
  }
}

std::string sample_field(const std::vector<double>& samples) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(5);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    if (i) out << ';';
    out << samples[i];
  }
  return out.str();
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

void verify_guards(const Image& image, cv::Mat result) {
  const auto row_bytes = image.roi.width * result.elemSize();
  auto target = result(image.roi);
  const auto original = image.pixels();
  for (int row = 0; row < target.rows; ++row)
    std::memcpy(target.ptr(row), original.ptr(row), row_bytes);
  require(bytes_equal(image.host, result), "wrote beyond output view");
}

void record(std::ostream& out, const Case& test, const char* api,
            const Samples& samples, const Samples& native,
            const char* native_status) {
  constexpr const char* depths[] = {"8U",  "8S",  "16U", "16S",
                                    "32S", "32F", "64F", "16F"};
  const char* depth = depths[test.depth];
  out << test.id << ',' << name(test.op) << ',' << test.height << ','
      << test.width << ',' << depth << ',' << test.channels << ','
      << (test.roi ? "roi" : "packed") << ',' << test.code << ','
      << test.input_domain << ',' << api << ",true," << native_status;
  for (const auto* series : {&samples.device, &samples.api, &samples.submit,
                             &samples.batch, &native.device, &native.api}) {
    out << ',';
    if (!series->empty()) out << median(*series);
    out << ',' << sample_field(*series);
  }
  out << '\n';
  out.flush();
}

#ifndef FLAGCV_BENCHMARK_EXPLICIT_ONLY
bool compare_convenience(const Case& test) {
  return test.height == 224 && test.width == 224 && test.depth == CV_8U &&
         (test.op == Op::add || test.op == Op::bitwise_not ||
          (test.op == Op::flip && test.code == 1));
}
#endif

void benchmark(const Case& test, flagcv::Handle& handle, const Stream& stream,
               std::ostream& out, int count, bool diagnostics) {
  const auto op = test.op;
  const int type = CV_MAKETYPE(test.depth, test.channels);
  const int xy = test.roi ? 1 : 0;
  Image a(test.height, test.width, type, xy, xy, 23 * xy);
  Image b(test.height, test.width, type, 2 * xy, xy, 13 * xy);
  Image dst(test.height, test.width, type, 3 * xy, xy, 31 * xy);
  flagcv_workloads::ImageData inputs(test.spec);
  inputs.generate();
  inputs.src.copyTo(a.pixels());
  if (!unary(op)) inputs.src2.copyTo(b.pixels());
  cv::Mat expected;
  reference(op, a.pixels(), b.pixels(), expected, test.code);
  dst.host.setTo(cv::Scalar::all(37));
  auto target = dst.pixels();
  if (test.depth == CV_32F)
    target.setTo(cv::Scalar::all(911.0));
  else
    cv::bitwise_not(expected, target);

  a.upload(stream.value);
  if (!unary(op)) b.upload(stream.value);
  dst.upload(stream.value);
  const auto av = a.view(), bv = b.view(), dv = dst.view();
  const auto candidate = [&] {
    call(op, handle, av, bv, dv, stream.value, test.code);
  };
  const auto verify = [&](const Image& image) {
    const auto result = image.download(stream);
    compare(op, result(image.roi), expected);
    verify_guards(image, result);
  };
  candidate();
  verify(dst);
  require(bytes_equal(a.download(stream), a.host), "input A changed");
  if (!unary(op))
    require(bytes_equal(b.download(stream), b.host), "input B changed");

#ifndef FLAGCV_BENCHMARK_EXPLICIT_ONLY
  const bool use_convenience = compare_convenience(test);
  const auto convenience = [&] {
    switch (op) {
      case Op::add:
        flagcv::add(av, bv, dv, stream.value);
        break;
      case Op::bitwise_not:
        flagcv::bitwise_not(av, dv, stream.value);
        break;
      case Op::flip:
        flagcv::flip(av, dv, test.code, stream.value);
        break;
      default:
        throw std::logic_error("no convenience comparison configured");
    }
  };
  if (use_convenience) {
    dst.upload(stream.value);
    convenience();
    verify(dst);
  }
#endif

  const char* native_status = "unavailable";

  const auto warmup_start = std::chrono::steady_clock::now();
  int warmups = 0;
  while (warmups < flagcv_benchmark::setting("warmup") ||
         std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - warmup_start)
                 .count() < flagcv_benchmark::setting("warmup_ms")) {
    ++warmups;
    candidate();
#ifndef FLAGCV_BENCHMARK_EXPLICIT_ONLY
    if (use_convenience) convenience();
#endif
    stream.wait();
  }
  stream.wait();

  Samples explicit_samples, convenience_samples, native_samples;
  Event start, end;
  DeviceMemory cache(flagcv_benchmark::setting("cache_bytes"));
  const auto time_secondary = [&] {
#ifndef FLAGCV_BENCHMARK_EXPLICIT_ONLY
    if (use_convenience)
      measure(convenience, stream, start, end, convenience_samples, diagnostics,
              cache.ptr);
#endif
  };
  for (int sample = 0; sample < count; ++sample) {
    if (sample % 2 != 0) time_secondary();
    measure(candidate, stream, start, end, explicit_samples, diagnostics,
            cache.ptr);
    if (sample % 2 == 0) time_secondary();
  }
  record(out, test, "explicit", explicit_samples, native_samples,
         native_status);
#ifndef FLAGCV_BENCHMARK_EXPLICIT_ONLY
  if (use_convenience)
    record(out, test, "setDevice", convenience_samples, native_samples,
           native_status);
#endif
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3 || argc > 5) {
    std::cerr << "Usage: flagcv_benchmark_" FLAGCV_BENCHMARK_VENDOR
                 " DEVICE OUTPUT.csv [ODD_SAMPLE_COUNT] [--diagnostics]\n";
    return 2;
  }
  try {
    configure_cpu_reference();
    const int device = std::stoi(argv[1]);
    const int samples =
        argc >= 4 ? std::stoi(argv[3]) : flagcv_benchmark::setting("samples");
    require(samples >= 3 && samples % 2 != 0,
            "expected an odd sample count >= 3");
    const bool diagnostics = argc == 5;
    if (diagnostics)
      require(std::string_view(argv[4]) == "--diagnostics", "unknown argument");
    cuda_check(cudaSetDevice(device));
    cudaDeviceProp properties{};
    cuda_check(cudaGetDeviceProperties(&properties, device));
    char pci_bus[32];
    cuda_check(cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), device));
    int driver = 0, runtime = 0;
    cuda_check(cudaDriverGetVersion(&driver));
    cuda_check(cudaRuntimeGetVersion(&runtime));
    std::ofstream out(argv[2]);
    require(static_cast<bool>(out), "cannot open benchmark output");
    out << "# device=" << properties.name << ",backend=" FLAGCV_BENCHMARK_VENDOR
        << ",ordinal=" << device << ",pci_bus=" << pci_bus
        << ",driver_api=" << driver << ",runtime_api=" << runtime
        << ",opencv=" << CV_VERSION
        << ",protocol=flagcv.timing/"
           "v2,gpu_method=device_event,api_method=wall_clock,aggregation="
           "median_of_sample_means,iterations="
        << flagcv_benchmark::setting("iterations")
        << ",warmup=" << flagcv_benchmark::setting("warmup")
        << ",warmup_ms=" << flagcv_benchmark::setting("warmup_ms")
        << ",cache_bytes=" << flagcv_benchmark::setting("cache_bytes")
        << ",stream=non_default,samples=" << samples << '\n'
        << "case_id,op,height,width,depth,channels,layout,flip_code,input_"
           "domain,api,"
           "validated_against_opencv_cpu,native_status,device_us,device_"
           "samples_us,api_us,"
           "api_samples_us,submit_us,submit_samples_us,batch_us,batch_samples_"
           "us,"
           "native_device_us,native_device_samples_us,native_api_us,native_api_"
           "samples_us\n"
        << std::fixed << std::setprecision(5);
    flagcv::Handle handle(FLAGCV_BENCHMARK_VENDOR, device);
#ifndef FLAGCV_BENCHMARK_EXPLICIT_ONLY
    flagcv::setDevice(FLAGCV_BENCHMARK_VENDOR, device);
#endif
    Stream stream;
    for (const auto& test : core_cases) {
      try {
        benchmark(test, handle, stream, out, samples, diagnostics);
      } catch (const std::exception& error) {
        throw std::runtime_error(std::string(test.id) + ": " + error.what());
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
