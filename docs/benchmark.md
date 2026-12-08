# Performance Benchmarking

## Python Benchmarks

Set up the SDK, FlagTree and visible device using the
[Testing Guide](testing.md#device-tests). From the checkout, run an operator
benchmark with the built-in implementation. It invokes the registered Python kernel implementation. Cases pass correctness checks
before timing, and the output buffers are preallocated. The Core workloads are
shared by Python and C++ correctness and performance tests. The [operator table](operators.md)
describes the public C++ API.

For native OpenCV CUDA comparisons, build the [OpenCV CUDA bridge](#opencv-cuda-bridge) first.

```bash
python -m pytest benchmark -m add --builtin --device cuda:0 \
  --baseline auto --output /tmp/flagcv-add.json
```

| Option | Purpose |
| --- | --- |
| `--builtin` | Use the built-in kernel. |
| `--device` | Select a visible device. |
| `--list-cases` or `--case-id` | List cases or select a case by ID. Earlier Python case IDs also work. |
| `--baseline` | Choose the native comparator. Use `auto` for automatic selection or `none` to disable native comparisons. |
| `--benchmark-profile` | Select `default` or `long`. |
| `--benchmark-samples` | Override the number of paired rounds. |
| `--output PATH` | Also save the results as JSON and retain timing traces. Without this option the table is printed and traces are temporary. |

Implementation overrides and profiling examples are in the
[Operator Development Guide](operator-development.md#python-evaluation).

## C++ Benchmarks

Use the [device build](testing.md#device-tests) with
`-DFLAGCV_BUILD_BENCHMARKS=ON`. NVIDIA uses the shared workload inventory:

```bash
python -m benchmark.cpp.run --build "$BUILD_DIR" --op add
```

Each case prints its timings and speedup. Add `--output /tmp/flagcv-cpp-add`
to also save `results.json` and profiler traces in a new directory.
Omit `--op` to run all operators. Both interfaces validate against OpenCV CPU
before collecting separate GPU and API metrics. AMD/Hygon retain the executable
at `$BUILD_DIR/backends/$BACKEND/validation/flagcv_benchmark_$BACKEND`.
Their C++ runner exports its supported cases from the shared inventory via
[hip_cases.py](../benchmark/cpp/hip_cases.py).

## Baselines

### Native baselines

| Backend | Comparator | Supported cases |
| --- | --- | --- |
| NVIDIA | OpenCV CUDA, or CPU when CUDA does not support the workload | Dynamically probed per workload; unexpected execution errors propagate. |
| Hygon BW1000 | ATen `out=` | Packed single-channel unmasked FP32 add, subtract, unit-scale multiply, and UINT8 AND and NOT. |

The [OpenCV implementation](../baseline/opencv/operation.hpp) is shared by C++
and Python. Python calls it through the C ABI bridge. CUDA baselines use the
caller's stream and preallocated output buffers. CPU baselines are compared
using API call-to-completion latency. Correctness uses the separate
[CPU reference](../reference/opencv/operation.hpp).

The [ATen adapter](../baseline/aten/hip.py) defines HIP eligibility. Native
speedup divides baseline latency by Triton latency for the same metric.

### OpenCV CUDA bridge

Install OpenCV 5 development libraries with `core`, `imgproc`, `geometry`, `dnn`,
`cudaarithm`, `cudaimgproc`, `cudafilters` and `cudawarping`. CMake locates this
installation; it does not download or install OpenCV.

```bash
cmake -S . -B build -DOpenCV_DIR="$OpenCV_DIR" \
  -DFLAGCV_BACKENDS=nvidia -DFLAGCV_BUILD_OPENCV_TESTS=ON \
  -DFLAGCV_BUILD_BENCHMARKS=ON
cmake --build build --parallel
export FLAGCV_OPENCV_REFERENCE_LIBRARY="$PWD/build/reference/libflagcv_opencv_reference.so"
export FLAGCV_OPENCV_BASELINE_LIBRARY="$PWD/build/baseline/libflagcv_opencv_baseline.so"
```

Use the Python or C++ benchmark above for live OpenCV comparisons. JSON output
records the measurements from the current run; saved baseline inputs are not used.

## Measurement Methodology

Both interfaces use [benchmark/protocol.json](../benchmark/protocol.json).
NVIDIA GPU time is the CUPTI span from the first kernel start to the last
kernel end; other GPU backends use device events. API latency uses an unprofiled
wall clock from invocation until stream completion. CPU baselines have only the
API metric.

The default uses at least 20 warmup calls and 25 ms warmup, then three groups of
64 invocations, reporting the median of group means. GPU cache eviction is
outside the measured region. CUDA uses a non-default stream and each invocation
is synchronized. Compilation, setup and correctness checks precede timing.

Each measured metric records `triton_us`, `baseline_us`, and their ratio
`speedup = baseline_us / triton_us`. The `baseline` field identifies the
implementation. `native_status` describes baseline availability;
`performance_pass` is true for speedup ≥ 1 and null without a comparison.
