# Performance Benchmarking

## Performance Contribution Requirements

For new operators and performance-related changes, reuse the existing Core
workload definitions and benchmark entry points. Cover representative small,
medium, and large workloads for new operators. For existing operators, benchmark
the affected execution paths.

Report measured latency, hardware and software environment, and the timing
protocol. Describe the logical memory traffic, primary computation, and access
patterns. Include additional execution stages or dispatch variants where
applicable. Provide device kernel durations when profiling is available and
include native baseline results when an equivalent implementation is available.

Hardware resource calibration is maintained centrally and reused across
operators. Contributor submissions can use the existing resource tables.
Hardware resource collection, detailed performance counters, and cross-platform
baseline measurements are optional for contributions.

## Python Benchmarks

Set up the SDK, FlagTree and visible device using the
[Testing Guide](testing.md#device-tests). From the checkout, run an operator
benchmark with the built-in implementation. It uses the production registry,
provider, compiler signature and launch plan. Cases pass correctness checks
before timing, and the output buffers are preallocated. The Core workloads are
shared by Python benchmarks and Optest recipes. The [operator table](operators.md)
describes the public C++ API.

The Python Core report covers 146 timing cases across twelve Core and extended
operators. The [Optest registry](../conf/operators.yaml) also lists the installed
Imgproc suite. The C++ Core CSV covers 143
explicit Handle cases across nine operators and three additional
`setDevice` timings. Prepared Imgproc and border operations use the
[installed Imgproc benchmark](#prepared-imgproc).
The acceptance report records case counts per operator for Python and C++ Core.

For native OpenCV CUDA comparisons, build the [OpenCV CUDA bridge](#opencv-cuda-bridge) first.

```bash
python -m pytest benchmark/python -m add --builtin --device cuda:0 \
  --baseline auto --record json --output /tmp/flagcv-add.json
```

| Option | Purpose |
| --- | --- |
| `--builtin` | Use the built-in kernel. |
| `--device` | Select a visible device. |
| `--list-cases` or `--case-id` | List cases or select a case by ID. Earlier Python case IDs also work. |
| `--baseline` | Choose the native comparator. Use `auto` for automatic selection or `none` to disable native comparisons. |
| `--base-data PATH` | Load an Optest NVIDIA baseline. |
| `--target-profile PATH` | Load optional target resource measurements for the matched cases. |
| `--benchmark-profile` | Select `default` or `long`. |
| `--benchmark-samples` | Override the number of paired rounds. |
| `--record json` and `--output PATH` | Save results as JSON. |

Implementation overrides and profiling examples are in the
[Operator Development Guide](operator-development.md#python-evaluation).

## C++ Benchmarks

Use the [device build](testing.md#device-tests) with
`-DFLAGCV_BUILD_BENCHMARKS=ON`. The executable uses the backend name in both
its directory and its target. This example uses the default `BUILD_DIR`
from the Testing Guide.

```bash
BIN="$BUILD_DIR/backends/$BACKEND/validation/flagcv_benchmark_$BACKEND"
"$BIN" 0 /tmp/flagcv-cpp.csv
"$BIN" 0 /tmp/flagcv-cpp-diag.csv 21 --diagnostics
```

C++ benchmarks compile, warm up and validate each case against OpenCV CPU before
sampling on one stream with preallocated buffers. **Device Latency** measures
the operation with device Events. **API Latency** starts before the public
call and ends when the work on that stream completes, with the stream drained
before sampling. `--diagnostics` adds host submission and batch measurements.
Representative add, bitwise_not and flip cases also compare explicit Handle
and convenience calls. Compare C++ results on the same device, with the same
case, input range and timing protocol.

### Extended C++ operators

The extended device test executable can also measure one preallocated case
each for `inRange`, `findContours` and `blobFromImagesWithParams` after CPU
validation. It reports batched Event latency and synchronized public API
latency in microseconds as a separate CSV.

```bash
"$BUILD_DIR/backends/$BACKEND/validation/flagcv_test_${BACKEND}_extended_imgproc" \
  --performance > /tmp/flagcv-extended-cpp.csv
```

## Prepared Imgproc

The installed runner executes Python and C++ for the same case IDs and checks
both against OpenCV CPU. Its default selection contains 12 representative cases
covering all nine prepared operators, including 8U Luv forward and Lab reverse
to exercise both installed lookup tables. Both adapters use the
[workload manifest](../workloads/imgproc.json). CMake generates C++ fixture
tables from it. Repeat `--case` to select other cases,
including batch resize.

Build the device profile with `FLAGCV_BUILD_BENCHMARKS=ON` and set
`FLAGCV_BENCHMARK_IMGPROC_BACKEND` to the selected backend. For exported source
trees, set `FLAGCV_BENCHMARK_SOURCE_ID` to the exported Git tree ID. Install and
move the prefix before running the verifier. Select one physical device and
use the same OpenCV libraries for Python and C++. The HIP plugin, C++ runner
and PyTorch must load the same HIP runtime library. NVIDIA uses `CUDA_VISIBLE_DEVICES`
with the GPU UUID. HIP uses the SDK's visibility setting and `--device-uuid`
with that card's physical UUID.

```bash
prefix=/path/to/relocated/prefix
data="$prefix/share/flagcv"
PYTHONPATH="$data:$data/compiler:${PYTHONPATH:-}" \
  python "$data/benchmark/imgproc_live.py" --prefix "$prefix" \
  --backend nvidia --verify-only --output /tmp/imgproc-verify.json
```

Add `--imgproc-suite core` to the installed runner or pytest to select the
single-image Core suite. Reinstall after updating the manifest. The default
smoke selection reuses five of these cases and seven other Imgproc cases.
Run with `--verify-only` first to check all
300 API cases, including 30 application scenarios. Timing and benchmark
discovery use 296 representatives. Four warpAffine AREA calls have equivalent
LINEAR cases inside Core. The other two AREA calls retain their own timings.

Full discovery and explicit selections use the same timing rule. An AREA
case requested alone runs under its own ID. When both forms are selected,
the installed report maps both IDs to LINEAR in `requested_case_groups`.
Correctness runs retain both IDs. Batch resize and single-image resize
remain separate workloads.

| Operator | Correctness | Timing |
| --- | ---: | ---: |
| resize | 92 | 92 |
| warpAffine | 73 | 69 |
| cvtColor | 135 | 135 |

Outside Core, the installed manifest samples parameter combinations while
the C++ regression tests retain their directed numerical and boundary cases.

- Batch resize covers every three-way combination of batch count, channels,
  interpolation and resize geometry, including pitched batches and odd sizes.
- Border and threshold cases cover each pair of type, channel count and
  border or threshold mode per size. Keep all automatic thresholds, including
  the large 8U Otsu path, and every constant-fill type and channel combination.
- GaussianBlur and filter2D cover each three-way combination of depth, channels,
  kernel size and border per size. GaussianBlur pairs direct and separable
  execution. Keep the 3×3 Reflect101 cases, 11×11 U16 filters and large images.
- Perspective and remap retain all directed map, interpolation, locality
  and border fixtures.

```bash
python -m pytest tests/python/test_installed_imgproc.py --builtin --imgproc-suite core
python -m pytest benchmark/python --imgproc-suite core --list-cases --output cases.json
```

Omit `--verify-only` to collect timing. Python uses the shared warmup and
measurement budgets and the median of paired rounds. CUDA uses Triton
`do_bench`. HIP uses current-stream Events around individual calls. The
report names the timing protocols, retains the Python and C++ samples and
reports speedups when the corresponding baseline passes correctness and
matches the timing boundary. Run the default selection as part of
`tools/check_merge.py` with `--prepared-imgproc`. The script links its report
from `acceptance.json`. Use `--diagnostics` to record compiler requests and
code-object metadata. Historical first-family fixtures can be replayed with
`--case-manifest`.

Use `--warmup`, `--iter`, and `--benchmark-samples` to override Python
timing. C++ reports its own Device Event and API measurements under the C++
timing protocol.

### Optest evaluation of installed Imgproc

Set `FLAGCV_IMGPROC_PREFIX` to the relocated prefix and, on HIP, set
`FLAGCV_IMGPROC_DEVICE_UUID` to the physical UUID of the visible device. Select
the same device in Optest. The accuracy and benchmark pytest markers use the
representative cases from the installed manifest:

```bash
python -m pytest tests/python -m cvtColor --builtin --ref cpu
python -m pytest benchmark/python -m cvtColor --builtin --record json --output /tmp/color.json
```

Use `--list-cases` to discover available case IDs from the workload manifest
and repeat `--case-id` to select an explicit subset. The same Python timing
overrides work through pytest and Optest.

Use `--baseline none` in pytest or the installed runner to time only
FlagCV in Python and C++. The OpenCV CPU reference still checks correctness.
On NVIDIA, the installed runners link OpenCV's `cudawarping`, `cudaimgproc`,
`cudaarithm`, and `cudafilters` modules in both modes. The installed runner
checks the OpenCV library identities in both modes.
Installed runs use logical device zero in the process visibility environment.
Select the physical GPU through that environment and supply the UUID on HIP.
The installed runner has no pytest `--profile-only` mode.

Pick the installed operators explicitly in Optest or include the beta stage.
These evaluations report same-device speedup when a native comparator is
eligible. NVIDIA baseline collection still requires an operator recipe.

## Baselines

### Native baselines

| Backend | Comparator | Supported cases |
| --- | --- | --- |
| NVIDIA (H100, H20) | OpenCV CUDA | Cases with equivalent OpenCV CUDA semantics. |
| Hygon BW1000 | ATen `out=` | Packed single-channel unmasked FP32 add, subtract, unit-scale multiply, and UINT8 AND and NOT. |

Native comparators use equivalent semantics, the same device and stream, and
preallocated output buffers. BW1000 layout and alignment requirements are defined
by the [ATen adapter](../baseline/aten/hip.py). UINT16 multiply performance
comparisons use inputs in `[0, 32767]` and report the domain as
`input_domain=u16_product_in_i32`. See [Numerical Accuracy](testing.md#uint16-multiplication)
for the correctness reference. Native speedup is the
native median latency divided by the FlagCV median latency. A failed native
comparison leaves the formal speedup empty and records the reason.

### Legacy FlagOS Event comparisons

Load the archived Optest baseline with `--base-data`. Matches use the full
case configuration, dtype, and timing protocol. The raw ratio is NVIDIA
baseline Event latency divided by FlagCV Event latency.
[Archived Optest baseline](https://github.com/qcxl99/optest/blob/ec1eb1330661ca856032717e5afb77ef936655f7/data/op_flagcv_perf_baseline.json)

For eligible cases, the legacy FlagOS conversion divides the raw Event ratio
by the measured target-to-reference resource factor and stores the result as
`compared_speedup`. The existing selector can use it as `formal_speedup` with
`formal_source=nv_baseline` when a native comparison is unavailable. Export
this value as **legacy Event-equivalent speedup** for historical compatibility,
with its timing protocol and resource-factor provenance. Its historical
reference target is 0.80×.
[Compatibility implementation](../benchmark/result.py)

Same-device, same-protocol Event speedup is the formal native performance metric.
Report C++ Device Event and API latency individually. Resource-cost kernel
estimates and predictions for unmeasured reference cases are diagnostic
metrics. Evaluate the new resource-cost formulas using profiler kernel
durations and their matching calibration protocol.

The existing `--target-profile` path also provides historical DRAM-based
kernel diagnostics. Optest is the designated home for shared resource-curve
interpolation, resource-cost calculation, and offline holdout validation.
FlagCV will consume the results of that workflow.

### OpenCV CUDA bridge

Build OpenCV 5 with `core` and `cudaarithm` for the target GPU. Set `OpenCV_DIR`
to that build's CMake package directory, then build the bridge from the FlagCV
checkout. The bridge uses the caller's stream and preallocated output.

```bash
cmake -S baseline/opencv -B build-opencv-cuda -DOpenCV_DIR="$OpenCV_DIR"
cmake --build build-opencv-cuda --parallel
export FLAGCV_OPENCV_LIBRARY="$PWD/build-opencv-cuda/libflagcv_opencv_cuda.so"
```

With the bridge loaded, run the Python benchmark with `--baseline auto`.
Add `--base-data /path/to/optest/data/op_flagcv_perf_baseline.json` to load the
published reference alongside it.

### NVIDIA baseline collection with Optest

Use an Optest checkout with the FlagCV registration and a collector that
loads the CUDA bridge from `baseline.opencv`. Select the GPU with `CUDA_VISIBLE_DEVICES`. Set
`REFERENCE_CHIP` to the device name without the `NVIDIA ` prefix and `OP` to
an ID from [conf/operators.yaml](../conf/operators.yaml). Collection requires
Nsight Compute (`ncu`) with access to hardware counters. In a container, use
`libcuda.so.1` and a PTX JIT library compatible with the host driver.

```bash
COLLECT=/path/to/optest/src/nv_baseline/collect_registered.py
CUDA_VISIBLE_DEVICES="$GPU_UUID" python "$COLLECT" FlagCV "$PWD" \
  --reference-chip "$REFERENCE_CHIP" --ops "$OP" \
  --output /tmp/flagcv-native-baseline.json --report-dir /tmp/flagcv-native-ncu
```

Use a new output file and report directory for each collection. `--plan` prints
the resolved command on the host. Use `--check` for device preflight and one
case per selected operator. Pass a comma-separated list of operators with
native recipes to `--ops`. The registry also includes operators without
a native recipe. Optest owns the collector and baseline files. Keep measurements and validation reports with the PR, CI
artifacts or the experiment archive.

## Measurement Methodology

The default Python timing uses Triton `do_bench` with non-Graph device Events,
25 ms warmup, a 100 ms measurement budget and median latency. A same-device
native comparison alternates three rounds and retains their individual times.
The `long` profile uses 1000 ms warmup and three paired rounds. `--warmup` and
`--iter` override the non-Graph budgets. For in-place inputs, the benchmark uses
five warmups and 25 device Event samples, restoring inputs outside the timed
region.

Python benchmarks use device Event timing for consistency with Optest. For
short operators, host-side submission and wrapper overhead may affect the
measured latency. C++ Event and API latencies are reported separately.

For execution-cache experiments, time the first call with empty caches,
the first call in a fresh process with populated caches and steady-state
execution separately. Check both stable and changing bindings. Report graph
creation and first replay separately from repeated replay. Keep replay
results out of the non-Graph native speedup summary.

Report Event-based latency and device kernel duration separately. Event
latency measures the operation on its stream. Device kernel duration comes
from profiler GPU activity timestamps for the measured dispatch. Record the
protocol and input range with the results. Use Event latency for direct
comparisons under a shared device and protocol. The resource-cost model
below applies exclusively to profiler kernel durations.

## Hardware Resource Normalization

Hardware resource normalization uses calibrated device resource capabilities,
operator workload characteristics, and measured kernel durations. Its scope is
single-kernel workloads with supported resource characteristics. Multi-stage
operators require separate validation. Use the `evicted` protocol and
complete measured resource curves for both devices.

For each legal execution strategy, estimate the maximum of device execution
latency, effective memory time `Q / B_eff`, and compute pipeline time. Here
`Q` is the strategy's logical memory traffic and `B_eff` is its effective
bandwidth at that working set. For each supported compute resource, divide
the logical work by the throughput calibrated for that instruction or
instruction mix. Sum those times within each shared pipeline and take the
maximum across independent pipelines. The resource
execution cost `M_p(c)` is the smallest estimated cost among the legal
strategies for case `c` on device `p`.

For NVIDIA reference device `N` and target device `X`, the time scaling
factor is `R = M_X / M_N`. Let `K_X` be the measured target candidate
kernel duration and `K_N` the optional compatible NVIDIA GPU baseline
duration.

| Metric | Formula |
| --- | --- |
| NVIDIA-equivalent candidate duration | `K_X / R` |
| Empirical resource efficiency | `M_X / K_X` |
| Equivalent reference duration on the target device | `K_N × R` |
| Equivalent speedup with a compatible NVIDIA GPU baseline | `K_N × R / K_X` |

These estimates are diagnostic until validated for the workload class and
measurement protocol. Missing or unsupported resources leave the normalization
result empty with a reason. The report can provide a sensitivity range based
on the observed resource rounds. A round spread above the resource table's
threshold leaves the point estimate empty. Empirical resource efficiency can
exceed 1 when the candidate runs faster than the calibrated resource estimate.

### Reference Estimates for Unmeasured Cases

Given a measured reference kernel duration `K_N_ref(c0)` for case `c0` on
device `N`, estimate the reference duration for case `c` on device `X` as
`K_hat_X_ref(c) = K_N_ref(c0) × M_X(c) / M_N(c0)`. This assumes the
reference implementation's empirical resource efficiency transfers from
`c0` to `c`. Use `X = N` for a same-device estimate.

For an unmeasured shape, use reference cases with the same algorithm, dtype,
execution mechanism, and cache region. Include parameters that affect dispatch,
such as interpolation mode or scale, and match the execution stages. For a
single reference point, select the closest logical working set on a log
scale within the group. With multiple reference points, take the median
of `M_N(ci) / K_N_ref(ci)` across the group and divide `M_X(c)` by that
median. The estimated speedup uses the estimated reference duration divided by
the measured target candidate kernel duration.

For offline validation of shape estimates, hold out the measured baseline of
each target case in turn. To test a reference from a different operator, hold out every
baseline for the target operator and select the reference operator by its
workload and execution characteristics. Repeat the comparison with
same-shape reference points excluded to test simultaneous transfer across
operator and shape. Use only the remaining baseline timings for estimation.
Compare the estimated and held-out kernel durations under the same timing
protocol. Report coverage, median and P90 absolute relative error, and the
fraction within ±20% of the measured duration.

Without a native GPU baseline, the candidate's measured kernel duration and
the two resource costs suffice to report NVIDIA-equivalent candidate duration
and empirical resource efficiency. When the candidate runs on the reference
device, its NVIDIA-equivalent duration equals its measured duration.

### Evicted Kernel Protocol

Use `flagcv-profiler-kernel-cache-prep/1` with `cache=evicted` for resource
probes, candidate measurements, and any NVIDIA GPU measurements paired with
them. Pin the device and use one explicit stream. Validate outputs, compile
the kernel, and allocate input, output, and eviction buffers before sampling.
Before each sample, copy 256 MiB between preallocated eviction buffers on the
same stream and wait for the copy to finish. Measure one compute kernel using
its profiler GPU start and end timestamps. Check that each window contains
one kernel on the intended device and stream. Keep cache preparation, launches
on the host, and synchronization outside the measured duration. The copy
defines the cache preparation procedure. Actual cache residency may vary.

Run three independent processes with five samples per point or case in each
process. Use the median of the five durations for the round and the median of
the three round medians for the reported duration. Retain the round medians
and raw traces. Historical `reused` runs have their own curves and remain
available for diagnostic reports.

### Central Resource Calibration

Maintain the calibration in Optest's versioned `flagcv_resource_envelopes`
section of `hardware_specs.json`. Use fixed probe source and launch definitions
across devices. Collect a complete curve for each supported access pattern and
element width. The current pointwise calibration uses the following probes.

| Resource | Measurement |
| --- | --- |
| Device execution latency | One-element touch kernel. |
| Effective bandwidth | Separate 1R1W and 2R1W curves for byte and four-byte access. Use a copy for 1R1W and combine both inputs for 2R1W. Divide logical bytes read and written by measured kernel duration. |
| Effective compute throughput | One mixed FP32 multiply/add register-chain probe and one mixed INT32 XOR/add register-chain probe, each counting both operations. Divide the declared operation count by measured kernel duration. |

Include small, cache-resident, near-boundary, and large working sets. The
current H100 full curves use nominal points of 6 KiB, 64 KiB, 1 MiB, 7 MiB,
9 MiB, 48 MiB, 52 MiB, and 192 MiB for each access pattern. Round the element
count down to the probe's 512-element block size and record the actual logical
working set across all input and output buffers. For other devices, retain
measured anchors around the relevant cache boundaries. Interpolate bandwidth
in log space between measured points in the same region. Leave a result empty
when it would require extrapolation or interpolation across an unmeasured
cache boundary.

Record device identity, cache boundaries, software and profiler versions,
probe configuration, source and compiled artifact fingerprints, sampling
protocol, and round medians. A change to the probe definitions or cache
preparation requires a new calibration version.

The mixed compute probes calibrate effective throughput for their declared
instruction mixes and dependency structure. Applying them to a workload
requires a compatible resource description and workload-class validation.
Other instruction mixes, precisions, and nonlinear operations require
appropriate shared calibration and validation.

The H100 calibration report provides the recorded software versions, profiler
identity, probe launch parameters, source snapshots, and source and compiled
artifact fingerprints.
[H100 calibration evidence](https://github.com/qcxl99/optest/blob/48915c6a9a251587fe85c24e95579c6ffc2346fd/docs/resource-calibration/h100-20261208/README.md)
