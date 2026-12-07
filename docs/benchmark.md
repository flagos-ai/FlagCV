# Performance Benchmarking

## Python Benchmarks

Set up the SDK, FlagTree and visible device using the
[Testing Guide](testing.md#device-tests). From the checkout, run an operator
benchmark with the built-in implementation. It uses the production registry,
provider, compiler signature and launch plan. Cases pass correctness checks
before timing, and the output buffers are preallocated. The Core workloads are
shared by Python benchmarks and Optest recipes. The [operator table](operators.md)
describes the public C++ API.

The Python Core report covers 118 timing cases across the nine Core and extended
operators. The [Optest registry](../conf/operators.yaml) also lists the installed
Imgproc suite. The C++ Core CSV covers 112
explicit Handle cases across the original six operators and three additional
`setDevice` timings. Prepared Imgproc and border operations use the
[installed Imgproc benchmark](#prepared-imgproc).
The acceptance report records case counts per operator for Python and C++ Core.

For native OpenCV CUDA comparisons, build the [OpenCV CUDA bridge](#opencv-cuda-bridge) first.

```bash
python -m pytest benchmark -m add --builtin --device cuda:0 \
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
use a compatible Python and C++ OpenCV build. NVIDIA uses `CUDA_VISIBLE_DEVICES`
with the GPU UUID. HIP uses the SDK's visibility setting and `--device-uuid`
with that card's physical UUID.

```bash
prefix=/path/to/relocated/prefix
data="$prefix/share/flagcv"
PYTHONPATH="$data:$data/compiler:${PYTHONPATH:-}" \
  python "$data/benchmark/imgproc_live.py" --prefix "$prefix" \
  --backend nvidia --verify-only --output /tmp/imgproc-verify.json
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

### Optest evaluation of installed Imgproc

Set `FLAGCV_IMGPROC_PREFIX` to the relocated prefix and, on HIP, set
`FLAGCV_IMGPROC_DEVICE_UUID` to the physical UUID of the visible device. Select
the same device in Optest. The accuracy and benchmark pytest markers use the
representative cases from the installed manifest:

```bash
python -m pytest tests -m cvtColor --builtin --ref cpu
python -m pytest benchmark -m cvtColor --builtin --record json --output /tmp/color.json
```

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
by the [ATen adapter](../adapters/aten_hip.py). UINT16 multiply performance
comparisons use inputs in `[0, 32767]` and report the domain as
`input_domain=u16_product_in_i32`. See [Numerical Accuracy](testing.md#uint16-multiplication)
for the correctness reference. Native speedup is the
native median latency divided by the FlagCV median latency. A failed native
comparison leaves the formal speedup empty and records the reason.

### External baselines

For a reproducibility example, load this [archived Optest baseline](https://github.com/qcxl99/optest/blob/ec1eb1330661ca856032717e5afb77ef936655f7/data/op_flagcv_perf_baseline.json)
with `--base-data`. Each match uses the full case configuration, dtype and timing
protocol. The raw ratio is NVIDIA baseline latency divided by FlagCV latency.
For eligible cases, divide that ratio by a measured resource factor, calculated
as target hardware throughput divided by throughput on the actual NVIDIA
reference device.

Use comparable DRAM traffic or verified scalar FP32 compute measurements for the
same resource on both devices. Keep the measured latency and raw ratio when a
factor or the evidence for applying it is missing. `--target-profile` can supply
optional measurements for the target device. See the
[comparison implementation](../helpers/baseline.py) for matching rules.
Optest's optional baseline configuration allows the run to continue when the
external file is absent. The resource factor for Python comparisons does not
apply to the C++ API benchmark. The 0.90× native and 0.80× equivalent targets
are reference values.

### Device kernel transfer estimates

With `--target-profile`, eligible DRAM-bound cases can report a diagnostic
kernel-duration estimate using measured bandwidth on both devices. See the
[trace and calibration requirements](../helpers/kernel_diagnostics.py). Formal
native and external speedups follow their corresponding Event timing protocols.

### OpenCV CUDA bridge

Build OpenCV 5 with `core` and `cudaarithm` for the target GPU. Set `OpenCV_DIR`
to that build's CMake package directory, then build the bridge from the FlagCV
checkout. The bridge uses the caller's stream and preallocated output.

```bash
cmake -S adapters/opencv_cuda -B build-opencv-cuda -DOpenCV_DIR="$OpenCV_DIR"
cmake --build build-opencv-cuda --parallel
export FLAGCV_OPENCV_LIBRARY="$PWD/build-opencv-cuda/libflagcv_opencv_cuda.so"
```

With the bridge loaded, run the Python benchmark with `--baseline auto`.
Add `--base-data /path/to/optest/data/op_flagcv_perf_baseline.json` to load the
published reference alongside it.

### NVIDIA baseline collection with Optest

Use an Optest checkout containing the FlagCV registration, such as the
revision linked above. Select the GPU with `CUDA_VISIBLE_DEVICES`. Set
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
the resolved command on a Host; `--check` performs a device preflight and checks
one case. Omit `--ops` to collect all registered cases. Optest owns the collector
and baseline files. Keep measurements and validation reports with the PR, CI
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
measured latency. Cross-platform resource scaling is approximate, particularly
for short or cache-resident workloads. C++ Event and API latencies are
reported separately.
