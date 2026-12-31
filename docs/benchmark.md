# Performance Benchmarking

## Python Benchmarks

After [device setup](testing.md#device-tests), run from the repository root.

```bash
python -m pytest benchmark -m add
python -m pytest benchmark -m resize --quick --preflight-only
python -m pytest benchmark -m add --dtypes float32 --metrics latency
python -m pytest benchmark -m resize --record json --output resize.json
```

The table shows input dtype, native comparison status, median latency in
milliseconds, speedup and case ID. `N/A` means no qualified comparison.
Use `-rs` for skipped cases. JSON includes the full results and diagnostics.

Example H100 output from `-m add --level core --quick` with the CUDA bridge
and `-m resize --quick --baseline none` with short smoke timing budgets.
Timings vary by device and run.

```text
add  |  Python benchmark
Dtype    Baseline status  Baseline (ms)   FlagCV (ms)       Speedup  Shape / case
float32  passed                0.016960      0.005152        3.292x  64x64  add-06aa0110346897497c88264b

resize  |  Python benchmark
Dtype    Baseline status  Baseline (ms)   FlagCV (ms)       Speedup  Shape / case
uint8    disabled                   N/A      0.006368           N/A  720x1280  resize-0000
```

### Selecting workloads

The Python benchmark covers 12 Core and extended operators and nine Prepared
Imgproc operators. These counts apply before filtering by operator or dtype.

| Pytest selection | Core and extended | Prepared Imgproc | Total timing cases |
| --- | ---: | ---: | ---: |
| `--level core` | 146 | 475 | 621 |
| `--quick` or `--first-parameter-only` | 12 | 9 | 21 |
| Default or `--level comprehensive` | 146 | 704 | 850 |
| `--imgproc-suite core` | 0 | 296 single-image cases | 296 |

The Core operator family and the `core` workload level are independent.
Both levels reuse the existing 146 Core and extended cases. The curated
level includes Imgproc Core 300, all directed perspective and remap cases,
and pairwise coverage of size, depth, channels and applicable filter, border
or threshold parameters. It retains all automatic thresholds and both
Gaussian execution paths. Batch resize belongs to `comprehensive`.

`--list-cases` follows the same level and filters as execution. Explicit
`--case-id` values override level and quick sampling. To reproduce the former
158-case benchmark, run the Core and extended tests with
`-k "not test_installed_imgproc"` and the [direct runner](#direct-execution)
with its default 12 cases.

```bash
python -m pytest benchmark -m resize --list-cases --output resize-cases.json
python -m pytest benchmark -m resize --case-id resize-0000 --preflight-only
```

### Pytest options

| Option | Purpose |
| --- | --- |
| `--builtin` | Explicitly select the default in-tree implementation. |
| `--mode kernel` | Measure device Events without Graph replay (default). |
| `--quick`, `--first-parameter-only` | Run the first matching workload per operator. |
| `--preflight-only` | Validate selected workloads against the reference without timing. JSON records `preflight_cases` and omits latency and speedup. |
| `--level` | Choose curated `core` or full `comprehensive` (default). |
| `--imgproc-suite core` | Compatibility selector for Imgproc Core 300 only. |
| `--device` | Select a logical device. Prepared Imgproc uses one visible GPU at `cuda:0`. |
| `--list-cases` or `--case-id` | List cases or select a case by ID. Earlier Python case IDs also work. |
| `--baseline` | Use `auto` (default) or `none`. Core also accepts `opencv-cuda` to request the CUDA comparator. |
| `--base-data PATH` | Load an Optest NVIDIA baseline for the Core runner. |
| `--target-profile PATH` | Load target resource measurements for matching Core cases. |
| `--benchmark-profile` | Select `default` or `long`. |
| `--benchmark-samples` | Override the number of paired rounds. |
| `--metrics` | Select table columns. Repeat for `latency_base`, `latency` or `speedup`. JSON retains all metrics. |
| `--dtypes` | Filter benchmark inputs and case discovery by dtype, e.g. `--dtypes uint8 --dtypes float32`. |
| `--warmup`, `--iter` | Set warmup and measurement budgets in milliseconds for non-Graph timing. |
| `--record json` and `--output PATH` | Save the full report alongside the table. The default benchmark filename is `benchmark_result.json`. |
| `--record log` | Print the existing JSON log instead of the table. |

`--preflight-only` excludes `--list-cases`, `--profile-only` and `--dummy-candidate`.
See [Python evaluation](operator-development.md#python-evaluation) for overrides
and profiling.

## C++ Benchmarks

Enable `-DFLAGCV_BUILD_BENCHMARKS=ON` in the [device build](testing.md#build-and-run).

```bash
BIN="$BUILD_DIR/backends/$BACKEND/validation/flagcv_benchmark_$BACKEND"
"$BIN" 0 /tmp/flagcv-cpp.csv
"$BIN" 0 /tmp/flagcv-cpp-diag.csv 21 --diagnostics
```

The Core CSV covers explicit Handle calls and three `setDevice` comparisons
(`add`, `bitwise_not`, `flip`). Cases run on one stream with preallocated
buffers after warmup and CPU validation. Device latency uses Events.
API latency starts with a drained stream and ends when submitted work
completes. `--diagnostics` adds host submission and batch measurements.

For `inRange`, `findContours` and `blobFromImagesWithParams`, the extended
test writes batched Event and synchronized API latency in microseconds.

```bash
"$BUILD_DIR/backends/$BACKEND/validation/flagcv_test_${BACKEND}_extended_imgproc" \
  --performance > /tmp/flagcv-extended-cpp.csv
```

## Prepared Imgproc

The [shared runner](../benchmark/imgproc_live.py) checks Python and C++ against
OpenCV CPU using the same [manifest](../workloads/imgproc.json).
Pytest handles [build and installation selection](testing.md#run-without-installing-flagcv).
Use `--baseline none` to disable comparator timing while retaining CPU checks.

### Direct execution

Use the [live runner build](testing.md#build-and-run) for a combined C++ and
Python report with `scope=build_tree`.

```bash
python -m benchmark.imgproc_live --build-dir "$BUILD_DIR" \
  --verify-only --output /tmp/imgproc-build.json
```

For `scope=current_install`, install and relocate the build first. On HIP
replace `nvidia` with `amd` or `hygon` and pass `--device-uuid` with the
visible GPU's physical UUID.

```bash
prefix=/path/to/relocated/prefix
data="$prefix/share/flagcv"
PYTHONPATH="$data:$data/compiler:${PYTHONPATH:-}" \
  python "$data/benchmark/imgproc_live.py" --prefix "$prefix" \
  --backend nvidia --verify-only --output /tmp/imgproc-verify.json
```

| Purpose | Pytest benchmark | Direct runner |
| --- | --- | --- |
| Check without timing | `--preflight-only` | `--verify-only` |
| Select individual workloads | `--case-id ID` | `--case ID` |
| Select the single-image Core suite | `--imgproc-suite core` | `--imgproc-suite core` |
| Choose a timing preset | `--benchmark-profile default` or `long` | `--profile default` or `long` |

The direct runner also accepts `--diagnostics` for compiler traces and
`--case-manifest` for frozen first-family fixtures. Both entry points accept
Python timing overrides. C++ uses its own protocol.

### Imgproc Core 300

`--level core` includes 300 single-image API cases including 30
application scenarios. Correctness and direct `--verify-only` retain all IDs.
Benchmark discovery, preflight and timing use 296 distinct workloads.

| Operator | Correctness | Timing |
| --- | ---: | ---: |
| resize | 92 | 92 |
| warpAffine | 73 | 69 |
| cvtColor | 135 | 135 |

Four `warpAffine` AREA cases share timings with equivalent LINEAR cases.
An AREA case selected alone keeps its ID. When both are selected for timing,
the direct report records the mapping in `requested_case_groups`. Single-image
and batch resize are separate workloads.

```bash
python -m pytest benchmark --level core -m "resize or warpAffine or cvtColor" \
  --list-cases --output cases.json
```

### Optest evaluation of installed Imgproc

Select Prepared Imgproc operators explicitly or include the beta stage.
Keep checkout and package manifests in sync. Use the same visible device
in Optest and pytest. For installed HIP runs, export `FLAGCV_IMGPROC_DEVICE_UUID`.

```bash
export FLAGCV_IMGPROC_PREFIX="$prefix"
python -m pytest tests -m cvtColor --ref cpu
python -m pytest benchmark -m cvtColor --record json --output /tmp/color.json
unset FLAGCV_IMGPROC_PREFIX
```

## Baselines

### Native baselines

| Backend | Comparator | Supported cases |
| --- | --- | --- |
| NVIDIA (H100, H20) | OpenCV CUDA | Cases with equivalent OpenCV CUDA semantics. |
| Hygon BW1000 | ATen `out=` | Packed single-channel unmasked FP32 add, subtract, unit-scale multiply, and UINT8 AND and NOT. |

Native speedup divides median comparator latency by median FlagCV latency.
Require matching semantics, device, stream, preallocated outputs and Event
protocol. See [ATen layout and alignment checks](../baseline/aten/hip.py).
UINT16 multiply benchmarks use `[0, 32767]` inputs
(`input_domain=u16_product_in_i32`). See the [correctness reference](testing.md#uint16-multiplication).

### Reading comparison results

| `formal_source` | Meaning | `reference_target` |
| --- | --- | ---: |
| `origin` | Same-device native comparison | 0.90× |
| `nv_baseline` | Legacy NVIDIA Event comparison | 0.80× |

A failed native comparison leaves `formal_speedup` empty. If the comparator is
unavailable, the [result selector](../benchmark/result.py) can use a compatible
[Optest baseline](https://github.com/qcxl99/optest/blob/ec1eb1330661ca856032717e5afb77ef936655f7/data/op_flagcv_perf_baseline.json)
provided via `--base-data`. Match case configuration, dtype and timing protocol.
`compared_speedup` divides the raw NVIDIA-to-FlagCV Event ratio by the measured
target-to-reference resource factor. Report the two sources separately.

### OpenCV CUDA bridge

Build OpenCV 5 with `core` and `cudaarithm` for the target GPU. Set `OpenCV_DIR`
to that build's CMake package directory, then build the bridge from the FlagCV
checkout. The bridge uses the caller's stream and preallocated output.

```bash
cmake -S baseline/opencv -B build-opencv-cuda -DOpenCV_DIR="$OpenCV_DIR"
cmake --build build-opencv-cuda --parallel
export FLAGCV_OPENCV_LIBRARY="$PWD/build-opencv-cuda/libflagcv_opencv_cuda.so"
```

Use `--baseline auto` with the bridge loaded.

### NVIDIA baseline collection with Optest

Use an Optest checkout with FlagCV registration, the CUDA bridge and Nsight
Compute counter access. Set `GPU_UUID` to the visible GPU, `REFERENCE_CHIP` to
its name without the `NVIDIA ` prefix and `OP` to one or more comma-separated
[operator IDs](../conf/operators.yaml) with native recipes.

```bash
COLLECT=/path/to/optest/src/nv_baseline/collect_registered.py
CUDA_VISIBLE_DEVICES="$GPU_UUID" python "$COLLECT" FlagCV "$PWD" \
  --reference-chip "$REFERENCE_CHIP" --ops "$OP" \
  --output /tmp/flagcv-native-baseline.json --report-dir /tmp/flagcv-native-ncu
```

Choose new output paths per run. Use `--plan` to inspect commands or
`--check` to preflight one case per operator.

## Measurement Methodology

`--mode kernel` measures device Events without Graph replay. Core, extended
and CUDA Imgproc workloads use Triton `do_bench`. HIP Imgproc records
current-stream Events around individual calls.

The [default protocol](../benchmark/protocol.py) uses 25 ms warmup, a 100 ms
measurement budget and three rounds. The long profile uses 1000 ms warmup.
Core workloads that mutate inputs instead use five warmups and 25 samples
per round, restoring inputs outside the timed region. Reports retain the
rounds and use the median latency.

## Performance Contribution Requirements

- Reuse existing workloads and cover the affected paths. Include small,
  medium and large inputs for new operators.
- Record hardware, software, case IDs, input domain, timing protocol and
  an eligible native comparison when available. Describe logical traffic,
  dispatch variants and extra stages for performance changes.
- Separate Event latency, synchronized API latency and profiler kernel
  duration. Host submission can affect short Event measurements.
- For cache experiments, separate cold start, fresh-process reuse and steady
  state. Test stable and changing bindings. Report Graph creation, first
  replay and repeated replay separately from native Event speedup.

## Hardware Resource Normalization

Resource estimates are diagnostics for validated single-kernel workloads.
Use profiler timestamps and matching `evicted` calibration curves on both
devices. `--target-profile` also accepts legacy DRAM diagnostics.

For device `p`, the resource cost `M_p` is the minimum over legal strategies
of the maximum of launch latency, logical bytes divided by effective bandwidth,
and compute time. Sum costs sharing a pipeline before taking the maximum.
Use measured curves for the matching access pattern and precision. Interpolate
only within a measured cache region. Leave unsupported estimates empty.

For reference device `N` and target `X`, let `R = M_X / M_N` and let `K`
denote measured kernel duration. The reference-equivalent candidate duration
is `K_X / R`, target efficiency is `M_X / K_X` and the estimated target speedup
is `K_N × R / K_X`. Validate estimates on held-out cases with matching
semantics, dispatch and cache conditions. Report coverage and error separately.

See Optest's [sampling protocol](https://github.com/qcxl99/optest/blob/48915c6a9a251587fe85c24e95579c6ffc2346fd/docs/resource-calibration/h100-20261208/sources/protocol.md.txt)
and [H100 calibration evidence](https://github.com/qcxl99/optest/blob/48915c6a9a251587fe85c24e95579c6ffc2346fd/docs/resource-calibration/h100-20261208/README.md)
for the probes, recorded measurements and source versions.
