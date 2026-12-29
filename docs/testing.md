# Testing Guide

## Requirements

Run the commands from the FlagCV checkout with CMake 3.23 or later and a C++17
compiler. Python tests require Python 3.10 or later, pytest, PyTorch and OpenCV
with an importable `cv2` module. Host tests use CPU PyTorch and OpenCV. Device
tests use PyTorch and FlagTree for the selected backend, the vendor SDK and
a compatible driver. C++ device tests require OpenCV 5 with the `core` and `imgproc` modules.
Set `OpenCV_DIR` to the directory containing `OpenCVConfig.cmake`.

## Host Tests

The host profile builds the library without a vendor SDK, runs C++ and Python
tests, and checks integration with the installed package. Give `--output` a new
directory for the logs, test XML and summary.

```bash
python tools/check_merge.py --profile host --output /tmp/flagcv-host
```

For the Python host suite, run `python -m pytest tests/python/host`. To configure a
library-only build without a backend, set `FLAGCV_BACKENDS` to an empty value
and set `FLAGCV_BUILD_TESTS=OFF` and `FLAGCV_BUILD_BENCHMARKS=OFF`.

## Device Tests

Choose one of the [validated backends](operators.md#hardware-support) and its
toolchain below.
Use separate build directories and caches for different backends.

| Backend | SDK setup | CMake test option | CTest label |
| --- | --- | --- | --- |
| `nvidia` | CUDA Toolkit and a compatible NVIDIA driver | `FLAGCV_TEST_NVIDIA` | `nvidia` |
| `amd` | ROCm. Set `HIP_CMAKE_DIR` to the ROCm HIP CMake package directory. | `FLAGCV_TEST_AMD` | `amd` |
| `hygon` | DTK. Set `HIP_CMAKE_DIR` to the DTK HIP CMake package directory. | `FLAGCV_TEST_HYGON` | `hygon` |

### NVIDIA environment

The validated H100 and H20 (SM90) setup uses CUDA Toolkit 12.8.93. The NVIDIA
provider requires the exact `flagtree-nvidia` release shown below and its
bundled Triton 3.6.0. Install the wheel in a separate directory and make it
visible to the compiler process.

```bash
FLAGTREE_VERSION=0.7.1.dev20261125
python -m pip install --no-deps --target /opt/flagcv-flagtree \
  --index-url https://resource.flagos.net/repository/flagos-pypi-daily/simple/ \
  "flagtree-nvidia==$FLAGTREE_VERSION"
export PYTHONPATH="/opt/flagcv-flagtree:${PYTHONPATH:-}"
export FLAGCV_PYTHON="$(command -v python)"
"$FLAGCV_PYTHON" -c 'import importlib.metadata as m, triton; print(m.version("flagtree-nvidia"), triton.__version__, triton.__file__)'
```

Check that the output shows the pinned wheel, Triton 3.6.0 and a module path
under the wheel's install directory. Use `CUDA_VISIBLE_DEVICES` to select the
test device, for example by GPU UUID.

### AMD and Hygon environments

Activate the ROCm or DTK environment and its compatible FlagTree installation.
Use the versions validated for your device.

| Device | SDK | FlagTree |
| --- | --- | --- |
| W7900D (`gfx1100`, wave32) | ROCm 7.2.4 | `0.7.0+amd3.6` |
| BW1000 (`gfx936`, wave64) | DTK 26.04 | `0.7.0+hcu3.6` |
| BW1101 (`gfx938`, wave64) | DTK 26.10 | `0.7.1a1+hcu3.6` |

Both backends use their SDK's `hip::host` CMake target and a Triton target in
`hip:<architecture>:<wave-width>` form. Use `amd` or `hygon` when constructing
a `Handle` or setting `GEMS_VENDOR`. Select the device with
the SDK's device visibility settings, for example `HIP_VISIBLE_DEVICES`.

### Build and run

Set `BACKEND` to a backend key in the table. The example defaults to NVIDIA.
For AMD or Hygon, set `HIP_CMAKE_DIR` as described above. The selected GPU is
visible to Python as `cuda:0` in these environments.

```bash
BACKEND=${BACKEND:-nvidia}
BUILD_DIR="build-$BACKEND"
TEST_OPTION="FLAGCV_TEST_${BACKEND^^}"
sdk_args=()
if [[ "$BACKEND" == amd || "$BACKEND" == hygon ]]; then
  : "${HIP_CMAKE_DIR:?Set the HIP CMake package directory for the selected SDK}"
  sdk_args+=("-Dhip_DIR=$HIP_CMAKE_DIR")
fi

cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DFLAGCV_BACKENDS="$BACKEND" -DFLAGCV_BUILD_TESTS=ON \
  "-D$TEST_OPTION=ON" -DOpenCV_DIR="$OpenCV_DIR" "${sdk_args[@]}"
cmake --build "$BUILD_DIR" --parallel
ctest --test-dir "$BUILD_DIR" -L host --no-tests=error --output-on-failure
ctest --test-dir "$BUILD_DIR" -L "$BACKEND" --no-tests=error --output-on-failure
GEMS_VENDOR="$BACKEND" python -m pytest -q tests/python/test_*.py --builtin --device cuda:0
```

To test a single operator, replace `tests/python/test_*.py` with its module, such as
`tests/python/test_add.py`. See [Operator Development](operator-development.md#python-evaluation)
for implementation overrides, independent references and profiling.

For operator changes, cover the affected depths and channels, pitched images,
ROI, masks, in-place calls, input protection and guard bytes as applicable.
Runtime and backend changes should also cover the affected compilation, cache,
dispatch, stream and resource-lifetime paths. For device-binding changes on a
multi-GPU system, check SDK device restoration and `setDevice()` switching.

### Repeated execution

Run `ctest --test-dir "$BUILD_DIR" -R 'runtime|execution_cache' --output-on-failure`
and `python -m pytest -q tests/python/test_execution_cache.py --builtin --device cuda:0`.
The host trace checks compile, load and launch counts. The C++ device test
changes streams, cutoff, destination pitch and caller-owned workspace. A
rejected workspace must leave the next valid call usable.

The Python test reuses a prepared call with the same operands on another
stream. Pixel contents may change. After replacing storage or changing a
layout or parameter, call the candidate again or prepare a new binding.
The test also uses the standard reference, override and dummy-candidate
paths. These checks work without CUDA Graph support.

## Numerical Accuracy

Correctness tests and benchmark preflight checks use OpenCV CPU by default.
Python uses the `cv2` reference and C++ uses the corresponding `cv::Mat`
operation. Record the OpenCV version, build and CPU dispatch settings with
the evidence. The [shared tolerance file](../reference/tolerance.json) supplies
the same floating-point thresholds to Python and C++.

| Rule | Scope |
| --- | --- |
| Exact | Integer, boolean, mask and index outputs, including the 8U mask from `inRange`. |
| Bit-exact | Bitwise operators, flip, nearest-neighbor sampling, channel copies, and `copyMakeBorder` and `threshold` outputs. Masked-out pixels, untouched storage and read-only inputs also retain their bits. |
| Elementwise floating-point bound | `abs(actual - reference) <= epsilon * max(1, abs(reference))`. Use `1e-4` for FP16 and FP32, and `4e-12` for FP64. NaNs must occur at the same positions and infinities must have matching signs. |
| Structured equivalence | `findContours` checks the vertices and hierarchy after normalization. |

Choose the rule using the **output** dtype and the operation's semantics.
FP32 blob output uses the floating-point bound even for integer inputs. The
bound applies to each element. Tests independently verify border selection,
sampling coordinates, rounding, saturation and mask behavior.

For cubic sampling with a transparent border, compare computed NaNs by
position. Their payloads can differ across devices. Compare untouched
destination pixels bit for bit, including the sign of zero.

Directed add, subtract and multiply fixtures retain the FP32 relative bound
of `1e-5` with zero absolute tolerance. They exercise cancellation, near-zero
results and non-unit C++ multiply scales. Other directed checks cover resize
interpolation, the affine cubic fringe and large-magnitude color conversion.
A one-LSB integer or one-ULP floating-point exception requires a documented,
reproducible rounding difference tied to the operator and input domain. The
common rules currently apply without either exception.

### UINT16 multiplication

16U multiplication saturates at 65535. The unit-scale `1×1 U16C1` test uses a
mathematical reference that widens both operands to 32-bit unsigned integers and
checks for exactly `min(a * b, 65535)`. Other validated extents use the OpenCV CPU
reference with optimizations disabled. See `multiply_u16_saturation` in the
[C++ device tests](../tests/cpp/test_gpu.cpp).

### Prepared Imgproc references

The device profile includes resize, warpaffine, cvtcolor, projective,
border_threshold, spatial_filters and extended_imgproc targets.
Projective covers both
warpPerspective and remap. Border/threshold and spatial tests each cover
both operators in the family.

Core Python geometry tests use 48 regular cases covering the interpolation
and border pairs in both operators, plus directed regressions. CTest uses
the C++ projective smoke matrix and keeps the public API contract checks.
For comprehensive validation, configure with
`-DFLAGCV_TEST_COMPREHENSIVE=ON` or pass `--comprehensive` to
`tools/check_merge.py` to run the full C++ projective matrix. Use the
[benchmark diagnostics](benchmark.md#prepared-imgproc) when compiler or
profiler evidence is needed.

Use OpenCV 5.0.0 built with `-DCPU_BASELINE=SSE3 -DCPU_DISPATCH= -DWITH_IPP=OFF`
for the directed geometry and filter oracles. Different CPU dispatch paths
can change sampling ties and accumulation order.

The directed color conversion fixtures check an additional bound based on
the largest absolute input component and the reference output. Geometry
fixtures exercise CPU sampling coordinates and borders separately from
floating-point accuracy.

The integer half-weight `filter2D` fixtures use an independent ties-to-even
reference for 8U at 13×13 and 17×17 and 16U at 9×9 and 11×11. They exercise
exact half-integer ties that may fall on either side of a rounding boundary
in OpenCV's DFT route. Separate directed tests cover large coefficients,
cancellation and saturation. Six 9×9 and 13×13 cases use general floating
coefficients and compare directly with OpenCV CPU. The randomized test uses an independent exact
binary64 sum with power-of-two fractions for 9×9 and 13×13 kernels, covering
all 13 supported depth pairs, C1–C4, packed and pitched views, and extreme
integer inputs. See [Spatial Filters](spatial-filters.md) for the support scope.

## Installation and Integration Testing

Use the selected device profile to check installation alongside the C++ and
Python device tests. It installs the library, relocates the installation,
builds the [standalone consumer](../tests/consumer) against the relocated package
with `find_package(FlagCV CONFIG REQUIRED)`, and checks that the runtime comes
from the new prefix. It exercises the explicit and convenience C++ APIs on
the selected backend. The NVIDIA profile also builds the [OpenCV CUDA bridge](benchmark.md#opencv-cuda-bridge)
and needs OpenCV `cudaarithm`. Use a new output directory for each run.

```bash
profile_args=()
if [[ "$BACKEND" == amd || "$BACKEND" == hygon ]]; then
  profile_args+=(--hip-dir "$HIP_CMAKE_DIR")
fi
python tools/check_merge.py --profile "$BACKEND" --opencv-dir "$OpenCV_DIR" \
  --output "/tmp/flagcv-$BACKEND" "${profile_args[@]}"
```

Add `--prepared-imgproc` to include the
[installed Imgproc benchmark](benchmark.md#prepared-imgproc). For HIP, pass
the selected GPU's physical UUID with `--device-uuid`.

For changes to installed compiler dependencies, check recompilation after
modifying the shared dependency in the relocated package and restarting the
consumer. Include the tested device, toolchain and commit with the PR results.
