# Testing Guide

Run from the checkout on Linux. Use Python 3.10+, pytest, PyTorch and OpenCV
(`cv2`). C++ builds need CMake 3.23+ and a C++17 compiler.

## Host Tests

The host profile uses CPU PyTorch and OpenCV. It builds without a vendor
SDK, runs C++ and Python tests and checks the relocated installation.
Choose a new output directory. For Python alone, use the second command.

```bash
python tools/check_merge.py --profile host --output /tmp/flagcv-host
python -m pytest tests/python/host
```

## Device Tests

Activate the matching PyTorch, SDK and driver environment. Select one
visible GPU (`cuda:0` in Python). Use separate build directories per backend.

| `BACKEND` | Device | SDK | FlagTree |
| --- | --- | --- | --- |
| `nvidia` | H100, H20 (SM90) | CUDA 12.8.93 | `0.7.1.dev20261125` |
| `amd` | W7900D (`gfx1100`, wave32) | ROCm 7.2.4 | `0.7.0+amd3.6` |
| `hygon` | BW1000 (`gfx936`, wave64) | DTK 26.04 | `0.7.0+hcu3.6` |
| `hygon` | BW1101 (`gfx938`, wave64) | DTK 26.10 | `0.7.1a1+hcu3.6` |

C++ device tests and Prepared Imgproc need OpenCV 5 with `core` and `imgproc`.
Export `OpenCV_DIR` pointing to the directory containing `OpenCVConfig.cmake`.
For Prepared Imgproc, use the same libraries for Python and C++. The OpenCV
4 wheel in the Python `test` extra is for host tests.

After activating the vendor environment, set these paths once. Replace
the OpenCV path and device index with your installation and available GPU.

```bash
export FLAGCV_PYTHON="$(command -v python)"
export OpenCV_DIR=/path/to/opencv/lib/cmake/opencv5
GPU=0
```

### NVIDIA environment

Set `BACKEND=nvidia`. For Prepared Imgproc, set `CUDA_VISIBLE_DEVICES` to
one full GPU UUID from `nvidia-smi`. OpenCV also needs `cudawarping`,
`cudaimgproc`, `cudaarithm` and `cudafilters`, even with `--baseline none`.
The provider requires the pinned wheel below and its bundled Triton 3.6.0.

```bash
export BACKEND=nvidia GEMS_VENDOR=nvidia
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
FLAGTREE_VERSION=0.7.1.dev20261125
python -m pip install --no-deps --target /opt/flagcv-flagtree \
  --index-url https://resource.flagos.net/repository/flagos-pypi-daily/simple/ \
  "flagtree-nvidia==$FLAGTREE_VERSION"
export PYTHONPATH="/opt/flagcv-flagtree:${PYTHONPATH:-}"
"$FLAGCV_PYTHON" -c 'import importlib.metadata as m, triton; print(m.version("flagtree-nvidia"), triton.__version__, triton.__file__)'
```

### AMD and Hygon environments

Choose the matching SDK. PyTorch, the C++ runner and plugin must load
the same HIP runtime. Adjust the SDK root for nonstandard installations.

```bash
# AMD W7900D
export BACKEND=amd GEMS_VENDOR=amd HIP_VISIBLE_DEVICES="$GPU"
export HIP_CMAKE_DIR=/opt/rocm/lib/cmake/hip
```

```bash
# Hygon BW1000 or BW1101
export BACKEND=hygon GEMS_VENDOR=hygon HIP_VISIBLE_DEVICES="$GPU"
export HIP_CMAKE_DIR=/opt/dtk/lib/cmake/hip
```

### Run without installing FlagCV

Pytest uses the in-tree implementation by default. Existing scripts may
pass `--builtin`. Use `-m` with a public operator name. The last command
includes unmarked device regressions.

```bash
python -m pytest tests -m resize --quick
python -m pytest tests -m add --first-parameter-only
python -m pytest tests/python/test_*.py
```

| Correctness selection | Coverage |
| --- | --- |
| `--quick` | One case per marked operator. When operator tests are present, unmarked regressions are excluded. |
| `--first-parameter-only` | First parameter set per test function and operator. |
| No level | Standard device tests and 12 representative Prepared Imgproc cases. |
| `--level core` | Standard device tests and 479 curated Prepared Imgproc cases, including Imgproc Core 300. |
| `--level comprehensive` | Standard device tests and all Prepared Imgproc fixtures. |
| `--imgproc-suite core` | Compatibility selector for the 300 single-image API cases for `resize`, `warpAffine` and `cvtColor`. |

Pytest groups Prepared Imgproc cases by operator. For example, the following
commands select 300 API cases but report three pytest items.

```bash
python -m pytest tests --level core -m "resize or warpAffine or cvtColor"
# Expected: 3 passed
```

See [benchmark selection](benchmark.md#selecting-workloads) for timing cases.
Core and extended operators use Python directly. For Prepared Imgproc,
pytest uses the first applicable setting.

| Setting | Prepared Imgproc execution |
| --- | --- |
| `FLAGCV_IMGPROC_PREFIX` | Use the [relocated installation](benchmark.md#optest-evaluation-of-installed-imgproc). HIP also requires `FLAGCV_IMGPROC_DEVICE_UUID`. |
| `FLAGCV_BUILD_DIR` | Reuse a build from this checkout. Rebuild it after source changes. |
| Neither set | Build `flagcv_imgproc_live` on first use under `.pytest_cache/d/imgproc/<backend>`. Later sessions build incrementally. |

Collection and `--list-cases` require no build. For archives without Git
metadata, supply the original Git tree ID as `FLAGCV_BENCHMARK_SOURCE_ID`
in the environment for pytest or as a CMake cache variable for manual builds.

### Build and run

Use Bash with `BACKEND` set above. CTest runs in the build directory.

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
```

To reuse this build for Prepared Imgproc, enable the live runners.

```bash
cmake -S . -B "$BUILD_DIR" -DFLAGCV_BUILD_BENCHMARKS=ON \
  -DFLAGCV_BENCHMARK_IMGPROC_BACKEND="$BACKEND"
cmake --build "$BUILD_DIR" --target flagcv_imgproc_live --parallel
export FLAGCV_BUILD_DIR="$BUILD_DIR"
python -m pytest tests -m resize --quick
```

### Repeated execution

```bash
ctest --test-dir "$BUILD_DIR" -R 'runtime|execution_cache' --output-on-failure
python -m pytest tests/python/test_execution_cache.py --device cuda:0
```

Check reuse across calls and streams. Pixel values may change. Prepare a
new binding when storage, layout or parameters change. Check that rejected
workspace leaves the next valid call usable. For device selection changes,
verify SDK device restoration and `setDevice()` switching on multiple GPUs.

## Numerical Accuracy

Use OpenCV CPU as the default reference and select the rule by **output**
dtype and operation. Record the OpenCV version, build and CPU dispatch settings.
Python and C++ share [tolerances](../reference/tolerance.json).

| Rule | Scope |
| --- | --- |
| Exact | Integer, boolean, mask and index outputs, including the 8U mask from `inRange`. |
| Bit-exact | Bitwise operators, flip, nearest-neighbor sampling, channel copies, and `copyMakeBorder` and `threshold` outputs. Masked-out pixels, untouched storage and read-only inputs also retain their bits. |
| Elementwise floating-point bound | `abs(actual - reference) <= epsilon * max(1, abs(reference))`. Use `1e-4` for FP16 and FP32, and `4e-12` for FP64. NaNs must occur at the same positions and infinities must have matching signs. |
| Structured equivalence | `findContours` checks the vertices and hierarchy after normalization. |

For transparent cubic sampling, match computed NaN positions and preserve
untouched pixels bit for bit, including signed zero. Directed FP32 add,
subtract and multiply regressions use relative tolerance `1e-5` with zero
absolute tolerance. Any one-LSB or one-ULP exception needs a documented,
reproducible rounding difference specific to the operator and input domain.

### UINT16 multiplication

For unit-scale `1×1 U16C1`, widen to unsigned 32-bit integers and check
`min(a * b, 65535)` exactly. Other validated extents use OpenCV CPU with
optimizations disabled. See [multiply_u16_saturation](../tests/cpp/test_gpu.cpp).

### Prepared Imgproc references

Use OpenCV 5.0.0 built with `-DCPU_BASELINE=SSE3 -DCPU_DISPATCH= -DWITH_IPP=OFF`
for directed geometry and filter tests. CPU dispatch can affect sampling ties
and accumulation order. Configure `-DFLAGCV_TEST_COMPREHENSIVE=ON` or pass
`--comprehensive` to `tools/check_merge.py` for the full C++ projective matrix.

- Check sampling coordinates and borders independently of floating-point error.
  Directed color cases also bound error by the largest input magnitude and reference output.
- Integer `GaussianBlur` uses 8 or 16 fractional bits for 8U or 16U input
  and rounds half up after both axes.
- Integer `filter2D` rounds ties to even and saturates. OpenCV's DFT can
  shift exact ties. The [filter tests](../tests/cpp/test_spatial_filters.cpp)
  use independent half-weight references and exact binary64 sums of
  power-of-two terms across [supported depths](operators.md#filtering).

## Installation and Integration Testing

The device profile runs device tests and benchmarks, relocates the installation
and checks the [standalone consumer](../tests/consumer) against that prefix.
NVIDIA also builds the [CUDA bridge](benchmark.md#opencv-cuda-bridge).
Use a new output directory for each run.

```bash
profile_args=()
if [[ "$BACKEND" == amd || "$BACKEND" == hygon ]]; then
  profile_args+=(--hip-dir "$HIP_CMAKE_DIR")
fi
python tools/check_merge.py --profile "$BACKEND" --opencv-dir "$OpenCV_DIR" \
  --output "/tmp/flagcv-$BACKEND" "${profile_args[@]}"
```

Add `--prepared-imgproc` to validate and time the representative cases after
relocation. HIP also requires `--device-uuid` with the physical GPU UUID.
For compiler dependency changes, verify recompilation after modifying the
installed dependency and restarting the consumer.
