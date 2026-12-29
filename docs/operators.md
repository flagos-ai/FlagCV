# Supported Operators and Hardware

The tables summarize the public C++ operator families and their supported
input depths. See the [C++ API guide](cpp-operators.md) and public headers
([core.hpp](../include/flagcv/core.hpp), [imgproc.hpp](../include/flagcv/imgproc.hpp))
for parameters, output formats, memory and stream requirements.

## Operators

### Arithmetic

| Operator | Supported depths | Capabilities |
| --- | --- | --- |
| `add` | 8U, 16U, 16F, 32F | Saturating 8U/16U arithmetic, optional mask, in-place |
| `subtract` | 8U, 16U, 16F, 32F | Saturating 8U/16U arithmetic, optional mask, in-place |
| `multiply` | 8U, 16U, 16F, 32F | Saturating 8U/16U arithmetic, unit scale by default, finite non-unit scale for 32F, in-place |
| `max` | 8U, 8S, 16U, 16S, 32S, 32F, 64F | Elementwise maximum, in-place |

Floating-point maxima preserve like-signed zeros and select positive zero for
mixed signs. A single NaN yields the other operand. Two NaNs yield a NaN.

### Logical

| Operator | Supported depths | Capabilities |
| --- | --- | --- |
| `bitwise_and` | All `Depth` values | Bitwise AND, optional mask, in-place |
| `bitwise_or` | All `Depth` values | Bitwise OR, optional mask, in-place |
| `bitwise_xor` | All `Depth` values | Bitwise XOR, optional mask, in-place |
| `bitwise_not` | All `Depth` values | Bitwise inversion, optional mask, in-place |
| `inRange` | 8U, 8S, 16U, 16S, 32S, 32F, 64F | Inclusive per-channel bounds, 8U mask output |

### Geometric Transformations

| Operator | Supported depths | Capabilities |
| --- | --- | --- |
| `resize` | 8U, 32F | Nearest, linear, cubic and area interpolation, plus `resizeBatch` for 8U |
| `warpAffine` | 8U, 16U, 32F | Forward and inverse affine transforms |
| `warpPerspective` | 8U, 16U, 32F | Forward and inverse perspective transforms |
| `remap` | 8U, 16U, 32F | Floating-point and fixed-point maps, absolute and relative coordinates |
| `flip` | All `Depth` values | Reverse rows, columns or both, in-place |

### Color Conversions

| Operator | Supported depths | Capabilities |
| --- | --- | --- |
| `cvtColor` | 8U, 16U, 32F (code-dependent) | Channel reordering, grayscale, YUV and YCrCb, BGR565 and BGR555, Bayer, XYZ, Lab, Luv and forward HSV |

HSV conversion supports 8U BGR or RGB input, including full-range variants.
Reverse HSV and HLS conversions are currently unsupported. Use `cvtColorOutput()`
to validate a conversion code with the input depth, dimensions and channel
count and obtain the output shape.

### Filtering

| Operator | Supported depths | Capabilities |
| --- | --- | --- |
| `GaussianBlur` | 8U, 16U, 32F, 64F | Prepared Gaussian smoothing |
| `filter2D` | 8U, 16U, 16S, 32F, 64F | Prepared correlation with optional output depth |

See [Spatial Filters](spatial-filters.md) for supported depth combinations.

### Image Processing

| Operator | Supported depths | Capabilities |
| --- | --- | --- |
| `threshold` | 8U, 16U, 16S, 32F, 64F | Fixed modes, plus Otsu and Triangle via `thresholdAuto` or `thresholdAutoHost` |
| `copyMakeBorder` | All `Depth` values | Border padding for isolated images and ROIs with a supplied parent |

### Structural Analysis

| Operator | Supported depths | Capabilities |
| --- | --- | --- |
| `findContours` | 8U | Binary C1 input, external or tree retrieval, simple chain approximation |

### DNN Preprocessing

| Operator | Supported depths | Capabilities |
| --- | --- | --- |
| `blobFromImagesWithParams` | 8U, 16U, 16S, 32F, 64F | NHWC batch to FP32 NCHW with resize, optional letterboxing, channel swap and normalization |

## Hardware Support

| Backend | Validated devices | Toolchain |
| --- | --- | --- |
| NVIDIA (`nvidia`) | H100 80GB HBM3, H20 | CUDA / FlagTree |
| AMD (`amd`) | W7900D | ROCm / FlagTree |
| Hygon (`hygon`) | BW1000, BW1101 | DTK / FlagTree |

The device list reflects validation of the original six Core operators. The
[Testing Guide](testing.md#device-tests) lists the validated toolchain versions.
Backend previews include `iluvatar` (CoreX), `mthreads` (MUSA) and `thead` (PPU).
The `ascend` backend (CANN) is planned.

## Validation and Performance

| Operator group | Device validation coverage |
| --- | --- |
| Original Core (`add`, `subtract`, `multiply`, `bitwise_and`, `bitwise_not`, `flip`) | Device tests and installation checks on the devices above |
| `bitwise_or` | C++ and Python device tests on BW1000, BW1101, W7900D and H100 |
| Extended (`inRange`, `findContours`, `blobFromImagesWithParams`) | C++ and Python device tests on BW1000, BW1101, W7900D and H100 |
| Prepared Imgproc and border operations | Representative relocated-install cases on BW1000, BW1101, W7900D and H100 |

The operator tables describe API support. For per-device test coverage, see the
case results in CI artifacts, Optest and pull request reports. To check whether
a case meets a performance target, use its speedup against an eligible baseline
under the [benchmarking protocol](benchmark.md).
