# Supported Operators and Hardware

## Operators

The C++ API accepts caller-allocated outputs with matching extents and depth.
Images support one to four interleaved channels and independent byte pitches.
Exact source and destination aliasing and disjoint ROIs in the same allocation
are supported. Partial pixel overlap is rejected. Masks are single-channel 8U
images of the same size; zero mask values preserve the existing destination.
See the [C++ API guide](cpp-operators.md) for operand and stream requirements.

| Operator | Supported depths | Features |
| --- | --- | --- |
| `add` | 8U, 16U, 16F, 32F | Saturating 8U/16U arithmetic, optional mask, in-place |
| `subtract` | 8U, 16U, 16F, 32F | Saturating 8U/16U arithmetic, optional mask, in-place |
| `multiply` | 8U, 16U, 16F, 32F | Saturating 8U/16U arithmetic, unit scale by default, finite non-unit scale for 32F, in-place |
| `bitwise_and` | All `Depth` values | Bitwise operations on stored values, optional mask, in-place |
| `bitwise_not` | All `Depth` values | Bitwise operations on stored values, optional mask, in-place |
| `flip` | All `Depth` values | Bit-for-bit movement, in-place. Positive reverses columns, zero reverses rows, negative reverses both. |
| `resize` | 8U, 32F | C1/C3/C4, prepared nearest, linear, cubic and area; a separate 8U batch entry |
| `warpAffine` | 8U, 16U, 32F | C1/C3/C4, forward or inverse 2×3 transform |
| `cvtColor` | 8U, 16U, 32F | Code-specific layout and depth, including channel operations and table-backed conversions |
| `warpPerspective` | 8U, 16U, 32F | C1/C3/C4, forward or inverse 3×3 transform |
| `remap` | 8U, 16U, 32F | C1/C3/C4, interleaved and separate float maps, fixed-point maps and relative coordinates |
| `copyMakeBorder` | All `Depth` values | C1–C4, isolated source by default; optional parent and ROI origin |
| `GaussianBlur` | 8U, 16U, 32F, 64F | C1–C4, prepared coefficients and optional caller-managed intermediate image |
| `filter2D` | 8U, 16U, 16S, 32F, 64F | C1–C4, prepared correlation with depth-dependent output support |
| `threshold` | 8U, 16U, 16S, 32F, 64F | Fixed modes; Otsu for 8U/16U C1 and Triangle for 8U C1 |
| `inRange` | 8U, 8S, 16U, 16S, 32S, 32F, 64F | C1–C4 with independent row pitches and inclusive per-channel bounds, with a C1 8U mask |
| `findContours` | 8U | Tightly packed binary C1, external or tree retrieval, simple chain approximation, width up to 4096 |
| `blobFromImagesWithParams` | 8U, 16U, 16S, 32F, 64F | Tightly packed NHWC C3 batch to FP32 NCHW, with optional letterbox, channel swap and normalization |

The in-place and extent rules above the table apply to the six Core operators.
See [Prepared Imgproc and border operations](cpp-operators.md#prepared-imgproc-and-border-operations)
for the other operators' workspace, overlap and lifetime rules.

See [Numerical Accuracy](testing.md#numerical-accuracy) for reference rules and
[Benchmarking](benchmark.md) for performance workloads.

## Hardware Support

| Backend | Validated devices | SDK | FlagTree | Status |
| --- | --- | --- | --- | --- |
| `nvidia` | H100 80GB HBM3, H20 (SM90) | CUDA Toolkit 12.8.93 | `flagtree-nvidia==0.7.1.dev20261125`, bundled Triton 3.6.0 | Validated |
| `amd` | W7900D (`gfx1100`, wave32) | ROCm 7.2.4 | `0.7.0+amd3.6` | Validated |
| `hygon` | BW1000 (`gfx936`, wave64) | DTK 26.04 | `0.7.0+hcu3.6` | Validated |
| `hygon` | BW1101 (`gfx938`, wave64) | DTK 26.10 | `0.7.1a1+hcu3.6` | Validated |
| `iluvatar` | — | CoreX | — | Preview |
| `mthreads` | — | MUSA | — | Preview |
| `thead` | — | PPU | — | Preview |
| `ascend` | — | CANN | — | Planned |

Validated entries record Core device functionality and installation checks with
the listed toolchain. The extended acceptance described here was run on BW1000
and covers the three added Core operators and the representative Prepared
Imgproc installation cases. Record coverage by operator for each other target
when reporting newly validated configurations. Preview entries have backend
implementations awaiting device validation. See [Device Tests](testing.md#device-tests)
for setup and [Benchmarks](benchmark.md#native-baselines) for native comparator
support.
