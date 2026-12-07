# GaussianBlur and filter2D

Both operators accept caller-owned input, output and coefficient buffers.
Each `GpuMat` is an isolated view, equivalent to OpenCV `BORDER_ISOLATED`.
Source and destination may have different byte pitches and must have disjoint
pixels. Supported borders are CONSTANT (zero), REPLICATE, REFLECT and
REFLECT_101. Calls enqueue on the supplied native stream.

## Preparation and execution

- Construct a `GaussianPlan` or `Filter2DPlan` and upload the bytes returned
  by `table()` to a double-aligned device allocation. Keep the plan alive
  until the upload completes.
- Pass the allocation as a `DeviceWorkspace`. Keep the coefficients read-only
  and separate from the image buffers. Order the upload before every stream
  that reads the table. Keep all device allocations and the stream alive
  until the last call completes.
- The two-pass `GaussianBlur` overload takes a separate writable `GpuMat`
  with the input size and channel count and the depth from `scratch_depth()`.
  Both kernels run in sequence on the same stream.

`GaussianBlur` supports 8U, 16U, 32F and 64F with one to four interleaved
channels. Use positive odd kernel sizes or a nonpositive axis size with
positive sigma to infer that axis size. Nonpositive `sigma_y` inherits
`sigma_x`. With a non-CONSTANT border, a one-pixel axis can be folded. Axis
sizes up to 65535 are supported.

For 8U and 16U, each axis quantizes the coefficients to 8 or 16 fractional
bits with error diffusion and a center residual to preserve normalization.
Equal-sized axes share coefficients when the effective sigmas differ by less
than binary64 epsilon. The 16U path accumulates horizontally in U32 and
vertically in U64. Integer rounding occurs at the end, with ties rounded up.

`filter2D` performs correlation with row-major coefficients. Each axis
defaults to a centered anchor. The output defaults to the input depth.

| Input | Supported output depths |
| --- | --- |
| 8U | 8U, 16U, 16S, 32F, 64F |
| 16U | 16U, 32F, 64F |
| 16S | 16S, 32F, 64F |
| 32F | 32F |
| 64F | 64F |

The common direct path uses FP64 for 64F output and FP32 otherwise. It starts
with delta and accumulates nonzero taps in row order with fused multiply-add
disabled. Integer output rounds to nearest even and saturates. Finite positive
16U overflow saturates to 65535 before signed conversion. The fixed SSE3
reference returns INT_MIN for an invalid signed conversion. An all-zero kernel
retains the top-left zero tap to match propagation of nonfinite input there.

Large integer kernels may use FP64, compensated arithmetic or exact
accumulation depending on the output depth, coefficients, delta, layout and
device. OpenCV CPU uses a DFT for some large kernels, where ties can depend on
build and block size. See the [numerical rules](testing.md#numerical-accuracy)
and [directed half-weight fixtures](testing.md#prepared-imgproc-references).

## Validation scope

The independent dyadic correlation tests cover 9×9 and 13×13 kernels, every
listed depth pair, C1–C4 and packed and pitched views. Separate OpenCV CPU
comparisons exercise general floating coefficients with 9×9 and 13×13 kernels.
Directed fixtures cover saturation, cancellation, nonfinite input and CPU
block conversion boundaries. The results apply to the tested configurations.
See [Performance Benchmarking](benchmark.md#prepared-imgproc) for the installed
representative set.
