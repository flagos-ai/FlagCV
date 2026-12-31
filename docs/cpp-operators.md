# C++ operator interfaces

Include `<flagcv/flagcv.hpp>` for the declarations in [core.hpp](../include/flagcv/core.hpp)
and [imgproc.hpp](../include/flagcv/imgproc.hpp).

## Operands and streams

`GpuMat` is a non-owning view of caller-allocated device memory. Inputs and
destination must satisfy the operator's extent, depth and channel requirements.
Each operand may have an independent byte pitch and a base offset aligned to
its element size. Lowering validates layout and operand compatibility before compilation
or launch.

Core operators allow exact in-place operations and disjoint views. Partial
pixel overlap is invalid. `add`, `subtract` and the bitwise operators accept
an 8U single-channel mask. Initialize the destination before a masked call
because pixels under a zero mask retain their previous values.

`multiply(src1, src2, dst, scale = 1.0, dtype = -1, stream = nullptr)` follows
OpenCV CUDA argument order. A zero after `dst` sets the scale to zero. For
unit scale with a stream, pass `1.0, -1, stream`. Only 32F accepts a finite
non-unit scale within the 32F range. An explicit depth code must match the inputs.

Keep the Handle, buffers and stream alive until queued work completes.
Synchronize before reading results or releasing storage. Use distinct Handles
for concurrent calls on different host threads.

## Explicit and convenience calls

Both examples use CUDA buffers and a stream in device 0's primary context.

```cpp
flagcv::Handle handle("nvidia", 0);
flagcv::flip(handle, src, dst, 1, stream);
cudaStreamSynchronize(stream);
```

```cpp
flagcv::setDevice("nvidia", 0);
flagcv::flip(src, dst, 1, stream);
cudaStreamSynchronize(stream);
```

Call `setDevice` before using convenience overloads. It selects a thread-local
Handle without changing the SDK device or explicit Handles. A failed call
preserves the previous selection. Complete queued work before thread exit.

## Prepared Imgproc and border operations

Preallocate outputs. Upload prepared tables before use and keep them immutable.
Keep maps, tables and writable scratch alive through stream completion.

- `resize` and `resizeBatch` use `ResizePlan`. The plan determines the output
  size and accepts one, three or four channels. The batch overload takes
  independent byte pitches between images.
- `cvtColorOutput` gives the size and channel count for allocation.
  `cvtColorTableKind` and `cvtColorTableData` identify the required table
  payload. Use empty workspace for a table-free route. The [table instructions](../tables/cvtcolor/README.md)
  describe generation and verification after installation.
- `warpAffine` and `warpPerspective` take row-major matrices and default to
  forward mapping. `remap` documents the supported map formats. Initialize
  the destination for transparent borders.
- `copyMakeBorder` treats the source as an isolated view unless the call
  supplies a matching `BorderParent`.
- `GaussianBlur` and `filter2D` treat each ROI as an isolated image and require
  disjoint input and output pixels. Upload `GaussianPlan::table()` or
  `Filter2DPlan::table()` to separate `DeviceWorkspace` storage aligned for
  `double`. Keep the plan alive until the upload completes. Two-pass Gaussian
  filtering also requires a separate scratch image with the input size and
  channel count and the plan's `scratch_depth()`. See [supported depths](operators.md#filtering).
- `threshold` returns a host-derived value in fixed modes. Otsu accepts 8U and
  16U C1 images, and Triangle accepts 8U C1. `thresholdAuto` leaves its selected
  value in device scratch. `thresholdAutoHost` waits for the supplied stream
  and copies the selected value to the host.

## Masks, contours and batched preprocessing

`inRange` writes an 8U mask. A pixel passes when all its channels fall within
their inclusive lower and upper bounds.

`findContours` accepts a tightly packed binary 8U C1 image up to 4096 pixels
wide and `2^24` pixels total. Use a distinct device allocation of at least
`contourWorkspaceSize(width, height)` bytes aligned to 8 bytes. For a source
of `width * height` pixels, reserve
`4 * width * height` point pairs and hierarchy quadruples, the same number plus
one of offsets, and four counts. After stream completion, read
`{contour_count, point_count, status, reserved}`. Status 0 marks valid prefixes.
Status 1 indicates failure to close a contour or exhausted capacity. Both
counts are zero and output data must be discarded in that case. The reserved
value is zero. The caller owns all buffers.

`blobFromImagesWithParams` views a dense NHWC batch as a C3 image whose height
is batch size times the input height. The caller allocates the FP32 NCHW output
as a dense C1 view with `batch * 3 * output_height` rows. Preprocessing applies
linear resize, optional letterboxing and channel swap, then normalization.
