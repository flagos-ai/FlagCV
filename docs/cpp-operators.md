# C++ operator interfaces

The C++ API is declared in [core.hpp](../include/flagcv/core.hpp) and
[imgproc.hpp](../include/flagcv/imgproc.hpp), and exported through
`<flagcv/flagcv.hpp>`. See the declarations for each operator's argument order,
layout requirements and numerical semantics.

## Operands and streams

`GpuMat` is a non-owning view of caller-allocated device memory. Inputs and
destination must satisfy the operator's extent, depth and channel requirements.
Each operand may have an independent byte pitch and a base offset aligned to
its element size. Lowering validates layout and operand compatibility before compilation
or launch.

The original six Core operators accept exact source/destination aliasing and
disjoint views.
Lowering rejects partial pixel overlap. Add, subtract, AND and NOT accept an
8U single-channel mask and preserve existing destination pixels wherever it
is zero; initialize the destination before a masked call. See the
[operator index](operators.md) for supported depths and capabilities.

Both C++ forms follow the OpenCV CUDA argument order.
`multiply(src1, src2, dst, scale = 1.0, dtype = -1, stream = nullptr)`.
`dtype=-1` uses the input depth. An explicit OpenCV depth code must match the
operands because FlagCV currently supports only same-depth multiplication.
Only 32F accepts a finite non-unit scale representable within the 32F range.

A zero after `dst` is a scale of zero. To pass a stream for unit-scale
multiplication, use `multiply(src1, src2, dst, 1.0, -1, stream)`.

Calls enqueue on the supplied native stream (default `nullptr`). The caller
owns the stream and buffers in a compatible device context and synchronizes
before reading results or releasing storage. The caller retains the Handle until the stream has
finished its enqueued FlagCV work. One Handle binds one backend and device.
Use distinct Handles for simultaneous calls on different host threads.

## Explicit and convenience calls

These examples assume `src` and `dst` are views of caller-managed CUDA buffers
on device 0 and `stream` is a caller-created `cudaStream_t` for the same device
and primary context. Choose either form:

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

`setDevice` selects the backend and device for subsequent convenience calls
on this thread. It does not set the SDK current device or affect explicit
Handles; a failed selection leaves the previous selection intact. A successful
selection is required before convenience calls. The thread retains a Handle
and its loaded modules for each selected pair until thread exit. Complete work
before that exit (or before destroying an explicit Handle), then release the
stream and buffers yourself.

## Prepared Imgproc and border operations

All nine operators support explicit Handles and convenience calls. Outputs
are preallocated. The image views, prepared device tables, maps and writable
scratch must stay valid through stream completion. Upload prepared tables
before the first use and keep them immutable while any kernel uses them.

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
- `GaussianBlur` and `filter2D` use prepared coefficient tables. The two-pass
  Gaussian overload takes a separate intermediate image. See
  [Spatial Filters](spatial-filters.md) for the supported depth combinations and
  coefficient and rounding semantics.
- `threshold` returns a host-derived value in fixed modes. Otsu accepts 8U and
  16U C1 images, and Triangle accepts 8U C1. `thresholdAuto` leaves its selected
  value in device scratch. `thresholdAutoHost` waits for the supplied stream
  and copies the selected value to the host.

See the declarations for per-operator overlap, layout and rejection rules.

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

## Call path

Convenience overloads forward to explicit overloads using the selected Handle.
See [Architecture](architecture.md#compile-and-launch-path) for lowering,
compilation, caching and dispatch, and [Operator Development](operator-development.md)
for how to add an operator.
