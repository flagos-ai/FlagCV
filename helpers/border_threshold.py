# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reference launch helpers for border padding and threshold validation."""

import cv2
import numpy as np
import triton

from kernels.common.copy_make_border import copy_make_border
from kernels.common.threshold import (
    threshold_apply,
    threshold_clear,
    threshold_histogram,
    threshold_select,
)

BORDERS = (
    cv2.BORDER_CONSTANT,
    cv2.BORDER_REPLICATE,
    cv2.BORDER_REFLECT,
    cv2.BORDER_REFLECT_101,
    cv2.BORDER_WRAP,
)
THRESHOLDS = (np.uint8, np.uint16, np.int16, np.float32, np.float64)
BLOCK = 256


def words(value, dtype):
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        bounds = np.iinfo(dtype)
        value = min(max(value, bounds.min), bounds.max)
    if dtype == np.float16:
        value = np.float32(value)
    bits = int.from_bytes(np.asarray(value, dtype=dtype).tobytes(), "little")

    def signed(word):
        return int.from_bytes(
            (word & 0xFFFFFFFF).to_bytes(4, "little"), "little", signed=True
        )

    return signed(bits), signed(bits >> 32)


def border_call(src, dst, pad, mode, constant, dtype):
    height, width, channels = src.shape
    output_h, output_w, _ = dst.shape
    row_values = output_w * channels
    scalars = []
    for value in constant:
        if np.issubdtype(dtype, np.integer):
            value = round(value)
            if not -(2**31) <= value < 2**31:
                value = -(2**31)
        scalars.extend(words(value, dtype))

    def call():
        return [
            copy_make_border[(triton.cdiv(output_h * row_values, BLOCK),)](
                src,
                dst,
                width,
                height,
                output_h,
                row_values,
                src.stride(0),
                dst.stride(0),
                pad[0],
                pad[2],
                *scalars,
                CHANNELS=channels,
                MODE=mode,
                BITS=np.dtype(dtype).itemsize * 8,
                BLOCK=BLOCK,
                num_stages=1,
            )
        ]

    return call


def threshold_call(
    src, dst, cutoff, maxval, mode, dtype, work=None, auto=None, dry=False
):
    kind = THRESHOLDS.index(dtype)
    rows = src.shape[0]
    row_values = src.shape[1] * src.shape[2]
    grid = (triton.cdiv(rows * row_values, BLOCK),)
    if kind < 3:
        cutoff = int(np.floor(cutoff))
        maxval = round(maxval)
        if not -(2**31) <= maxval < 2**31:
            maxval = -(2**31)
        maxval = min(max(maxval, np.iinfo(dtype).min), np.iinfo(dtype).max)
        scalars = (cutoff, 0, maxval, 0)
    else:
        scalars = (*words(cutoff, dtype), *words(maxval, dtype))
    bins = 65536 if kind == 1 else 256

    def call():
        launches = []
        if auto is not None:
            launches.append(
                threshold_clear[(triton.cdiv(bins, BLOCK),)](
                    work, bins, BLOCK=BLOCK, num_stages=1
                )
            )
            launches.append(
                threshold_histogram[grid](
                    src,
                    work,
                    rows,
                    row_values,
                    src.stride(0),
                    BLOCK=BLOCK,
                    num_stages=1,
                )
            )
            launches.append(
                threshold_select[(1,)](
                    work,
                    rows * row_values,
                    BINS=bins,
                    TRIANGLE=auto == cv2.THRESH_TRIANGLE,
                    num_warps=1,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            )
        if not dry:
            launches.append(
                threshold_apply[grid](
                    src,
                    dst,
                    src if work is None else work,
                    rows,
                    row_values,
                    src.stride(0),
                    dst.stride(0),
                    *scalars,
                    MODE=mode,
                    KIND=kind,
                    AUTO=auto is not None,
                    DENSE=src.stride(0) == row_values and dst.stride(0) == row_values,
                    BLOCK=BLOCK,
                    num_stages=1,
                )
            )
        return launches

    return call, cutoff


def exact(a, b):
    return np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()
