# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused batched resize/letterbox, channel swap, normalization and NHWC-to-NCHW."""

from kernels.common._kernel_launch_cache import lookup, remember

import struct

import torch
import triton
import triton.language as tl

from kernels.common.resize import _resize_linear
from kernels.common._image_sampling import border_scalar, round_even


@triton.jit
def _kernel(
    src,
    dst,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    RH: tl.constexpr,
    RW: tl.constexpr,
    TOP: tl.constexpr,
    LEFT: tl.constexpr,
    SWAP: tl.constexpr,
    SCALE,
    MEAN,
    VALUE,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N * 3 * OH * OW
    x = i % OW - LEFT
    y = (i // OW) % OH - TOP
    c = (i // (OW * OH)) % 3
    n = tl.minimum(i // (3 * OW * OH), N - 1)
    channel = 2 - c if SWAP else c
    value = _resize_linear(
        src + n * H * W * 3,
        tl.minimum(tl.maximum(x, 0), RW - 1),
        tl.minimum(tl.maximum(y, 0), RH - 1),
        channel,
        valid,
        H,
        W,
        3,
        RH,
        RW,
    )
    if src.dtype.element_ty == tl.uint16 or src.dtype.element_ty == tl.int16:
        value = round_even(value)
    fill = tl.full((BLOCK,), 0, tl.float32) + VALUE[0]
    mean = tl.full((BLOCK,), 0, tl.float32) + MEAN[0]
    scale = tl.full((BLOCK,), 0, tl.float32) + SCALE[0]
    for k in tl.static_range(1, 3):
        fill = tl.where(channel == k, VALUE[k], fill)
        mean = tl.where(c == k, MEAN[k], mean)
        scale = tl.where(c == k, SCALE[k], scale)
    value = tl.where((x >= 0) & (x < RW) & (y >= 0) & (y < RH), value, fill)
    result = (value - mean) * scale
    tl.store(dst + i, result, valid)


def _f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def blob_from_images_with_params(src, dst, case):
    key = ("blob_from_images_with_params",)
    inputs = (src, dst)
    cached = lookup(case, key, inputs)
    if cached is not None:
        cached()
        return dst
    height, width = case["shape"]
    params = case["params"]
    ow, oh = params["dsize"]
    rw, rh = ow, oh
    if params["padding"] == "letterbox":
        factor = min(_f32(ow / width), _f32(oh / height))
        rw, rh = int(_f32(width * factor)), int(_f32(height * factor))
    top, left = (oh - rh) // 2, (ow - rw) // 2
    block = 256
    grid = (triton.cdiv(dst.numel(), block),)
    args = (
        src,
        dst,
        params["batch"],
        height,
        width,
        oh,
        ow,
        rh,
        rw,
        top,
        left,
        params["swap_rb"],
        tuple(params["scale"]),
        tuple(params["mean"]),
        tuple(border_scalar(value, src.dtype) for value in params["value"]),
        block,
    )
    compiled = _kernel[grid](
        *args, num_warps=4,
        enable_fp_fusion=src.dtype not in (torch.uint16, torch.int16),
    )
    remember(case, key, inputs, [(compiled, grid, args)])
    return dst


@triton.jit
def cpp_kernel(
    src_ptr,
    dst_ptr,
    s0,
    s1,
    s2,
    m0,
    m1,
    m2,
    v0,
    v1,
    v2,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    RH: tl.constexpr,
    RW: tl.constexpr,
    TOP: tl.constexpr,
    LEFT: tl.constexpr,
    SWAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _kernel(
        src_ptr,
        dst_ptr,
        N,
        H,
        W,
        OH,
        OW,
        RH,
        RW,
        TOP,
        LEFT,
        SWAP,
        (s0, s1, s2),
        (m0, m1, m2),
        (v0, v1, v2),
        BLOCK,
    )


def launch_plan(request, facts):
    params = {
        p["name"]: p["value"] for p in request["params"] if p["type"] == "constexpr"
    }
    count = params["N"] * 3 * params["OH"] * params["OW"]
    return {"BLOCK": 256}, min(4, facts["max_warps"]), [(count + 255) // 256, 1, 1]
