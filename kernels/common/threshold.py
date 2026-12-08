# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed binary/trunc threshold kernels and packed uint8 specialization."""

from kernels.common._launch_policy import (
    DEPTHS,
    constexpr_params,
    default_configuration,
    python_configuration,
)

import triton
import triton.language as tl
import math
import torch
from kernels.common._kernel_launch_cache import lookup, remember


@triton.jit
def _threshold127_packed(src, dst, N, TRUNC: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    words = tl.load(src.to(tl.pointer_type(tl.uint32)) + i, valid, 0)
    high = (words >> 7) & 0x01010101
    if TRUNC:
        result = (words & 0x7F7F7F7F) | (high * 0x7F)
    else:
        result = high * 0xFF
    tl.store(dst.to(tl.pointer_type(tl.uint32)) + i, result, valid)


@triton.jit
def _threshold_kernel(
    src, dst, N, THRESH, MAXVAL, TRUNC: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    v = tl.load(src + i, valid, 0)
    if TRUNC:
        result = tl.minimum(v, THRESH)
    else:
        result = tl.where(v > THRESH, MAXVAL, 0)
    tl.store(dst + i, result, valid)


@triton.jit
def _threshold_float64(
    src,
    dst,
    N,
    THRESH: tl.float64,
    MAXVAL: tl.float64,
    TRUNC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _threshold_kernel(src, dst, N, THRESH, MAXVAL, TRUNC, BLOCK)


def threshold(src, dst, case, *, block=None, num_warps=None):
    if src.numel() > 2**31 - 1:
        raise ValueError("threshold requires 32-bit image offsets")
    trunc = case["params"]["mode"] == "trunc"
    key = ("threshold", trunc, block, num_warps)
    inputs = (src, dst)
    cached = lookup(case, key, inputs)
    if cached is not None:
        cached()
        return dst
    auto_block = block is None
    config = python_configuration(case, src)
    block = config.get("block", 1024) if block is None else block
    num_warps = config.get("num_warps", 4) if num_warps is None else num_warps
    params = case["params"]
    count = dst.numel()
    if (
        src.dtype == torch.uint8
        and dst.dtype == torch.uint8
        and params["thresh"] == 127
        and (trunc or params["maxval"] == 255)
        and count % 4 == 0
        and src.data_ptr() % 4 == 0
        and dst.data_ptr() % 4 == 0
    ):
        if auto_block and config.get("variant") != "packed":
            block = 64 if count <= 65536 else (256 if count <= 1048576 else 1024)
            num_warps = 2 if block == 64 else 4
        args = (src, dst, count // 4, trunc, block)
        grid = (triton.cdiv(count // 4, block),)
        compiled = _threshold127_packed[grid](*args, num_warps=num_warps)
    else:
        thresh, maximum = params["thresh"], params["maxval"]
        if not src.is_floating_point():
            limits = torch.iinfo(src.dtype)
            thresh = math.floor(thresh)
            maximum = max(limits.min, min(limits.max, round(maximum)))
            if trunc:
                thresh = max(limits.min, min(limits.max, thresh))
        args = (src, dst, count, thresh, maximum, trunc, block)
        grid = (triton.cdiv(count, block),)
        kernel = _threshold_float64 if src.dtype == torch.float64 else _threshold_kernel
        compiled = kernel[grid](*args, num_warps=num_warps)
    remember(case, key, inputs, [(compiled, grid, args)])
    return dst


@triton.jit
def threshold_kernel(
    src_ptr,
    dst_ptr,
    N,
    thresh,
    maxval,
    TRUNC: tl.constexpr,
    PACKED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if PACKED:
        _threshold127_packed(src_ptr, dst_ptr, N, TRUNC, BLOCK)
    else:
        if src_ptr.dtype.element_ty == tl.float32:
            thresh, maxval = thresh.to(tl.float32), maxval.to(tl.float32)
        elif src_ptr.dtype.element_ty != tl.float64:
            minimum: tl.constexpr = (
                -32768 if src_ptr.dtype.element_ty == tl.int16 else 0
            )
            maximum: tl.constexpr = (
                255
                if src_ptr.dtype.element_ty == tl.uint8
                else (32767 if src_ptr.dtype.element_ty == tl.int16 else 65535)
            )
            thresh = tl.minimum(tl.maximum(thresh, minimum - 1), maximum + 1).to(
                tl.int32
            )
            maxval = maxval.to(tl.int32)
        _threshold_kernel(src_ptr, dst_ptr, N, thresh, maxval, TRUNC, BLOCK)


def launch_plan(request, facts):
    p = constexpr_params(request)
    dtype = DEPTHS[request["images"][0]["depth"]]
    config = default_configuration(request["plan"], dtype, request["target"])
    warps = min(config.get("num_warps", 4), facts["max_warps"])
    block = 256 if p["PACKED"] else config.get("block", 1024)
    return {"BLOCK": block}, warps, [{"product": ["N"], "block": block}, 1, 1]
