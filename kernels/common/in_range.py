# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Inclusive interval mask with conjunction across image channels."""

from kernels.common._launch_policy import python_configuration

import triton
import triton.language as tl
from kernels.common._kernel_launch_cache import lookup, remember


@triton.jit
def _in_range_kernel(
    src,
    dst,
    N: tl.constexpr,
    C: tl.constexpr,
    LO: tl.constexpr,
    HI: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    inside = tl.full((BLOCK,), True, tl.int1)
    for c in tl.static_range(C):
        v = tl.load(src + i * C + c, valid, 0)
        inside = inside & (v >= LO[c]) & (v <= HI[c])
    tl.store(dst + i, tl.where(inside, 255, 0), valid)


@triton.jit
def _paired_rgb_range(
    src, dst, N: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr, BLOCK: tl.constexpr
):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pair < N // 2
    addr = src + pair[:, None] * 6 + tl.arange(0, 2)[None, :]
    a, b = tl.split(tl.load(addr, valid[:, None], 0))
    c, d = tl.split(tl.load(addr + 2, valid[:, None], 0))
    e, f = tl.split(tl.load(addr + 4, valid[:, None], 0))
    first = (
        (a >= LO[0])
        & (a <= HI[0])
        & (b >= LO[1])
        & (b <= HI[1])
        & (c >= LO[2])
        & (c <= HI[2])
    )
    second = (
        (d >= LO[0])
        & (d <= HI[0])
        & (e >= LO[1])
        & (e <= HI[1])
        & (f >= LO[2])
        & (f <= HI[2])
    )
    mask = tl.join(first, second)
    tl.store(
        dst + pair[:, None] * 2 + tl.arange(0, 2)[None, :],
        tl.where(mask, 255, 0),
        valid[:, None],
    )


def in_range(src, dst, case, *, block=None, num_warps=None, paired=None):
    if src.numel() > 2**31 - 1:
        raise ValueError("inRange requires 32-bit image offsets")
    key = ("in_range", block, num_warps, paired)
    inputs = (src, dst)
    cached = lookup(case, key, inputs)
    if cached is not None:
        cached()
        return dst
    config = python_configuration(case, src)
    block = config.get("block", 1024) if block is None else block
    num_warps = config.get("num_warps", 4) if num_warps is None else num_warps
    params = case["params"]
    lower, upper = tuple(params["lower"]), tuple(params["upper"])
    if not src.is_floating_point():
        lower, upper = tuple(map(round, lower)), tuple(map(round, upper))
    paired = config.get("paired", False) if paired is None else paired
    if paired and case["channels"] == 3 and dst.numel() % 2 == 0:
        args = (src, dst, dst.numel(), lower, upper, block)
        grid = (triton.cdiv(dst.numel() // 2, block),)
        compiled = _paired_rgb_range[grid](*args, num_warps=num_warps)
    else:
        args = (src, dst, dst.numel(), case["channels"], lower, upper, block)
        grid = (triton.cdiv(dst.numel(), block),)
        compiled = _in_range_kernel[grid](*args, num_warps=num_warps)
    remember(case, key, inputs, [(compiled, grid, args)])
    return dst


@triton.jit
def in_range_kernel(
    src_ptr,
    dst_ptr,
    N,
    lo0,
    lo1,
    lo2,
    lo3,
    hi0,
    hi1,
    hi2,
    hi3,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    low, high = (lo0, lo1, lo2, lo3), (hi0, hi1, hi2, hi3)
    mask = i < N
    inside = tl.full((BLOCK,), True, tl.int1)
    # Lowering rounds integer bounds and casts float32 bounds to float32.
    # Every 8/16-bit integer is exact in float32; retain float64 for int32
    # and float64 inputs so comparisons near their precision limits stay exact.
    compare_type = tl.float64
    if (
        src_ptr.dtype.element_ty.primitive_bitwidth <= 16
        or src_ptr.dtype.element_ty == tl.float32
    ):
        compare_type = tl.float32
    for c in tl.static_range(C):
        value = tl.load(src_ptr + i.to(tl.int64) * C + c, mask, 0).to(compare_type)
        inside &= (value >= low[c].to(compare_type)) & (
            value <= high[c].to(compare_type)
        )
    tl.store(dst_ptr + i, tl.where(inside, 255, 0), mask)


def launch_plan(request, facts):
    block = 128 if request["images"][0]["depth"] == "64F" else 256
    return (
        {"BLOCK": block},
        min(4, facts["max_warps"]),
        [{"product": ["N"], "block": block}, 1, 1],
    )
