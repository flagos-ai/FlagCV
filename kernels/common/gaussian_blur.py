# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reflect101 Gaussian filtering with fixed-point weights for unsigned images."""

from kernels.common._launch_policy import (
    DEPTHS,
    constexpr_params,
    image_configuration,
    python_configuration,
)

from functools import lru_cache
import math

import torch
import triton
import triton.language as tl
from kernels.common._image_sampling import round_even
from kernels.common._kernel_launch_cache import lookup, remember


@lru_cache(maxsize=16)
def _weights(size, sigma):
    values = tuple(
        math.exp(-((i - size // 2) ** 2) / (2 * sigma * sigma)) for i in range(size)
    )
    total = sum(values)
    return tuple(value / total for value in values)


@lru_cache(maxsize=16)
def _fixed_weights(size, sigma, scale):
    weights = _weights(size, sigma)
    half = []
    error = 0.0
    for weight in weights[: size // 2]:
        adjusted = weight * scale + error
        quantized = round(adjusted)
        half.append(quantized)
        error = adjusted - quantized
    return tuple(v / scale for v in half + [scale - 2 * sum(half)] + half[::-1])


@triton.jit
def _reflect(x, SIZE: tl.constexpr):
    xx = tl.abs(x) % max(1, 2 * SIZE - 2)
    return tl.minimum(xx, 2 * SIZE - 2 - xx)


@triton.jit
def _pass(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WEIGHTS: tl.constexpr,
    KS: tl.constexpr,
    HORIZONTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < H * W * C
    c = i % C
    x = (i // C) % W
    y = i // (W * C)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in tl.static_range(KS):
        if HORIZONTAL:
            xx = _reflect(x + k - KS // 2, W)
            yy = y
        else:
            xx = x
            yy = _reflect(y + k - KS // 2, H)
        value = tl.load(src + (yy * W + xx) * C + c, valid, 0).to(tl.float32)
        acc += value * WEIGHTS[k]
    if dst.dtype.element_ty == tl.uint8:
        acc = tl.minimum(tl.maximum(tl.floor(acc + 0.5), 0), 255)
    tl.store(dst + i, acc, valid)


@triton.jit
def _fused(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WEIGHTS: tl.constexpr,
    KS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < H * W * C
    c = i % C
    x = (i // C) % W
    y = i // (W * C)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for ky in tl.static_range(KS):
        yy = _reflect(y + ky - KS // 2, H)
        row = tl.full((BLOCK,), 0, tl.float32)
        for kx in tl.static_range(KS):
            xx = _reflect(x + kx - KS // 2, W)
            value = tl.load(src + (yy * W + xx) * C + c, valid, 0).to(tl.float32)
            row += value * WEIGHTS[kx]
        acc += row * WEIGHTS[ky]
    if dst.dtype.element_ty == tl.uint8:
        acc = tl.minimum(tl.maximum(tl.floor(acc + 0.5), 0), 255)
    tl.store(dst + i, acc, valid)


@triton.jit
def _tiled_pass(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WEIGHTS: tl.constexpr,
    KS: tl.constexpr,
    HORIZONTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.program_id(1)
    valid = col < W * C
    interior = (tl.program_id(0) * BLOCK >= (KS // 2) * C) & (
        (tl.program_id(0) + 1) * BLOCK <= (W - KS // 2) * C
    )
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in tl.static_range(KS):
        if HORIZONTAL:
            if interior:
                offset = y * W * C + col + (k - KS // 2) * C
            else:
                xx = _reflect(col // C + k - KS // 2, W)
                offset = (y * W + xx) * C + col % C
        else:
            yy = _reflect(y + k - KS // 2, H)
            offset = yy * W * C + col
        value = tl.load(src + offset, valid, 0).to(tl.float32)
        acc += value * WEIGHTS[k]
    if dst.dtype.element_ty == tl.uint8:
        acc = tl.minimum(tl.maximum(tl.floor(acc + 0.5), 0), 255)
    tl.store(dst + y * W * C + col, acc, valid)


@triton.jit
def _tiled_fused(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WEIGHTS: tl.constexpr,
    KS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.program_id(1)
    valid = col < W * C
    interior = (tl.program_id(0) * BLOCK >= (KS // 2) * C) & (
        (tl.program_id(0) + 1) * BLOCK <= (W - KS // 2) * C
    )
    acc = tl.full((BLOCK,), 0, tl.float32)
    for ky in tl.static_range(KS):
        yy = _reflect(y + ky - KS // 2, H)
        row = tl.full((BLOCK,), 0, tl.float32)
        for kx in tl.static_range(KS):
            if interior:
                offset = yy * W * C + col + (kx - KS // 2) * C
            else:
                xx = _reflect(col // C + kx - KS // 2, W)
                offset = (yy * W + xx) * C + col % C
            value = tl.load(src + offset, valid, 0).to(tl.float32)
            row += value * WEIGHTS[kx]
        acc += row * WEIGHTS[ky]
    if dst.dtype.element_ty == tl.uint8:
        acc = tl.minimum(tl.maximum(tl.floor(acc + 0.5), 0), 255)
    tl.store(dst + y * W * C + col, acc, valid)


@triton.jit
def _row_fused(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WEIGHTS,
    KS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    ACC: tl.constexpr = (
        tl.float64
        if src.dtype.element_ty == tl.uint16
        or (src.dtype.element_ty == tl.int16 and KS > 3)
        or src.dtype.element_ty == tl.float64
        else tl.float32
    )
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base_y = tl.program_id(1) * ROWS
    valid = col < W * C
    interior = (tl.program_id(0) * BLOCK >= (KS // 2) * C) & (
        (tl.program_id(0) + 1) * BLOCK <= (W - KS // 2) * C
    )
    accumulators = ()
    for out in tl.static_range(ROWS):
        accumulators += (tl.full((BLOCK,), 0, ACC),)
    for row in tl.static_range(ROWS + KS - 1):
        yy = _reflect(base_y + row - KS // 2, H)
        horizontal = tl.full((BLOCK,), 0, ACC)
        for k in tl.static_range(KS):
            if interior:
                xx = col + (k - KS // 2) * C
            else:
                xx = _reflect(col // C + k - KS // 2, W) * C + col % C
            values = tl.load(src + yy * (W * C) + xx, valid, 0).to(ACC)
            horizontal += values * WEIGHTS[k]
        updated = ()
        for out in tl.static_range(ROWS):
            value = accumulators[out]
            if row >= out and row < out + KS:
                value += horizontal * WEIGHTS[row - out]
            updated += (value,)
        accumulators = updated
    for out in tl.static_range(ROWS):
        value = accumulators[out]
        if dst.dtype.element_ty == tl.uint8:
            value = tl.minimum(tl.maximum(tl.floor(value + 0.5), 0), 255)
        elif dst.dtype.element_ty == tl.uint16:
            value = tl.floor(value + 0.5)
        elif dst.dtype.element_ty == tl.int16:
            value = round_even(value)
        tl.store(
            dst + (base_y + out) * (W * C) + col, value, valid & (base_y + out < H)
        )


@triton.jit
def _signed16_gaussian(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WEIGHTS,
    KS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.program_id(1)
    valid = col < W * C
    horizontal = ()
    for j in tl.static_range(KS):
        yy = _reflect(y + j - KS // 2, H)
        total = tl.full((BLOCK,), 0, tl.float32)
        for k in tl.static_range(KS):
            xx = _reflect(col // C + k - KS // 2, W) * C + col % C
            value = tl.load(src + yy * W * C + xx, valid, 0).to(tl.float32)
            total = tl.fma(value, WEIGHTS[k], total)
        horizontal += (total,)
    value = horizontal[KS // 2] * WEIGHTS[KS // 2]
    for k in tl.static_range(1, KS // 2 + 1):
        pair = horizontal[KS // 2 - k] + horizontal[KS // 2 + k]
        value = tl.fma(pair, WEIGHTS[KS // 2 + k], value)
    tl.store(dst + y * W * C + col, round_even(value), valid)


def gaussian_blur(
    src,
    dst,
    case,
    workspace=None,
    *,
    block=None,
    num_warps=None,
    variant=None,
    tile_y=None,
):
    key = ("gaussian", block, num_warps, variant, tile_y)
    inputs = (src, dst, workspace)
    cached = lookup(case, key, inputs)
    if cached is not None:
        cached()
        return dst
    config = python_configuration(case, src)
    block = config.get("block", 256) if block is None else block
    num_warps = config.get("num_warps", 4) if num_warps is None else num_warps
    variant = config.get("variant") if variant is None else variant
    tile_y = config.get("tile_y", 8) if tile_y is None else tile_y
    height, width = case["shape"]
    channels = case["channels"]
    params = case["params"]
    size = params["ksize"]
    weights = _weights(size, params["sigma"])
    if src.dtype in (torch.uint8, torch.uint16):
        weights = _fixed_weights(
            size, params["sigma"], 256 if src.dtype == torch.uint8 else 65536
        )
        variant = "row_fused"  # Preserve exact intermediate values in registers.
    if src.dtype == torch.int16:
        grid = (triton.cdiv(width * channels, block), height)
        args = (src, dst, height, width, channels, weights, size, block)
        compiled = _signed16_gaussian[grid](*args, num_warps=num_warps)
        remember(case, key, inputs, [(compiled, grid, args)])
        return dst
    if src.dtype == torch.float64:
        variant = "row_fused"
    grid = (triton.cdiv(src.numel(), block),)
    if variant == "row_fused":
        grid = (triton.cdiv(width * channels, block), triton.cdiv(height, tile_y))
        args = (src, dst, height, width, channels, weights, size, block, tile_y)
        compiled = _row_fused[grid](*args, num_warps=num_warps)
        remember(case, key, inputs, [(compiled, grid, args)])
        return dst
    if variant is not None and variant.startswith("tiled"):
        grid = (triton.cdiv(width * channels, block), height)
    if variant in ("fused", "tiled_fused") or (variant is None and size == 3):
        kernel = _tiled_fused if variant == "tiled_fused" else _fused
        args = (src, dst, height, width, channels, weights, size, block)
        compiled = kernel[grid](*args[:-1], BLOCK=block, num_warps=num_warps)
        launches = [(compiled, grid, args)]
    else:
        if workspace is None or workspace.dtype != torch.float32:
            dtype = torch.float16 if src.dtype == torch.uint8 else torch.float32
            workspace = torch.empty(src.shape, dtype=dtype, device=src.device)
        kernel = _tiled_pass if variant == "tiled_separable" else _pass
        args1 = (src, workspace, height, width, channels, weights, size, True, block)
        args2 = (workspace, dst, height, width, channels, weights, size, False, block)
        first = kernel[grid](*args1[:-1], BLOCK=block, num_warps=num_warps)
        second = kernel[grid](*args2[:-1], BLOCK=block, num_warps=num_warps)
        launches = [(first, grid, args1), (second, grid, args2)]
    remember(case, key, inputs, launches)
    return dst


@triton.jit
def gaussian_blur_kernel(
    src_ptr,
    dst_ptr,
    w0,
    w1,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    if src_ptr.dtype.element_ty == tl.int16:
        weights = (w0.to(tl.float32), w1.to(tl.float32), w0.to(tl.float32))
        _signed16_gaussian(src_ptr, dst_ptr, H, W, C, weights, 3, BLOCK)
    else:
        if (
            src_ptr.dtype.element_ty != tl.uint16
            and src_ptr.dtype.element_ty != tl.float64
        ):
            w0, w1 = w0.to(tl.float32), w1.to(tl.float32)
        _row_fused(src_ptr, dst_ptr, H, W, C, (w0, w1, w0), 3, BLOCK, ROWS)


def launch_plan(request, facts):
    p = constexpr_params(request)
    dtype = DEPTHS[request["images"][0]["depth"]]
    config = image_configuration(request, p, p["H"], p["W"], ksize=3)
    block = config.get("block", 256)
    warps = min(config.get("num_warps", 4), facts["max_warps"])
    rows = 1 if dtype == "int16" else config.get("tile_y", 8)
    return (
        {"BLOCK": block, "ROWS": rows},
        warps,
        [
            {"product": ["W", "C"], "block": block},
            {"product": ["H"], "block": rows},
            1,
        ],
    )
