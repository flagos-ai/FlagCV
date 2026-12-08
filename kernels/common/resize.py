# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Resize kernels: integer-axis linear sampling, nearest, area and row tiling."""

from kernels.common._launch_policy import (
    DEPTHS,
    constexpr_params,
    image_configuration,
    python_configuration,
)

import torch
import triton
import triton.language as tl
from kernels.common._image_sampling import round_even
from kernels.common._kernel_launch_cache import lookup, remember
from kernels.common._image_sampling import (
    read_pixel,
    saturate_uint8,
    validate_cuda_conversion,
)


@triton.jit
def _resize_linear(
    src,
    x,
    y,
    c,
    valid,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
):
    # cv::resize uses pixel centres and replicates the edge samples.
    if W == 2 * OW and H == 2 * OH:
        offset = (2 * y * W + 2 * x) * C + c
        ACC: tl.constexpr = (
            tl.float64 if src.dtype.element_ty == tl.float64 else tl.float32
        )
        a = tl.load(src + offset, valid, 0).to(ACC)
        b = tl.load(src + offset + C, valid, 0).to(ACC)
        d = tl.load(src + offset + W * C, valid, 0).to(ACC)
        e = tl.load(src + offset + (W + 1) * C, valid, 0).to(ACC)
        mean = (a + b + d + e) * 0.25
        if src.dtype.element_ty == tl.uint8:
            return tl.floor(mean + 0.5)
        if src.dtype.element_ty == tl.uint16 or src.dtype.element_ty == tl.int16:
            return round_even(mean).to(tl.float32)
        return mean
    fx = ((x.to(tl.float64) + 0.5) * (W / OW) - 0.5).to(tl.float32)
    fy = ((y.to(tl.float64) + 0.5) * (H / OH) - 0.5).to(tl.float32)
    fx = tl.minimum(tl.maximum(fx, 0), W - 1)
    x0 = tl.floor(fx).to(tl.int32)
    y0 = tl.floor(fy).to(tl.int32)
    dx, dy = fx - x0, fy - y0
    a = read_pixel(src, x0, y0, c, H, W, C, 1, (0, 0, 0, 0))
    b = read_pixel(src, x0 + 1, y0, c, H, W, C, 1, (0, 0, 0, 0))
    d = read_pixel(src, x0, y0 + 1, c, H, W, C, 1, (0, 0, 0, 0))
    e = read_pixel(src, x0 + 1, y0 + 1, c, H, W, C, 1, (0, 0, 0, 0))
    if src.dtype.element_ty == tl.uint16 or src.dtype.element_ty == tl.int16:
        # Preserve the subpixel phase before narrowing to the interpolation accumulator.
        dx = (
            tl.maximum(0, tl.minimum((2 * x + 1) * W - OW, (W - 1) * 2 * OW)) % (2 * OW)
        ).to(tl.float64) / (2 * OW)
        dy = (
            tl.maximum(0, tl.minimum((2 * y + 1) * H - OH, (H - 1) * 2 * OH)) % (2 * OH)
        ).to(tl.float64) / (2 * OH)
        dx, dy = dx.to(tl.float32), dy.to(tl.float32)
        upper = tl.fma(b - a, dx, a)
        lower = tl.fma(e - d, dx, d)
        return round_even(tl.fma(lower - upper, dy, upper)).to(tl.float32)
    if src.dtype.element_ty == tl.uint8:
        wx = round_even(dx * 2048).to(tl.int32)
        wy = round_even(dy * 2048).to(tl.int32)
        top = (a.to(tl.int32) * (2048 - wx) + b.to(tl.int32) * wx) >> 4
        bottom = (d.to(tl.int32) * (2048 - wx) + e.to(tl.int32) * wx) >> 4
        return ((((top * (2048 - wy)) >> 16) + ((bottom * wy) >> 16) + 2) >> 2).to(
            tl.float32
        )
    return (a + (b - a) * dx) * (1 - dy) + (d + (e - d) * dx) * dy


@triton.jit
def _resize_kernel(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    CUDA_CONVERT: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < OH * OW * C
    c = i % C
    x = (i // C) % OW
    y = i // (C * OW)
    if MODE == 0:
        value = _resize_linear(src, x, y, c, valid, H, W, C, OH, OW)
    elif MODE == 1:
        if W % OW == 0 and H % OH == 0:
            sx, sy = x * (W // OW), y * (H // OH)
        else:
            sx = (x * (W / OW)).to(tl.int32)
            sy = (y * (H / OH)).to(tl.int32)
        value = tl.load(src + (sy * W + sx) * C + c, valid, 0)
    elif MODE == 2:
        # The initial area profile is an exact 2x downsample.
        value = (
            read_pixel(src, x * 2, y * 2, c, H, W, C, 1, (0, 0, 0, 0))
            + read_pixel(src, x * 2 + 1, y * 2, c, H, W, C, 1, (0, 0, 0, 0))
            + read_pixel(src, x * 2, y * 2 + 1, c, H, W, C, 1, (0, 0, 0, 0))
            + read_pixel(src, x * 2 + 1, y * 2 + 1, c, H, W, C, 1, (0, 0, 0, 0))
        ) * 0.25
    if dst.dtype.element_ty == tl.uint8 and MODE == 2:
        value = saturate_uint8(value, CUDA_CONVERT)
    elif MODE != 1 and (
        dst.dtype.element_ty == tl.int16 or dst.dtype.element_ty == tl.uint16
    ):
        if W == 2 * OW and H == 2 * OH and (C == 1 or C == 3 or C == 4):
            value = tl.floor(value + 0.5)
        else:
            value = round_even(value)
    tl.store(dst + i, value, valid)


@triton.jit
def resize_half_kernel(
    src_ptr,
    dst_ptr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    C: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    VARIANT: tl.constexpr,
    ROWS: tl.constexpr,
    CG: tl.constexpr,
):
    if VARIANT == 1:
        _row_resize_kernel(
            src_ptr, dst_ptr, 2 * OH, 2 * OW, C, OH, OW, MODE, BLOCK, ROWS, False
        )
    elif VARIANT == 2:
        _resize_rgb_kernel(src_ptr, dst_ptr, 2 * OH, 2 * OW, OH, OW, MODE, BLOCK, False)
    elif VARIANT == 3:
        _half_rgb(src_ptr, dst_ptr, 2 * OH, 2 * OW, BLOCK)
    elif VARIANT == 4:
        _coalesced_half(src_ptr, dst_ptr, 2 * OH, 2 * OW, BLOCK, CG)
    else:
        _resize_kernel(src_ptr, dst_ptr, 2 * OH, 2 * OW, C, OH, OW, MODE, BLOCK, False)


@triton.jit
def _resize_rgb_kernel(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    CUDA_CONVERT: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < OH * OW
    x, y = i % OW, i // OW
    sx, sy = x * (W / OW), y * (H / OH)
    for c in tl.static_range(3):
        if MODE == 0:
            value = _resize_linear(src, x, y, c, valid, H, W, 3, OH, OW)
        elif MODE == 1:
            value = read_pixel(
                src, sx.to(tl.int32), sy.to(tl.int32), c, H, W, 3, 1, (0, 0, 0, 0)
            )
        elif MODE == 2:
            value = (
                read_pixel(src, x * 2, y * 2, c, H, W, 3, 1, (0, 0, 0, 0))
                + read_pixel(src, x * 2 + 1, y * 2, c, H, W, 3, 1, (0, 0, 0, 0))
                + read_pixel(src, x * 2, y * 2 + 1, c, H, W, 3, 1, (0, 0, 0, 0))
                + read_pixel(src, x * 2 + 1, y * 2 + 1, c, H, W, 3, 1, (0, 0, 0, 0))
            ) * 0.25
        if dst.dtype.element_ty == tl.uint8 and MODE == 2:
            value = saturate_uint8(value, CUDA_CONVERT)
        elif MODE != 1 and (
            dst.dtype.element_ty == tl.int16 or dst.dtype.element_ty == tl.uint16
        ):
            if W == 2 * OW and H == 2 * OH:
                value = tl.floor(value + 0.5)
            else:
                value = round_even(value)
        tl.store(dst + i * 3 + c, value, valid)


@triton.jit
def _row_resize_kernel(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    CUDA_CONVERT: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    sx = x * (W / OW)
    for row in tl.static_range(ROWS):
        y = tl.program_id(1) * ROWS + row
        sy = y * (H / OH)
        valid = (x < OW) & (y < OH)
        for c in tl.static_range(C):
            if MODE == 1:
                if W % OW == 0 and H % OH == 0:
                    value = read_pixel(
                        src, x * (W // OW), y * (H // OH), c, H, W, C, 1, (0, 0, 0, 0)
                    )
                else:
                    value = read_pixel(
                        src,
                        sx.to(tl.int32),
                        sy.to(tl.int32),
                        c,
                        H,
                        W,
                        C,
                        1,
                        (0, 0, 0, 0),
                    )
            elif MODE == 0:
                value = _resize_linear(src, x, y, c, valid, H, W, C, OH, OW)
            elif MODE == 2:
                value = (
                    read_pixel(src, x * 2, y * 2, c, H, W, C, 1, (0, 0, 0, 0))
                    + read_pixel(src, x * 2 + 1, y * 2, c, H, W, C, 1, (0, 0, 0, 0))
                    + read_pixel(src, x * 2, y * 2 + 1, c, H, W, C, 1, (0, 0, 0, 0))
                    + read_pixel(src, x * 2 + 1, y * 2 + 1, c, H, W, C, 1, (0, 0, 0, 0))
                ) * 0.25
            if dst.dtype.element_ty == tl.uint8 and MODE == 2:
                value = saturate_uint8(value, CUDA_CONVERT)
            elif MODE != 1 and (
                dst.dtype.element_ty == tl.int16 or dst.dtype.element_ty == tl.uint16
            ):
                if W == 2 * OW and H == 2 * OH and (C == 1 or C == 3 or C == 4):
                    value = tl.floor(value + 0.5)
                else:
                    value = round_even(value)
            tl.store(dst + (y * OW + x) * C + c, value, valid)


@triton.jit
def _load4(addr, offset, valid, B: tl.constexpr):
    block = tl.load(addr + offset + tl.arange(0, 4)[None, :], valid[:, None], 0).to(
        tl.float32
    )
    pairs = tl.reshape(block, (B, 2, 2))
    even, odd = tl.split(pairs)
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _half_rgb(src, dst, H: tl.constexpr, W: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    pairs = W // 4
    valid = i < H // 2 * pairs
    y, x = i // pairs, i % pairs
    addr = src + (2 * y * W * 3 + 12 * x)[:, None]
    summed = ()
    for j in tl.static_range(3):
        up = _load4(addr, 4 * j, valid, B)
        down = _load4(addr, 3 * W + 4 * j, valid, B)
        for c in tl.static_range(4):
            summed += (up[c] + down[c],)
    values = ()
    for k in tl.static_range(6):
        value = (summed[k // 3 * 6 + k % 3] + summed[k // 3 * 6 + k % 3 + 3]) * 0.25
        if src.dtype.element_ty == tl.uint8:
            value = tl.floor(value + 0.5)
        elif src.dtype.element_ty == tl.uint16 or src.dtype.element_ty == tl.int16:
            value = round_even(value)
        values += (value,)
    for k in tl.static_range(3):
        tl.store(
            dst + i[:, None] * 6 + 2 * k + tl.arange(0, 2)[None, :],
            tl.join(values[2 * k], values[2 * k + 1]),
            valid[:, None],
        )


@triton.jit
def _coalesced_half(
    src, dst, H: tl.constexpr, W: tl.constexpr, B: tl.constexpr, CG: tl.constexpr
):
    i = tl.arange(0, B * 8)
    pixel = tl.program_id(0) * B + i // 8
    y, x = pixel // (W // 2), pixel % (W // 2)
    c = i % 8
    pos = (2 * y * W + 2 * x) * 3 + c
    valid = (pixel < H // 2 * (W // 2)) & (c < 6)
    upper = tl.load(src + pos, valid, 0, cache_modifier=".cg" if CG else "").to(
        tl.float32
    )
    lower = tl.load(src + W * 3 + pos, valid, 0, cache_modifier=".cg" if CG else "").to(
        tl.float32
    )
    total = upper + lower
    next_col = tl.gather(total, (i // 8) * 8 + ((c + 3) % 8), 0)
    result = (total + next_col) * 0.25
    tl.store(dst + pixel * 3 + c, result, (pixel < H // 2 * (W // 2)) & (c < 3))


def resize(
    src,
    dst,
    case,
    *,
    block=None,
    num_warps=None,
    rgb=None,
    cuda_convert=None,
    row=None,
    tile_y=None,
):
    key = ("resize", block, num_warps, rgb, cuda_convert, row, tile_y)
    inputs = (src, dst)
    cached = lookup(case, key, inputs)
    if cached is not None:
        cached()
        return dst
    config = python_configuration(case, src)
    block = config.get("block", 256) if block is None else block
    num_warps = config.get("num_warps", 4) if num_warps is None else num_warps
    rgb = config.get("rgb", False) if rgb is None else rgb
    cuda_convert = (
        config.get("cuda_convert", False) if cuda_convert is None else cuda_convert
    )
    row = config.get("variant") == "row_resize" if row is None else row
    tile_y = config.get("tile_y", 1) if tile_y is None else tile_y
    validate_cuda_conversion(src, cuda_convert)
    h, w = case["shape"]
    mode = {"linear": 0, "nearest": 1, "area": 2}[case["params"]["interpolation"]]
    if mode == 2 and (h != dst.shape[0] * 2 or w != dst.shape[1] * 2):
        raise ValueError("Area resize currently requires exact 2x reduction")
    fuse = src.dtype not in (torch.uint16, torch.int16)
    half_rgb = (
        config.get("variant") == "half_rgb_pairs"
        and mode == 0
        and case["channels"] == 3
        and src.dtype == torch.float32
        and h == dst.shape[0] * 2
        and w == dst.shape[1] * 2
    )
    if half_rgb and config.get("coalesced"):
        args = (src, dst, h, w, block, config["cg"])
        grid = (triton.cdiv(dst.shape[0] * dst.shape[1], block),)
        compiled = _coalesced_half[grid](*args, num_warps=num_warps)
    elif half_rgb and w % 4 == 0:
        args = (src, dst, h, w, block)
        grid = (triton.cdiv(dst.shape[0] * (w // 4), block),)
        compiled = _half_rgb[grid](*args, num_warps=num_warps)
    elif row:
        grid = (triton.cdiv(dst.shape[1], block), triton.cdiv(dst.shape[0], tile_y))
        args = (
            src,
            dst,
            h,
            w,
            case["channels"],
            dst.shape[0],
            dst.shape[1],
            mode,
            block,
            tile_y,
            cuda_convert,
        )
        compiled = _row_resize_kernel[grid](
            *args, num_warps=num_warps, enable_fp_fusion=fuse
        )
    elif rgb:
        if case["channels"] != 3:
            raise ValueError("RGB resize requires three channels")
        grid = (triton.cdiv(dst.shape[0] * dst.shape[1], block),)
        args = (src, dst, h, w, dst.shape[0], dst.shape[1], mode, block, cuda_convert)
        compiled = _resize_rgb_kernel[grid](
            *args, num_warps=num_warps, enable_fp_fusion=fuse
        )
    else:
        grid = (triton.cdiv(dst.numel(), block),)
        args = (
            src,
            dst,
            h,
            w,
            case["channels"],
            dst.shape[0],
            dst.shape[1],
            mode,
            block,
            cuda_convert,
        )
        compiled = _resize_kernel[grid](
            *args, num_warps=num_warps, enable_fp_fusion=fuse
        )
    remember(case, key, inputs, [(compiled, grid, args)])
    return dst


def launch_plan(request, facts):
    p = constexpr_params(request)
    dtype = DEPTHS[request["images"][0]["depth"]]
    config = image_configuration(
        request, p, 2 * p["OH"], 2 * p["OW"],
        dsize=[p["OW"], p["OH"]], interpolation="nearest" if p["MODE"] else "linear",
    )
    block = config.get("block", 256)
    warps = min(config.get("num_warps", 4), facts["max_warps"])
    variant = 0
    if (
        config.get("variant") == "half_rgb_pairs"
        and dtype == "float32"
        and p["C"] == 3
        and p["MODE"] == 0
    ):
        variant = 4 if config.get("coalesced") else (3 if p["OW"] % 2 == 0 else 0)
    elif config.get("variant") == "row_resize":
        variant = 1
    elif config.get("rgb") and p["C"] == 3:
        variant = 2
    rows = config.get("tile_y", 1)
    tuning = dict(
        BLOCK=block, VARIANT=variant, ROWS=rows, CG=config.get("cg", False)
    )
    if variant == 1:
        grid = [
            {"product": ["OW"], "block": block},
            {"product": ["OH"], "block": rows},
            1,
        ]
    else:
        grid = [
            {
                "product": ["OW", "OH"] + (["C"] if variant == 0 else []),
                "block": block * (2 if variant == 3 else 1),
            },
            1,
            1,
        ]
    return tuning, warps, grid
