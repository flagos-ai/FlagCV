# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared image reads, interpolation, conversion and geometric resampling.

Operators provide their own coordinate mapping. Resize-specific and packed
remap kernels live with those operators rather than in this shared module.
"""

from kernels.common._launch_policy import (
    DEPTHS,
    constexpr_params,
    image_configuration,
    python_configuration,
)

import torch
import triton
import triton.language as tl
from triton.language.target_info import is_cuda
from kernels.common._kernel_launch_cache import lookup, remember


def border_scalar(value, dtype):
    """Convert a constant border component to the source image's integer depth."""
    if dtype.is_floating_point:
        return value
    limits = torch.iinfo(dtype)
    return max(limits.min, min(limits.max, round(value)))


@triton.jit
def round_even(value):
    if is_cuda():
        if value.dtype == tl.float64:
            return tl.inline_asm_elementwise(
                "cvt.rni.s32.f64 $0, $1;",
                "=r,d",
                [value],
                dtype=tl.int32,
                is_pure=True,
                pack=1,
            )
        return tl.inline_asm_elementwise(
            "cvt.rni.s32.f32 $0, $1;",
            "=r,f",
            [value.to(tl.float32)],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
    lower = tl.floor(value).to(tl.int32)
    fraction = value - lower
    return lower + ((fraction > 0.5) | ((fraction == 0.5) & ((lower & 1) != 0))).to(
        tl.int32
    )


@triton.jit
def saturate_uint8(value, CUDA_CONVERT: tl.constexpr):
    if CUDA_CONVERT:
        # Same saturate_cast primitive as OpenCV's CUDA implementation.
        return tl.inline_asm_elementwise(
            "cvt.rni.sat.u8.f32 $0, $1;",
            constraints="=r,f",
            args=[value],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
    return tl.minimum(tl.maximum(tl.floor(value + 0.5), 0), 255).to(tl.uint32)


@triton.jit
def read_pixel(
    src,
    x,
    y,
    c,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
):
    ACC: tl.constexpr = tl.float64 if src.dtype.element_ty == tl.float64 else tl.float32
    if BORDER == 0:
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        v = tl.load(src + (y * W + x) * C + c, inside, 0).to(ACC)
        fill = tl.full(x.shape, VALUE[0], ACC)
        for channel in tl.static_range(1, C):
            fill = tl.where(c == channel, VALUE[channel], fill)
        return tl.where(inside, v, fill)
    elif BORDER == 1:
        xx = tl.minimum(tl.maximum(x, 0), W - 1)
        yy = tl.minimum(tl.maximum(y, 0), H - 1)
        return tl.load(src + (yy * W + xx) * C + c).to(ACC)
    else:
        xx = tl.abs(x) % max(1, 2 * W - 2)
        yy = tl.abs(y) % max(1, 2 * H - 2)
        xx = tl.minimum(xx, 2 * W - 2 - xx)
        yy = tl.minimum(yy, 2 * H - 2 - yy)
        return tl.load(src + (yy * W + xx) * C + c).to(ACC)


@triton.jit
def bilinear_sample(
    src,
    x,
    y,
    c,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
):
    xx = tl.floor(x).to(tl.int32)
    yy = tl.floor(y).to(tl.int32)
    dx = x - xx
    dy = y - yy
    # Most image tiles only sample interior pixels. A tile-wide check avoids
    # four border calculations per element along this path.
    interior = (xx >= 0) & (xx + 1 < W) & (yy >= 0) & (yy + 1 < H)
    if tl.min(interior.to(tl.int32), 0):
        addr = src + (yy * W + xx) * C + c
        ACC: tl.constexpr = (
            tl.float64 if src.dtype.element_ty == tl.float64 else tl.float32
        )
        a = tl.load(addr).to(ACC)
        b = tl.load(addr + C).to(ACC)
        d = tl.load(addr + W * C).to(ACC)
        e = tl.load(addr + (W + 1) * C).to(ACC)
    else:
        a = read_pixel(src, xx, yy, c, H, W, C, BORDER, VALUE)
        b = read_pixel(src, xx + 1, yy, c, H, W, C, BORDER, VALUE)
        d = read_pixel(src, xx, yy + 1, c, H, W, C, BORDER, VALUE)
        e = read_pixel(src, xx + 1, yy + 1, c, H, W, C, BORDER, VALUE)
    if src.dtype.element_ty == tl.uint16 or src.dtype.element_ty == tl.int16:
        return (
            a * ((1 - dx) * (1 - dy))
            + b * (dx * (1 - dy))
            + d * ((1 - dx) * dy)
            + e * (dx * dy)
        )
    top = a + (b - a) * dx
    bottom = d + (e - d) * dx
    return top + (bottom - top) * dy


@triton.jit
def inside_warp_roi(sx, sy, H: tl.constexpr, W: tl.constexpr):
    return (sx >= 0) & (sx <= W - 1) & (sy >= 0) & (sy <= H - 1)


@triton.jit
def _linear_sample_impl(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M,
    COORDINATES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # OpenCV 5's 8U/16U/32F C1/C3/C4 path uses full float coordinates,
    # three explicit FMAs and round-to-nearest-even integer conversion.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < OH * OW * C
    c, x, y = i % C, (i // C) % OW, i // (C * OW)
    sx, sy = COORDINATES(x, y, y * OW + x, valid, mx, my, M)
    # A valid mapping may be singular beyond the output image. Invalid tail
    # lanes must not send nonfinite coordinates to reflected source reads.
    if OH * OW * C % BLOCK:
        sx, sy = tl.where(valid, sx, 0.0), tl.where(valid, sy, 0.0)
    ix, iy = tl.floor(sx).to(tl.int32), tl.floor(sy).to(tl.int32)
    dx, dy = sx - ix, sy - iy
    a = read_pixel(src, ix, iy, c, H, W, C, BORDER, VALUE)
    b = read_pixel(src, ix + 1, iy, c, H, W, C, BORDER, VALUE)
    d = read_pixel(src, ix, iy + 1, c, H, W, C, BORDER, VALUE)
    e = read_pixel(src, ix + 1, iy + 1, c, H, W, C, BORDER, VALUE)
    top, bottom = tl.fma(dx, b - a, a), tl.fma(dx, e - d, d)
    value = tl.fma(dy, bottom - top, top)
    if dst.dtype.element_ty == tl.uint8 or dst.dtype.element_ty == tl.uint16:
        value = round_even(value)
    tl.store(dst + i, value, valid)


@triton.jit
def _linear_sample(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M: tl.constexpr,
    COORDINATES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _linear_sample_impl(
        src, dst, mx, my, H, W, C, OH, OW, BORDER, VALUE, M, COORDINATES, BLOCK
    )


@triton.jit
def _resample_impl(
    src,
    dst,
    map_x,
    map_y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M,
    BLOCK: tl.constexpr,
    CUDA_CONVERT: tl.constexpr,
    COORDINATES: tl.constexpr,
    NPP_ROI: tl.constexpr,
    ROW: tl.constexpr = False,
    TILE_X: tl.constexpr = 0,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if TILE_X:
        pos = tl.arange(0, BLOCK)
        col = tl.program_id(0) * TILE_X + pos % TILE_X
        y = tl.program_id(1) * (BLOCK // TILE_X) + pos // TILE_X
        valid = (col < OW * C) & (y < OH)
        x, c = col // C, col % C
        i = y * (OW * C) + col
    elif ROW:
        y = tl.program_id(1)
        x, c = lane // C, lane % C
        valid = lane < OW * C
        i = y * (OW * C) + lane
    else:
        i = lane
        valid = i < OH * OW * C
        c = i % C
        x = (i // C) % OW
        y = i // (C * OW)
    sx, sy = COORDINATES(x, y, y * OW + x, valid, map_x, map_y, M)
    value = bilinear_sample(src, sx, sy, c, H, W, C, BORDER, VALUE)
    if NPP_ROI and BORDER == 0 and C == 3 and src.dtype.element_ty == tl.uint8:
        inside = inside_warp_roi(sx, sy, H, W)
        fill = tl.full((BLOCK,), VALUE[0], tl.float32)
        for channel in tl.static_range(1, C):
            fill = tl.where(c == channel, VALUE[channel], fill)
        value = tl.where(inside, value, fill)
    if dst.dtype.element_ty == tl.uint8:
        value = tl.floor(value + 0.5)
    elif dst.dtype.element_ty == tl.uint16 or dst.dtype.element_ty == tl.int16:
        value = round_even(value)
    tl.store(dst + i, value, valid)


@triton.jit
def _resample_kernel(
    src,
    dst,
    map_x,
    map_y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
    CUDA_CONVERT: tl.constexpr,
    COORDINATES: tl.constexpr,
    NPP_ROI: tl.constexpr,
    ROW: tl.constexpr = False,
    TILE_X: tl.constexpr = 0,
):
    _resample_impl(
        src,
        dst,
        map_x,
        map_y,
        H,
        W,
        C,
        OH,
        OW,
        BORDER,
        VALUE,
        M,
        BLOCK,
        CUDA_CONVERT,
        COORDINATES,
        NPP_ROI,
        ROW,
        TILE_X,
    )


@triton.jit
def _resample_rgb_kernel(
    src,
    dst,
    map_x,
    map_y,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
    CUDA_CONVERT: tl.constexpr,
    COORDINATES: tl.constexpr,
    NPP_ROI: tl.constexpr,
    ROW: tl.constexpr = False,
    TILE_X: tl.constexpr = 0,
):
    _resample_rgb_impl(
        src,
        dst,
        map_x,
        map_y,
        H,
        W,
        OH,
        OW,
        BORDER,
        VALUE,
        M,
        BLOCK,
        CUDA_CONVERT,
        COORDINATES,
        NPP_ROI,
        ROW,
        TILE_X,
    )


@triton.jit
def _resample_rgb_impl(
    src,
    dst,
    map_x,
    map_y,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M,
    BLOCK: tl.constexpr,
    CUDA_CONVERT: tl.constexpr,
    COORDINATES: tl.constexpr,
    NPP_ROI: tl.constexpr,
    ROW: tl.constexpr = False,
    TILE_X: tl.constexpr = 0,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if TILE_X:
        pos = tl.arange(0, BLOCK)
        x = tl.program_id(0) * TILE_X + pos % TILE_X
        y = tl.program_id(1) * (BLOCK // TILE_X) + pos // TILE_X
        valid = (x < OW) & (y < OH)
        i = y * OW + x
    elif ROW:
        x, y = lane, tl.program_id(1)
        valid = x < OW
        i = y * OW + x
    else:
        i = lane
        valid = i < OH * OW
        x, y = i % OW, i // OW
    sx, sy = COORDINATES(x, y, i, valid, map_x, map_y, M)
    for c in tl.static_range(3):
        value = bilinear_sample(src, sx, sy, c, H, W, 3, BORDER, VALUE)
        if NPP_ROI and BORDER == 0 and src.dtype.element_ty == tl.uint8:
            value = tl.where(inside_warp_roi(sx, sy, H, W), value, VALUE[c])
        if dst.dtype.element_ty == tl.uint8:
            value = tl.floor(value + 0.5)
        elif dst.dtype.element_ty == tl.uint16 or dst.dtype.element_ty == tl.int16:
            value = round_even(value)
        tl.store(dst + i * 3 + c, value, valid)


@triton.jit
def _load_six(src, pix, H: tl.constexpr, W: tl.constexpr):
    # Load two adjacent RGB pixels together using naturally aligned 32-bit words.
    # Only used in the interior for 8- and 16-bit input.
    BITS: tl.constexpr = src.dtype.element_ty.primitive_bitwidth
    WB: tl.constexpr = 64 if BITS == 32 else 32
    WT: tl.constexpr = tl.uint64 if WB == 64 else tl.uint32
    PACK: tl.constexpr = WB // BITS
    element = pix * 3
    first = element // PACK
    shift = (element % PACK) * BITS
    base = src.to(tl.pointer_type(WT)) + first
    words = ()
    for k in tl.static_range((6 + 2 * PACK - 2) // PACK):
        words += (tl.load(base + k, (first + k) < (H * W * 3) // PACK, 0),)
    result = ()
    for channel in tl.static_range(6):
        bit = shift + (channel % PACK) * BITS
        lo = words[channel // PACK] >> (bit % WB)
        if channel % PACK:
            lo = tl.where(bit >= WB, words[channel // PACK + 1] >> (bit % WB), lo)
        if src.dtype.element_ty == tl.float32:
            raw = lo.to(tl.uint32).to(tl.float32, bitcast=True)
        else:
            raw = (lo & ((1 << BITS) - 1)).to(src.dtype.element_ty)
        result += (raw.to(tl.float32),)
    return result


@triton.jit
def _packed_rgb(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M: tl.constexpr,
    COORDINATES: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
):
    _packed_rgb_impl(
        src, dst, mx, my, H, W, OH, OW, BORDER, VALUE, M, COORDINATES, TW, TH
    )


@triton.jit
def _packed_rgb_impl(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M,
    COORDINATES: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
):
    idx = tl.arange(0, TW * TH)
    x = tl.program_id(0) * TW + idx % TW
    y = tl.program_id(1) * TH + idx // TW
    valid = (x < OW) & (y < OH)
    sx, sy = COORDINATES(x, y, y * OW + x, valid, mx, my, M)
    xx, yy = tl.floor(sx).to(tl.int32), tl.floor(sy).to(tl.int32)
    dx, dy = sx - xx, sy - yy
    if tl.min(((xx >= 0) & (xx + 1 < W) & (yy >= 0) & (yy + 1 < H)).to(tl.int32), 0):
        upper = _load_six(src, yy * W + xx, H, W)
        lower = _load_six(src, (yy + 1) * W + xx, H, W)
        for c in tl.static_range(3):
            if src.dtype.element_ty == tl.uint8 or src.dtype.element_ty == tl.float32:
                u = upper[c] + (upper[c + 3] - upper[c]) * dx
                lower_value = lower[c] + (lower[c + 3] - lower[c]) * dx
                value = u + (lower_value - u) * dy
                if src.dtype.element_ty == tl.uint8:
                    value = tl.floor(value + 0.5)
            else:
                value = (
                    upper[c] * ((1 - dx) * (1 - dy))
                    + upper[c + 3] * (dx * (1 - dy))
                    + lower[c] * ((1 - dx) * dy)
                    + lower[c + 3] * (dx * dy)
                )
                value = round_even(value)
            tl.store(dst + (y * OW + x) * 3 + c, value, valid)
    else:
        for c in tl.static_range(3):
            value = bilinear_sample(src, sx, sy, c, H, W, 3, BORDER, VALUE)
            if src.dtype.element_ty == tl.uint8:
                value = tl.floor(value + 0.5)
            elif src.dtype.element_ty != tl.float32:
                value = round_even(value)
            tl.store(dst + (y * OW + x) * 3 + c, value, valid)


@triton.jit
def _direct_kernel(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M: tl.constexpr,
    COORDINATES: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
):
    _direct_kernel_impl(
        src, dst, mx, my, H, W, OH, OW, BORDER, VALUE, M, COORDINATES, TW, TH
    )


@triton.jit
def _direct_kernel_impl(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    M,
    COORDINATES: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
):
    lane = tl.arange(0, TW * TH)
    x = tl.program_id(0) * TW + lane % TW
    y = tl.program_id(1) * TH + lane // TW
    valid = (x < OW) & (y < OH)
    sx, sy = COORDINATES(x, y, y * OW + x, valid, mx, my, M)
    ix, iy = tl.floor(sx).to(tl.int32), tl.floor(sy).to(tl.int32)
    dx, dy = sx - ix, sy - iy
    rx, by = ix + 1, iy + 1
    if BORDER == 0:
        left_weight = tl.where((ix >= 0) & (ix < W), 1 - dx, 0.0)
        r = tl.where((rx >= 0) & (rx < W), dx, 0.0)
        t = tl.where((iy >= 0) & (iy < H), 1 - dy, 0.0)
        b = tl.where((by >= 0) & (by < H), dy, 0.0)
        ix, rx = tl.minimum(tl.maximum(ix, 0), W - 1), tl.minimum(
            tl.maximum(rx, 0), W - 1
        )
        iy, by = tl.minimum(tl.maximum(iy, 0), H - 1), tl.minimum(
            tl.maximum(by, 0), H - 1
        )
    else:
        left_weight, r, t, b = 1 - dx, dx, 1 - dy, dy
        ix, rx = tl.abs(ix) % max(1, 2 * W - 2), tl.abs(rx) % max(1, 2 * W - 2)
        iy, by = tl.abs(iy) % max(1, 2 * H - 2), tl.abs(by) % max(1, 2 * H - 2)
        ix, rx = tl.minimum(ix, 2 * W - 2 - ix), tl.minimum(rx, 2 * W - 2 - rx)
        iy, by = tl.minimum(iy, 2 * H - 2 - iy), tl.minimum(by, 2 * H - 2 - by)
    w0, w1, w2, w3 = left_weight * t, r * t, left_weight * b, r * b
    for c in tl.static_range(3):
        s0 = tl.load(src + (iy * W + ix) * 3 + c).to(tl.float32)
        s1 = tl.load(src + (iy * W + rx) * 3 + c).to(tl.float32)
        s2 = tl.load(src + (by * W + ix) * 3 + c).to(tl.float32)
        s3 = tl.load(src + (by * W + rx) * 3 + c).to(tl.float32)
        result = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3
        if src.dtype.element_ty == tl.uint8:
            result = tl.floor(result + 0.5)
        elif src.dtype.element_ty == tl.uint16 or src.dtype.element_ty == tl.int16:
            result = round_even(result)
        tl.store(dst + (y * OW + x) * 3 + c, result, valid)


@triton.jit
def _load_rgb_pair(
    src, pixel, H: tl.constexpr, W: tl.constexpr, CG: tl.constexpr = False
):
    index = pixel * 3
    aligned = (index // 2) * 2
    odd = (index & 1) != 0
    addr = src + aligned[:, None] + tl.arange(0, 2)[None, :]
    ua, ub = tl.split(tl.load(addr, cache_modifier=".cg" if CG else ""))
    uc, ud = tl.split(tl.load(addr + 2, cache_modifier=".cg" if CG else ""))
    ue, uf = tl.split(tl.load(addr + 4, cache_modifier=".cg" if CG else ""))
    ug = tl.load(
        src + aligned + 6,
        aligned + 6 < H * W * 3,
        0,
        cache_modifier=".cg" if CG else "",
    )
    return (
        tl.where(odd, ub, ua).to(tl.float32),
        tl.where(odd, uc, ub).to(tl.float32),
        tl.where(odd, ud, uc).to(tl.float32),
        tl.where(odd, ue, ud).to(tl.float32),
        tl.where(odd, uf, ue).to(tl.float32),
        tl.where(odd, ug, uf).to(tl.float32),
    )


@triton.jit
def _linear_rgb_impl(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    M,
    COORD: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
    LOAD: tl.constexpr,
    GROUP: tl.constexpr,
):
    # Reuse each coordinate and interpolation fraction across all RGB channels.
    # Keep OpenCV 5's three explicit FMAs and nearest-even conversion.
    lane = tl.arange(0, TW * TH)
    px, py = tl.program_id(0), tl.program_id(1)
    if GROUP > 1:
        nx, ny = tl.num_programs(0), tl.num_programs(1)
        ordinal = py * nx + px
        base = ordinal // (GROUP * nx) * GROUP
        active = tl.minimum(GROUP, ny - base)
        px, py = (ordinal % (GROUP * nx)) // active, base + (
            ordinal % (GROUP * nx)
        ) % active
    x, y = px * TW + lane % TW, py * TH + lane // TW
    valid = (x < OW) & (y < OH)
    sx, sy = COORD(x, y, y * OW + x, valid, mx, my, M)
    if OH % TH or OW % TW:
        sx, sy = tl.where(valid, sx, 0.0), tl.where(valid, sy, 0.0)
    ix, iy = tl.floor(sx).to(tl.int32), tl.floor(sy).to(tl.int32)
    dx, dy = sx - ix, sy - iy
    rx, by = ix + 1, iy + 1
    if BORDER == 2:
        ax, bx = tl.abs(ix) % (2 * W - 2), tl.abs(rx) % (2 * W - 2)
        ix, rx = tl.minimum(ax, 2 * W - 2 - ax), tl.minimum(bx, 2 * W - 2 - bx)
        ay, by_reflected = tl.abs(iy) % (2 * H - 2), tl.abs(by) % (2 * H - 2)
        iy, by = tl.minimum(ay, 2 * H - 2 - ay), tl.minimum(
            by_reflected, 2 * H - 2 - by_reflected
        )
    if LOAD == "reflected_pairs" or LOAD == "clamped_pairs":
        if LOAD == "clamped_pairs":
            # Load an in-bounds pair, then select/mask its neighbors. This
            # avoids a tile-wide interior branch while preserving zero borders.
            left = tl.minimum(tl.maximum(ix, 0), W - 2)
            top_row = tl.minimum(tl.maximum(iy, 0), H - 1)
            bottom_row = tl.minimum(tl.maximum(by, 0), H - 1)
        else:
            left, top_row, bottom_row = tl.minimum(ix, rx), iy, by
        up = _load_rgb_pair(src, top_row * W + left, H, W)
        down = _load_rgb_pair(src, bottom_row * W + left, H, W)
        for c in tl.static_range(3):
            if LOAD == "clamped_pairs":
                a = tl.where(ix == W - 1, up[c + 3], up[c])
                b = tl.where(ix == -1, up[c], up[c + 3])
                d = tl.where(ix == W - 1, down[c + 3], down[c])
                e = tl.where(ix == -1, down[c], down[c + 3])
                a = tl.where((ix >= 0) & (ix < W) & (iy >= 0) & (iy < H), a, 0.0)
                b = tl.where((rx >= 0) & (rx < W) & (iy >= 0) & (iy < H), b, 0.0)
                d = tl.where((ix >= 0) & (ix < W) & (by >= 0) & (by < H), d, 0.0)
                e = tl.where((rx >= 0) & (rx < W) & (by >= 0) & (by < H), e, 0.0)
            else:
                a, b = tl.where(ix <= rx, up[c], up[c + 3]), tl.where(
                    ix <= rx, up[c + 3], up[c]
                )
                d, e = tl.where(ix <= rx, down[c], down[c + 3]), tl.where(
                    ix <= rx, down[c + 3], down[c]
                )
            top, bottom = tl.fma(dx, b - a, a), tl.fma(dx, e - d, d)
            value = tl.fma(dy, bottom - top, top)
            if src.dtype.element_ty != tl.float32:
                value = round_even(value)
            tl.store(dst + (y * OW + x) * 3 + c, value, valid)
    elif LOAD == "channels":
        c = tl.arange(0, 4)[None, :]
        a = tl.load(
            src + (iy * W + ix)[:, None] * 3 + c,
            valid[:, None]
            & (iy[:, None] >= 0)
            & (iy[:, None] < H)
            & (ix[:, None] >= 0)
            & (ix[:, None] < W)
            & (c < 3),
            0,
        ).to(tl.float32)
        b = tl.load(
            src + (iy * W + rx)[:, None] * 3 + c,
            valid[:, None]
            & (iy[:, None] >= 0)
            & (iy[:, None] < H)
            & (rx[:, None] >= 0)
            & (rx[:, None] < W)
            & (c < 3),
            0,
        ).to(tl.float32)
        d = tl.load(
            src + (by * W + ix)[:, None] * 3 + c,
            valid[:, None]
            & (by[:, None] >= 0)
            & (by[:, None] < H)
            & (ix[:, None] >= 0)
            & (ix[:, None] < W)
            & (c < 3),
            0,
        ).to(tl.float32)
        e = tl.load(
            src + (by * W + rx)[:, None] * 3 + c,
            valid[:, None]
            & (by[:, None] >= 0)
            & (by[:, None] < H)
            & (rx[:, None] >= 0)
            & (rx[:, None] < W)
            & (c < 3),
            0,
        ).to(tl.float32)
        top, bottom = tl.fma(dx[:, None], b - a, a), tl.fma(dx[:, None], e - d, d)
        out = tl.fma(dy[:, None], bottom - top, top)
        if src.dtype.element_ty != tl.float32:
            out = round_even(out)
        tl.store(dst + (y * OW + x)[:, None] * 3 + c, out, valid[:, None] & (c < 3))
    else:
        interior = valid & (ix >= 0) & (rx == ix + 1) & (rx < W) & (iy >= 0) & (by < H)
        if LOAD != "scalar" and tl.min(interior.to(tl.int32), 0):
            if LOAD == "words":
                upper = _load_six(src, iy * W + ix, H, W)
                lower = _load_six(src, by * W + ix, H, W)
            else:
                upper = _load_rgb_pair(src, iy * W + ix, H, W)
                lower = _load_rgb_pair(src, by * W + ix, H, W)
            for c in tl.static_range(3):
                a, b, d, e = upper[c], upper[c + 3], lower[c], lower[c + 3]
                top, bottom = tl.fma(dx, b - a, a), tl.fma(dx, e - d, d)
                out = tl.fma(dy, bottom - top, top)
                if src.dtype.element_ty != tl.float32:
                    out = round_even(out)
                tl.store(dst + (y * OW + x) * 3 + c, out, valid)
        else:
            for c in tl.static_range(3):
                a = tl.load(
                    src + (iy * W + ix) * 3 + c,
                    valid & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W),
                    0,
                ).to(tl.float32)
                b = tl.load(
                    src + (iy * W + rx) * 3 + c,
                    valid & (iy >= 0) & (iy < H) & (rx >= 0) & (rx < W),
                    0,
                ).to(tl.float32)
                d = tl.load(
                    src + (by * W + ix) * 3 + c,
                    valid & (by >= 0) & (by < H) & (ix >= 0) & (ix < W),
                    0,
                ).to(tl.float32)
                e = tl.load(
                    src + (by * W + rx) * 3 + c,
                    valid & (by >= 0) & (by < H) & (rx >= 0) & (rx < W),
                    0,
                ).to(tl.float32)
                top, bottom = tl.fma(dx, b - a, a), tl.fma(dx, e - d, d)
                out = tl.fma(dy, bottom - top, top)
                if src.dtype.element_ty != tl.float32:
                    out = round_even(out)
                tl.store(dst + (y * OW + x) * 3 + c, out, valid)


@triton.jit
def _linear_rgb(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    M: tl.constexpr,
    COORD: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
    LOAD: tl.constexpr,
    GROUP: tl.constexpr,
):
    _linear_rgb_impl(
        src, dst, mx, my, H, W, OH, OW, BORDER, M, COORD, TW, TH, LOAD, GROUP
    )


@triton.jit
def _fixed_rgb(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    M: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
    PAIR: tl.constexpr,
    COORDINATES: tl.constexpr,
    FIXED_COORDINATES: tl.constexpr,
    FLOAT_PHASE: tl.constexpr,
    GROUP: tl.constexpr,
    CG: tl.constexpr,
):
    _fixed_rgb_impl(
        src,
        dst,
        mx,
        my,
        H,
        W,
        OH,
        OW,
        BORDER,
        M,
        TW,
        TH,
        PAIR,
        COORDINATES,
        FIXED_COORDINATES,
        FLOAT_PHASE,
        GROUP,
        CG,
    )


@triton.jit
def _fixed_rgb_impl(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    M,
    TW: tl.constexpr,
    TH: tl.constexpr,
    PAIR: tl.constexpr,
    COORDINATES: tl.constexpr,
    FIXED_COORDINATES: tl.constexpr,
    FLOAT_PHASE: tl.constexpr,
    GROUP: tl.constexpr,
    CG: tl.constexpr,
):
    # Each program interpolates one spatial tile of interleaved RGB pixels.
    lane = tl.arange(0, TW * TH)
    px, py = tl.program_id(0), tl.program_id(1)
    if GROUP > 1:
        nx, ny = tl.num_programs(0), tl.num_programs(1)
        ordinal = py * nx + px
        base = ordinal // (GROUP * nx) * GROUP
        active = tl.minimum(GROUP, ny - base)
        px, py = (ordinal % (GROUP * nx)) // active, base + (
            ordinal % (GROUP * nx)
        ) % active
    x, y = px * TW + lane % TW, py * TH + lane // TW
    valid = (x < OW) & (y < OH)
    SCALE: tl.constexpr = 1 if FLOAT_PHASE else 32
    if FLOAT_PHASE:
        sx, sy = COORDINATES(x, y, y * OW + x, valid, mx, my, M)
        ix, iy = tl.floor(sx).to(tl.int32), tl.floor(sy).to(tl.int32)
        dx, dy = sx - ix, sy - iy
    else:
        qx, qy = FIXED_COORDINATES(x, y, y * OW + x, valid, mx, my, M)
        ix, iy = qx >> 5, qy >> 5
        dx, dy = qx & 31, qy & 31
    if BORDER == 2:
        a, b = tl.abs(ix) % (2 * W - 2), tl.abs(ix + 1) % (2 * W - 2)
        ix, rx = tl.minimum(a, 2 * W - 2 - a), tl.minimum(b, 2 * W - 2 - b)
        a, b = tl.abs(iy) % (2 * H - 2), tl.abs(iy + 1) % (2 * H - 2)
        iy, by = tl.minimum(a, 2 * H - 2 - a), tl.minimum(b, 2 * H - 2 - b)
    else:
        rx, by = ix + 1, iy + 1
    if PAIR:
        if BORDER == 2:
            left = tl.minimum(ix, rx)
            r = tl.where(ix <= rx, dx, SCALE - dx)
            left_weight = SCALE - r
            t, b = SCALE - dy, dy
        else:
            both = (ix >= 0) & (ix < W - 1)
            left_weight = tl.where(both, SCALE - dx, tl.where(ix == -1, dx, 0))
            r = tl.where(both, dx, tl.where(ix == W - 1, SCALE - dx, 0))
            t = tl.where((iy >= 0) & (iy < H), SCALE - dy, 0)
            b = tl.where((by >= 0) & (by < H), dy, 0)
            left = tl.minimum(tl.maximum(ix, 0), W - 2)
            iy, by = tl.minimum(tl.maximum(iy, 0), H - 1), tl.minimum(
                tl.maximum(by, 0), H - 1
            )
        up = _load_rgb_pair(src, iy * W + left, H, W, CG)
        down = _load_rgb_pair(src, by * W + left, H, W, CG)
    else:
        left_weight, r, t, b = SCALE - dx, dx, SCALE - dy, dy
    w0, w1, w2, w3 = (
        (left_weight * t).to(tl.float32),
        (r * t).to(tl.float32),
        (left_weight * b).to(tl.float32),
        (r * b).to(tl.float32),
    )
    for c in tl.static_range(3):
        if PAIR:
            a0, a1, a2, a3 = up[c], up[c + 3], down[c], down[c + 3]
        else:
            a0 = tl.load(
                src + (iy * W + ix) * 3 + c,
                (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W),
                0,
            ).to(tl.float32)
            a1 = tl.load(
                src + (iy * W + rx) * 3 + c,
                (iy >= 0) & (iy < H) & (rx >= 0) & (rx < W),
                0,
            ).to(tl.float32)
            a2 = tl.load(
                src + (by * W + ix) * 3 + c,
                (by >= 0) & (by < H) & (ix >= 0) & (ix < W),
                0,
            ).to(tl.float32)
            a3 = tl.load(
                src + (by * W + rx) * 3 + c,
                (by >= 0) & (by < H) & (rx >= 0) & (rx < W),
                0,
            ).to(tl.float32)
        result = (a0 * w0 + a1 * w1 + a2 * w2 + a3 * w3) * (1.0 / (SCALE * SCALE))
        if src.dtype.element_ty == tl.uint8:
            result = tl.floor(result + 0.5)
        elif src.dtype.element_ty == tl.int16 or src.dtype.element_ty == tl.uint16:
            result = round_even(result)
        tl.store(dst + (y * OW + x) * 3 + c, result, valid)


def validate_cuda_conversion(src, enabled):
    if enabled:
        import torch

        if src.device.type != "cuda" or torch.version.hip is not None:
            raise ValueError("CUDA saturation conversion requires an NVIDIA device")


def launch_resampling(
    src,
    dst,
    case,
    coordinates,
    *,
    matrix=(0.0,) * 9,
    map_x=None,
    map_y=None,
    npp_roi=False,
    block=None,
    num_warps=None,
    rgb=None,
    cuda_convert=None,
    row=None,
    tile_x=None,
    fixed_coordinates=None,
    linear_coordinates=None,
):
    config = python_configuration(case, src)
    block = config.get("block", 256) if block is None else block
    num_warps = config.get("num_warps", 4) if num_warps is None else num_warps
    rgb = config.get("rgb", False) if rgb is None else rgb
    cuda_convert = (
        config.get("cuda_convert", False) if cuda_convert is None else cuda_convert
    )
    row = config.get("row", False) if row is None else row
    tile_x = config.get("tile_x", 0) if tile_x is None else tile_x
    key = (
        "resample",
        coordinates,
        block,
        num_warps,
        rgb,
        cuda_convert,
        npp_roi,
        row,
        tile_x,
    )
    inputs = (src, dst, map_x, map_y)
    cached = lookup(case, key, inputs)
    if cached is not None:
        cached()
        return dst
    validate_cuda_conversion(src, cuda_convert)
    h, w = case["shape"]
    p = case["params"]
    border = 2 if p.get("border") == "reflect101" else 0
    value = tuple(p.get("value", [0] * 4))
    maps = (src if map_x is None else map_x, src if map_y is None else map_y)
    if src.dtype in (torch.uint8, torch.uint16, torch.float32) and case["channels"] in (
        1,
        3,
        4,
    ):
        args = (
            src,
            dst,
            *maps,
            h,
            w,
            case["channels"],
            dst.shape[0],
            dst.shape[1],
            border,
            value,
            matrix,
            linear_coordinates,
            block,
        )
        load = config.get("linear_rgb")
        # Packed word loads require a word-aligned, whole-word input buffer.
        if load == "words" and (
            src.data_ptr() % 8 or src.numel() * src.element_size() % 8
        ):
            load = "pairs"
        if (
            load
            and case["channels"] == 3
            and h > 1
            and w > 1
            and (border == 2 or not any(value))
        ):
            tw, th = config["tile_x"], config["tile_y"]
            args = (
                src,
                dst,
                *maps,
                h,
                w,
                dst.shape[0],
                dst.shape[1],
                border,
                matrix,
                linear_coordinates,
                tw,
                th,
                load,
                config.get("group", 1),
            )
            grid = (triton.cdiv(dst.shape[1], tw), triton.cdiv(dst.shape[0], th))
            compiled = _linear_rgb[grid](
                *args, num_warps=num_warps, enable_fp_fusion=False
            )
        else:
            grid = (triton.cdiv(dst.numel(), block),)
            compiled = _linear_sample[grid](
                *args, num_warps=num_warps, enable_fp_fusion=False
            )
        remember(case, key, inputs, [(compiled, grid, args)])
        return dst
    fuse = src.dtype not in (torch.uint16, torch.int16)
    variant = config.get("variant")
    packed = (
        variant == "packed_rgb_neighbors"
        and src.numel() % 4 == 0
        and src.data_ptr() % 8 == 0
    )
    direct = variant == "weighted_rgb" and (border == 2 or not any(value))
    fixed = (
        variant in ("fixed_rgb", "fixed_rgb_pair", "vector_rgb")
        and fixed_coordinates is not None
    )
    if (
        fixed
        and case["channels"] == 3
        and w >= 2
        and h >= 2
        and (border == 2 or not any(value))
    ):
        tw, th = config["tile_x"], config["tile_y"]
        grid = (triton.cdiv(dst.shape[1], tw), triton.cdiv(dst.shape[0], th))
        args = (
            src,
            dst,
            *maps,
            h,
            w,
            dst.shape[0],
            dst.shape[1],
            border,
            matrix,
            tw,
            th,
            variant != "fixed_rgb",
            coordinates,
            fixed_coordinates,
            variant == "vector_rgb",
            config.get("group", 1),
            config.get("cg", False),
        )
        compiled = _fixed_rgb[grid](*args, num_warps=num_warps, enable_fp_fusion=fuse)
    elif (
        case["channels"] == 3
        and (packed or direct)
        and src.dtype in (torch.uint8, torch.uint16, torch.int16, torch.float32)
    ):
        tw, th = config["tile_x"], config["tile_y"]
        grid = (triton.cdiv(dst.shape[1], tw), triton.cdiv(dst.shape[0], th))
        args = (
            src,
            dst,
            *maps,
            h,
            w,
            dst.shape[0],
            dst.shape[1],
            border,
            value,
            matrix,
            coordinates,
            tw,
            th,
        )
        kernel = _packed_rgb if packed else _direct_kernel
        compiled = kernel[grid](*args, num_warps=num_warps, enable_fp_fusion=fuse)
    elif rgb:
        if case["channels"] != 3:
            raise ValueError("RGB resampling requires three channels")
        grid = (triton.cdiv(dst.shape[0] * dst.shape[1], block),)
        args = (
            src,
            dst,
            *maps,
            h,
            w,
            dst.shape[0],
            dst.shape[1],
            border,
            value,
            matrix,
            block,
            cuda_convert,
            coordinates,
            npp_roi,
            row,
            tile_x,
        )
        if row:
            grid = (triton.cdiv(dst.shape[1], block), dst.shape[0])
        if tile_x:
            grid = (
                triton.cdiv(dst.shape[1], tile_x),
                triton.cdiv(dst.shape[0], block // tile_x),
            )
        compiled = _resample_rgb_kernel[grid](
            *args, num_warps=num_warps, enable_fp_fusion=fuse
        )
    else:
        grid = (triton.cdiv(dst.numel(), block),)
        args = (
            src,
            dst,
            *maps,
            h,
            w,
            case["channels"],
            dst.shape[0],
            dst.shape[1],
            border,
            value,
            matrix,
            block,
            cuda_convert,
            coordinates,
            npp_roi,
            row,
            tile_x,
        )
        if row:
            grid = (triton.cdiv(dst.shape[1] * case["channels"], block), dst.shape[0])
        if tile_x:
            grid = (
                triton.cdiv(dst.shape[1] * case["channels"], tile_x),
                triton.cdiv(dst.shape[0], block // tile_x),
            )
        compiled = _resample_kernel[grid](
            *args, num_warps=num_warps, enable_fp_fusion=fuse
        )
    remember(case, key, inputs, [(compiled, grid, args)])
    return dst


@triton.jit
def resample_dispatch(
    src,
    dst,
    mx,
    my,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BORDER: tl.constexpr,
    M,
    COORDINATES: tl.constexpr,
    FIXED_COORDINATES: tl.constexpr,
    LINEAR_COORDINATES: tl.constexpr,
    BLOCK: tl.constexpr,
    VARIANT: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
    GROUP: tl.constexpr,
    CG: tl.constexpr,
):
    if (
        src.dtype.element_ty == tl.uint8
        or src.dtype.element_ty == tl.uint16
        or src.dtype.element_ty == tl.float32
    ) and (C == 1 or C == 3 or C == 4):
        if VARIANT >= 8:
            LOAD: tl.constexpr = (
                "scalar",
                "words",
                "pairs",
                "channels",
                "reflected_pairs",
                "clamped_pairs",
            )[VARIANT - 8]
            _linear_rgb_impl(
                src,
                dst,
                mx,
                my,
                H,
                W,
                OH,
                OW,
                BORDER,
                M,
                LINEAR_COORDINATES,
                TW,
                TH,
                LOAD,
                GROUP,
            )
        else:
            _linear_sample_impl(
                src,
                dst,
                mx,
                my,
                H,
                W,
                C,
                OH,
                OW,
                BORDER,
                (0.0, 0.0, 0.0, 0.0),
                M,
                LINEAR_COORDINATES,
                BLOCK,
            )
    elif VARIANT == 7:
        _resample_rgb_impl(
            src,
            dst,
            mx,
            my,
            H,
            W,
            OH,
            OW,
            BORDER,
            (0.0, 0.0, 0.0, 0.0),
            M,
            BLOCK,
            False,
            COORDINATES,
            False,
        )
    elif VARIANT == 1:
        _direct_kernel_impl(
            src,
            dst,
            mx,
            my,
            H,
            W,
            OH,
            OW,
            BORDER,
            (0.0, 0.0, 0.0, 0.0),
            M,
            COORDINATES,
            TW,
            TH,
        )
    elif VARIANT == 2:
        _packed_rgb_impl(
            src,
            dst,
            mx,
            my,
            H,
            W,
            OH,
            OW,
            BORDER,
            (0.0, 0.0, 0.0, 0.0),
            M,
            COORDINATES,
            TW,
            TH,
        )
    elif VARIANT >= 3:
        _fixed_rgb_impl(
            src,
            dst,
            mx,
            my,
            H,
            W,
            OH,
            OW,
            BORDER,
            M,
            TW,
            TH,
            VARIANT != 3,
            COORDINATES,
            FIXED_COORDINATES,
            VARIANT == 5,
            GROUP,
            CG,
        )
    else:
        _resample_impl(
            src,
            dst,
            mx,
            my,
            H,
            W,
            C,
            OH,
            OW,
            BORDER,
            (0.0, 0.0, 0.0, 0.0),
            M,
            BLOCK,
            False,
            COORDINATES,
            False,
        )


def resampling_plan(request, facts, *, packed_rgb=False, perspective=False):
    p = constexpr_params(request)
    dtype = DEPTHS[request["images"][0]["depth"]]
    config = image_configuration(
        request, p, p["H"], p["W"], interpolation="linear",
        border="reflect101" if p["BORDER"] == 2 else "constant",
    )
    block = config.get("block", 256)
    warps = min(config.get("num_warps", 4), facts["max_warps"])
    load = config.get("linear_rgb")
    if load and p["C"] == 3 and p["H"] > 1 and p["W"] > 1:
        if load == "words" and (
            not request["images"][0].get("aligned16")
            or p["H"] * p["W"] * 3 * {"uint8": 1, "uint16": 2, "float32": 4}[dtype] % 8
        ):
            load = "pairs"
        variant = {
            "scalar": 8,
            "words": 9,
            "pairs": 10,
            "channels": 11,
            "reflected_pairs": 12,
            "clamped_pairs": 13,
        }[load]
        tw, th = config["tile_x"], config["tile_y"]
        tuning = dict(
            BLOCK=block,
            VARIANT=variant,
            TW=tw,
            TH=th,
            GROUP=config.get("group", 1),
            CG=False,
        )
        if perspective:
            tuning["FAST_DIV"] = False
        return (
            tuning,
            warps,
            [{"product": ["OW"], "block": tw}, {"product": ["OH"], "block": th}, 1],
        )
    variant = {
        "weighted_rgb": 1,
        "packed_rgb_neighbors": 2,
        "fixed_rgb": 3,
        "fixed_rgb_pair": 4,
        "vector_rgb": 5,
    }.get(config.get("variant"), 0)
    if p["C"] != 3 or dtype not in ("uint8", "uint16", "int16", "float32"):
        variant = 0
    # Packed neighbor loads reinterpret the input as 32/64-bit words. A dense
    # image may still start at a non-word-aligned offset in a caller's buffer.
    if variant == 2 and not request["images"][0].get("aligned16"):
        variant = 0
    if packed_rgb and config.get("packed"):
        variant = 6
    elif not variant and config.get("rgb") and p["C"] == 3:
        variant = 7
    tw, th = config.get("tile_x", 32), config.get("tile_y", 4)
    tuning = dict(
        BLOCK=block,
        VARIANT=variant,
        TW=tw,
        TH=th,
        GROUP=config.get("group", 1),
        CG=config.get("cg", False),
    )
    if perspective:
        tuning["FAST_DIV"] = config.get("fast_div", False)
    grid = (
        [{"product": ["OW"], "block": tw}, {"product": ["OH"], "block": th}, 1]
        if variant
        else [{"product": ["OH", "OW", "C"], "block": block}, 1, 1]
    )
    if variant in (6, 7):
        grid = [{"product": ["OH", "OW"], "block": block}, 1, 1]
    return tuning, warps, grid
