# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


@triton.jit
def _phase(index, lo, hi):
    bits = lo.to(tl.uint32).to(tl.uint64) | (hi.to(tl.uint32).to(tl.uint64) << 32)
    scale = bits.to(tl.float64, bitcast=True)
    pos = ((index.to(tl.float64) + 0.5) * scale - 0.5).to(tl.float32)
    integral = tl.floor(pos).to(tl.int32)
    return integral, pos - integral


@triton.jit
def _quantize(weight):
    value = weight * 2048.0
    base = tl.floor(value).to(tl.int32)
    frac = value - base
    return base + ((frac > 0.5) | ((frac == 0.5) & ((base & 1) != 0))).to(tl.int32)


@triton.jit
def blob_preprocess(src_ptr, dst_ptr, src_w, src_h, dst_w, dst_h, scaled_w, scaled_h,
                    pad_left, pad_top, x_lo, x_hi, y_lo, y_hi, s0, s1, s2, m0, m1, m2, v0, v1, v2,
                    PLANES: tl.constexpr, SWAP: tl.constexpr, HALF: tl.constexpr, plane_size,
                    BLOCK: tl.constexpr):
    tiles = tl.cdiv(plane_size, BLOCK)
    task = tl.program_id(0)
    plane = task // tiles
    channel = plane % 3
    src_channel = 2 - channel if SWAP else channel
    image = plane // 3
    index = (task % tiles) * BLOCK + tl.arange(0, BLOCK)
    x, y = index % dst_w - pad_left, index // dst_w - pad_top
    active = (plane < PLANES) & (index < plane_size)
    inside = active & (x >= 0) & (x < scaled_w) & (y >= 0) & (y < scaled_h)
    if HALF:
        ix, iy = x * 2, y * 2
        fx = 0.5
        fy = 0.5
    else:
        ix, fx = _phase(x, x_lo, x_hi)
        fx = tl.where((ix >= 0) & (ix + 1 < src_w), fx, 0.0)
        ix = tl.maximum(ix, 0)
        iy, fy = _phase(y, y_lo, y_hi)
    jx = tl.minimum(ix + 1, src_w - 1)
    # Clip both vertical taps without discarding their weights. The U8 path
    # rounds each weighted row separately, including at the top/bottom edge.
    jy = tl.minimum(tl.maximum(iy + 1, 0), src_h - 1)
    iy = tl.minimum(tl.maximum(iy, 0), src_h - 1)
    src = src_ptr + (image * src_w * src_h * 3 + src_channel)
    a = tl.load(src + (iy * src_w + ix) * 3, inside, 0)
    b = tl.load(src + (iy * src_w + jx) * 3, inside, 0)
    c = tl.load(src + (jy * src_w + ix) * 3, inside, 0)
    d = tl.load(src + (jy * src_w + jx) * 3, inside, 0)
    if src_ptr.dtype.element_ty == tl.uint8:
        if HALF:
            sample = (a.to(tl.int32) + b.to(tl.int32) + c.to(tl.int32) + d.to(tl.int32) + 2) >> 2
        else:
            wx0, wx1 = _quantize(1.0 - fx), _quantize(fx)
            wy0, wy1 = _quantize(1.0 - fy), _quantize(fy)
            upper = (a.to(tl.int32) * wx0 + b.to(tl.int32) * wx1) >> 4
            lower = (c.to(tl.int32) * wx0 + d.to(tl.int32) * wx1) >> 4
            sample = (((upper * wy0) >> 16) + ((lower * wy1) >> 16) + 2) >> 2
    else:
        upper = a * (1.0 - fx) + b * fx
        lower = c * (1.0 - fx) + d * fx
        sample = upper * (1.0 - fy) + lower * fy
        if src_ptr.dtype.element_ty == tl.uint16 or src_ptr.dtype.element_ty == tl.int16:
            truncated = tl.floor(sample)
            frac = sample - truncated
            sample = truncated + ((frac > 0.5) | ((frac == 0.5) & ((truncated.to(tl.int32) & 1) != 0))).to(tl.float32)
    fill = tl.where(src_channel == 0, v0, tl.where(src_channel == 1, v1, v2))
    multiplier = tl.where(channel == 0, s0, tl.where(channel == 1, s1, s2))
    mean = tl.where(channel == 0, m0, tl.where(channel == 1, m1, m2))
    normalized = (tl.where(inside, sample, fill).to(tl.float32) - mean) * multiplier
    tl.store(dst_ptr + plane * plane_size + index, normalized, active)
