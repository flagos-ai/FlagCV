# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


@triton.jit
def _bound(lo, hi, KIND: tl.constexpr):
    if KIND == 1:
        return lo.to(tl.float32, bitcast=True)
    else:
        bits = lo.to(tl.uint32).to(tl.uint64) | (hi.to(tl.uint32).to(tl.uint64) << 32)
        if KIND == 2:
            return bits.to(tl.float64, bitcast=True)
        else:
            return bits.to(tl.int64, bitcast=True)


@triton.jit
def in_range_kernel(src_ptr, dst_ptr, width, height, src_stride, dst_stride,
                    lo0_a, lo0_b, lo1_a, lo1_b, lo2_a, lo2_b, lo3_a, lo3_b,
                    hi0_a, hi0_b, hi1_a, hi1_b, hi2_a, hi2_b, hi3_a, hi3_b,
                    CHANNELS: tl.constexpr, KIND: tl.constexpr, BLOCK: tl.constexpr):
    tiles = tl.cdiv(width, BLOCK)
    tile = tl.program_id(0)
    y = (tile // tiles).to(tl.int64)
    x = (tile % tiles) * BLOCK + tl.arange(0, BLOCK)
    active = (x < width) & (y < height)
    lo = (lo0_a, lo1_a, lo2_a, lo3_a), (lo0_b, lo1_b, lo2_b, lo3_b)
    hi = (hi0_a, hi1_a, hi2_a, hi3_a), (hi0_b, hi1_b, hi2_b, hi3_b)
    accept = active
    for c in tl.static_range(CHANNELS):
        value = tl.load(src_ptr + y * src_stride + x * CHANNELS + c, active, 0)
        if KIND == 0:
            value = value.to(tl.int64)
        accept &= (value >= _bound(lo[0][c], lo[1][c], KIND)) & (value <= _bound(hi[0][c], hi[1][c], KIND))
    tl.store(dst_ptr + y * dst_stride + x, accept.to(tl.uint8) * 255, active)
