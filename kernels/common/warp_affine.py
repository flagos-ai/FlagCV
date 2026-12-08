# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""warp_affine coordinate mapping and Python entry point."""

from functools import lru_cache
import math
from kernels.common._image_sampling import (
    launch_resampling,
    resample_dispatch,
    resampling_plan,
    round_even,
)
import triton
import triton.language as tl


@lru_cache(maxsize=64)
def _inverse_affine_matrix(height, width, angle, tx, ty):
    a = math.cos(math.radians(angle))
    b = math.sin(math.radians(angle))
    x = (1 - a) * width * 0.5 - b * height * 0.5 + tx
    y = b * width * 0.5 + (1 - a) * height * 0.5 + ty
    return (a, -b, -a * x + b * y, b, a, -b * x - a * y, 0.0, 0.0, 1.0)


@triton.jit
def _fixed_coordinates(x, y, index, valid, map_x, map_y, M):
    # OpenCV quantizes the column and row terms independently on a 1/1024 grid.
    x = x.to(tl.float64)
    y = y.to(tl.float64)
    sx = (round_even(M[0] * x * 1024) + round_even((M[1] * y + M[2]) * 1024) + 16) >> 5
    sy = (round_even(M[3] * x * 1024) + round_even((M[4] * y + M[5]) * 1024) + 16) >> 5
    return sx, sy


@triton.jit
def _coordinates(x, y, index, valid, map_x, map_y, M):
    qx, qy = _fixed_coordinates(x, y, index, valid, map_x, map_y, M)
    return qx * 0.03125, qy * 0.03125


@triton.jit
def _linear_coordinates(x, y, index, valid, map_x, map_y, M):
    x, y = x.to(tl.float32), y.to(tl.float32)
    m = (
        tl.cast(M[0], tl.float32),
        tl.cast(M[1], tl.float32),
        tl.cast(M[2], tl.float32),
        tl.cast(M[3], tl.float32),
        tl.cast(M[4], tl.float32),
        tl.cast(M[5], tl.float32),
        tl.cast(M[6], tl.float32),
        tl.cast(M[7], tl.float32),
        tl.cast(M[8], tl.float32),
    )
    sx = tl.fma(m[0], x, m[1] * y + m[2])
    sy = tl.fma(m[3], x, m[4] * y + m[5])
    return sx, sy


def warp_affine(
    src,
    dst,
    case,
    *,
    block=None,
    num_warps=None,
    rgb=None,
    cuda_convert=None,
    row=None,
    tile_x=None,
):
    params = case["params"]
    matrix = _inverse_affine_matrix(
        *case["shape"], params["angle_degrees"], *params["translate"]
    )
    return launch_resampling(
        src,
        dst,
        case,
        _coordinates,
        matrix=matrix,
        npp_roi=False,
        block=block,
        num_warps=num_warps,
        rgb=rgb,
        cuda_convert=cuda_convert,
        row=row,
        tile_x=tile_x,
        fixed_coordinates=_fixed_coordinates,
        linear_coordinates=_linear_coordinates,
    )


@triton.jit
def cpp_kernel(
    src_ptr,
    dst_ptr,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    m8,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    C: tl.constexpr,
    BORDER: tl.constexpr,
    BLOCK: tl.constexpr,
    VARIANT: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
    GROUP: tl.constexpr,
    CG: tl.constexpr,
):
    resample_dispatch(
        src_ptr,
        dst_ptr,
        src_ptr,
        src_ptr,
        H,
        W,
        C,
        OH,
        OW,
        BORDER,
        (m0, m1, m2, m3, m4, m5, m6, m7, m8),
        _coordinates,
        _fixed_coordinates,
        _linear_coordinates,
        BLOCK,
        VARIANT,
        TW,
        TH,
        GROUP,
        CG,
    )


def launch_plan(request, facts):
    return resampling_plan(request, facts)
