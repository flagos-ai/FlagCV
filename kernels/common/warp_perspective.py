# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""warp_perspective coordinate mapping and Python entry point."""

from kernels.common._launch_policy import python_configuration

from functools import lru_cache
from kernels.common._image_sampling import (
    launch_resampling,
    resample_dispatch,
    resampling_plan,
    round_even,
)
import triton
import triton.language as tl
from triton.language.target_info import is_cuda


@lru_cache(maxsize=64)
def _inverse_perspective_matrix(m):
    a, b, c, d, e, f, g, h, i = m
    cof = (
        e * i - f * h,
        c * h - b * i,
        b * f - c * e,
        f * g - d * i,
        a * i - c * g,
        c * d - a * f,
        d * h - e * g,
        b * g - a * h,
        a * e - b * d,
    )
    det = a * cof[0] + b * cof[3] + c * cof[6]
    return tuple(value / det for value in cof)


@triton.jit
def _map_fixed(x, y, M, REFINE: tl.constexpr):
    x = x.to(tl.float64)
    y = y.to(tl.float64)
    divisor = M[6] * x + M[7] * y + M[8]
    # OpenCV computes a shared reciprocal scaled by its 32-phase interpolation table.
    if REFINE:
        # The launcher selects this path only for well-scaled normal divisors.
        inverse = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f64 $0,$1;",
            "=d,d",
            [divisor],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )
        for _ in tl.static_range(2):
            inverse = tl.fma(inverse, tl.fma(-divisor, inverse, 1.0), inverse)
        scale = 32.0 * inverse
    else:
        scale = tl.where(divisor != 0, 32.0 / divisor, 0.0)
    sx = (M[0] * x + M[1] * y + M[2]) * scale
    sy = (M[3] * x + M[4] * y + M[5]) * scale
    return round_even(sx), round_even(sy)


@triton.jit
def _fixed_coordinates(x, y, index, valid, map_x, map_y, M):
    return _map_fixed(x, y, M, False)


@triton.jit
def _refined_coordinates(x, y, index, valid, map_x, map_y, M):
    qx, qy = _map_fixed(x, y, M, True)
    return qx * 0.03125, qy * 0.03125


@triton.jit
def _coordinates(x, y, index, valid, map_x, map_y, M):
    qx, qy = _fixed_coordinates(x, y, index, valid, map_x, map_y, M)
    return qx * 0.03125, qy * 0.03125


@lru_cache(maxsize=64)
def _normal_linear_mapping(matrix, height, width):
    """Conservative domain for the normal-input float32 division sequence.

    Integer pixel coordinates and bounded coefficients keep both numerators
    and all quotient corrections normal. Corner bounds include a margin for
    float32 evaluation of the denominator. Other mappings use div.rn directly.
    Keep this predicate in sync with lower_warp's NORMAL_LINEAR specialization.
    """
    if max(height, width) > 2**24:
        return False
    if any(v != 0 and not 2**-32 <= abs(v) <= 2**16 for v in matrix):
        return False
    return all(
        0.5 <= matrix[6] * x + matrix[7] * y + matrix[8] <= 2.0
        for x in (0, width - 1)
        for y in (0, height - 1)
    )


@triton.jit
def _normal_divide_pair(a, b, denominator):
    # The normal-input div.rn sequence uses reciprocal refinement followed by
    # quotient residual correction. Both coordinates share the reciprocal.
    # The host predicate excludes overflow, underflow and nonfinite inputs;
    # preserve signed zero explicitly, as the generic division slow path does.
    inverse = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0,$1;",
        "=f,f",
        [denominator],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    inverse = tl.fma(inverse, tl.fma(-denominator, inverse, 1.0), inverse)
    qa, qb = a * inverse, b * inverse
    qa = tl.fma(inverse, tl.fma(-denominator, qa, a), qa)
    qb = tl.fma(inverse, tl.fma(-denominator, qb, b), qb)
    return tl.where(a == 0, a, qa), tl.where(b == 0, b, qb)


@triton.jit
def _linear_map(x, y, M, NORMAL: tl.constexpr):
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
    w = tl.fma(m[6], x, m[7] * y + m[8])
    if NORMAL and is_cuda():
        return _normal_divide_pair(sx, sy, w)
    return tl.div_rn(sx, w), tl.div_rn(sy, w)


@triton.jit
def _linear_coordinates(x, y, index, valid, map_x, map_y, M):
    return _linear_map(x, y, M, False)


@triton.jit
def _normal_linear_coordinates(x, y, index, valid, map_x, map_y, M):
    return _linear_map(x, y, M, True)


def warp_perspective(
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
    matrix = _inverse_perspective_matrix(tuple(params["matrix"]))
    coordinates = _coordinates
    config = python_configuration(case, src)
    if config.get("fast_div"):
        corners = [
            matrix[6] * x + matrix[7] * y + matrix[8]
            for x in (0, dst.shape[1] - 1)
            for y in (0, dst.shape[0] - 1)
        ]
        if min(corners) >= 0.25 and max(corners) <= 4.0:
            coordinates = _refined_coordinates
    return launch_resampling(
        src,
        dst,
        case,
        coordinates,
        matrix=matrix,
        npp_roi=False,
        block=block,
        num_warps=num_warps,
        rgb=rgb,
        cuda_convert=cuda_convert,
        row=row,
        tile_x=tile_x,
        fixed_coordinates=_fixed_coordinates,
        linear_coordinates=(
            _normal_linear_coordinates
            if _normal_linear_mapping(matrix, dst.shape[0], dst.shape[1])
            else _linear_coordinates
        ),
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
    NORMAL_DIVISOR: tl.constexpr,
    NORMAL_LINEAR: tl.constexpr,
    FAST_DIV: tl.constexpr,
    BLOCK: tl.constexpr,
    VARIANT: tl.constexpr,
    TW: tl.constexpr,
    TH: tl.constexpr,
    GROUP: tl.constexpr,
    CG: tl.constexpr,
):
    COORDINATES: tl.constexpr = (
        _refined_coordinates if FAST_DIV and NORMAL_DIVISOR else _coordinates
    )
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
        COORDINATES,
        _fixed_coordinates,
        _normal_linear_coordinates if NORMAL_LINEAR else _linear_coordinates,
        BLOCK,
        VARIANT,
        TW,
        TH,
        GROUP,
        CG,
    )


def launch_plan(request, facts):
    return resampling_plan(request, facts, perspective=True)
