# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Constant and reflect101 image border extension kernels."""

from kernels.common._launch_policy import (
    DEPTHS,
    constexpr_params,
    default_configuration,
    python_configuration,
)

import triton
import triton.language as tl
from kernels.common._kernel_launch_cache import lookup, remember
from kernels.common._image_sampling import border_scalar


@triton.jit
def _border_kernel(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    TOP: tl.constexpr,
    LEFT: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _border_impl(src, dst, H, W, C, OH, OW, TOP, LEFT, BORDER, VALUE, BLOCK)


@triton.jit
def _border_impl(
    src,
    dst,
    H,
    W,
    C: tl.constexpr,
    OH,
    OW,
    TOP,
    LEFT,
    BORDER: tl.constexpr,
    VALUE,
    BLOCK: tl.constexpr,
    UNIFORM: tl.constexpr = False,
    FILL_READY: tl.constexpr = False,
):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.program_id(1) - TOP
    x = col - LEFT * C
    valid = col < OW * C
    interior = (tl.program_id(0) * BLOCK >= LEFT * C) & (
        (tl.program_id(0) + 1) * BLOCK <= (LEFT + W) * C
    )
    if BORDER == 0:
        if interior & (y >= 0) & (y < H):
            value = tl.load(src + y * W * C + x, valid, 0)
        else:
            inside = (x >= 0) & (x < W * C) & (y >= 0) & (y < H)
            value = tl.load(src + y * W * C + x, valid & inside, 0)
            if FILL_READY:
                fill = tl.full((BLOCK,), 0, src.dtype.element_ty) + VALUE[0].to(
                    src.dtype.element_ty
                )
            else:
                fill = tl.full((BLOCK,), 0, tl.float64) + VALUE[0]
            for c in tl.static_range(1, C):
                if not UNIFORM:
                    if VALUE[c] != VALUE[0]:
                        v = (
                            VALUE[c].to(src.dtype.element_ty)
                            if FILL_READY
                            else VALUE[c]
                        )
                        fill = tl.where(col % C == c, v, fill)
            if not FILL_READY and src.dtype.element_ty == tl.uint8:
                fill = tl.minimum(tl.maximum(tl.floor(fill + 0.5), 0), 255)
            fill = fill.to(src.dtype.element_ty)
            value = tl.where(inside, value, fill)
    else:
        yy = tl.abs(y) % tl.maximum(1, 2 * H - 2)
        yy = tl.minimum(yy, 2 * H - 2 - yy)
        if interior:
            value = tl.load(src + yy * W * C + x, valid, 0)
        else:
            xx = tl.abs(col // C - LEFT) % tl.maximum(1, 2 * W - 2)
            xx = tl.minimum(xx, 2 * W - 2 - xx)
            value = tl.load(src + (yy * W + xx) * C + col % C, valid, 0)
    tl.store(dst + tl.program_id(1) * OW * C + col, value, valid)


@triton.jit
def _flat_border(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    TOP: tl.constexpr,
    LEFT: tl.constexpr,
    FILL: tl.constexpr,
    B: tl.constexpr,
    V: tl.constexpr,
    CG: tl.constexpr,
):
    _flat_border_impl(src, dst, H, W, OH, OW, TOP, LEFT, FILL, B, V, CG)


@triton.jit
def _flat_border_impl(
    src,
    dst,
    H,
    W,
    OH,
    OW,
    TOP,
    LEFT,
    FILL,
    B: tl.constexpr,
    V: tl.constexpr,
    CG: tl.constexpr,
):
    # Uniform constant fill permits vectorized contiguous output independent of
    # row boundaries. Extents and the fill value may remain runtime parameters.
    group = tl.program_id(0) * B + tl.arange(0, B)
    y = group // (OW // V) - TOP
    x = group % (OW // V) - LEFT // V
    offset = (y * W // V + x) * V
    inside = (y >= 0) & (y < H) & (x >= 0) & (x < W // V)
    lane = tl.arange(0, V)
    values = tl.load(
        src + offset[:, None] + lane[None, :],
        inside[:, None],
        tl.cast(FILL, src.dtype.element_ty),
        cache_modifier=".cg" if CG else "",
    )
    tl.store(
        dst + group[:, None] * V + lane[None, :],
        values,
        (group < OH * (OW // V))[:, None],
    )


def copy_make_border(src, dst, case, *, block=None, num_warps=None):
    key = ("copy_make_border", block, num_warps)
    inputs = (src, dst)
    cached = lookup(case, key, inputs)
    if cached is not None:
        cached()
        return dst
    config = python_configuration(case, src)
    block = config.get("block", 1024) if block is None else block
    num_warps = config.get("num_warps", 4) if num_warps is None else num_warps
    h, w = case["shape"]
    c = case["channels"]
    p = case["params"]
    v = config.get("v", 1)
    uniform = all(channel == p["value"][0] for channel in p["value"][:c])
    if (
        config.get("variant") == "flat_border"
        and p["border"] == "constant"
        and uniform
        and src.is_floating_point()
        and w * c % v == 0
        and dst.shape[1] * c % v == 0
        and p["left"] * c % v == 0
    ):
        args = (
            src,
            dst,
            h,
            w * c,
            dst.shape[0],
            dst.shape[1] * c,
            p["top"],
            p["left"] * c,
            p["value"][0],
            block,
            v,
            config["cg"],
        )
        grid = (triton.cdiv(dst.numel() // v, block),)
        compiled = _flat_border[grid](*args, num_warps=num_warps)
    else:
        args = (
            src,
            dst,
            h,
            w,
            c,
            dst.shape[0],
            dst.shape[1],
            p["top"],
            p["left"],
            int(p["border"] == "reflect101"),
            tuple(border_scalar(value, src.dtype) for value in p["value"]),
            block,
        )
        grid = (triton.cdiv(dst.shape[1] * c, block), dst.shape[0])
        compiled = _border_kernel[grid](*args, num_warps=num_warps)
    remember(case, key, inputs, [(compiled, grid, args)])
    return dst


@triton.jit
def copy_make_border_kernel(
    src_ptr,
    dst_ptr,
    H,
    W,
    OH,
    OW,
    top,
    left,
    v0,
    v1,
    v2,
    v3,
    C: tl.constexpr,
    REFLECT: tl.constexpr,
    UNIFORM: tl.constexpr,
    BLOCK: tl.constexpr,
    FLAT: tl.constexpr,
    VECTOR: tl.constexpr,
):
    if FLAT:
        _flat_border_impl(
            src_ptr,
            dst_ptr,
            H,
            W * C,
            OH,
            OW * C,
            top,
            left * C,
            v0,
            BLOCK,
            VECTOR,
            False,
        )
    else:
        _border_impl(
            src_ptr,
            dst_ptr,
            H,
            W,
            C,
            OH,
            OW,
            top,
            left,
            REFLECT,
            (v0, v1, v2, v3),
            BLOCK,
            UNIFORM,
            True,
        )


def launch_plan(request, facts):
    p = constexpr_params(request)
    dtype = DEPTHS[request["images"][0]["depth"]]
    config = default_configuration(request["plan"], dtype, request["target"])
    block = config.get("block", 256)
    warps = min(config.get("num_warps", 4), facts["max_warps"])
    hints = {v["name"]: v.get("div16", False) for v in request["params"]}
    flat = (
        config.get("variant") == "flat_border"
        and not p["REFLECT"]
        and p["UNIFORM"]
        and all(hints.get(n) for n in ("W", "OW", "left"))
    )
    if flat:
        vector = config["v"]
        return (
            dict(BLOCK=block, FLAT=True, VECTOR=vector),
            warps,
            [{"product": ["OH", "OW", "C"], "block": block * vector}, 1, 1],
        )
    block, warps = 1024, min(4, facts["max_warps"])
    return (
        {"BLOCK": block, "FLAT": False, "VECTOR": 1},
        warps,
        [
            {"product": ["OW", "C"], "block": block},
            {"product": ["OH"], "block": 1},
            1,
        ],
    )
