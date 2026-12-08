# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Dense remap coordinates and aligned packed-RGB specialization."""

from kernels.common._launch_policy import constexpr_params, python_configuration

from kernels.common._image_sampling import (
    launch_resampling,
    resample_dispatch,
    resampling_plan,
    round_even,
    validate_cuda_conversion,
)
import triton
import triton.language as tl
import torch
from kernels.common._kernel_launch_cache import lookup, remember


@triton.jit
def _read3(
    src,
    x,
    y,
    H: tl.constexpr,
    W: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
):
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    if BORDER == 1:
        x, y = tl.minimum(tl.maximum(x, 0), W - 1), tl.minimum(tl.maximum(y, 0), H - 1)
        inside = tl.full(x.shape, True, tl.int1)
    elif BORDER == 2:
        x, y = tl.abs(x) % (2 * W - 2), tl.abs(y) % (2 * H - 2)
        x, y = tl.minimum(x, 2 * W - 2 - x), tl.minimum(y, 2 * H - 2 - y)
        inside = tl.full(x.shape, True, tl.int1)
    offset = tl.where(inside, (y * W + x) * 3, 0)
    index = offset // 4
    shift = (offset % 4) * 8
    pointer = src.to(tl.pointer_type(tl.uint32))
    a = tl.load(pointer + index, inside, 0)
    b = tl.load(
        pointer + index + 1, inside & (shift > 8) & (index + 1 < (H * W * 3) // 4), 0
    )
    word = (a.to(tl.uint64) | (b.to(tl.uint64) << 32)) >> shift
    blue = (word & 255).to(tl.float32)
    green = ((word >> 8) & 255).to(tl.float32)
    red = ((word >> 16) & 255).to(tl.float32)
    return (
        tl.where(inside, blue, VALUE[0]),
        tl.where(inside, green, VALUE[1]),
        tl.where(inside, red, VALUE[2]),
    )


@triton.jit
def _bilinear3(
    src,
    x,
    y,
    H: tl.constexpr,
    W: tl.constexpr,
    BORDER: tl.constexpr,
    VALUE: tl.constexpr,
):
    xx, yy = tl.floor(x).to(tl.int32), tl.floor(y).to(tl.int32)
    dx, dy = x - xx, y - yy
    a0, a1, a2 = _read3(src, xx, yy, H, W, BORDER, VALUE)
    b0, b1, b2 = _read3(src, xx + 1, yy, H, W, BORDER, VALUE)
    c0, c1, c2 = _read3(src, xx, yy + 1, H, W, BORDER, VALUE)
    d0, d1, d2 = _read3(src, xx + 1, yy + 1, H, W, BORDER, VALUE)
    v0 = (a0 + (b0 - a0) * dx) * (1 - dy) + (c0 + (d0 - c0) * dx) * dy
    v1 = (a1 + (b1 - a1) * dx) * (1 - dy) + (c1 + (d1 - c1) * dx) * dy
    v2 = (a2 + (b2 - a2) * dx) * (1 - dy) + (c2 + (d2 - c2) * dx) * dy
    return v0, v1, v2


@triton.jit
def _packed_remap_kernel(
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
    BLOCK: tl.constexpr,
    CUDA_CONVERT: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < OH * OW
    sx, sy = tl.load(map_x + i, valid, 0), tl.load(map_y + i, valid, 0)
    sx, sy = round_even(sx * 32) * 0.03125, round_even(sy * 32) * 0.03125
    v0, v1, v2 = _bilinear3(src, sx, sy, H, W, BORDER, VALUE)
    v0 = tl.floor(v0 + 0.5).to(tl.uint32)
    v1 = tl.floor(v1 + 0.5).to(tl.uint32)
    v2 = tl.floor(v2 + 0.5).to(tl.uint32)
    channel = tl.arange(0, 4)
    colors = tl.where(
        channel[None, :] == 0,
        v0[:, None],
        tl.where(
            channel[None, :] == 1,
            v1[:, None],
            tl.where(channel[None, :] == 2, v2[:, None], 0),
        ),
    )
    byte_id = (tl.arange(0, BLOCK)[:, None] * 4 + channel[None, :]).reshape(
        (BLOCK * 4,)
    )
    source = tl.minimum((byte_id // 3) * 4 + byte_id % 3, BLOCK * 4 - 1)
    packed_bytes = tl.gather(colors.reshape((BLOCK * 4,)), source, 0).reshape(
        (BLOCK, 4)
    )
    words = tl.sum(packed_bytes << (channel[None, :] * 8), 1)
    word_index = tl.program_id(0) * (BLOCK * 3 // 4) + tl.arange(0, BLOCK)
    store = (tl.arange(0, BLOCK) < BLOCK * 3 // 4) & (word_index < (OH * OW * 3) // 4)
    tl.store(dst.to(tl.pointer_type(tl.uint32)) + word_index, words, store)


@triton.jit
def _fixed_coordinates(x, y, index, valid, map_x, map_y, M: tl.constexpr):
    return (
        round_even(tl.load(map_x + index, valid, 0) * 32),
        round_even(tl.load(map_y + index, valid, 0) * 32),
    )


@triton.jit
def _coordinates(x, y, index, valid, map_x, map_y, M: tl.constexpr):
    qx, qy = _fixed_coordinates(x, y, index, valid, map_x, map_y, M)
    return qx * 0.03125, qy * 0.03125


@triton.jit
def _linear_coordinates(x, y, index, valid, map_x, map_y, M):
    return tl.load(map_x + index, valid, 0), tl.load(map_y + index, valid, 0)


def remap(
    src,
    dst,
    case,
    map_x,
    map_y,
    *,
    block=None,
    num_warps=None,
    rgb=None,
    packed=None,
    cuda_convert=None,
    tile_x=None,
):
    config = python_configuration(case, src)
    packed = config.get("packed", False) if packed is None else packed
    if src.dtype in (torch.uint8, torch.uint16, torch.float32):
        packed = False
    if not packed:
        return launch_resampling(
            src,
            dst,
            case,
            _coordinates,
            map_x=map_x,
            map_y=map_y,
            block=block,
            num_warps=num_warps,
            rgb=rgb,
            cuda_convert=cuda_convert,
            tile_x=tile_x,
            fixed_coordinates=_fixed_coordinates,
            linear_coordinates=_linear_coordinates,
        )
    block = config.get("block", 256) if block is None else block
    num_warps = config.get("num_warps", 4) if num_warps is None else num_warps
    cuda_convert = (
        config.get("cuda_convert", False) if cuda_convert is None else cuda_convert
    )
    key = ("packed_remap", block, num_warps, cuda_convert)
    inputs = (src, dst, map_x, map_y)
    cached = lookup(case, key, inputs)
    if cached is not None:
        cached()
        return dst
    validate_cuda_conversion(src, cuda_convert)
    if (
        src.dtype != torch.uint8
        or case["channels"] != 3
        or src.numel() % 4
        or dst.numel() % 4
    ):
        raise ValueError("Packed remap requires uint8 C3 and a multiple of four bytes")
    if src.data_ptr() % 4 or dst.data_ptr() % 4:
        raise ValueError("Packed remap requires aligned buffers")
    h, w = case["shape"]
    params = case["params"]
    border = 2 if params.get("border") == "reflect101" else 0
    args = (
        src,
        dst,
        map_x,
        map_y,
        h,
        w,
        dst.shape[0],
        dst.shape[1],
        border,
        tuple(params.get("value", [0] * 4)),
        block,
        cuda_convert,
    )
    grid = (triton.cdiv(dst.shape[0] * dst.shape[1], block),)
    compiled = _packed_remap_kernel[grid](*args, num_warps=num_warps)
    remember(case, key, inputs, [(compiled, grid, args)])
    return dst


@triton.jit
def cpp_kernel(
    src_ptr,
    dst_ptr,
    map_x_ptr,
    map_y_ptr,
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
    if VARIANT == 6:
        _packed_remap_kernel(
            src_ptr,
            dst_ptr,
            map_x_ptr,
            map_y_ptr,
            H,
            W,
            OH,
            OW,
            BORDER,
            (0.0, 0.0, 0.0, 0.0),
            BLOCK,
            False,
        )
    else:
        resample_dispatch(
            src_ptr,
            dst_ptr,
            map_x_ptr,
            map_y_ptr,
            H,
            W,
            C,
            OH,
            OW,
            BORDER,
            (0.0,) * 9,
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
    p = constexpr_params(request)
    packed_rgb = (
        p["C"] == 3
        and request["images"][0]["depth"] == "8U"
        and all(image.get("aligned16") for image in request["images"][:2])
        and (p["H"] * p["W"] * 3) % 4 == 0
        and (p["OH"] * p["OW"] * 3) % 4 == 0
    )
    return resampling_plan(request, facts, packed_rgb=packed_rgb)
