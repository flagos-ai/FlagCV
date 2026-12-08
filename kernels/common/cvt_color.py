# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""BGR to RGB/gray/HSV kernels, including color-specific vector paths."""

from kernels.common._launch_policy import DEPTHS, python_configuration

import triton
import triton.language as tl
from kernels.common._image_sampling import round_even
import torch
from kernels.common._kernel_launch_cache import lookup, remember


@triton.jit
def _unpack4(value):
    even, odd = tl.split(tl.reshape(value, (value.shape[0], 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _gray4_kernel(src, dst, N: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = tl.arange(0, 4)
    offset = group[:, None] * 12 + channel[None, :]
    valid = (group * 4 < N)[:, None]
    a, b, c, d = _unpack4(tl.load(src + offset, valid, 0))
    e, f, g, h = _unpack4(tl.load(src + offset + 4, valid, 0))
    i, j, k, last = _unpack4(tl.load(src + offset + 8, valid, 0))
    gray0 = a * 0.114 + b * 0.587 + c * 0.299
    gray1 = d * 0.114 + e * 0.587 + f * 0.299
    gray2 = g * 0.114 + h * 0.587 + i * 0.299
    gray3 = j * 0.114 + k * 0.587 + last * 0.299
    output = tl.join(tl.join(gray0, gray2), tl.join(gray1, gray3)).reshape((BLOCK, 4))
    tl.store(dst + group[:, None] * 4 + channel[None, :], output, valid)


@triton.jit
def _byte_permute(a, b, selector: tl.constexpr):
    # NVIDIA-only fast path; selected only by validated CUDA configurations.
    return tl.inline_asm_elementwise(
        "prmt.b32 $0, $1, $2, $3;",
        constraints="=r,r,r,n",
        args=[a, b, selector],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _word_rgb_kernel(src, dst, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < GROUPS
    source = src.to(tl.pointer_type(tl.int32))
    target = dst.to(tl.pointer_type(tl.int32))
    a = tl.load(source + i * 3, valid, 0)
    b = tl.load(source + i * 3 + 1, valid, 0)
    c = tl.load(source + i * 3 + 2, valid, 0)
    first = _byte_permute(a, b, 0x5012)
    pair = _byte_permute(a, c, 0x0043)
    middle = _byte_permute(b, pair, 0x3540)
    last = _byte_permute(b, c, 0x5672)
    tl.store(target + i * 3, first, valid)
    tl.store(target + i * 3 + 1, middle, valid)
    tl.store(target + i * 3 + 2, last, valid)


@triton.jit
def _color_kernel(src, dst, COUNT, MODE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < COUNT
    if MODE == 0:  # BGR -> RGB
        c = i % 3
        v = tl.load(src + i // 3 * 3 + 2 - c, valid, 0)
        tl.store(dst + i, v, valid)
    elif MODE == 1:  # BGR -> gray
        b = tl.load(src + i * 3, valid, 0)
        g = tl.load(src + i * 3 + 1, valid, 0)
        r = tl.load(src + i * 3 + 2, valid, 0)
        if src.dtype.element_ty == tl.uint8 or src.dtype.element_ty == tl.uint16:
            v = (
                b.to(tl.int32) * 3735
                + g.to(tl.int32) * 19235
                + r.to(tl.int32) * 9798
                + 16384
            ) >> 15
        else:
            v = b * 0.114 + g * 0.587 + r * 0.299
        tl.store(dst + i, v, valid)
    elif MODE == 2:  # uint8 BGR -> OpenCV HSV (H in [0,180))
        b = tl.load(src + i * 3, valid, 0).to(tl.float32)
        g = tl.load(src + i * 3 + 1, valid, 0).to(tl.float32)
        r = tl.load(src + i * 3 + 2, valid, 0).to(tl.float32)
        vmax = tl.maximum(tl.maximum(b, g), r)
        vmin = tl.minimum(tl.minimum(b, g), r)
        delta = vmax - vmin
        if src.dtype.element_ty == tl.float32:
            eps = 1.1920928955078125e-7
            saturation = delta / (tl.abs(vmax) + eps)
            offset = tl.where(vmax == r, 0.0, tl.where(vmax == g, 120.0, 240.0))
            diff = tl.where(vmax == r, g - b, tl.where(vmax == g, b - r, r - g))
            hue = offset + diff * (60.0 / (delta + eps))
            hue = tl.where(hue < 0, hue + 360.0, hue)
        else:
            v = vmax.to(tl.int32)
            diff = delta.to(tl.int32)
            h = tl.where(
                vmax == r,
                g - b,
                tl.where(vmax == g, b - r + 2 * delta, r - g + 4 * delta),
            ).to(tl.int32)
            # CPU HSV uses 12-bit fixed-point reciprocal tables.
            sd = round_even(1044480.0 / tl.maximum(v, 1)).to(tl.int32)
            hd = round_even(122880.0 / tl.maximum(diff, 1)).to(tl.int32)
            saturation = (diff * sd + 2048) >> 12
            hue = (h * hd + 2048) >> 12
            hue = tl.where(hue < 0, hue + 180, hue)
        tl.store(dst + i * 3, hue, valid)
        tl.store(dst + i * 3 + 1, saturation, valid)
        tl.store(dst + i * 3 + 2, vmax, valid)


def cvt_color(src, dst, case, *, block=None, num_warps=None):
    if src.numel() > 2**31 - 1:
        raise ValueError("cvtColor requires 32-bit image offsets")
    mode = {"BGR2RGB": 0, "BGR2GRAY": 1, "BGR2HSV": 2}[case["params"]["code"]]
    key = ("cvt_color", mode, block, num_warps)
    inputs = (src, dst)
    cached = lookup(case, key, inputs)
    if cached is not None:
        cached()
        return dst
    config = python_configuration(case, src)
    block = config.get("block", 1024) if block is None else block
    num_warps = config.get("num_warps", 4) if num_warps is None else num_warps
    if (
        mode == 0
        and config.get("variant") == "word_rgb"
        and src.dtype == torch.uint8
        and src.device.type == "cuda"
        and torch.version.hip is None
        and src.numel() % 12 == 0
        and src.data_ptr() % 4 == 0
        and dst.data_ptr() % 4 == 0
    ):
        args = (src, dst, src.numel() // 12, block)
        grid = (triton.cdiv(src.numel() // 12, block),)
        compiled = _word_rgb_kernel[grid](*args, num_warps=num_warps)
    elif (
        mode == 1
        and config.get("variant") == "vector_gray"
        and src.dtype == torch.float32
        and case["channels"] == 3
        and dst.numel() % 4 == 0
    ):
        args = (src, dst, dst.numel(), block)
        grid = (triton.cdiv(dst.numel() // 4, block),)
        compiled = _gray4_kernel[grid](*args, num_warps=num_warps)
    else:
        count = dst.numel() // 3 if mode == 2 else dst.numel()
        args = (src, dst, count, mode, block)
        grid = (triton.cdiv(count, block),)
        compiled = _color_kernel[grid](*args, num_warps=num_warps)
    remember(case, key, inputs, [(compiled, grid, args)])
    return dst


@triton.jit
def cvt_color_kernel(src_ptr, dst_ptr, COUNT, MODE: tl.constexpr, BLOCK: tl.constexpr):
    _color_kernel(src_ptr, dst_ptr, COUNT, MODE, BLOCK)


def launch_plan(request, facts):
    dtype = DEPTHS[request["images"][0]["depth"]]
    block = 256 if dtype == "float32" else 512
    return {"BLOCK": block}, min(4, facts["max_warps"]), [{"product": ["COUNT"], "block": block}, 1, 1]
