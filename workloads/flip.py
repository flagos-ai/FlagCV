# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Correctness and timing workloads for flip."""

from workloads.inputs import generate_tensor_input
from workloads.core import PYTHON_SIZES, SMALL_CORRECTNESS_SIZES

OP_NAME = "flip"
_TIMING_SHAPES = PYTHON_SIZES
_SMALL_SHAPES = SMALL_CORRECTNESS_SIZES

_BOUNDARY_INPUT = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]

TIMING_CASES = tuple(
    (shape, dtype, code, None)
    for shape in _TIMING_SHAPES
    for dtype in ("float32", "uint8")
    for code in (0, 1, -1)
)
CORRECTNESS_CASES = (
    *TIMING_CASES,
    *(((3, 5), "uint8", code, _BOUNDARY_INPUT) for code in (0, 2, -2)),
    *((shape, "uint8", code, None) for shape in _SMALL_SHAPES for code in (0, 1, -1)),
)


def case_id(case):
    (height, width), dtype, code, _ = case
    return f"{height}x{width}::{dtype}::flip{code}"


def describe(case):
    shape, dtype, code, _ = case
    shapes = dict.fromkeys(("src", "dst"), shape)
    params = {"channels": 1, "mask": None, "contiguous": True, "flip_code": code}
    return dtype, shapes, params


def make_inputs(case, device):
    import torch

    shape, dtype, code, fixed_input = case
    dtype = getattr(torch, dtype)
    if fixed_input is not None:
        src = torch.tensor(fixed_input, dtype=dtype, device=device)
    else:
        generator = torch.Generator(device="cpu").manual_seed(0)
        src = generate_tensor_input(shape, dtype, device, generator)
    return src, torch.empty_like(src), code
