# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Correctness and timing workloads for add."""

from workloads.inputs import generate_tensor_input
from workloads.core import ALIGNED_SMALL, FHD, UHD, VGA

OP_NAME = "add"
_TIMING_SHAPES = (ALIGNED_SMALL, VGA, FHD, UHD)

TIMING_CASES = tuple(
    (shape, dtype, None) for shape in _TIMING_SHAPES for dtype in ("float32", "uint8")
)
SATURATION_CASE = ((1, 3), "uint8", ([[250, 1, 255]], [[10, 2, 255]]))
FP32_REGRESSION = (
    (1, 4),
    "float32",
    ([[1.0, -1.0, 1e-8, 17.0]], [[-0.99999994, 1.0, 2e-8, -17.0]]),
)
CORRECTNESS_CASES = (*TIMING_CASES, SATURATION_CASE, FP32_REGRESSION)


def case_id(case):
    (height, width), dtype, _ = case
    return f"add::{height}x{width}::{dtype}"


def describe(case):
    shape, dtype, _ = case
    shapes = dict.fromkeys(("a", "b", "dst"), shape)
    params = {"channels": 1, "mask": None, "contiguous": True}
    return dtype, shapes, params


def make_inputs(case, device):
    import torch

    shape, dtype, fixed_inputs = case
    dtype = getattr(torch, dtype)
    if fixed_inputs is not None:
        a, b = (
            torch.tensor(values, dtype=dtype, device=device) for values in fixed_inputs
        )
    else:
        generator = torch.Generator(device="cpu").manual_seed(0)
        a, b = (
            generate_tensor_input(shape, dtype, device, generator)
            for _ in range(2)
        )
    return a, b, torch.empty_like(a)
