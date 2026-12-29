# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Correctness and timing workloads for multiply."""

from workloads.inputs import generate_tensor_input
from workloads.core import PYTHON_SIZES, SMALL_CORRECTNESS_SIZES

OP_NAME = "multiply"
_TIMING_SHAPES = PYTHON_SIZES
_SMALL_SHAPES = SMALL_CORRECTNESS_SIZES

TIMING_CASES = tuple(
    (shape, dtype, None) for shape in _TIMING_SHAPES for dtype in ("float32", "uint8")
)
FP32_REGRESSION = (
    (1, 4),
    "float32",
    ([[1e-8, -3.0, 0.0, 17.0]], [[2e-6, 0.25, 1.0, -2e-8]]),
)
CORRECTNESS_CASES = (
    *TIMING_CASES,
    FP32_REGRESSION,
    ((1, 5), "uint8", ([[0, 1, 5, 200, 255]], [[255, 255, 3, 2, 255]])),
    *((shape, "uint8", None) for shape in _SMALL_SHAPES),
)


def case_id(case):
    (height, width), dtype, _ = case
    return f"{height}x{width}::{dtype}"


def describe(case):
    shape, dtype, _ = case
    shapes = dict.fromkeys(("a", "b", "dst"), shape)
    params = {"channels": 1, "mask": None, "contiguous": True, "scale": 1.0}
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
            generate_tensor_input(shape, dtype, device, generator) for _ in range(2)
        )
    return a, b, torch.empty_like(a)
