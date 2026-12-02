# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Supplementary shapes, saturation values and flip modes outside acceptance."""

from functools import partial

import pytest

from tests.python.common.correctness import check
from tests.python.common.pointwise_cases import REGRESSION_CASES
from tests.python.common.tolerance import assert_bitwise_equal
from workloads._inputs import generate_tensor_input


def inputs(op, case, device):
    import torch

    shape, dtype, *tail = case
    fixed = tail[-1]
    dtype = getattr(torch, dtype)
    count = 1 if op in ("flip", "bitwise_not") else 2
    if fixed is not None:
        values = (fixed,) if count == 1 else fixed
        sources = tuple(torch.tensor(v, dtype=dtype, device=device) for v in values)
    else:
        generator = torch.Generator(device="cpu").manual_seed(0)
        sources = tuple(
            generate_tensor_input(shape, dtype, device, generator) for _ in range(count)
        )
    args = (*sources, torch.empty_like(sources[0]))
    return (*args, tail[0]) if op == "flip" else args


def oracle(op, *args):
    import numpy as np

    if op == "flip":
        src, code = args
        axes = (0,) if code == 0 else (1,) if code > 0 else (0, 1)
        return np.flip(src, axis=axes).copy()
    if op.startswith("bitwise"):
        return (np.bitwise_and if op == "bitwise_and" else np.bitwise_not)(*args)
    function = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply}[op]
    if args[0].dtype == np.uint8:
        values = function(*(a.astype(np.int32) for a in args))
        return values.clip(0, 255).astype(np.uint8)
    return function(*args)


def compare(actual, expected):
    import torch

    if not actual.is_floating_point():
        return assert_bitwise_equal(actual, expected)
    assert torch.isfinite(actual).all()
    assert (actual.double() - expected.double()).abs().max().item() < 1e-4


@pytest.mark.parametrize(
    "op,case",
    [
        pytest.param(op, case, marks=getattr(pytest.mark, op), id=f"{op}-{index}")
        for op, values in REGRESSION_CASES.items()
        for index, case in enumerate(values)
    ],
)
def test_pointwise_parameters(op, case, candidate, native_reference, pytestconfig):
    check(
        op,
        partial(inputs, op, case),
        candidate,
        native_reference,
        pytestconfig,
        partial(oracle, op),
        source_count=1 if op in ("flip", "bitwise_not") else 2,
        assert_output=assert_bitwise_equal if op == "flip" else compare,
    )


@pytest.mark.flip
def test_flip_preserves_float_bits(candidate, native_reference, pytestconfig):
    import numpy as np
    import torch

    def make_inputs(device):
        src = torch.tensor([[-0.0, 1.0, 0.0, -1.0]], device=device)
        return src, torch.empty_like(src), np.int64(-2)

    check(
        "flip", make_inputs, candidate, native_reference, pytestconfig,
        partial(oracle, "flip"), source_count=1, assert_output=assert_bitwise_equal,
    )
