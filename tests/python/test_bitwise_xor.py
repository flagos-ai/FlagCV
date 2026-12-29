# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check bitwise_xor values, destination aliasing, and input preservation."""

from functools import partial

import pytest
import torch
from tests.python.common.correctness import check, check_bitwise_call
from tests.python.common.tolerance import assert_bitwise_equal
from workloads.bitwise_xor import CORRECTNESS_CASES, OP_NAME, make_inputs


@pytest.mark.bitwise_xor
@pytest.mark.parametrize("case", CORRECTNESS_CASES, ids=lambda case: case.id)
def test_bitwise_xor(case, candidate, native_reference, pytestconfig):
    check(
        OP_NAME,
        partial(make_inputs, case),
        candidate,
        native_reference,
        pytestconfig,
        source_count=2,
        assert_output=assert_bitwise_equal,
        check_call=check_bitwise_call,
    )


@pytest.mark.bitwise_xor
@pytest.mark.parametrize(
    "shape,dtype,offset",
    [((3, 5), "uint8", 1), ((2, 5, 3), "uint8", 0), ((3, 5), "float32", 1)],
)
def test_bitwise_xor_pitched_roi(
    shape, dtype, offset, candidate, native_reference, pytestconfig
):
    def build(device):
        dtype_type = getattr(torch, dtype)
        base = torch.arange(torch.Size(shape).numel(), device=device).view(shape)
        src = base.to(dtype_type)
        other = (base.flip(0) + 11).to(dtype_type)
        dst = torch.full_like(src, 79)
        views = tuple(x[:, offset : offset + 3] for x in (src, other, dst))
        if len(shape) == 2 and dtype == "uint8":
            mask = (base % 2).to(torch.uint8)[:, offset : offset + 3]
            views = (*views, mask)
        return views

    def compare_backing_storage(actual, expected):
        assert_bitwise_equal(actual._base, expected._base)

    check(
        OP_NAME,
        build,
        candidate,
        native_reference,
        pytestconfig,
        source_count=2,
        assert_output=compare_backing_storage,
        check_call=check_bitwise_call,
    )
