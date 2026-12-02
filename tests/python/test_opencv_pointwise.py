# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the unified OpenCV tensor bridges without invoking any benchmark timer."""

import pytest

from baseline.opencv import prepare
from reference import get_reference
from tests.python.common.tolerance import assert_bitwise_equal
from workloads._inputs import POINTWISE_OPS, pointwise_case
from workloads._image_inputs import make_case_inputs
from workloads.image_cases import cases


@pytest.mark.parametrize(
    "op,case",
    [
        (op, case)
        for op in POINTWISE_OPS
        for case in cases(op)
    ],
)
def test_live_baseline_matches_cpu_reference(op, case):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA and the OpenCV baseline library")
    inputs = make_case_inputs(case, "cuda")
    spec, sources, dst = pointwise_case(op, inputs)
    snapshots = [source.clone() for source in sources]
    expected = torch.empty_like(dst)
    extra = inputs[len(sources) + 1 :]
    assert get_reference(op, "cuda")(*sources, expected, *extra) is expected
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        baseline = prepare(op, inputs)
        try:
            assert baseline.selection["backend"] == "cuda"
            assert baseline.selection["case_id"] == spec["case_id"]
            for _ in range(2):
                dst.zero_()
                assert baseline(*inputs) is dst
                stream.synchronize()
                if dst.is_floating_point() and op != "flip":
                    assert (dst.double() - expected.double()).abs().max().item() < 1e-4
                else:
                    assert_bitwise_equal(dst, expected)
            for source, snapshot in zip(sources, snapshots):
                assert_bitwise_equal(source, snapshot)
        finally:
            baseline.close()
        with pytest.raises(RuntimeError, match="closed"):
            baseline(*inputs)


def test_flip_reference_preserves_nan_payload_and_signed_zero():
    import torch

    bits = torch.tensor([[0x7FC00001, -2147483648, 0, 0x7F800000]], dtype=torch.int32)
    src = bits.view(torch.float32)
    dst = torch.empty_like(src)
    get_reference("flip", "cpu")(src, dst, -1)
    assert_bitwise_equal(dst, bits.flip([1]).view(torch.float32))
