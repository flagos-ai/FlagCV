# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the unified OpenCV tensor bridges without invoking any benchmark timer."""

import pytest

from baseline.opencv import ImageBaseline
from reference import get_reference
from tests.python.common.tolerance import assert_bitwise_equal
from workloads._inputs import POINTWISE_OPS, pointwise_case
from workloads._image_inputs import make_case_inputs
from workloads.image_cases import cases


@pytest.mark.parametrize(
    "op,case",
    [(op, case) for op in POINTWISE_OPS for case in cases(op)],
)
def test_live_baseline_selection_and_results(op, case, opencv_baseline_stream):
    import torch

    inputs = make_case_inputs(case, "cuda")
    spec, sources, dst = pointwise_case(op, inputs)
    snapshots = [source.clone() for source in sources]
    expected = torch.empty_like(dst)
    extra = inputs[len(sources) + 1 :]
    assert get_reference(op, "cuda")(*sources, expected, *extra) is expected
    stream = opencv_baseline_stream
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with ImageBaseline(
            spec, sources[0], second=sources[1] if len(sources) == 2 else None
        ) as baseline:
            decision = baseline.select_backend(stream.cuda_stream)
            assert decision["case_id"] == spec["case_id"]
            if (
                decision["backend"] == "cuda"
                and op == "multiply"
                and case["dtype"] == "uint16"
                and decision["opencv_version"] == "5.0.0"
            ):
                # OpenCV 5 CUDA converts the float product through signed int32:
                # overflow becomes INT_MIN then saturates to zero. This checks
                # baseline behavior, NOT the Triton correctness requirement.
                product = (sources[0].float() * sources[1].float()).round()
                expected = torch.where(
                    product >= 2147483648, 0, product.clamp(0, 65535)
                ).to(torch.uint16)
            expected = expected.cpu()
            for _ in range(2):
                baseline.run(stream.cuda_stream)
                stream.synchronize()
                actual = baseline.output(dst)
                if dst.is_floating_point() and op not in (
                    "flip", "bitwise_and", "bitwise_not"
                ):
                    assert (actual.double() - expected.double()).abs().max().item() < 1e-4
                else:
                    assert_bitwise_equal(actual, expected)
            for source, snapshot in zip(sources, snapshots):
                assert_bitwise_equal(source, snapshot)
        assert baseline.context is None


def test_flip_reference_preserves_nan_payload_and_signed_zero():
    import torch

    bits = torch.tensor([[0x7FC00001, -2147483648, 0, 0x7F800000]], dtype=torch.int32)
    src = bits.view(torch.float32)
    dst = torch.empty_like(src)
    get_reference("flip", "cpu")(src, dst, -1)
    assert_bitwise_equal(dst, bits.flip([1]).view(torch.float32))
