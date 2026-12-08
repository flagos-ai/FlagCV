# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU checks for Python image tests and benchmark prechecks."""

from reference.opencv import ImageReference
from tests.python.common.tolerance import MAX_ABSOLUTE_ERROR
from tests.python.common.contours import compare_contours
from workloads._image_inputs import case_tensors, make_case_inputs


def compare_output(reference, dst):
    import torch

    if hasattr(dst, "counts"):
        return compare_contours(reference, dst)
    expected = reference.output(dst)
    actual = dst.cpu()
    op = getattr(reference, "op", None)
    if op in ("bitwise_and", "bitwise_not", "flip"):
        assert torch.equal(
            actual.view(torch.uint8), expected.view(torch.uint8)
        ), "Output bits differ"
    elif actual.is_floating_point():
        assert torch.isfinite(actual).all(), "Non-finite candidate output"
        error = (actual.double() - expected.double()).abs().max().item()
        assert (
            error < MAX_ABSOLUTE_ERROR
        ), f"Maximum absolute error {error} exceeds tolerance"
    else:
        assert torch.equal(actual, expected), "Integer output differs from OpenCV CPU"


def check_image(case, candidate, config, native_reference=None):
    def build():
        return make_case_inputs(case, config.getoption("device"))

    if candidate.source == "dummy":
        config._evaluation.run_probe(candidate, build, config._evaluation.active)
        return
    args = build()
    validate_image(
        case, candidate, args, native_reference=native_reference,
        reference_args=build() if native_reference is not None else None,
    )


def validate_image(case, candidate, args, *, native_reference=None, reference_args=None):
    """Check one invocation before correctness reporting or performance timing."""
    import torch

    source, dst, second, maps = case_tensors(case, args)
    inputs = [source, *maps] + ([second] if second is not None else [])
    snapshots = [value.clone() for value in inputs]
    with ImageReference(case, source, maps, second=second) as ref:
        ref.run()
        if isinstance(dst, torch.Tensor):
            if dst.is_floating_point():
                dst.fill_(float("nan"))
            else:
                dst.view(torch.uint8).copy_(
                    ref.output(dst).view(torch.uint8).to(dst.device).bitwise_not()
                )
        assert candidate(*args) is dst, "Candidate must return its destination"
        compare_output(ref, dst)
        if native_reference is not None:
            native_reference(*reference_args)
            compare_output(ref, case_tensors(case, reference_args)[1])
        for source, snapshot in zip(inputs, snapshots):
            assert torch.equal(
                source.view(torch.uint8), snapshot.view(torch.uint8)
            ), "Candidate changed an input"
