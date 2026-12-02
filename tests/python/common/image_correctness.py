# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU checks for Python image tests and benchmark prechecks."""

from reference.opencv import ImageReference
from tests.python.common.contours import compare_contours
from workloads._image_inputs import case_tensors, make_case_inputs


def compare_output(reference, dst):
    import torch

    if hasattr(dst, "counts"):
        return compare_contours(reference, dst)
    expected = reference.output(dst)
    actual = dst.cpu()
    if actual.is_floating_point():
        assert torch.isfinite(actual).all(), "Non-finite candidate output"
        error = (actual.double() - expected.double()).abs().max().item()
        assert error < 1e-4, f"Maximum absolute error {error} exceeds tolerance"
    else:
        assert torch.equal(actual, expected), "Integer output differs from OpenCV CPU"


def check_image(case, candidate, config, native_reference=None):
    import torch

    def build():
        return make_case_inputs(case, config.getoption("device"))

    if candidate.source == "dummy":
        config._evaluation.run_probe(candidate, build, config._evaluation.active)
        return
    args = build()
    source, dst, second, maps = case_tensors(case, args)
    inputs = (source, *maps) if second is None else (source, second)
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
            native_args = list(build())
            native_reference(*native_args)
            compare_output(ref, case_tensors(case, native_args)[1])
        for source, snapshot in zip(inputs, snapshots):
            assert torch.equal(source, snapshot), "Candidate changed an input"
