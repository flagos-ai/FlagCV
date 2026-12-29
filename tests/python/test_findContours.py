# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.python.common.correctness import check
from reference.opencv._extended import check_contours
from workloads.extended import cases, make_inputs


@pytest.mark.findContours
@pytest.mark.parametrize(
    "case", [case for case in cases("findContours") if case[2:4] == (32, 32)]
)
def test_findContours(case, candidate, native_reference, pytestconfig):
    def compare(actual, expected):
        check_contours(actual, expected, case[2:4])

    check(
        "findContours",
        lambda device: make_inputs(case, device),
        candidate,
        native_reference,
        pytestconfig,
        source_count=1,
        assert_output=compare,
    )


@pytest.mark.findContours
@pytest.mark.parametrize("tree", [False, True])
@pytest.mark.parametrize("pattern", ["random", "dense", "empty"])
def test_contour_patterns(tree, pattern, candidate, native_reference, pytestconfig):
    shape = 33, 65
    case = "findContours", "uint8", *shape, tree

    def build(device):
        import torch

        src, dst, option = make_inputs(case, device)
        src.zero_()
        if pattern == "random":
            generator = torch.Generator().manual_seed(421)
            src.copy_((torch.rand(shape, generator=generator) < 0.25).to(torch.uint8))
        elif pattern == "dense":
            src[::2, ::2] = 255
        return src, dst, option

    def compare(actual, expected):
        check_contours(actual, expected, shape)

    check("findContours", build, candidate, native_reference, pytestconfig,
          source_count=1, assert_output=compare)


def test_trace_budget_reports_failure(pytestconfig):
    torch = pytest.importorskip("torch")
    triton = pytest.importorskip("triton")
    device = pytestconfig.getoption("device")
    if not str(device).startswith("cuda") or not pytestconfig.getoption("builtin"):
        pytest.skip("trace budget test requires the built-in GPU kernel")

    from kernels.common.find_contours import _contour_trace, contour_candidates
    from workloads.extended import contour_views

    @triton.jit
    def trace_with_no_budget(labels, masks, meta, points, offsets, hierarchy, counts):
        _contour_trace(labels, masks, meta, points, offsets, hierarchy, counts,
                       5, 1, 1, True, 8, 0)

    # The first pixel emits an isolated contour, then the second contour runs
    # out of trace steps. The previously emitted contour becomes invalid too.
    src = torch.tensor([1, 0, 1, 1, 0], dtype=torch.uint8, device=device)
    labels = torch.empty(5, dtype=torch.int32, device=device)
    masks = torch.empty(1, dtype=torch.int32, device=device)
    meta = torch.empty(4 * 7, dtype=torch.int32, device=device)
    packed = torch.full((28 * 5 + 5,), -1, dtype=torch.int32, device=device)
    points, offsets, hierarchy, counts = contour_views(packed, 1, 5)
    contour_candidates[(1,)](src, labels, masks, 5, 1, 1, MASK_BLOCK=8)
    trace_with_no_budget[(1,)](labels, masks, meta, points, offsets, hierarchy, counts)
    assert counts.tolist() == [0, 0, 1, 0]
    assert offsets[0].item() == 0
    with pytest.raises(AssertionError, match="tracing reported failure"):
        check_contours(packed, torch.zeros_like(packed), (1, 5))
