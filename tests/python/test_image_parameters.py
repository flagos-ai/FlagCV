# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Image parameter boundaries beyond the representative workloads."""

from copy import deepcopy

import pytest

from reference.opencv import ImageReference
from tests.python.common.image_correctness import check_image, compare_output
from workloads.image_cases import cases


@pytest.mark.threshold
@pytest.mark.parametrize("mode", ["binary", "trunc"])
def test_threshold_float64_scalars(candidate, pytestconfig, mode):
    import torch

    case = deepcopy(cases("threshold")[0])
    case.update(dtype="float64", channels=1, shape=[1, 4])
    case["params"].update(mode=mode, thresh=0.5000000001, maxval=100000000.25)
    src = torch.tensor(
        [[0.50000000005, 0.50000000015, -1, 1]],
        dtype=torch.float64,
        device=pytestconfig.getoption("device"),
    )
    dst = torch.empty_like(src)
    if candidate.source == "dummy":
        state = pytestconfig._evaluation
        state.run_probe(candidate, lambda: (src, dst, case), state.active)
        return
    with ImageReference(case, src) as ref:
        ref.run()
        assert candidate(src, dst, case) is dst
        compare_output(ref, dst)


@pytest.mark.copy_make_border
@pytest.mark.parametrize(
    "dtype",
    ["uint8", "int8", "uint16", "int16", "int32", "float16", "float32", "float64"],
)
@pytest.mark.parametrize("values", [[2.5, 1.75, -1.75, 0], [300, 70000, -40000, 0]])
def test_border_scalars(candidate, pytestconfig, dtype, values):
    case = deepcopy(cases("copy_make_border")[0])
    case.update(dtype=dtype, shape=[5, 7])
    case["params"].update(top=2, bottom=1, left=3, right=1, value=values)
    # Keep the floating-point cases finite at their source depth.
    if dtype == "float16":
        case["params"]["value"] = [min(v, 60000) for v in values]
    check_image(case, candidate, pytestconfig)


@pytest.mark.blob_from_images_with_params
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int16", "float32", "float64"])
@pytest.mark.parametrize("values", [[2.5, 1.75, -1.75, 0], [300, 70000, -40000, 0]])
def test_letterbox_scalars(candidate, pytestconfig, dtype, values):
    case = deepcopy(cases("blob_from_images_with_params")[0])
    case.update(dtype=dtype, shape=[4, 8])
    case["params"].update(
        batch=1,
        dsize=[8, 8],
        padding="letterbox",
        value=values,
        scale=[1.0] * 4,
        mean=[0.0] * 4,
    )
    check_image(case, candidate, pytestconfig)


@pytest.mark.warp_perspective
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32"])
@pytest.mark.parametrize(
    "matrix",
    [
        [1.0, 0.0, -0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.5, 0.0, 1.0, -0.5, 0.0, 0.0, 1.0],
        [16.0, 0.0, 8.0, 0.0, 16.0, -8.0, 0.0, 0.0, 16.0],
        [1.0, 0.0, 2**-40, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    ],
    ids=["identity", "half_pixel", "scaled_denominator", "tiny_coefficient"],
)
def test_perspective_arithmetic_domains(candidate, pytestconfig, dtype, matrix):
    case = deepcopy(cases("warp_perspective")[0])
    case["dtype"] = dtype
    case["params"]["matrix"] = matrix
    check_image(case, candidate, pytestconfig)


@pytest.mark.warp_perspective
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32"])
def test_perspective_partial_tile(candidate, pytestconfig, dtype):
    case = deepcopy(cases("warp_perspective")[0])
    case.update(dtype=dtype, shape=[4, 3])
    # Valid pixels have a normal denominator; inactive lanes at y=8 do not.
    case["params"].update(
        border="reflect101",
        matrix=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.125, 1.0],
    )
    check_image(case, candidate, pytestconfig)
