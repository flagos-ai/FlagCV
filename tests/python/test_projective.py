# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Installed or in-tree Triton geometry kernels against native OpenCV CPU."""

import pytest

from tests.python.common.projective import (
    constants,
    cv_result,
    inverse_coefficients,
    kernel_module,
    native_candidate,
    output_check,
)
from workloads.projective import GENERAL, POLE, VALUES, geometry_inputs, map_inputs


@pytest.fixture(scope="session")
def device_geometry():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    cv2 = pytest.importorskip("cv2")
    if not torch.cuda.is_available():
        pytest.skip("geometry tests require a CUDA-shaped GPU runtime")
    if not cv2.__version__.startswith("5."):
        pytest.skip("geometry reference requires OpenCV 5")
    return kernel_module()


def representative_cases():
    depths = ("uint8", "uint16", "float32")
    channels = (1, 3, 4)
    for inter in range(4):
        layouts = 5 if inter == 0 else 4
        for border in range(6):
            # Cover every interpolation/border pair and rotate the other axes.
            depth = depths[(border + inter) % len(depths)]
            count = channels[(border + border // len(depths) + inter) % len(channels)]
            flag = bool(border % 2)
            yield depth, count, inter, border, flag, -1
            yield depth, count, inter, border, not flag, border % layouts


@pytest.mark.parametrize(
    "depth,channels,inter,border,flag,layout", list(representative_cases())
)
def test_geometry(device_geometry, depth, channels, inter, border, flag, layout):
    import numpy as np
    import torch

    src_host, dst_host = geometry_inputs(
        (21, 42, channels), (15, 145, channels), depth, 294
    )
    src = src_host[2:19, 3:34]
    dst = dst_host[2:13, 5:136]
    if layout < 0:
        matrix = GENERAL
        maps, fmt = (), 0
    else:
        matrix = None
        maps, fmt = map_inputs(*dst.shape[:2], flag, layout)
    expected = cv_result(src, dst, inter, border, flag, matrix, maps)
    s = torch.from_numpy(src_host).cuda()
    t = torch.from_numpy(dst_host).cuda()
    padded_maps = []
    for array in maps:
        h, w = array.shape[:2]
        staging = np.pad(array, ((2, 1), (3, 2)) + ((0, 0),) * (array.ndim - 2))
        padded_maps.append((staging, torch.from_numpy(staging).cuda(), h, w))
    with torch.cuda.stream(
        torch.cuda.Stream() if flag else torch.cuda.default_stream()
    ):
        coefficients = (
            None if matrix is None else matrix if flag else inverse_coefficients(matrix)
        )
        call = native_candidate(
            device_geometry,
            s[2:19, 3:34],
            t[2:13, 5:136],
            inter,
            border,
            flag,
            coefficients,
            tuple(a[2 : 2 + h, 3 : 3 + w] for _, a, h, w in padded_maps),
            fmt,
            constants(src.dtype, VALUES),
        )
        torch.cuda.synchronize()
        call()
    torch.cuda.synchronize()
    got = t.cpu().numpy()
    output_check(got[2:13, 5:136], expected, bitwise=inter == 0)
    got[2:13, 5:136] = dst
    np.testing.assert_array_equal(got.view("uint8"), dst_host.view("uint8"))
    np.testing.assert_array_equal(s.cpu().numpy().view("uint8"), src_host.view("uint8"))
    for reference, array, _, _ in padded_maps:
        np.testing.assert_array_equal(
            array.cpu().numpy().view("uint8"), reference.view("uint8")
        )


@pytest.mark.parametrize("mode", (0, 1, 2))
@pytest.mark.parametrize("border", (0, 1, 3, 5))
@pytest.mark.parametrize("constant", (-4.0, -4.000000476837158203125, -4.000000000001))
def test_projection_pole(device_geometry, mode, border, constant):
    import numpy as np
    import torch

    src, initial = geometry_inputs((17, 31, 1), (13, 17, 1), "uint16", 19456)
    matrix = (*POLE[:8], constant)
    expected = cv_result(src, initial, mode, border, True, matrix)
    s = torch.from_numpy(src).cuda()
    d = torch.from_numpy(initial).cuda()
    native_candidate(
        device_geometry,
        s,
        d,
        mode,
        border,
        True,
        matrix,
        values=constants(np.dtype("uint16"), VALUES),
    )()
    output_check(d.cpu().numpy(), expected)


@pytest.mark.parametrize("border", (0, 5))
@pytest.mark.parametrize("pixel", (float("nan"), float("inf"), -float("inf")))
@pytest.mark.parametrize("width,coordinate", ((1, -2.5), (4, -3.5)))
@pytest.mark.parametrize("remap", (False, True))
def test_cubic_nonfinite(device_geometry, border, pixel, width, coordinate, remap):
    import numpy as np
    import torch

    src = np.full((1, 1, 1), pixel, np.float32)
    initial = np.full((1, width, 1), -0.0 if border == 5 else 13.0, np.float32)
    mapping = np.zeros((1, width, 2), np.float32)
    mapping[..., 0] = coordinate
    matrix = (0.0, 0.0, coordinate, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    maps = (mapping,) if remap else ()
    reference = cv_result(
        src,
        initial,
        2,
        border,
        not remap,
        None if remap else matrix,
        maps,
        (7.0, 0.0, 0.0, 0.0),
    )
    s = torch.from_numpy(src).cuda()
    dst = torch.from_numpy(initial).cuda()
    native_candidate(
        device_geometry,
        s,
        dst,
        2,
        border,
        not remap,
        None if remap else matrix,
        tuple(torch.from_numpy(a).cuda() for a in maps),
        values=(7.0, 0.0, 0.0, 0.0),
    )()
    # The single cubic sample computes a NaN. The outside group retains -0.0.
    untouched = border == 5 and width == 4
    if untouched:
        np.testing.assert_array_equal(reference.view("uint8"), initial.view("uint8"))
    elif border == 5:
        assert np.isnan(reference).all()
    output_check(dst.cpu().numpy(), reference, bitwise=untouched)


def test_cubic_transparent_group_inlier(device_geometry):
    import numpy as np
    import torch

    src = np.ones((8, 8, 1), np.float32)
    initial = np.array([float("inf"), 10.0, 11.0, 12.0], np.float32).reshape(1, 4, 1)
    for x in (-0.5, 2.5):
        coords = np.array([[[x, 2.5], [2.5, 2.5], [3.5, 2.5], [4.5, 2.5]]], np.float32)
        reference = cv_result(src, initial, 2, 5, False, maps=(coords,))
        s = torch.from_numpy(src).cuda()
        dst = torch.from_numpy(initial).cuda()
        native_candidate(
            device_geometry,
            s,
            dst,
            2,
            5,
            False,
            maps=(torch.from_numpy(coords).cuda(),),
        )()
        output_check(dst.cpu().numpy(), reference)


@pytest.mark.parametrize("width", (2147450881, 2147483519))
def test_perspective_rectangular_grid_overflow(device_geometry, width):
    import numpy as np
    import torch
    import triton
    import triton.language as tl

    column = device_geometry._perspective_column

    @triton.jit
    def probe(indices, result, width: tl.constexpr, BLOCK: tl.constexpr):
        lane = tl.arange(0, BLOCK)
        candidate = tl.load(indices + lane)
        safe, valid = column(candidate, width, 128)
        tl.store(result + lane, tl.where(valid, safe * 128, -1))

    # The reproduced split-grid width and the largest accepted C1 extent.
    last = (width - 1) // 128
    indices = torch.tensor(
        [0, last, last + 1, 16777216], dtype=torch.int32, device="cuda"
    )
    result = torch.empty_like(indices)
    probe[(1,)](indices, result, width, 4)
    np.testing.assert_array_equal(result.cpu().numpy(), [0, last * 128, -1, -1])
