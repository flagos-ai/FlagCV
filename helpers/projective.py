# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reference images and Triton launches for projective validation."""

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
GENERAL = (1.08, 0.043, -1.49, -0.02, 0.93, -0.51, 0.002, -0.003, 1.0)
POLE = (0.3, 0.0, -1.0, 0.1, 0.3, 0.0, 1.0, 0.0, -4.0)
VALUES = (2.5, -1.25, 123.0, 9.0)
CV_BORDERS = (0, 1, 2, 3, 4, 5)


def kernel_module():
    root = Path(
        os.getenv("FLAGCV_PROJECTIVE_KERNELS", Path(__file__).parents[1] / "kernels")
    )
    spec = importlib.util.spec_from_file_location(
        "flagcv_projective", root / "common/projective.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inverse_coefficients(matrix):
    import cv2
    import numpy as np

    _, inverse = cv2.invert(
        np.array(matrix, dtype=np.float64).reshape(3, 3), cv2.DECOMP_LU
    )
    return tuple(inverse.flat)


def constants(dtype, values):
    import numpy as np

    if dtype.kind == "f":
        return values
    return tuple(
        (
            float(np.clip(round(v), 0, np.iinfo(dtype).max))
            if round(v) <= 2147483647
            else 0.0
        )
        for v in values
    )


def cv_result(
    src, initial, interpolation, border, flag, matrix=None, maps=(), values=VALUES
):
    import cv2
    import numpy as np

    dst = initial.copy()
    mode = (cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA)[
        interpolation
    ]
    if matrix is not None:
        transform = np.array(matrix, dtype=np.float64).reshape(3, 3)
        cv2.warpPerspective(
            src,
            transform,
            (dst.shape[1], dst.shape[0]),
            dst=dst,
            flags=mode | (cv2.WARP_INVERSE_MAP if flag else 0),
            borderMode=CV_BORDERS[border],
            borderValue=values,
            hint=cv2.ALGO_HINT_ACCURATE,
        )
    else:
        cv2.remap(
            src,
            maps[0],
            maps[1] if len(maps) == 2 else None,
            mode | (cv2.WARP_RELATIVE_MAP if flag else 0),
            dst=dst,
            borderMode=CV_BORDERS[border],
            borderValue=values,
            hint=cv2.ALGO_HINT_ACCURATE,
        )
    return dst


@lru_cache(maxsize=None)
def provider_config(interpolation, border, channels, layout, dtype):
    import torch

    data = os.getenv("FLAGCV_PROJECTIVE_DATA")
    if data:
        sys.path.insert(0, str(Path(data) / "compiler"))
    else:
        sys.path.insert(0, str(Path(__file__).parents[1] / "compiler"))
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if torch.version.hip:
        arch = props.gcnArchName.split(":")[0]
        backend = "hygon" if arch in ("gfx936", "gfx938") else "amd"
        target = f"hip:{arch}:{props.warp_size}"
    else:
        backend = "nvidia"
        target = f"cuda:{props.major}{props.minor}:32"
    args = dict(
        INTER=1 if interpolation == 3 else interpolation, BORDER=border, CN=channels
    )
    if layout >= 0:
        args["LAYOUT"] = layout
    request = dict(
        backend=backend,
        target=target,
        kernel="warp_perspective" if layout < 0 else "remap",
        params=[
            dict(name=name, value=value, type="constexpr")
            for name, value in args.items()
        ],
    )
    request["plan"] = request["kernel"]
    request["from_platform_registry"] = False
    request["images"] = [
        {
            "channels": channels,
            "depth": {torch.uint8: "8U", torch.uint16: "16U", torch.float32: "32F"}[
                dtype
            ],
        }
    ]
    root = Path(data) if data else Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location(
        "flagcv_test_provider", root / "backends" / backend / "compiler.py"
    )
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)
    tuning, warps, _ = provider.kernel_config(request)
    return (
        tuning["BLOCK"],
        warps,
        tuning["COL_GRID_LIMIT"],
        tuning["PACK_C4"],
        tuning.get("FAST_INTERIOR", False),
    )


def native_candidate(
    module,
    src,
    dst,
    interpolation,
    border,
    flag,
    coefficients=None,
    maps=(),
    layout=0,
    values=VALUES,
    block=None,
    warps=None,
    vector_c4=False,
    configure=provider_config,
):
    import triton

    height, width = dst.shape[:2]
    planned_block, planned_warps, limit, pack_c4, fast_interior = configure(
        interpolation,
        border,
        src.shape[2],
        -1 if coefficients is not None else layout,
        src.dtype,
    )
    block = planned_block if block is None else block
    warps = planned_warps if warps is None else warps
    common = (*src.shape[:2], height, width, src.stride(0), dst.stride(0), *values)
    constexprs = dict(
        CN=src.shape[2],
        INTER=1 if interpolation == 3 else interpolation,
        BORDER=border,
        BLOCK=block,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    columns = triton.cdiv(width, block)
    constexprs["COL_GRID_LIMIT"] = limit
    constexprs["PACK_C4"] = (
        pack_c4 and block == planned_block and warps == planned_warps
    )
    grid = (
        (height, min(columns, limit), triton.cdiv(columns, limit))
        if limit
        else (height, columns, 1)
    )
    if coefficients is not None:
        if vector_c4:
            constexprs["VECTOR_C4"] = True
        return lambda: module.perspective_kernel[grid](
            src, dst, *coefficients, *common, **constexprs
        )
    first, second = maps if len(maps) == 2 else (maps[0], maps[0])
    return lambda: module.remap_kernel[grid](
        src,
        dst,
        first,
        second,
        first.stride(0),
        second.stride(0),
        *common,
        LAYOUT=layout,
        RELATIVE=flag,
        FAST_INTERIOR=fast_interior,
        **constexprs,
    )


def geometry_inputs(src_shape, dst_shape, depth, seed):
    import numpy as np

    rng = np.random.default_rng(seed)

    def image(shape):
        if depth == "float32":
            return rng.uniform(-2.0, 2.0, shape).astype(depth)
        return rng.integers(0, 256 if depth == "uint8" else 65536, shape, dtype=depth)

    return image(src_shape), image(dst_shape)


def map_inputs(height, width, relative, layout, x_values=None, y_values=None):
    import cv2
    import numpy as np

    y, x = np.mgrid[:height, :width]
    u = (x * 23 + y * 9) % 337 / 10 - 1.11 if x_values is None else x_values
    v = (x * 5 + y * 63) % 191 / 10 - 1.11 if y_values is None else y_values
    xy = np.stack((u - x if relative else u, v - y if relative else v), axis=-1).astype(
        "float32"
    )
    if layout == 0:
        return (xy,), 0
    if layout == 1:
        return (np.ascontiguousarray(xy[..., 0]), np.ascontiguousarray(xy[..., 1])), 1
    integer, frac = cv2.convertMaps(
        xy, None, cv2.CV_16SC2, nninterpolation=(layout == 4)
    )
    if layout == 4:
        return (integer,), 3
    if layout == 3:
        frac = frac.view("int16")
    return (integer, frac), 2


def output_check(actual, expected, *, bitwise=False):
    from helpers.tolerance import array_matches

    assert array_matches(
        actual, expected, bitwise=bitwise
    ), "geometry output differs from the CPU reference"
