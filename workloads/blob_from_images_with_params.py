# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional blob_from_images_with_params benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "blob_from_images_with_params"
TIMING_CASES = tuple(
    case(
        OP_NAME,
        f"n{batch}_{padding}_{size}",
        shape,
        batch=batch,
        dsize=[size, size],
        padding=padding,
        interpolation="linear",
        swap_rb=True,
        scale=[1.0 / 255] * 4,
        mean=[0.0] * 4,
        value=[114.0] * 4,
        output_dtype="float32",
        output_layout="NCHW",
    )
    for shape in ((480, 640), (1080, 1920))
    for batch in (1, 4, 8)
    for padding, size in (("resize", 224), ("letterbox", 640))
)
