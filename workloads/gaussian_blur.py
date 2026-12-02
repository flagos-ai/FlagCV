# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional gaussian_blur benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "gaussian_blur"
TIMING_CASES = tuple(
    case(
        OP_NAME,
        profile,
        shape,
        dtype,
        channels,
        ksize=ksize,
        sigma=sigma,
        border="reflect101",
    )
    for shape in SHAPES
    for profile, dtype, channels, ksize, sigma in (
        ("k3", "uint8", 3, 3, 0.8),
        ("k7", "uint8", 3, 7, 1.5),
        ("k7_f32", "float32", 1, 7, 1.5),
    )
)
