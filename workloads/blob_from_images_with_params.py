# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for blob_from_images_with_params."""

from ._image_workload_utils import COMMON_DEPTHS, case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "blob_from_images_with_params"
DTYPES = COMMON_DEPTHS


def profiles(shape, dtype):
    return (
        case(
            OP_NAME,
            "n4_resize_224",
            shape,
            dtype,
            batch=4,
            dsize=[224, 224],
            padding="resize",
            interpolation="linear",
            swap_rb=True,
            scale=[1.0 / 255] * 4,
            mean=[0.0] * 4,
            value=[114.0] * 4,
            output_dtype="float32",
            output_layout="NCHW",
        ),
    )


TIMING_CASES = matrix(DTYPES, profiles)
