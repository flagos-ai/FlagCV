# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance cases for Python and C++ image operators."""

from copy import deepcopy
from importlib import import_module

from workloads._image_workload_utils import DEPTHS  # re-export native depth codes

__all__ = ["DEPTHS", "PROFILES", "cases"]

PROFILES = {
    "add": "array",
    "subtract": "array",
    "multiply": "array",
    "bitwise_and": "array",
    "bitwise_not": "array",
    "flip": "array",
    "resize": "linear_half",
    "cvt_color": "bgr2gray",
    "copy_make_border": "constant32",
    "warp_affine": "rotate10",
    "warp_perspective": "perspective",
    "remap": "dense_warp",
    "threshold": "binary",
    "find_contours": "rectangles_external",
    "in_range": "bgr_box",
    "gaussian_blur": "k3",
    "blob_from_images_with_params": "n4_resize_224",
}


def cases(op):
    """Return the same dtype-by-size matrix exported by the operator module."""
    if op not in PROFILES:
        raise ValueError(f"Unknown operator: {op}")
    return deepcopy(import_module("workloads." + op).TIMING_CASES)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--json-lines", action="store_true")
    options = parser.parse_args()
    items = [item for op in PROFILES for item in cases(op)]
    text = (
        "\n".join(json.dumps(item) for item in items)
        if options.json_lines
        else json.dumps(items, indent=2)
    )
    options.output.write_text(text + "\n")
