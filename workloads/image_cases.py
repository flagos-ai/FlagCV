# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance cases for Python and C++ image operators."""

from copy import deepcopy
from importlib import import_module

from workloads._image_workload_utils import SHAPES, case as image_case
from workloads._inputs import POINTWISE_OPS

DEPTHS = {
    "uint8": 0,
    "int8": 1,
    "uint16": 2,
    "int16": 3,
    "int32": 4,
    "float32": 5,
    "float64": 6,
    "float16": 7,
}
PROFILES = {
    **dict.fromkeys(POINTWISE_OPS, "array"),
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
COMMON_DEPTHS = ("uint8", "uint16", "int16", "float32", "float64")


def cases(op):
    """Use one representative mode per depth, across the four shared image sizes."""
    if op in POINTWISE_OPS:
        dtypes = ("uint8",) if op.startswith("bitwise") else ("uint8", "float32")
        modes = (0, 1, -1) if op == "flip" else (None,)
        result = []
        for dtype in dtypes:
            for height, width in SHAPES:
                for mode in modes:
                    profile = f"flip{mode}" if mode is not None else "array"
                    item = image_case(
                        op, profile, (height, width), dtype, channels=1,
                        **({"flip_code": mode} if mode is not None else {}),
                    )
                    item["case_id"] = f"{op}/{profile}/{height}x{width}/{dtype}"
                    item["input_pattern"] = "xorshift32_seed991"
                    result.append(item)
        return tuple(result)
    if op not in PROFILES:
        raise ValueError(f"Unknown operator: {op}")
    supported = {
        "resize": tuple(DEPTHS),
        "copy_make_border": tuple(DEPTHS),
        "in_range": tuple(d for d in DEPTHS if d != "float16"),
        "cvt_color": ("uint8", "uint16", "float32"),
        "find_contours": ("uint8",),
    }.get(op, COMMON_DEPTHS)
    templates = import_module("workloads." + op).TIMING_CASES
    result = []
    for dtype in supported:
        profile = (
            "nearest_half"
            if op == "resize" and dtype not in COMMON_DEPTHS
            else PROFILES[op]
        )
        for height, width in SHAPES:
            choices = [c for c in templates if c["profile"] == profile]
            template = next(
                (c for c in choices if c["shape"] == [height, width]), choices[0]
            )
            item = deepcopy(template)
            item.update(
                dtype=dtype,
                shape=[height, width],
                case_id=f"{op}/{profile}/{height}x{width}/{dtype}",
            )
            if dtype.startswith("float") and op == "threshold":
                item["params"].update(thresh=0.5, maxval=1.0)
            if dtype.startswith("float") and op == "in_range":
                item["params"].update(
                    lower=[0.15, 0.25, 0.35, 0], upper=[0.8, 0.85, 0.9, 0]
                )
            item["input_pattern"] = (
                "rectangles" if op == "find_contours" else "xorshift32_seed991"
            )
            result.append(item)
    return tuple(result)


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
