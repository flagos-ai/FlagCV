# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Image launch plans using the same SM90 tuning table as Python launches.

Public C++ entry points do not select tiles or carry device-specific settings.
The generic plans remain available when no measured configuration applies.
"""

from kernels.common._launch_policy import configuration

DEPTHS = {
    "8U": "uint8",
    "8S": "int8",
    "16U": "uint16",
    "16S": "int16",
    "32S": "int32",
    "16F": "float16",
    "32F": "float32",
    "64F": "float64",
}


def image_plan(request, facts):
    op = request["kernel"]
    if op not in (
        "resize",
        "threshold",
        "cvt_color",
        "copy_make_border",
        "warp_affine",
        "warp_perspective",
        "remap",
        "gaussian_blur",
    ):
        return None
    p = {v["name"]: v["value"] for v in request["params"] if v["type"] == "constexpr"}
    dtype = DEPTHS[request["images"][0]["depth"]]
    config = {}
    if op in ("resize", "warp_affine", "warp_perspective", "remap", "gaussian_blur"):
        h, w = (2 * p["OH"], 2 * p["OW"]) if op == "resize" else (p["H"], p["W"])
        if op == "resize":
            params = {
                "dsize": [p["OW"], p["OH"]],
                "interpolation": "nearest" if p["MODE"] else "linear",
            }
        elif op == "gaussian_blur":
            params = {"ksize": 3}
        else:
            params = {
                "interpolation": "linear",
                "border": "reflect101" if p["BORDER"] == 2 else "constant",
            }
        config = configuration(
            dict(op=op, shape=[h, w], channels=p["C"], dtype=dtype, params=params),
            request["target"],
        )
    block = config.get("block", 256)
    warps = min(config.get("num_warps", 4), facts["max_warps"])
    if op == "threshold":
        return (
            {"BLOCK": 256 if p["PACKED"] else 1024},
            warps,
            [{"product": ["N"], "block": 256 if p["PACKED"] else 1024}, 1, 1],
        )
    if op == "cvt_color":
        block = 256 if dtype == "float32" else 512
        return {"BLOCK": block}, warps, [{"product": ["COUNT"], "block": block}, 1, 1]
    if op == "copy_make_border":
        block = 1024
        return (
            {"BLOCK": block},
            warps,
            [
                {"product": ["OW", "C"], "block": block},
                {"product": ["OH"], "block": 1},
                1,
            ],
        )
    if op == "gaussian_blur":
        rows = 1 if dtype == "int16" else config.get("tile_y", 8)
        return (
            {"BLOCK": block, "ROWS": rows},
            warps,
            [
                {"product": ["W", "C"], "block": block},
                {"product": ["H"], "block": rows},
                1,
            ],
        )
    if op == "resize":
        variant = 0
        if (
            config.get("variant") == "half_rgb_pairs"
            and dtype == "float32"
            and p["C"] == 3
            and p["MODE"] == 0
        ):
            variant = 4 if config.get("coalesced") else (3 if p["OW"] % 2 == 0 else 0)
        elif config.get("variant") == "row_resize":
            variant = 1
        elif config.get("rgb") and p["C"] == 3:
            variant = 2
        rows = config.get("tile_y", 1)
        tuning = dict(
            BLOCK=block, VARIANT=variant, ROWS=rows, CG=config.get("cg", False)
        )
        if variant == 1:
            grid = [
                {"product": ["OW"], "block": block},
                {"product": ["OH"], "block": rows},
                1,
            ]
        else:
            grid = [
                {
                    "product": ["OW", "OH"] + (["C"] if variant == 0 else []),
                    "block": block * (2 if variant == 3 else 1),
                },
                1,
                1,
            ]
        return tuning, warps, grid
    variant = {
        "weighted_rgb": 1,
        "packed_rgb_neighbors": 2,
        "fixed_rgb": 3,
        "fixed_rgb_pair": 4,
        "vector_rgb": 5,
    }.get(config.get("variant"), 0)
    if p["C"] != 3 or dtype not in ("uint8", "uint16", "int16", "float32"):
        variant = 0
    # Packed neighbor loads reinterpret the input as 32/64-bit words. A dense
    # image may still start at a non-word-aligned offset in a caller's buffer.
    if variant == 2 and not request["images"][0].get("aligned16"):
        variant = 0
    if (
        op == "remap"
        and p["C"] == 3
        and dtype == "uint8"
        and config.get("packed")
        and all(image.get("aligned16") for image in request["images"][:2])
        and (p["H"] * p["W"] * 3) % 4 == 0
        and (p["OH"] * p["OW"] * 3) % 4 == 0
    ):
        variant = 6
    elif not variant and config.get("rgb") and p["C"] == 3:
        variant = 7
    tw, th = config.get("tile_x", 32), config.get("tile_y", 4)
    tuning = dict(
        BLOCK=block,
        VARIANT=variant,
        TW=tw,
        TH=th,
        GROUP=config.get("group", 1),
        CG=config.get("cg", False),
    )
    if op == "warp_perspective":
        tuning["FAST_DIV"] = config.get("fast_div", False)
    grid = (
        [{"product": ["OW"], "block": tw}, {"product": ["OH"], "block": th}, 1]
        if variant
        else [{"product": ["OH", "OW", "C"], "block": block}, 1, 1]
    )
    if variant in (6, 7):
        grid = [{"product": ["OH", "OW"], "block": block}, 1, 1]
    return tuning, warps, grid
