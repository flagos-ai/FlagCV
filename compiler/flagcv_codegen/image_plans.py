# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Image launch plans using the same SM90 tuning table as Python launches.

Public C++ entry points do not select tiles or carry device-specific settings.
The generic plans remain available when no measured configuration applies.
"""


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
    from kernels.common._launch_policy import configuration, default_configuration

    op = request["plan"]
    p = {v["name"]: v["value"] for v in request["params"] if v["type"] == "constexpr"}
    dtype = DEPTHS[request["images"][0]["depth"]]
    config = default_configuration(op, dtype, request["target"])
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
        block = 256 if p["PACKED"] else config.get("block", 1024)
        return {"BLOCK": block}, warps, [{"product": ["N"], "block": block}, 1, 1]
    if op == "cvt_color":
        block = 256 if dtype == "float32" else 512
        return {"BLOCK": block}, warps, [{"product": ["COUNT"], "block": block}, 1, 1]
    if op == "copy_make_border":
        hints = {v["name"]: v.get("div16", False) for v in request["params"]}
        flat = (
            config.get("variant") == "flat_border"
            and not p["REFLECT"]
            and p["UNIFORM"]
            and all(hints.get(n) for n in ("W", "OW", "left"))
        )
        if flat:
            vector = config["v"]
            return (
                dict(BLOCK=block, FLAT=True, VECTOR=vector),
                warps,
                [{"product": ["OH", "OW", "C"], "block": block * vector}, 1, 1],
            )
        block, warps = 1024, min(4, facts["max_warps"])
        return (
            {"BLOCK": block, "FLAT": False, "VECTOR": 1},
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
    load = config.get("linear_rgb")
    if load and p["C"] == 3 and p["H"] > 1 and p["W"] > 1:
        if load == "words" and (
            not request["images"][0].get("aligned16")
            or p["H"] * p["W"] * 3 * {"uint8": 1, "uint16": 2, "float32": 4}[dtype] % 8
        ):
            load = "pairs"
        variant = {
            "scalar": 8,
            "words": 9,
            "pairs": 10,
            "channels": 11,
            "reflected_pairs": 12,
            "clamped_pairs": 13,
        }[load]
        tw, th = config["tile_x"], config["tile_y"]
        tuning = dict(
            BLOCK=block,
            VARIANT=variant,
            TW=tw,
            TH=th,
            GROUP=config.get("group", 1),
            CG=False,
        )
        if op == "warp_perspective":
            tuning["FAST_DIV"] = False
        return (
            tuning,
            warps,
            [{"product": ["OW"], "block": tw}, {"product": ["OH"], "block": th}, 1],
        )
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


def plan_in_range(request, facts):
    block = 128 if request["images"][0]["depth"] == "64F" else 256
    return (
        {"BLOCK": block},
        min(4, facts["max_warps"]),
        [{"product": ["N"], "block": block}, 1, 1],
    )


def plan_blob(request, facts):
    params = {
        p["name"]: p["value"] for p in request["params"] if p["type"] == "constexpr"
    }
    count = params["N"] * 3 * params["OH"] * params["OW"]
    return {"BLOCK": 256}, min(4, facts["max_warps"]), [(count + 255) // 256, 1, 1]


def plan_contour(request, facts):
    name = request["kernel"]
    tuning = {}
    if name == "contour_parents":
        width = next(p["value"] for p in request["params"] if p["name"] == "W")
        tuning["XBLOCK"] = 1 << (width - 1).bit_length()
    elif name != "contour_init_count":
        tuning["BLOCK"] = 1024 if name == "contour_scan_stage" else 256
    return tuning, min(4, facts["max_warps"]), [{"product": ["GRID"], "block": 1}, 1, 1]


IMAGE_PLANS = {
    "resize": image_plan,
    "threshold": image_plan,
    "cvt_color": image_plan,
    "copy_make_border": image_plan,
    "warp_affine": image_plan,
    "warp_perspective": image_plan,
    "remap": image_plan,
    "gaussian_blur": image_plan,
    "in_range": plan_in_range,
    "blob_from_images_with_params": plan_blob,
    "contour": plan_contour,
}
