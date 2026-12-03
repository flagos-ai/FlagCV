# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Launch plans for the shared kernel families."""

# Element sizes the kernels can be instantiated at.
DEPTH_SIZE = {
    "8U": 1,
    "8S": 1,
    "16U": 2,
    "16S": 2,
    "32S": 4,
    "16F": 2,
    "32F": 4,
    "64F": 8,
}


def _power_of_two_at_most(value, floor=64):
    block = floor
    while block * 2 <= value:
        block *= 2
    return block


def _grid_width(request):
    for param in request["params"]:
        if param["name"] == "VEC4" and param["value"]:
            return ["width"]
    return ["width", "CHANNELS"]


def plan_flip(request, facts):
    """Tile for flip: BLOCK_X channel values per program along a row.

    Each program moves BLOCK_Y x BLOCK_X values. Block sizes follow the
    vendor's element-block ceiling from FlagGems (`facts["tile"]`) divided by
    the element size, so wide elements do not blow past it, and are capped at
    a power of two for the vectorised axis.
    """
    size = DEPTH_SIZE[request["images"][0]["depth"]]
    block_x = _power_of_two_at_most(max(facts["tile"] // size, 64))
    block_y = 4
    if facts["warp"] == 1:  # Ascend has no SIMT warps: one block per program row
        block_y = 1
    grid = [
        {"product": _grid_width(request), "block": block_x},
        {"product": ["height"], "block": block_y},
        1,
    ]
    num_warps = min(4, facts["max_warps"])
    tuning = {"BLOCK_X": block_x, "BLOCK_Y": block_y, "ROW_GRID_LIMIT": 0}
    return tuning, num_warps, grid


def plan_pointwise(request, facts):
    tuning, warps, grid = plan_flip(request, facts)
    packed = any(
        param["name"] == "PACKED" and param["value"] for param in request["params"]
    )
    if packed:
        tuning["BLOCK_Y"] = 1
        grid = [
            {"product": [*_grid_width(request), "height"], "block": tuning["BLOCK_X"]},
            1,
            1,
        ]
    return tuning, warps, grid


def plan_warp_affine(request, facts):
    nearest = request["kernel"] == "warp_affine_nearest"
    block_h, block_w = (1, 128) if nearest else (1, 64)
    col_limit = 65535 if facts["triton_backend"] in ("cuda", "hip") else 0
    grid = [
        {"product": ["dst_h"], "block": block_h},
        {"product": ["dst_w"], "block": block_w},
        1,
    ]
    if col_limit:
        grid[1]["limit"] = col_limit
        grid[2] = {"product": ["dst_w"], "block": block_w * col_limit}
    tuning = {"BLOCK_H": block_h, "BLOCK_W": block_w, "COL_GRID_LIMIT": col_limit}
    return tuning, min(4, facts["max_warps"]), grid


def plan_projective(request, facts):
    # Row tiles keep output writes contiguous across the subgroup.
    block, warps = 64, min(4, facts["max_warps"])
    if request["backend"] == "amd" and request["target"].split(":")[1] == "gfx1100":
        modes = {p["name"]: p["value"] for p in request["params"] if p["type"] == "constexpr"}
        inter, border, channels = modes["INTER"], modes["BORDER"], modes["CN"]
        layout = modes.get("LAYOUT", -1)
        if inter == 2 and channels == 4 and border not in (0, 5):
            block, warps = 256, 4
        elif inter == 2 and channels != 1:
            block, warps = 128, 4
        elif inter == 1 and layout >= 2:
            block, warps = 64, 2
        elif inter == 1 and layout >= 0 and border == 5:
            block, warps = 256, 4
        elif inter == 0 and layout >= 0:
            block, warps = 128, 4
        else:
            block, warps = 128, 2
    modes = {p["name"]: p["value"] for p in request["params"] if p["type"] == "constexpr"}
    pack_scope = (request["backend"] == "hygon" and request["target"] == "hip:gfx936:64"
                  and modes["CN"] == 4 and modes["INTER"] == 2 and modes["BORDER"] == 1)
    if pack_scope:
        warps = 1
    col_limit = 65535 if facts["triton_backend"] in ("cuda", "hip") else 0
    grid = [{"product": ["dst_h"], "block": 1},
            {"product": ["dst_w"], "block": block}, 1]
    if col_limit:
        grid[1]["limit"] = col_limit
        grid[2] = {"product": ["dst_w"], "block": block * col_limit}
    tuning = {"BLOCK": block, "COL_GRID_LIMIT": col_limit, "PACK_C4": pack_scope}
    if request["kernel"] == "remap":
        tuning["FAST_INTERIOR"] = False
    if request["kernel"] in ("warp_perspective", "warp_perspective_c4"):
        tuning["VECTOR_C4"] = (request["kernel"] == "warp_perspective_c4" and
                               request["backend"] == "amd" and request["target"] == "hip:gfx1100:32")
    return tuning, warps, grid


def plan_resize(request, facts):
    area = request["kernel"] in ("resize_area", "resize_area_2tap", "resize_area_fast",
                                 "resize_area_polyphase")
    block_h, block_w = (1, 64) if area else (2, 128)
    batch_limit = 65535 if facts["triton_backend"] in ("cuda", "hip") else 0
    batch = {"product": ["batch_count"], "block": 1}
    grid = [{"product": ["dst_h", "dst_w" if area else "W"],
             "factor_blocks": [block_h, block_w], "block": 1}, batch, 1]
    if batch_limit:
        batch["limit"] = batch_limit
        grid[2] = {"product": ["batch_count"], "block": batch_limit}
    tuning = {"BLOCK_H": block_h, "BLOCK_W": block_w, "BATCH_GRID_LIMIT": batch_limit}
    if request["kernel"] in ("resize_area", "resize_area_2tap"):
        tuning["UNROLL_TWO_TAPS"] = False
    if request["kernel"] == "resize_area_polyphase":
        tuning["POLYPHASE"] = False
    if request["kernel"] == "resize_area_fast":
        tuning["RY"] = 4
    return tuning, min(4, facts["max_warps"]), grid


def plan_cvtcolor(request, facts):
    block = 128
    col_limit = 65535 if facts["triton_backend"] in ("cuda", "hip") else 0
    grid = [{"product": ["rows"], "block": 1},
            {"product": ["cols"], "block": block}, 1]
    if col_limit:
        grid[1]["limit"] = col_limit
        grid[2] = {"product": ["cols"], "block": col_limit * block}
    tuning = {"BLOCK": block, "COL_GRID_LIMIT": col_limit}
    if request["kernel"] == "cvtcolor_swap_c4":
        tuning["VECTOR4"] = False
    return tuning, min(4, facts["max_warps"]), grid



def plan_flat(request, facts):
    block = 256
    rows = "dst_h" if request["kernel"] == "copy_make_border" else "rows"
    grid = [{"product": [rows, "row_values"], "block": block}, 1, 1]
    tuning = {"BLOCK": block}
    if request["kernel"] == "copy_make_border":
        tuning["ROW_TILED"] = False
    if request["kernel"] == "threshold_histogram_u8_large":
        tuning["PRIVATE_8U"] = False
    return tuning, min(4, facts["max_warps"]), grid


def plan_threshold_clear(request, facts):
    block = 256
    return {"BLOCK": block}, min(4, facts["max_warps"]), [{"product": ["bins"], "block": block}, 1, 1]


def plan_threshold_select(request, facts):
    params = {param["name"]: param.get("value") for param in request["params"]}
    gfx1100 = request["backend"] == "amd" and request["target"] == "hip:gfx1100:32"
    sm90 = request["backend"] == "nvidia" and request["target"] == "cuda:90:32"
    return {
        "OTSU_TILE": 32 if (gfx1100 or sm90) and params["BINS"] == 65536 and not params["TRIANGLE"] else 0,
        "TRIANGLE_VECTOR": gfx1100 and bool(params["TRIANGLE"]),
    }, 1, [1, 1, 1]


def plan_spatial_filter(request, facts):
    block = 128
    grid = [{"product": ["width", "height", "CHANNELS"], "block": block}, 1, 1]
    tuning = {"BLOCK": block}
    if request["kernel"] == "filter2d_dense":
        tuning["ROW_PAIR"] = False
    if request["kernel"] == "filter2d_interior":
        tuning["INTERIOR_TILE"] = False
    return tuning, min(4, facts["max_warps"]), grid


def plan_gaussian_f32_local(request, facts):
    if request["backend"] == "amd" and request["target"] == "hip:gfx1100:32":
        tuning = {"BLOCK": 64, "TILE_Y": 16}
        grid = [{"product": ["width", "CHANNELS"], "block": tuning["BLOCK"]},
                {"product": ["height"], "block": tuning["TILE_Y"]}, 1]
        return tuning, 4, grid
    tuning, warps, grid = plan_spatial_filter(request, facts)
    return {**tuning, "TILE_Y": 0}, warps, grid


PLANS = dict.fromkeys(
    (
        "add", "subtract", "multiply", "bitwise_and", "bitwise_not",
        "add_masked", "subtract_masked", "bitwise_and_masked", "bitwise_not_masked",
    ),
    plan_pointwise,
)
PLANS["pointwise"] = plan_pointwise
PLANS["flip"] = plan_flip
PLANS["cvtcolor"] = plan_cvtcolor
PLANS["cvtcolor_swap_c4"] = plan_cvtcolor
PLANS["copy_make_border"] = plan_flat
PLANS["threshold_apply"] = plan_flat
PLANS["threshold_histogram"] = plan_flat
PLANS["threshold_histogram_u8_large"] = plan_flat
PLANS["threshold_clear"] = plan_threshold_clear
PLANS["threshold_select"] = plan_threshold_select
for route in ("direct", "horizontal", "vertical"):
    PLANS[f"gaussian_{route}"] = plan_spatial_filter
PLANS["gaussian_f32_local"] = plan_gaussian_f32_local
PLANS["filter2d_direct"] = plan_spatial_filter
PLANS["filter2d_interior"] = plan_spatial_filter
PLANS["filter2d_dense"] = plan_spatial_filter
PLANS["filter2d_dft_precision"] = plan_spatial_filter
PLANS["filter2d_u16_exact"] = plan_spatial_filter


def plan_gaussian_3x3(request, facts):
    rows, block = (4, 256) if request["backend"] == "nvidia" else (2, 128)
    grid = [{"product": ["height", "row_values"], "factor_blocks": [rows, block], "block": 1}, 1, 1]
    return {"BLOCK": block, "ROWS": rows}, min(4, facts["max_warps"]), grid


PLANS["gaussian_3x3_reflect101"] = plan_gaussian_3x3


def plan_in_range(request, facts):
    block = 128 if request["images"][0]["depth"] == "64F" else 256
    grid = [{"product": ["height", "width"], "factor_blocks": [1, block], "block": 1}, 1, 1]
    return {"BLOCK": block}, min(4, facts["max_warps"]), grid


def plan_blob(request, facts):
    block = 256
    grid = [{"product": ["PLANES", "plane_size"], "factor_blocks": [1, block], "block": 1}, 1, 1]
    return {"BLOCK": block}, min(4, facts["max_warps"]), grid


def plan_contours(request, facts):
    if request["kernel"] == "contour_candidates":
        return {"MASK_BLOCK": 8}, min(4, facts["max_warps"]), [{"product": ["height", "groups"], "block": 8}, 1, 1]
    groups = next(p["value"] for p in request["params"] if p["name"] == "groups")
    warps = 8 if request["target"] == "cuda:90:32" and groups >= 7 else 4
    return {}, min(warps, facts["max_warps"]), [1, 1, 1]


PLANS["in_range"] = plan_in_range
PLANS["blob_from_images_with_params"] = plan_blob
PLANS["contours"] = plan_contours
PLANS["warp_perspective"] = plan_projective
PLANS["warp_perspective_c4"] = plan_projective
PLANS["remap"] = plan_projective
for mode in ("nearest", "linear", "cubic"):
    PLANS[f"warp_affine_{mode}"] = plan_warp_affine
for route in ("copy", "nearest", "separable", "area", "area_2tap", "area_fast", "area_polyphase"):
    PLANS[f"resize_{route}"] = plan_resize
PLANS["resize_area_exact_2x"] = plan_resize


def compile_with_plan(request, facts):
    """Dispatch to the algorithm family declared by the selected registry."""
    plan = PLANS.get(request.get("plan"))
    if plan is None:
        raise ValueError(
            f"{request['backend']} has no launch plan {request.get('plan')!r} "
            f"for kernel {request['kernel']!r}"
        )
    return plan(request, facts)
