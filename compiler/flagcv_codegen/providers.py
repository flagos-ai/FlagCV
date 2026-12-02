# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Launch plans shared by the platform providers.

A provider owns the platform-specific decisions. Most of them are the same
shape for every vendor — pick a tile, a warp count and a grid — and differ
only in the limits the platform imposes, which live in platform.py. Keeping
the shape here means a new operator is added once, not once per vendor.
"""

from flagcv_codegen.platform import platform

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


def plan_flip(request, facts=None):
    """Tile for flip: BLOCK_X channel values per program along a row.

    Each program moves BLOCK_Y x BLOCK_X values. Block sizes follow the
    vendor's element-block ceiling from FlagGems (`facts["tile"]`) divided by
    the element size, so wide elements do not blow past it, and are capped at
    a power of two for the vectorised axis.
    """
    facts = facts or platform(request["backend"])
    size = DEPTH_SIZE[request["images"][0]["depth"]]
    block_x = _power_of_two_at_most(max(facts["tile"] // size, 64))
    block_y = 4
    if facts["warp"] == 1:  # Ascend has no SIMT warps: one block per program row
        block_y = 1
    grid = [
        {"product": ["width", "CHANNELS"], "block": block_x},
        {"product": ["height"], "block": block_y},
        1,
    ]
    num_warps = min(4, facts["max_warps"])
    return {"BLOCK_X": block_x, "BLOCK_Y": block_y}, num_warps, grid


PLANS = dict.fromkeys(
    ("flip", "add", "subtract", "multiply", "bitwise_and", "bitwise_not"), plan_flip
)


def compile_with_plan(request):
    """Dispatch a compile request to the kernel's plan for this platform."""
    facts = platform(request["backend"])
    from flagcv_codegen.image_plans import image_plan

    image = image_plan(request, facts)
    if image is not None:
        tuning, num_warps, grid = image
        return tuning, num_warps, grid, facts
    plan = PLANS.get(request["kernel"])
    if plan is None:
        raise ValueError(
            f"{request['backend']} has no launch plan for kernel {request['kernel']!r}"
        )
    tuning, num_warps, grid = plan(request, facts)
    return tuning, num_warps, grid, facts


def plan_in_range(request, facts):
    block = 128 if request["images"][0]["depth"] == "64F" else 256
    return (
        {"BLOCK": block},
        min(4, facts["max_warps"]),
        [{"product": ["N"], "block": block}, 1, 1],
    )


PLANS["in_range"] = plan_in_range


def plan_blob(request, facts):
    params = {
        p["name"]: p["value"] for p in request["params"] if p["type"] == "constexpr"
    }
    count = params["N"] * 3 * params["OH"] * params["OW"]
    return {"BLOCK": 256}, min(4, facts["max_warps"]), [(count + 255) // 256, 1, 1]


PLANS["blob_from_images_with_params"] = plan_blob


def plan_contour(request, facts):
    name = request["kernel"]
    tuning = {}
    if name == "contour_parents":
        width = next(p["value"] for p in request["params"] if p["name"] == "W")
        tuning["XBLOCK"] = 1 << (width - 1).bit_length()
    elif name != "contour_init_count":
        tuning["BLOCK"] = 1024 if name == "contour_scan_stage" else 256
    return tuning, min(4, facts["max_warps"]), [{"product": ["GRID"], "block": 1}, 1, 1]


for name in [
    "contour_init_count",
    "contour_boundaries",
    "contour_scan_stage",
    "contour_pack",
    "contour_links",
    "contour_jump_min",
    "contour_vertices",
    "contour_parents",
    "contour_prepare_output",
    "contour_jump_sum",
    "contour_emit",
    "contour_siblings",
    "contour_finish_hierarchy",
]:
    PLANS[name] = plan_contour
