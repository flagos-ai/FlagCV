# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Launch layouts for row-based pointwise and flip kernels."""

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


def grid_width(request):
    for param in request["params"]:
        if param["name"] == "VEC4" and param["value"]:
            return ["width"]
    return ["width", "CHANNELS"]


def row_tiles(request, facts):
    """Partition a pitched image into rows of BLOCK_X channel values.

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
        {"product": grid_width(request), "block": block_x},
        {"product": ["height"], "block": block_y},
        1,
    ]
    num_warps = min(4, facts["max_warps"])
    tuning = {"BLOCK_X": block_x, "BLOCK_Y": block_y, "ROW_GRID_LIMIT": 0}
    return tuning, num_warps, grid


def use_cuda_tiles(request, facts):
    return facts["triton_backend"] == "cuda" and not request["from_platform_registry"]


def limit_grid_rows(tuning, grid):
    if isinstance(grid[1], dict):
        # CUDA limits grid Y and Z to 65535 each. The pitched kernels
        # fold extra groups of rows into Z to preserve tall views.
        row_limit = 65535
        tuning["ROW_GRID_LIMIT"] = row_limit
        grid[1]["limit"] = row_limit
        grid[2] = {"product": ["height"], "block": tuning["BLOCK_Y"] * row_limit}
