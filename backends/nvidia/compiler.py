# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compiler provider for nvidia."""

from flagcv_codegen.providers import compile_with_plan
from flagcv_codegen.scratch_abi import raise_unqualified, validated_scratch_args

PROVIDER = "nvidia"
FACTS = {
    "triton_backend": "cuda",
    "binary": "cubin",
    "extension": "cubin",
    "warp": 32,
    "tile": 1024,
    "max_warps": 32,
}
FLAGTREE_RELEASE = "0.7.1.dev20261125"


def identify():
    from flagcv_codegen.triton_build import digest

    return digest(__file__, PROVIDER)


def kernel_config(request):
    tuning, num_warps, grid = compile_with_plan(request, FACTS)
    if request["plan"] == "gaussian_3x3_reflect101":
        tuning.update(BLOCK=256, ROWS=4)
        grid[0]["factor_blocks"] = [4, 256]
    if request["target"] == "cuda:90:32":
        if request["plan"] == "threshold_select":
            modes = {p["name"]: p.get("value") for p in request["params"]}
            if modes["BINS"] == 65536 and not modes["TRIANGLE"]:
                tuning["OTSU_TILE"] = 32
        elif request["plan"] == "contours" and request["kernel"] != "contour_candidates":
            groups = next(p["value"] for p in request["params"] if p["name"] == "groups")
            if groups >= 7:
                num_warps = 8
    if request["target"] == "cuda:90:32" and not request["from_platform_registry"]:
        source = request["images"][0]
        if (request["kernel"] == "warp_affine_linear" and
                source["depth"] in ("8U", "16U") and source["channels"] == 3):
            tuning["BLOCK_H"] = 2
            grid[0]["block"] = 2
        elif request["kernel"] == "resize_nearest" and source["channels"] in (1, 3):
            tuning.update(BLOCK_H=1, BLOCK_W=256)
            grid[0]["factor_blocks"] = [1, 256]
        elif request["kernel"] == "copy_make_border":
            tuning.update(BLOCK=512, ROW_TILED=True)
            grid[0] = {"product": ["dst_h", "row_values"], "factor_blocks": [1, 512], "block": 1}
        elif request["kernel"] == "threshold_apply":
            dense = any(p["name"] == "DENSE" and p["value"] for p in request["params"])
            if dense:
                tuning["BLOCK"] = 1024
                grid[0]["block"] = 1024
        elif request["kernel"] == "remap":
            modes = {p["name"]: p["value"] for p in request["params"] if p["type"] == "constexpr"}
            if modes["INTER"] == 1 and modes["LAYOUT"] == 1 and modes["BORDER"] in (0, 4):
                tuning["BLOCK"] = 128
                tuning["FAST_INTERIOR"] = True
                grid[1]["block"] = 128
                grid[2]["block"] = 128 * tuning["COL_GRID_LIMIT"]
                num_warps = 4 if modes["CN"] > 1 else 2
        elif request["kernel"] == "resize_area_exact_2x":
            tuning.update(BLOCK_H=1, BLOCK_W=512)
            grid[0]["factor_blocks"] = [1, 512]
        elif request["kernel"] == "cvtcolor_swap_c4":
            tuning["VECTOR4"] = True
        elif request["kernel"] == "resize_area_polyphase":
            tuning.update(POLYPHASE=True, BLOCK_H=2, BLOCK_W=128)
            grid[0]["factor_blocks"] = [2, 256]
        elif request["kernel"] == "threshold_histogram_u8_large":
            tuning.update(PRIVATE_8U=True, BLOCK=2048)
            grid[0]["block"] = 2048
        elif request["kernel"] == "filter2d_interior":
            tuning.update(INTERIOR_TILE=True, BLOCK=256)
            grid = [{"product": ["height"], "block": 1},
                    {"product": ["width"], "block": 64}, 1]
        elif request["kernel"] == "gaussian_f32_local":
            tuning.update(BLOCK=64, TILE_Y=16)
            grid = [{"product": ["width", "CHANNELS"], "block": tuning["BLOCK"]},
                    {"product": ["height"], "block": tuning["TILE_Y"]}, 1]
        elif request["kernel"] == "resize_area_2tap":
            tuning["UNROLL_TWO_TAPS"] = True
    params = {param["name"]: param for param in request["params"]}
    if not request["from_platform_registry"]:
        if params.get("PACKED", {}).get("value"):
            # More CTAs for narrow/unaligned work while retaining wide,
            # coalesced accesses on aligned video workloads.
            bitwise = request["kernel"] in ("bitwise_and", "bitwise_not")
            if params["width"].get("div16"):
                tuning["BLOCK_X"] = 4096 if bitwise else 1024
            else:
                tuning["BLOCK_X"] = 256
            grid[0]["block"] = tuning["BLOCK_X"]
        elif (
            request["kernel"] in ("flip", "bitwise_and", "bitwise_not")
            and params["CHANNELS"]["value"] > 1
        ):
            # Pitched multichannel ROI rows are commonly unaligned.
            channels = params["CHANNELS"]["value"]
            if request["kernel"] == "flip" and channels == 3:
                tuning.update(BLOCK_X=512, BLOCK_Y=1)
                num_warps = 2
            else:
                tuning.update(BLOCK_X=256, BLOCK_Y=4)
            grid[0]["block"] = tuning["BLOCK_X"]
            grid[1]["block"] = tuning["BLOCK_Y"]
        if "ROW_GRID_LIMIT" in tuning and isinstance(grid[1], dict):
            # CUDA limits grid Y and Z to 65535 each. The pitched kernels
            # fold extra groups of rows into Z to preserve tall views.
            row_limit = 65535
            tuning["ROW_GRID_LIMIT"] = row_limit
            grid[1]["limit"] = row_limit
            grid[2] = {"product": ["height"], "block": tuning["BLOCK_Y"] * row_limit}
    return tuning, num_warps, grid


def qualify(target, version, compiler_module):
    if (target.backend != "cuda" or target.warp_size != 32
            or version != "3.6.0" or compiler_module != "triton.backends.nvidia.compiler"):
        raise_unqualified(PROVIDER, target, version, compiler_module)

    from importlib import metadata
    from pathlib import Path

    try:
        distribution = metadata.distribution("flagtree-nvidia")
    except metadata.PackageNotFoundError:
        raise_unqualified(PROVIDER, target, version, compiler_module)
    if distribution.version != FLAGTREE_RELEASE:
        raise_unqualified(PROVIDER, target, version, compiler_module)

    import triton

    if (Path(triton.__file__).resolve()
            != distribution.locate_file("triton/__init__.py").resolve()):
        raise_unqualified(PROVIDER, target, version, compiler_module)


def validate_scratch(compiled, signature):
    return validated_scratch_args(compiled.metadata, compiled.asm.get("ptx"), signature)
