# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compiler provider for amd."""

from flagcv_codegen.providers import compile_with_plan
from flagcv_codegen.scratch_abi import raise_unqualified, validated_hip_scratch_args

PROVIDER = "amd"
FACTS = {
    "triton_backend": "hip",
    "binary": "hsaco",
    "extension": "hsaco",
    "warp": 32,
    "tile": 2048,
    "max_warps": 16,
}
TARGETS = ('hip:gfx1100:32',)


def identify():
    from flagcv_codegen.triton_build import digest

    return digest(__file__, PROVIDER)


def kernel_config(request):
    if request["target"] not in TARGETS:
        raise ValueError(f"unsupported target {request['target']!r} for {PROVIDER}")
    tuning, num_warps, grid = compile_with_plan(request, FACTS)
    if "PACK_C4" in tuning:
        params = {p["name"]: p["value"] for p in request["params"] if p["type"] == "constexpr"}
        inter, border, channels = params["INTER"], params["BORDER"], params["CN"]
        layout = params.get("LAYOUT", -1)
        if inter == 2 and channels == 4 and border not in (0, 5):
            block, num_warps = 256, 4
        elif inter == 2 and channels != 1:
            block, num_warps = 128, 4
        elif inter == 1 and layout >= 2:
            block, num_warps = 64, 2
        elif inter == 1 and layout >= 0 and border == 5:
            block, num_warps = 256, 4
        elif inter == 0 and layout >= 0:
            block, num_warps = 128, 4
        else:
            block, num_warps = 128, 2
        tuning["BLOCK"] = grid[1]["block"] = block
        grid[2]["block"] = block * tuning["COL_GRID_LIMIT"]
        if request["kernel"] == "warp_perspective_c4":
            tuning["VECTOR_C4"] = True
    elif request["plan"] == "threshold_select":
        modes = {p["name"]: p.get("value") for p in request["params"]}
        if modes["BINS"] == 65536 and not modes["TRIANGLE"]:
            tuning["OTSU_TILE"] = 32
        tuning["TRIANGLE_VECTOR"] = bool(modes["TRIANGLE"])
    elif request["plan"] == "gaussian_f32_local":
        tuning.update(BLOCK=64, TILE_Y=16)
        grid = [{"product": ["width", "CHANNELS"], "block": 64},
                {"product": ["height"], "block": 16}, 1]
        num_warps = 4
    return tuning, num_warps, grid


def pointer_attributes(request, tuning):
    # The vector route is selected only for source and output byte spans
    # bounded by INT32_MAX. It clamps source taps and bounds stores.
    if request["kernel"] == "warp_perspective_c4" and tuning.get("VECTOR_C4"):
        return [["tt.pointer_range", 32]]
    return []


def qualify(target, version, compiler_module):
    name = f"{target.backend}:{target.arch}:{target.warp_size}"
    if name not in TARGETS or version != "3.6.0" or compiler_module != "triton.backends.amd.compiler":
        raise_unqualified(PROVIDER, target, version, compiler_module)


def validate_scratch(compiled, signature):
    return validated_hip_scratch_args(compiled.metadata, compiled.asm.get("llir"), signature)
