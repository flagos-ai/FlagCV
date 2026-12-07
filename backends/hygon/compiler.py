# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compiler provider for hygon."""

from flagcv_codegen.providers import compile_with_plan
from flagcv_codegen.scratch_abi import raise_unqualified, validated_hip_scratch_args

PROVIDER = "hygon"
FACTS = {
    "triton_backend": "hip",
    "binary": "hsaco",
    "extension": "hsaco",
    "warp": 64,
    "tile": 2048,
    "max_warps": 16,
}
TARGETS = ('hip:gfx936:64', 'hip:gfx938:64')


def identify():
    from flagcv_codegen.triton_build import digest

    return digest(__file__, PROVIDER)


def kernel_config(request):
    if request["target"] not in TARGETS:
        raise ValueError(f"unsupported target {request['target']!r} for {PROVIDER}")
    tuning, num_warps, grid = compile_with_plan(request, FACTS)
    if request["target"] == "hip:gfx936:64" and "PACK_C4" in tuning:
        modes = {p["name"]: p["value"] for p in request["params"] if p["type"] == "constexpr"}
        if modes["CN"] == 4 and modes["INTER"] == 2 and modes["BORDER"] == 1:
            tuning["PACK_C4"] = True
            num_warps = 1
    # gfx936 has 64 lanes per wave. A 128-element F32 C3 correlation
    # block uses two waves; other targets and data routes keep their plan.
    if (request["target"] == "hip:gfx936:64"
            and request["kernel"] in ("filter2d_direct", "filter2d_dense")
            and request["images"][0]["depth"] == "32F"
            and request["images"][0]["channels"] == 3):
        num_warps = 2
        if request["kernel"] == "filter2d_dense":
            tuning["ROW_PAIR"] = True
            grid[0] = {"product": ["row_values", "height"],
                       "factor_blocks": [tuning["BLOCK"], 2], "block": 1}
    return tuning, num_warps, grid


def qualify(target, version, compiler_module):
    name = f"{target.backend}:{target.arch}:{target.warp_size}"
    if name not in TARGETS or version != "3.6.0" or compiler_module != "triton.backends.hcu.compiler_hcu":
        raise_unqualified(PROVIDER, target, version, compiler_module)


def validate_scratch(compiled, signature):
    return validated_hip_scratch_args(compiled.metadata, compiled.asm.get("llir"), signature)
