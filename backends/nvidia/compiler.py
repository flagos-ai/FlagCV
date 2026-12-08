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


def identify():
    from flagcv_codegen.triton_build import digest

    return digest(__file__, PROVIDER)


def kernel_config(request):
    return compile_with_plan(request, FACTS)


def qualify(target, version, compiler_module):
    # Package names and release versions do not establish the launch ABI.
    # validate_scratch checks every compiled kernel's metadata and PTX layout.
    if (target.backend != "cuda" or target.warp_size != 32
            or compiler_module != "triton.backends.nvidia.compiler"):
        raise_unqualified(PROVIDER, target, version, compiler_module)


def validate_scratch(compiled, signature):
    return validated_scratch_args(compiled.metadata, compiled.asm.get("ptx"), signature)
