# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared measured configuration lookup for Python launches and C++ plans.

Compiler plans may only use specialization facts actually present in requests.
Runtime shapes must not be guessed when choosing a specialization.
"""

from functools import lru_cache
from ._h100_launch_configs import CONFIGS, key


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


def default_configuration(op, dtype, target):
    """Settings that do not depend on runtime extents or scalar values."""
    if target.startswith("cuda:90:") and dtype == "float32":
        if op == "threshold":
            return {"block": 2048, "num_warps": 4}
        if op == "copy_make_border":
            return {
                "variant": "flat_border",
                "block": 128,
                "num_warps": 4,
                "v": 4,
                "cg": False,
            }
    return {}


def configuration(case, target):
    if target.startswith("cuda:90:"):
        config = CONFIGS.get(key(case))
        if config is not None:
            return dict(config)
    if (
        case["op"] in ("warp_affine", "warp_perspective", "remap")
        and case["dtype"] in ("uint8", "uint16", "float32")
        and case["channels"] in (1, 3, 4)
    ):
        return {"block": 256, "num_warps": 4}
    return default_configuration(case["op"], case["dtype"], target)


@lru_cache(maxsize=None)
def _target(device):
    import torch

    if device.type == "cuda" and torch.version.hip is None:
        major, minor = torch.cuda.get_device_capability(device)
        return f"cuda:{major}{minor}:32"
    return device.type


def python_configuration(case, source):
    # Explicit overrides are useful for tuning; normal callers need only metadata.
    override = getattr(case, "_configuration", None)
    if override is not None:
        return override
    return configuration(case, _target(source.device))


def constexpr_params(request):
    return {p["name"]: p["value"] for p in request["params"] if p["type"] == "constexpr"}


def image_configuration(request, params, height, width, **options):
    return configuration(
        dict(
            op=request["plan"],
            shape=[height, width],
            channels=params["C"],
            dtype=DEPTHS[request["images"][0]["depth"]],
            params=options,
        ),
        request["target"],
    )
