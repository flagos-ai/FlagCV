# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared measured configuration lookup for Python launches and C++ plans.

Compiler plans may only use specialization facts actually present in requests.
Runtime shapes must not be guessed when choosing a specialization.
"""

from functools import lru_cache
from ._h100_launch_configs import CONFIGS, key


def configuration(case, target):
    if target.startswith("cuda:90:"):
        return dict(CONFIGS.get(key(case), {}))
    return {}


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
