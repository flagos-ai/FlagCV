# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Launch plans for the shared kernel families."""

import json
import os
from functools import lru_cache
from importlib import import_module
from pathlib import Path


@lru_cache(maxsize=1)
def _plan_modules(registry):
    modules = {}
    for entry in json.loads(registry.read_text())["kernels"]:
        name = entry.get("plan")
        if not name:
            continue
        # A second source may reuse the named family's plan. An alias may
        # also name the plan shared by several kernels in one source module.
        owner = Path("common") / f"{name}.py"
        if not (registry.parent / owner).is_file():
            owner = Path(entry["source"])
        module = ".".join(("kernels", *owner.with_suffix("").parts))
        if modules.setdefault(name, module) != module:
            raise ValueError(f"Conflicting kernel modules for launch plan {name!r}")
    return modules


def compile_with_plan(request, facts):
    """Use the kernel family that owns the selected registry plan."""
    name = request.get("plan")
    root = Path(os.environ.get("FLAGCV_DATA_DIR", Path(__file__).resolve().parents[2]))
    module = _plan_modules(root / "kernels" / "registry.json").get(name)
    if module is None:
        raise ValueError(
            f"{request['backend']} has no launch plan {name!r} for kernel {request['kernel']!r}"
        )
    return import_module(module).launch_plan(request, facts)
