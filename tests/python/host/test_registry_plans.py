# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path


def test_production_registries_use_existing_compile_plans():
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "flagcv_test_providers", root / "compiler/flagcv_codegen/providers.py"
    )
    providers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(providers)
    for registry in [
        root / "kernels/registry.json",
        *root.glob("backends/*/kernels/registry.json"),
    ]:
        for entry in json.loads(registry.read_text(encoding="utf-8"))["kernels"]:
            plan = entry.get("plan", entry["name"])
            assert plan in providers.PLANS, (registry, entry["name"], plan)
