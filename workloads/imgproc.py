# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select representative installed Imgproc workloads for operator evaluation."""

import json
from functools import lru_cache
from pathlib import Path

_MANIFEST = Path(__file__).with_suffix(".json")
_FIRST = {"resize": "resize", "warp": "warpAffine", "color": "cvtColor"}
_FILTERS = {
    "copy": "copyMakeBorder",
    "threshold": "threshold",
    "gauss": "GaussianBlur",
    "filter": "filter2D",
}


@lru_cache(maxsize=1)
def _manifest():
    return json.loads(_MANIFEST.read_text())


def operator_for(case):
    family, data = case["family"], case["data"]
    if family == "first":
        return _FIRST[data["op"]]
    if family == "geometry":
        return "warpPerspective" if data["configuration"][-1] < 0 else "remap"
    if family == "batch":
        return "resize"
    return _FILTERS[data.split("-", 1)[0]]


def benchmark_cases(operator):
    return [
        {
            "case_id": case["id"],
            "config": {"op_name": operator, "fixture": case["data"]},
        }
        for case in _manifest()["cases"]
        if operator_for(case) == operator
    ]


def representative_cases():
    manifest = _manifest()
    by_id = {case["id"]: case for case in manifest["cases"]}
    by_operator = {}
    for case_id in manifest["default"]:
        by_operator.setdefault(operator_for(by_id[case_id]), []).append(case_id)
    return by_operator
