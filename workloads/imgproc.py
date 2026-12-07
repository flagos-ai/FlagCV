# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select representative installed Imgproc workloads for operator evaluation."""

import json
from pathlib import Path

_MANIFEST = Path(__file__).with_suffix(".json")
_FIRST = {"resize": "resize", "warp": "warpAffine", "color": "cvtColor"}
_FILTERS = {
    "copy": "copyMakeBorder",
    "threshold": "threshold",
    "gauss": "GaussianBlur",
    "filter": "filter2D",
}


def operator_for(case):
    family, data = case["family"], case["data"]
    if family == "first":
        return _FIRST[data["op"]]
    if family == "geometry":
        return "warpPerspective" if data["configuration"][-1] < 0 else "remap"
    if family == "batch":
        return "resize"
    return _FILTERS[data.split("-", 1)[0]]


def representative_cases():
    manifest = json.loads(_MANIFEST.read_text())
    by_id = {case["id"]: case for case in manifest["cases"]}
    by_operator = {}
    for case_id in manifest["default"]:
        by_operator.setdefault(operator_for(by_id[case_id]), []).append(case_id)
    return by_operator
