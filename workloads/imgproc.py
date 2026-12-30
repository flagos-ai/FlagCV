# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select Prepared Imgproc workloads for correctness and benchmarking."""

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


# OpenCV 5 encodes the channel count above the five depth bits.
DEPTHS = ("uint8", "int8", "uint16", "int16", "int32", "float32", "float64", "float16")


def input_dtype(data):
    """Return the input dtype of an Imgproc fixture, including batch resize."""
    if isinstance(data, str):
        return DEPTHS[int(data.split("-")[3]) % 32]
    if "configuration" in data:
        return data["configuration"][0]
    if "count" in data:
        return "uint8"
    return {"8U": "uint8", "16U": "uint16", "32F": "float32"}[data["depth"]]


def operator_for(case):
    family, data = case["family"], case["data"]
    if family == "first":
        return _FIRST[data["op"]]
    if family == "geometry":
        return "warpPerspective" if data["configuration"][-1] < 0 else "remap"
    if family == "batch":
        return "resize"
    return _FILTERS[data.split("-", 1)[0]]


def timing_map(rows):
    """Choose representatives only within the selected single-image workloads."""
    mapping, groups = {}, {}
    for row in rows:
        name = row["id"]
        mapping[name] = name
        if row["family"] != "first" or "legacy_ids" in row:
            continue
        data = row["data"].copy()
        for field in ("id", "cpp_id", "operator"):
            data.pop(field, None)
        # warpAffine lowers INTER_AREA to INTER_LINEAR. Resize does not.
        area = data["op"] == "warp" and data["mode"] == 3
        if area:
            data["mode"] = 1
        key = json.dumps(data, sort_keys=True)
        groups.setdefault(key, []).append((area, row.get("subset") != "core", name))
    for group in groups.values():
        representative = min(group)[-1]
        for _, _, name in group:
            mapping[name] = representative
    return mapping


def core_cases(manifest=None, *, timing=False):
    """Keep every Core API case for correctness and one vote per workload."""
    rows = (_manifest() if manifest is None else manifest)["cases"]
    rows = [r for r in rows if r["family"] == "first" and r.get("subset") == "core"]
    return _representatives(rows) if timing else rows


def _representatives(rows):
    mapping = timing_map(rows)
    return [row for row in rows if mapping[row["id"]] == row["id"]]


def benchmark_cases(operator, suite=None, *, selected=None, timing=True, level=None):
    """List all matching IDs or just their distinct timing representatives."""
    rows = core_cases() if suite else _manifest()["cases"]
    rows = [
        row for row in rows if operator_for(row) == operator
        and (selected is None or row["id"] in selected)
        and (selected or level != "core" or row.get("subset") == "core")
    ]
    return [
        {
            "case_id": case["id"],
            "config": {"op_name": operator, "fixture": case["data"]},
        }
        for case in (_representatives(rows) if timing else rows)
    ]


def representative_cases():
    manifest = _manifest()
    by_id = {case["id"]: case for case in manifest["cases"]}
    by_operator = {}
    for case_id in manifest["default"]:
        by_operator.setdefault(operator_for(by_id[case_id]), []).append(case_id)
    return by_operator
