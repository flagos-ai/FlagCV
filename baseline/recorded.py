# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Read and match recorded OpenCV baseline formats, without choosing workloads."""

import json
import math
import pytest

BASELINE_SCHEMA = "flagcv.opencv-baseline/v2"


def baseline_record(data, op_name, match_shape, row):
    records = (
        data.get(op_name, {})
        .get("shapes", {})
        .get(str(match_shape), {})
        .get(row["dtype"])
    )
    if data.get("schema_version") != BASELINE_SCHEMA:
        return records
    params = json.loads(json.dumps(row["params"]))
    matches = [
        record
        for record in (records or [])
        if record["shape_detail"] == row["shape"] and record["params"] == params
    ]
    if len(matches) > 1:
        raise pytest.UsageError("Duplicate baseline records for the same workload")
    return matches[0] if matches else None


def lookup_baseline(data, op_name, match_shape, row):
    record = baseline_record(data, op_name, match_shape, row)
    if record is None:
        return None, "missing operator/shape/dtype record"
    if data.get("schema_version") == BASELINE_SCHEMA:
        latency = record.get("T_us")
        if (
            type(latency) not in (float, int)
            or not math.isfinite(latency)
            or latency <= 0
        ):
            return None, "missing or invalid T_us"
        return latency, None
    config = record.get("config", {})
    required = {
        "native_api": f"cv::cuda::{op_name}",
        "output_preallocated": True,
        "output_dtype": row["dtype"],
        # The legacy OpenCV CUDA baseline does not record tensor contiguity.
        **{key: value for key, value in row["params"].items() if key != "contiguous"},
    }
    if any(
        key not in config or config[key] != value for key, value in required.items()
    ):
        return None, "incompatible OpenCV CUDA configuration"
    latency = record.get("T_us")
    if type(latency) not in (float, int) or not math.isfinite(latency) or latency <= 0:
        return None, "missing or invalid T_us"
    return latency, None
