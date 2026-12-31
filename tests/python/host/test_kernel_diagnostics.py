# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from benchmark.result import comparison, external_result
from benchmark.kernel_diagnostics import (
    DRAM_CALIBRATION_PROTOCOL,
    KERNEL_TARGET_PROTOCOL,
)
from runtime.identity import identify
from workloads.core import python_cases, shape_key


@pytest.mark.parametrize("vendor,chip", [("hygon", "BW1000"), ("amd", "W7900D")])
@pytest.mark.parametrize(
    "variant",
    [
        "valid",
        "warm",
        "dispatch",
        "uuid",
        "cache",
        "missing_duration",
        "malformed_trace",
        "malformed_calibration",
    ],
)
def test_kernel_transfer_is_independent_of_event_latency(
    tmp_path, vendor, chip, variant
):
    row = next(iter(python_cases("add")))[1]
    config = row["config"]
    dispatch = {"artifact_hash": "candidate"}
    props = (
        {"name": "BW", "arch": "gfx936", "compute_units": 80}
        if vendor == "hygon"
        else {"name": "AMD Radeon PRO W7900D", "arch": "gfx1100", "compute_units": 48}
    )
    target = identify(vendor, {**props, "uuid": "card0", "l2_bytes": 2000}, chip)
    assert target["chip"] == ("BW1000" if vendor == "hygon" else None)
    reference = {
        "config": config,
        "timing_protocol": "reference-event",
        "latency_ms": 0.040,
        "num_kernels": 1,
        "U_mem": 80,
        "U_cuda": 10,
        "U_tensor": 0,
        "per_kernel": [
            {
                "T_us": 40,
                "kernel_duration_us": 10,
                "U_mem": 80,
                "U_cuda": 10,
                "U_tensor": 0,
            }
        ],
        "resource_profile": {
            "source": "ncu",
            "cache_control": "all",
            "repetitions": 1,
            "metrics": ["gpu__time_duration.sum"],
            "kernel_duration_us": 10,
            "dram_bytes": 6000,
            "working_set_bytes": 6000,
            "reference_l2_bytes": 4000,
        },
    }
    measured = {
        **target,
        "chip": chip,
        "config": config,
        "kernel_dispatch": dispatch,
        "kernel_trace": {
            "source": "kineto",
            "duration_us": 32,
            "protocol": KERNEL_TARGET_PROTOCOL,
        },
    }
    data = {
        "_environment": {
            "reference_chip": "H100 80GB HBM3",
            "hardware": {"gpu": {"name": "NVIDIA H100 80GB HBM3"}},
        },
        "_scaling_factors": {
            "reference_chip": "H100 80GB HBM3",
            "source_specs": "specs.json",
            "chips": [
                {
                    "vendor": "nvidia",
                    "chip": "H100 80GB HBM3",
                    "measured": {"bandwidth_gbps": 1},
                },
                {"vendor": vendor, "chip": chip, "measured": {"bandwidth_gbps": 0.5}},
            ],
        },
        "_kernel_dram_calibration": {
            "protocol": DRAM_CALIBRATION_PROTOCOL,
            "reference": {
                "chip": "H100 80GB HBM3",
                "bandwidth_gbps": 3000,
                "largest_cache_bytes": 4000,
                "evidence": "h100.csv",
            },
            "targets": [
                {
                    **target,
                    "chip": chip,
                    "bandwidth_gbps": 1000,
                    "evidence": "target.csv",
                    "largest_cache_bytes": 4000,
                }
            ],
        },
        "add": {"shapes": {shape_key(config): {row["dtype"]: reference}}},
    }
    if variant == "warm":
        measured["kernel_trace"]["protocol"] = "warm-cache"
    elif variant == "dispatch":
        measured["kernel_dispatch"] = {"artifact_hash": "other"}
    elif variant == "uuid":
        measured["uuid"] = "other"
    elif variant == "cache":
        # L2 fits neither side, but a target cache beyond L2 can serve this case.
        data["_kernel_dram_calibration"]["targets"][0]["largest_cache_bytes"] = 7000
    elif variant == "missing_duration":
        reference["per_kernel"][0].pop("kernel_duration_us")
        reference["resource_profile"].pop("kernel_duration_us")
    elif variant == "malformed_trace":
        measured["kernel_trace"] = "bad trace"
    elif variant == "malformed_calibration":
        data["_kernel_dram_calibration"]["targets"] = None
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data))
    result = external_result(
        path, row, 0.020, "different-event", target, measured, dispatch=dispatch
    )
    assert result["base_raw_speedup"] is None
    assert result["compared_speedup"] is None
    assert comparison("passed", 1.20, result)["formal_speedup"] == 1.20
    assert result["base_kernel_duration_us"] == (
        None if variant == "missing_duration" else 10
    )
    event_only = external_result(path, row, 0.020, "reference-event", target)
    with_trace = external_result(
        path, row, 0.020, "reference-event", target, measured, dispatch=dispatch
    )
    for field in (
        "base_latency_ms",
        "base_raw_speedup",
        "base_scaling_factor",
        "compared_speedup",
        "normalization",
        "base_miss_reason",
    ):
        assert with_trace[field] == event_only[field]
    if variant == "valid":
        assert result["base_kernel_raw_speedup"] == pytest.approx(10 / 32)
        assert result["equivalent_kernel_us"] == pytest.approx(30)
        assert result["normalized_kernel_speedup"] == pytest.approx(30 / 32)
        assert with_trace["compared_speedup"] == (4 if vendor == "hygon" else None)
        assert with_trace["normalized_kernel_speedup"] == pytest.approx(30 / 32)
    else:
        assert result["normalized_kernel_speedup"] is None
        assert result["kernel_comparison_reason"]
