# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify case matching and native priority without requiring either GPU."""

import json

import pytest

from benchmark.result import comparison, external_result, summarize
from benchmark.protocol import PROFILES
from runtime.identity import identify
from workloads.core import case_id, python_cases, shape_key

PROTOCOL = PROFILES["default"].name


def test_extended_inventory_keeps_distinct_outputs_and_operator_names():
    counts = {"findContours": 8, "inRange": 6, "blobFromImagesWithParams": 12}
    for op, count in counts.items():
        rows = [row for _, row in python_cases(op)]
        assert len(rows) == len({row["case_id"] for row in rows}) == count
        assert all(row["config"]["op_name"] == op for row in rows)


def test_legacy_copy_proxy_cannot_qualify_in_range(tmp_path):
    row = next(iter(python_cases("inRange")))[1]
    cfg = row["config"]
    target = {"uuid": "test-id", "vendor": "hygon", "chip": "BW1000",
              "arch": "gfx936", "compute_units": 80, "memory_bytes": 1234}
    record = {
        "config": cfg, "latency_ms": .004, "timing_protocol": PROTOCOL,
        "device_transfers": [{
            **target, "target_uuid": target["uuid"],
            "reference_proxy_ms": [1, 1, 1], "target_proxy_ms": [2, 2, 2],
            "target_equivalent_ms": [.04, .04, .04],
            "target_equivalent_api": "fixture", "evidence": "fixture",
        }],
    }
    path = tmp_path / "base.json"
    path.write_text(json.dumps({"inRange": {"shapes": {
        shape_key(cfg): {row["dtype"]: record},
    }}}))
    result = external_result(path, row, .002, PROTOCOL, target)
    assert result["base_raw_speedup"] == 2.0
    assert result["compared_speedup"] is None
    assert comparison("unavailable", None, result)["formal_status"] == "raw_only"


@pytest.fixture
def fixture_data(tmp_path):
    cases = [row for _, row in python_cases("flip")][:3]
    rows = {}
    for index, row in enumerate(cases):
        cfg = row["config"]
        rows[shape_key(cfg)] = {
            row["dtype"]: {
                "config": cfg,
                "latency_ms": 0.004 + 0.001 * index,
                "timing_protocol": PROTOCOL,
                "resource_profile": {
                    "source": "ncu",
                    "cache_control": "all",
                    "metrics": ["fixture"],
                    "repetitions": 1,
                    "kernel_duration_us": 6,
                    "dram_bytes": 4096,
                    "working_set_bytes": 4096,
                    "reference_l2_bytes": 2048,
                },
                # The short kernel is compute-heavy. The aggregate is memory-bound.
                "per_kernel": [
                    {"T_us": 3, "U_mem": 90, "U_cuda": 40, "U_tensor": 0},
                    {"T_us": 1, "U_mem": 20, "U_cuda": 90, "U_tensor": 0},
                ],
            }
        }
    data = {
        "flip": {"shapes": rows},
        "_environment": {
            "reference_chip": "H20",
            "hardware": {"gpu": {"name": "NVIDIA H20"}},
        },
        "_scaling_factors": {
            "reference_chip": "H20",
            "source_specs": "test-specs.json",
            "chips": [
                {
                    "chip": "H20",
                    "vendor": "nvidia",
                    "measured": {"bandwidth_gbps": 1.0},
                },
                {
                    "chip": "BW1000",
                    "vendor": "hygon",
                    "measured": {"bandwidth_gbps": 0.50},
                },
            ],
        },
    }
    return tmp_path / "base.json", data, cases


def test_equal_shapes_keep_distinct_codes_and_configs(fixture_data):
    path, data, cases = fixture_data
    path.write_text(json.dumps(data))
    assert len({row["case_id"] for row in cases}) == 3
    assert len({shape_key(row["config"]) for row in cases}) == 3
    matched = [external_result(path, row, 0.002, PROTOCOL) for row in cases]
    assert [r["base_raw_speedup"] for r in matched] == pytest.approx([2.0, 2.5, 3.0])
    cfg = cases[0]["config"]
    assert all(
        case_id(candidate) != case_id(cfg) and shape_key(candidate) != shape_key(cfg)
        for candidate in (
            {**cfg, "layout": "pitched"},
            {**cfg, "params": {**cfg["params"], "mask": "mixed"}},
        )
    )
    assert external_result(path, cases[0], 0.002, "long")["base_miss_reason"] == (
        "external timing protocol differs"
    )


@pytest.mark.parametrize(
    "mismatch",
    [
        "none",
        "reference_only",
        "denominator",
        "precision",
        "config",
        "target_model",
        "working_set",
        "launch",
        "legacy",
        "factor",
        "cache",
        "short",
        "dram_missing",
    ],
)
def test_requires_matched_measured_factor(fixture_data, mismatch):
    path, data, cases = fixture_data
    row = cases[0]
    base = data["flip"]["shapes"][shape_key(row["config"])][row["dtype"]]
    if mismatch == "denominator":
        data["_scaling_factors"]["reference_chip"] = "H800"
    elif mismatch == "config":
        base["config"] = {**row["config"], "output": "allocated"}
    elif mismatch == "working_set":
        base["resource_profile"]["working_set_bytes"] = 1024
    elif mismatch == "launch":
        base["resource_profile"][
            "exclusion"
        ] = "launch overhead dominates the measured call"
    elif mismatch == "short":
        base["resource_profile"]["kernel_duration_us"] = 1
        base["per_kernel"] = [{"T_us": 1, "U_mem": 45, "U_cuda": 20, "U_tensor": 0}]
    elif mismatch == "dram_missing":
        base["resource_profile"]["dram_bytes"] = 0
    elif mismatch == "legacy":
        del base["resource_profile"]
    elif mismatch == "factor":
        data["_scaling_factors"]["chips"][1]["measured"]["bandwidth_gbps"] = float(
            "inf"
        )
    elif mismatch == "cache":
        del base["resource_profile"]["reference_l2_bytes"]
    resource = {"T_us": 5, "U_mem": 90, "U_cuda": 10, "U_tensor": 0}
    if mismatch == "precision":
        resource.update(U_mem=10, U_cuda=90)
    path.write_text(json.dumps(data))
    target = identify(
        "hygon",
        {"name": "BW", "arch": "gfx936", "compute_units": 80, "l2_bytes": 2048},
        "BW1101" if mismatch == "target_model" else "BW1000",
    )
    profile = {
        **target,
        "per_kernel": [resource],
        "timing_protocol": PROTOCOL,
        "config": row["config"],
        "resource_profile": {"source": "fixture", "cache_control": "all"},
    }
    if mismatch in ("reference_only", "short", "working_set", "cache"):
        profile = None
    result = external_result(path, row, 0.002, PROTOCOL, target, profile)
    if mismatch in ("none", "reference_only", "short", "working_set", "cache"):
        assert result["compared_speedup"] == 4.0
        assert result["base_miss_reason"] is None
        assert result["normalization"]["basis"] == (
            "dual_profile" if profile else "nvidia_reference"
        )
        if mismatch == "working_set":
            assert result["normalization"]["working_set_fits_reference_l2"]
            assert result["normalization"]["working_set_fits_target_l2"]
    else:
        assert result["compared_speedup"] is None
        assert result["base_miss_reason"]
        assert result["base_raw_speedup"] == (None if mismatch == "config" else 2.0)


@pytest.mark.parametrize(
    "name,arch,units",
    [
        ("BW", "gfx938", 80),
        ("BW", "gfx936", 64),
        ("BW1101", "gfx936", 80),
        ("unknown", "gfx936", 80),
        ("BW", None, None),
    ],
)
def test_scheduler_label_is_not_device_identity(name, arch, units):
    assert (
        identify(
            "hygon", {"name": name, "arch": arch, "compute_units": units}, "BW1000"
        )["chip"]
        is None
    )


def test_successful_native_wins_and_failure_preserves_null_ratio():
    external = {
        "compared_speedup": 2.0,
        "base_raw_speedup": 3.0,
        "base_miss_reason": None,
    }
    native = comparison("passed", 0.8, external)
    failed = comparison("failed", None, external)
    equivalent = comparison("unavailable", None, external)
    without_scale = comparison(
        "unavailable", None, {**external, "compared_speedup": None}
    )
    assert native["formal_speedup"] == 0.8
    assert failed["formal_status"] == "failed" and failed["formal_speedup"] is None
    assert equivalent["formal_speedup"] == 2.0
    assert without_scale["formal_status"] == "raw_only"
    assert summarize([native, failed, equivalent, without_scale]) == {
        "cases": 4,
        "statuses": {"passed": 2, "failed": 1, "raw_only": 1},
        "native_statuses": {},
        "comparisons": {
            "origin": {"count": 1, "mean": 0.8},
            "nv_baseline": {"count": 1, "mean": 2.0},
        },
    }
