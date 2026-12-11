# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run representative installed Imgproc cases from the pytest/Optest entry points."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers.baseline import comparison
from helpers.benchmark_protocol import PROFILES
from workloads.imgproc import representative_cases


def installed_cases():
    return [
        pytest.param(name, ids, marks=getattr(pytest.mark, name), id=name)
        for name, ids in representative_cases().items()
    ]


def run_installed(request, tmp_path, case_ids, *, verify_only):
    prefix = os.environ.get("FLAGCV_IMGPROC_PREFIX")
    if not prefix:
        pytest.skip("Set FLAGCV_IMGPROC_PREFIX to a relocated Imgproc installation")
    if request.config.getoption("ref_as_candidate") or request.config.getoption(
        "override"
    ):
        pytest.skip("Installed Imgproc cases exercise the packaged candidate")
    prefix = Path(prefix).resolve()
    manifests = list(prefix.glob("**/flagcv/benchmark/imgproc/live-install.json"))
    if len(manifests) != 1:
        raise ValueError("expected one installed Imgproc benchmark package")
    data = manifests[0].parents[2]
    report = tmp_path / "imgproc.json"
    profile = request.config.getoption("benchmark_profile")
    command = [
        sys.executable,
        str(data / "benchmark" / "imgproc_live.py"),
        "--prefix",
        str(prefix),
        "--output",
        str(report),
        "--profile",
        profile,
    ]
    if verify_only:
        command.append("--verify-only")
    else:
        if request.config.getoption("baseline") == "none":
            command.extend(("--baseline", "none"))
        for option in ("warmup", "iter"):
            if (value := request.config.getoption(f"--{option}")) is not None:
                command.extend((f"--{option}", str(value)))
        samples = request.config.getoption("benchmark_samples")
        if samples != PROFILES[profile].samples:
            command.extend(("--benchmark-samples", str(samples)))
    if device_uuid := os.environ.get("FLAGCV_IMGPROC_DEVICE_UUID"):
        command.extend(("--device-uuid", device_uuid))
    for case_id in case_ids:
        command.extend(("--case", case_id))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (str(data), str(data / "compiler"), env.get("PYTHONPATH", ""))
    )
    subprocess.run(command, env=env, check=True)
    result = json.loads(report.read_text())
    if (
        result["status"] != "PASS"
        or [row["case"] for row in result["rows"]] != case_ids
    ):
        raise ValueError("installed Imgproc report does not cover the requested cases")
    request.config._evaluation.calls += len(result["rows"])
    return result


def benchmark_details(operator, report):
    rows = []
    for row in report["rows"]:
        result = row["python"]
        times = result.get("event_us") or {"flagcv": result["flagcv_us"]}
        baseline = times.get(
            "baseline", times.get("opencv_cuda", result.get("opencv_cuda_us"))
        )
        rounds = result.get("pairs") or result.get("samples")
        comparable = result["classification"] == "COMPARABLE"
        speedup = result["ratio"] if comparable else None
        native_status = {
            "COMPARABLE": "passed",
            "SEMANTICS_DIFFER": "not_equivalent",
            "NATIVE_LAYOUT_CHANGED": "not_equivalent",
        }.get(result["classification"], "unavailable")
        native_reason = None if comparable else result["classification"]
        if report.get("baseline") == "none":
            native_status, native_reason = "disabled", "native timing disabled"
        rows.append(
            {
                "case_id": row["case"],
                "shape_detail": row["case"],
                "config": {"op_name": operator, "fixture": row["fixture"]["data"]},
                "latency": times["flagcv"] / 1000,
                "latency_samples_ms": [sample["flagcv"] / 1000 for sample in rounds],
                "latency_base": baseline / 1000 if comparable else None,
                "speedup": speedup,
                "timing_protocol": report["python_timing_protocol"],
                "timing_parameters": report.get("python_timing"),
                "native_status": native_status,
                "native_reason": native_reason,
                **comparison(
                    native_status,
                    speedup,
                    {
                        "compared_speedup": None,
                        "base_raw_speedup": None,
                        "base_miss_reason": "missing qualified external baseline",
                    },
                ),
            }
        )
    return [{"dtype": "mixed", "result": rows}]
