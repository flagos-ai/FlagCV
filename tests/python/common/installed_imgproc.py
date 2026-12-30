# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run Prepared Imgproc cases from a build tree or installation."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmark.imgproc_live import installed_package
from benchmark.protocol import PROFILES
from workloads.imgproc import representative_cases


ROOT = Path(__file__).resolve().parents[3]


def installed_cases():
    return [
        pytest.param(name, ids, marks=getattr(pytest.mark, name), id=name)
        for name, ids in representative_cases().items()
    ]


@pytest.fixture(scope="session")
def imgproc_build(pytestconfig, _candidate_runtime):
    """Reuse an explicit build or build the shared runners once per session."""
    vendor = _candidate_runtime.vendor
    if _candidate_runtime.device not in ("cuda", "cuda:0"):
        raise pytest.UsageError("Select one visible Imgproc GPU and use cuda:0")
    if path := os.environ.get("FLAGCV_BUILD_DIR"):
        return Path(path).resolve(), vendor
    build = pytestconfig.cache.mkdir("imgproc") / vendor
    configure = [
        "cmake", "-S", str(ROOT), "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release", "-DFLAGCV_BUILD_TESTS=OFF",
        "-DFLAGCV_BUILD_BENCHMARKS=ON", f"-DFLAGCV_BACKENDS={vendor}",
        f"-DFLAGCV_BENCHMARK_IMGPROC_BACKEND={vendor}",
        f"-DPython3_EXECUTABLE={sys.executable}",
    ]
    for key, var in (
        ("hip_DIR", "HIP_CMAKE_DIR"),
        ("CUDAToolkit_ROOT", "CUDA_HOME"),
        ("OpenCV_DIR", "OpenCV_DIR"),
        ("FLAGCV_BENCHMARK_SOURCE_ID", "FLAGCV_BENCHMARK_SOURCE_ID"),
    ):
        if value := os.environ.get(var):
            configure.append(f"-D{key}={value}")
    subprocess.run(configure, check=True)
    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or "4"
    subprocess.run(
        ["cmake", "--build", str(build), "--target", "flagcv_imgproc_live",
         "--parallel", jobs],
        check=True,
    )
    return build, vendor


def run_installed(request, tmp_path, case_ids, *, verify_only):
    """Honor an explicit installation before selecting a build directory."""
    prefix = os.environ.get("FLAGCV_IMGPROC_PREFIX")
    if request.config.getoption("ref_as_candidate") or request.config.getoption(
        "override"
    ):
        pytest.skip("Imgproc cases exercise the built-in candidate")
    if prefix:
        prefix = Path(prefix).resolve()
        data = installed_package(prefix).parents[1]
        location = ["--prefix", str(prefix)]
    else:
        build, vendor = request.getfixturevalue("imgproc_build")
        data = ROOT
        location = ["--build-dir", str(build), "--backend", vendor]
    report = tmp_path / "imgproc.json"
    profile = request.config.getoption("benchmark_profile")
    command = [
        sys.executable,
        str(data / "benchmark" / "imgproc_live.py"),
        *location,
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
        raise ValueError("Imgproc report does not cover the requested cases")
    request.config._evaluation.calls += len(result["rows"])
    return result
