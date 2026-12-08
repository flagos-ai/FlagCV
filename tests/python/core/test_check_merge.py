# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify acceptance CLI forwarding and report semantics without a GPU."""

import json
import sys

import pytest

from tools import check_merge
from workloads.core import OPERATORS, python_cases


@pytest.mark.parametrize("correct", [True, False])
def test_live_benchmark_and_summarize_cases(tmp_path, monkeypatch, correct):
    output = tmp_path / "status"
    commands = []
    states = iter([("passed", 0.10), ("unavailable", None), ("failed", None)])

    def run(command, **kwargs):
        commands.append(command)
        if "--install" in command:
            (output / "install-before-relocation").mkdir()
        if "benchmark" in command and "--output" in command:
            report = {}
            for op in OPERATORS:
                rows = []
                for _, row in python_cases(op):
                    status, native = next(states, ("unavailable", None))
                    rows.append(
                        dict(
                            row,
                            accuracy_checked=correct,
                            native_status=status,
                            kernel_dispatch={"variant": "fixture"},
                            protocol={"schema_version": "flagcv.timing/v2"},
                            metrics={"gpu_time": {}, "api_latency": {}},
                            latency=1.0,
                            latency_samples_ms=[1.0],
                            speedup=native,
                        )
                    )
                report[op] = {"result": "passed", "details": [{"result": rows}]}
            (output / "python-core.json").write_text(json.dumps(report))
        return check_merge.subprocess.CompletedProcess(command, 0)

    def check_output(command, **kwargs):
        if command[0] == "git":
            return "fixture\n"
        return f"libflagcv.so => {output}/installed/lib/libflagcv.so (0x1)\n"

    monkeypatch.setattr(check_merge.subprocess, "run", run)
    monkeypatch.setattr(check_merge.subprocess, "check_output", check_output)
    monkeypatch.setattr(check_merge.shutil, "copytree", lambda *args: None)
    monkeypatch.setattr(check_merge.shutil, "copy", lambda *args: None)
    monkeypatch.setattr(
        check_merge,
        "read_hip_cpp",
        lambda path: ({}, {"key": {"native_status": "unavailable"}}, range(3)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_merge.py",
            "--profile",
            "hygon",
            "--output",
            str(output),
            "--opencv-dir",
            str(tmp_path),
        ],
    )
    assert check_merge.main() == (0 if correct else 1)
    acceptance = json.loads((output / "acceptance.json").read_text())
    if not correct:
        assert acceptance["status"] == "failed"
        return
    assert acceptance["status"] == "passed"
    assert acceptance["cpp_native_statuses"] == {"unavailable": 1}
    total = sum(1 for op in OPERATORS for _ in python_cases(op))
    assert acceptance["python_comparisons"] == {
        "cases": total,
        "native_statuses": {"passed": 1, "unavailable": total - 2, "failed": 1},
        "compared": 1,
        "performance_pass": 0,
        "mean_speedup": 0.10,
    }
