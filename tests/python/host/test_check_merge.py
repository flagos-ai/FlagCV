# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify acceptance CLI forwarding and report semantics without a GPU."""

import json
import sys

import pytest

from benchmark.result import comparison
from tools import check_merge
from workloads.core import PYTHON_OPERATORS, python_cases


@pytest.mark.parametrize(
    "failure", [None, "correctness", "missing_suite", "missing_case"]
)
def test_forward_target_profile_and_summarize_cases(tmp_path, monkeypatch, failure):
    output, target, base = (
        tmp_path / name for name in ("status", "target.json", "base.json")
    )
    commands = []
    states = iter([
        ("passed", 0.10, 9.0, None, None),
        ("unavailable", None, 0.20, None, None),
        ("unavailable", None, None, 6.0, None),
        ("unavailable", None, None, None, "external timing protocol differs"),
        ("failed", None, 9.0, None, None),
    ])

    def run(command, **kwargs):
        commands.append(command)
        if "--install" in command:
            (output / "install-before-relocation").mkdir()
        if "--target-profile" in command:
            report = {}
            for op in PYTHON_OPERATORS:
                if op == "inRange" and failure == "missing_suite":
                    continue
                rows = []
                for _, row in python_cases(op):
                    status, native, equivalent, raw, reason = next(
                        states, ("unavailable", None, None, None, None)
                    )
                    formal = comparison(
                        status,
                        native,
                        dict(
                            compared_speedup=equivalent,
                            base_raw_speedup=raw,
                            base_miss_reason=reason,
                        ),
                    )
                    rows.append(
                        dict(
                            row,
                            accuracy_checked=(
                                failure != "correctness" or op != "inRange"
                            ),
                            native_status=status,
                            kernel_dispatch={"variant": "fixture"},
                            latency=1.0,
                            latency_samples_ms=[1.0],
                            **formal,
                        )
                    )
                if op == "blobFromImagesWithParams" and failure == "missing_case":
                    rows.pop()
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
    monkeypatch.setattr(check_merge, "read_cpp", lambda path: (
        {}, {"key": {"native_status": "unavailable", "op": "add"}}, range(3)))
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
            "--base-data",
            str(base),
            "--target-profile",
            str(target),
        ],
    )
    assert check_merge.main() == (1 if failure else 0)
    [benchmark] = [command for command in commands if "--target-profile" in command]
    assert "benchmark/python" in benchmark
    [device] = [cmd for cmd in commands if "--junitxml" in cmd and "--builtin" in cmd]
    assert str(check_merge.ROOT / "tests/python/test_add.py") in device
    assert not any("tests/python/host/" in arg for arg in device)
    assert benchmark[-4:] == ["--base-data", str(base), "--target-profile", str(target)]
    acceptance = json.loads((output / "acceptance.json").read_text())
    assert acceptance["target_profile"] == str(target)
    if failure:
        assert acceptance["status"] == "failed"
        return
    assert acceptance["status"] == "passed"
    case_count = sum(1 for op in PYTHON_OPERATORS for _ in python_cases(op))
    assert acceptance["python_cases"] == case_count
    assert acceptance["python_cases_by_operator"]["inRange"] == 6
    assert acceptance["python_cases_by_operator"]["findContours"] == 8
    assert acceptance["python_cases_by_operator"]["blobFromImagesWithParams"] == 12
    assert acceptance["cpp_cases_by_operator"] == {"add": 1}
    assert acceptance["cpp_native_statuses"] == {"unavailable": 1}
    assert acceptance["python_comparisons"] == {
        "cases": case_count,
        "statuses": {"passed": 2, "raw_only": 1, "incomparable": 1, "failed": 1,
                     "missing": case_count - 5},
        "native_statuses": {"passed": 1, "unavailable": case_count - 2, "failed": 1},
        "comparisons": {"origin": {"count": 1, "mean": 0.10},
                        "nv_baseline": {"count": 1, "mean": 0.20}},
    }
