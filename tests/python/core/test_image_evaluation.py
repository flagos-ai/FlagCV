# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for independent workload selection and paired timing."""

from importlib import import_module
from types import SimpleNamespace

import pytest

from benchmark.python.cupti import kernel_spans
from benchmark.result import comparison
from workloads.image_cases import PROFILES, cases


@pytest.mark.parametrize("op", tuple(PROFILES))
def test_benchmark_uses_shared_workloads(monkeypatch, op):
    module = import_module("benchmark.python.test_" + op + "_benchmark")
    from benchmark.python import image

    captured = {}
    monkeypatch.setattr(image, "run", lambda *args, **kwargs: captured.update(kwargs))
    getattr(module, "test_" + op + "_benchmark")(
        None, SimpleNamespace()
    )
    assert captured["op_name"] == op
    assert captured["make_inputs"] is image.make_case_inputs
    assert captured["timer"] is image.time_image


@pytest.mark.parametrize("op", tuple(PROFILES))
def test_correctness_and_benchmark_use_the_same_cases(monkeypatch, op):
    from benchmark.python import image

    captured = {}
    monkeypatch.setattr(image, "run", lambda *args, **kwargs: captured.update(kwargs))
    image.run_image(None, SimpleNamespace(getoption=lambda _: "acceptance"), op)
    module = import_module("tests.python.test_" + op)
    function = getattr(module, "test_" + op)
    parametrization = next(m for m in function.pytestmark if m.name == "parametrize")
    assert parametrization.args[0] == "case"
    assert parametrization.args[1] == cases(captured["op_name"])
    assert captured["op_name"] == op


def test_native_manifest_serializes_the_complete_shared_matrix(tmp_path):
    import json
    import subprocess
    import sys

    destination = tmp_path / "cases.jsonl"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "workloads.image_cases",
            str(destination),
            "--json-lines",
        ],
        check=True,
    )
    native = [json.loads(line) for line in destination.read_text().splitlines()]
    expected = [case for op in PROFILES for case in cases(op)]
    assert native == expected
    assert len(native) == len({case["case_id"] for case in native}) == 436


def event(name, category, start, duration, **args):
    return dict(
        name=name, cat=category, ph="X", pid=1, tid=1, ts=start, dur=duration, args=args
    )


def test_paired_trace_allows_different_kernels_but_checks_each_implementation():
    events = []
    labels = {}
    for index, (family, count) in enumerate((("triton", 1), ("opencv", 2)) * 2):
        label = f"{family}_{index}"
        start = index * 100
        labels[label] = family
        events += [
            event(label, "user_annotation", start, 50),
            event("launch", "cuda_driver", start + 1, 1, correlation=index),
        ]
        events += [
            event(f"{family}_{i}", "kernel", start + 10 + i * 5, 2, correlation=index)
            for i in range(count)
        ]
    spans = kernel_spans(events, labels, labels)
    assert spans["opencv_1"]["span_us"] == 7
    assert spans["opencv_1"]["kernel_sum_us"] == 4
    assert spans["triton_0"]["kernel_sum_us"] == 2
    # Losing only one kernel in the second OpenCV invocation must fail.
    with pytest.raises(RuntimeError, match="inconsistent kernel coverage"):
        kernel_spans(events[:-1], labels, labels)


@pytest.mark.parametrize("baseline", ["cpu", "cuda", "aten_hip", None])
def test_interfaces_emit_the_same_units_and_comparison_fields(baseline):
    from benchmark.result import result

    case = cases("threshold")[0]
    gpu_method = "device_event" if baseline == "aten_hip" else "cupti_kernel_span"
    device = {"candidate": dict(T_us=2.0, method=gpu_method)}
    api = {"candidate": dict(T_us=10.0, method="wall_clock")}
    if baseline in ("cuda", "aten_hip"):
        device["baseline"] = dict(T_us=3.25, method=gpu_method)
    if baseline:
        api["baseline"] = dict(T_us=20.0, method="wall_clock")
    python = result(case, "python", device, api, baseline)
    cpp = result(case, "cpp", device, api, baseline)
    assert python.pop("interface") == "python"
    assert cpp.pop("interface") == "cpp"
    assert python == cpp
    assert python["baseline"] == baseline
    assert python["baseline_us"] == (20.0 if baseline == "cpu" else 3.25 if baseline else None)
    assert python["speedup"] == (
        2.0 if baseline == "cpu" else 1.625 if baseline else None
    )
    assert python["metrics"]["gpu_time"]["speedup"] == (
        1.625 if baseline in ("cuda", "aten_hip") else None
    )


def test_cpu_cannot_be_compared_to_gpu_execution_time():
    with pytest.raises(ValueError, match="CPU baseline"):
        comparison(cases("threshold")[0], "python", 1, 2, "cpu")


def test_comparison_rejects_invalid_or_missing_baseline_metadata():
    case = cases("threshold")[0]
    with pytest.raises(ValueError):
        comparison(case, "python", 1, float("nan"), "cuda")
    with pytest.raises(ValueError):
        comparison(case, "python", 1, 2, None)


@pytest.mark.parametrize(
    "candidate,method", [(None, "cupti_kernel_span"), (1, "unknown")]
)
def test_comparison_requires_a_measured_duration_and_known_method(candidate, method):
    with pytest.raises(ValueError):
        comparison(cases("threshold")[0], "python", candidate, 2, "cuda", method=method)


def test_result_rejects_mixed_device_timers():
    from benchmark.result import result

    with pytest.raises(ValueError, match="different timing methods"):
        result(
            cases("threshold")[0],
            "python",
            {
                "candidate": dict(T_us=1, method="cupti_kernel_span"),
                "baseline": dict(T_us=2, method="device_event"),
            },
            {},
            "cuda",
        )


@pytest.mark.parametrize("op", tuple(PROFILES))
def test_operator_module_exports_the_shared_matrix_and_input_builder(op):
    from workloads._image_inputs import make_case_inputs

    module = import_module("workloads." + op)
    selected = cases(op)
    assert selected == module.TIMING_CASES
    assert module.make_inputs is make_case_inputs
    # A caller may specialize its case without changing the inventory.
    selected[0]["params"]["private_test_setting"] = 1
    assert "private_test_setting" not in module.TIMING_CASES[0]["params"]
