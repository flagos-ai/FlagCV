# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for independent workload selection and paired timing."""

from importlib import import_module
from types import SimpleNamespace

import pytest

from benchmark.python.cupti import kernel_spans
from benchmark.result import comparison
from workloads.image_cases import PROFILES, cases


@pytest.mark.parametrize("base_data", [None, "saved-baseline.json"])
@pytest.mark.parametrize("op", tuple(PROFILES))
def test_baseline_source_does_not_select_workloads(
    monkeypatch, base_data, op
):
    module = import_module("benchmark.python.test_" + op + "_benchmark")
    from benchmark.python import image

    captured = {}
    monkeypatch.setattr(image, "run", lambda *args, **kwargs: captured.update(kwargs))
    options = {"base_data": base_data}
    getattr(module, "test_" + op + "_benchmark")(
        None, SimpleNamespace(getoption=options.__getitem__)
    )
    assert captured["cases"] == cases(op)
    assert captured["make_inputs"] is image.make_case_inputs
    assert captured["precheck"] is image.validate_image


@pytest.mark.parametrize("op", tuple(PROFILES))
def test_correctness_and_benchmark_use_the_same_cases(monkeypatch, op):
    from benchmark.python import image

    captured = {}
    monkeypatch.setattr(image, "run", lambda *args, **kwargs: captured.update(kwargs))
    image.run_image(None, SimpleNamespace(getoption=lambda _: "acceptance"), op)
    module = import_module("tests.python.test_" + op)
    function = getattr(module, "test_" + op)
    parametrization = next(
        m for m in function.pytestmark if m.name == "parametrize"
    )
    assert parametrization.args[0] == "case"
    assert parametrization.args[1] == captured["cases"]
    assert captured["cases"] == cases(op)


def test_native_manifest_serializes_the_complete_shared_matrix(tmp_path):
    import json
    import subprocess
    import sys

    destination = tmp_path / "cases.jsonl"
    subprocess.run(
        [
            sys.executable, "-m", "workloads.image_cases",
            str(destination), "--json-lines",
        ],
        check=True,
    )
    native = [json.loads(line) for line in destination.read_text().splitlines()]
    expected = [case for op in PROFILES for case in cases(op)]
    assert native == expected
    assert len(native) == len({case["case_id"] for case in native}) == 284


@pytest.mark.parametrize("recorded", ["legacy", "cupti"])
@pytest.mark.parametrize("valid", [False, True])
def test_recorded_baseline_checks_before_timing(monkeypatch, recorded, valid):
    import json
    from pathlib import Path

    from baseline.recorded import BASELINE_SCHEMA
    from benchmark.python import cupti, runner
    from workloads.threshold import describe

    case = cases("threshold")[0]
    state = SimpleNamespace(records=[], calls=0, timings=0)
    events, outputs = [], []

    class Candidate:
        source = "override"

        def __call__(self, *args):
            state.calls += 1

    candidate = Candidate()

    def precheck(case, function, args):
        events.append("check")
        function(*args)
        assert valid, "Invalid candidate output"

    def measure(function, *args):
        events.append("measure")
        function()
        return {"T_us": 1.0}  # Synthetic; no device timing.

    data = (
        {}
        if recorded == "legacy"
        else {
            "schema_version": BASELINE_SCHEMA,
            "candidate_timing": cupti.PROTOCOL,
            "device": "test-device",
        }
    )
    options = dict(
        list_cases=False,
        case_id=[],
        device="cpu",
        profile_only=False,
        base_data=SimpleNamespace(read_text=lambda: json.dumps(data)),
        output=Path("unused.json"),
    )
    config = SimpleNamespace(getoption=options.__getitem__, _evaluation=state)
    request = SimpleNamespace(
        node=SimpleNamespace(nodeid="test-recorded"),
        getfixturevalue=lambda name: candidate,
    )
    monkeypatch.setattr(runner, "emit", lambda config, output: outputs.append(output))
    monkeypatch.setattr(cupti, "device_identity", lambda device: "test-device")
    monkeypatch.setattr(cupti, "measure", measure)
    monkeypatch.setattr(
        runner,
        "_measure_ms",
        lambda function, args: measure(lambda: function(*args))["T_us"],
    )
    monkeypatch.setattr(runner, "lookup_baseline", lambda *args: (1.0, None))
    monkeypatch.setattr(
        runner,
        "baseline_record",
        lambda *args: {"native_api": "cv::cuda::threshold", "native_backend": "cuda"},
    )

    def run():
        runner.run(
            request,
            config,
            op_name="threshold",
            cases=[case],
            make_inputs=lambda *args: (SimpleNamespace(device="cpu"),),
            describe=describe,
            baseline_tensor="src",
            precheck=precheck,
            timer=lambda *args: pytest.fail("Live timer used for saved baseline"),
        )

    if valid:
        run()
        assert events == ["check", "measure"]
        assert outputs[0]["threshold"]["details"][0]["result"][0]["accuracy_checked"]
    else:
        with pytest.raises(AssertionError, match="Invalid candidate output"):
            run()
        assert events == ["check"] and not outputs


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


@pytest.mark.parametrize("baseline", ["cpu", "cuda", None])
def test_interfaces_emit_the_same_units_and_comparison_fields(baseline):
    case = cases("threshold")[0]
    baseline_us = 3.25 if baseline else None
    python = comparison(case, "python", 2.0, baseline_us, baseline)
    cpp = comparison(case, "cpp", 2.0, baseline_us, baseline)
    assert python.pop("interface") == "python"
    assert cpp.pop("interface") == "cpp"
    assert python == cpp
    assert python["speedup"] == (1.625 if baseline else None)
    assert python["baseline_timing_method"] == (
        "cpu_wall_clock"
        if baseline == "cpu"
        else "cupti_kernel_span" if baseline == "cuda" else None
    )


def test_comparison_rejects_invalid_or_missing_baseline_metadata():
    case = cases("threshold")[0]
    with pytest.raises(ValueError):
        comparison(case, "python", 1, float("nan"), "cuda")
    with pytest.raises(ValueError):
        comparison(case, "python", 1, 2, None)
