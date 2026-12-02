# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Selection records are authoritative, independent of performance measurements."""

import json

import pytest

from benchmark.cpp.run import selections
from workloads.image_cases import PROFILES, cases


def test_workloads_do_not_choose_the_performance_backend():
    assert all("performance_baseline" not in c for op in PROFILES for c in cases(op))


def test_native_decisions_are_preserved_without_inferring_from_dtype(tmp_path):
    first = dict(
        case_id="resize-int32-copy",
        backend="cuda",
        reason="cuda_probe_succeeded",
        detail="",
        opencv_version="test",
    )
    second = dict(
        case_id="resize-int32-reduced",
        backend="cpu",
        reason="unsupported_cuda_workload",
        detail="Unsupported input type",
        opencv_version="test",
    )
    log = tmp_path / "selection.log"
    log.write_text("\n".join("BASELINE " + json.dumps(row) for row in (first, second)))
    assert selections(log) == {first["case_id"]: first, second["case_id"]: second}


@pytest.mark.parametrize("invalid", ["duplicate", "unknown_backend"])
def test_invalid_decisions_are_rejected(tmp_path, invalid):
    row = dict(case_id="case", backend="cuda" if invalid == "duplicate" else "unknown")
    text = "BASELINE " + json.dumps(row) + "\n"
    log = tmp_path / "selection.log"
    log.write_text(text * (2 if invalid == "duplicate" else 1))
    with pytest.raises(RuntimeError, match="Invalid or duplicate"):
        selections(log)


@pytest.mark.parametrize("backend", ["cpu", "cuda", "error"])
@pytest.mark.parametrize("op", ["resize", "add", "flip"])
def test_python_runner_obeys_native_selection_and_propagates_errors(
    monkeypatch, backend, op
):
    # No CUDA or timer is executed: this verifies the harness wiring only.
    from contextlib import nullcontext
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from benchmark.python import image

    events = []
    decision = dict(backend=backend, reason="native_probe", detail="test")

    class Reference:
        def __init__(self, case, source, maps=(), second=None):
            assert source is args[0]
            assert second is (args[1] if op == "add" else None)
            assert maps == ()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run(self):
            events.append("reference")

    class Baseline(Reference):
        def select_backend(self, stream):
            events.append("select")
            if backend == "error":
                raise RuntimeError("CUDA execution failed")
            return decision

        def cpu_ms(self):
            events.append("cpu")
            return 1.0  # Synthetic test value; never measured or recorded.

        def run(self, stream=None):
            events.append("gpu")

    def collect(calls, *args):
        events.append("collect")
        for call in calls.values():
            call()
        return {name: {"T_us": 1.0} for name in calls}

    monkeypatch.setattr(image, "ImageReference", Reference)
    monkeypatch.setattr(image, "ImageBaseline", Baseline)
    monkeypatch.setattr(image, "compare_output", lambda *args: None)
    monkeypatch.setattr(image, "measure_many", collect)
    monkeypatch.setattr(image.Path, "mkdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *args: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "Stream", lambda **kwargs: SimpleNamespace(cuda_stream=1)
    )
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *args: SimpleNamespace(cuda_stream=1)
    )

    class Candidate:
        source = "override"

        def __call__(self, *args):
            events.append("candidate")

    options = {"output": "unused.json", "baseline": "opencv-cuda"}
    config = SimpleNamespace(
        getoption=options.__getitem__, _evaluation=SimpleNamespace(timings=0)
    )
    case = cases(op)[0]
    args = (SimpleNamespace(device="cuda"), object(), case)
    if backend == "error":
        with pytest.raises(RuntimeError, match="CUDA execution failed"):
            image.time_image(config, case, Candidate(), args)
        assert "collect" not in events and "cpu" not in events
    else:
        result = image.time_image(config, case, Candidate(), args)
        assert result["baseline"] == backend
        assert result["baseline_selection"] == decision
        assert ("cpu" in events) == (backend == "cpu")
        assert ("gpu" in events) == (backend == "cuda")
        assert events.index("select") < events.index("collect")
