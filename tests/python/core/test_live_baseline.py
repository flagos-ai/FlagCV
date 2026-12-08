# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check validation order and failure propagation without a GPU or profiler."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmark.python import image
from workloads.image_cases import cases


@pytest.fixture
def setup(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    case = cases("add")[0]
    args = (torch.ones(2, 3), torch.ones(2, 3), torch.empty(2, 3))
    events = []

    class Reference:
        op = "add"

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run(self):
            events.append("reference")

        def output(self, dst):
            return torch.full_like(dst, 2)

    monkeypatch.setattr("tests.python.common.image_correctness.ImageReference", Reference)
    options = dict(
        benchmark_profile="default",
        warmup=None,
        benchmark_samples=3,
        benchmark_iterations=None,
        output=tmp_path / "out.json",
    )
    config = SimpleNamespace(
        getoption=options.get,
        _evaluation=SimpleNamespace(timings=0),
        _flagcv_runtime=SimpleNamespace(vendor="nvidia"),
    )
    monkeypatch.setattr("runtime.identity.observe", lambda *args: {})
    return case, args, events, config


@pytest.mark.parametrize("broken", ["output", "mutation", "return"])
def test_invalid_candidate_fails_before_baseline_and_timing(setup, monkeypatch, broken):
    case, args, events, config = setup

    def candidate(a, b, dst):
        dst.copy_(a + b)
        if broken == "output":
            dst.zero_()
        if broken == "mutation":
            a.zero_()
        return None if broken == "return" else dst

    candidate.source = "override"
    monkeypatch.setattr(
        image,
        "native_comparator",
        lambda *a: pytest.fail("Comparator created before validation"),
    )
    monkeypatch.setattr(
        image, "measure_api", lambda *a: pytest.fail("Invalid output timed")
    )
    with pytest.raises(AssertionError):
        image.time_image(config, case, candidate, args)
    assert events == ["reference"] and config._evaluation.timings == 0


def test_baseline_failure_propagates_without_timing_or_fallback(setup, monkeypatch):
    case, args, events, config = setup

    def candidate(a, b, dst):
        return dst.copy_(a + b)

    candidate.source = "override"

    @contextmanager
    def broken(*args):
        raise RuntimeError("native execution failed")
        yield

    monkeypatch.setattr(image, "native_comparator", broken)
    monkeypatch.setattr(
        image, "measure_api", lambda *a: pytest.fail("Failed baseline timed")
    )
    with pytest.raises(RuntimeError, match="native execution failed"):
        image.time_image(config, case, candidate, args)
    assert config._evaluation.timings == 0


@pytest.mark.parametrize("backend", ["cuda", "cpu"])
def test_api_is_collected_without_profiler_before_device_time(
    setup, monkeypatch, backend
):
    case, args, events, config = setup

    def candidate(a, b, dst):
        return dst.copy_(a + b)

    candidate.source = "override"

    @contextmanager
    def native(*args):
        try:
            yield lambda: events.append("native"), dict(
                backend=backend, status="passed", reason="fixture"
            )
        finally:
            events.append("closed")

    def api(calls, *args):
        events.append("api")
        assert calls["baseline"][1] == (backend == "cuda")
        return {
            name: dict(
                T_us=10 if name == "candidate" else 30,
                method="wall_clock",
                sample_means_us=[10 if name == "candidate" else 30],
            )
            for name in calls
        }

    def device(calls, *args):
        events.append("device")
        assert ("baseline" in calls) == (backend == "cuda")
        return {
            name: dict(
                T_us=1 if name == "candidate" else 2,
                method="cupti_kernel_span",
                sample_means_us=[1 if name == "candidate" else 2],
            )
            for name in calls
        }

    monkeypatch.setattr(image, "native_comparator", native)
    monkeypatch.setattr(image, "measure_api", api)
    monkeypatch.setattr(image, "measure_device", device)
    result = image.time_image(config, case, candidate, args)
    assert events == ["reference", "api", "device", "closed"]
    assert result["speedup"] == (2 if backend == "cuda" else 3)
    assert result["accuracy_checked"]


def test_precheck_rejects_unwritten_destination_even_if_initially_correct(setup):
    case, args, _, config = setup
    args[-1].fill_(2)

    def no_write(a, b, dst):
        return dst

    with pytest.raises(AssertionError):
        image.time_image(config, case, no_write, args)
