# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Correctness prechecks, native comparator selection and timing for every op."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import statistics
import time

from benchmark.protocol import configured
from benchmark.python.timing import measure_api, measure_device
from benchmark.result import result
from tests.python.common.image_correctness import validate_image
from tests.python.common.launch_boundary import CURRENT_STREAM_OUT
from workloads._image_inputs import case_tensors, make_case_inputs
from benchmark.python.runner import run


def _check_stream_allocation(function, args):
    import torch

    device = args[0].device
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        output = function(*args)
        return (
            output is args[-1]
            and torch.cuda.current_stream(device) == stream
            and torch.cuda.max_memory_allocated(device) == before
        )


def _aten_candidate_boundary(candidate, args):
    return getattr(
        candidate, "execution_boundary", None
    ) is CURRENT_STREAM_OUT and _check_stream_allocation(candidate, args)


@contextmanager
def native_comparator(config, case, candidate, args):
    """Yield an optional call plus explicit selection evidence; errors propagate."""
    import torch

    mode = config.getoption("baseline")
    vendor = config._flagcv_runtime.vendor
    if mode == "none":
        yield None, dict(backend=None, status="disabled", reason="baseline disabled")
        return
    if vendor == "nvidia":
        from baseline.opencv import ImageBaseline

        source, _, second, maps = case_tensors(case, args)
        with ImageBaseline(case, source, maps, second=second) as baseline:
            with torch.cuda.device(source.device):
                probe_stream = torch.cuda.Stream(device=source.device)
                selected = baseline.select_backend(probe_stream.cuda_stream)
            cuda = selected["backend"] == "cuda"
            if mode == "opencv-cuda" and not cuda:
                raise RuntimeError(
                    "Requested OpenCV CUDA baseline is unsupported for this workload"
                )

            def call():
                stream = (
                    torch.cuda.current_stream(source.device).cuda_stream
                    if cuda
                    else None
                )
                return baseline.run(stream)

            yield call, dict(selected, status="passed")
        return
    if mode == "opencv-cuda":
        raise ValueError("OpenCV CUDA baseline requires NVIDIA")
    from baseline.aten import hip as aten_hip

    status, reason = aten_hip.qualification(
        case["op"], args, "torch." + case["dtype"], vendor
    )
    if status == "eligible" and not _aten_candidate_boundary(candidate, args):
        status, reason = (
            "pending",
            "candidate preallocated/current-stream boundary is unverified",
        )
    if status != "eligible":
        yield None, dict(backend=None, status=status, reason=reason)
        return
    baseline, operands = aten_hip.prepare(case["op"], args)
    try:
        validate_image(case, baseline, operands)
        if not _check_stream_allocation(baseline, operands):
            raise RuntimeError(
                "ATen changed the output, stream, or allocated device memory"
            )
        yield lambda: baseline(*operands), dict(
            backend="aten_hip",
            status="passed",
            reason="qualified comparator",
            version=baseline.version,
        )
    finally:
        baseline.close()


def time_image(config, case, candidate, args):
    import torch

    protocol = configured(config)
    validate_image(case, candidate, args)
    if candidate.source == "reference":
        # Diagnostic evaluation of a CPU reference through the Python binding.
        samples = []
        for _ in range(protocol["samples"]):
            if args[0].is_cuda:
                torch.cuda.synchronize(args[0].device)
            start = time.perf_counter()
            candidate(*args)
            if args[0].is_cuda:
                torch.cuda.synchronize(args[0].device)
            samples.append((time.perf_counter() - start) * 1000)
        config._evaluation.timings += 1
        return dict(
            latency=statistics.median(samples),
            latency_samples_ms=samples,
            timing_method="wall_clock",
            comparison_metric="api_latency",
            native_status="disabled",
            speedup=None,
            performance_pass=None,
            accuracy_checked=True,
        )
    output = config.getoption("output")
    if hasattr(candidate, "prepare"):
        candidate = candidate.prepare(*args)
    with native_comparator(config, case, candidate, args) as (native, selection):
        kind = selection["backend"]

        def call():
            return candidate(*args)

        api_calls = {"candidate": (call, True)}
        device_calls = {"candidate": call}
        if native is not None:
            api_calls["baseline"] = (native, kind != "cpu")
            if kind != "cpu":
                device_calls["baseline"] = native
        # Profiler-free API collection precedes device activity collection.
        api = measure_api(api_calls, args[0].device, protocol)
        if output is None:
            trace_dir = TemporaryDirectory(prefix="flagcv-trace-")
        else:
            path = Path(output)
            root = path.with_suffix("") if path.suffix else path.with_name(path.name + ".traces")
            trace_dir = nullcontext(root / case["case_id"])
        with trace_dir as directory:
            traces = Path(directory)
            traces.mkdir(parents=True, exist_ok=True)
            device = measure_device(
                device_calls, args[0].device, traces / "timing.json.gz", protocol
            )
        config._evaluation.timings += 1
        measured = result(case, "python", device, api, kind, protocol)
        from runtime.identity import observe

        target = observe(config._flagcv_runtime.vendor, torch, args[0].device)
        primary = api["candidate"] if kind == "cpu" else device["candidate"]
        return dict(
            measured,
            latency=measured["triton_us"] / 1000,
            latency_samples_ms=[v / 1000 for v in primary["sample_means_us"]],
            native_status=selection["status"],
            native_reason=selection["reason"],
            baseline_selection=selection,
            accuracy_checked=True,
            device_identity=target,
            kernel_dispatch=getattr(candidate, "dispatch", None),
        )


def run_image(request, config, op_name):
    run(
        request, config, op_name=op_name, make_inputs=make_case_inputs, timer=time_image
    )
