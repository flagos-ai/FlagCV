# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Python image benchmarks with CPU checks and per-workload OpenCV baselines."""

import math
import statistics
import time
from importlib import import_module
from pathlib import Path

from reference.opencv_cpu import ImageReference
from benchmark.python.cupti import measure_many
from benchmark.protocol import PROTOCOL
from benchmark.result import comparison
from baseline.opencv import ImageBaseline
from contextlib import nullcontext
from tests.python.common.image_correctness import compare_output

from workloads.image_cases import cases
from workloads._image_inputs import make_case_inputs
from benchmark.python.runner import run


def validate_image(case, candidate, args):
    """Check the candidate against OpenCV CPU before either baseline path."""
    maps = args[3:] if case["op"] == "remap" else ()
    with ImageReference(case, args[0], maps) as reference:
        reference.run()
        candidate(*args)
        compare_output(reference, args[1])


def time_image(config, case, candidate, args):
    import torch

    # The predefined reference executes OpenCV CPU and may copy its output to
    # a device. Its contract check is timed end to end, never labeled GPU time.
    if candidate.source == "reference":
        validate_image(case, candidate, args)
        samples = []
        for _ in range(config.getoption("benchmark_samples")):
            if args[0].is_cuda:
                torch.cuda.synchronize(args[0].device)
            start = time.perf_counter()
            candidate(*args)
            if args[0].is_cuda:
                torch.cuda.synchronize(args[0].device)
            samples.append((time.perf_counter() - start) * 1000)
        config._evaluation.timings += 1
        return {
            "latency": statistics.median(samples),
            "latency_samples_ms": samples,
            "timing_method": "reference_end_to_end_wall_clock",
            "baseline_source": None,
            "base_latency_ms": None,
            "compared_speedup": None,
            "base_raw_speedup": None,
            "base_miss_reason": "reference contract validation only",
            "accuracy_checked": True,
        }
    output = config.getoption("output")
    if output is None:
        raise ValueError("Image CUPTI timing requires --output to retain raw traces")
    traces = Path(output).with_suffix("") / case["case_id"]
    traces.mkdir(parents=True, exist_ok=True)
    maps = args[3:] if case["op"] == "remap" else ()
    validate_image(case, candidate, args)
    enabled = config.getoption("baseline") != "none"
    with ImageBaseline(case, args[0], maps) if enabled else nullcontext() as baseline:
        selection = None
        if enabled:
            # Prepare and probe on the candidate device, outside all timing.
            with torch.cuda.device(args[0].device):
                probe_stream = torch.cuda.Stream(device=args[0].device)
                selection = baseline.select_backend(probe_stream.cuda_stream)
        cuda = selection is not None and selection["backend"] == "cuda"
        native = None
        if enabled and not cuda:
            samples = [baseline.cpu_ms() * 1000 for _ in range(PROTOCOL["samples"])]
            if not all(math.isfinite(t) and t > 0 for t in samples):
                raise RuntimeError(baseline.error())
            native = {
                "T_us": statistics.median(samples),
                "samples_us": samples,
                "method": "cpu_wall_clock",
            }
        calls = {"candidate": lambda: candidate(*args)}
        if enabled and cuda:
            calls["opencv"] = lambda: baseline.run(
                torch.cuda.current_stream(args[0].device).cuda_stream
            )
        measured = measure_many(calls, args[0].device, traces / "timing.json.gz")
        timing = measured["candidate"]
        if enabled and cuda:
            native = measured["opencv"]
        config._evaluation.timings += 1
        ratio = native["T_us"] / timing["T_us"] if native else None
        return {
            "latency": timing["T_us"] / 1000,
            "base_latency_ms": native["T_us"] / 1000 if native else None,
            "base_raw_speedup": ratio,
            "compared_speedup": ratio,
            **comparison(
                case,
                "python",
                timing["T_us"],
                native["T_us"] if native else None,
                ("cuda" if cuda else "cpu") if enabled else None,
            ),
            "baseline_selection": selection,
            "baseline_source": (
                ("opencv_cuda_live" if cuda else "opencv_cpu_live") if enabled else None
            ),
            "timing_method": PROTOCOL["method"],
            "baseline_timing_method": (
                (PROTOCOL["method"] if cuda else "cpu_wall_clock") if enabled else None
            ),
            "timing": timing,
            "baseline_timing": native,
            "accuracy_checked": True,
            "base_miss_reason": None if enabled else "baseline disabled",
        }


def run_image(request, config, op_name):
    """Wire one image operator into the shared runner without changing its cases
    when a recorded baseline is selected.
    """
    workload = import_module("workloads." + op_name)
    profiles = config.getoption("workload_set") == "profiles"
    run(
        request,
        config,
        op_name=op_name,
        cases=workload.TIMING_CASES if profiles else cases(op_name),
        make_inputs=workload.make_inputs if profiles else make_case_inputs,
        describe=workload.describe,
        baseline_tensor="src",
        timer=time_image,
        precheck=validate_image,
    )
