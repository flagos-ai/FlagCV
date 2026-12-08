# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Paired device and API measurements using the shared sampling protocol."""

import statistics
import time

from benchmark.protocol import PROTOCOL


def _result(samples, method):
    means = [statistics.mean(group) for group in samples]
    return dict(
        T_us=statistics.median(means),
        samples_us=samples,
        sample_means_us=means,
        method=method,
    )


def measure_api(calls, device, protocol=PROTOCOL):
    """Time call-to-completion without a profiler; setup and cache clear are outside.

    Each entry is (callable, uses_device). CPU calls are measured at the same
    Python binding boundary as GPU calls, without an unrelated device sync.
    """
    import torch

    module = torch.get_device_module(device)
    results = {name: [[] for _ in range(protocol["samples"])] for name in calls}
    with module.device(device):
        previous = module.current_stream(device)
        stream = module.Stream(device=device)
        stream.wait_stream(previous)
        with module.stream(stream):
            cache = torch.empty(
                protocol["cache_bytes"] // 4, dtype=torch.int32, device=device
            )
            warmup_start = time.perf_counter()
            count = 0
            while (
                count < protocol["warmup"]
                or (time.perf_counter() - warmup_start) * 1000 < protocol["warmup_ms"]
            ):
                count += 1
                for call, gpu in calls.values():
                    call()
                    if gpu:
                        stream.synchronize()
            for sample in range(protocol["samples"]):
                for iteration in range(protocol["iterations"]):
                    order = list(calls)
                    if (sample + iteration) % 2:
                        order.reverse()
                    for name in order:
                        call, gpu = calls[name]
                        if gpu:
                            cache.zero_()
                            stream.synchronize()
                        start = time.perf_counter_ns()
                        call()
                        if gpu:
                            stream.synchronize()
                        results[name][sample].append(
                            (time.perf_counter_ns() - start) / 1000
                        )
    return {name: _result(samples, "wall_clock") for name, samples in results.items()}


def measure_device(calls, device, trace, protocol=PROTOCOL):
    import torch

    if torch.version.hip is None:
        from benchmark.python.cupti import measure_many

        results = measure_many(calls, device, trace, protocol)
        for item in results.values():
            item["method"] = "cupti_kernel_span"
        return results
    # Event is the device timer on platforms without NVIDIA CUPTI, never a
    # second formal NVIDIA timing result.
    results = {name: [[] for _ in range(protocol["samples"])] for name in calls}
    with torch.cuda.device(device):
        previous = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(previous)
        with torch.cuda.stream(stream):
            cache = torch.empty(
                protocol["cache_bytes"] // 4, dtype=torch.int32, device=device
            )
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            warmup_start = time.perf_counter()
            count = 0
            while (
                count < protocol["warmup"]
                or (time.perf_counter() - warmup_start) * 1000 < protocol["warmup_ms"]
            ):
                count += 1
                for call in calls.values():
                    call()
            stream.synchronize()
            for sample in range(protocol["samples"]):
                for iteration in range(protocol["iterations"]):
                    order = list(calls)
                    if (sample + iteration) % 2:
                        order.reverse()
                    for name in order:
                        cache.zero_()
                        stream.synchronize()
                        start.record(stream)
                        calls[name]()
                        stop.record(stream)
                        stop.synchronize()
                        results[name][sample].append(start.elapsed_time(stop) * 1000)
    return {name: _result(samples, "device_event") for name, samples in results.items()}
