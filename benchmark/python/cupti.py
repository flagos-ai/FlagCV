# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""CUPTI kernel-span measurement for Python candidates and native CUDA baselines."""

import bisect
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time
import statistics
import tempfile


from benchmark.protocol import PROTOCOL


def device_identity(device):
    import torch

    props = torch.cuda.get_device_properties(device)
    return {
        "name": props.name,
        "capability": [props.major, props.minor],
        "uuid": str(getattr(props, "uuid", "")),
    }


def kernel_spans(events, labels, families=None):
    """Associate ordinary and CUDA-graph kernels through CPU launch correlation."""
    external, threads = {}, {}
    for event in events:
        if event.get("ph") == "X" and event.get("name") in labels:
            ext = event.get("args", {}).get("External id")
            if ext is not None:
                external[ext] = event["name"]
            threads.setdefault((event["pid"], event["tid"]), []).append(event)
    starts = {}
    for key, ranges in threads.items():
        ranges.sort(key=lambda event: event["ts"])
        starts[key] = [event["ts"] for event in ranges]
    correlations = {}
    for event in events:
        if event.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        key = (event["pid"], event["tid"])
        if key not in threads:
            continue
        index = bisect.bisect_right(starts[key], event["ts"]) - 1
        if index >= 0:
            parent = threads[key][index]
            if event["ts"] + event.get("dur", 0) <= parent["ts"] + parent["dur"]:
                correlation = event.get("args", {}).get("correlation")
                if correlation is not None:
                    correlations[correlation] = parent["name"]
    groups, unmatched = {}, Counter()
    for event in events:
        if event.get("cat") != "kernel" or event.get("ph") != "X":
            continue
        args = event.get("args", {})
        label = external.get(args.get("External id")) or correlations.get(
            args.get("correlation")
        )
        if label is None:
            unmatched[event["name"]] += 1
        else:
            groups.setdefault(label, []).append(event)
    if set(groups) != set(labels):
        raise RuntimeError(
            "CUPTI trace has missing invocation ranges: "
            f"{len(set(labels) - set(groups))}/{len(labels)}; "
            f"matched {len(groups)}; "
            f"categories {dict(Counter(e.get('cat') for e in events))}"
        )
    spans, reference = {}, {}
    for label, kernels in groups.items():
        counts = Counter(event["name"] for event in kernels)
        family = families[label] if families else "default"
        reference.setdefault(family, counts)
        if counts != reference[family]:
            raise RuntimeError("CUPTI trace has inconsistent kernel coverage")
        spans[label] = {
            "span_us": max(e["ts"] + e["dur"] for e in kernels)
            - min(e["ts"] for e in kernels),
            "kernel_sum_us": sum(e["dur"] for e in kernels),
            "kernel_count": len(kernels),
            "kernel_names": [e["name"] for e in kernels],
        }
        if spans[label]["span_us"] <= 0:
            raise RuntimeError("CUPTI trace has a nonpositive kernel duration")
    # Every measured call is labeled. Only cache clearing may be outside a
    # label. Some profilers omit the first cache-clear activity.
    if any(
        "at::native::vectorized_elementwise_kernel" not in name
        or "FillFunctor<int>" not in name
        for name in unmatched
    ):
        raise RuntimeError("CUPTI trace contains unaccounted operator kernels")
    return spans


def measure(call, device, trace_path):
    """Collect one implementation (used for recorded-baseline comparisons)."""
    return measure_many({"candidate": call}, device, trace_path)["candidate"]


def measure_many(calls, device, trace_path, protocol=PROTOCOL):
    """Collect alternating implementations on a non-default stream.

    Input preparation must finish before entry. The callback must use the current
    stream; all cache clears and invocations finish before the next invocation.
    """
    import torch

    device = torch.device(device)
    if device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError("CUPTI timing requires an NVIDIA CUDA device")
    if (
        torch.profiler.ProfilerActivity.CUDA
        not in torch.profiler.supported_activities()
    ):
        raise RuntimeError("CUPTI CUDA activity unavailable")
    trace_path = Path(trace_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.cuda.device(device):
        previous = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(previous)
        with torch.cuda.stream(stream):
            cache = torch.empty(
                protocol["cache_bytes"] // 4, dtype=torch.int32, device=device
            )
            start = time.perf_counter()
            count = 0
            while (
                count < protocol["warmup"]
                or (time.perf_counter() - start) * 1000 < protocol["warmup_ms"]
            ):
                for call in calls.values():
                    call()
                stream.synchronize()
                count += 1
            stream.synchronize()
            labels = {}
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profiler:
                # CUPTI initializes activity buffers on the first CUDA work.
                # Prime collection before any labeled measurement; startup may
                # omit this unmeasured fill, but never an operator invocation.
                profiler_ready = time.perf_counter() + 0.025
                while time.perf_counter() < profiler_ready:
                    cache.zero_()
                    stream.synchronize()
                for sample, count in [
                    (sample, protocol["iterations"])
                    for sample in range(protocol["samples"])
                ]:
                    for iteration in range(count):
                        order = list(calls)
                        if (sample + iteration) % 2:
                            order.reverse()
                        for name in order:
                            cache.zero_()
                            stream.synchronize()
                            label = f"flagcv_timing::{name}::{sample}::{iteration}"
                            labels[label] = (name, sample, iteration)
                            with torch.profiler.record_function(label):
                                calls[name]()
                                stream.synchronize()
            with tempfile.TemporaryDirectory(prefix="flagcv-cupti-") as temporary:
                raw = Path(temporary) / "trace.json"
                profiler.export_chrome_trace(str(raw))
                payload = raw.read_bytes()
            with gzip.open(str(trace_path), "wb", compresslevel=3) as output:
                output.write(payload)
            spans = kernel_spans(
                json.loads(payload)["traceEvents"],
                labels,
                {label: name for label, (name, _, _) in labels.items()},
            )
    results = {}
    for name in calls:
        samples = [
            [
                spans[label]
                for label, (n, s, _) in labels.items()
                if n == name and s == sample
            ]
            for sample in range(protocol["samples"])
        ]
        means = [
            statistics.mean(value["span_us"] for value in sample) for sample in samples
        ]
        results[name] = {
            "T_us": statistics.median(means),
            "kernel_sum_us": statistics.median(
                statistics.mean(value["kernel_sum_us"] for value in sample)
                for sample in samples
            ),
            "sample_means_us": means,
            "samples": samples,
            "trace": str(trace_path),
            "trace_sha256": hashlib.sha256(payload).hexdigest(),
            "protocol": dict(protocol),
        }
    return results
