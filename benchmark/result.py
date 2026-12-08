# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""One result schema for both interfaces; ratios always compare one metric."""

import math
from statistics import fmean

from benchmark.protocol import PROTOCOL


def comparison(
    case,
    interface,
    candidate_us,
    baseline_us,
    baseline_kind,
    *,
    metric="gpu_time",
    method="cupti_kernel_span",
):
    if candidate_us is None:
        raise ValueError("Candidate duration is required")
    if method not in ("cupti_kernel_span", "device_event", "wall_clock"):
        raise ValueError("Unknown timing method")
    for value in (candidate_us, baseline_us):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("Benchmark durations must be finite and positive")
    if baseline_kind not in ("cuda", "cpu", "aten_hip", None):
        raise ValueError("Unknown performance baseline")
    if (baseline_us is None) != (baseline_kind is None):
        raise ValueError("Baseline duration and kind must be supplied together")
    if metric not in ("gpu_time", "api_latency"):
        raise ValueError("Unknown timing metric")
    if metric == "gpu_time" and baseline_kind == "cpu":
        raise ValueError("A CPU baseline cannot be compared with GPU execution time")
    if (metric == "api_latency") != (method == "wall_clock"):
        raise ValueError("Timing method does not measure the requested metric")
    ratio = baseline_us / candidate_us if baseline_us is not None else None
    return dict(
        metric=metric,
        timing_method=method,
        baseline_timing_method=method if baseline_kind else None,
        triton_us=candidate_us,
        baseline_us=baseline_us,
        speedup=ratio,
        performance_pass=ratio >= 1 if ratio is not None else None,
    )


def result(case, interface, device, api, baseline_kind, protocol=PROTOCOL):
    """Keep device and API metrics separate, including missing CPU GPU times."""
    metrics = {}
    for metric, timings in (("gpu_time", device), ("api_latency", api)):
        candidate = timings["candidate"]
        native = timings.get("baseline")
        if native and native["method"] != candidate["method"]:
            raise ValueError("Candidate and baseline use different timing methods")
        metrics[metric] = comparison(
            case,
            interface,
            candidate["T_us"],
            native["T_us"] if native else None,
            baseline_kind if native else None,
            metric=metric,
            method=candidate["method"],
        )
    primary = "api_latency" if baseline_kind == "cpu" else "gpu_time"
    return dict(
        workload_id=case["case_id"],
        interface=interface,
        operator=case["op"],
        dtype=case["dtype"],
        shape=case["shape"],
        baseline=baseline_kind,
        comparison_metric=primary,
        **metrics[primary],
        metrics=metrics,
        device_timing=device,
        api_timing=api,
        protocol=dict(protocol),
    )


def summarize(rows):
    """Summarize baseline availability separately from measured speedups."""
    statuses = {}
    ratios = []
    for row in rows:
        status = row["native_status"]
        statuses[status] = statuses.get(status, 0) + 1
        if row["speedup"] is not None:
            ratios.append(row["speedup"])
    return {
        "cases": len(rows),
        "native_statuses": statuses,
        "compared": len(ratios),
        "performance_pass": sum(ratio >= 1 for ratio in ratios),
        "mean_speedup": fmean(ratios) if ratios else None,
    }

def timing_table(rows):
    width = max(len("Case"), *(len(row["case_id"]) for row in rows))
    yield f"{'Case':<{width}}  {'Baseline':<8}  {'Metric':<11}  {'Candidate us':>12}  {'Baseline us':>12}  {'Speedup':>9}"
    for row in rows:
        candidate = row["triton_us"] if "triton_us" in row else row["latency"] * 1000
        baseline = row.get("baseline_us")
        ratio = row["speedup"]
        native = "-" if baseline is None else f"{baseline:.3f}"
        speedup = "-" if ratio is None else f"{ratio:.3f}x"
        yield (f"{row['case_id']:<{width}}  {row.get('baseline') or '-':<8}  "
               f"{row['comparison_metric']:<11}  {candidate:12.3f}  {native:>12}  {speedup:>9}")
