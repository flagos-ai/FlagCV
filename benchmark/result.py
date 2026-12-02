# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Common per-workload result fields for both public interfaces (microseconds)."""

import math

from benchmark.protocol import PROTOCOL


def comparison(case, interface, candidate_us, baseline_us, baseline_kind):
    for value in (candidate_us, baseline_us):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("Benchmark durations must be finite and positive")
    if baseline_kind not in ("cuda", "cpu", None):
        raise ValueError("Unknown performance baseline")
    if (baseline_us is None) != (baseline_kind is None):
        raise ValueError("Baseline duration and kind must be supplied together")
    ratio = baseline_us / candidate_us if baseline_us is not None else None
    return {
        "workload_id": case["case_id"],
        "interface": interface,
        "operator": case["op"],
        "dtype": case["dtype"],
        "shape": case["shape"],
        "baseline": baseline_kind,
        "triton_us": candidate_us,
        "opencv_us": baseline_us,
        "speedup": ratio,
        "performance_pass": ratio >= 1 if ratio is not None else None,
        "timing_method": PROTOCOL["method"],
        "baseline_timing_method": (
            PROTOCOL["method"]
            if baseline_kind == "cuda"
            else "cpu_wall_clock" if baseline_kind == "cpu" else None
        ),
        "protocol": dict(PROTOCOL),
    }
