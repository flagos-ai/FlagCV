# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify CUPTI accounting for multi-kernel graph invocations."""

import pytest

from benchmark.python.cupti import kernel_spans


def trace_event(name, category, start, duration, **args):
    return {
        "name": name,
        "cat": category,
        "ph": "X",
        "pid": 1,
        "tid": 1,
        "ts": start,
        "dur": duration,
        "args": args,
    }


def test_cupti_accounts_for_multiple_graph_kernels_and_inter_kernel_gap():
    events = [
        trace_event("call", "user_annotation", 0, 10),
        trace_event("cudaGraphLaunch", "cuda_runtime", 1, 1, correlation=42),
        trace_event("first", "kernel", 20, 2, correlation=42),
        trace_event("second", "kernel", 25, 3, correlation=42),
    ]
    spans = kernel_spans(events, {"call"})
    assert spans["call"]["span_us"] == 8  # Includes the three-us gap.
    assert spans["call"]["kernel_count"] == 2
    with pytest.raises(RuntimeError, match="missing invocation"):
        kernel_spans(events, {"call", "missing"})
    events.append(trace_event("unaccounted_operator", "kernel", 30, 1))
    with pytest.raises(RuntimeError, match="unaccounted"):
        kernel_spans(events, {"call"})
