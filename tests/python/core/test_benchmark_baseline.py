# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Protect parameter-aware baseline matching and CUPTI activity accounting."""

from copy import deepcopy

import pytest

from baseline.recorded import BASELINE_SCHEMA, lookup_baseline
from benchmark.python.cupti import kernel_spans


def test_baseline_keeps_binary_and_trunc_for_identical_shape_and_dtype():
    row = {
        "dtype": "torch.uint8",
        "shape": {"src": [224, 224], "dst": [224, 224]},
        "params": {"mode": "binary", "thresh": 127},
    }
    records = [
        {"shape_detail": row["shape"], "params": row["params"], "T_us": 2.0},
        {
            "shape_detail": row["shape"],
            "params": {"mode": "trunc", "thresh": 127},
            "T_us": 3.0,
        },
    ]
    data = {
        "schema_version": BASELINE_SCHEMA,
        "threshold": {"shapes": {"[224, 224]": {"torch.uint8": records}}},
    }
    assert lookup_baseline(data, "threshold", [224, 224], row) == (2.0, None)
    other = deepcopy(row)
    other["params"]["mode"] = "trunc"
    assert lookup_baseline(data, "threshold", [224, 224], other) == (3.0, None)
    other["params"]["thresh"] = 128
    assert lookup_baseline(data, "threshold", [224, 224], other)[0] is None
    other = deepcopy(row)
    other["shape"]["dst"] = [112, 112]
    assert lookup_baseline(data, "threshold", [224, 224], other)[0] is None
    records.append(deepcopy(records[0]))
    with pytest.raises(pytest.UsageError, match="Duplicate"):
        lookup_baseline(data, "threshold", [224, 224], row)


def test_baseline_matches_json_array_to_python_tuple_parameters():
    row = {
        "dtype": "torch.uint8",
        "shape": {"src": [4, 4]},
        "params": {"dsize": (2, 2)},
    }
    data = {
        "schema_version": BASELINE_SCHEMA,
        "resize": {
            "shapes": {
                "[4, 4]": {
                    "torch.uint8": [
                        {
                            "shape_detail": row["shape"],
                            "params": {"dsize": [2, 2]},
                            "T_us": 1.5,
                        }
                    ]
                }
            }
        },
    }
    assert lookup_baseline(data, "resize", [4, 4], row) == (1.5, None)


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
