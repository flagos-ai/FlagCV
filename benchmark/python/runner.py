# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""List, select, profile and measure all operators from one workload inventory."""

from contextlib import nullcontext
from functools import partial

from conftest import emit
from benchmark.result import summarize
from workloads.core import python_cases


def _profile(config, case_id, candidate, build):
    import torch

    warmup_inputs = build()
    capture_inputs = build()
    device = capture_inputs[0].device
    device_module = torch.get_device_module(device) if device.type != "cpu" else None
    device_scope = device_module.device(device) if device_module else nullcontext()
    with device_scope:
        warmup_candidate = (
            candidate.prepare(*warmup_inputs)
            if hasattr(candidate, "prepare")
            else candidate
        )
        capture_candidate = (
            candidate.prepare(*capture_inputs)
            if hasattr(candidate, "prepare")
            else candidate
        )
        for _ in range(config.getoption("profile_warmup")):
            warmup_candidate(*warmup_inputs)
        if device_module:
            device_module.synchronize()
        scope = config.hook.pytest_flaggems_profile_scope(
            backend=config._flagcv_runtime.vendor,
            case_id=case_id,
        )
        before = config._evaluation.calls
        with scope if scope is not None else nullcontext():
            for _ in range(config.getoption("profile_iterations")):
                capture_candidate(*capture_inputs)
            if device_module:
                device_module.synchronize()
        assert (
            config._evaluation.calls > before
        ), "Profile did not execute its candidate"


def run(request, config, *, op_name, make_inputs, timer=None):
    """Run the operator's Core cases from the shared inventory."""
    inventory = tuple(python_cases(op_name))
    rows = [row for _, row in inventory]
    state = config._evaluation
    if config.getoption("list_cases"):
        emit(
            config,
            {
                "schema_version": "flaggems.benchmark-case-list/v2",
                "benchmarks": [
                    {
                        "op_name": op_name,
                        "level": "core",
                        "phase": "timing",
                        "cases": rows,
                    }
                ],
            },
        )
        return

    selected = getattr(config, "_flagcv_selected_cases", set())
    candidate = request.getfixturevalue("candidate")
    device = config.getoption("device")
    workloads = [
        (case, row)
        for case, row in inventory
        if not selected or row["case_id"] in selected
    ]
    probe_start = len(state.records)
    by_dtype = {}
    for case, row in workloads:
        case_id = row["case_id"]
        build = partial(make_inputs, case, device)
        if config.getoption("profile_only"):
            _profile(config, case_id, candidate, build)
            return
        if candidate.source == "dummy":
            state.run_probe(candidate, build, request.node.nodeid, case_id)
            continue

        args = build()
        if timer is None:
            from benchmark.python.image import time_image

            timer = time_image
        timing = timer(config, case, candidate, args)
        result = {
            "case_id": case_id,
            "legacy_case_id": row["legacy_case_id"],
            "config": row["config"],
            "shape_detail": row["shape"],
            "params": row["params"],
            "candidate_source": candidate.source,
            "measurement_scope": (
                "delivery" if candidate.source == "builtin" else "experiment"
            ),
            **timing,
        }
        by_dtype.setdefault(row["dtype"], []).append(result)

    if candidate.source == "dummy":
        expected = [row["case_id"] for _, row in workloads]
        observed = [record["case_id"] for record in state.records[probe_start:]]
        assert observed == expected, "Dummy records differ from the selected workloads"
        return

    details = [
        {
            "op_name": op_name,
            "dtype": dtype,
            "level": "core",
            "result": results,
            "summary": summarize(results),
        }
        for dtype, results in by_dtype.items()
    ]
    emit(
        config,
        {
            op_name: {
                "details": details,
                "result": "passed",
                "test_case": request.node.nodeid,
            }
        },
    )
