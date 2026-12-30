# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""List, validate or time Prepared Imgproc workloads."""

import pytest

from conftest import benchmark_level, emit, emit_case_list, emit_preflight, sample_cases
from benchmark.result import installed_benchmark_details
from tests.python.common.installed_imgproc import installed_cases, run_installed
from workloads.imgproc import benchmark_cases, input_dtype


@pytest.mark.parametrize("operator,case_ids", installed_cases())
def test_installed_imgproc_benchmark(request, tmp_path, operator, case_ids):
    config = request.config
    suite = config.getoption("imgproc_suite")
    selected = getattr(config, "_flagcv_selected_cases", None)
    listing = config.getoption("list_cases")
    dtypes = config.getoption("dtypes")
    level = benchmark_level(config)
    rows = benchmark_cases(operator, suite, selected=selected, level=level)
    if dtypes:
        rows = [r for r in rows if input_dtype(r["config"]["fixture"]) in dtypes]
    if not rows:
        pytest.skip("No matching benchmark case")
    sample = config.getoption("quick") or config.getoption("first_parameter_only")
    if sample and not selected:
        rows.sort(key=lambda r: r["case_id"] != case_ids[0])
    rows = sample_cases(config, rows)
    if listing:
        emit_case_list(config, operator, rows)
        return
    case_ids = [row["case_id"] for row in rows]
    preflight = config.getoption("preflight_only")
    request.node._candidate_operator = operator
    report = run_installed(request, tmp_path, case_ids, verify_only=preflight)
    if preflight:
        emit_preflight(config, operator, case_ids)
        return
    details = installed_benchmark_details(operator, report)
    for group in details:
        group.update(mode=config.getoption("mode"), level=level)
    emit(
        request.config,
        {
            operator: {
                "result": "passed",
                "details": details,
            }
        },
    )
