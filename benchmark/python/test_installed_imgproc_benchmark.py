# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optest performance entry point for the relocated Imgproc package."""

import pytest

from conftest import emit, emit_case_list
from benchmark.result import installed_benchmark_details
from tests.python.common.installed_imgproc import installed_cases, run_installed
from workloads.imgproc import benchmark_cases


@pytest.mark.parametrize("operator,case_ids", installed_cases())
def test_installed_imgproc_benchmark(request, tmp_path, operator, case_ids):
    suite = request.config.getoption("imgproc_suite")
    if request.config.getoption("list_cases"):
        emit_case_list(request.config, operator, benchmark_cases(operator, suite))
        return
    selected = getattr(request.config, "_flagcv_selected_cases", set())
    if suite or selected:
        case_ids = [
            row["case_id"]
            for row in benchmark_cases(operator, suite, selected=selected or None)
        ]
    report = run_installed(request, tmp_path, case_ids, verify_only=False)
    emit(
        request.config,
        {
            operator: {
                "result": "passed",
                "details": installed_benchmark_details(operator, report),
            }
        },
    )
