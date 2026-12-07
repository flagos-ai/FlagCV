# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optest performance entry point for the relocated Imgproc package."""

import pytest

from conftest import emit
from helpers.installed_imgproc import benchmark_details, installed_cases, run_installed


@pytest.mark.parametrize("operator,case_ids", installed_cases())
def test_installed_imgproc_benchmark(request, tmp_path, operator, case_ids):
    report = run_installed(request, tmp_path, case_ids, verify_only=False)
    emit(
        request.config,
        {
            operator: {
                "result": "passed",
                "details": benchmark_details(operator, report),
            }
        },
    )
