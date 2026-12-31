# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check Prepared Imgproc outputs against OpenCV CPU."""

import pytest

from conftest import sample_cases
from tests.python.common.installed_imgproc import installed_cases, run_installed
from workloads.imgproc import benchmark_cases


@pytest.mark.parametrize("operator,case_ids", installed_cases())
def test_installed_imgproc(request, tmp_path, operator, case_ids):
    request.node._candidate_operator = operator
    config = request.config
    suite = config.getoption("imgproc_suite")
    level = config.getoption("level")
    sample = config.getoption("quick") or config.getoption("first_parameter_only")
    if level and (suite or not sample):
        rows = benchmark_cases(operator, suite, timing=False, level=level)
        case_ids = [row["case_id"] for row in rows]
    run_installed(request, tmp_path, sample_cases(config, case_ids), verify_only=True)
