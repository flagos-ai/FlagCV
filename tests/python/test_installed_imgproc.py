# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optest correctness entry point for the relocated Imgproc package."""

import pytest

from tests.python.common.installed_imgproc import installed_cases, run_installed
from workloads.imgproc import core_cases, operator_for


@pytest.mark.parametrize("operator,case_ids", installed_cases())
def test_installed_imgproc(request, tmp_path, operator, case_ids):
    request.node._candidate_operator = operator
    if request.config.getoption("imgproc_suite"):
        case_ids = [row["id"] for row in core_cases() if operator_for(row) == operator]
    run_installed(request, tmp_path, case_ids, verify_only=True)
