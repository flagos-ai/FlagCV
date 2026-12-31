# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.python.common.correctness import check
from tests.python.common.tolerance import assert_output_close
from workloads.extended import cases, make_inputs


@pytest.mark.blobFromImagesWithParams
@pytest.mark.parametrize(
    "case",
    [case for case in cases("blobFromImagesWithParams") if case[2:4] == (224, 224)],
)
def test_blobFromImagesWithParams(case, candidate, native_reference, pytestconfig):
    check(
        "blobFromImagesWithParams",
        lambda device: make_inputs(case, device),
        candidate,
        native_reference,
        pytestconfig,
        source_count=1,
        assert_output=assert_output_close,
    )
