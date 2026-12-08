# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check live comparison reporting and runtime device identity."""

import pytest

from benchmark.result import summarize
from runtime.identity import identify


@pytest.mark.parametrize(
    "name,arch,units",
    [
        ("BW", "gfx938", 80),
        ("BW", "gfx936", 64),
        ("BW1101", "gfx936", 80),
        ("unknown", "gfx936", 80),
        ("BW", None, None),
    ],
)
def test_scheduler_label_is_not_device_identity(name, arch, units):
    assert (
        identify(
            "hygon", {"name": name, "arch": arch, "compute_units": units}, "BW1000"
        )["chip"]
        is None
    )


def test_live_comparison_preserves_missing_and_failed_results():
    rows = [dict(native_status=status, speedup=ratio) for status, ratio in (
        ("passed", 0.95), ("passed", 1.0), ("failed", None), ("disabled", None)
    )]
    assert summarize(rows) == {
        "cases": 4,
        "native_statuses": {"passed": 2, "failed": 1, "disabled": 1},
        "compared": 2,
        "performance_pass": 1,
        "mean_speedup": 0.975,
    }
