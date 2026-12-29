# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared definitions for Python kernel timing."""

import math
from typing import NamedTuple


class BenchmarkProtocol(NamedTuple):
    name: str
    warmup_ms: int
    samples: int


MEASUREMENT_MS = 100
STATEFUL_PROTOCOL = "no-graph-device-event-reset-outside-5warmup-25sample-median"
PROFILES = {
    "default": BenchmarkProtocol(
        "triton-do-bench-no-graph-25ms-warmup-100ms-median", 25, 3
    ),
    "long": BenchmarkProtocol("flagcv-python-triton-event-median/2", 1000, 3),
}


def event_protocol(profile, warmup, measurement):
    if warmup == profile.warmup_ms and measurement == MEASUREMENT_MS:
        return profile.name
    return f"triton-do-bench-no-graph-{warmup}ms-warmup-{measurement}ms-median"


def measure_event_ms(call, warmup, measurement):
    from triton.testing import do_bench

    return do_bench(call, warmup=warmup, rep=measurement, return_mode="median")


def check_latency(value):
    """Return a finite, strictly positive timing sample in the caller's unit."""
    try:
        latency = float(value) if not isinstance(value, bool) else 0.0
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"invalid measured latency: {value!r}") from error
    if not math.isfinite(latency) or latency <= 0:
        raise ValueError(f"invalid measured latency: {value!r}")
    return latency
