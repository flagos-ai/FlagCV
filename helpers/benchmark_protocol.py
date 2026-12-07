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
    "default": BenchmarkProtocol("triton-do-bench-no-graph-25ms-warmup-100ms-median", 25, 3),
    "long": BenchmarkProtocol("flagcv-python-triton-event-median/2", 1000, 3),
}


def check_latency(value):
    """Return a finite, strictly positive timing sample in the caller's unit."""
    try:
        latency = float(value) if not isinstance(value, bool) else 0.0
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"invalid measured latency: {value!r}") from error
    if not math.isfinite(latency) or latency <= 0:
        raise ValueError(f"invalid measured latency: {value!r}")
    return latency
