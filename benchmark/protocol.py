# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Sampling settings shared by all operators, interfaces and timing metrics."""

import json
from pathlib import Path

PROTOCOL = json.loads(Path(__file__).with_suffix(".json").read_text())


# Only the long preset changes a sampling parameter.
PROFILE_OVERRIDES = {"default": {}, "long": {"warmup_ms": 1000}}


def for_profile(name):
    return {**PROTOCOL, **PROFILE_OVERRIDES[name]}


def configured(config):
    protocol = for_profile(config.getoption("benchmark_profile"))
    for option, parameter in (
        ("warmup", "warmup_ms"),
        ("benchmark_samples", "samples"),
        ("benchmark_iterations", "iterations"),
    ):
        value = config.getoption(option)
        if value is not None:
            protocol[parameter] = value
    return protocol
