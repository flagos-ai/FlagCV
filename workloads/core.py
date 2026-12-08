# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Serialization and external-collector identities for the shared workloads.

Case enumeration lives exclusively in image_cases. Python and C++ adapters
consume that inventory; neither maintains a separate shape or dtype list.
"""

import hashlib
import json

from workloads.image_cases import PROFILES, cases
from workloads._image_workload_utils import describe

OPERATORS = tuple(PROFILES)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def case_id(config):
    digest = hashlib.sha256(canonical(config).encode()).hexdigest()[:24]
    return f"{config['op_name']}-{digest}"


def shape_key(config):
    return case_id({name: value for name, value in config.items() if name != "dtype"})


def python_case(op, dtype, shapes, params):
    channels = params.get("channels", 1)
    return {
        "op_name": op,
        "variant": params.get("profile", op),
        "dtype": dtype.removeprefix("torch."),
        "shapes": {name: list(shape) for name, shape in shapes.items()},
        "row_stride": params.get(
            "row_stride",
            {
                name: shape[-2] * channels if len(shape) == 3 else shape[-1]
                for name, shape in shapes.items()
            },
        ),
        "layout": params.get("layout", "packed"),
        "params": params,
        "alias": params.get("alias"),
        "output": "preallocated",
        "input_domain": params.get("input_pattern", "default"),
    }


def python_cases(op):
    for ordinal, binding in enumerate(cases(op)):
        dtype, shapes, params = describe(binding)
        config = python_case(op, dtype, shapes, params)
        yield binding, {
            "case_id": binding["case_id"],
            "workload_id": binding["case_id"],
            "legacy_case_id": None,
            "ordinal": ordinal,
            "dtype": f"torch.{dtype}",
            "shape": config["shapes"],
            "params": params,
            "config": config,
        }
