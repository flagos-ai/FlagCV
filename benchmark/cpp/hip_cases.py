# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Export the shared workloads supported by the HIP C++ benchmark."""

import argparse
import json
from pathlib import Path

from workloads._inputs import POINTWISE_OPS
from workloads.image_cases import cases


def hip_cpp_cases():
    """Adapt shared core cases for the non-NVIDIA native benchmark executable."""
    depths = dict(
        uint8="8U",
        int8="8S",
        uint16="16U",
        int16="16S",
        int32="32S",
        float16="16F",
        float32="32F",
        float64="64F",
    )
    for op in POINTWISE_OPS:
        for binding in cases(op):
            height, width = binding["shape"]
            legacy = [
                op,
                str(height),
                str(width),
                depths[binding["dtype"]],
                str(binding["channels"]),
                "packed",
                str(binding["params"].get("flip_code", 0)),
                binding["input_pattern"],
            ]
            yield binding, legacy


def hip_cpp_header():
    rows = []
    for binding, fields in hip_cpp_cases():
        op, h, w, depth, channels, _, code, domain = fields
        rows.append(
            f"  {{Op::{op}, {h}, {w}, CV_{depth}, {channels}, {code}, "
            f'false, "{domain}", "{binding["case_id"]}", '
            f"{json.dumps(json.dumps(binding))}}},"
        )
    return "constexpr Case core_cases[] = {\n" + "\n".join(rows) + "\n};\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp-header", type=Path)
    args = parser.parse_args()
    if args.cpp_header:
        args.cpp_header.write_text(hip_cpp_header())
