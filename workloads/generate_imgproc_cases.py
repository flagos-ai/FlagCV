# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Generate C++ fixtures from the Prepared Imgproc workload manifest."""

import argparse
import json
from pathlib import Path

DEPTH = {"8U": "CV_8U", "16U": "CV_16U", "32F": "CV_32F"}
FIRST_FIELDS = (
    "op",
    "sw",
    "sh",
    "dw",
    "dh",
    "depth",
    "channels",
    "mode",
    "code",
    "geometry",
    "border",
    "fx",
    "fy",
)
BATCH_FIELDS = (
    "count",
    "channels",
    "mode",
    "sw",
    "sh",
    "dw",
    "dh",
    "fx",
    "fy",
    "source_extra_rows",
    "destination_extra_rows",
    "source_extra_cols",
    "destination_extra_cols",
)


def initializer(values):
    return "{" + ", ".join(values) + "}"


def first(row):
    values = [
        DEPTH[row[key]] if key == "depth" else json.dumps(row[key])
        for key in FIRST_FIELDS
    ]
    return initializer([json.dumps(row["id"]), *values])


def geometry(row):
    depth, channels, mode, border, flag, layout = row["configuration"]
    source_height, source_width = row["source"]
    height, width = row["destination"]
    pixel_type = DEPTH[{"uint8": "8U", "uint16": "16U", "float32": "32F"}[depth]]
    return initializer(
        [
            json.dumps(row["id"]),
            str(source_width),
            str(source_height),
            str(width),
            str(height),
            f"CV_MAKETYPE({pixel_type}, {channels})",
            str(mode),
            str(border),
            json.dumps(flag),
            str(layout),
            initializer(map(str, row["matrix"])),
            json.dumps(row["locality"]),
            str(row.get("cpp_destination_extra_cols", 2)),
        ]
    )


def batch(row):
    return initializer(
        [json.dumps(row["id"]), *(str(row[key]) for key in BATCH_FIELDS)]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    cases = data["cases"]
    ids = {row["id"] for row in cases}
    if len(ids) != len(cases) or not set(data["default"]) <= ids:
        raise ValueError("invalid or duplicate Imgproc case IDs")
    for name, render in (("first", first), ("geometry", geometry), ("batch", batch)):
        rows = [row for row in cases if row["family"] == name]
        if not rows or any(row["id"] != row["data"]["id"] for row in rows):
            raise ValueError(f"invalid {name} cases")
        content = "// Generated from workloads/imgproc.json.\n"
        content += "".join(render(row["data"]) + ",\n" for row in rows)
        (args.output_dir / f"{name}_cases.inc").write_text(content)


if __name__ == "__main__":
    main()
