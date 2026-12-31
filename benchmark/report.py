# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate Core benchmark coverage and compare cases with the same protocol."""

import csv
import json
from pathlib import Path
from statistics import median

from benchmark.protocol import check_latency
from workloads.core import PYTHON_OPERATORS, canonical, case_id, cpp_cases, python_cases


METRICS = {
    "latency_base": "Baseline (ms)",
    "latency": "FlagCV (ms)",
    "speedup": "Speedup",
}


def benchmark_table(payload, metrics=None):
    """Show measured timings and eligible native comparisons."""
    from workloads.imgproc import input_dtype

    columns = dict.fromkeys(metrics or METRICS)
    header = " ".join(f"{METRICS[key]:>13}" for key in columns)
    for op, suite in payload.items():
        if not isinstance(suite, dict) or not suite.get("details"):
            continue
        yield f"\n{op}  |  Python benchmark"
        yield f"{'Dtype':<8} {'Baseline status':<16} {header}  Shape / case"
        for group in suite["details"]:
            for row in group["result"]:
                fixture = row["config"].get("fixture")
                if fixture is not None:
                    dtype = input_dtype(fixture)
                    label = row["case_id"]
                    if isinstance(fixture, dict) and "sw" in fixture:
                        label = f"{fixture['sh']}x{fixture['sw']}  {label}"
                else:
                    dtype = group["dtype"].removeprefix("torch.")
                    shapes = dict.fromkeys(map(tuple, row["shape_detail"].values()))
                    label = " -> ".join("x".join(map(str, s)) for s in shapes)
                    label += "  " + row["case_id"]
                status = row["native_status"]
                values = []
                for key in columns:
                    value = row.get(key)
                    if value is None or (key != "latency" and status != "passed"):
                        values.append(f"{'N/A':>13}")
                    elif key == "speedup":
                        values.append(f"{value:12.3f}x")
                    else:
                        values.append(f"{value:13.6f}")
                yield f"{dtype:<8} {status:<16} {' '.join(values)}  {label}"


def _inventory(actual, expected, label):
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"{label}: missing={missing[:5]} extra={extra[:5]}")


def read_cpp(path):
    with Path(path).open(newline="") as stream:
        header = stream.readline()
        if not header.startswith("# "):
            raise ValueError("missing C++ run metadata")
        environment = dict(item.split("=", 1) for item in header[2:].strip().split(","))
        if environment["protocol"] != "flagcv-cpp-single-stream-event-and-api/1":
            raise ValueError("C++ timing protocol differs")
        expected = {case_id(config): tuple(legacy) for legacy, config in cpp_cases()}
        fields = (
            "op",
            "height",
            "width",
            "depth",
            "channels",
            "layout",
            "flip_code",
            "input_domain",
        )
        explicit, convenience = {}, {}
        for row in csv.DictReader(stream):
            key = row["case_id"]
            if tuple(row[field] for field in fields) != expected.get(key):
                raise ValueError(f"{key}: C++ workload configuration differs")
            if row["validated_against_opencv_cpu"] != "true":
                raise ValueError(f"{key}: C++ correctness failed")
            samples = int(environment["samples"])
            for field in ("device", "api"):
                values = [
                    check_latency(x) for x in row[f"{field}_samples_us"].split(";")
                ]
                if len(values) != samples or median(values) != check_latency(
                    row[f"{field}_us"]
                ):
                    raise ValueError(
                        f"{key}: C++ {field} samples do not match the reported median"
                    )
            destinations = {"explicit": explicit, "setDevice": convenience}
            rows = destinations[row["api"]]
            if key in rows:
                raise ValueError(f"{key}: duplicate C++ {row['api']} record")
            rows[key] = row
    _inventory(explicit, expected, "C++ Core")
    return environment, explicit, convenience


def read_python(path):
    report = json.loads(Path(path).read_text())
    expected = {
        row["case_id"]: row for op in PYTHON_OPERATORS for _, row in python_cases(op)
    }
    rows = {}
    for op in PYTHON_OPERATORS:
        if op not in report:
            raise ValueError(f"{op}: missing Python benchmark suite")
        suite = report[op]
        if suite["result"] != "passed":
            raise ValueError(f"{op}: Python benchmark failed")
        for group in suite["details"]:
            for row in group["result"]:
                key = row["case_id"]
                if key in rows:
                    raise ValueError(f"{key}: duplicate Python record")
                if key not in expected or row["config"].get("op_name") != op:
                    raise ValueError(f"{op}: unexpected Python record {key}")
                if canonical(row["config"]) != canonical(expected[key]["config"]):
                    raise ValueError(f"{key}: Python workload configuration differs")
                if row.get("accuracy_checked") is not True or not row.get(
                    "kernel_dispatch"
                ):
                    raise ValueError(
                        f"{key}: missing delivery dispatch or correctness evidence"
                    )
                values = [check_latency(x) for x in row["latency_samples_ms"]]
                if not values or median(values) != check_latency(row["latency"]):
                    raise ValueError(
                        f"{key}: Python samples do not match the reported median"
                    )
                rows[key] = row
    _inventory(rows, expected, "Python Core")
    return rows


def cpp_deltas(current, previous):
    env, current, _ = read_cpp(current)
    old_env, previous, _ = read_cpp(previous)
    if env != old_env:
        raise ValueError(
            "C++ measurements use different devices, toolchains or protocols"
        )
    return [{"case_id": key, "op": row["op"],
             **{m + "_change_pct": 100 * (float(row[m]) / float(previous[key][m]) - 1)
                for m in ("device_us", "api_us")}}
            for key, row in current.items()]
