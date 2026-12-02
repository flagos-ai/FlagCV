# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Collect native baseline selections and C++ CUPTI benchmark results."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.image_cases import PROFILES, cases  # noqa: E402
from benchmark.protocol import PROTOCOL  # noqa: E402
from benchmark.result import comparison  # noqa: E402


def selections(log):
    """Read decisions made by the native probe; never infer them from workloads."""
    result = {}
    for line in log.read_text().splitlines():
        if not line.startswith("BASELINE "):
            continue
        row = json.loads(line[len("BASELINE ") :])
        key = row["case_id"]
        if key in result or row["backend"] not in ("cuda", "cpu"):
            raise RuntimeError(f"Invalid or duplicate baseline decision for {key}")
        result[key] = row
    return result


def summarize(database, log, op):
    chosen = selections(log)
    expected = {case["case_id"] for case in cases(op)}
    if set(chosen) != expected:
        raise RuntimeError("Missing or unexpected native baseline decisions")
    cpu = {}
    for line in log.read_text().splitlines():
        if line.startswith("CPU "):
            _, case_id, latency = line.split()
            cpu[case_id] = float(latency)
    query = """
    SELECT r.text, COUNT(k.start),
           (MAX(k.end)-MIN(k.start))/1000.0, SUM(k.end-k.start)/1000.0
    FROM NVTX_EVENTS r LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL k
    ON k.start >= r.start AND k.start < r.end AND k.end <= r.end
    WHERE r.text LIKE '%::flagcv::%' OR r.text LIKE '%::opencv::%'
    GROUP BY r.rowid
    """
    groups = defaultdict(list)
    counts = defaultdict(set)
    sums = defaultdict(list)
    with sqlite3.connect(database) as db:
        db.execute(
            "CREATE INDEX IF NOT EXISTS flagcv_kernel_start "
            "ON CUPTI_ACTIVITY_KIND_KERNEL(start)"
        )
        for label, count, duration, kernel_sum in db.execute(query):
            case_id, implementation, group = label.rsplit("::", 2)
            if not count or duration is None or duration <= 0:
                raise RuntimeError(f"Missing CUPTI activity for {label}")
            groups[case_id, implementation, int(group)].append(duration)
            counts[case_id, implementation].add(count)
            sums[case_id, implementation, int(group)].append(kernel_sum)
    rows = []
    for case in cases(op):
        cid = case["case_id"]
        times = {}
        for implementation in (
            ("flagcv", "opencv") if chosen[cid]["backend"] == "cuda" else ("flagcv",)
        ):
            samples = [
                groups[cid, implementation, group]
                for group in range(PROTOCOL["samples"])
            ]
            if (
                any(len(sample) != PROTOCOL["iterations"] for sample in samples)
                or len(counts[cid, implementation]) != 1
            ):
                raise RuntimeError(
                    "Incomplete or inconsistent activity coverage for "
                    f"{cid}/{implementation}"
                )
            times[implementation] = statistics.median(
                statistics.mean(sample) for sample in samples
            )
        baseline = times["opencv"] if chosen[cid]["backend"] == "cuda" else cpu[cid]
        rows.append(
            dict(
                case_id=cid,
                **comparison(
                    case, "cpp", times["flagcv"], baseline, chosen[cid]["backend"]
                ),
                kernel_sum_us=statistics.median(
                    statistics.mean(sums[cid, "flagcv", g])
                    for g in range(PROTOCOL["samples"])
                ),
                baseline_selection=chosen[cid],
                accuracy_checked=True,
                trace=str(database.with_suffix(".nsys-rep")),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--op", choices=tuple(PROFILES), action="append")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for op in options.op or PROFILES:
        prefix = (options.output / op).resolve()
        log = prefix.with_suffix(".log")
        with log.open("w") as stream:
            subprocess.run(
                [
                    "nsys",
                    "profile",
                    "--sample=none",
                    "--cpuctxsw=none",
                    "--trace=cuda,nvtx",
                    "--cuda-event-trace=false",
                    "--cuda-graph-trace=node",
                    "-o",
                    str(prefix),
                    str(
                        (
                            options.build / "tests" / "cpp" / ("benchmark_" + op)
                        ).resolve()
                    ),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        subprocess.run(
            [
                "nsys",
                "export",
                "--type=sqlite",
                "-o",
                str(prefix.with_suffix(".sqlite")),
                str(prefix.with_suffix(".nsys-rep")),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        rows.extend(summarize(prefix.with_suffix(".sqlite"), log, op))
        (options.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(f"{op}: {len(cases(op))} cases recorded", flush=True)


if __name__ == "__main__":
    main()
