# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Collect native baseline selections and C++ CUPTI benchmark results."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workloads.image_cases import PROFILES, cases  # noqa: E402
from benchmark.protocol import PROTOCOL  # noqa: E402
from benchmark.result import result, timing_table  # noqa: E402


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


def summarize(database, log, op, api_log, protocol=PROTOCOL):
    chosen = selections(log)
    expected = {case["case_id"] for case in cases(op)}
    if set(chosen) != expected:
        raise RuntimeError("Missing or unexpected native baseline decisions")
    api_values = defaultdict(dict)
    if selections(api_log) != chosen:
        raise RuntimeError("API and GPU measurements selected different baselines")
    for line in api_log.read_text().splitlines():
        if line.startswith("API "):
            _, case_id, group, candidate, baseline = line.split()
            group = int(group)
            if group in api_values[case_id]:
                raise RuntimeError("Duplicate API measurement group")
            api_values[case_id][group] = (float(candidate), float(baseline))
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
                for group in range(protocol["samples"])
            ]
            if (
                any(len(sample) != protocol["iterations"] for sample in samples)
                or len(counts[cid, implementation]) != 1
            ):
                raise RuntimeError(
                    "Incomplete or inconsistent activity coverage for "
                    f"{cid}/{implementation}"
                )
            times[implementation] = statistics.median(
                statistics.mean(sample) for sample in samples
            )
        if set(api_values[cid]) != set(range(protocol["samples"])):
            raise RuntimeError(f"Incomplete API measurements for {cid}")
        api = {}
        for i, name in enumerate(("candidate", "baseline")):
            means = [api_values[cid][g][i] for g in range(protocol["samples"])]
            api[name] = dict(
                T_us=statistics.median(means),
                sample_means_us=means,
                method="wall_clock",
            )
        device = {
            ("candidate" if name == "flagcv" else "baseline"): dict(
                T_us=value, method="cupti_kernel_span"
            )
            for name, value in times.items()
        }
        rows.append(
            dict(
                case_id=cid,
                **result(case, "cpp", device, api, chosen[cid]["backend"], protocol),
                kernel_sum_us=statistics.median(
                    statistics.mean(sums[cid, "flagcv", g])
                    for g in range(protocol["samples"])
                ),
                baseline_selection=chosen[cid],
                accuracy_checked=True,
                native_status="passed",
                trace=str(database.with_suffix(".nsys-rep")),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Also save results and traces to a new directory")
    parser.add_argument("--op", choices=tuple(PROFILES), action="append")
    parser.add_argument("--samples", type=int, default=PROTOCOL["samples"])
    parser.add_argument("--iterations", type=int, default=PROTOCOL["iterations"])
    parser.add_argument("--warmup-ms", type=int, default=PROTOCOL["warmup_ms"])
    options = parser.parse_args()
    if min(options.samples, options.iterations) < 1 or options.warmup_ms < 0:
        parser.error("samples/iterations must be positive and warmup nonnegative")
    protocol = dict(
        PROTOCOL,
        samples=options.samples,
        iterations=options.iterations,
        warmup_ms=options.warmup_ms,
    )
    if options.output is None:
        with TemporaryDirectory(prefix="flagcv-benchmark-") as directory:
            run(options, protocol, Path(directory))
    else:
        options.output.mkdir(parents=True, exist_ok=False)
        run(options, protocol, options.output)


def run(options, protocol, directory):
    protocol_path = (directory / "protocol.json").resolve()
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    env = dict(os.environ, FLAGCV_BENCHMARK_PROTOCOL_PATH=str(protocol_path))
    rows = []
    for op in options.op or PROFILES:
        prefix = (directory / op).resolve()
        log = prefix.with_suffix(".log")
        executable = (
            options.build / "benchmark" / "cpp" / ("benchmark_" + op)
        ).resolve()
        api_log = prefix.with_suffix(".api.log")
        # Separate process: wall-clock API measurements must not run under nsys.
        with api_log.open("w") as stream:
            subprocess.run(
                [str(executable), "--api-latency"],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                env=env,
            )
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
                            options.build / "benchmark" / "cpp" / ("benchmark_" + op)
                        ).resolve()
                    ),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                env=env,
            )
        with log.open("a") as stream:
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
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        measured = summarize(prefix.with_suffix(".sqlite"), log, op, api_log, protocol)
        print("\n".join(timing_table(measured)), flush=True)
        if options.output is not None:
            rows.extend(measured)
            (directory / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
