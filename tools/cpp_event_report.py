#!/usr/bin/env python3
"""Run one C++ benchmark operator and export its Event results for Optest."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.report import cpp_event_report  # noqa: E402
from workloads.core import OPERATORS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--op", choices=OPERATORS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Optest exposes one device to each worker. Its local SDK ordinal is 0.
    csv_path = args.output.with_suffix(".csv")
    try:
        subprocess.run([args.benchmark.resolve(), "0", csv_path, "--op", args.op], check=True)
        report = cpp_event_report(csv_path, op=args.op)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"C++ Event benchmark failed: {error}\n")
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
