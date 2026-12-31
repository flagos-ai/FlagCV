#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build, test and install FlagCV and run the selected GPU benchmarks."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.report import read_cpp, read_python  # noqa: E402
from benchmark.result import summarize  # noqa: E402
from benchmark.protocol import PROFILES  # noqa: E402


def validate(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    build, package = output / "build", output / "installed"
    backend = "" if args.profile == "host" else args.profile
    vendor = backend.upper()
    env = dict(os.environ)
    for variable in ("FLAGCV_DATA_DIR", "FLAGCV_PLUGIN_DIR"):
        env.pop(variable, None)
    env.setdefault("FLAGCV_PYTHON", sys.executable)
    env["FLAGCV_CACHE_DIR"] = str(output / "cache")
    if backend:
        env["GEMS_VENDOR"] = backend

    def run(name, *command, extra_env=None, cwd=ROOT):
        command = list(map(str, command))
        print(shlex.join(command), flush=True)
        with (output / f"{name}.log").open("w") as log:
            result = subprocess.run(command, cwd=cwd, env={**env, **(extra_env or {})},
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print((output / f"{name}.log").read_text(), file=sys.stderr)
            result.check_returncode()

    summary = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "profile": args.profile,
        "status": "failed",
    }
    try:
        flags = [f"-DFLAGCV_BACKENDS={backend}", "-DFLAGCV_BUILD_TESTS=ON",
                 "-DFLAGCV_WARNINGS_AS_ERRORS=ON", "-DCMAKE_BUILD_TYPE=Release"]
        if backend:
            flags += [
                f"-DFLAGCV_TEST_{vendor}=ON",
                f"-DFLAGCV_TEST_{vendor}_DEVICES={args.devices}",
                f"-DOpenCV_DIR={args.opencv_dir.resolve()}",
                "-DFLAGCV_BUILD_BENCHMARKS=ON",
            ]
        if args.comprehensive:
            flags.append("-DFLAGCV_TEST_COMPREHENSIVE=ON")
        if args.prepared_imgproc:
            flags.append(f"-DFLAGCV_BENCHMARK_IMGPROC_BACKEND={backend}")
        sdk_flags = [f"-Dhip_DIR={args.hip_dir.resolve()}"] if args.hip_dir else []
        run("configure", "cmake", "-S", ROOT, "-B", build, *flags, *sdk_flags)
        run("build", "cmake", "--build", build, "--parallel", args.jobs)
        for label, name in [("host", "cpp-host"), (backend, "cpp-gpu")]:
            if label:
                run(
                    name, "ctest", "--test-dir", build, "-L", label,
                    "--no-tests=error", "--output-on-failure",
                    "--output-junit", output / f"{name}.xml",
                )
        pytest = [sys.executable, "-m", "pytest", "-q"]
        if backend:
            # Prepared Imgproc has its own post-relocation gate below.
            pytest.extend(["-k", "not test_installed_imgproc"])
            device_tests = sorted((ROOT / "tests" / "python").glob("test_*.py"))
            if not device_tests:
                raise ValueError("no Python device tests found")
            run(
                "python-gpu",
                *pytest,
                *device_tests,
                "--builtin",
                "--device",
                "cuda:0",
                "--junitxml",
                output / "python-gpu.xml",
            )
        else:
            run(
                "python-host",
                *pytest,
                "tests/python/host",
                "--junitxml",
                output / "python-host.xml",
            )

        prefix = output / "install-before-relocation"
        run("install", "cmake", "--install", build, "--prefix", prefix)
        prefix.rename(package)
        source = output / "consumer-source"
        shutil.copytree(ROOT / "tests" / "consumer", source)
        (output / "cpp" / "common").mkdir(parents=True, exist_ok=True)
        shutil.copy(
            ROOT / "tests" / "cpp" / "common" / "hip_test_api.hpp",
            output / "cpp" / "common",
        )
        consumer = output / "consumer-build"
        consumer_flags = [
            f"-DFLAGCV_CONSUMER_NVIDIA={'ON' if backend == 'nvidia' else 'OFF'}"
        ]
        if backend in ("amd", "hygon"):
            consumer_flags.append(f"-DFLAGCV_CONSUMER_{vendor}=ON")
        run("consumer-configure", "cmake", "-S", source, "-B", consumer,
            f"-DCMAKE_PREFIX_PATH={package}", *consumer_flags, *sdk_flags)
        run("consumer-build", "cmake", "--build", consumer, "--parallel", args.jobs)
        application = consumer / "flagcv_install_consumer"
        ldd = subprocess.check_output(["ldd", application], text=True)
        runtime = next(
            (
                line.split("=>", 1)[1].strip().split(" (", 1)[0]
                for line in ldd.splitlines()
                if "libflagcv.so" in line and "=>" in line
            ),
            "",
        )
        if package not in Path(runtime).resolve().parents:
            raise ValueError(
                "The consumer did not load the runtime from the relocated package"
            )
        run("consumer", application, cwd=output)

        if backend:
            benchmark_env = {}
            run(
                "compiler",
                env["FLAGCV_PYTHON"],
                "-c",
                "import sys, triton; "
                "print(sys.executable, triton.__version__, triton.__file__)",
            )
            run(
                "python-environment",
                sys.executable,
                "-c",
                "import sys, torch, cv2, triton; "
                "print(cv2.getBuildInformation()); "
                "print(sys.executable, torch.__version__, cv2.__version__, "
                "cv2.__file__, "
                "triton.__version__, triton.__file__); "
                "print(torch.cuda.get_device_properties(0))",
            )
            if backend == "nvidia":
                bridge = output / "bridge"
                run(
                    "bridge-configure",
                    "cmake",
                    "-S",
                    ROOT / "baseline/opencv",
                    "-B",
                    bridge,
                    f"-DOpenCV_DIR={args.opencv_dir.resolve()}",
                )
                run("bridge-build", "cmake", "--build", bridge, "--parallel", args.jobs)
                benchmark_env["FLAGCV_OPENCV_LIBRARY"] = str(
                    bridge / "libflagcv_opencv_cuda.so"
                )
            cpp, python = output / "cpp-core.csv", output / "python-core.json"
            exe = (
                build
                / "backends"
                / backend
                / "validation"
                / f"flagcv_benchmark_{backend}"
            )
            run("cpp-benchmark", exe, "0", cpp)
            options = (
                ["--base-data", args.base_data.resolve()] if args.base_data else []
            )
            if args.target_profile:
                options += ["--target-profile", args.target_profile.resolve()]
                summary["target_profile"] = str(args.target_profile.resolve())
            run(
                "python-benchmark",
                *pytest,
                "benchmark/python",
                "--builtin",
                "--device",
                "cuda:0",
                "--benchmark-profile",
                args.python_benchmark_profile,
                "--record",
                "json",
                "--output",
                python,
                *options,
                extra_env=benchmark_env,
            )
            device, explicit, convenience = read_cpp(cpp)
            kernels = read_python(python)
            if len(convenience) != 3:
                raise ValueError(
                    "expected three steady-state setDevice comparison cases"
                )
            summary.update(
                device=device,
                cpp_cases=len(explicit),
                convenience_cases=len(convenience),
                python_cases=len(kernels),
                python_cases_by_operator=dict(
                    Counter(row["config"]["op_name"] for row in kernels.values())
                ),
                cpp_cases_by_operator=dict(
                    Counter(row["op"] for row in explicit.values())
                ),
                cpp_native_statuses=dict(
                    Counter(row["native_status"] for row in explicit.values())
                ),
                python_comparisons=summarize(list(kernels.values())),
            )
        if args.prepared_imgproc:
            data = package / "share" / "flagcv"
            prepared = output / "prepared-imgproc.json"
            options = ["--device-uuid", args.device_uuid] if args.device_uuid else []
            run(
                "prepared-imgproc",
                sys.executable,
                data / "benchmark" / "imgproc_live.py",
                "--prefix",
                package,
                "--backend",
                backend,
                "--profile",
                args.python_benchmark_profile,
                "--output",
                prepared,
                *options,
                extra_env={
                    "PYTHONPATH": os.pathsep.join(
                        [str(data), str(data / "compiler"), env.get("PYTHONPATH", "")]
                    )
                },
                cwd=output,
            )
            result = json.loads(prepared.read_text())
            summary["prepared_imgproc"] = {
                "report": prepared.name,
                "status": result["status"],
                "cases": len(result["rows"]),
                "python_timing_protocol": result["python_timing_protocol"],
                "cpp_timing_protocol": result["cpp_timing_protocol"],
            }
        summary["status"] = "passed"
    finally:
        (output / "acceptance.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=("host", "nvidia", "amd", "hygon"), required=True
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="a new evidence directory"
    )
    parser.add_argument(
        "--opencv-dir", type=Path, help="OpenCV CMake package directory"
    )
    parser.add_argument("--hip-dir", type=Path, help="HIP CMake package directory")
    parser.add_argument(
        "--python-benchmark-profile", choices=tuple(PROFILES), default="default"
    )
    parser.add_argument("--base-data", type=Path)
    parser.add_argument(
        "--target-profile", type=Path, help="Measured target resources by case ID"
    )
    parser.add_argument(
        "--prepared-imgproc",
        action="store_true",
        help="also validate and time the representative Imgproc cases after relocation",
    )
    parser.add_argument(
        "--device-uuid", help="physical GPU UUID for installed Imgproc validation"
    )
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--comprehensive", action="store_true",
                        help="run the complete C++ projective matrix")
    args = parser.parse_args()
    if args.profile != "host" and args.opencv_dir is None:
        parser.error("GPU profiles require --opencv-dir")
    if args.prepared_imgproc and args.profile == "host":
        parser.error("--prepared-imgproc requires a GPU profile")
    if (
        args.prepared_imgproc
        and args.profile in ("amd", "hygon")
        and not args.device_uuid
    ):
        parser.error("--prepared-imgproc on HIP requires --device-uuid")
    try:
        validate(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
