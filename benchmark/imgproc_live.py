# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the same Imgproc cases from a build tree or relocated installation."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
from filecmp import cmp
from functools import lru_cache
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from workloads.imgproc import core_cases, timing_map

from benchmark.protocol import (
    MEASUREMENT_MS, PROFILES, check_latency, event_protocol,
)


def output(command, **options):
    return subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **options,
    ).stdout


@lru_cache(maxsize=1)
def elf_interpreter():
    headers = output(
        ["readelf", "-lW", sys.executable], env=dict(os.environ, LC_ALL="C")
    )
    match = re.search(r"\[Requesting program interpreter: ([^\]]+)\]", headers)
    if match is None or not Path(match[1]).is_absolute():
        raise ValueError("unable to identify the Python ELF loader")
    return str(Path(match[1]).resolve(strict=True))


def library_paths(binary, env):
    paths = {}
    command = [elf_interpreter()]
    if env.get("LD_LIBRARY_PATH"):
        command.extend(["--library-path", env["LD_LIBRARY_PATH"]])
    command.extend(["--list", str(binary)])
    for line in output(command, env=env).splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[1] == "=>" and fields[2].startswith("/"):
            paths[fields[0]] = Path(fields[2]).resolve()
    return paths


def resolved_hip_runtime(paths):
    sonames = ("libamdhip64.so", "libgalaxyhip.so")
    runtimes = {
        str(path)
        for name, path in paths.items()
        if any(name == soname or name.startswith(soname + ".") for soname in sonames)
    }
    if len(runtimes) > 1:
        raise ValueError("dependency loader found multiple HIP runtimes")
    return next(iter(runtimes), None)


def verify_identity(prefix, binary, env):
    paths = library_paths(binary, env)
    runtime = next(
        (p for name, p in paths.items() if name.startswith("libflagcv.so")), None
    )
    if runtime is None or not runtime.is_relative_to(prefix):
        raise ValueError(f"unexpected FlagCV runtime for {binary}")
    return {
        "runtime": str(runtime),
        "opencv": {
            name: str(path)
            for name, path in paths.items()
            if name.startswith("libopencv_")
        },
        "hip_runtime": resolved_hip_runtime(paths),
    }


def verify_reference(cpp_libraries, python_libraries, hip):
    if hip:
        cpp_libraries = {
            name: path
            for name, path in cpp_libraries.items()
            if name.startswith(("libopencv_core.so", "libopencv_imgproc.so"))
        }
        if not all(
            any(name.startswith(f"libopencv_{part}.so") for name in cpp_libraries)
            for part in ("core", "imgproc")
        ):
            raise ValueError("C++ CPU OpenCV core/imgproc identity is incomplete")
    for module, cpp_path in cpp_libraries.items():
        python_path = python_libraries.get(module)
        if not python_path or (
            cpp_path != python_path and not cmp(cpp_path, python_path, False)
        ):
            raise ValueError(f"C++ and Python resolve different {module}")


def cpp_samples(family, case, raw):
    refusal = None
    if family == "geometry":
        samples = []
        for line in raw.splitlines():
            if not line.startswith("PERF,"):
                continue
            (
                _,
                case_id,
                classification,
                background,
                index,
                event,
                wall,
                native_event,
                native_wall,
            ) = line.split(",")
            samples.append(
                dict(
                    case=case_id,
                    classification=classification,
                    background=background,
                    sample=index,
                    flagcv_event_us=event,
                    flagcv_sync_wall_us=wall,
                    native_event_us=native_event,
                    native_sync_wall_us=native_wall,
                )
            )
    else:
        rows = list(csv.DictReader(io.StringIO(raw)))
        if family == "first":
            refusal = next(
                (
                    row["sample"]
                    for row in rows
                    if row["id"] == case and row["status"] == "BASELINE_REFUSED"
                ),
                None,
            )
        samples = [row for row in rows if (row.get("sample") or "").isdigit()]
    if not samples or any(row.get("case", row.get("id")) != case for row in samples):
        raise ValueError(f"{case} missing public C++ samples")
    groups = {}
    for row in samples:
        groups.setdefault(row.get("background", "repeat"), []).append(row)
    result = {}
    for name, rows in groups.items():
        state = rows[0].get("classification", rows[0].get("status"))
        if state not in (
            "COMPARABLE",
            "SEMANTICS_DIFFER",
            "NATIVE_REFUSED",
            "NATIVE_LAYOUT_CHANGED",
            "CANDIDATE_ONLY",
        ):
            raise ValueError(f"{case} failed public C++ verification: {state}")
        if [int(row["sample"]) for row in rows] != list(range(11)):
            raise ValueError(f"{case} missing public C++ timing samples")
        if any(row.get("classification", row.get("status")) != state for row in rows):
            raise ValueError(f"{case} inconsistent public C++ timing classification")
        ratios = {}
        for metric, candidate, baseline in (
            (
                "wall",
                ("flagcv_wall_us", "flagcv_sync_wall_us"),
                ("cuda_wall_us", "native_sync_wall_us"),
            ),
            ("event", ("flagcv_event_us",), ("cuda_event_us", "native_event_us")),
            ("batch_wall", ("flagcv_batch_wall_us",), ("cuda_batch_wall_us",)),
        ):
            flag = [
                next((row[key] for key in candidate if key in row), "") for row in rows
            ]
            native = [
                next((row[key] for key in baseline if key in row), "") for row in rows
            ]
            required = (
                metric == "wall"
                or (metric == "event" and family != "arithmetic_filters")
                or (metric == "batch_wall" and family in ("first", "batch"))
            )
            if required or any(flag):
                flag = [check_latency(value) for value in flag]
            else:
                flag = []
            if (state == "COMPARABLE" and flag) or any(native):
                native = [check_latency(value) for value in native]
            else:
                native = []
            if state == "COMPARABLE" and flag and metric != "batch_wall":
                ratios[metric] = check_latency(median(native) / median(flag))
        result[name] = dict(
            classification=state, formal_ratios=ratios or None, samples=rows
        )
        if refusal is not None:
            result[name]["diagnostic"] = refusal
    return result


def python_timings(row, count, *, comparable=False):
    rounds = row.get("pairs") or row.get("samples") or []
    if len(rounds) != count:
        raise ValueError("missing Imgproc Python timing samples")

    reported = row.get("event_us")
    if reported is None:
        reported = {"flagcv": row.get("flagcv_us")}
        if row.get("opencv_cuda_us") is not None:
            reported["opencv_cuda"] = row["opencv_cuda_us"]
    check_latency(reported.get("flagcv"))
    for value in reported.values():
        check_latency(value)
    baselines = set(reported) & {"baseline", "opencv_cuda"}
    if comparable and not baselines:
        raise ValueError("missing comparable Python baseline latency")
    for sample in rounds:
        for name in {"flagcv", *baselines} | (
            sample.keys() & {"baseline", "opencv_cuda"}
        ):
            check_latency(sample.get(name))
            if name + "_window" in sample:
                window = sample[name + "_window"]
                if not window["raw_us"]:
                    raise ValueError("missing raw Python timing samples")
                for value in window["raw_us"]:
                    check_latency(value)
    if row.get("ratio") is not None:
        check_latency(row["ratio"])
    for value in row.get("native_sync_wall_us", ()):
        check_latency(value)


def python_samples(case, raw, profile, verify_only, *, samples=None):
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    rows = [row for row in records if row.get("id") == case]
    if len(rows) != 1:
        raise ValueError(f"{case} missing or duplicate Imgproc Python result")
    row = rows[0]
    state = row.get("classification")
    admitted = (
        ("VERIFIED",)
        if verify_only
        else (
            "COMPARABLE",
            "SEMANTICS_DIFFER",
            "NATIVE_REFUSED",
            "NATIVE_LAYOUT_CHANGED",
            "CANDIDATE_ONLY",
        )
    )
    if state not in admitted or not row.get("launch"):
        raise ValueError(
            f"{case} failed independent Python CPU verification: "
            f"{row.get('error', state)}"
        )
    if verify_only:
        fields = {
            "id",
            "classification",
            "launch",
            "candidate_verified",
            "candidate_cutoff",
            "cpu_cutoff",
            "flagcv_launches",
        }
        if row.get("candidate_verified") is not True or row.keys() - fields:
            raise ValueError(f"{case} invalid verify-only Python result")
        return row
    expected_count = PROFILES[profile].samples if samples is None else samples
    python_timings(row, expected_count, comparable=state == "COMPARABLE")
    if "reset_included" in row:
        python_timings(row["reset_included"], expected_count)
    return row


def hip_cpp_samples(case, raw, profile):
    groups = {}
    for line in raw.splitlines():
        if not line.startswith("HIPPERF,"):
            continue
        _, case_id, background, sample, warm, window, wall, event = line.split(",")
        if case_id != case:
            raise ValueError("public C++ timing was attributed to the wrong case")
        warm, window, wall = map(check_latency, (warm, window, wall))
        event = check_latency(event) if event else None
        if warm < PROFILES[profile].warmup_ms or window < MEASUREMENT_MS:
            raise ValueError("invalid HIP measurement window")
        groups.setdefault(background, {}).setdefault(int(sample), []).append(
            dict(
                warm_ms=warm,
                measure_ms=window,
                flagcv_sync_wall_us=wall,
                flagcv_event_us=event,
            )
        )
    if not groups:
        raise ValueError("no HIP public C++ timings")
    result = {}
    aggregate = median
    for name, rounds in groups.items():
        if sorted(rounds) != list(range(PROFILES[profile].samples)):
            raise ValueError("incomplete HIP public C++ timing rounds")
        timing = {}
        for metric in ("flagcv_sync_wall_us", "flagcv_event_us"):
            present = [
                row[metric] is not None for rows in rounds.values() for row in rows
            ]
            if any(present):
                if not all(present):
                    raise ValueError("incomplete HIP public C++ timing metric")
                timing[metric] = aggregate(
                    median(row[metric] for row in rows) for rows in rounds.values()
                )
        result[name] = dict(
            classification="CANDIDATE_ONLY",
            formal_ratios=None,
            rounds=rounds,
            timing=timing,
            diagnostic="no C++ comparator at the same boundary",
        )
    return result


def require_candidate_only(case, cpp, python):
    reports = {f"C++ {name}": group for name, group in cpp.items()}
    reports["Python repeat"] = python
    if "reset_included" in python:
        reports["Python reset_included"] = python["reset_included"]
    for name, group in reports.items():
        if group.get("classification") != "CANDIDATE_ONLY":
            raise ValueError(
                f"{case}: --baseline none requires CANDIDATE_ONLY for {name}"
            )


def cpp_verified(case, raw):
    lines = raw.splitlines()
    evidence = [line for line in lines if line.startswith("VERIFY,")]
    has_csv_samples = any(
        len(row) >= 3 and row[2].isdigit()
        for row in csv.reader(line for line in lines if not line.startswith("VERIFY,"))
    )
    if (
        evidence != [f"VERIFY,{case},PASS"]
        or has_csv_samples
        or any(line.startswith(("HIPPERF,", "PERF,")) for line in lines)
    ):
        raise ValueError("missing verify-only public C++ receipt or unexpected timings")
    return {"repeat": dict(classification="VERIFIED", candidate_verified=True)}


def first_args(row):
    keys = (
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
    values = {**row, "depth": {"8U": 0, "16U": 2, "32F": 5}[row["depth"]]}
    return [str(values[key]) for key in keys]


def first_fixtures(document):
    """Import only case parameters and IDs from frozen fixtures."""
    if "cases" in document:
        return document["cases"]
    if document.get("schema") == "flagcv-imgproc-archive/2":
        first = next(
            group for group in document["groups"] if group["id"] == "first-batch"
        )
        return [
            dict(
                id=row["cpp"],
                family="first",
                data={**row["parameters"], "id": row["cpp"]},
                archive_python_id=row["python"],
            )
            for row in first["cases"]
        ]
    if "legacy_csv_sha256" in document and "groups" in document:
        fixtures = []
        for row in document["groups"]:
            op = {"resize": "resize", "warpAffine": "warp", "cvtColor": "color"}[
                row["operator"]
            ]
            name = row["group"]
            depth = {0: "8U", 2: "16U", 5: "32F"}[row["cv_depth"]]
            data = dict(
                id=name,
                op=op,
                depth=depth,
                sw=row["src_w"],
                sh=row["src_h"],
                dw=row["dst_w"],
                dh=row["dst_h"],
                channels=row["src_cn"],
                code=row["color_code"],
                mode=row["interp"],
                border=row["border"],
                geometry=row["geometry"],
                fx=0,
                fy=0,
                seed=row["seed"],
                background=row.get("background"),
                matrix=row.get("M"),
                inverse=row.get("inverse", False),
            )
            fixtures.append(
                dict(
                    id=name,
                    family="first",
                    data=data,
                    legacy_ids=row["case_ids"],
                    legacy_csv_sha256=document["legacy_csv_sha256"],
                )
            )
        return fixtures
    raise ValueError("unrecognized frozen first-family case manifest")


def legacy_input(row, path):
    import numpy as np

    dtype = np.dtype({"8U": "uint8", "16U": "uint16", "32F": "float32"}[row["depth"]])
    rng = np.random.default_rng(row["seed"])
    shape = (row["sh"], row["sw"], row["channels"])
    pixels = (
        rng.uniform(-2, 2, shape).astype(dtype)
        if dtype.kind == "f"
        else rng.integers(0, np.iinfo(dtype).max + 1, shape, dtype=dtype)
    )
    payload = pixels.tobytes()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def select_cases(requested, aliases, registry, *, timing=False):
    mapping = {case: aliases.get(case, case) for case in requested}
    if (
        not mapping
        or len(mapping) != len(requested)
        or not set(mapping.values()) <= registry.keys()
    ):
        raise ValueError("empty, duplicate or unknown live Imgproc case selection")
    if timing:
        reps = timing_map(registry[name] for name in mapping.values())
        mapping = {case: reps[name] for case, name in mapping.items()}
    return list(dict.fromkeys(mapping.values())), mapping


def installed_package(prefix):
    """Find the unique Imgproc package after installation or relocation."""
    packages = list(prefix.glob("**/flagcv/benchmark/imgproc/live-install.json"))
    if len(packages) != 1:
        raise ValueError("expected one installed Imgproc benchmark package")
    return packages[0].parent


def run_live(
    prefix,
    cases,
    profile,
    summary,
    *,
    build_dir=None,
    backend=None,
    verify_only=False,
    expected_uuid=None,
    case_manifest=None,
    suite=None,
    baseline_adapter=None,
    baseline="auto",
    diagnostics=False,
    warmup=None,
    measurement=None,
    samples=None,
):
    preset = PROFILES[profile]
    warmup = preset.warmup_ms if warmup is None else warmup
    measurement = MEASUREMENT_MS if measurement is None else measurement
    samples = preset.samples if samples is None else samples
    if warmup < 0 or measurement < 1 or samples < 1:
        raise ValueError(
            "warmup must be nonnegative and measurement and samples positive"
        )
    if build_dir is None:
        prefix = prefix.resolve()
        package = installed_package(prefix)
        data = package.parents[1]
        manifest_path = package / "cases.json"
        install = json.loads((package / "live-install.json").read_text())
        runners = prefix / install["runners"]
    else:
        prefix = build_dir.resolve()
        data = Path(__file__).resolve().parents[1]
        cache = (prefix / "CMakeCache.txt").read_text().splitlines()
        if f"CMAKE_HOME_DIRECTORY:INTERNAL={data}" not in cache:
            raise ValueError("Imgproc build directory belongs to another source tree")
        package = data / "benchmark" / "imgproc"
        manifest_path = data / "workloads" / "imgproc.json"
        runners = prefix / "benchmark" / "imgproc"
        install = json.loads((runners / "live-install.json").read_text())
    installed_backend = install.get("backend", "nvidia")
    if backend is not None and backend != installed_backend:
        raise ValueError("requested backend is not the configured runner backend")
    backend = installed_backend
    hip = backend in ("amd", "hygon")
    data_cases = json.loads(manifest_path.read_text())
    if suite:
        if cases or case_manifest:
            raise ValueError("Use --imgproc-suite without --case or --case-manifest")
        cases = [row["id"] for row in core_cases(data_cases)]
        if not cases:
            raise ValueError("No suite cases in the selected manifest")
    registry = {row["id"]: row for row in data_cases["cases"]}
    seen, aliases = set(), {}
    if case_manifest:
        extra_cases = first_fixtures(json.loads(case_manifest.read_text()))
        for fixture in extra_cases:
            name = fixture["id"]
            if (
                name in seen
                or fixture["family"] != "first"
                or fixture["data"]["id"] != name
            ):
                raise ValueError(f"invalid frozen first-family case {name}")
            if name in registry and (
                registry[name]["family"] != "first"
                or first_args(registry[name]["data"]) != first_args(fixture["data"])
            ):
                raise ValueError(f"frozen case conflicts with manifest case {name}")
            registry[name] = fixture
            seen.add(name)
            for alias in fixture.get("legacy_ids", ()):
                if alias in aliases:
                    raise ValueError(f"duplicate legacy alias {alias}")
                aliases[alias] = name
    requested = cases or (
        [row["id"] for row in extra_cases] if case_manifest else data_cases["default"]
    )
    selected, requested_groups = select_cases(
        requested, aliases, registry, timing=not verify_only
    )
    if not re.fullmatch(r"[0-9a-f]{40}", install["revision"]):
        raise ValueError("Imgproc runner revision is missing")
    nv_identity = None
    if not hip:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", visible):
            raise ValueError(
                "CUDA_VISIBLE_DEVICES must select a single physical NVIDIA UUID"
            )
        nv_identity = (
            output(
                [
                    "nvidia-smi",
                    "--id",
                    visible,
                    "--query-gpu=uuid,name,pci.bus_id,driver_version,compute_cap",
                    "--format=csv,noheader,nounits",
                ]
            )
            .strip()
            .split(", ")
        )
        if (
            len(nv_identity) != 5
            or nv_identity[0] != visible
            or nv_identity[-1] != "9.0"
        ):
            raise ValueError(
                "the NVIDIA Imgproc adapter expects one SM90 GPU"
            )
    if hip and build_dir is None and not expected_uuid:
        raise ValueError(
            "Installed HIP runs require --device-uuid for the visible GPU"
        )
    env = dict(os.environ)
    for key in (
        "FLAGCV_PLUGIN_DIR",
        "FLAGCV_IMGP_VERIFY_ONLY",
        "FLAGCV_IMGP_LONG",
        "FLAGCV_IMGP_PYTHON_TIMING",
        "FLAGCV_IMGP_BASELINE_ADAPTER",
        "FLAGCV_IMGP_NO_BASELINE",
        "FLAGCV_IMGP_INPUT",
        "FLAGCV_IMGP_BACKGROUND",
        "FLAGCV_IMGP_HIP_RUNTIME",
        "FLAGCV_IMGP_COMPILE_TRACE",
    ):
        env.pop(key, None)
    env.update(
        FLAGCV_DATA_DIR=str(data),
        FLAGCV_PROJECTIVE_DATA=str(data),
        FLAGCV_PROJECTIVE_KERNELS=str(data / "kernels"),
        FLAGCV_IMGP_BACKEND=backend,
        FLAGCV_IMGP_DIAGNOSTICS="1" if diagnostics else "0",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if verify_only:
        env["FLAGCV_IMGP_VERIFY_ONLY"] = "1"
    else:
        env["FLAGCV_IMGP_PYTHON_TIMING"] = json.dumps([warmup, measurement, samples])
        if profile == "long":
            env["FLAGCV_IMGP_LONG"] = "1"
    if baseline == "none":
        env["FLAGCV_IMGP_NO_BASELINE"] = "1"
    elif baseline_adapter and not verify_only:
        env["FLAGCV_IMGP_BASELINE_ADAPTER"] = str(baseline_adapter.resolve(strict=True))
    env["PYTHONPATH"] = os.pathsep.join(
        [str(data), str(data / "compiler"), env.get("PYTHONPATH", "")]
    )
    if build_dir is not None:
        env["FLAGCV_PLUGIN_DIR"] = str(prefix / "lib" / "flagcv")
    env["FLAGCV_IMGP_FIRST_BRIDGE"] = str(runners / "libflagcv_imgproc_first_bridge.so")
    env["FLAGCV_IMGP_SPATIAL_BRIDGE"] = str(
        runners / "libflagcv_imgproc_spatial_bridge.so"
    )
    for bridge in ("FLAGCV_IMGP_FIRST_BRIDGE", "FLAGCV_IMGP_SPATIAL_BRIDGE"):
        verify_identity(prefix, Path(env[bridge]), env)
    support = package / "live_support.py"
    device = json.loads(output([sys.executable, str(support)], env=env))
    if expected_uuid and device["uuid"].casefold() != expected_uuid.casefold():
        raise ValueError(
            f"wrong physical card, expected {expected_uuid}, observed {device['uuid']}"
        )
    plugin = Path(device["plugin"]).resolve()
    if not plugin.is_relative_to(prefix):
        raise ValueError("backend plugin did not come from the selected FlagCV tree")
    if hip:
        plugin_runtime = resolved_hip_runtime(library_paths(plugin, env))
        if not plugin_runtime or plugin_runtime != device.get("hip_runtime"):
            raise ValueError(
                "HIP plugin and Python resolve different runtime libraries"
            )
        env["FLAGCV_IMGP_HIP_RUNTIME"] = plugin_runtime
    env["FLAGCV_IMGP_EXPECTED_UUID"] = device["uuid"]
    device["plugin"] = str(plugin)
    import cv2

    modules = list(Path(cv2.__file__).parent.glob("**/cv2*.so"))
    if len(modules) != 1:
        raise ValueError("unable to identify the OpenCV Python extension")
    extension = modules[0].resolve()
    python_opencv = library_paths(extension, env)
    python_reference = {
        "version": cv2.__version__,
        "extension": str(extension),
        "opencv": {
            name: str(path)
            for name, path in python_opencv.items()
            if name.startswith("libopencv_")
        },
    }
    installed = {}
    for family in sorted({registry[case]["family"] for case in selected}):
        binary = runners / f"flagcv_imgproc_{family}"
        cpp_identity = verify_identity(prefix, binary, env)
        if hip and cpp_identity["hip_runtime"] != env["FLAGCV_IMGP_HIP_RUNTIME"]:
            raise ValueError(
                "C++ runner and Python resolve different HIP runtime libraries"
            )
        verify_reference(cpp_identity["opencv"], python_reference["opencv"], hip)
        installed[family] = cpp_identity
    provider = data / "backends" / backend / "compiler.py"
    result = dict(
        schema="flagcv-imgproc-live/2",
        scope="current_install" if build_dir is None else "build_tree",
        backend=backend,
        revision=install["revision"],
        prefix=str(prefix),
        physical_device=nv_identity or device,
        device=device,
        verify_only=verify_only,
        baseline=baseline,
        python_reference=python_reference,
        provider=str(provider),
        installed=installed,
        case_manifest=str(manifest_path),
        extra_manifest=str(case_manifest) if case_manifest else None,
        imgproc_suite=suite,
        requested_case_groups=requested_groups,
        python_profile=None if verify_only else profile,
        python_timing=None if verify_only else dict(
            warmup_ms=warmup, measurement_ms=measurement, samples=samples,
        ),
        python_timing_protocol=(
            None
            if verify_only
            else (
                "flagcv-imgproc-hip-current-stream-event-median/1"
                if hip
                else event_protocol(preset, warmup, measurement)
            )
        ),
        cpp_timing_protocol=(
            None
            if verify_only
            else (
                "flagcv-imgproc-hip-event-and-sync-wall/1"
                if hip
                else "flagcv-imgproc-cuda-batched-event-and-sync-wall/1"
            )
        ),
        cache_policy=(
            None
            if verify_only
            else "warm buffers without L2 flush" if hip else "installed Triton do_bench"
        ),
        rows=[],
    )
    failed = []
    with TemporaryDirectory(prefix="flagcv-imgproc-") as work:
        work = Path(work)
        env["TRITON_CACHE_DIR"] = str(work / "triton-cache")
        trace = work / "compile.jsonl"
        if diagnostics:
            compiler = work / "compiler"
            compiler.write_text(
                "#!/bin/sh\nexec "
                + shlex.join([sys.executable, str(support), "--compile-trace"])
                + "\n"
            )
            compiler.chmod(0o700)
            env["FLAGCV_IMGP_COMPILE_TRACE"] = str(trace)
            env["FLAGCV_PYTHON"] = str(compiler)
        else:
            env.setdefault("FLAGCV_PYTHON", sys.executable)
            env["FLAGCV_CACHE_DIR"] = str(work / "flagcv-cache")
        manifest = work / "selection.json"
        for index, case in enumerate(selected):
            fixture = registry[case]
            family = fixture["family"]
            binary = runners / f"flagcv_imgproc_{family}"
            manifest.write_text(json.dumps([fixture["data"]]))
            command = [
                sys.executable,
                str(package / f"{family}.py"),
                "--matrix",
                str(manifest),
                "--profile",
                profile,
            ]
            cpp_command = [str(binary), case]
            if family == "first" and case_manifest and case in seen:
                cpp_command.extend(first_args(fixture["data"]))
            case_env = env.copy()
            if diagnostics:
                trace.write_text("")
                case_env["FLAGCV_CACHE_DIR"] = str(work / f"flagcv-cache-{index}")
            input_sha = None
            if "legacy_ids" in fixture:
                row = fixture["data"]
                matrices = (
                    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.5, 0.0, 1.0, 0.5],
                    [0.9, -0.43589, 40.0, 0.43589, 0.9, -20.0],
                )
                if row["inverse"] or (
                    row["matrix"] is not None
                    and row["matrix"] != matrices[row["geometry"]]
                ):
                    raise ValueError(f"unsupported frozen matrix for {case}")
                path = work / "input.raw"
                input_sha = legacy_input(row, path)
                case_env["FLAGCV_IMGP_INPUT"] = str(path)
                if row["background"]:
                    case_env["FLAGCV_IMGP_BACKGROUND"] = row["background"]
            cpp_raw = subprocess.run(
                cpp_command, cwd=work, env=case_env, text=True, capture_output=True
            )
            python_raw = subprocess.run(
                command, cwd=work, env=case_env, text=True, capture_output=True
            )
            compilation = []
            execution = {
                "cpp": {
                    "status": cpp_raw.returncode,
                    "stdout": cpp_raw.stdout,
                    "stderr": cpp_raw.stderr,
                },
                "python": {
                    "status": python_raw.returncode,
                    "stdout": python_raw.stdout,
                    "stderr": python_raw.stderr,
                },
            }
            try:
                if diagnostics:
                    compilation = [
                        json.loads(line) for line in trace.read_text().splitlines()
                    ]
                    if not any(
                        item["request"]["op"] == "compile" for item in compilation
                    ):
                        raise ValueError("missing C++ code-object receipt")
                if cpp_raw.returncode or python_raw.returncode:
                    raise ValueError(
                        f"C++ exit {cpp_raw.returncode}, "
                        f"Python exit {python_raw.returncode}"
                    )
                if verify_only:
                    cpp = cpp_verified(case, cpp_raw.stdout)
                elif hip:
                    cpp = hip_cpp_samples(case, cpp_raw.stdout, profile)
                else:
                    cpp = cpp_samples(family, case, cpp_raw.stdout)
                python = python_samples(
                    case, python_raw.stdout, profile, verify_only, samples=samples,
                )
                if baseline == "none" and not verify_only:
                    require_candidate_only(case, cpp, python)
            except (ValueError, KeyError, TypeError) as error:
                failed.append(case)
                result["rows"].append(
                    dict(
                        case=case,
                        family=family,
                        status="FAIL",
                        diagnostic=str(error),
                        execution=execution,
                        cpp_compilation=compilation,
                    )
                )
                continue
            row = dict(
                case=case, family=family, fixture=fixture, cpp=cpp, python=python
            )
            if diagnostics:
                row.update(cpp_compilation=compilation, execution=execution)
            if input_sha:
                row["shared_input_sha256"] = input_sha
            result["rows"].append(row)
            print(
                case,
                "C++",
                cpp["repeat"]["classification"],
                "Python",
                python["classification"],
                flush=True,
            )
        if diagnostics:
            result["compiled_metadata"] = [
                json.loads(path.read_text())
                for path in sorted((work / "triton-cache").rglob("*.json"))
                if not path.name.startswith("__grp__")
            ]
    result["status"] = "FAIL" if failed else "PASS"
    if summary:
        summary.write_text(json.dumps(result, indent=2) + "\n")
    if failed:
        raise ValueError("live Imgproc cases failed: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--prefix", type=Path, help="FlagCV installation prefix")
    location.add_argument("--build-dir", type=Path, help="Build from this checkout")
    parser.add_argument("--backend", choices=("nvidia", "amd", "hygon"))
    parser.add_argument("--case", action="append", help="Imgproc case ID (repeatable)")
    parser.add_argument("--case-manifest", type=Path)
    parser.add_argument("--imgproc-suite", choices=("core",),
                        help="Select the single-image Core suite instead of --case")
    parser.add_argument("--profile", choices=PROFILES, default="default")
    parser.add_argument("--warmup", type=int, help="Python warmup in milliseconds")
    parser.add_argument(
        "--iter", type=int, help="Python measurement budget in milliseconds"
    )
    parser.add_argument("--benchmark-samples", type=int, help="Python paired rounds")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true",
                        help="Check C++ and Python outputs without timing")
    parser.add_argument("--device-uuid",
                        help="Physical GPU UUID, required for installed HIP runs")
    parser.add_argument(
        "--diagnostics", action="store_true", help="record compiler traces"
    )
    parser.add_argument("--baseline-adapter", type=Path)
    parser.add_argument("--baseline", choices=("auto", "none"), default="auto")
    args = parser.parse_args()
    run_live(
        args.prefix,
        args.case,
        args.profile,
        args.output,
        build_dir=args.build_dir,
        backend=args.backend,
        verify_only=args.verify_only,
        expected_uuid=args.device_uuid,
        case_manifest=args.case_manifest,
        suite=args.imgproc_suite,
        baseline_adapter=args.baseline_adapter,
        baseline=args.baseline,
        diagnostics=args.diagnostics,
        warmup=args.warmup,
        measurement=args.iter,
        samples=args.benchmark_samples,
    )


if __name__ == "__main__":
    main()
