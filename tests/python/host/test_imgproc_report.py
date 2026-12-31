# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check timing admission for build-tree and installed Imgproc reports."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmark import imgproc_live
from benchmark.imgproc_live import cpp_samples, hip_cpp_samples, python_samples
from benchmark.python import test_installed_imgproc_benchmark as imgproc_benchmark
from workloads.imgproc import benchmark_cases, core_cases, operator_for, timing_map


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), None])
def test_python_rejects_invalid_candidate_or_comparable_baseline(bad):
    row = dict(id="case", classification="COMPARABLE", launch={"kernel": "fixture"},
               event_us={"flagcv": 2, "opencv_cuda": 3},
               pairs=[{"flagcv": 2, "opencv_cuda": 3} for _ in range(3)])
    python_samples("case", json.dumps(row), "default", False)
    for name in ("flagcv", "opencv_cuda"):
        row["pairs"][1][name] = bad
        with pytest.raises(ValueError, match="invalid measured latency"):
            python_samples("case", json.dumps(row), "default", False)
        row["pairs"][1][name] = row["event_us"][name]


def test_python_candidate_only_and_verify_only():
    row = dict(id="case", classification="CANDIDATE_ONLY", launch={"kernel": "fixture"},
               event_us={"flagcv": 2}, pairs=[{"flagcv": 2} for _ in range(3)])
    python_samples("case", json.dumps(row), "default", False)
    assert python_samples("case", json.dumps(row), "default", False, samples=3) == row
    with pytest.raises(ValueError, match="missing Imgproc Python timing samples"):
        python_samples("case", json.dumps(row), "default", False, samples=2)
    row["pairs"][0]["flagcv_window"] = {"raw_us": [2, 0, 3]}
    with pytest.raises(ValueError, match="invalid measured latency"):
        python_samples("case", json.dumps(row), "default", False)
    receipt = dict(id="case", classification="VERIFIED", launch={"kernel": "fixture"},
                   candidate_verified=True)
    assert python_samples("case", json.dumps(receipt), "default", True) == receipt


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf", ""])
def test_cpp_rejects_invalid_candidate_or_comparable_baseline(bad):
    def samples(flag="2", native="3", state="COMPARABLE"):
        return "\n".join(
            f"PERF,case,{state},repeat,{i},2,{flag},3,{native}" for i in range(11)
        )

    assert (
        cpp_samples("geometry", "case", samples())["repeat"]["formal_ratios"]["wall"]
        == 1.5
    )
    with pytest.raises(ValueError, match="invalid measured latency"):
        cpp_samples("geometry", "case", samples(flag=bad))
    with pytest.raises(ValueError, match="invalid measured latency"):
        cpp_samples("geometry", "case", samples(native=bad))

    result = cpp_samples("geometry", "case", samples(native="", state="NATIVE_REFUSED"))
    assert result["repeat"]["formal_ratios"] is None


def test_cpp_hip_allows_host_only_wall_timings():
    samples = "\n".join(f"HIPPERF,case,repeat,{i},25,100,3," for i in range(3))
    assert hip_cpp_samples("case", samples, "default")["repeat"]["timing"] == {
        "flagcv_sync_wall_us": 3,
    }
    with pytest.raises(ValueError, match="invalid measured latency"):
        hip_cpp_samples(
            "case", samples + "\nHIPPERF,case,repeat,0,25,100,3,nan", "default"
        )


def test_candidate_only_constraint_checks_every_timing_group():
    cpp = {name: {"classification": "CANDIDATE_ONLY"}
           for name in ("repeat", "reset_included")}
    python = {"classification": "CANDIDATE_ONLY",
              "reset_included": {"classification": "CANDIDATE_ONLY"}}
    imgproc_live.require_candidate_only("case", cpp, python)
    groups = {
        "C++ repeat": cpp["repeat"],
        "C++ reset_included": cpp["reset_included"],
        "Python repeat": python,
        "Python reset_included": python["reset_included"],
    }
    for name, group in groups.items():
        group["classification"] = "NATIVE_REFUSED"
        with pytest.raises(ValueError, match="requires CANDIDATE_ONLY") as error:
            imgproc_live.require_candidate_only("case", cpp, python)
        assert str(error.value).endswith(name)
        group["classification"] = "CANDIDATE_ONLY"


def test_live_timing_overrides_use_shared_protocol(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "imgproc_live.py",
        "--prefix", "/tmp/prefix",
        "--case", "resize-0000",
        "--warmup", "7",
        "--iter", "13",
        "--benchmark-samples", "2",
        "--baseline", "none",
        "--output", "/tmp/report.json",
    ])
    received = {}
    monkeypatch.setattr(
        imgproc_live, "run_live", lambda *args, **kwargs: received.update(kwargs)
    )
    imgproc_live.main()
    assert (received["warmup"], received["measurement"], received["samples"]) == (
        7,
        13,
        2,
    )
    assert received["baseline"] == "none"


def test_build_tree_must_match_source(tmp_path):
    (tmp_path / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/other")
    with pytest.raises(ValueError, match="another source tree"):
        imgproc_live.run_live(None, [], "default", None, build_dir=tmp_path)


def test_installed_package_requires_a_unique_manifest(tmp_path):
    with pytest.raises(ValueError, match="expected one installed"):
        imgproc_live.installed_package(tmp_path)
    for name in ("first", "second"):
        package = tmp_path / name / "flagcv/benchmark/imgproc"
        package.mkdir(parents=True)
        (package / "live-install.json").touch()
    with pytest.raises(ValueError, match="expected one installed"):
        imgproc_live.installed_package(tmp_path)


@pytest.mark.parametrize("installed", [False, True])
def test_imgproc_benchmark_disables_native_comparison(tmp_path, monkeypatch, installed):
    package = tmp_path / "share/flagcv/benchmark/imgproc"
    package.mkdir(parents=True)
    (package / "live-install.json").touch()
    monkeypatch.setenv("FLAGCV_BUILD_DIR", str(tmp_path))
    if installed:
        monkeypatch.setenv("FLAGCV_IMGPROC_PREFIX", str(tmp_path))
    else:
        monkeypatch.delenv("FLAGCV_IMGPROC_PREFIX", raising=False)
    options = {
        "quick": True,
        "benchmark_profile": "default",
        "benchmark_samples": 3,
        "baseline": "none",
    }
    config = SimpleNamespace(
        getoption=options.get, _evaluation=SimpleNamespace(calls=0, payload={})
    )
    request = SimpleNamespace(config=config, node=SimpleNamespace())
    if not installed:
        request.getfixturevalue = lambda name: (tmp_path, "amd")
    case = "resize-0000"

    def run(command, **kwargs):
        assert ("--prefix" in command) == installed
        assert ("--build-dir" in command) != installed
        assert command[command.index("--baseline") + 1] == "none"
        report = dict(
            status="PASS", baseline="none", python_timing_protocol="fixture",
            rows=[dict(
                case=case, fixture={"data": case},
                python=dict(classification="CANDIDATE_ONLY", event_us={"flagcv": 2},
                            pairs=[{"flagcv": 2}]),
            )],
        )
        (tmp_path / "imgproc.json").write_text(json.dumps(report))

    monkeypatch.setattr(subprocess, "run", run)
    imgproc_benchmark.test_installed_imgproc_benchmark(
        request, tmp_path, "resize", [case]
    )
    assert request.node._candidate_operator == "resize"
    assert config._evaluation.calls == 1
    row, = config._evaluation.payload["resize"]["details"][0]["result"]
    assert row["native_status"] == "disabled"
    assert row["formal_status"] == "disabled"
    assert row["formal_source"] is None and row["reference_target"] is None
    assert row["latency_base"] is None and row["speedup"] is None


def test_imgproc_case_list_comes_from_shared_manifest():
    cases = benchmark_cases("warpPerspective")
    assert cases
    assert all(row["config"]["op_name"] == "warpPerspective" for row in cases)
    assert all(row["case_id"].startswith("perspective-") for row in cases)


def test_shared_event_measurement_and_protocol(monkeypatch):
    from benchmark.protocol import (
        PROFILES, event_protocol, measure_event_ms,
    )

    profile = PROFILES["default"]
    assert event_protocol(profile, profile.warmup_ms, 100) == profile.name
    assert event_protocol(profile, 7, 13) == (
        "triton-do-bench-no-graph-7ms-warmup-13ms-median"
    )

    def do_bench(call, *, warmup, rep, return_mode):
        assert (warmup, rep, return_mode) == (7, 13, "median")
        call()
        return 2.5

    testing = pytest.importorskip("triton.testing")
    monkeypatch.setattr(testing, "do_bench", do_bench)
    assert measure_event_ms(lambda: None, 7, 13) == 2.5


def test_single_image_core():
    rows = core_cases()
    by_id = {row["id"]: row["data"] for row in rows}
    assert len(rows) == len(by_id) == 300
    operators = ("resize", "warpAffine", "cvtColor")
    counts = [sum(operator_for(r) == op for r in rows) for op in operators]
    assert counts == [92, 73, 135]
    groups = [benchmark_cases(op, "core") for op in operators]
    assert [len(group) for group in groups] == [92, 69, 135]
    timed = {row["case_id"] for group in groups for row in group}
    assert len(timed) == 296
    for op in operators:
        single = [
            row for row in benchmark_cases(op, timing=False)
            if "count" not in row["config"]["fixture"]
        ]
        assert {r["case_id"] for r in single} == {
            r["id"] for r in rows if operator_for(r) == op
        }
    aliases = timing_map(rows)
    for row in rows:
        if row["id"] not in timed:
            target = aliases[row["id"]]
            assert target in timed
            assert row["data"]["op"] == "warp" and row["data"]["mode"] == 3
            assert dict(row["data"], mode=1, id=target) == by_id[target]


def test_unified_core_coverage():
    from itertools import combinations
    from workloads.imgproc import representative_cases

    def pairs(rows):
        for row in rows:
            _, w, h, t, *args = row["case_id"].split("-")
            channels, depth = divmod(int(t), 32)
            yield from combinations(enumerate([(w, h), channels, depth, *args]), 2)

    for op, defaults in representative_cases().items():
        core = benchmark_cases(op, level="core", timing=False)
        full = benchmark_cases(op, timing=False)
        ids = {row["case_id"] for row in core}
        assert set(defaults) <= ids <= {row["case_id"] for row in full}
        if op in ("resize", "warpAffine", "cvtColor"):
            assert core == benchmark_cases(op, "core", timing=False)
        elif op in ("warpPerspective", "remap"):
            assert core == full
        else:
            assert set(pairs(core)) == set(pairs(full))
            if op == "threshold":
                assert all(r["case_id"] in ids for r in full
                           if not r["case_id"].endswith("-0"))


def test_installed_timing_scope():
    registry = {row["id"]: row for row in core_cases()}
    area, linear = "warp-0333", "warp-0286"
    pair = [area, linear]
    select = imgproc_live.select_cases
    assert select(pair, {}, registry)[0] == pair
    assert select(pair, {}, registry, timing=True) == (
        [linear], {area: linear, linear: linear}
    )
    assert select([area], {}, registry, timing=True)[0] == [area]
    assert benchmark_cases("warpAffine", selected={area})[0]["case_id"] == area
    assert len(benchmark_cases("warpAffine", selected=pair)) == 1
    all_ids = {row["case_id"] for row in benchmark_cases("warpAffine")}
    assert linear in all_ids and area not in all_ids
    assert {"warp-0337", "warp-0352"} <= all_ids
    assert len(timing_map(registry.values())) == 300
    assert len(set(timing_map(registry.values()).values())) == 296


def test_benchmark_table():
    from benchmark.report import benchmark_table

    row = dict(case_id="resize-0000", config={"fixture": {"depth": "8U"}},
               latency=0.012, latency_base=0.024, speedup=2.0, native_status="passed")
    group = {"dtype": "mixed", "result": [row]}
    payload = {"resize": {"details": [group]}}
    line = list(benchmark_table(payload))[-1]
    assert "0.012000" in line and "0.024000" in line and "2.000x" in line
    assert "uint8" in line and "resize-0000" in line
    row["native_status"] = "not_equivalent"
    assert list(benchmark_table(payload))[-1].count("N/A") == 2
    assert "Speedup" not in "".join(benchmark_table(payload, ["latency"]))
    assert row["speedup"] == 2.0
    assert not list(benchmark_table({"benchmarks": []}))
