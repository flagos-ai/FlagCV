# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check timing admission for installed Imgproc reports."""

import json

import pytest

from benchmark.imgproc_live import cpp_samples, hip_cpp_samples, python_samples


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
    row["pairs"][0]["flagcv_window"] = {"raw_us": [2, 0, 3]}
    with pytest.raises(ValueError, match="invalid measured latency"):
        python_samples("case", json.dumps(row), "default", False)
    receipt = dict(id="case", classification="VERIFIED", launch={"kernel": "fixture"},
                   candidate_verified=True)
    assert python_samples("case", json.dumps(receipt), "default", True) == receipt


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf", ""])
def test_cpp_rejects_invalid_candidate_or_comparable_baseline(bad):
    def samples(flag="2", native="3", state="COMPARABLE"):
        return "\n".join(f"PERF,case,{state},repeat,{i},2,{flag},3,{native}" for i in range(11))

    assert cpp_samples("geometry", "case", samples())["repeat"]["formal_ratios"]["wall"] == 1.5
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
        hip_cpp_samples("case", samples + "\nHIPPERF,case,repeat,0,25,100,3,nan", "default")
