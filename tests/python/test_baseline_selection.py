# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Functional CUDA support detection; this module never calls a timer."""

import os
from pathlib import Path

import pytest

from baseline.opencv import ImageBaseline
from workloads.image_cases import PROFILES, cases


@pytest.fixture(scope="module")
def probe_stream():
    torch = pytest.importorskip("torch")
    path = Path(
        os.environ.get(
            "FLAGCV_OPENCV_BASELINE_LIBRARY",
            "build/baseline/libflagcv_opencv_baseline.so",
        )
    )
    if not path.is_file() or not torch.cuda.is_available():
        pytest.skip("Requires the native OpenCV CUDA baseline and a CUDA device")
    return torch.cuda.Stream()


@pytest.mark.parametrize(
    "case", [c for op in PROFILES for c in cases(op)], ids=lambda c: c["case_id"]
)
def test_selection_executes_the_selected_backend(case, probe_stream):
    with ImageBaseline(case) as baseline:
        decision = baseline.select_backend(probe_stream.cuda_stream)
        assert decision["case_id"] == case["case_id"]
        assert decision["backend"] in ("cpu", "cuda")
        assert decision["opencv_version"]
        if decision["backend"] == "cpu":
            assert decision["reason"] in ("no_cuda_entry", "unsupported_cuda_workload")
            assert decision["detail"]
        else:
            assert decision["reason"] == "cuda_probe_succeeded"
        baseline.run(probe_stream.cuda_stream)
        probe_stream.synchronize()


def test_support_depends_on_shape_not_only_dtype(probe_stream):
    case = dict(
        op="resize",
        case_id="int32-copy",
        dtype="int32",
        shape=[16, 16],
        channels=1,
        params=dict(dsize=[16, 16], interpolation="nearest"),
    )
    with ImageBaseline(case) as baseline:
        assert baseline.select_backend(probe_stream.cuda_stream)["backend"] == "cuda"
    case["params"]["dsize"] = [8, 8]
    with ImageBaseline(case) as baseline:
        assert baseline.select_backend(probe_stream.cuda_stream)["backend"] == "cpu"


def test_invalid_workload_is_not_silently_downgraded(probe_stream):
    case = dict(
        op="resize",
        case_id="invalid-resize",
        dtype="uint8",
        shape=[16, 16],
        channels=1,
        params=dict(dsize=[-1, -1], interpolation="nearest"),
    )
    # Failure may occur during allocation or during the CUDA probe. Neither is
    # a successful CPU selection.
    with pytest.raises(RuntimeError):
        with ImageBaseline(case) as baseline:
            baseline.select_backend(probe_stream.cuda_stream)


@pytest.mark.parametrize(
    "case",
    [
        dict(
            op="resize",
            case_id="exact-nearest",
            dtype="uint8",
            shape=[16, 16],
            channels=1,
            params=dict(dsize=[8, 8], interpolation="nearest_exact"),
        ),
        dict(
            op="gaussian_blur",
            case_id="large-filter",
            dtype="float32",
            shape=[16, 16],
            channels=1,
            params=dict(ksize=33, sigma=0, border="reflect101"),
        ),
    ],
)
def test_cpu_supported_parameters_beyond_cuda_coverage(case, probe_stream):
    with ImageBaseline(case) as baseline:
        selected = baseline.select_backend(probe_stream.cuda_stream)
        assert selected["backend"] == "cpu"
        assert selected["reason"] == "unsupported_cuda_workload"


def test_unknown_interpolation_is_rejected(probe_stream):
    case = dict(
        op="resize",
        case_id="bad-mode",
        dtype="uint8",
        shape=[16, 16],
        channels=1,
        params=dict(dsize=[8, 8], interpolation="typo"),
    )
    with pytest.raises(RuntimeError, match="Unknown interpolation"):
        ImageBaseline(case)
