# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixtures shared by tests of the optional native performance baseline."""

import pytest

from baseline.opencv import library_path


@pytest.fixture(scope="module")
def opencv_baseline_stream():
    torch = pytest.importorskip("torch")
    if torch.version.hip or not torch.cuda.is_available() or not library_path().is_file():
        pytest.skip("Requires the native OpenCV CUDA baseline and a CUDA device")
    return torch.cuda.Stream()
