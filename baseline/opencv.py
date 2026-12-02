# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Python bindings for OpenCV C++ baselines with per-workload CPU/CUDA selection."""

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

from workloads.image_cases import DEPTHS


@lru_cache(maxsize=None)
def library(path):
    lib = ctypes.CDLL(path)
    signatures = {
        "error": (ctypes.c_char_p, []),
        "create": (ctypes.c_void_p, [ctypes.c_char_p, ctypes.c_int]),
        "destroy": (None, [ctypes.c_void_p]),
        "run": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]),
        "set_input": (
            ctypes.c_int,
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ],
        ),
        "prepare_cuda": (ctypes.c_int, [ctypes.c_void_p]),
        "select": (ctypes.c_char_p, [ctypes.c_void_p, ctypes.c_void_p]),
        "cpu_ms": (ctypes.c_double, [ctypes.c_void_p]),
    }
    for name, (result, args) in signatures.items():
        function = getattr(lib, "flagcv_baseline_" + name)
        function.restype, function.argtypes = result, args
    return lib


class ImageBaseline:
    """Own independent baseline buffers; callers provide the measurement stream."""

    def __init__(self, case, source=None, maps=()):
        path = os.environ.get(
            "FLAGCV_OPENCV_BASELINE_LIBRARY",
            str(
                Path(__file__).resolve().parents[1]
                / "build/baseline/libflagcv_opencv_baseline.so"
            ),
        )
        self.lib = library(path)
        self.context = self.lib.flagcv_baseline_create(json.dumps(case).encode(), 1)
        if not self.context:
            raise RuntimeError(self.error())
        if source is None:
            return
        host = source.detach().cpu().contiguous()
        host_maps = [m.detach().cpu().contiguous() for m in maps]
        try:
            self.check(
                self.lib.flagcv_baseline_set_input(
                    self.context,
                    host.data_ptr(),
                    DEPTHS[case["dtype"]],
                    *([m.data_ptr() for m in host_maps] or [None, None])
                )
            )
        except Exception:
            self.close()
            raise

    def error(self):
        return self.lib.flagcv_baseline_error().decode()

    def check(self, status):
        if status:
            raise RuntimeError(self.error())

    def run(self, stream=None):
        self.check(self.lib.flagcv_baseline_run(self.context, stream))

    def prepare_cuda(self):
        self.check(self.lib.flagcv_baseline_prepare_cuda(self.context))

    def select_backend(self, stream=None):
        """Probe the exact workload, returning a backend and an explicit reason.

        The caller supplies a CUDA stream on the device used for preparation.
        Unknown errors propagate; no Python-side fallback rules are applied.
        """
        result = self.lib.flagcv_baseline_select(self.context, stream)
        if result is None:
            raise RuntimeError(self.error())
        return json.loads(result)

    def cpu_ms(self):
        return self.lib.flagcv_baseline_cpu_ms(self.context)

    def close(self):
        if self.context:
            self.lib.flagcv_baseline_destroy(self.context)
            self.context = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
