# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Python bindings for OpenCV C++ baselines with per-workload CPU/CUDA selection."""

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

from workloads.image_cases import DEPTHS


def library_path():
    default = Path(__file__).resolve().parents[2] / "build/baseline/libflagcv_opencv_baseline.so"
    return Path(os.environ.get("FLAGCV_OPENCV_BASELINE_LIBRARY", default))


@lru_cache(maxsize=None)
def library(path):
    lib = ctypes.CDLL(path)
    signatures = {
        "version": (ctypes.c_char_p, []),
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
                ctypes.c_void_p,
            ],
        ),
        "select": (ctypes.c_char_p, [ctypes.c_void_p, ctypes.c_void_p]),
        "copy_output": (
            ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        ),
    }
    for name, (result, args) in signatures.items():
        function = getattr(lib, "flagcv_baseline_" + name)
        function.restype, function.argtypes = result, args
    return lib


class ImageBaseline:
    """Own independent baseline buffers; callers provide the measurement stream."""

    def __init__(self, case, source=None, maps=(), second=None):
        self.lib = library(library_path())
        self.context = self.lib.flagcv_baseline_create(json.dumps(case).encode(), 1)
        if not self.context:
            raise RuntimeError(self.error())
        if source is None:
            return
        host = source.detach().cpu().contiguous()
        host_maps = [m.detach().cpu().contiguous() for m in maps]
        host_second = second.detach().cpu().contiguous() if second is not None else None
        try:
            self.check(
                self.lib.flagcv_baseline_set_input(
                    self.context,
                    host.data_ptr(),
                    DEPTHS[case["dtype"]],
                    *([m.data_ptr() for m in host_maps] or [None, None]),
                    host_second.data_ptr() if host_second is not None else None,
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

    def select_backend(self, stream=None):
        """Probe the exact workload, returning a backend and an explicit reason.

        The caller supplies a CUDA stream on the device used for preparation.
        Unknown errors propagate; no Python-side fallback rules are applied.
        """
        result = self.lib.flagcv_baseline_select(self.context, stream)
        if result is None:
            raise RuntimeError(self.error())
        return json.loads(result)

    def output(self, prototype):
        """Copy a dense result to the host for checks outside the timing region."""
        import torch

        output = torch.empty_like(prototype, device="cpu")
        self.check(
            self.lib.flagcv_baseline_copy_output(
                self.context, output.data_ptr(), output.numel() * output.element_size()
            )
        )
        return output

    def close(self):
        if self.context:
            self.lib.flagcv_baseline_destroy(self.context)
            self.context = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
