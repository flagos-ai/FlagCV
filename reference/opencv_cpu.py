# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Python bindings for the OpenCV C++ CPU correctness reference."""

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
        "run": (ctypes.c_int, [ctypes.c_void_p]),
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
        "copy_output": (
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
        ),
        "copy_contours": (ctypes.c_int, [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2),
        "summary": (ctypes.c_char_p, [ctypes.c_void_p]),
    }
    for name, (result, args) in signatures.items():
        function = getattr(lib, "flagcv_reference_" + name)
        function.restype, function.argtypes = result, args
    return lib


class ImageReference:
    """Own the native reference buffers; callers own candidate buffers and streams."""

    def __init__(self, case, source=None, maps=()):
        path = os.environ.get(
            "FLAGCV_OPENCV_REFERENCE_LIBRARY",
            str(
                Path(__file__).resolve().parents[1]
                / "build/reference/libflagcv_opencv_reference.so"
            ),
        )
        self.lib = library(path)
        self.context = self.lib.flagcv_reference_create(json.dumps(case).encode(), 1)
        if not self.context:
            raise RuntimeError(self.error())
        if source is None:
            return
        host = source.detach().cpu().contiguous()
        host_maps = [m.detach().cpu().contiguous() for m in maps]
        try:
            self.check(
                self.lib.flagcv_reference_set_input(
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
        return self.lib.flagcv_reference_error().decode()

    def check(self, status):
        if status:
            raise RuntimeError(self.error())

    def run(self):
        self.check(self.lib.flagcv_reference_run(self.context))

    def output(self, destination):
        import torch

        expected = torch.empty_like(destination, device="cpu")
        self.check(
            self.lib.flagcv_reference_copy_output(
                self.context,
                expected.data_ptr(),
                expected.numel() * expected.element_size(),
            )
        )
        return expected

    def close(self):
        if self.context:
            self.lib.flagcv_reference_destroy(self.context)
            self.context = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
