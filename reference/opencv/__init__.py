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

    def __init__(self, case, source=None, maps=(), second=None):
        self.op = case["op"]
        path = os.environ.get(
            "FLAGCV_OPENCV_REFERENCE_LIBRARY",
            str(
                Path(__file__).resolve().parents[2]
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
        host_second = second.detach().cpu().contiguous() if second is not None else None
        try:
            self.check(
                self.lib.flagcv_reference_set_input(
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


def image_reference(src, dst, case, *extra):
    import torch

    maps = extra if case["op"] == "remap" else ()
    with ImageReference(case, src, maps) as ref:
        ref.run()
        if case["op"] != "find_contours":
            dst.copy_(ref.output(dst))
        else:
            summary = json.loads(ref.lib.flagcv_reference_summary(ref.context))
            count, points = summary["contours"], summary["points"]
            host_points = torch.empty((points, 2), dtype=torch.int32)
            offsets = torch.empty(count + 1, dtype=torch.int32)
            hierarchy = torch.empty((count, 4), dtype=torch.int32)
            ref.check(
                ref.lib.flagcv_reference_copy_contours(
                    ref.context,
                    host_points.data_ptr(),
                    offsets.data_ptr(),
                    hierarchy.data_ptr(),
                    points,
                    count,
                )
            )
            dst.points[:points].copy_(host_points)
            dst.offsets[: count + 1].copy_(offsets)
            dst.hierarchy[:count].copy_(hierarchy)
            dst.counts.copy_(torch.tensor([count, points, 0, 0], dtype=torch.int32))
    return dst


def reference(op_name, *args):
    """Evaluate a pointwise/flip Python signature with OpenCV CPU."""
    from workloads._inputs import pointwise_case

    case, sources, dst = pointwise_case(op_name, args)
    with ImageReference(
        case, sources[0], second=sources[1] if len(sources) == 2 else None
    ) as ref:
        ref.run()
        dst.copy_(ref.output(dst))
    return dst
