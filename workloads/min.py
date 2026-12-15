# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared shape, depth and mask grid for OpenCV CUDA binary operations."""

from dataclasses import dataclass

from workloads.core import PYTHON_SIZES

OP_NAME = "min"
DEPTHS = ("uint8", "int8", "uint16", "int16", "int32", "float32", "float64")


@dataclass(frozen=True)
class Case:
    shape: tuple[int, ...]
    dtype: str
    masked: bool = False
    special: bool = False

    @property
    def id(self):
        shape = "x".join(map(str, self.shape))
        return f"{shape}-{self.dtype}-mask{int(self.masked)}-special{int(self.special)}"


def _original_cases():
    return (
        *(Case((64, 67), dtype) for dtype in DEPTHS),
        Case((512, 513, 3), "float32"),
        *(Case((31, 127), dtype) for dtype in DEPTHS),
        *(Case((256, 257), dtype) for dtype in DEPTHS),
    )


TIMING_CASES = tuple(
    Case(shape, dtype) for shape in PYTHON_SIZES for dtype in ("uint8", "float32")
)
CORRECTNESS_CASES = (
    *_original_cases(),
    *(Case((1, 8), dtype, special=True) for dtype in ("float32", "float64")),
    *(Case((1, 16), dtype, special=True) for dtype in ("float32", "float64")),
)


def describe(case):
    shapes = dict.fromkeys(("src1", "src2", "dst"), case.shape)
    if case.masked:
        shapes["mask"] = case.shape[:2]
    params = {
        "channels": case.shape[2] if len(case.shape) == 3 else 1,
        "mask": "uint8" if case.masked else None,
        "contiguous": True,
    }
    return case.dtype, shapes, params


def make_inputs(case, device):
    import torch

    dtype = getattr(torch, case.dtype)
    generator = torch.Generator().manual_seed(913)
    if dtype.is_floating_point:
        a, b, dst = (
            torch.randn(case.shape, generator=generator).to(dtype) for _ in range(3)
        )
        if case.special:
            nan, inf = float("nan"), float("inf")
            one = a.new_tensor(1)
            next_one = torch.nextafter(one, a.new_tensor(2))
            tiny = torch.nextafter(a.new_tensor(0), one)
            left = [nan, 2, inf, 0.0, -0.0, -1, 3, -5, nan, -0.0, 0.0,
                    -inf, 1, next_one, tiny, -tiny]
            right = [1, -nan, -inf, -0.0, 0.0, -2, 3, 7, -nan, -0.0, 0.0,
                     -inf, next_one, 1, 0.0, -0.0]
            width = case.shape[1]
            a[0].copy_(a.new_tensor(left[:width]))
            b[0].copy_(b.new_tensor(right[:width]))
    else:
        info = torch.iinfo(dtype)
        a, b, dst = (
            torch.randint(info.min, info.max + 1, case.shape, generator=generator).to(
                dtype
            )
            for _ in range(3)
        )
    return a.to(device), b.to(device), dst.to(device)
