# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Typed deterministic input construction for the shared acceptance workloads."""

from ._image_workload_utils import make_inputs


def make_case_inputs(case, device, seed=991):
    import numpy as np
    import torch

    args = list(make_inputs(case, device))
    if case["op"] != "find_contours":
        shape = tuple(args[0].shape)
        values = np.arange(args[0].numel(), dtype=np.uint32) + np.uint32(seed)
        values ^= values << np.uint32(13)
        values ^= values >> np.uint32(17)
        values ^= values << np.uint32(5)
        dtype = np.dtype(case["dtype"])
        if dtype.kind == "f":
            values = (values & 0xFFFFFF).astype(np.float32) / np.float32(16777216)
        image = values.astype(dtype).reshape(shape)
        args[0].copy_(torch.from_numpy(image))
    return tuple(args)
