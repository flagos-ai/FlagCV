# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Typed deterministic input construction for the shared acceptance workloads."""

from ._image_workload_utils import make_inputs


def case_tensors(case, args):
    """Decode source, destination, optional second source and remap tensors."""
    if case["op"] in ("add", "subtract", "multiply", "bitwise_and"):
        return args[0], args[2], args[1], ()
    maps = args[3:] if case["op"] == "remap" else ()
    return args[0], args[1], None, maps


def make_case_inputs(case, device, seed=991):
    import numpy as np
    import torch

    args = list(make_inputs(case, device))
    if case["op"] != "find_contours":
        source, _, second, _ = case_tensors(case, args)
        offset = 0
        for tensor in (source,) if second is None else (source, second):
            values = np.arange(tensor.numel(), dtype=np.uint32)
            values += np.uint32(seed + offset)
            values ^= values << np.uint32(13)
            values ^= values >> np.uint32(17)
            values ^= values << np.uint32(5)
            dtype = np.dtype(case["dtype"])
            if dtype.kind == "f":
                values = (values & 0xFFFFFF).astype(np.float32) / np.float32(16777216)
            image = values.astype(dtype).reshape(tuple(tensor.shape))
            tensor.copy_(torch.from_numpy(image))
            offset += tensor.numel()
    return tuple(args)
