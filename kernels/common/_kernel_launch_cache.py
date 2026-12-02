# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse a compiled launch for a prepared invocation without fixing its stream.

The cache belongs to a workload's prepared settings, never to a global image
pointer. Plain dictionaries retain the normal Triton JIT dispatch path.
"""

import torch


class Launch:
    def __init__(self, inputs, launches):
        self.inputs = inputs
        self.device = next(
            t.device.index for t in inputs if isinstance(t, torch.Tensor)
        )
        self.device_type = next(
            t.device.type for t in inputs if isinstance(t, torch.Tensor)
        )
        self.calls = [
            (
                kernel[
                    (
                        grid[0],
                        grid[1] if len(grid) > 1 else 1,
                        grid[2] if len(grid) > 2 else 1,
                    )
                ],
                args,
            )
            for kernel, grid, args in launches
        ]

    def __call__(self):
        if self.device_type != "cuda":
            for runner, args in self.calls:
                runner(*args)
            return
        stream = torch._C._cuda_getCurrentRawStream(self.device)
        for runner, args in self.calls:
            runner(*args, stream=stream)


def lookup(case, key, inputs):
    cache = getattr(case, "_launches", None)
    if cache is None:
        return None
    entry = cache.get(key)
    if (
        entry is not None
        and len(entry.inputs) == len(inputs)
        and all(old is new for old, new in zip(entry.inputs, inputs))
    ):
        return entry
    return None


def remember(case, key, inputs, launches):
    cache = getattr(case, "_launches", None)
    if cache is not None:
        cache[key] = Launch(inputs, launches)
