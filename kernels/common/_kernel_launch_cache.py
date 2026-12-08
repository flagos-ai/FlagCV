# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse compiled launches with parameter invalidation and dynamic streams.

Prepared settings own their cache. Ordinary mappings use a bounded, thread-local
cache so the same public kernel call benefits without a benchmark-only adapter.
"""

from copy import deepcopy
from threading import local

import torch
import triton


_ordinary_cases = local()


class _Cache(dict):
    def __init__(self, case):
        super().__init__()
        self.case_id = id(case)
        self.parameters = deepcopy(dict(case))
        self.configuration = deepcopy(getattr(case, "_configuration", None))


def _cache(case):
    cache = getattr(case, "_launches", None)
    if cache is None:
        cache = getattr(_ordinary_cases, "cache", None)
    if (not isinstance(cache, _Cache) or cache.case_id != id(case)
            or cache.parameters != case
            or cache.configuration != getattr(case, "_configuration", None)):
        cache = _Cache(case)
        if hasattr(case, "_launches"):
            case._launches = cache
        else:
            _ordinary_cases.cache = cache
            _ordinary_cases.owner = case
    return cache


def _native_launcher(kernel):
    """Triton 3.6.0's CUDA launcher ABI; unknown versions use its normal runner.

    Reuse Triton's generated C extension, including Tensor pointer validation.
    Scratch allocations, debugger instrumentation and launch hooks must retain
    the ordinary runner. No raw device pointer conversion is cached here.
    """
    launcher = kernel.run
    if (not triton.__version__.startswith("3.6.0")
            or type(launcher).__module__ != "triton.backends.nvidia.driver"
            or type(launcher).__name__ != "CudaLauncher"
            or getattr(kernel.metadata, "debug_enabled", False)
            or getattr(kernel.metadata, "debug_launch_hidden_arg", False)
            or launcher.global_scratch_size or launcher.profile_scratch_size):
        return None
    return (launcher.launch, kernel.function, launcher.launch_cooperative_grid,
            launcher.launch_pdl, kernel.packed_metadata)


def _has_hooks(hook):
    # FlagTree installs empty HookChain objects by default. An exact empty
    # chain has no side effects; arbitrary callables still use the runner.
    if type(hook) is getattr(triton.knobs, "HookChain", None):
        return bool(hook.calls)
    return hook is not None


class Launch:
    def __init__(self, inputs, launches):
        launches = tuple(launches)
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
        self.native = []
        if self.device_type == "cuda" and torch.version.hip is None:
            for kernel, grid, args in launches:
                launcher = _native_launcher(kernel)
                if launcher is None:
                    self.native.clear()
                    break
                call, function, cooperative, pdl, metadata = launcher
                grid = tuple(grid) + (1,) * (3 - len(grid))
                # Only the stream changes. Tensor objects remain arguments so
                # Triton's C extension resolves and checks their live pointers.
                arguments = [*grid, None, function, cooperative, pdl,
                             None, None, metadata, None, None, None, *args]
                self.native.append((call, arguments))
        # Bind metadata checks once. Detached views preserve storage/layout,
        # not pixels; is_set_to never reads device memory.
        self.guards = tuple(
            (value, value.dtype, value.is_set_to, value.detach())
            if isinstance(value, torch.Tensor) else (value, None, None, None)
            for value in inputs
        )

    def matches(self, inputs):
        if len(inputs) != len(self.guards):
            return False
        for value, (original, dtype, matches, layout) in zip(inputs, self.guards):
            if value is not original:
                return False
            if layout is not None and (value.dtype != dtype or not matches(layout)):
                return False
        return True

    def __call__(self):
        if self.device_type != "cuda":
            for runner, args in self.calls:
                runner(*args)
            return
        stream = torch._C._cuda_getCurrentRawStream(self.device)
        if (self.native and not _has_hooks(triton.knobs.runtime.launch_enter_hook)
                and not _has_hooks(triton.knobs.runtime.launch_exit_hook)):
            for call, arguments in self.native:
                arguments[3] = stream
                call(*arguments)
            return
        for runner, args in self.calls:
            runner(*args, stream=stream)



def lookup(case, key, inputs):
    cache = _cache(case)
    entry = cache.get(key)
    if (
        entry is not None
        and entry.matches(inputs)
    ):
        return entry
    return None


def remember(case, key, inputs, launches):
    _cache(case)[key] = Launch(inputs, launches)
