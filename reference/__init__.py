# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve OpenCV CPU references for all supported Python operator signatures."""

from functools import partial

_DEFAULT_REFERENCES = {}
_BACKEND_REFERENCES = {}


def get_reference(op_name, device):
    device_type = str(device).split(":", 1)[0]
    function = _BACKEND_REFERENCES.get((op_name, device_type))
    if function is None:
        function = _DEFAULT_REFERENCES.get(op_name)
    if function is None:
        from workloads._inputs import POINTWISE_OPS
        from workloads.image_cases import PROFILES

        if op_name in POINTWISE_OPS:
            from .opencv import reference

            function = partial(reference, op_name)
        elif op_name in PROFILES:
            from .opencv import image_reference

            function = image_reference
    if not callable(function):
        raise LookupError(f"No predefined reference for {op_name!r} on {device_type!r}")
    return function
