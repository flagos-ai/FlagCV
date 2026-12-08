# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reject unsafe image extents before any allocation or kernel launch."""

from importlib import import_module
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("op", ["threshold", "cvt_color", "in_range"])
def test_large_image_is_rejected(op):
    function = getattr(import_module("kernels.common." + op), op)
    source = SimpleNamespace(numel=lambda: 2**31)
    with pytest.raises(ValueError, match="32-bit image offsets"):
        function(source, None, {})
