# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU unmasked bitwise complement."""

from ._opencv import evaluate


def reference(src, dst):
    return evaluate("bitwise_not", (src,), dst)
