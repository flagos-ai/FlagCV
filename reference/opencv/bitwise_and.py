# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU unmasked bitwise AND."""

from ._opencv import evaluate


def reference(a, b, dst):
    return evaluate("bitwise_and", (a, b), dst)
