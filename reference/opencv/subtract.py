# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU saturating subtraction."""

from ._opencv import evaluate


def reference(a, b, dst):
    return evaluate("subtract", (a, b), dst)
