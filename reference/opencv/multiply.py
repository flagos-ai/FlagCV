# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU multiplication with unit scale."""

from ._opencv import evaluate


def reference(a, b, dst):
    return evaluate("multiply", (a, b), dst)
