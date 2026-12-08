# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU reference for elementwise min."""

from ._extrema import extrema


def reference(src1, src2, dst):
    return extrema(src1, src2, dst, maximum=False)
