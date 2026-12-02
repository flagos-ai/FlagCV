# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Python add entry point using the pointwise kernel shared with C++."""

import triton

from kernels.common.pointwise import pointwise_kernel


def add(a, b, dst):
    height, width = a.shape
    block_x, block_y = 1024 // a.element_size(), 4
    pointwise_kernel[(triton.cdiv(width, block_x), triton.cdiv(height, block_y))](
        a, b, dst, width, height, a.stride(0), b.stride(0), dst.stride(0),
        CHANNELS=1, MODE=0, BLOCK_X=block_x, BLOCK_Y=block_y, num_warps=4,
    )
    return dst
