# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU extrema with explicit NaN and signed-zero semantics."""


def reference(src1, src2, dst):
    import cv2
    import numpy as np
    import torch

    left = src1.detach().cpu().numpy()
    right = src2.detach().cpu().numpy()
    result = cv2.min(left, right).reshape(left.shape)
    if src1.dtype.is_floating_point:
        # Match the public semantics for single NaNs and tied zeros.
        left_nan, right_nan = np.isnan(left), np.isnan(right)
        np.copyto(result, left, where=right_nan)
        np.copyto(result, right, where=left_nan & ~right_nan)
        zeros = (left == 0) & (right == 0)
        negative = np.signbit(left) | np.signbit(right)
        np.copyto(result, np.where(negative, -0.0, 0.0), where=zeros)
    dst.copy_(torch.from_numpy(result))
    return dst
