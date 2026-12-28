# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU reference for elementwise minimum and maximum."""


def extrema(src1, src2, dst, *, maximum):
    import cv2
    import numpy as np
    import torch

    left = src1.detach().cpu().numpy()
    right = src2.detach().cpu().numpy()
    operation = cv2.max if maximum else cv2.min
    result = operation(left, right).reshape(left.shape)
    if src1.dtype.is_floating_point:
        left_nan = np.isnan(left)
        right_nan = np.isnan(right)
        np.copyto(result, left, where=right_nan)
        np.copyto(result, right, where=left_nan & ~right_nan)
        zeros = (left == 0) & (right == 0)
        sign_rule = np.logical_and if maximum else np.logical_or
        negative = sign_rule(np.signbit(left), np.signbit(right))
        np.copyto(result, np.where(negative, -0.0, 0.0), where=zeros)
    dst.copy_(torch.from_numpy(result))
    return dst
