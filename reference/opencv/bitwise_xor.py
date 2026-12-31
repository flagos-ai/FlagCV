# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV CPU bitwise reference with an optional one-channel mask."""


def reference(src1, src2, dst, mask=None):
    import cv2
    import torch

    left = src1.detach().cpu().numpy()
    right = src2.detach().cpu().numpy()
    if mask is None:
        result = cv2.bitwise_xor(left, right)
    else:
        result = dst.detach().cpu().contiguous().clone().numpy()
        cv2.bitwise_xor(left, right, dst=result, mask=mask.detach().cpu().numpy())
    dst.copy_(torch.from_numpy(result.reshape(tuple(dst.shape))))
    return dst
