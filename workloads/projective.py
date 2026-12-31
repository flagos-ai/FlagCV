# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared transform fixtures and deterministic geometry inputs."""

IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
GENERAL = (1.08, 0.043, -1.49, -0.02, 0.93, -0.51, 0.002, -0.003, 1.0)
POLE = (0.3, 0.0, -1.0, 0.1, 0.3, 0.0, 1.0, 0.0, -4.0)
VALUES = (2.5, -1.25, 123.0, 9.0)


def geometry_inputs(src_shape, dst_shape, depth, seed):
    import numpy as np

    rng = np.random.default_rng(seed)

    def image(shape):
        if depth == "float32":
            return rng.uniform(-2.0, 2.0, shape).astype(depth)
        return rng.integers(0, 256 if depth == "uint8" else 65536, shape, dtype=depth)

    return image(src_shape), image(dst_shape)


def map_inputs(height, width, relative, layout, x_values=None, y_values=None):
    import cv2
    import numpy as np

    y, x = np.mgrid[:height, :width]
    u = (x * 23 + y * 9) % 337 / 10 - 1.11 if x_values is None else x_values
    v = (x * 5 + y * 63) % 191 / 10 - 1.11 if y_values is None else y_values
    xy = np.stack((u - x if relative else u, v - y if relative else v), axis=-1).astype(
        "float32"
    )
    if layout == 0:
        return (xy,), 0
    if layout == 1:
        return (np.ascontiguousarray(xy[..., 0]), np.ascontiguousarray(xy[..., 1])), 1
    integer, frac = cv2.convertMaps(
        xy, None, cv2.CV_16SC2, nninterpolation=(layout == 4)
    )
    if layout == 4:
        return (integer,), 3
    if layout == 3:
        frac = frac.view("int16")
    return (integer, frac), 2
