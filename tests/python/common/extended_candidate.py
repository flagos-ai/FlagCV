# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare production Triton kernels for the extended evaluation cases."""

import struct

from workloads.extended import (
    BOUNDS,
    BLOB_SIZE,
    FILL,
    MEAN,
    SCALE,
    blob_geometry,
    contour_views,
)


def prepare(op, vendor, src, dst, option, compile_launch):
    import torch

    def launch(kernel, images, params, constants, floats=()):
        specs = [
            {
                "name": key,
                "depth": {"uint8": "8U", "float32": "32F", "int32": "32S"}[
                    str(tensor.dtype).split(".")[-1]
                ],
                "channels": tensor.shape[-1] if tensor.ndim == 3 else 1,
                "aligned16": tensor.data_ptr() % 16 == 0,
            }
            for key, tensor in images.items()
        ]
        # Blob's public lowering places its trailing plane_size after the
        # specialization parameters in the kernel ABI.
        runtime_names = [key for key in params if key != "plane_size"]
        names = [*runtime_names, *constants]
        if "plane_size" in params:
            names.append("plane_size")
        records = [
            (
                {"name": key, "type": "constexpr", "value": constants[key]}
                if key in constants
                else {
                    "name": key,
                    "type": "fp32" if key in floats else "i32",
                    "div16": False,
                }
            )
            for key in names
        ]
        return compile_launch(vendor, kernel, dst, images, specs, params, records)

    def scalar_words(value, code):
        bits = struct.pack("="+code, value).ljust(8, b"\0")
        return struct.unpack("=ii", bits)

    h, w = src.shape[:2]
    if op == "inRange":
        params = {
            "width": w,
            "height": h,
            "src_stride": src.stride(0),
            "dst_stride": dst.stride(0),
        }
        dtype = str(src.dtype).split(".")[-1]
        for prefix, bounds in zip(("lo", "hi"), BOUNDS[dtype]):
            for c, bound in enumerate((*bounds, 0)):
                low, high = (
                    scalar_words(bound, "f")
                    if dtype == "float32"
                    else scalar_words(round(bound), "q")
                )
                params[f"{prefix}{c}_a"], params[f"{prefix}{c}_b"] = low, high
        return [
            launch(
                "in_range",
                {"src": src, "dst": dst},
                params,
                {"CHANNELS": 3, "KIND": int(dtype == "float32")},
            )
        ]
    if op == "blobFromImagesWithParams":
        h //= 2
        dh, dw = BLOB_SIZE
        sh, sw = blob_geometry(h, w, option)
        params = dict(src_w=w, src_h=h, dst_w=dw, dst_h=dh, scaled_w=sw, scaled_h=sh,
                      pad_left=(dw-sw)//2, pad_top=(dh-sh)//2)
        params["x_lo"], params["x_hi"] = scalar_words(w/sw, "d")
        params["y_lo"], params["y_hi"] = scalar_words(h/sh, "d")
        floats = {
            f"{name}{c}": float(value)
            for name, values in zip(("s", "m", "v"), (SCALE, MEAN, FILL))
            for c, value in enumerate(values)
        }
        params.update(floats, plane_size=dh*dw)
        return [
            launch(
                "blob_from_images_with_params",
                {"src": src, "dst": dst},
                params,
                {"PLANES": 6, "SWAP": 1, "HALF": int(w == 2 * sw and h == 2 * sh)},
                floats,
            )
        ]
    groups = (w+31)//32
    scratch = torch.empty(
        h * w + groups * h + 4 * (h * w + 2), dtype=torch.int32, device=src.device
    )
    labels, masks, meta = scratch.split((h*w, groups*h, 4*(h*w+2)))
    points, offsets, hierarchy, counts = contour_views(dst, h, w)
    return [
        launch(
            "contour_candidates",
            {"src": src, "labels": labels, "masks": masks},
            {"width": w, "height": h, "groups": groups},
            {},
        ),
        launch(
            "contour_trace",
            dict(
                labels=labels,
                masks=masks,
                meta=meta,
                points=points,
                offsets=offsets,
                hierarchy=hierarchy,
                counts=counts,
            ),
            {"width": w, "height": h},
            {
                "groups": groups,
                "TREE": int(option),
                "ROW_BLOCK": 1 << (w - 1).bit_length(),
            },
        ),
    ]
