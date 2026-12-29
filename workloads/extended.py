# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Stable Core cases for the three extended operations."""

EXTENDED = ("findContours", "inRange", "blobFromImagesWithParams")
DIMS = ((224, 224), (480, 640), (1080, 1920))
BOUNDS = {
    "uint8": ((32, 64, 128), (192, 205, 230)),
    "float32": ((.125, .25, .5), (.75, .8, .9)),
}
BLOB_SIZE = (224, 224)
MEAN, SCALE, FILL = (2, 3, 4), (.125, .25, .5), (11, 17, 23)


def cases(op):
    if op == "findContours":
        for h, w in ((32, 32), *DIMS):
            for tree in (False, True):
                yield (op, "uint8", h, w, tree)
    else:
        for dtype in BOUNDS:
            for h, w in DIMS:
                for option in (
                    (False, True) if op == "blobFromImagesWithParams" else (False,)
                ):
                    yield (op, dtype, h, w, option)


def describe(case):
    op, dtype, h, w, option = case
    params = {"mask": None, "contiguous": True, "channels": 3, "variant": op}
    if op == "inRange":
        shapes = {"src": (h, w, 3), "dst": (h, w)}
        params.update(bounds=BOUNDS[dtype], output_dtype="uint8",
                      row_stride={"src": 3*w, "dst": w})
    elif op == "findContours":
        shapes = {"src": (h, w), "dst": (28*h*w + 5,)}
        params.update(
            channels=1,
            output_dtype="int32",
            retrieval="tree" if option else "external",
            approximation="simple",
            input_domain="nested-binary",
            row_stride={"src": w, "dst": shapes["dst"][0]},
        )
    else:
        shapes = {"src": (2*h, w, 3), "dst": (2, 3, *BLOB_SIZE)}
        params.update(
            letterbox=option,
            swap_rb=True,
            mean=MEAN,
            scale=SCALE,
            border=FILL,
            batch=2,
            output_dtype="float32",
            row_stride={"src": 3 * w, "dst": BLOB_SIZE[-1]},
        )
    return dtype, shapes, params


def make_inputs(case, device):
    import torch

    op, dtype, h, w, option = case
    _, shapes, params = describe(case)
    generator = torch.Generator(device="cpu").manual_seed(421)
    if op == "findContours":
        src = torch.zeros(shapes["src"], dtype=torch.uint8)
        src[1:1+h//2, 1:1+w//2] = 255
        src[4:4+h//3, 4:4+w//3] = 0
        src[7:7+h//4, 7:7+w//4] = 255
        src[h-10:h-4, w-10:w-4] = 255
    elif dtype == "uint8":
        src = torch.randint(
            0, 256, shapes["src"], dtype=torch.uint8, generator=generator
        )
    else:
        src = torch.rand(shapes["src"], generator=generator)
    dst = torch.empty(
        shapes["dst"], dtype=getattr(torch, params["output_dtype"]), device=device
    )
    return src.to(device), dst, option


def contour_views(dst, h, w):
    capacity = 4*h*w
    return dst.split((2*capacity, capacity+1, 4*capacity, 4))


def blob_geometry(h, w, letterbox):
    dh, dw = BLOB_SIZE
    if not letterbox:
        return dh, dw
    import numpy as np

    ratio = min(np.float32(dw) / np.float32(w), np.float32(dh) / np.float32(h))
    return int(np.float32(h)*ratio), int(np.float32(w)*ratio)
