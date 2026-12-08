# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared descriptions and input construction for image-operator workloads.

Inputs are contiguous HWC (HW for C1), or NHWC for batched preprocessing.
"""

SHAPES = ((224, 224), (480, 640), (1080, 1920), (2160, 3840))


DEPTHS = {
    "uint8": 0,
    "int8": 1,
    "uint16": 2,
    "int16": 3,
    "int32": 4,
    "float32": 5,
    "float64": 6,
    "float16": 7,
}
COMMON_DEPTHS = ("uint8", "uint16", "int16", "float32", "float64")


def matrix(dtypes, profiles):
    """Expand dtype x shape x modes identically for every operator."""
    result = []
    for dtype in dtypes:
        for shape in SHAPES:
            for item in profiles(shape, dtype):
                h, w = shape
                item["case_id"] = f"{item['op']}/{item['profile']}/{h}x{w}/{dtype}"
                if item["input_pattern"] == "ramp":
                    item["input_pattern"] = "xorshift32_seed991"
                result.append(item)
    return tuple(result)


class PreparedCase(dict):
    """Fixed invocation settings and a per-invocation compiled-launch cache."""

    def __init__(self, item):
        super().__init__(item)
        self._launches = {}


def case(op, profile, shape, dtype="uint8", channels=3, **params):
    height, width = shape
    return {
        "case_id": f"{op}/{profile}/{height}x{width}/{dtype}/c{channels}",
        "op": op,
        "profile": profile,
        "shape": [height, width],
        "dtype": dtype,
        "channels": channels,
        "layout": "HWC" if channels > 1 else "HW",
        "input_pattern": params.pop("input_pattern", "ramp"),
        "params": params,
    }


def output_shape(item):
    height, width = item["shape"]
    channels = item["channels"]
    op, params = item["op"], item["params"]
    if op == "resize":
        width, height = params["dsize"]
    elif op == "copy_make_border":
        height += params["top"] + params["bottom"]
        width += params["left"] + params["right"]
    elif op == "cvt_color" and params["code"] == "BGR2GRAY":
        channels = 1
    elif op == "in_range":
        channels = 1
    elif op == "blob_from_images_with_params":
        return (params["batch"], 3, params["dsize"][1], params["dsize"][0])
    elif op == "find_contours":
        return (height * width * 4, 2)
    return (height, width, channels) if channels > 1 else (height, width)


def describe(item):
    height, width = item["shape"]
    src = (height, width, item["channels"]) if item["channels"] > 1 else (height, width)
    if item["op"] == "blob_from_images_with_params":
        src = (item["params"]["batch"], *src)
    shapes = {"src": src, "dst": output_shape(item)}
    if item["op"] in ("add", "subtract", "multiply", "bitwise_and"):
        shapes["src2"] = src
    if item["op"] == "find_contours":
        capacity = height * width * 4
        shapes.update(offsets=(capacity + 1,), hierarchy=(capacity, 4), counts=(4,))
    return (
        item["dtype"],
        shapes,
        {
            "profile": item["profile"],
            "channels": item["channels"],
            "contiguous": True,
            "input_pattern": item["input_pattern"],
            **item["params"],
        },
    )


def case_id(item):
    return item["case_id"]


def make_inputs(item, device):
    """Prepare tensors outside timing; the OpenCV collector uses the same pattern."""
    import torch

    item = PreparedCase(item)
    height, width = item["shape"]
    channels = item["channels"]
    params = item["params"]
    from ._inputs import POINTWISE_OPS

    if item["op"] in POINTWISE_OPS:
        if channels != 1:
            raise ValueError("The Python pointwise profiles require one channel")
        src = torch.empty(
            (height, width), dtype=getattr(torch, item["dtype"]), device=device
        )
        dst = torch.empty_like(src)
        if item["op"] == "flip":
            return src, dst, params["flip_code"]
        if item["op"] == "bitwise_not":
            return src, dst
        return src, torch.empty_like(src), dst
    yy = torch.arange(height, dtype=torch.int32)[:, None, None]
    xx = torch.arange(width, dtype=torch.int32)[None, :, None]
    cc = torch.arange(channels, dtype=torch.int32)[None, None, :]
    image = ((yy * 7 + xx * 13 + cc * 53) % 256).to(torch.uint8)
    if item["input_pattern"] == "thresholded_ramp":
        image = (image > 127).to(torch.uint8) * 255
    elif item["input_pattern"] != "ramp":
        image.zero_()
        for gy in range(8):
            for gx in range(8):
                y0, y1 = (
                    gy * height // 8 + height // 64,
                    (gy + 1) * height // 8 - height // 64,
                )
                x0, x1 = (
                    gx * width // 8 + width // 64,
                    (gx + 1) * width // 8 - width // 64,
                )
                image[y0:y1, x0:x1] = 255
                if item["input_pattern"] == "nested_rectangles":
                    dy, dx = max(2, (y1 - y0) // 4), max(2, (x1 - x0) // 4)
                    image[y0 + dy : y1 - dy, x0 + dx : x1 - dx] = 0
    dtype = getattr(torch, item["dtype"])
    if dtype.is_floating_point:
        image = image.float().div_(255)
    image = image.to(dtype)
    if channels == 1:
        image = image[..., 0]
    if item["op"] == "blob_from_images_with_params":
        image = image.unsqueeze(0).repeat(params["batch"], 1, 1, 1)
    src = image.to(device)
    if item["op"] == "find_contours":
        from kernels.common.find_contours import ContourResult

        return src, ContourResult((height, width), device), item
    out_dtype = torch.uint8 if item["op"] == "in_range" else src.dtype
    if item["op"] == "blob_from_images_with_params":
        out_dtype = torch.float32
    dst = torch.empty(output_shape(item), dtype=out_dtype, device=device)
    if item["op"] == "gaussian_blur":
        intermediate = torch.float16 if src.dtype == torch.uint8 else torch.float32
        return src, dst, item, torch.empty(src.shape, dtype=intermediate, device=device)
    if item["op"] == "remap":
        yy, xx = torch.meshgrid(
            torch.arange(height, dtype=torch.float32),
            torch.arange(width, dtype=torch.float32),
            indexing="ij",
        )
        map_x = (xx + 4 * torch.sin(yy / 31)).contiguous().to(device)
        map_y = (yy + 3 * torch.cos(xx / 29)).contiguous().to(device)
        return src, dst, item, map_x, map_y
    return src, dst, item
