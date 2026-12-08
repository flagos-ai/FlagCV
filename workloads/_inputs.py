# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor inputs and argument decoding for pointwise and flip workloads."""

POINTWISE_OPS = ("add", "subtract", "multiply", "bitwise_and", "bitwise_not", "flip")


def pointwise_case(op_name, args):
    """Describe the existing single-channel tensor signature as an image case."""
    from operator import index

    if op_name not in POINTWISE_OPS:
        raise ValueError(f"Unknown pointwise/flip operator: {op_name}")
    count = 1 if op_name in ("bitwise_not", "flip") else 2
    if len(args) != count + 1 + (op_name == "flip"):
        raise ValueError(f"Invalid operands for {op_name}")
    tensors = args[: count + 1]
    first = tensors[0]
    from workloads.image_cases import DEPTHS

    supported = (
        DEPTHS
        if op_name.startswith("bitwise") or op_name == "flip"
        else ("uint8", "uint16", "float16", "float32")
    )
    if str(first.dtype).split(".")[-1] not in supported:
        raise ValueError(f"Unsupported {op_name} input depth: {first.dtype}")
    for tensor in tensors:
        if (
            tensor.device != first.device
            or tensor.dtype != first.dtype
            or tensor.ndim != 2
            or tensor.shape != first.shape
            or not tensor.is_contiguous()
            or tensor.numel() == 0
        ):
            raise ValueError("Expected matching contiguous nonempty 2D tensors")
    if max(first.shape) > 2**31 - 1:
        raise ValueError("Image dimensions must fit int32")
    params = {}
    if op_name == "flip":
        code = index(args[-1])
        params["flip_code"] = (code > 0) - (code < 0)
    dtype = str(first.dtype).removeprefix("torch.")
    case = dict(
        op=op_name,
        case_id=f"{op_name}/{first.shape[0]}x{first.shape[1]}/{dtype}",
        dtype=dtype,
        shape=list(first.shape),
        channels=1,
        params=params,
    )
    return case, tensors[:count], tensors[-1]


def generate_tensor_input(shape, dtype, device, generator):
    """Sample an input on the CPU before moving it to the requested device."""
    import torch

    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=dtype, generator=generator).to(device)
    return torch.randn(shape, dtype=dtype, generator=generator).to(device)
