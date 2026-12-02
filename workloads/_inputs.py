# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor input generation shared by pointwise and flip workloads."""


def generate_tensor_input(shape, dtype, device, generator):
    """Sample an input on the CPU before moving it to the requested device."""
    import torch

    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=dtype, generator=generator).to(device)
    return torch.randn(shape, dtype=dtype, generator=generator).to(device)
