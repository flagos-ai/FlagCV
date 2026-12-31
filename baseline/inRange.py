# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified NVIDIA inRange reference recipe."""

from types import SimpleNamespace

if __package__:
    from .__recipe import recipe
else:
    from __recipe import recipe

from workloads.extended import make_inputs

_recipe = recipe(SimpleNamespace(OP_NAME="inRange", make_inputs=make_inputs))
OP_NAME, DTYPES, IS_INPLACE = _recipe.OP_NAME, _recipe.DTYPES, _recipe.IS_INPLACE
NATIVE_API = "OpenCV CUDA inRange"
native, grid, build_inputs = _recipe.native, _recipe.grid, _recipe.build_inputs
key_shape, config = _recipe.key_shape, _recipe.config
resource_descriptor = _recipe.resource_descriptor
