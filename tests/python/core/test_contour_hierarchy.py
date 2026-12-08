# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate complete contour sibling chains at every nesting level."""

import numpy as np
import pytest

from tests.python.common.contours import check_hierarchy


@pytest.mark.parametrize(
    "data",
    [
        [],
        [[-1, -1, -1, -1]],
        [[1, -1, 2, -1], [-1, 0, -1, -1], [3, -1, -1, 0], [-1, 2, -1, 0]],
    ],
)
def test_complete_chains(data):
    check_hierarchy(np.array(data, dtype=np.int32).reshape(-1, 4))


@pytest.mark.parametrize(
    "data",
    [
        [[-1, -1, -1, -1], [-1, -1, -1, -1]],  # Disconnected roots.
        [[1, 1, -1, -1], [0, 0, -1, -1]],  # Cyclic roots.
        [[-1, -1, 2, -1], [2, -1, -1, 0], [-1, 1, -1, 0]],  # Wrong child head.
        [[-1, -1, 1, -1], [-1, -1, -1, 0], [-1, -1, -1, 0]],  # Split children.
        [[2, -1, -1, -1]],  # Invalid index.
    ],
)
def test_broken_chains_are_rejected(data):
    with pytest.raises(AssertionError):
        check_hierarchy(np.array(data, dtype=np.int32))
