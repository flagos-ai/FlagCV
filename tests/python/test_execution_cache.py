# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check repeated launches against the same sequence of OpenCV calls."""

from functools import partial

import pytest

from tests.python.common.correctness import check
from tests.python.common.tolerance import assert_bitwise_equal
from workloads.flip import OP_NAME, make_inputs


def _replay(candidate, args):
    import torch

    src, dst, code = args
    outputs = []

    def launch(run, output, direction):
        src.add_(1)
        before = src.clone()
        output.fill_(19)
        assert run(src, output, direction) is output
        assert_bitwise_equal(src, before)
        outputs.append(output.clone())

    launch(candidate, dst, code)
    # Prepared calls bind their operands. Keep the binding across streams,
    # then re-enter the public candidate when a parameter or layout changes.
    run = candidate.prepare(*args) if hasattr(candidate, "prepare") else candidate
    launch(run, dst, code)
    if src.device.type != "cpu":
        device = torch.get_device_module(src.device)
        stream = device.Stream(device=src.device)
        stream.wait_stream(device.current_stream(src.device))
        with device.stream(stream):
            launch(run, dst, code)
        stream.synchronize()

    launch(candidate, dst, 0)
    previous = dst.clone()
    other = torch.empty_like(dst)
    launch(candidate, other, 0)
    src.set_(torch.full_like(src, 31))
    launch(candidate, other, 0)
    src.set_(torch.arange(91, dtype=src.dtype, device=src.device).view(7, 13)[:, 1:10])
    launch(candidate, other, 0)
    assert_bitwise_equal(dst, previous)
    return torch.stack(outputs)


@pytest.mark.flip
def test_execution_replay(candidate, native_reference, pytestconfig):
    check(
        OP_NAME,
        partial(make_inputs, ((7, 9), "uint8", 1, None)),
        candidate,
        native_reference,
        pytestconfig,
        source_count=1,
        assert_output=assert_bitwise_equal,
        check_call=_replay,
    )
