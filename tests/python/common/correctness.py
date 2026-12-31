# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the result and effects of an injected FlagCV candidate."""

from contextlib import nullcontext
from functools import partial

from reference import get_reference
from tests.python.common.tolerance import assert_bitwise_equal, assert_output_close


def benchmark_comparison(op_name, shape):
    """Use the same output check for an Optest recipe and a timed candidate."""
    if op_name == "max":
        from tests.python.common.tolerance import assert_extrema_equal

        return assert_extrema_equal
    if op_name == "findContours":
        from reference.opencv._extended import check_contours

        return partial(check_contours, shape=shape)
    if op_name in ("bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not", "flip"):
        return assert_bitwise_equal
    return assert_output_close


def poison_output(dst, expected):
    """Initialize the destination to values outside the allowed tolerance."""
    import torch

    # An inverted high bit is always 128 levels away, even at 127 and 128.
    if dst.dtype == torch.uint8:
        dst.copy_(expected ^ 0x80)
    elif dst.dtype == torch.float32:
        dst.view(torch.int32).copy_(~expected.view(torch.int32))
    elif dst.dtype == torch.int32:
        dst.fill_(-1)
    else:
        dst.fill_(float("nan"))


def _layout(tensor):
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.data_ptr(),
        tensor.shape,
        tensor.stride(),
        tensor.dtype,
        tensor.device,
    )


def _snapshot(tensor):
    import torch

    if tensor is None:
        return None
    if tensor.dtype == torch.uint16:
        return tensor.view(torch.int16).clone().view(torch.uint16)
    return tensor.clone()


def check_bitwise_call(fn, args):
    """Check a binary bitwise operation's preallocated output and optional mask."""
    import torch

    snapshots = tuple(_snapshot(x) for x in args)
    layouts = tuple(_layout(x) if x is not None else None for x in args)
    dst = args[2]
    out = fn(*args)
    assert out is dst, "Candidate must return the supplied dst"
    assert _layout(out) == layouts[2]
    for i, original in enumerate(snapshots):
        if original is not None:
            assert _layout(args[i]) == layouts[i], "Input was rebound or resized"
            if i != 2:
                assert_bitwise_equal(args[i], original)
    if len(args) > 3 and args[3] is not None:
        unused = args[3] == 0
        storage_dtype = torch.int16 if dst.dtype == torch.uint16 else dst.dtype
        assert_bitwise_equal(
            dst.view(storage_dtype)[unused], snapshots[2].view(storage_dtype)[unused]
        )
    return dst


def check(
    op_name,
    make_inputs,
    candidate,
    native_reference,
    config,
    *,
    source_count,
    assert_output,
    check_call=None,
):
    """Compare a candidate that takes source tensors, a destination and options."""
    import torch

    device = config.getoption("device")
    build = partial(make_inputs, device)
    state = config._evaluation
    if candidate.source == "dummy":
        state.run_probe(candidate, build, state.active)
        return

    args = build()
    dst = args[source_count]
    reference = get_reference(op_name, device)
    scope = (
        torch.get_device_module(dst.device).device(dst.device)
        if dst.device.type != "cpu"
        else nullcontext()
    )
    if check_call is not None:
        expected = check_call(reference, build())
        with scope:
            actual = check_call(candidate, args)
            if native_reference is not None:
                assert_output(actual, check_call(native_reference, build()))
        assert_output(actual, expected)
        return

    sources = args[:source_count]
    extra = args[source_count + 1 :]
    snapshots = tuple(source.clone() for source in sources)
    reference_inputs = tuple(source.clone() for source in snapshots)
    expected = torch.empty_like(dst)
    assert reference(*reference_inputs, expected, *extra) is expected
    for source, snapshot in zip(reference_inputs, snapshots):
        assert_bitwise_equal(source, snapshot)

    if native_reference is not None:
        native_inputs = tuple(source.clone() for source in snapshots)
        native_dst = torch.empty_like(dst)
        native_reference(*native_inputs, native_dst, *extra)
        assert_output(native_dst, expected)
        for source, snapshot in zip(native_inputs, snapshots):
            assert_bitwise_equal(source, snapshot)

    poison_output(dst, expected)
    with scope:
        assert candidate(*args) is dst
    assert_output(dst, expected)
    for source, snapshot in zip(sources, snapshots):
        assert_bitwise_equal(source, snapshot)
