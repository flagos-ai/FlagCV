# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Cached execution must read new contents and invalidate changed operands."""

import pytest

from reference.opencv import ImageReference
from tests.python.common.image_correctness import compare_output
from workloads._image_inputs import case_tensors, make_case_inputs
from workloads.image_cases import cases

OPERATORS = (
    "resize", "cvt_color", "copy_make_border", "warp_affine",
    "warp_perspective", "remap", "threshold", "in_range", "gaussian_blur",
    "blob_from_images_with_params",
)


@pytest.mark.parametrize("case", [
    pytest.param(cases(op)[0], id=op, marks=getattr(pytest.mark, op))
    for op in OPERATORS
])
@pytest.mark.parametrize("prepared", [True, False])
def test_execution_replay(case, prepared, candidate, pytestconfig):
    import torch

    if candidate.source != "builtin":
        pytest.skip("Production execution-cache regression")
    args = list(make_case_inputs(case, pytestconfig.getoption("device")))
    if not prepared:
        args[2] = dict(args[2])
    src, dst, second, maps = case_tensors(case, args)

    def check():
        with ImageReference(case, src, maps, second=second) as ref:
            ref.run()
            assert candidate(*args) is args[1]
            compare_output(ref, args[1])

    for _ in range(3):
        check()
    src.zero_()
    check()
    args[1] = torch.empty_like(dst)
    for _ in range(3):
        check()
    stream = torch.cuda.Stream(device=src.device)
    stream.wait_stream(torch.cuda.current_stream(src.device))
    with torch.cuda.stream(stream):
        check()
    stream.synchronize()


@pytest.mark.threshold
def test_execution_parameter_and_storage_changes(candidate, pytestconfig):
    import torch

    if candidate.source != "builtin":
        pytest.skip("Production execution-cache regression")
    args = list(make_case_inputs(cases("threshold")[0], pytestconfig.getoption("device")))
    src, dst, case = args
    for _ in range(3):
        candidate(*args)
    case["params"]["thresh"] = 12
    src.data = torch.full_like(src, 32)
    with ImageReference(case, src) as ref:
        ref.run()
        for _ in range(3):
            candidate(*args)
            compare_output(ref, dst)
    # Changing storage without changing any scalar must not bind the old data.
    src.data = torch.zeros_like(src)
    with ImageReference(case, src) as ref:
        ref.run()
        for _ in range(3):
            candidate(*args)
            compare_output(ref, dst)


@pytest.mark.threshold
def test_cached_layout_guard(candidate, pytestconfig):
    if candidate.source != "builtin":
        pytest.skip("Production execution-cache regression")
    args = make_case_inputs(cases("threshold")[0], pytestconfig.getoption("device"))
    candidate(*args)
    src, dst, case = args
    cached = next(iter(case._launches.values()))
    assert cached.matches((src, dst))
    dst.transpose_(0, 1)
    assert not cached.matches((src, dst))
    dst.transpose_(0, 1)
    assert cached.matches((src, dst))


@pytest.mark.threshold
def test_cached_launcher_preserves_hooks(candidate, pytestconfig, monkeypatch):
    import triton
    from kernels.common._kernel_launch_cache import _has_hooks, _native_launcher

    if candidate.source != "builtin":
        pytest.skip("Production execution-cache regression")
    args = make_case_inputs(cases("threshold")[0], pytestconfig.getoption("device"))
    candidate(*args)
    observed = []
    monkeypatch.setattr(triton.knobs.runtime, "launch_enter_hook", lambda *_: observed.append("enter"))
    monkeypatch.setattr(triton.knobs.runtime, "launch_exit_hook", lambda *_: observed.append("exit"))
    with ImageReference(args[2], args[0]) as ref:
        ref.run()
        candidate(*args)
        compare_output(ref, args[1])
    assert observed == ["enter", "exit"]
    chain = triton.knobs.HookChain()
    assert not _has_hooks(chain)
    chain.add(lambda *_: observed.append("chain"))
    assert _has_hooks(chain)
    monkeypatch.setattr(triton.knobs.runtime, "launch_enter_hook", chain)
    candidate(*args)
    assert observed[-2:] == ["chain", "exit"]
    # An unknown compiler release must retain the standard runner without
    # attempting to interpret its C-launcher metadata.
    from types import SimpleNamespace
    monkeypatch.setattr(triton, "__version__", "999.0")
    assert _native_launcher(SimpleNamespace(run=object())) is None
