# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Measure installed perspective transforms and remap operations."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import live_support as live
import numpy as np
import torch
import triton.testing

from benchmark.protocol import PROFILES
from tests.python.common import projective as geometry
from workloads.projective import GENERAL, VALUES, geometry_inputs, map_inputs

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", choices=PROFILES, default="default")
parser.add_argument("--matrix", type=Path, required=True)
options = parser.parse_args()
profile = PROFILES[options.profile]


@lru_cache(maxsize=None)
def provider_config(interpolation, border, channels, layout, dtype):
    args = {
        "INTER": 1 if interpolation == 3 else interpolation,
        "BORDER": border,
        "CN": channels,
    }
    if layout >= 0:
        args["LAYOUT"] = layout
    request = live.request(
        "warp_perspective" if layout < 0 else "remap",
        [
            dict(name=name, value=value, type="constexpr")
            for name, value in args.items()
        ],
        [
            {
                "name": "src",
                "channels": channels,
                "depth": {torch.uint8: "8U", torch.uint16: "16U", torch.float32: "32F"}[
                    dtype
                ],
            }
        ],
    )
    tuning, warps, _ = live.plan(request)
    return (
        tuning["BLOCK"],
        warps,
        tuning["COL_GRID_LIMIT"],
        tuning["PACK_C4"],
        tuning.get("FAST_INTERIOR", False),
    )


kernels = geometry.kernel_module()
kernel_path = Path(kernels.__file__).resolve()
kernel_sha = live.file_digest(kernel_path)
stream = torch.cuda.Stream()
native_stream = (
    None
    if live.HIP or live.VERIFY_ONLY or live.NO_BASELINE
    else cv2.cuda.wrapStream(stream.cuda_stream)
)
cv2.setNumThreads(1)


def wrap(array):
    h, w = array.shape[:2]
    channels = array.shape[2] if array.ndim == 3 else 1
    kind = {
        torch.uint8: cv2.CV_8U,
        torch.uint16: cv2.CV_16U,
        torch.int16: cv2.CV_16S,
        torch.float32: cv2.CV_32F,
    }
    return cv2.cuda.createGpuMatFromCudaMemory(
        h,
        w,
        cv2.CV_MAKETYPE(kind[array.dtype], channels),
        array.data_ptr(),
        array.stride(0) * array.element_size(),
    )


def make_image(host, y, x, row_alignment=1):
    rows, cols, channels = host.shape
    pitch = triton.cdiv(cols + 2 * x + 3, row_alignment) * row_alignment
    view = torch.full(
        (rows + 2 * y + 1, pitch, channels),
        91,
        dtype=torch.from_numpy(host).dtype,
        device="cuda",
    )
    image = view[y : y + rows, x : x + cols]
    image.copy_(torch.from_numpy(host))
    return image, view


def validate(actual, expected, inter):
    geometry.output_check(actual.cpu().numpy(), expected, bitwise=inter == 0)


def run(row):
    depth, channels, inter, border, flag, layout = row["configuration"]
    h, w = row["destination"]
    sh, sw = row["source"]
    host, initial = geometry_inputs(
        (sh, sw, channels), (h, w, channels), depth, 294
    )
    alignment = 4 if row.get("aligned_c4") else 1
    source, _ = make_image(host, 1, 3, alignment)
    target, backing = make_image(initial, 2, 5, alignment)
    if layout < 0:
        matrix = tuple(map(float, row.get("matrix", GENERAL)))
        coefficients = matrix if flag else geometry.inverse_coefficients(matrix)
        maps, launch_layout = (), 0
    else:
        matrix, coefficients = None, None
        x_coord = y_coord = None
        if "locality" in row:
            y, x = np.mgrid[:h, :w]
            if row["locality"] == "scatter":
                x_coord = (937 * x + 719 * y + 17) % sw + 0.25
                y_coord = (433 * x + 179 * y + 19) % sh + 0.5
            else:
                x_coord = x + 0.25 - (11 if row["locality"] == "outside" else 0)
                y_coord = y + 0.5
        maps, launch_layout = map_inputs(h, w, flag, layout, x_coord, y_coord)
    reference = geometry.cv_result(host, initial, inter, border, flag, matrix, maps)
    gmaps = tuple(
        make_image(m[:, :, None] if m.ndim == 2 else m, 1, 3)[0] for m in maps
    )
    vector_c4 = False
    alias_request = None
    if (
        matrix is not None
        and depth == "float32"
        and channels == 4
        and inter == 2
        and border == 1
        and (h, w) == (2160, 3840)
        and all(
            t.data_ptr() % 16 == 0
            and t.stride(0) % 16 == 0
            and ((t.shape[0] - 1) * t.stride(0) + t.shape[1] * 4) * t.element_size()
            <= 2**31 - 1
            for t in (source, target)
        )
    ):
        images = [
            dict(
                name=name,
                depth="32F",
                channels=tensor.shape[2],
                aligned16=(tensor.data_ptr() % 16 == 0),
            )
            for name, tensor in (("src", source), ("dst", target))
        ]
        req = live.request(
            "warp_perspective_c4",
            [
                dict(name=k, value=v, type="constexpr")
                for k, v in {"CN": channels, "INTER": inter, "BORDER": border}.items()
            ],
            images,
        )
        vector_c4 = live.plan(req)[0]["VECTOR_C4"]
        alias_request = dict(kernel=req["kernel"], images=req["images"])
    candidate = geometry.native_candidate(
        kernels,
        source,
        target,
        inter,
        border,
        flag,
        coefficients=coefficients,
        maps=gmaps,
        layout=launch_layout,
        values=geometry.constants(host.dtype, VALUES),
        vector_c4=vector_c4,
        configure=provider_config,
    )
    compiled = candidate()
    validate(target, reference, inter)
    guard = backing.cpu().numpy()
    guard[2 : 2 + h, 5 : 5 + w] = 91
    if not np.all(guard == 91) or not np.array_equal(source.cpu().numpy(), host):
        raise RuntimeError("geometry source or destination guard changed")
    block, warps, limit, pack_c4, fast_interior = provider_config(
        inter, border, channels, -1 if layout < 0 else launch_layout, source.dtype
    )
    tiles = triton.cdiv(w, block)
    launch = dict(
        path=str(kernel_path),
        sha256=kernel_sha,
        name=compiled.metadata.name,
        hash=compiled.hash,
        code_sha256=live.artifact(compiled),
        target=live.identity()["target"],
        block=block,
        num_warps=warps,
        num_stages=compiled.metadata.num_stages,
        enable_fp_fusion=compiled.metadata.enable_fp_fusion,
        grid=[h, min(tiles, limit), triton.cdiv(tiles, limit)],
        vector_c4=vector_c4,
        pack_c4=pack_c4,
        fast_interior=fast_interior,
    )
    if alias_request:
        launch["alias_request"] = alias_request
    if live.HIP or live.VERIFY_ONLY or live.NO_BASELINE:
        return dict(id=row["id"], **live.candidate_only(launch, candidate, profile))
    mode = (cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA)[inter]
    native_border = geometry.CV_BORDERS[border]
    native_target, _ = make_image(initial, 2, 5, alignment)
    src_cv, dst_cv = wrap(source), wrap(native_target)
    if matrix is not None:
        mat = np.asarray(matrix).reshape(3, 3)

        def native():
            return cv2.cuda.warpPerspective(
                src_cv,
                mat,
                (w, h),
                dst_cv,
                mode | (cv2.WARP_INVERSE_MAP if flag else 0),
                native_border,
                VALUES,
                native_stream,
            )

    else:
        first = wrap(gmaps[0])
        second = wrap(gmaps[1]) if len(gmaps) == 2 else cv2.cuda.GpuMat()

        def native():
            return cv2.cuda.remap(
                src_cv,
                first,
                second,
                mode | (cv2.WARP_RELATIVE_MAP if flag else 0),
                dst_cv,
                native_border,
                VALUES,
                native_stream,
            )

    classification, error = "COMPARABLE", None
    supported = True
    try:
        result = native()
        stream.synchronize()
        if result.cudaPtr() != native_target.data_ptr():
            classification, supported = "NATIVE_LAYOUT_CHANGED", False
        else:
            try:
                validate(native_target, reference, inter)
            except AssertionError:
                classification = "SEMANTICS_DIFFER"
    except cv2.error as exc:
        classification, supported, error = "NATIVE_REFUSED", False, str(exc)
    calls = [("flagcv", candidate)]
    if supported:
        calls.append(("opencv_cuda", native))
    pairs, event = live.measure(calls, profile)
    record = dict(
        id=row["id"],
        classification=classification,
        error=error,
        launch=launch,
        pairs=pairs,
        event_us=event,
        ratio=(
            event["opencv_cuda"] / event["flagcv"]
            if classification == "COMPARABLE"
            else None
        ),
    )
    if border == 5 and not supported:
        background = torch.from_numpy(initial).to("cuda")

        def reset_and_submit():
            target.copy_(background)
            candidate()

        pair, event = live.measure([("flagcv", reset_and_submit)], profile)
        record["reset_included"] = dict(
            classification="CANDIDATE_ONLY", pairs=pair, event_us=event, ratio=None
        )
    return record


matrix = json.loads(options.matrix.read_text())
print(
    json.dumps(
        dict(
            profile=profile.name,
            rows=len(matrix),
            kernel=str(kernel_path),
            kernel_sha256=kernel_sha,
            opencv=cv2.__file__,
            triton=triton.__version__,
        )
    ),
    flush=True,
)
failed = 0
with torch.cuda.stream(stream):
    for row in matrix:
        try:
            result = run(row)
        except (RuntimeError, AssertionError, cv2.error) as exc:
            failed += 1
            result = dict(
                id=row["id"],
                classification="CANDIDATE_OR_HARNESS_FAILED",
                error=str(exc),
            )
        print(json.dumps(result), flush=True)
raise SystemExit(bool(failed))
