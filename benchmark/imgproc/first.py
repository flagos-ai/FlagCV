# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Measure installed resize, affine transform and color conversion kernels."""
import argparse
import ctypes
import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import live_support as live
import numpy as np
import torch
import triton.testing
from flagcv_codegen.triton_build import load_jit_function

from helpers.benchmark_protocol import PROFILES
from helpers.tolerance import array_matches

run = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", choices=PROFILES, default="default")
parser.add_argument("--matrix", type=Path, required=True)
args = parser.parse_args()
profile = PROFILES[args.profile]
rows = json.loads(args.matrix.read_text())

lib = ctypes.CDLL(os.environ["FLAGCV_IMGP_FIRST_BRIDGE"])
P = ctypes.c_void_p
INT = ctypes.c_int
D = ctypes.c_double
L = ctypes.c_longlong
lib.prepare.argtypes = [INT] * 11 + [D, D]
lib.prepare.restype = P
lib.host_bytes.argtypes = [P]
lib.host_bytes.restype = ctypes.c_size_t
lib.host_data.argtypes = [P]
lib.host_data.restype = P
lib.describe.argtypes = [P, P, L, P, INT, INT, INT, L, P]
lib.describe.restype = ctypes.c_char_p
lib.release.argtypes = [P]
lib.last_message.restype = ctypes.c_char_p

numpy_for = {"8U": np.uint8, "16U": np.uint16, "32F": np.float32}
torch_for = {
    "8U": torch.uint8,
    "16U": torch.uint16,
    "16S": torch.int16,
    "32S": torch.int32,
    "32F": torch.float32,
}
cv_for = {"8U": cv2.CV_8U, "16U": cv2.CV_16U, "32F": cv2.CV_32F}
operation = {"resize": 0, "warp": 1, "color": 2}
matrices = [
    (1, 0, 0, 0, 1, 0),
    (1, 0, 0.5, 0, 1, 0.5),
    (0.9, -0.43589, 40, 0.43589, 0.9, -20),
]
kernel = lru_cache(maxsize=None)(load_jit_function)


def src_shape(rows, cols, channels):
    return (rows, cols) if channels == 1 else (rows, cols, channels)


def wrap(tensor, depth):
    channels = 1 if tensor.ndim == 2 else tensor.shape[2]
    tp = cv2.CV_MAKETYPE(cv_for[depth], channels)
    return cv2.cuda.createGpuMatFromCudaMemory(
        tensor.shape[0],
        tensor.shape[1],
        tp,
        tensor.data_ptr(),
        tensor.stride(0) * tensor.element_size(),
    )


def compare(row, input, actual, ref):
    bitwise = (
        (row["op"] == "resize" and (row["mode"] == 0 or input.shape == ref.shape))
        or (row["op"] == "warp" and row["mode"] == cv2.INTER_NEAREST)
        or (row["op"] == "color" and row["code"] in (0, 1, 2, 3, 4, 5, 8, 9))
    )
    return array_matches(actual, ref, bitwise=bitwise)


cv2.setNumThreads(1)
stream = torch.cuda.Stream()
native = (
    None if live.HIP or live.VERIFY_ONLY else cv2.cuda.wrapStream(stream.cuda_stream)
)
nulls = {
    name: torch.empty(0, dtype=dtype, device="cuda")
    for name, dtype in torch_for.items()
}
table_cache = {}


def run_case(row):
    op = operation[row["op"]]
    sw, sh, dw, dh = (row[k] for k in ("sw", "sh", "dw", "dh"))
    cn, mode, code, geom, border = (
        row[k] for k in ("channels", "mode", "code", "geometry", "border")
    )
    fx, fy = row["fx"], row["fy"]
    dep = row["depth"]
    shape = src_shape(sh, sw, cn)
    path = os.environ.get("FLAGCV_IMGP_INPUT")
    if path:
        a = np.fromfile(path, dtype=numpy_for[dep]).reshape(shape)
    else:
        a = np.empty(shape, dtype=numpy_for[dep])
        hi = 256 if dep == "8U" else 65536 if dep == "16U" else 2
        cv2.setRNGSeed(421)
        cv2.randu(a, ((-2 if dep == "32F" else 0),) * 4, (hi,) * 4)
    transform = np.array(matrices[geom], np.float64).reshape(2, 3)
    if op == 0:
        reference = cv2.resize(a, (dw, dh), fx=fx, fy=fy, interpolation=mode)
    elif op == 1:
        w = dw if mode == cv2.INTER_CUBIC else (dw + 255) // 128 * 128
        gold = np.empty(src_shape(dh, w, cn), dtype=a.dtype)
        background = os.environ.get("FLAGCV_IMGP_BACKGROUND")
        gold[...] = 0 if background else (19, 23, 33, 18)[:cn] if cn > 1 else 19
        if background == "input_pixels":
            gold[:, :dw] = a
        initial = gold[:, :dw].copy()
        cv2.warpAffine(a, transform, (w, dh), gold, mode, border)
        reference = gold[:, :dw]
    else:
        reference = cv2.cvtColor(a, code)

    state = lib.prepare(
        op, sw, sh, dw, dh, cv_for[dep], cn, mode, code, geom, border, fx, fy
    )
    if not state:
        raise RuntimeError(lib.last_message().decode())
    try:
        b = torch.from_numpy(a).to("cuda")
        h, w = reference.shape[:2]
        backing = torch.full(
            (h + 2, w + 6, *reference.shape[2:]),
            91,
            dtype=torch_for[dep],
            device="cuda",
        )
        actual = live.first_output_roi(backing, reference.shape)
        if op == 1:
            actual.copy_(torch.from_numpy(initial))
        bytes_ = lib.host_bytes(state)
        addr = lib.host_data(state) if bytes_ else 0
        storage = None
        if bytes_:
            if op == 2 and addr in table_cache:
                storage = table_cache[addr]
            else:
                host = np.frombuffer(
                    ctypes.string_at(addr, bytes_), dtype=np.uint8
                ).copy()
                storage = torch.from_numpy(host).to("cuda")
                if op == 2:
                    table_cache[addr] = storage
        target_pointer = storage.data_ptr() if storage is not None else 0
        dcn = reference.shape[2] if reference.ndim == 3 else 1
        desc = lib.describe(
            state,
            b.data_ptr(),
            b.stride(0) * b.element_size(),
            actual.data_ptr(),
            reference.shape[1],
            reference.shape[0],
            dcn,
            actual.stride(0) * actual.element_size(),
            target_pointer,
        )
        if not desc:
            raise RuntimeError(lib.last_message().decode())
        req = json.loads(desc)
        tuning, num_warps, dimensions = live.plan(req)
        params = {item["name"]: item["value"] for item in req["params"]}
        dims = []
        for d in dimensions:
            if isinstance(d, int):
                dims.append(d)
                continue
            full = 1
            for name, block in zip(
                d["product"], d.get("factor_blocks", [1] * len(d["product"]))
            ):
                full *= triton.cdiv(params[name], block)
            dims.append(min(triton.cdiv(full, d["block"]), d.get("limit", 2**63)))

        pointers = [b, actual]
        for image in req["images"][2:]:
            ptr = image["address"]
            dtype = torch_for[image["depth"]]
            if not ptr:
                pointers.append(nulls[image["depth"]])
            else:
                start = ptr - target_pointer
                width = torch.empty((), dtype=dtype).element_size()
                pointers.append(storage[start : start + width].view(dtype))
        fn = kernel(req["source"], req["function"])[tuple(dims)]
        keywords = {
            image["name"] + "_ptr": pointer
            for image, pointer in zip(req["images"], pointers)
        }
        keywords.update(
            {
                x["name"]: float(x["value"]) if x["type"] == "fp32" else x["value"]
                for x in req["params"]
            }
        )
        keywords.update(
            tuning, num_warps=num_warps, num_stages=1, enable_fp_fusion=False
        )

        def candidate():
            return fn(**keywords)

        compiled = candidate()
        launch = dict(
            kernel=req["kernel"],
            function=compiled.metadata.name,
            hash=compiled.hash,
            grid=dims,
            tile=tuning,
            num_warps=compiled.metadata.num_warps,
            num_stages=compiled.metadata.num_stages,
            enable_fp_fusion=compiled.metadata.enable_fp_fusion,
            provider_sha256=live.plan_provider()[1],
            code_sha256=live.artifact(compiled),
            source=req["source"],
            target=req["target"],
            kernel_sha256=live.file_digest(req["source"]),
        )
        result = actual.cpu().numpy()
        if not compare(row, a, result, reference):
            return dict(
                status="FLAGCV_CPU_DIFF",
                max_abs=float(np.max(np.abs(result.astype(np.float64) - reference))),
            )
        guard = backing.cpu().numpy()
        guard[1 : 1 + h, 1 : 1 + w] = 91
        if not np.all(guard == 91) or not np.array_equal(b.cpu().numpy(), a):
            return dict(status="FLAGCV_GUARD_DIFF")
        if live.VERIFY_ONLY:
            return live.candidate_only(launch, candidate, profile)
        baseline_backing = torch.full_like(backing, 91)
        baseline_dst = live.matching_output_roi(actual, baseline_backing)
        initial_baseline = (
            initial
            if op == 1
            else (
                np.full(reference.shape, np.nan, dtype=reference.dtype)
                if dep == "32F"
                else np.bitwise_not(reference)
            )
        )
        baseline_dst.copy_(torch.from_numpy(initial_baseline))

        def baseline_guard_ok():
            guard = baseline_backing.cpu().numpy()
            guard[1 : 1 + h, 1 : 1 + w] = 91
            return bool(np.all(guard == 91))

        layouts = dict(
            candidate=live.output_layout(actual),
            comparator=live.output_layout(baseline_dst),
        )
        if live.HIP:
            return hip_baseline(
                row,
                a,
                b,
                baseline_dst,
                reference,
                launch,
                candidate,
                layouts,
                baseline_guard_ok,
            )
        cv_src, cv_dst = wrap(b, dep), wrap(baseline_dst, dep)

        def baseline():
            if op == 0:
                return cv2.cuda.resize(cv_src, (dw, dh), cv_dst, fx, fy, mode, native)
            if op == 1:
                return cv2.cuda.warpAffine(
                    cv_src,
                    transform,
                    (dw, dh),
                    cv_dst,
                    mode,
                    border,
                    (0.0,) * 4,
                    native,
                )
            return cv2.cuda.cvtColor(cv_src, code, cv_dst, dcn, native)

        classification, diagnostic, native_difference = "COMPARABLE", None, None
        try:
            returned = baseline()
            stream.synchronize()
            if (
                returned.cudaPtr() != baseline_dst.data_ptr()
                or returned.step != baseline_dst.stride(0) * baseline_dst.element_size()
                or returned.size() != (w, h)
                or returned.type() != cv_dst.type()
            ):
                classification, diagnostic = "NATIVE_REFUSED", "output layout changed"
            else:
                native_result = baseline_dst.cpu().numpy()
                native_difference = float(
                    np.max(np.abs(native_result.astype(np.float64) - reference))
                )
                if not baseline_guard_ok():
                    classification, diagnostic = (
                        "NATIVE_REFUSED",
                        "comparator output guard changed",
                    )
                elif not compare(row, a, native_result, reference):
                    classification = "SEMANTICS_DIFFER"
        except cv2.error as error:
            classification, diagnostic = "NATIVE_REFUSED", str(error)
        calls = [("flagcv", candidate)]
        if classification != "NATIVE_REFUSED":
            calls.append(("opencv_cuda", baseline))
        pairs, event = live.measure(calls, profile)
        flagcv_us, native_us = event["flagcv"], event.get("opencv_cuda")
        return dict(
            classification=classification,
            profile=profile.name,
            flagcv_us=flagcv_us,
            opencv_cuda_us=native_us,
            ratio=native_us / flagcv_us if classification == "COMPARABLE" else None,
            pairs=pairs,
            cuda_cpu_max_abs=native_difference,
            launch=launch,
            diagnostic=diagnostic,
            layouts=layouts,
        )
    finally:
        lib.release(state)


def hip_baseline(row, cpu, src, dst, reference, launch, candidate, layouts, guard_ok):
    baseline_path = os.environ.get("FLAGCV_IMGP_BASELINE_ADAPTER")
    if not baseline_path:
        return live.candidate_only(launch, candidate, profile)
    path = Path(baseline_path).resolve()
    comparer = dict(path=str(path), sha256=live.file_digest(path))

    def refused(reason):
        live.hip_runtime_path()
        return dict(
            live.candidate_only(launch, candidate, profile, reason),
            comparer=comparer,
            layouts=layouts,
        )

    spec = importlib.util.spec_from_file_location("selected_baseline", path)
    adapter = importlib.util.module_from_spec(spec)
    # Admit external results case by case against the CPU reference.
    try:
        spec.loader.exec_module(adapter)
        live.hip_runtime_path()
        baseline = adapter.prepare_first(
            row, src, dst, transform=np.array(matrices[row["geometry"]]).reshape(2, 3)
        )
        if baseline is None:
            return refused("adapter has no equivalent case")
        pointer = dst.data_ptr()
        baseline()
        stream.synchronize()
        live.hip_runtime_path()
        if (
            dst.data_ptr() != pointer
            or live.output_layout(dst) != layouts["comparator"]
        ):
            return refused("comparator output layout changed")
        if not guard_ok():
            return refused("comparator output guard changed")
        if not compare(row, cpu, dst.cpu().numpy(), reference):
            return refused("baseline failed CPU check")
    except (cv2.error, ValueError, RuntimeError, ImportError, OSError) as error:
        return refused(f"baseline refused: {error}")
    pairs, event = live.measure(
        [("flagcv", candidate), ("baseline", baseline)], profile
    )
    dependencies = [
        dict(path=str(p), sha256=live.file_digest(p))
        for p in (
            Path(value).resolve() for value in getattr(adapter, "DEPENDENCIES", ())
        )
    ]
    return dict(
        classification="COMPARABLE",
        launch=launch,
        candidate_verified=True,
        pairs=pairs,
        layouts=layouts,
        comparator_guard=True,
        comparator_cpu_verified=True,
        comparer=dict(
            comparer,
            name=adapter.NAME,
            dependencies=dependencies,
            provenance=getattr(adapter, "PROVENANCE", None),
            torch_version=torch.__version__,
        ),
        event_us=event,
        ratio=event["baseline"] / event["flagcv"],
    )


with torch.cuda.stream(stream):
    for row in rows:
        try:
            result = run_case(row)
        except Exception as error:
            result = dict(status="HARNESS_OR_RUNTIME_FAIL", error=str(error))
        print(json.dumps(dict(id=row["id"], **result)), flush=True)
