# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare device kernel timestamps separately from Event benchmarks."""

import math

from runtime.identity import cuda_chip
from workloads.core import canonical

KERNEL_TARGET_PROTOCOL = "single-kernel-after-256mib-eviction-copy/1"
DRAM_CALIBRATION_PROTOCOL = "uint4-copy-512mib-16384x256-median/1"


def _positive(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _target_chip(target):
    if target.get("chip"):
        return target["chip"]
    if (target.get("vendor") == "amd" and target.get("name") == "AMD Radeon PRO W7900D"
            and target.get("arch") == "gfx1100" and target.get("compute_units") == 48
            and target.get("scheduled_chip") in (None, "", "W7900D")):
        return "W7900D"
    return None


def kernel_diagnostics(data, baseline, config, target, observation, dispatch):
    """Report a DRAM transfer estimate, keeping its scope and evidence explicit."""
    result = {
        "base_kernel_duration_us": None,
        "kernel_duration_us": None,
        "base_kernel_raw_speedup": None,
        "kernel_bandwidth_factor": None,
        "equivalent_kernel_us": None,
        "normalized_kernel_speedup": None,
        "kernel_comparison_reason": None,
    }

    def unavailable(reason):
        result["kernel_comparison_reason"] = reason
        return result

    if baseline.get("status", "passed") != "passed":
        return unavailable("reference measurement unavailable")
    reference = baseline.get("resource_profile") or {}
    gpu = data.get("_environment", {}).get("hardware", {}).get("gpu", {})
    reference_chip = cuda_chip(gpu.get("name"))
    kernels = baseline.get("per_kernel") or []
    if (
        baseline.get("num_kernels") != 1
        or not isinstance(kernels, list)
        or len(kernels) != 1
        or not isinstance(kernels[0], dict)
    ):
        return unavailable("reference single-kernel duration unavailable")
    base_us = kernels[0].get("kernel_duration_us", reference.get("kernel_duration_us"))
    if (
        not reference_chip
        or reference.get("device", gpu.get("name")) != gpu.get("name")
        or reference.get("source") != "ncu"
        or reference.get("cache_control") != "all"
        or reference.get("repetitions") != 1
        or not _positive(base_us)
        or "gpu__time_duration.sum" not in reference.get("metrics", ())
    ):
        return unavailable("reference single-kernel duration unavailable")
    result["base_kernel_duration_us"] = base_us

    if not observation:
        return unavailable("target kernel trace unavailable")
    chip = _target_chip(target or {})
    if (
        not chip
        or not target.get("uuid")
        or observation.get("chip") != chip
        or any(observation.get(key) != target.get(key) for key in ("vendor", "uuid"))
        or canonical(observation.get("config")) != canonical(config)
        or not dispatch
        or canonical(observation.get("kernel_dispatch")) != canonical(dispatch)
    ):
        return unavailable(
            "target kernel trace does not match device, workload or dispatch"
        )
    measured = observation.get("kernel_trace")
    if not isinstance(measured, dict):
        return unavailable("target kernel trace unavailable")
    target_us = measured.get("duration_us")
    if (measured.get("protocol") != KERNEL_TARGET_PROTOCOL
            or not measured.get("source") or not _positive(target_us)):
        return unavailable("target kernel trace protocol or duration unavailable")
    result["kernel_duration_us"] = target_us
    result["base_kernel_raw_speedup"] = base_us / target_us

    resources = (
        baseline.get("U_mem"),
        baseline.get("U_cuda"),
        baseline.get("U_tensor"),
    )
    if (
        reference.get("exclusion")
        or not _positive(reference.get("dram_bytes"))
        or not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in resources
        )
        or resources[0] <= max(resources[1:])
    ):
        return unavailable("no measured DRAM-dominant reference workload")

    calibration = data.get("_kernel_dram_calibration") or {}
    if not isinstance(calibration, dict):
        return unavailable("matched streaming-copy calibration unavailable")
    ref_rate = calibration.get("reference")
    targets = calibration.get("targets")
    if not isinstance(ref_rate, dict) or not isinstance(targets, list):
        return unavailable("matched streaming-copy calibration unavailable")
    candidates = [
        item
        for item in targets
        if isinstance(item, dict)
        and item.get("chip") == chip
        and all(item.get(key) == target.get(key) for key in ("vendor", "uuid"))
    ]
    if (
        calibration.get("protocol") != DRAM_CALIBRATION_PROTOCOL
        or ref_rate.get("chip") != reference_chip
        or not _positive(ref_rate.get("bandwidth_gbps"))
        or not ref_rate.get("evidence")
        or len(candidates) != 1
        or not _positive(candidates[0].get("bandwidth_gbps"))
        or not candidates[0].get("evidence")
    ):
        return unavailable("matched streaming-copy calibration unavailable")
    target_rate, = candidates
    working_set = reference.get("working_set_bytes")
    caches = (
        reference.get("reference_l2_bytes"),
        target.get("l2_bytes"),
        ref_rate.get("largest_cache_bytes"),
        target_rate.get("largest_cache_bytes"),
    )
    if not _positive(working_set) or any(
        not _positive(size) or working_set <= size for size in caches
    ):
        return unavailable(
            "working set does not exceed the documented caches on both devices"
        )
    factor = target_rate["bandwidth_gbps"] / ref_rate["bandwidth_gbps"]
    if not _positive(factor):
        return unavailable("invalid kernel bandwidth factor")
    equivalent = base_us / factor
    if not _positive(equivalent) or not _positive(equivalent / target_us):
        return unavailable("invalid kernel transfer estimate")
    result.update(kernel_bandwidth_factor=factor, equivalent_kernel_us=equivalent,
                  normalized_kernel_speedup=equivalent / target_us)
    return result
