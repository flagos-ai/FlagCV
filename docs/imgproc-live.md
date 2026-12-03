# Prepared Imgproc benchmark

With the selected SDK and OpenCV active, configure the matching
`FLAGCV_BACKENDS` and enable `FLAGCV_BUILD_BENCHMARKS`. Set
`FLAGCV_BENCHMARK_IMGPROC_BACKEND` to `nvidia`, `amd` or `hygon`.
An exported source tree can pass its Git tree ID in
`FLAGCV_BENCHMARK_SOURCE_ID`.

Install and move the prefix before running the verifier. Bind the SDK to one
idle GPU and hold its physical-device lock. On NVIDIA, set
`CUDA_VISIBLE_DEVICES` to its UUID. On HIP, pass the physical UUID with
`--device-uuid` and use the same HIP runtime in the plugin and PyTorch.
Select the OpenCV installation shared by the C++ executable and Python.
The Python runner also needs pytest for the shared geometry reference fixtures.

```bash
prefix=/path/to/moved/prefix
data=$prefix/share/flagcv
PYTHONPATH="$data:$data/compiler:${PYTHONPATH:-}" \
  python "$data/benchmark/imgproc_live.py" --prefix "$prefix" \
  --backend nvidia --verify-only --output /tmp/imgproc-verify.json
```

The default cases cover all nine operators. Repeat `--case` for a subset or
select a batch resize case. The installed case manifest contains the stable
case IDs and input layouts. Verification checks the OpenCV CPU output and
guard regions. Outside verification, the runner reports Python Event and
C++ measurements separately and computes a ratio only for a verified
equivalent baseline. Python uses the shared benchmark profiles. The six
Core operators continue to use the existing Optest/Core benchmark entry.
