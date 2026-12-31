# FlagCV Architecture

The C++ library delegates compilation to a Python process and device access
to a backend plugin. It links neither Python nor a vendor SDK.

## Layers

```text
include/flagcv/        public C++ API
      |
src/core/, src/imgproc/  operator-family entry points
      |
src/lowering           operands + params -> LoweredOp (validation lives here)
      |
src/runtime            cache lookup, compile on miss, launch
      |-- compiler/             out-of-process Triton compiler (Python)
      `-- backends/<platform>/  dlopen'd plugin: context, module load, launch
```

## Kernel resolution

Two registries are consulted, in order:

1. `backends/<platform>/kernels/registry.json`
2. `kernels/registry.json` (common Triton kernels)

A platform registration takes precedence and reports failures directly to the
caller. The platform's `compiler.py` checks kernel constraints such as depth,
channel count, and alignment before compilation.

## Compile and launch path

```text
flagcv::flip(handle, src, dst, code)
  lower_flip()                       validate, build LoweredOp
  launch()                           cache key -> Handle's kernel cache
    miss: resolve_kernel()           platform registry, then common
          CompilerClient::request()  JSON line to the compiler process
            python3 -m flagcv_codegen.main     (started once, kept alive)
              backends/<platform>/compiler.py  choose blocks/warps/grid
              triton.compile(target from the plugin)
              -> artifact file + launch metadata
          plugin.load(artifact bytes)
    plugin.launch(grid, args, stream)  no compiling, no synchronizing
```

The first cache miss starts a compiler shared by all Handles in the process.
The plugin supplies the target, so compilation needs no device context.
[Compiler requests](../compiler/flagcv_codegen/main.py) and responses use one
JSON object per line. The compiler verifies the launch argument layout.

`FLAGCV_COMPILER_TIMEOUT_MS` bounds each exchange. On timeout the runtime
closes the connection, terminates the compiler process group and attempts
bounded reaping. A later request can restart the compiler after reaping.

## Device and kernel caches

Each Handle owns the loaded modules for one device context. Convenience
overloads reuse one Handle per thread, backend and ordinal until thread exit.
See [device selection](cpp-operators.md#explicit-and-convenience-calls).

The module key includes the kernel, depth, channel count, 16-byte alignment,
constexpr values and runtime parameter types. New extents and strides can
reuse a module when their types and divisibility hints match. The runtime
queries compiler identity once per backend per process. Restart after changing
registered kernels, providers or compiler settings.

Triton caches intermediate code. Compiled artifacts live under
`$FLAGCV_CACHE_DIR/artifacts/<backend>/<hash>/`. Their hash reflects the
target, compiler, options, signature and JIT dependencies. A new process can
reuse files but loads its own modules.

[Resource lookup](../src/runtime/paths.cpp) checks the following locations in order.

| Resource | Override | Installed location | Fallback |
| --- | --- | --- | --- |
| Kernels, compiler and providers | `FLAGCV_DATA_DIR` | Data directory relative to libflagcv | Source tree |
| Backend plugins | `FLAGCV_PLUGIN_DIR` | `flagcv/` beside libflagcv | Build tree |

See [runtime settings](../README.md#environment-variables) for defaults.

## Operands and streams

- `GpuMat` views caller-owned memory. `row_pitch` is in bytes.
  `GpuMat::row_stride()` converts it to elements for lowering and kernels.
- Masked kernels predicate stores so zero-mask pixels retain their exact bits.
- Prepared Imgproc stages run in order on the supplied stream. The caller owns
  coefficient tables and scratch. `thresholdAutoHost` waits for the stream and
  reads back the threshold via the backend extension.

See [C++ operator interfaces](cpp-operators.md) for aliasing and lifetime rules.

## Plugin boundary

The [private plugin ABI](../backends/backend.hpp) passes plain operand layouts
and parameters. Plugins bind contexts, load modules and launch kernels.
The plugin reports the Triton backend and target, such as `cuda:90:32` or
`hip:gfx936:64`. The platform provider defines tuning limits, artifact format
and validation.

Module-based drivers share [driver helpers](../backends/common/driver_backend.hpp).
AMD and Hygon share HIP driver code but resolve their SDKs independently
and use distinct providers, registries and artifact paths.

## Evaluation layout

The production library and compiler do not import the evaluation packages.
Run the Python entry points from the checkout with `python -m pytest`.

| Responsibility | Location |
| --- | --- |
| CPU oracles and shared numerical policy | [OpenCV](../reference/opencv), [tolerance.json](../reference/tolerance.json) |
| Native performance comparators | [OpenCV CUDA](../baseline/opencv), [ATen HIP](../baseline/aten) |
| Case identities, fixtures and input builders | [workloads](../workloads) |
| Device correctness and shared execution | [Python](../tests/python), [C++](../tests/cpp) |
| Host contract tests | [tests/python/host](../tests/python/host) |
| Timing, comparison and report validation | [protocol](../benchmark/protocol.py), [results](../benchmark/result.py), [report](../benchmark/report.py) |
| Benchmark entry points | [Python](../benchmark/python), [C++](../benchmark/cpp), [Prepared Imgproc](../benchmark/imgproc_live.py) |

Optest uses the recipes in `baseline/`, the node IDs and paths from
`--collect-marks`, and the stable workload IDs from `--list-cases`.
Paths embedded in legacy IDs remain part of the identifier.

[Prepared Imgproc](../tests/python/common/installed_imgproc.py) uses one runner
for [build trees and installations](testing.md#run-without-installing-flagcv).
It verifies library and device identity before executing either language path.
