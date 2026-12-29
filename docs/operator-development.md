# Operator Development Guide

Add the public C++ entry point, lowering, kernel registry entry and compile
plan in that order. Python evaluation uses the same kernel, registry and plan.
See [Architecture](architecture.md#compile-and-launch-path) for dispatch and caching.

- Reuse the existing runtime, registry, provider, workload, and benchmark
  entry points. Keep implementation-specific profiling in diagnostics.
- Add production variants for documented semantics or measured performance
  gains. Prefer layout, alignment, and resource conditions to exact shapes.
- Use Core cases for representative coverage and targeted regression tests
  for distinct behavior. Keep exhaustive matrices in Comprehensive validation.
- Match documented reference semantics and exact integer results where
  required. Use an independent mathematical oracle to investigate
  reference-library rounding differences before adding a special path.

## 1. Declare the C++ API

Declare the entry point in the relevant public header under `include/flagcv/`
and implement it in the operator family's source file. The explicit overload
takes `Handle&` first and an optional `Stream` last. It passes the `LoweredOp`
and stream to the runtime. The convenience overload uses
`detail::currentHandle()` to call the explicit overload. See
[bitwise.cpp](../src/core/bitwise.cpp) and the [C++ API](cpp-operators.md#explicit-and-convenience-calls).

Document depth, channels, saturation or rounding, mask, pitch, ROI and
aliasing. The caller allocates `dst` and keeps device buffers and streams
alive until execution completes. See [Operands and Streams](cpp-operators.md#operands-and-streams)
and [Numerical Accuracy](testing.md#numerical-accuracy).

## 2. Build a LoweredOp

Declare the lowering function in `src/lowering/lowering.hpp` and implement it
in the relevant operator family. Use helpers such as `to_spec()` and
`require_same_layout()` to validate extents, depth, channels, alignment,
independent row pitches and index ranges. Check in-place aliasing and ROI
overlap to avoid read/write races. Public pitch is in bytes and
`ImageSpec::row_stride` is in elements. An optional mask is a same-size,
single-channel 8U image. Zero values preserve the initialized destination.
See [pointwise.cpp](../src/lowering/pointwise.cpp) and [flip.cpp](../src/lowering/flip.cpp).

```cpp
LoweredOp op;
op.kernel = "my_op";
op.add_image(s1);  // to_spec(src1, "src1")
op.add_image(s2);  // to_spec(src2, "src2")
op.add_image(d);   // to_spec(dst, "dst")
op.add_hinted_param("width", s1.width);
op.add_param("height", s1.height);
op.add_hinted_param("src1_row_stride", s1.row_stride);
op.add_hinted_param("src2_row_stride", s2.row_stride);
op.add_hinted_param("dst_row_stride", d.row_stride);
op.add_constexpr("CHANNELS", s1.channels);
```

| Method | Kernel parameter | Cache specialization |
| --- | --- | --- |
| `add_param` | Runtime i32 or i64 | Integer type. |
| `add_hinted_param` | Runtime integer with a divisibility hint | Integer type and divisibility by 16. |
| `add_fp32_param` | Runtime float32 | Float32 ABI. The value stays out of the key. |
| `add_constexpr` | Compile-time constant | Constant value. |

Use constexprs for small sets such as channel counts or modes. Pass extents
and strides at runtime, with divisibility hints where they affect
vectorization. Image contents are outside the cache key.

## 3. Implement the kernel and register its plan

Place the `@triton.jit` entry point in `kernels/common/<family>.py`. In order,
its arguments are the `<ImageSpec.name>_ptr` pointers from `op.images`, the
named parameters from `op.params`, and the tuning constexprs from the plan.

```python
@triton.jit
def my_op_kernel(
    src1_ptr, src2_ptr, dst_ptr,
    width, height,
    src1_row_stride, src2_row_stride, dst_row_stride,
    CHANNELS: tl.constexpr,
    BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
):
    # Row strides are in elements. Use wide enough arithmetic for row offsets.
    ...
```

The compiler checks parameter names and order. Handle tile boundaries,
independent row strides and interleaved channels. Preserve padding and combine
the optional mask with the store predicate. For an example, see
[pointwise.py](../kernels/common/pointwise.py).

Add an entry to the `kernels` array of the [kernel registry](../kernels/registry.json).

```json
{
  "name": "my_op",
  "source": "common/my_op.py",
  "function": "my_op_kernel",
  "plan": "my_op"
}
```

Match `name` to `op.kernel`. The source path is relative to the registry.
List imported shared sources under `dependencies` so the compiler identity
and installation include them. Reuse an existing plan when the signature
matches. Register new plans in [providers.py](../compiler/flagcv_codegen/providers.py).

```python
def plan_my_op(request, facts):
    # Choose block dimensions and warps within the provider limits.
    block_x = _power_of_two_at_most(max(facts["tile"] // 4, 64))
    tuning = {"BLOCK_X": block_x, "BLOCK_Y": 1}
    grid = [
        {"product": ["width", "CHANNELS"], "block": block_x},
        {"product": ["height"], "block": 1},
        1,
    ]
    return tuning, min(4, facts["max_warps"]), grid


PLANS["my_op"] = plan_my_op
```

Use the trailing constexpr names as tuning keys. Grid expressions refer to
lowering parameters and the runtime substitutes the actual dimensions.
Platform registries take precedence and report a compile failure directly.
See [Kernel Resolution](architecture.md#kernel-resolution) and
[Compile and Launch](architecture.md#compile-and-launch-path).

## 4. Build and verify

Add new C++ source files to `add_library(flagcv ...)` in
[src/CMakeLists.txt](../src/CMakeLists.txt). Public headers and common kernels
use the existing installation rules. Validate the public C++ path and the
Python implementation against the reference. See the [Testing Guide](testing.md),
[Benchmarking](benchmark.md) and [Contributing](../CONTRIBUTING.md).

### Prepared operators

Put reusable host coefficients and table metadata in a plan. Document the
device allocation, upload ordering and lifetime for immutable
`DeviceWorkspace` data and writable scratch in the public API. Exercise a
representative `setDevice()` call alongside the explicit overload.

Add Prepared Imgproc cases to [workloads/imgproc.json](../workloads/imgproc.json).
CMake generates the C++ fixtures from this manifest and installs the same
data for Python. Run the [installed benchmark](benchmark.md#prepared-imgproc)
to verify the runtime and both adapters against OpenCV CPU.

### Python evaluation

1. Add a CPU reference in `reference/opencv/<op>.py` and a correctness test in
   `tests/python/test_<op>.py`. Add argument encoding and prepared launches to the
   [kernel candidate adapter](../tests/python/common/candidate.py).
2. Register the [Core workload](../workloads/core.py). See the
   [input builder](../workloads/add.py) and [benchmark](../benchmark/python/test_add_benchmark.py).
   Python benchmarks and Optest recipes share input definitions. C++ cases
   come from the same Core definition.
3. For an equivalent native comparator that uses the same stream and a
   preallocated output, follow the [baseline recipe](../baseline/add.py) and
   its [correctness preflight](../baseline/__recipe.py). Keep
   [Optest registration](../conf/operators.yaml), [pytest marker discovery](../conftest.py)
   and recipe names aligned. See [baseline collection](benchmark.md#nvidia-baseline-collection-with-optest).

Use the public operator name for the pytest marker. The root conftest registers
markers from the OpenCV reference modules and the installed Imgproc manifest.
Each benchmark entry point selects its workload. The marker selects the CPU
reference and candidate for the operator.
`--builtin` uses the production configuration. Use `--override OP:FILE[:FUNCTION]`
for an alternative implementation or `--reference FILE:FUNCTION` to check an
independent reference. Reports include stable case IDs.

```bash
python -m pytest benchmark/python -m add --list-cases --output /tmp/add-cases.json
python -m pytest tests/python/test_add.py --device cpu --ref-as-candidate
python -m pytest tests/python/test_add.py --override add:/path/to/candidate.py --device cuda:0
python -m pytest benchmark/python -m add --profile-only --builtin --case-id "$CASE_ID" \
  --profile-warmup 10 --profile-iterations 1
```

Use `--dummy-candidate add --dummy-report PATH` to check invocation coverage.
Profiling enters the `pytest_flaggems_profile_scope(backend, case_id)` plugin
hook after warmup.

## 5. Maintain the operator index

Add one row to the appropriate category in the [operator index](operators.md)
for each new public operator family. Keep the row to supported input depths
and capabilities. Put signatures, parameter constraints and lifetime rules in
the public headers and [C++ API guide](cpp-operators.md).

| Information | Source |
| --- | --- |
| Public capability summary | [Operator index](operators.md) |
| API signatures, parameters and lifetime | [Public headers](../include/flagcv/) and [C++ API guide](cpp-operators.md) |
| Internal kernels and variants | [Kernel registry](../kernels/registry.json) |
| Correctness and performance workloads | [Core workloads](../workloads/) and the current [Prepared Imgproc manifest](../workloads/imgproc.json) |
| Numerical accuracy | [Tolerance policy](../reference/tolerance.json) and [Testing Guide](testing.md#numerical-accuracy) |
| Per-device coverage and performance results | CI artifacts, Optest results and pull request reports |

[conf/operators.yaml](../conf/operators.yaml) registers the public operators
wired into Optest. Entries with `suite: installed_imgproc` require the
[relocated package](benchmark.md#optest-evaluation-of-installed-imgproc).
Optest selects from `ops` by stage. NVIDIA baseline collection also requires
a usable recipe.

As the index grows to roughly 30–50 operators, use `conf/operators.yaml` as the
source for public names, categories, depths, capabilities and maturity, after
Optest can separately select operators wired into evaluation. Generate the
Markdown index from those operator entries with a small script and add its
`--check` mode to CI. A public operator may dispatch several internal kernels.
At roughly 100 operators, consider splitting the generated index by family
if a single page becomes hard to navigate.
