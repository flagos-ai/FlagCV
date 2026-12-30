# Operator Development Guide

Follow `add` for a pointwise operator or [resize](../src/imgproc/resize.cpp)
for a prepared operation. Reuse the runtime, compiler and evaluation paths.
Specialize for documented semantics or measured gains. Prefer layout and
alignment conditions over exact shapes.

### Trace an existing operator

| Step | `add` |
| --- | --- |
| API | [core.hpp](../include/flagcv/core.hpp) declares both forms. [arithmetic.cpp](../src/core/arithmetic.cpp) selects the add mode. |
| Validation | [pointwise.cpp](../src/lowering/pointwise.cpp) validates images and selects the masked or unmasked entry. |
| Dispatch | The [registry](../kernels/registry.json) maps `add` to [pointwise_kernel](../kernels/common/pointwise.py) and [plan_pointwise](../compiler/flagcv_codegen/providers.py). |
| Correctness | [test_add.py](../tests/python/test_add.py) checks the candidate against the [CPU reference](../reference/opencv/add.py), including saturation and cancellation. |
| Timing | [test_add_benchmark.py](../benchmark/python/test_add_benchmark.py) uses the eight timing cases in [workloads/add.py](../workloads/add.py). |

```bash
python -m pytest tests -m add
python -m pytest benchmark -m add --level core --preflight-only
```

## 1. Declare the C++ API

Declare the entry point in the relevant public header under `include/flagcv/`
and implement it in the operator family's source file. The explicit overload
takes `Handle&` first and an optional `Stream` last. It passes the `LoweredOp`
and stream to the runtime. The convenience overload uses
`detail::currentHandle()` to call the explicit overload. See
[arithmetic.cpp](../src/core/arithmetic.cpp) and the [C++ API](cpp-operators.md#explicit-and-convenience-calls).

Document depth, channels, rounding, masks, pitch, ROI and aliasing in the
public header. Register new C++ sources in [src/CMakeLists.txt](../src/CMakeLists.txt).

## 2. Build a LoweredOp

Declare the function in [lowering.hpp](../src/lowering/lowering.hpp).
Validate extents, alignment, depth, channels, independent row pitches,
index ranges and overlap. Convert byte pitch to element strides with
`to_spec()`. See [pointwise lowering](../src/lowering/pointwise.cpp).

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

Follow `plan_pointwise` for the tuning keys, warp count and grid.
Match tuning keys to the trailing constexpr names. The runtime evaluates grid
expressions using actual dimensions. Keep hardware policy in the
[platform provider](architecture.md#kernel-resolution).

## 4. Build and verify

Use the [device build](testing.md#build-and-run) to verify the explicit and
convenience APIs. Compare C++ and Python results with the
[reference rules](testing.md#numerical-accuracy).

### Prepared operators

Put reusable host coefficients and table metadata in a plan. Document the
device allocation, upload ordering and lifetime for immutable
`DeviceWorkspace` data and writable scratch in the public API. Exercise a
representative `setDevice()` call alongside the explicit overload.

For `resize`, follow [ResizePlan](../include/flagcv/imgproc.hpp) through
[table generation](../src/imgproc/resize_tables.cpp), [lowering](../src/lowering/resize.cpp)
and [sampling](../kernels/common/resize.py). Batch and single-image paths
share the plan but have distinct case IDs.

Add Prepared Imgproc cases to [workloads/imgproc.json](../workloads/imgproc.json).
Mark curated cases with `"subset":"core"`. CMake generates the C++ fixtures from this manifest. Python reads the same
data from the checkout or the installed package. Reuse the
[Prepared Imgproc runner](benchmark.md#prepared-imgproc) to check both
implementations against OpenCV CPU.

### Python evaluation

For operators using the Core candidate interface, follow these steps.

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

Use the public name as the pytest marker. The [root conftest](../conftest.py)
discovers operators from the OpenCV modules and Imgproc manifest. Core tests
accept `--override OP:FILE[:FUNCTION]` and `--reference FILE:FUNCTION`.

```bash
python -m pytest benchmark -m add --list-cases --output /tmp/add-cases.json
python -m pytest tests/python/test_add.py --device cpu --ref-as-candidate
python -m pytest tests/python/test_add.py --override add:/path/to/candidate.py --device cuda:0
CASE_ID=$(python -c '
import json
with open("/tmp/add-cases.json") as f:
    print(json.load(f)["benchmarks"][0]["cases"][0]["case_id"])
')
python -m pytest benchmark -m add --profile-only --case-id "$CASE_ID" \
  --profile-warmup 10 --profile-iterations 1
```

Use `--dummy-candidate add --dummy-report PATH` to check invocation coverage.
Profiling enters the `pytest_flaggems_profile_scope(backend, case_id)` plugin
hook after warmup. Prepared Imgproc uses its own built-in runner and skips
`--override` and `--ref-as-candidate`. Use `--preflight-only` to validate
its benchmark cases or the direct runner's `--diagnostics` for compiler traces.
Prepared Imgproc does not support `--profile-only`.

## 5. Before submitting

- Update the [operator index](operators.md) with supported depths and capabilities.
  Keep signatures and lifetime constraints in the headers and [C++ guide](cpp-operators.md).
- Check [registry](../kernels/registry.json) dependencies and add representative
  workloads. Test applicable ROI, pitch, mask, aliasing, input preservation,
  guard bytes and numerical edge cases.
- Register Optest operators in [conf/operators.yaml](../conf/operators.yaml).
  Keep `suite: installed_imgproc` for Prepared Imgproc. NVIDIA baseline
  collection requires a matching recipe.
- Record commands, device, toolchain and results in the PR. Follow the
  [performance requirements](benchmark.md#performance-contribution-requirements)
  for new operators and performance changes.
