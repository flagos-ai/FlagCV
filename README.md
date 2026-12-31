# FlagCV

FlagCV is a [FlagOS](https://flagos.io/) computer vision library with a C++ API
and Triton kernels compiled by [FlagTree](https://github.com/flagos-ai/flagtree).
The runtime loads a backend plugin for the selected device.

[Operators and hardware](docs/operators.md) · [C++ API](docs/cpp-operators.md) ·
[Testing](docs/testing.md) · [Benchmarks](docs/benchmark.md)

## Quick start

```sh
git clone https://github.com/flagos-ai/FlagCV.git
cd FlagCV
```

Use Linux, Python 3.10+, CMake 3.23+ and a C++17 compiler.
Follow the [device setup](docs/testing.md#device-tests) for your SDK, FlagTree,
PyTorch and OpenCV. Run commands from the repository root.

### Python

All 21 operators run without installing FlagCV. The 12 Core and extended
operators run directly from source. The nine Prepared Imgproc operators
build their C++ dependencies on first use.

Check one case per operator without timing. Each command should report
`21 passed` on a supported device.

```sh
python -m pytest tests --quick
python -m pytest benchmark --quick --preflight-only
```

Use `-m` to select an operator. Benchmarks default to the full inventory
(`--level comprehensive`). Use `--level core` for [curated workloads](docs/benchmark.md#selecting-workloads).

```sh
python -m pytest tests -m resize
python -m pytest benchmark -m resize --level core
```

### C++ build and host tests

This example selects NVIDIA. See [device tests](docs/testing.md#build-and-run)
for backend-specific test options.

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFLAGCV_BACKENDS=nvidia \
  -DFLAGCV_BUILD_TESTS=ON

cmake --build build --parallel
ctest --test-dir build -L host --no-tests=error --output-on-failure
```

### Use from C++

Install to a prefix accessible to your project.

```sh
cmake --install build --prefix /opt/flagcv
```

Create the following files in a separate directory.

`CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.23)
project(flip_demo LANGUAGES CXX)

find_package(FlagCV REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(flip_demo main.cpp)
target_link_libraries(flip_demo PRIVATE FlagCV::flagcv CUDA::cudart)
```

`main.cpp`:

```cpp
#include <flagcv/flagcv.hpp>
#include <cuda_runtime.h>
#include <cstdio>

int main() {
  const int width = 4, height = 2;
  unsigned char host[] = {1, 2, 3, 4,
                          5, 6, 7, 8};

  cudaSetDevice(0);  // Select the CUDA device for the caller's allocations.
  flagcv::setDevice("nvidia", 0);  // Select FlagCV's logical device.

  void *src = nullptr, *dst = nullptr;
  cudaMalloc(&src, sizeof(host));
  cudaMalloc(&dst, sizeof(host));
  cudaMemcpy(src, host, sizeof(host), cudaMemcpyHostToDevice);

  flagcv::GpuMat in(src, width, height, flagcv::Depth::k8U, 1);
  flagcv::GpuMat out(dst, width, height, flagcv::Depth::k8U, 1);

  flagcv::flip(in, out, 1);

  cudaMemcpy(host, dst, sizeof(host), cudaMemcpyDeviceToHost);
  for (unsigned char v : host)
    std::printf("%d ", v);
  std::printf("\n");

  cudaFree(src);
  cudaFree(dst);
}
```

```sh
cmake -B build -DCMAKE_PREFIX_PATH=/opt/flagcv
cmake --build build
./build/flip_demo
```

Expected output:

```text
4 3 2 1 8 7 6 5
```

For explicit device and stream management, see [Handle and convenience calls](docs/cpp-operators.md#explicit-and-convenience-calls).

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `FLAGCV_PYTHON` | `python3` | Python interpreter for kernel compilation |
| `FLAGCV_CACHE_DIR` | `~/.cache/flagcv` | Compiled kernel cache |
| `FLAGCV_DATA_DIR` | Installed data directory or source root | Kernel and compiler resources |
| `FLAGCV_PLUGIN_DIR` | Installed or build-tree plugin directory | Backend plugins |
| `FLAGCV_COMPILER_TIMEOUT_MS` | `120000` | Compiler request timeout in milliseconds |

See the [testing guide](docs/testing.md#run-without-installing-flagcv) for pytest build and installation overrides.

## Development

- [Architecture](docs/architecture.md)
- [Operator development](docs/operator-development.md)
- [Contributing](CONTRIBUTING.md)
- [Report an issue](https://github.com/flagos-ai/FlagCV/issues)

## License

[Apache License 2.0](LICENSE)
