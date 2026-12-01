# Contributing to FlagCV

Thank you for your interest in FlagCV! We welcome contributions including new operators, performance optimizations, hardware support, bug fixes, and documentation improvements.

## Reporting Issues

Please use GitHub Issues to report bugs or propose new features. For bug reports, include:

- A brief description of the issue.
- Steps to reproduce.
- Hardware and software environment.
- Expected and actual behavior.

## Code Contributions

- Follow the existing code style and project structure.
- Reuse common kernels and runtime components where possible.
- Keep hardware-specific implementations in the corresponding backend.
- Add or update relevant tests and documentation.
- Pull requests require approval from **one member** before merging.

For implementation details, see the [Architecture](docs/architecture.md) and [Operator Development Guide](docs/operator-development.md).

## Coding Style

- Follow the existing C++17 and Python coding conventions.
- Use the repository's [Flake8 configuration](.flake8) for Python code.
- Include the FlagOS Contributors copyright and SPDX license header in new source files. Preserve existing copyright notices.

## Testing and Benchmarking

Run relevant correctness tests before submitting changes. For performance-related contributions, include benchmark results measured on the same device under consistent conditions.
Report formal speedups using C++ device Events on the explicit Handle path.
Include the tested case count and the number of cases with a comparable native result.

Refer to the following guides:

- [Testing](docs/testing.md)
- [Numerical Accuracy](docs/testing.md#numerical-accuracy)
- [Benchmarking](docs/benchmark.md)

## Pull Requests

Describe what changed and why, include relevant test results, and ensure applicable CI checks pass.

## License

All contributions to FlagCV are licensed under the [Apache License (Version 2.0)](LICENSE).
