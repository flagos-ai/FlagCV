# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Serve identification and compile requests over stdin and stdout.

Each line carries one JSON object. Responses echo the request ID and set
``ok`` to indicate success. Failures include an ``error`` message.

  {"id": 1, "op": "identify", "backend": "nvidia"}
      -> {"id": 1, "ok": true, "identity": "<hex digest>"}

  {"id": 2, "op": "compile", "backend": "nvidia", "target": "cuda:90:32",
   "kernel": "flip", "source": "/abs/kernels/common/flip.py",
   "function": "flip_kernel", "plan": "flip", "from_platform_registry": false,
   "images": [{"name": "src", "depth": "8U", "channels": 3, "aligned16": true}, ...],
   "params": [{"name": "width", "type": "i32"},
              {"name": "CHANNELS", "type": "constexpr", "value": 3}, ...]}
      -> {"id": 2, "ok": true, "artifact": "/abs/.../flip_kernel.cubin",
          "function": "flip_kernel", "num_warps": 4, "shared": 0, "scratch_args": 2,
          "grid": [{"product": ["width", "CHANNELS"], "block": 512},
                   {"product": ["height"], "block": 4}, 1]}

An optional positive grid ``limit`` caps an axis. The provider can fold
remaining tiles into another dimension. Runtime scalars contribute types
and optional divisibility hints. Only constexpr values specialize by value.
"""

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path


def data_dir():
    return Path(os.environ["FLAGCV_DATA_DIR"]).resolve()


_PROVIDERS = {}


def load_provider(backend, root=None):
    if backend == "hip":
        raise ValueError("the hip backend was removed; select amd or hygon")
    root = data_dir() if root is None else Path(root).resolve()
    key = (root, backend)
    provider = _PROVIDERS.get(key)
    if provider is not None:
        return provider
    if not backend.replace("_", "").isalnum():
        raise ValueError(f"invalid backend name {backend!r}")
    path = root / "backends" / backend / "compiler.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"no compiler provider for backend {backend!r} at {path}"
        )
    spec = importlib.util.spec_from_file_location(f"flagcv_provider_{backend}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _PROVIDERS[key] = module
    return module


def handle(request):
    provider = load_provider(request["backend"])
    op = request.get("op")
    if op == "identify":
        return {"identity": provider.identify()}
    if op == "compile":
        if hasattr(provider, "compile"):
            return provider.compile(request)
        from flagcv_codegen.triton_build import compile_kernel

        return compile_kernel(request, provider)
    raise ValueError(f"unknown request op {op!r}")


def main():
    # Isolate protocol replies from provider and Triton prints on stdout.
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            response = dict(handle(request), ok=True)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        response["id"] = request_id
        replies.write(json.dumps(response) + "\n")
        replies.flush()


if __name__ == "__main__":
    main()
