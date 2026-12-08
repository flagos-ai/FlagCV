# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check registry dispatch and vendor tiling using the installed kernel modules."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler"))
from flagcv_codegen.main import load_provider  # noqa: E402


def provider(name):
    return load_provider(name, ROOT)


class CompilerLaunchPlans(unittest.TestCase):
    def test_image_plan_uses_registry_plan_not_kernel_name(self):
        compiler = provider("nvidia")
        request = dict(
            backend="nvidia",
            target="cuda:90",
            kernel="threshold",
            plan="unknown",
            from_platform_registry=True,
            images=[{"depth": "8U"}],
            params=[],
        )
        with self.assertRaisesRegex(ValueError, "no launch plan 'unknown'"):
            compiler.kernel_config(request)
        request.update(
            kernel="platform_threshold",
            plan="threshold",
            params=[{"name": "PACKED", "type": "constexpr", "value": True}],
        )
        tuning, warps, grid = compiler.kernel_config(request)
        self.assertEqual(tuning, {"BLOCK": 256})
        self.assertEqual(warps, 4)
        self.assertEqual(grid, [{"product": ["N"], "block": 256}, 1, 1])

    def test_qualified_hip_targets_retain_facts_and_launch_plan(self):
        for backend, target, warp in (
            ("amd", "hip:gfx1100:32", 32),
            ("hygon", "hip:gfx936:64", 64),
            ("hygon", "hip:gfx938:64", 64),
        ):
            with self.subTest(target=target):
                compiler = provider(backend)
                tuning, warps, grid = compiler.kernel_config(
                    dict(
                        backend=backend,
                        target=target,
                        kernel="flip",
                        plan="flip",
                        images=[{"depth": "32F"}],
                        params=[],
                    )
                )
                self.assertEqual(
                    compiler.FACTS,
                    dict(
                        triton_backend="hip",
                        binary="hsaco",
                        extension="hsaco",
                        warp=warp,
                        tile=2048,
                        max_warps=16,
                    ),
                )
                self.assertEqual(tuning, dict(BLOCK_X=512, BLOCK_Y=4, ROW_GRID_LIMIT=0))
                self.assertEqual(warps, 4)
                self.assertEqual(
                    grid,
                    [
                        {"product": ["width", "CHANNELS"], "block": 512},
                        {"product": ["height"], "block": 4},
                        1,
                    ],
                )

    def test_vendor_tuning_isolated_in_both_directions(self):
        self.assertIsNot(provider("amd").FACTS, provider("hygon").FACTS)
        for first, second in (
            (("amd", "hip:gfx1100:32"), ("hygon", "hip:gfx936:64")),
            (("hygon", "hip:gfx938:64"), ("amd", "hip:gfx1100:32")),
        ):
            with (
                self.subTest(edited=first[0]),
                patch.dict(provider(first[0]).FACTS, tile=256, max_warps=2),
            ):

                def plan(selection):
                    backend, target = selection
                    return provider(backend).kernel_config(
                        dict(
                            backend=backend,
                            target=target,
                            kernel="flip",
                            plan="flip",
                            images=[{"depth": "8U"}],
                            params=[],
                        )
                    )

                edited, edited_warps, _ = plan(first)
                untouched, untouched_warps, _ = plan(second)
                self.assertEqual((edited["BLOCK_X"], edited_warps), (256, 2))
                self.assertEqual((untouched["BLOCK_X"], untouched_warps), (2048, 4))
