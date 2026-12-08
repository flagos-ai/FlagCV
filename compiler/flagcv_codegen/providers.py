# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Launch plans for the shared kernel families."""

from .image_plans import IMAGE_PLANS
from .pointwise_plans import plan_flip, plan_pointwise

PLANS = {"pointwise": plan_pointwise, "flip": plan_flip, **IMAGE_PLANS}


def compile_with_plan(request, facts):
    """Dispatch to the algorithm family declared by the selected registry."""
    plan = PLANS.get(request.get("plan"))
    if plan is None:
        raise ValueError(
            f"{request['backend']} has no launch plan {request.get('plan')!r} "
            f"for kernel {request['kernel']!r}"
        )
    return plan(request, facts)
