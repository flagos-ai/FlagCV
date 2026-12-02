# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare packed contour vertices and hierarchy modulo contour numbering."""

import json


def check_hierarchy(hierarchy):
    """Require a complete sibling chain for every parent, including the roots."""
    import numpy as np

    count = len(hierarchy)
    assert np.all((hierarchy >= -1) & (hierarchy < count))
    groups = {}
    for i, (nxt, prev, child, parent) in enumerate(hierarchy):
        groups.setdefault(int(parent), set()).add(i)
        if nxt >= 0:
            assert hierarchy[nxt, 1] == i and hierarchy[nxt, 3] == parent
        if prev >= 0:
            assert hierarchy[prev, 0] == i and hierarchy[prev, 3] == parent
    for parent in range(-1, count):
        siblings = groups.get(parent, set())
        child = int(hierarchy[parent, 2]) if parent >= 0 else -1
        if not siblings:
            assert child == -1, "Empty parent has a child link"
            continue
        heads = [i for i in siblings if hierarchy[i, 1] == -1]
        assert len(heads) == 1, "Sibling chain must have exactly one head"
        if parent >= 0:
            assert child == heads[0], "Child link must identify the chain head"
        seen = set()
        current = heads[0]
        while current >= 0:
            assert current in siblings and current not in seen, "Invalid sibling chain"
            seen.add(current)
            current = int(hierarchy[current, 0])
        assert seen == siblings, "Disconnected sibling chain"


def compare_contours(reference, dst):
    cv, context = reference, reference.context
    import numpy as np

    counts = dst.counts.cpu().tolist()
    ncontours, npoints = counts[:2]
    expected_summary = json.loads(cv.lib.flagcv_reference_summary(context))
    assert ncontours == expected_summary["contours"], (counts, expected_summary)
    assert npoints == expected_summary["points"], (counts, expected_summary)
    actual_points = dst.points[:npoints].cpu().numpy()
    actual_offsets = dst.offsets[: ncontours + 1].cpu().numpy()
    actual_hierarchy = dst.hierarchy[:ncontours].cpu().numpy()
    expected_points = np.empty((npoints, 2), dtype=np.int32)
    expected_offsets = np.empty(ncontours + 1, dtype=np.int32)
    expected_hierarchy = np.empty((ncontours, 4), dtype=np.int32)
    if cv.lib.flagcv_reference_copy_contours(
        context,
        expected_points.ctypes.data,
        expected_offsets.ctypes.data,
        expected_hierarchy.ctypes.data,
        npoints,
        ncontours,
    ):
        raise RuntimeError(cv.error())
    assert actual_offsets[0] == 0 and actual_offsets[-1] == npoints
    assert np.all(actual_offsets[1:] > actual_offsets[:-1])
    check_hierarchy(actual_hierarchy)

    def keys(points, offsets):
        result = []
        for a, b in zip(offsets[:-1], offsets[1:]):
            curve = points[a:b]
            first = curve[np.lexsort((curve[:, 1], curve[:, 0]))[0]]
            candidates = np.flatnonzero(np.all(curve == first, axis=1))
            # Rotation is immaterial; preserve orientation and every vertex.
            result.append(
                min(
                    np.concatenate((curve[k:], curve[:k])).tobytes() for k in candidates
                )
            )
        return result

    actual_keys, expected_keys = keys(actual_points, actual_offsets), keys(
        expected_points, expected_offsets
    )
    assert len(set(actual_keys)) == ncontours
    assert set(actual_keys) == set(expected_keys), "Contour point sequences differ"
    expected_indexes = {key: i for i, key in enumerate(expected_keys)}
    for i, key in enumerate(actual_keys):
        actual_parent = actual_hierarchy[i, 3]
        expected_parent = expected_hierarchy[expected_indexes[key], 3]
        assert (actual_parent < 0) == (expected_parent < 0)
        if actual_parent >= 0:
            assert (
                actual_keys[actual_parent] == expected_keys[expected_parent]
            ), "Contour parent differs"
    return {
        "check_backend": "cpu",
        "output_summary": expected_summary,
        "ordered_points_match": True,
        "hierarchy_match": True,
    }
