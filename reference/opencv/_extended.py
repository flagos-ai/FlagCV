# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent OpenCV CPU references for the extended Core cases."""

from workloads.extended import (
    BLOB_SIZE,
    BOUNDS,
    FILL,
    MEAN,
    SCALE,
    blob_geometry,
    contour_views,
)


def in_range(src, dst, _):
    import cv2
    import torch

    lo, hi = BOUNDS[str(src.dtype).split(".")[-1]]
    dst.copy_(torch.from_numpy(cv2.inRange(src.cpu().numpy(), lo, hi)))
    return dst


def blob(src, dst, letterbox):
    import cv2
    import numpy as np
    import torch

    h, w = src.shape[0]//2, src.shape[1]
    dh, dw = BLOB_SIZE
    sh, sw = blob_geometry(h, w, letterbox)
    top, left = (dh-sh)//2, (dw-sw)//2
    frames = src.cpu().numpy()
    result = np.empty((2, dh, dw, 3), dtype=np.float32)
    result[...] = FILL
    for i in range(2):
        result[i, top:top+sh, left:left+sw] = cv2.resize(
            frames[i*h:(i+1)*h], (sw, sh), interpolation=cv2.INTER_LINEAR)
    result = result[..., ::-1].copy()
    result -= np.asarray(MEAN, dtype=np.float32)
    result *= np.asarray(SCALE, dtype=np.float32)
    dst.copy_(torch.from_numpy(result.transpose(0, 3, 1, 2)))
    return dst


def contours(src, dst, tree):
    import cv2
    import numpy as np
    import torch

    polygons, links = cv2.findContours(
        src.cpu().numpy(),
        cv2.RETR_TREE if tree else cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    staging = torch.zeros_like(dst, device="cpu")
    points, offsets, hierarchy, counts = contour_views(staging, *src.shape)
    n = len(polygons)
    if n:
        coords = np.concatenate(polygons).reshape(-1)
        points[:len(coords)].copy_(torch.from_numpy(coords))
        offsets[1 : n + 1] = torch.tensor(
            np.cumsum([len(p) for p in polygons]), dtype=torch.int32
        )
        hierarchy[:4*n].copy_(torch.from_numpy(links.reshape(-1)))
        counts[:2] = torch.tensor([n, len(coords)//2], dtype=torch.int32)
    dst.copy_(staging)
    return dst


def check_contours(actual, expected, shape):
    def decode(tensor):
        points, offsets, hierarchy, counts = contour_views(tensor.cpu(), *shape)
        n, vertices, status, reserved = counts.tolist()
        assert 0 <= n <= hierarchy.numel()//4 and 0 <= vertices <= points.numel()//2
        assert status == reserved == 0, "contour tracing reported failure"
        splits = offsets[:n+1].tolist()
        assert splits[0] == 0 and splits[-1] == vertices
        assert all(a < b for a, b in zip(splits, splits[1:]))
        vertices_xy = points[:vertices*2].reshape(-1, 2).tolist()
        links = hierarchy[:4*n].reshape(-1, 4).tolist()

        def polygon(i):
            entries = [tuple(p) for p in vertices_xy[splits[i]:splits[i+1]]]
            smallest = min(entries)
            keys = []
            for first, point in enumerate(entries):
                if point != smallest:
                    continue
                rotated = entries[first:] + entries[:first]
                keys.extend((tuple(rotated), tuple(rotated[:1] + rotated[:0:-1])))
            return min(keys)

        result = {}
        siblings = {}
        for i, (nxt, prev, child, parent) in enumerate(links):
            assert all(x == -1 or 0 <= x < n and x != i for x in links[i])
            if nxt >= 0:
                assert links[nxt][1] == i and links[nxt][3] == parent
            if prev >= 0:
                assert links[prev][0] == i
            if child >= 0:
                assert links[child][3] == i and links[child][1] == -1
            key = polygon(i)
            assert key not in result
            result[key] = polygon(parent) if parent >= 0 else None
            siblings.setdefault(parent, []).append(i)
        for parent, group in siblings.items():
            heads = [i for i in group if links[i][1] == -1]
            assert len(heads) == 1 and (parent < 0 or links[parent][2] == heads[0])
            i = heads[0]
            visited = set()
            while i >= 0:
                assert i not in visited
                visited.add(i)
                i = links[i][0]
            assert visited == set(group)
        return n, vertices, result

    assert decode(actual) == decode(
        expected
    ), "contour polygons or hierarchy differ from CPU"
