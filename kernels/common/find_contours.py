# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Binary contours as packed device points, offsets and OpenCV-style hierarchy.

Supports RETR_EXTERNAL / RETR_TREE and CHAIN_APPROX_SIMPLE. The destination
owns reusable capacity/workspace; counts[0:2] hold contour and point counts.
No image-dependent count is copied to the host."""

import triton
import triton.language as tl


@triton.jit
def _foreground(src, x, y, H: tl.constexpr, W: tl.constexpr):
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return tl.load(src + y * W + x, valid, 0) != 0


@triton.jit
def _successor(src, edge, H: tl.constexpr, W: tl.constexpr):
    pixel, side = edge // 4, edge % 4
    x, y = pixel % W, pixel // W
    dx = tl.where(side == 0, 1, tl.where(side == 2, -1, 0))
    dy = tl.where(side == 1, 1, tl.where(side == 3, -1, 0))
    forward = _foreground(src, x + dx, y + dy, H, W)
    diagonal = _foreground(src, x + dx + dy, y + dy - dx, H, W)
    # Left first at a diagonal contact: foreground is 8-connected.
    new_pixel = tl.where(
        diagonal,
        pixel + dx + dy + (dy - dx) * W,
        tl.where(forward, pixel + dx + dy * W, pixel),
    )
    new_side = tl.where(
        diagonal, (side + 3) % 4, tl.where(forward, side, (side + 1) % 4)
    )
    return new_pixel * 4 + new_side


@triton.jit
def _canonical(src, edge, H: tl.constexpr, W: tl.constexpr):
    current = edge
    result = edge // 4 * 4
    found = tl.full(edge.shape, False, tl.int1)
    for _ in tl.static_range(4):
        following = _successor(src, current, H, W)
        moves = following // 4 != current // 4
        result = tl.where((~found) & moves, current, result)
        found = found | moves
        current = following
    return result


@triton.jit
def _boundaries(
    src, flags, following, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr
):
    edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = edge < 4 * H * W
    pixel, side = edge // 4, edge % 4
    x, y = pixel % W, pixel // W
    dx = tl.where(side == 0, 1, tl.where(side == 2, -1, 0))
    dy = tl.where(side == 1, 1, tl.where(side == 3, -1, 0))
    boundary = _foreground(src, x, y, H, W) & (~_foreground(src, x + dy, y - dx, H, W))
    nxt = _successor(src, edge, H, W)
    isolated = tl.full((BLOCK,), True, tl.int1)
    for yy in tl.static_range(-1, 2):
        for xx in tl.static_range(-1, 2):
            if xx != 0 or yy != 0:
                isolated = isolated & (~_foreground(src, x + xx, y + yy, H, W))
    active = boundary & ((nxt // 4 != pixel) | (isolated & (side == 0)))
    tl.store(flags + edge, active.to(tl.int32), valid)
    canonical_next = _canonical(src, nxt, H, W)
    tl.store(following + edge, canonical_next, valid & active)


@triton.jit
def _scan_stage(values, prefix, totals, count, DIV: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.cdiv(tl.load(count), DIV)
    base = tl.program_id(0) * BLOCK
    if (n == 0) & (base == 0):
        tl.store(totals, 0)
    while base < n:
        i = base + tl.arange(0, BLOCK)
        value = tl.load(values + i, i < n, 0)
        cumulative = tl.cumsum(value)
        tl.store(prefix + i, cumulative - value, i < n)
        tl.store(totals + base // BLOCK, tl.sum(value, 0))
        base += tl.num_programs(0) * BLOCK


@triton.jit
def _prefix(p0, p1, p2, i, valid, LEVELS: tl.constexpr, SCAN: tl.constexpr):
    value = tl.load(p0 + i, valid, 0)
    if LEVELS > 1:
        value += tl.load(p1 + i // SCAN, valid, 0)
    if LEVELS > 2:
        value += tl.load(p2 + i // (SCAN * SCAN), valid, 0)
    return value


@triton.jit
def _pack(
    flags,
    rank,
    p1,
    p2,
    originals,
    M: tl.constexpr,
    LEVELS: tl.constexpr,
    SCAN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = tl.load(flags + i, i < M, 0) != 0
    index = _prefix(rank, p1, p2, i, active, LEVELS, SCAN).to(tl.int32)
    tl.store(rank + i, index, active)
    tl.store(originals + index, i, active)


@triton.jit
def _links(
    originals,
    following,
    rank,
    successor,
    predecessor,
    jump,
    labels,
    areas,
    lengths,
    count,
    BLOCK: tl.constexpr,
):
    n = tl.load(count)
    base = tl.program_id(0) * BLOCK
    while base < n:
        i = base + tl.arange(0, BLOCK)
        valid = i < n
        original = tl.load(originals + i, valid, 0)
        nxt_original = tl.load(following + original, valid, 0)
        nxt = tl.load(rank + nxt_original, valid, 0)
        tl.store(successor + i, nxt, valid)
        tl.store(predecessor + nxt, i, valid)
        tl.store(jump + i, nxt, valid)
        tl.store(labels + i, i, valid)
        tl.store(areas + i, 0, valid)
        tl.store(lengths + i, 0, valid)
        base += tl.num_programs(0) * BLOCK


@triton.jit
def _jump_min(
    jump_in,
    label_in,
    jump_out,
    label_out,
    count,
    FANOUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.load(count)
    base = tl.program_id(0) * BLOCK
    while base < n:
        i = base + tl.arange(0, BLOCK)
        valid = i < n
        j = tl.load(jump_in + i, valid, 0)
        a = tl.load(label_in + i, valid, 0)
        for _ in tl.static_range(FANOUT - 1):
            b = tl.load(label_in + j, valid, 0)
            a = tl.minimum(a, b)
            j = tl.load(jump_in + j, valid, 0)
        tl.store(jump_out + i, j, valid)
        tl.store(label_out + i, a, valid)
        base += tl.num_programs(0) * BLOCK


@triton.jit
def _vertices(
    originals,
    successor,
    predecessor,
    roots,
    keep,
    lengths,
    areas,
    count,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.load(count)
    base = tl.program_id(0) * BLOCK
    while base < n:
        i = base + tl.arange(0, BLOCK)
        valid = i < n
        pixel = tl.load(originals + i, valid, 0) // 4
        previous = tl.load(predecessor + i, valid, 0)
        following = tl.load(successor + i, valid, 0)
        prev_pixel = tl.load(originals + previous, valid, 0) // 4
        next_pixel = tl.load(originals + following, valid, 0) // 4
        x, y = pixel % W, pixel // W
        px, py = prev_pixel % W, prev_pixel // W
        nx, ny = next_pixel % W, next_pixel // W
        vertex = ((x - px) != (nx - x)) | ((y - py) != (ny - y)) | (following == i)
        root = tl.load(roots + i, valid, 0)
        tl.store(keep + i, vertex.to(tl.int32), valid)
        tl.atomic_add(lengths + root, vertex.to(tl.int32), valid, sem="relaxed")
        tl.atomic_add(areas + root, x * ny - nx * y, valid, sem="relaxed")
        base += tl.num_programs(0) * BLOCK


@triton.jit
def _parents(
    src,
    originals,
    rank,
    roots,
    lengths,
    areas,
    parents,
    count,
    H: tl.constexpr,
    W: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    n = tl.load(count)
    i = tl.program_id(0)
    while i < n:
        root = tl.load(roots + i)
        if root == i:
            pixel = tl.load(originals + i) // 4
            x, y = pixel % W, pixel // W
            columns = tl.arange(0, XBLOCK)
            left = _foreground(src, columns - 1, y, H, W)
            right = _foreground(src, columns, y, H, W)
            crossing = (left != right) & (columns <= x) & (columns < W)
            edge = tl.where(
                left, (y * W + columns - 1) * 4 + 1, (y * W + columns) * 4 + 3
            )
            edge = tl.where(crossing, edge, 0)
            canonical = _canonical(src, edge, H, W)
            index = tl.load(rank + canonical, crossing, 0)
            other_root = tl.load(roots + index, crossing, 0)
            crossing = crossing & (other_root != root)
            area = tl.load(areas + other_root, crossing, 0)
            entry = tl.where(area >= 0, right, left)
            delta = tl.where(crossing, tl.where(entry, 1, -1), 0)
            depth = tl.cumsum(delta)
            final_depth = tl.sum(delta, 0)
            candidate = crossing & entry & (depth == final_depth) & (final_depth > 0)
            best = tl.max(tl.where(candidate, columns, -1), 0)
            parent = (
                tl.sum(tl.where(candidate & (columns == best), other_root + 1, 0), 0)
                - 1
            )
            tl.store(parents + root, parent)
        i += tl.num_programs(0)


@triton.jit
def _prepare_output(
    roots,
    lengths,
    areas,
    parents,
    keep,
    predecessor,
    packed,
    jump,
    distance,
    count,
    EXTERNAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.load(count)
    base = tl.program_id(0) * BLOCK
    while base < n:
        i = base + tl.arange(0, BLOCK)
        valid = i < n
        root = tl.load(roots + i, valid, 0)
        is_root = i == root
        parent = tl.load(parents + root, valid, -1)
        area = tl.load(areas + root, valid, 0)
        selected = is_root
        if EXTERNAL:
            selected = selected & (parent == -1) & (area >= 0)
        length = tl.load(lengths + i, valid & selected, 0)
        value = length.to(tl.int64) | (selected.to(tl.int64) << 32)
        tl.store(packed + i, value, valid)
        previous = tl.load(predecessor + i, valid, 0)
        tl.store(jump + i, tl.where(is_root, i, previous), valid)
        vertex = tl.load(keep + i, valid, 0)
        tl.store(distance + i, tl.where(is_root, 0, vertex), valid)
        base += tl.num_programs(0) * BLOCK


@triton.jit
def _jump_sum(
    jump_in,
    distance_in,
    jump_out,
    distance_out,
    count,
    FANOUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.load(count)
    base = tl.program_id(0) * BLOCK
    while base < n:
        i = base + tl.arange(0, BLOCK)
        valid = i < n
        j = tl.load(jump_in + i, valid, 0)
        a = tl.load(distance_in + i, valid, 0)
        for _ in tl.static_range(FANOUT - 1):
            a += tl.load(distance_in + j, valid, 0)
            j = tl.load(jump_in + j, valid, 0)
        tl.store(jump_out + i, j, valid)
        tl.store(distance_out + i, a, valid)
        base += tl.num_programs(0) * BLOCK


@triton.jit
def _emit(
    originals,
    roots,
    lengths,
    areas,
    parents,
    keep,
    distance,
    prefix0,
    prefix1,
    prefix2,
    total,
    points,
    offsets,
    hierarchy,
    child_heads,
    counts,
    active_count,
    W: tl.constexpr,
    EXTERNAL: tl.constexpr,
    LEVELS: tl.constexpr,
    SCAN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.load(active_count)
    packed_total = tl.load(total)
    ncontours = (packed_total >> 32).to(tl.int32)
    npoints = (packed_total & 0xFFFFFFFF).to(tl.int32)
    if tl.program_id(0) == 0:
        tl.store(counts, ncontours)
        tl.store(counts + 1, npoints)
        tl.store(counts + 2, n)
        tl.store(counts + 3, 0)
        tl.store(offsets + ncontours, npoints)
        tl.store(child_heads + ncontours, -1)
    base = tl.program_id(0) * BLOCK
    while base < n:
        i = base + tl.arange(0, BLOCK)
        valid = i < n
        root = tl.load(roots + i, valid, 0)
        parent = tl.load(parents + root, valid, -1)
        area = tl.load(areas + root, valid, 0)
        selected = valid
        if EXTERNAL:
            selected = selected & (parent == -1) & (area >= 0)
        prefix = _prefix(prefix0, prefix1, prefix2, root, valid, LEVELS, SCAN)
        offset = (prefix & 0xFFFFFFFF).to(tl.int32)
        contour = (prefix >> 32).to(tl.int32)
        length = tl.load(lengths + root, valid, 0)
        vertex = tl.load(keep + i, valid, 0) != 0
        root_keep = tl.load(keep + root, valid, 0)
        order = tl.load(distance + i, valid, 0) - tl.where(root_keep != 0, 0, 1)
        # Reverse the clockwise cell-boundary traversal to OpenCV orientation.
        order = tl.where(order == 0, 0, length - order)
        pixel = tl.load(originals + i, valid, 0) // 4
        tl.store(points + (offset + order) * 2, pixel % W, selected & vertex)
        tl.store(points + (offset + order) * 2 + 1, pixel // W, selected & vertex)
        root_selected = selected & (root == i)
        parent_prefix = _prefix(
            prefix0,
            prefix1,
            prefix2,
            tl.maximum(parent, 0),
            valid & (parent >= 0),
            LEVELS,
            SCAN,
        )
        parent_contour = tl.where(parent >= 0, parent_prefix >> 32, -1).to(tl.int32)
        tl.store(offsets + contour, offset, root_selected)
        tl.store(hierarchy + contour * 4, -1, root_selected)
        tl.store(hierarchy + contour * 4 + 1, -1, root_selected)
        tl.store(hierarchy + contour * 4 + 2, -1, root_selected)
        tl.store(hierarchy + contour * 4 + 3, parent_contour, root_selected)
        tl.store(child_heads + contour, -1, root_selected)
        base += tl.num_programs(0) * BLOCK


@triton.jit
def _siblings(hierarchy, child_heads, heads, counts, BLOCK: tl.constexpr):
    n = tl.load(counts)
    base = tl.program_id(0) * BLOCK
    while base < n:
        i = base + tl.arange(0, BLOCK)
        valid = i < n
        parent = tl.load(hierarchy + i * 4 + 3, valid, -1)
        # One linked list per parent, plus an extra head for top-level siblings.
        slot = tl.where(parent >= 0, parent, n)
        previous_head = tl.atomic_xchg(child_heads + slot, i, valid, sem="relaxed")
        tl.store(hierarchy + i * 4, previous_head, valid)
        base += tl.num_programs(0) * BLOCK


@triton.jit
def _finish_hierarchy(hierarchy, child_heads, counts, BLOCK: tl.constexpr):
    n = tl.load(counts)
    base = tl.program_id(0) * BLOCK
    while base < n:
        i = base + tl.arange(0, BLOCK)
        valid = i < n
        nxt = tl.load(hierarchy + i * 4, valid, -1)
        tl.store(hierarchy + nxt * 4 + 1, i, valid & (nxt >= 0))
        child = tl.load(child_heads + i, valid, -1)
        tl.store(hierarchy + i * 4 + 2, child, valid)
        base += tl.num_programs(0) * BLOCK


class ContourResult:
    """Packed device output. Valid prefixes are given by counts[0] and counts[1]."""

    def __init__(self, shape, device):
        import torch

        self.shape = tuple(shape)
        m = 4 * shape[0] * shape[1]
        self.points = torch.empty((m, 2), dtype=torch.int32, device=device)
        self.offsets = torch.empty(m + 1, dtype=torch.int32, device=device)
        self.hierarchy = torch.empty((m, 4), dtype=torch.int32, device=device)
        self.counts = torch.empty(4, dtype=torch.int32, device=device)
        self._graph = None
        self._graph_key = None
        self._graph_input = None
        self._capture_stream = None
        names = (
            "flags",
            "following",
            "originals",
            "successor",
            "predecessor",
            "jump0",
            "jump1",
            "label0",
            "label1",
            "areas",
            "lengths",
            "parents",
            "keep",
        )
        self.workspace = {
            name: torch.empty(m, dtype=torch.int32, device=device) for name in names
        }
        self.workspace["child_heads"] = torch.empty(
            m + 1, dtype=torch.int32, device=device
        )
        self.workspace["constant_count"] = torch.tensor(
            [m], dtype=torch.int32, device=device
        )
        self.workspace["packed"] = torch.empty(m, dtype=torch.int64, device=device)
        for kind, dtype in (("edge_scan", torch.int32), ("root_scan", torch.int64)):
            stages = []
            size = m
            while True:
                chunks = triton.cdiv(size, 1024)
                stages.append(
                    (
                        torch.empty(size, dtype=dtype, device=device),
                        torch.empty(chunks, dtype=dtype, device=device),
                    )
                )
                if chunks == 1:
                    break
                size = chunks
            self.workspace[kind] = stages


def _scan(values, count, stages):
    divisor = 1
    for prefix, totals in stages:
        _scan_stage[(min(256, totals.numel()),)](
            values, prefix, totals, count, divisor, BLOCK=1024
        )
        values = totals
        divisor *= 1024
    prefixes = [stage[0] for stage in stages]
    return (*prefixes, *([prefixes[-1]] * (3 - len(prefixes))), stages[-1][1])


def _run(src, dst, case):
    if case["params"]["method"] != "simple" or case["params"]["mode"] not in (
        "external",
        "tree",
    ):
        raise ValueError("Contour candidate supports SIMPLE with EXTERNAL/TREE")
    h, w = case["shape"]
    if dst.shape != (h, w):
        raise ValueError("Contour destination shape mismatch")
    scratch = dst.workspace
    m = h * w * 4
    grid = (min(256, triton.cdiv(m, 256)),)
    rounds = ((m - 1).bit_length() + 1) // 2
    _boundaries[(triton.cdiv(m, 256),)](
        src, scratch["flags"], scratch["following"], h, w, BLOCK=256
    )
    p0, p1, p2, count = _scan(
        scratch["flags"], scratch["constant_count"], scratch["edge_scan"]
    )
    levels = len(scratch["edge_scan"])
    _pack[(triton.cdiv(m, 256),)](
        scratch["flags"], p0, p1, p2, scratch["originals"], m, levels, 1024, BLOCK=256
    )
    _links[grid](
        scratch["originals"],
        scratch["following"],
        p0,
        scratch["successor"],
        scratch["predecessor"],
        scratch["jump0"],
        scratch["label0"],
        scratch["areas"],
        scratch["lengths"],
        count,
        BLOCK=256,
    )
    jump0, jump1 = scratch["jump0"], scratch["jump1"]
    label0, label1 = scratch["label0"], scratch["label1"]
    for _ in range(rounds):
        _jump_min[grid](jump0, label0, jump1, label1, count, 4, BLOCK=256)
        jump0, jump1 = jump1, jump0
        label0, label1 = label1, label0
    roots = label0
    _vertices[grid](
        scratch["originals"],
        scratch["successor"],
        scratch["predecessor"],
        roots,
        scratch["keep"],
        scratch["lengths"],
        scratch["areas"],
        count,
        w,
        BLOCK=256,
    )
    _parents[(256,)](
        src,
        scratch["originals"],
        p0,
        roots,
        scratch["lengths"],
        scratch["areas"],
        scratch["parents"],
        count,
        h,
        w,
        triton.next_power_of_2(w),
        num_warps=4,
    )
    external = case["params"]["mode"] == "external"
    # Distance buffers may reuse the label buffer no longer holding roots.
    distance0, distance1 = label1, scratch["flags"]
    _prepare_output[grid](
        roots,
        scratch["lengths"],
        scratch["areas"],
        scratch["parents"],
        scratch["keep"],
        scratch["predecessor"],
        scratch["packed"],
        jump0,
        distance0,
        count,
        external,
        BLOCK=256,
    )
    q0, q1, q2, total = _scan(scratch["packed"], count, scratch["root_scan"])
    for _ in range(rounds):
        _jump_sum[grid](jump0, distance0, jump1, distance1, count, 4, BLOCK=256)
        jump0, jump1 = jump1, jump0
        distance0, distance1 = distance1, distance0
    _emit[grid](
        scratch["originals"],
        roots,
        scratch["lengths"],
        scratch["areas"],
        scratch["parents"],
        scratch["keep"],
        distance0,
        q0,
        q1,
        q2,
        total,
        dst.points,
        dst.offsets,
        dst.hierarchy,
        scratch["child_heads"],
        dst.counts,
        count,
        w,
        external,
        len(scratch["root_scan"]),
        1024,
        BLOCK=256,
    )
    _siblings[grid](
        dst.hierarchy,
        scratch["child_heads"],
        scratch["child_heads"],
        dst.counts,
        BLOCK=256,
    )
    _finish_hierarchy[grid](
        dst.hierarchy, scratch["child_heads"], dst.counts, BLOCK=256
    )
    return dst


def find_contours(src, dst, case):
    """Replay the operator's fixed multi-kernel pipeline; setup is cached in dst."""
    import torch

    key = (
        src.data_ptr(),
        tuple(case["shape"]),
        case["params"]["mode"],
        case["params"]["method"],
    )
    if dst._graph is None or dst._graph_key != key:
        _run(src, dst, case)  # Compile every kernel before graph capture.
        graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(src.device)
        capture_stream = torch.cuda.Stream(device=src.device)
        capture_stream.wait_stream(current)
        with torch.cuda.graph(graph, stream=capture_stream):
            _run(src, dst, case)
        current.wait_stream(capture_stream)
        dst._graph = graph
        dst._graph_key = key
        dst._graph_input = src
        dst._capture_stream = capture_stream
    dst._graph.replay()
    return dst


@triton.jit
def _init_count(count, M: tl.constexpr):
    tl.store(count, M)


@triton.jit
def contour_init_count(count_ptr, M: tl.constexpr, GRID: tl.constexpr):
    _init_count(count_ptr, M)


@triton.jit
def contour_boundaries(
    src_ptr,
    flags_ptr,
    following_ptr,
    H: tl.constexpr,
    W: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _boundaries(src_ptr, flags_ptr, following_ptr, H, W, BLOCK)


@triton.jit
def contour_scan_stage(
    values_ptr,
    prefix_ptr,
    totals_ptr,
    count_ptr,
    DIV: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    values = values_ptr
    if values.dtype.element_ty == tl.float64:
        values = values.to(tl.pointer_type(tl.int64))
    prefix = prefix_ptr
    if prefix.dtype.element_ty == tl.float64:
        prefix = prefix.to(tl.pointer_type(tl.int64))
    totals = totals_ptr
    if totals.dtype.element_ty == tl.float64:
        totals = totals.to(tl.pointer_type(tl.int64))
    _scan_stage(values, prefix, totals, count_ptr, DIV, BLOCK)


@triton.jit
def contour_pack(
    flags_ptr,
    rank_ptr,
    p1_ptr,
    p2_ptr,
    originals_ptr,
    M: tl.constexpr,
    LEVELS: tl.constexpr,
    SCAN: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _pack(flags_ptr, rank_ptr, p1_ptr, p2_ptr, originals_ptr, M, LEVELS, SCAN, BLOCK)


@triton.jit
def contour_links(
    originals_ptr,
    following_ptr,
    rank_ptr,
    successor_ptr,
    predecessor_ptr,
    jump_ptr,
    labels_ptr,
    areas_ptr,
    lengths_ptr,
    count_ptr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _links(
        originals_ptr,
        following_ptr,
        rank_ptr,
        successor_ptr,
        predecessor_ptr,
        jump_ptr,
        labels_ptr,
        areas_ptr,
        lengths_ptr,
        count_ptr,
        BLOCK,
    )


@triton.jit
def contour_jump_min(
    jump_in_ptr,
    label_in_ptr,
    jump_out_ptr,
    label_out_ptr,
    count_ptr,
    FANOUT: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _jump_min(
        jump_in_ptr, label_in_ptr, jump_out_ptr, label_out_ptr, count_ptr, FANOUT, BLOCK
    )


@triton.jit
def contour_vertices(
    originals_ptr,
    successor_ptr,
    predecessor_ptr,
    roots_ptr,
    keep_ptr,
    lengths_ptr,
    areas_ptr,
    count_ptr,
    W: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _vertices(
        originals_ptr,
        successor_ptr,
        predecessor_ptr,
        roots_ptr,
        keep_ptr,
        lengths_ptr,
        areas_ptr,
        count_ptr,
        W,
        BLOCK,
    )


@triton.jit
def contour_parents(
    src_ptr,
    originals_ptr,
    rank_ptr,
    roots_ptr,
    lengths_ptr,
    areas_ptr,
    parents_ptr,
    count_ptr,
    H: tl.constexpr,
    W: tl.constexpr,
    GRID: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    _parents(
        src_ptr,
        originals_ptr,
        rank_ptr,
        roots_ptr,
        lengths_ptr,
        areas_ptr,
        parents_ptr,
        count_ptr,
        H,
        W,
        XBLOCK,
    )


@triton.jit
def contour_prepare_output(
    roots_ptr,
    lengths_ptr,
    areas_ptr,
    parents_ptr,
    keep_ptr,
    predecessor_ptr,
    packed_ptr,
    jump_ptr,
    distance_ptr,
    count_ptr,
    EXTERNAL: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _prepare_output(
        roots_ptr,
        lengths_ptr,
        areas_ptr,
        parents_ptr,
        keep_ptr,
        predecessor_ptr,
        packed_ptr.to(tl.pointer_type(tl.int64)),
        jump_ptr,
        distance_ptr,
        count_ptr,
        EXTERNAL,
        BLOCK,
    )


@triton.jit
def contour_jump_sum(
    jump_in_ptr,
    distance_in_ptr,
    jump_out_ptr,
    distance_out_ptr,
    count_ptr,
    FANOUT: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _jump_sum(
        jump_in_ptr,
        distance_in_ptr,
        jump_out_ptr,
        distance_out_ptr,
        count_ptr,
        FANOUT,
        BLOCK,
    )


@triton.jit
def contour_emit(
    originals_ptr,
    roots_ptr,
    lengths_ptr,
    areas_ptr,
    parents_ptr,
    keep_ptr,
    distance_ptr,
    prefix0_ptr,
    prefix1_ptr,
    prefix2_ptr,
    total_ptr,
    points_ptr,
    offsets_ptr,
    hierarchy_ptr,
    child_heads_ptr,
    counts_ptr,
    active_count_ptr,
    W: tl.constexpr,
    EXTERNAL: tl.constexpr,
    LEVELS: tl.constexpr,
    SCAN: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _emit(
        originals_ptr,
        roots_ptr,
        lengths_ptr,
        areas_ptr,
        parents_ptr,
        keep_ptr,
        distance_ptr,
        prefix0_ptr.to(tl.pointer_type(tl.int64)),
        prefix1_ptr.to(tl.pointer_type(tl.int64)),
        prefix2_ptr.to(tl.pointer_type(tl.int64)),
        total_ptr.to(tl.pointer_type(tl.int64)),
        points_ptr,
        offsets_ptr,
        hierarchy_ptr,
        child_heads_ptr,
        counts_ptr,
        active_count_ptr,
        W,
        EXTERNAL,
        LEVELS,
        SCAN,
        BLOCK,
    )


@triton.jit
def contour_siblings(
    hierarchy_ptr,
    child_heads_ptr,
    heads_ptr,
    counts_ptr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _siblings(hierarchy_ptr, child_heads_ptr, heads_ptr, counts_ptr, BLOCK)


@triton.jit
def contour_finish_hierarchy(
    hierarchy_ptr, child_heads_ptr, counts_ptr, GRID: tl.constexpr, BLOCK: tl.constexpr
):
    _finish_hierarchy(hierarchy_ptr, child_heads_ptr, counts_ptr, BLOCK)


def launch_plan(request, facts):
    name = request["kernel"]
    tuning = {}
    if name == "contour_parents":
        width = next(p["value"] for p in request["params"] if p["name"] == "W")
        tuning["XBLOCK"] = 1 << (width - 1).bit_length()
    elif name != "contour_init_count":
        tuning["BLOCK"] = 1024 if name == "contour_scan_stage" else 256
    return tuning, min(4, facts["max_warps"]), [{"product": ["GRID"], "block": 1}, 1, 1]
