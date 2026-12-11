# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Ordered border labelling follows Suzuki and Abe, CVGIP 30 (1985), 32-46.

import triton
import triton.language as tl


@triton.jit
def contour_candidates(src_ptr, labels_ptr, masks_ptr, width, height, groups,
                       MASK_BLOCK: tl.constexpr):
    k = tl.program_id(0) * MASK_BLOCK + tl.arange(0, MASK_BLOCK)
    row = k // groups
    x = (k % groups)[:, None] * 32 + tl.arange(0, 32)[None, :]
    valid = (row[:, None] < height) & (x < width)
    y = row[:, None]
    pos = y * width + x
    foreground = tl.load(src_ptr + pos, valid, 0) != 0
    tl.store(labels_ptr + pos, foreground.to(tl.int32), valid)
    left = tl.load(src_ptr + pos - 1, valid & (x > 0), 0)
    right = tl.load(src_ptr + pos + 1, valid & (x + 1 < width), 0)
    border = (left == 0) | (right == 0)
    bit = tl.full((1, 32), 1, tl.uint32) << tl.arange(0, 32)[None, :].to(tl.uint32)
    flags = tl.sum(tl.where(foreground & border, bit, 0).to(tl.uint32), 1)
    tl.store(masks_ptr + k, flags, row < height)


@triton.jit
def _move(x, y, d):
    dx = tl.where((d == 7) | (d <= 1), 1, tl.where((d >= 3) & (d <= 5), -1, 0))
    dy = tl.where((d >= 1) & (d <= 3), 1, tl.where(d >= 5, -1, 0))
    return x + dx, y + dy


@triton.jit
def _pixel(labels, x, y, w, h):
    return tl.load(labels + y * w + x, (x >= 0) & (x < w) & (y >= 0) & (y < h), 0)


@triton.jit
def _neighbor(labels, x, y, w, h, incoming, sense: tl.constexpr):
    offsets = tl.arange(0, 8)
    directions = (incoming + (offsets + 1) * sense) & 7
    nx, ny = _move(x, y, directions)
    first = tl.min(tl.where(_pixel(labels, nx, ny, w, h) != 0, offsets, 8), 0)
    return first, (incoming + (first + 1) * sense) & 7


@triton.jit
def _straight_run(labels, x, y, d, w, h, stop_x, stop_y, number):
    # A straight segment can be marked in parallel. Each step checks the
    # continuation and the three neighbors that precede it in search order.
    steps = tl.arange(0, 32) + 1
    nx, ny = _move(x, y, d)
    vx, vy = nx - x, ny - y
    sx, sy = x + steps * vx, y + steps * vy
    safe = ((sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
            & ((sx != stop_x) | (sy != stop_y)))
    safe &= _pixel(labels, sx + vx, sy + vy, w, h) != 0
    for i in tl.static_range(1, 4):
        tx, ty = _move(sx, sy, (d + i) & 7)
        safe &= _pixel(labels, tx, ty, w, h) == 0
    length = tl.min(tl.where(safe, 33, steps), 0) - 1
    idx = sy * w + sx
    right = d >= 5
    old = tl.load(labels + idx, steps <= length, 0)
    tl.store(labels + idx, tl.where(right, -number, number), (steps <= length) & (right | (old == 1)))
    return length * vx, length * vy, length


@triton.jit
def _trace(labels, points, w, h, x0, y0, starting, number, count, write, max_steps):
    capacity = 4 * w * h
    closed = True
    valid = True
    initial, first = _neighbor(labels, x0, y0, w, h, starting, 1)
    if initial == 8:
        tl.store(labels + y0 * w + x0, -number)
        if write:
            tl.store(points + 2 * count, x0, count < capacity)
            tl.store(points + 2 * count + 1, y0, count < capacity)
            count += 1
    else:
        stop_x, stop_y = _move(x0, y0, first)
        x, y = x0, y0
        incoming = first
        closed = False
        steps = 0
        while (~closed) & (steps < max_steps) & (count <= capacity) & valid:
            offset, d = _neighbor(labels, x, y, w, h, incoming, -1)
            valid = offset < 8
            if valid:
                nx, ny = _move(x, y, d)
                right = ((incoming + 7) & 7) < offset
                idx = y * w + x
                prev = tl.load(labels + idx)
                tl.store(labels + idx, tl.where(right, -number, number), right | (prev == 1))
                turn = d != ((incoming + 4) & 7)
                if write & turn:
                    tl.store(points + 2 * count, x, count < capacity)
                    tl.store(points + 2 * count + 1, y, count < capacity)
                    count += 1
                closed = (nx == x0) & (ny == y0) & (x == stop_x) & (y == stop_y)
                if (~turn) & (~closed):
                    dx, dy, advance = _straight_run(labels, x, y, d, w, h, stop_x, stop_y, number)
                    nx += dx
                    ny += dy
                    steps += advance
                x, y = nx, ny
                incoming = (d + 4) & 7
                steps += 1
    return count, valid & closed & (count <= capacity)


@triton.jit
def _contour_trace(labels_ptr, masks_ptr, meta_ptr, points_ptr, offsets_ptr, hierarchy_ptr, counts_ptr,
                   width, height, groups: tl.constexpr, TREE: tl.constexpr, ROW_BLOCK: tl.constexpr,
                   max_steps):
    # Each label stores (parent label, hole flag, emitted index, last emitted child).
    tl.store(meta_ptr + 4, 0)
    tl.store(meta_ptr + 5, 1)
    tl.store(meta_ptr + 6, -1)
    tl.store(meta_ptr + 7, -1)
    label = 1
    emitted = 0
    vertices = 0
    virtual_stride = groups * 32
    cursor = 0
    limit = virtual_stride * height
    Scan: tl.constexpr = 2048
    valid = True
    while (cursor < limit) & valid:
        candidate = cursor + tl.arange(0, Scan)
        mask = tl.load(masks_ptr + candidate // 32, candidate < limit, 0).to(tl.uint32)
        pending = ((mask >> (candidate % 32).to(tl.uint32)) & 1) != 0
        pending &= candidate < limit
        if tl.sum(pending.to(tl.int32), 0) != 0:
            cols = candidate % virtual_stride
            rows = candidate // virtual_stride
            pos = rows * width + cols
            values = tl.load(labels_ptr + pos, pending, 0)
            left = tl.load(labels_ptr + pos - 1, pending & (cols > 0), 0)
            right = tl.load(labels_ptr + pos + 1, pending & (cols + 1 < width), 0)
            outer = (values == 1) & (left == 0)
            hole = (~outer) & (values > 0) & (right == 0)
            first = tl.min(tl.where(pending & (outer | hole), candidate, limit), 0)
            if (first < limit) & (label < width * height + 1):
                x, y = first % virtual_stride, first // virtual_stride
                here = _pixel(labels_ptr, x, y, width, height)
                hole_start = (here != 1) | (_pixel(labels_ptr, x - 1, y, width, height) != 0)
                row_x = tl.arange(0, ROW_BLOCK)
                labels = tl.load(labels_ptr + y * width + row_x, row_x < x, 0)
                prior = tl.max(tl.where(tl.abs(labels) > 1, row_x, -1), 0)
                last = 1
                if prior >= 0:
                    last = tl.abs(_pixel(labels_ptr, prior, y, width, height))
                if hole_start & (here > 1):
                    last = here
                recent_hole = tl.load(meta_ptr + 4 * last + 1) != 0
                parent = tl.where(recent_hole == hole_start, tl.load(meta_ptr + 4 * last), last)
                label += 1
                publish = (parent == 1) & ~hole_start
                if TREE:
                    publish = tl.full((), True, tl.int1)
                tl.store(meta_ptr + 4 * label, parent)
                tl.store(meta_ptr + 4 * label + 1, hole_start.to(tl.int32))
                tl.store(meta_ptr + 4 * label + 2, tl.where(publish, emitted, -1))
                tl.store(meta_ptr + 4 * label + 3, -1)
                if publish:
                    p = tl.load(meta_ptr + 4 * parent + 2)
                    sibling = tl.load(meta_ptr + 4 * parent + 3)
                    tl.store(hierarchy_ptr + 4 * emitted, -1)
                    tl.store(hierarchy_ptr + 4 * emitted + 1, sibling)
                    tl.store(hierarchy_ptr + 4 * emitted + 2, -1)
                    tl.store(hierarchy_ptr + 4 * emitted + 3, p)
                    tl.store(hierarchy_ptr + 4 * sibling, emitted, sibling >= 0)
                    tl.store(hierarchy_ptr + 4 * p + 2, emitted, (p >= 0) & (sibling < 0))
                    tl.store(meta_ptr + 4 * parent + 3, emitted)
                    tl.store(offsets_ptr + emitted, vertices)
                    emitted += 1
                vertices, valid = _trace(labels_ptr, points_ptr, width, height, x, y,
                                         tl.where(hole_start, 0, 4), label, vertices, publish,
                                         max_steps)
                cursor = first + 1
            else:
                valid = first == limit
                cursor += Scan
        else:
            cursor += Scan
    if not valid:
        emitted, vertices = 0, 0
    tl.store(offsets_ptr + emitted, vertices)
    tl.store(counts_ptr, emitted)
    tl.store(counts_ptr + 1, vertices)
    tl.store(counts_ptr + 2, (~valid).to(tl.int32))
    tl.store(counts_ptr + 3, 0)


@triton.jit
def contour_trace(labels_ptr, masks_ptr, meta_ptr, points_ptr, offsets_ptr, hierarchy_ptr, counts_ptr,
                  width, height, groups: tl.constexpr, TREE: tl.constexpr, ROW_BLOCK: tl.constexpr):
    _contour_trace(labels_ptr, masks_ptr, meta_ptr, points_ptr, offsets_ptr, hierarchy_ptr, counts_ptr,
                   width, height, groups, TREE, ROW_BLOCK, 8 * width * height)
