"""Exact full-resolution dual-grid search with an indexed, bounded heap.

The grid is implicit: no COO/CSR, reciprocal-edge arrays, duplicate heap
entries or all-destination solve. Costs stay float32 and distances float64.
Numba compiles this Python kernel on Windows/Linux; no Photoshop dependency.
"""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _less(a, b, distance):
    return distance[a] < distance[b] or (distance[a] == distance[b] and a < b)


@njit(cache=True, nogil=True)
def _push_or_decrease(node, heap, positions, distance, size):
    index = positions[node]
    if index < 0:
        index = size
        size += 1
    while index:
        parent = (index - 1) // 2
        other = heap[parent]
        if not _less(node, other, distance):
            break
        heap[index] = other
        positions[other] = index
        index = parent
    heap[index] = node
    positions[node] = index
    return size


@njit(cache=True, nogil=True)
def _pop(heap, positions, distance, size):
    result = heap[0]
    positions[result] = -2
    size -= 1
    if size:
        last = heap[size]
        index = 0
        while 2 * index + 1 < size:
            child = 2 * index + 1
            if child + 1 < size and _less(heap[child+1], heap[child], distance):
                child += 1
            if not _less(heap[child], last, distance):
                break
            heap[index] = heap[child]
            positions[heap[index]] = index
            index = child
        heap[index] = last
        positions[last] = index
    return result, size


@njit(cache=True, nogil=True)
def grid_path(cost, anchor=-1):
    """anchor=-1: any top/bottom port. Otherwise same top/bottom column.

    Stop only when the requested destination is settled, preserving Dijkstra
    optimality. The predecessor is a direction byte rather than a node id.
    """
    h, w = cost.shape
    stride = w - 1
    count = (h + 1) * stride
    distance = np.full(count, np.inf, np.float64)
    predecessor = np.zeros(count, np.int8)
    positions = np.full(count, -1, np.int32)
    heap = np.empty(count, np.int32)
    margin = min(16, max(1, w // 10))
    size = 0
    low, high = (margin-1, w-margin) if anchor < 0 else (anchor-1, anchor)
    for col in range(low, high):
        distance[col] = 0.
        size = _push_or_decrease(col, heap, positions, distance, size)
    visited = 0
    end = -1
    while size:
        node, size = _pop(heap, positions, distance, size)
        visited += 1
        y, c = node // stride, node % stride
        x = c + 1
        if y == h and low <= c < high:
            end = node
            break
        for direction in range(4):
            if direction == 0:  # up; predecessor points down
                if y == 0:
                    continue
                other = node - stride
                weight = np.float32((cost[y-1, x-1] + cost[y-1, x]) * np.float32(.5))
                back = 2
            elif direction == 1:  # left; top/bottom have no sideways edges
                if c == 0 or y == 0 or y == h:
                    continue
                other = node - 1
                weight = np.float32((cost[y-1, x-1] + cost[y, x-1]) * np.float32(.5))
                back = 4
            elif direction == 2:  # right
                if c == stride-1 or y == 0 or y == h:
                    continue
                other = node + 1
                weight = np.float32((cost[y-1, x] + cost[y, x]) * np.float32(.5))
                back = 3
            else:  # down
                if y == h:
                    continue
                other = node + stride
                weight = np.float32((cost[y, x-1] + cost[y, x]) * np.float32(.5))
                back = 1
            value = distance[node] + weight
            if positions[other] != -2 and value < distance[other]:
                distance[other] = value
                predecessor[other] = back
                size = _push_or_decrease(other, heap, positions, distance, size)
    if end < 0:
        raise ValueError('No separating path')
    length = 1
    node = end
    while predecessor[node]:
        d = predecessor[node]
        node += -stride if d == 1 else stride if d == 2 else -1 if d == 3 else 1
        length += 1
    points = np.empty((length, 2), np.int32)
    node = end
    for i in range(length):
        points[i, 0], points[i, 1] = node // stride, node % stride + 1
        d = predecessor[node]
        if d:
            node += -stride if d == 1 else stride if d == 2 else -1 if d == 3 else 1
    return points, distance[end], visited


@njit(cache=True, nogil=True)
def rasterize(points, height, width):
    owner = np.zeros((height, width), np.uint8)
    for i in range(1, len(points)):
        y, x = points[i-1]
        yy, xx = points[i]
        if abs(y-yy) + abs(x-xx) != 1:
            raise ValueError('Non-contiguous path')
        if x == xx:
            owner[min(y, yy), x] ^= 1
    for y in range(height):
        parity = 0
        for x in range(width):
            parity ^= owner[y, x]
            owner[y, x] = 255 if parity == 0 else 0
    return owner


@njit(cache=True, nogil=True)
def monotone_path(cost):
    h,w = cost.shape
    accumulated = cost[0].copy()
    back = np.zeros((h,w),np.int8)
    for y in range(1,h):
        current = np.empty(w,np.float32)
        for x in range(w):
            best, delta = np.float32(1e20), 0
            for d in range(-2,3):
                if 0 <= x+d < w and accumulated[x+d] < best:
                    best, delta = accumulated[x+d], d
            current[x] = np.float32(cost[y,x]+best)
            back[y,x] = delta
        accumulated = current
    path = np.empty(h,np.int32)
    path[-1] = np.argmin(accumulated)
    for y in range(h-1,0,-1):
        path[y-1] = path[y] + back[y,path[y]]
    return path
