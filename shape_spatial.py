"""Exact nearest-edge queries for projected GPX polylines."""

import heapq
import math


class PolylineIndex:
    """Index immutable straight edges in a balanced bounding box tree."""

    def __init__(self, vertices):
        self._nodes = []
        edges = list(zip(vertices, vertices[1:]))
        self._root = self._build(edges) if edges else None

    def _build(self, edges):
        # Include the rounded projection at t=1 as well as both vertices.
        xs, ys = zip(*(point for a, b in edges
                       for point in (a, b, (a[0] + (b[0] - a[0]), a[1] + (b[1] - a[1])))))
        bounds = min(xs), min(ys), max(xs), max(ys)
        children = ()
        if len(edges) > 8:
            axis = int(bounds[3] - bounds[1] > bounds[2] - bounds[0])
            edges.sort(key=lambda edge: edge[0][axis] + edge[1][axis])
            mid = len(edges) // 2
            children = self._build(edges[:mid]), self._build(edges[mid:])
            edges = ()
        self._nodes.append((bounds, children, edges))
        return len(self._nodes) - 1

    def distance(self, x, y):
        """Return the minimum distance, or infinity if there are no edges."""
        if self._root is None:
            return math.inf
        pending = [(0., self._root)]
        best = math.inf
        while pending:
            bound, node = heapq.heappop(pending)
            if bound > best:
                break
            _, children, edges = self._nodes[node]
            for child in children:
                left, bottom, right, top = self._nodes[child][0]
                lower = math.hypot(max(left - x, 0., x - right), max(bottom - y, 0., y - top))
                if lower <= best:
                    heapq.heappush(pending, (lower, child))
            for (x1, y1), (x2, y2) in edges:
                dx, dy = x2 - x1, y2 - y1
                if dx == 0 and dy == 0:
                    distance = math.hypot(x - x1, y - y1)
                else:
                    t = ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)
                    t = max(0., min(1., t))
                    distance = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
                if distance < best:
                    best = distance
        return best
