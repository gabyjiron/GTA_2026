"""Measure shapes directly from SVG path data.

This is the point of vectorizing: once an outline is a path, its size and
position are just geometry on the path's points. No pixels needed.

Supported path syntax is what AnatoVector writes: absolute polygons
``M x,y x,y ... Z`` (closed) or ``M x,y x,y ...`` (open), possibly several
subpaths in one ``d``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import cv2
import numpy as np

_SUB = re.compile(r"M([^MZ]+)(Z?)")


def parse_d(d: str) -> list[tuple[np.ndarray, bool]]:
    """Return [(points Nx2, closed)] for each subpath."""
    out = []
    for body, z in _SUB.findall(d):
        nums = [float(v) for v in re.split(r"[ ,]+", body.strip()) if v]
        pts = np.array(nums, dtype=np.float64).reshape(-1, 2)
        out.append((pts, bool(z)))
    return out


def shoelace_area(pts: np.ndarray) -> float:
    """Polygon area (always positive). Gauss's shoelace formula."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def perimeter(pts: np.ndarray, closed: bool = True) -> float:
    seg = np.diff(np.vstack([pts, pts[:1]]) if closed else pts, axis=0)
    return float(np.hypot(seg[:, 0], seg[:, 1]).sum())


def centroid(pts: np.ndarray) -> tuple[float, float]:
    """Area-weighted polygon centroid (falls back to vertex mean for degenerate shapes)."""
    x, y = pts[:, 0], pts[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = cross.sum() / 2
    if abs(a) < 1e-9:
        return float(x.mean()), float(y.mean())
    cx = ((x + np.roll(x, -1)) * cross).sum() / (6 * a)
    cy = ((y + np.roll(y, -1)) * cross).sum() / (6 * a)
    return float(cx), float(cy)


@dataclass
class ShapeStats:
    area_px: float
    perimeter_px: float
    centroid_x: float
    centroid_y: float
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float
    n_points: int

    def as_dict(self, ndigits: int = 1) -> dict:
        return {k: (round(v, ndigits) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def stats_from_d(d: str) -> ShapeStats:
    """Geometry of all closed subpaths in a path, combined."""
    polys = [p for p, closed in parse_d(d) if closed and len(p) >= 3]
    if not polys:
        return ShapeStats(0, 0, 0, 0, 0, 0, 0, 0, 0)
    areas = np.array([shoelace_area(p) for p in polys])
    cents = np.array([centroid(p) for p in polys])
    allp = np.vstack(polys)
    total = float(areas.sum())
    cx, cy = (cents * areas[:, None]).sum(0) / max(total, 1e-9)
    x0, y0 = allp.min(0)
    x1, y1 = allp.max(0)
    return ShapeStats(
        area_px=total,
        perimeter_px=sum(perimeter(p) for p in polys),
        centroid_x=float(cx), centroid_y=float(cy),
        bbox_x=float(x0), bbox_y=float(y0), bbox_w=float(x1 - x0), bbox_h=float(y1 - y0),
        n_points=int(len(allp)),
    )


def rasterize_d(d: str, width: int, height: int, scale: float = 1.0) -> np.ndarray:
    """Fill a path's closed subpaths into a uint8 mask of (height, width).

    `scale` divides the path coordinates, e.g. to draw original-pixel paths
    onto a smaller working grid.
    """
    mask = np.zeros((height, width), np.uint8)
    polys = [np.round(p / scale).astype(np.int32) for p, closed in parse_d(d) if closed and len(p) >= 3]
    if polys:
        cv2.fillPoly(mask, polys, 1)
    return mask


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.astype(bool).sum() + b.astype(bool).sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else 1.0


def mean_boundary_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric mean distance (in grid pixels) between the borders of two masks."""
    def border(m):
        m = m.astype(np.uint8)
        return m - cv2.erode(m, np.ones((3, 3), np.uint8))

    ba, bb = border(a), border(b)
    if not ba.any() or not bb.any():
        return float("nan")
    dt_a = cv2.distanceTransform(1 - ba, cv2.DIST_L2, 5)
    dt_b = cv2.distanceTransform(1 - bb, cv2.DIST_L2, 5)
    return float((dt_b[ba > 0].mean() + dt_a[bb > 0].mean()) / 2)
