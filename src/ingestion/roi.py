"""Gate lane Region of Interest (ROI) polygon geometry and visualization helpers."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

Point = Tuple[float, float]
BBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2)


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Return True if point (x, y) lies inside or on the boundary of polygon.

    Uses ray casting in pure Python so it has zero external dependencies.
    An empty polygon (or <3 vertices) means no ROI restriction (always True).
    """
    n = len(polygon)
    if n < 3:
        return True

    px, py = float(point[0]), float(point[1])
    inside = False

    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])

        # Check collinear boundary hit
        if _point_on_segment(px, py, xi, yi, xj, yj):
            return True

        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi) + xi
        )
        if intersects:
            inside = not inside
        j = i

    return inside


def _point_on_segment(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float, eps: float = 1e-6
) -> bool:
    cross = (py - y1) * (x2 - x1) - (px - x1) * (y2 - y1)
    if abs(cross) > eps:
        return False
    return (
        min(x1, x2) - eps <= px <= max(x1, x2) + eps
        and min(y1, y2) - eps <= py <= max(y1, y2) + eps
    )


def bbox_in_roi(
    bbox: BBox,
    polygon: Sequence[Point],
    anchor: str = "bottom_center",
) -> bool:
    """Check whether a vehicle bounding box falls inside the gate lane ROI.

    Using ``bottom_center`` (tire/bumper contact point on the road) avoids false
    triggers from cars passing in a distant background lane whose roofs overlap
    the top of the polygon.
    """
    if len(polygon) < 3:
        return True

    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) * 0.5
    if anchor == "center":
        cy = (y1 + y2) * 0.5
        return point_in_polygon((cx, cy), polygon)
    if anchor == "any_bottom":
        return (
            point_in_polygon((cx, y2), polygon)
            or point_in_polygon((x1, y2), polygon)
            or point_in_polygon((x2, y2), polygon)
        )
    # Default: bottom_center
    return point_in_polygon((cx, y2), polygon)


def scale_polygon(
    polygon: Iterable[Point],
    src_size: Tuple[int, int],
    dst_size: Tuple[int, int],
) -> List[Tuple[int, int]]:
    """Scale ROI polygon coordinates when stream resolution changes."""
    sw, sh = src_size
    dw, dh = dst_size
    if sw <= 0 or sh <= 0:
        return [(int(x), int(y)) for x, y in polygon]
    sx = dw / float(sw)
    sy = dh / float(sh)
    return [(int(round(x * sx)), int(round(y * sy))) for x, y in polygon]


def draw_roi_overlay(frame, polygon: Sequence[Point], color=(0, 220, 255), alpha: float = 0.14):
    """Draw a semi-transparent ROI lane overlay on an OpenCV BGR frame."""
    if len(polygon) < 3:
        return frame

    import cv2
    import numpy as np

    pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    return frame
