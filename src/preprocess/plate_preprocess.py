"""Plate crop quality checks, 4-corner/angle deskewing, and CLAHE night enhancement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass(frozen=True)
class PlateQuality:
    width_px: int
    height_px: int
    blur_variance: float
    glare_ratio: float
    mean_brightness: float
    is_usable: bool
    reject_reason: str = ""


def evaluate_plate_quality(
    crop,
    min_width_px: int = 85,
    min_blur_variance: float = 35.0,
    max_glare_ratio: float = 0.85,
) -> PlateQuality:
    """Measure pixel width, sharpness, and headlight/IR washout on a plate crop."""
    import cv2

    if crop is None or crop.size == 0:
        return PlateQuality(0, 0, 0.0, 0.0, 0.0, False, "empty_crop")

    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_ratio = float((gray >= 245).mean())
    mean_brightness = float(gray.mean())

    reason = ""
    if w < min_width_px:
        reason = f"too_narrow({w}px<{min_width_px}px)"
    elif blur_var < min_blur_variance:
        reason = f"too_blurry(var={blur_var:.1f}<{min_blur_variance})"
    elif glare_ratio > max_glare_ratio:
        reason = f"glare_washout({glare_ratio:.0%})"

    return PlateQuality(
        width_px=w,
        height_px=h,
        blur_variance=round(blur_var, 2),
        glare_ratio=round(glare_ratio, 4),
        mean_brightness=round(mean_brightness, 1),
        is_usable=(reason == ""),
        reject_reason=reason,
    )


def _order_quad_points(pts):
    """Order 4 corner points as top-left, top-right, bottom-right, bottom-left."""
    import numpy as np

    arr = np.array(pts, dtype=np.float32)
    s = arr.sum(axis=1)
    diff = np.diff(arr, axis=1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = arr[np.argmin(s)]      # top-left
    ordered[2] = arr[np.argmax(s)]      # bottom-right
    ordered[1] = arr[np.argmin(diff)]   # top-right
    ordered[3] = arr[np.argmax(diff)]   # bottom-left
    return ordered


def deskew_plate(
    crop,
    corners: Optional[Sequence[Tuple[float, float]]] = None,
):
    """Straighten a tilted plate using 4-corner perspective warp or dominant line angle."""
    import cv2
    import numpy as np

    if crop is None or crop.size == 0:
        return crop

    # Mode 1: Exact 4-corner perspective warp (YOLO11n-Pose keypoints)
    if corners is not None and len(corners) == 4:
        src = _order_quad_points(corners)
        width_top = float(np.linalg.norm(src[1] - src[0]))
        width_bot = float(np.linalg.norm(src[2] - src[3]))
        height_left = float(np.linalg.norm(src[3] - src[0]))
        height_right = float(np.linalg.norm(src[2] - src[1]))

        dst_w = max(120, int(round(max(width_top, width_bot))))
        dst_h = max(36, int(round(max(height_left, height_right))))
        dst = np.array(
            [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(crop, matrix, (dst_w, dst_h), flags=cv2.INTER_CUBIC)

    # Mode 2: Estimate modest horizontal skew angle via Hough lines on plate borders
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    edges = cv2.Canny(gray, 60, 160)
    h, w = gray.shape[:2]
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(20, int(w * 0.25)),
        minLineLength=max(25, int(w * 0.35)),
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return crop

    angles = []
    for line in np.reshape(lines, (-1, 4)):
        x1, y1, x2, y2 = line
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if -42.0 <= angle <= 42.0:
            angles.append(angle)

    if not angles:
        return crop

    median_angle = float(np.median(angles))
    if abs(median_angle) < 1.5:
        return crop

    center = (w * 0.5, h * 0.5)
    rot = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    cos_a = abs(rot[0, 0])
    sin_a = abs(rot[0, 1])
    new_w = int(round((h * sin_a) + (w * cos_a)))
    new_h = int(round((h * cos_a) + (w * sin_a)))
    rot[0, 2] += (new_w * 0.5) - center[0]
    rot[1, 2] += (new_h * 0.5) - center[1]
    return cv2.warpAffine(
        crop,
        rot,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def enhance_plate_clahe(crop):
    """Apply LAB-space CLAHE contrast enhancement + gentle sharpening for day/night plates."""
    import cv2

    if crop is None or crop.size == 0:
        return crop

    if len(crop.shape) == 2:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 4))
        return clahe.apply(crop)

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 4))
    l_enh = clahe.apply(l_chan)
    merged = cv2.merge((l_enh, a_chan, b_chan))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Mild unsharp mask to crisp up digit edges without amplifying noise
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)


def preprocess_plate(
    crop,
    corners: Optional[Sequence[Tuple[float, float]]] = None,
    enable_deskew: bool = True,
    enable_clahe: bool = True,
    enable_superres: bool = False,
    super_resolver=None,
    min_width_px: int = 42,
    min_blur_variance: float = 20.0,
    max_glare_ratio: float = 0.88,
    target_min_height: int = 64,
):
    """Run quality assessment, deskewing, AI Super-Resolution, CLAHE enhancement, and upscaling."""
    import cv2

    quality = evaluate_plate_quality(
        crop,
        min_width_px=min_width_px,
        min_blur_variance=min_blur_variance,
        max_glare_ratio=max_glare_ratio,
    )
    if crop is None or crop.size == 0:
        return crop, quality

    processed = crop.copy()
    if enable_deskew:
        processed = deskew_plate(processed, corners=corners)

    if enable_superres and super_resolver is not None:
        processed = super_resolver.upscale(processed)

    # Upscale small plate strips so OCR models see clear character strokes
    h, w = processed.shape[:2]
    if 0 < h < target_min_height:
        scale = target_min_height / float(h)
        processed = cv2.resize(
            processed,
            (int(round(w * scale)), target_min_height),
            interpolation=cv2.INTER_LANCZOS4,
        )

    if enable_clahe:
        processed = enhance_plate_clahe(processed)

    return processed, quality
