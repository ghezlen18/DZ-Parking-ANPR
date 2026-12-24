"""License plate detector supporting YOLO11n-Plate / Pose plus a zero-training Day-1 fallback."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlateDetection:
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in full-frame coordinates
    confidence: float
    corners: Optional[Tuple[Tuple[float, float], ...]] = None  # optional 4 corners
    backend: str = "yolo"

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])


class PlateDetector:
    """Finds license plates inside a tracked vehicle bounding box.

    Uses a YOLO plate detector (`models/yolo11n_dz_plate.pt` or `.onnx`) when present.
    If no custom plate weights exist yet, automatically falls back to a Day-1
    zero-training classical CV + Algerian white/yellow bumper plate localizer so
    the pipeline runs immediately out of the box.
    """

    def __init__(
        self,
        model_path: str = "models/yolo11n_dz_plate.pt",
        min_conf: float = 0.50,
        min_plate_width_px: int = 85,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.min_conf = float(min_conf)
        self.min_plate_width_px = int(min_plate_width_px)
        self.device = device
        self._model = None
        self._mode: Optional[str] = None

    @property
    def mode(self) -> str:
        self._ensure_initialized()
        return self._mode or "heuristic"

    def _ensure_initialized(self) -> None:
        if self._mode is not None:
            return
        path = Path(self.model_path)
        if path.exists():
            from ultralytics import YOLO

            logger.info("Loading YOLO plate detector: %s", path)
            self._model = YOLO(str(path))
            self._mode = "yolo"
        else:
            logger.warning(
                "Plate model '%s' not found — using Day-1 zero-training bumper localizer. "
                "Place a pretrained or fine-tuned YOLO11n-Plate weight at '%s' for production accuracy.",
                path,
                path,
            )
            self._mode = "heuristic"

    def detect_in_vehicle(
        self,
        frame,
        vehicle_bbox: Tuple[int, int, int, int],
        max_candidates: int = 2,
    ) -> List[PlateDetection]:
        """Return candidate license plate detections in full-frame coordinates."""
        self._ensure_initialized()
        fh, fw = frame.shape[:2]
        vx1, vy1, vx2, vy2 = vehicle_bbox

        # Expand vehicle box slightly (5%) so plates near the bumper edge are not clipped
        pad_x = int((vx2 - vx1) * 0.05)
        pad_y = int((vy2 - vy1) * 0.05)
        cx1 = max(0, vx1 - pad_x)
        cy1 = max(0, vy1 - pad_y)
        cx2 = min(fw, vx2 + pad_x)
        cy2 = min(fh, vy2 + pad_y)

        vehicle_crop = frame[cy1:cy2, cx1:cx2]
        if vehicle_crop.size == 0:
            return []

        if self._mode == "yolo" and self._model is not None:
            return self._detect_yolo(vehicle_crop, offset=(cx1, cy1), max_candidates=max_candidates)
        return self._detect_heuristic(vehicle_crop, offset=(cx1, cy1), max_candidates=max_candidates)

    def _detect_yolo(
        self,
        vehicle_crop,
        offset: Tuple[int, int],
        max_candidates: int,
    ) -> List[PlateDetection]:
        ox, oy = offset
        ch, cw = vehicle_crop.shape[:2]
        kwargs = {"conf": self.min_conf, "verbose": False}
        if self.device:
            kwargs["device"] = self.device

        results = self._model.predict(vehicle_crop, **kwargs)
        if not results:
            return []

        res = results[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []

        kpts_all = None
        if getattr(res, "keypoints", None) is not None and res.keypoints is not None:
            try:
                kpts_all = res.keypoints.xy.cpu().tolist()
            except Exception:
                kpts_all = None

        detections: List[PlateDetection] = []
        for idx, (xyxy, conf) in enumerate(
            zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist())
        ):
            x1 = ox + max(0, min(cw - 1, int(round(xyxy[0]))))
            y1 = oy + max(0, min(ch - 1, int(round(xyxy[1]))))
            x2 = ox + max(1, min(cw, int(round(xyxy[2]))))
            y2 = oy + max(1, min(ch, int(round(xyxy[3]))))

            corners = None
            if kpts_all is not None and idx < len(kpts_all) and len(kpts_all[idx]) == 4:
                corners = tuple((ox + float(px), oy + float(py)) for px, py in kpts_all[idx])

            detections.append(
                PlateDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(conf),
                    corners=corners,
                    backend="yolo",
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections[:max_candidates]

    def _detect_heuristic(
        self,
        vehicle_crop,
        offset: Tuple[int, int],
        max_candidates: int,
    ) -> List[PlateDetection]:
        """Day-1 classical CV localizer tuned for Algerian white front & yellow rear plates."""
        import cv2
        import numpy as np

        ox, oy = offset
        ch, cw = vehicle_crop.shape[:2]
        if cw < 60 or ch < 40:
            return []

        # Algerian plates sit on the lower 65% of front/rear vehicle bumpers
        y_start = int(ch * 0.35)
        bumper = vehicle_crop[y_start:ch, :]
        bh, bw = bumper.shape[:2]
        if bh < 20 or bw < 40:
            return []

        gray = cv2.cvtColor(bumper, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bumper, cv2.COLOR_BGR2HSV)

        # 1) Vertical-edge morphological response (dark digits on light plate background)
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)
        grad_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = np.absolute(grad_x)
        max_val = float(grad_x.max()) if grad_x.size else 0.0
        if max_val > 0:
            grad_x = np.uint8(255.0 * grad_x / max_val)
        else:
            grad_x = np.zeros_like(gray)

        blurred = cv2.GaussianBlur(grad_x, (5, 5), 0)
        _, edge_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        edge_closed = cv2.morphologyEx(
            edge_thresh,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (23, 5)),
        )

        # 2) White front plate + yellow rear plate color masks
        white_mask = cv2.inRange(hsv, (0, 0, 145), (180, 65, 255))
        yellow_mask = cv2.inRange(hsv, (15, 70, 120), (40, 255, 255))
        plate_color_mask = cv2.bitwise_or(white_mask, yellow_mask)
        plate_color_mask = cv2.morphologyEx(
            plate_color_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)),
        )

        combined = cv2.bitwise_or(edge_closed, cv2.bitwise_and(plate_color_mask, edge_closed))
        combined = cv2.erode(combined, None, iterations=1)
        combined = cv2.dilate(combined, None, iterations=2)

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_w = max(55, int(self.min_plate_width_px * 0.65))
        candidates: List[Tuple[float, PlateDetection]] = []

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < min_w or h < 14:
                continue
            aspect = w / float(h)
            # Standard Algerian plate is ~4.7:1 (allow 2.0..7.0 for oblique angles)
            if not (2.0 <= aspect <= 7.0):
                continue
            if w > bw * 0.85 or h > bh * 0.45:
                continue

            # Pad slightly so first/last digits aren't clipped
            px = max(4, int(w * 0.08))
            py = max(3, int(h * 0.15))
            rx1 = max(0, x - px)
            ry1 = max(0, y - py)
            rx2 = min(bw, x + w + px)
            ry2 = min(bh, y + h + py)

            # Score by proximity to 4.5 aspect ratio, edge density, and horizontal centering
            aspect_score = max(0.0, 1.0 - abs(aspect - 4.5) / 4.5)
            edge_density = float(edge_thresh[y : y + h, x : x + w].mean()) / 255.0
            center_x_norm = abs(((x + w * 0.5) / float(bw)) - 0.5)
            center_score = max(0.0, 1.0 - center_x_norm * 1.4)
            score = round(0.45 * aspect_score + 0.35 * edge_density + 0.20 * center_score, 4)

            det = PlateDetection(
                bbox=(ox + rx1, oy + y_start + ry1, ox + rx2, oy + y_start + ry2),
                confidence=min(0.85, max(0.35, score)),
                backend="heuristic",
            )
            candidates.append((score, det))

        candidates.sort(key=lambda item: item[0], reverse=True)
        results = [det for _, det in candidates[:max_candidates]]

        # Fallback: if no tight contour found, pass the lower-center bumper strip to OCR
        if not results and bw >= min_w:
            bx1 = ox + int(bw * 0.15)
            bx2 = ox + int(bw * 0.85)
            by1 = oy + y_start + int(bh * 0.15)
            by2 = oy + ch
            results.append(
                PlateDetection(
                    bbox=(bx1, by1, bx2, by2),
                    confidence=0.35,
                    backend="heuristic_bumper_fallback",
                )
            )
        return results
