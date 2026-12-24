"""YOLO11n + ByteTrack vehicle detector and tracker filtered to the gate lane ROI."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import List, Optional, Sequence, Tuple

from src.ingestion.roi import Point, bbox_in_roi

logger = logging.getLogger(__name__)

# COCO class IDs for road vehicles
VEHICLE_CLASS_MAP = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class TrackedVehicle:
    track_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    class_name: str
    in_roi: bool = True


class VehicleTracker:
    """Detects vehicles with YOLO11n and tracks them with ByteTrack across frames."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        tracker: str = "bytetrack.yaml",
        min_conf: float = 0.45,
        imgsz: int = 640,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.tracker = tracker if tracker.endswith(".yaml") else f"{tracker}.yaml"
        self.min_conf = float(min_conf)
        self.imgsz = int(imgsz)
        self.device = device
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            from ultralytics import YOLO

            logger.info("Loading vehicle model: %s", self.model_path)
            self._model = YOLO(self.model_path)
        return self._model

    def track(
        self,
        frame,
        roi_polygon: Sequence[Point] = (),
        include_outside_roi: bool = False,
    ) -> List[TrackedVehicle]:
        """Run detection + ByteTrack on a BGR frame and filter by gate ROI."""
        model = self._ensure_loaded()
        h, w = frame.shape[:2]

        kwargs = {
            "persist": True,
            "tracker": self.tracker,
            "classes": list(VEHICLE_CLASS_MAP.keys()),
            "conf": self.min_conf,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device

        results = model.track(frame, **kwargs)
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        id_list = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(xyxy_list)

        tracked: List[TrackedVehicle] = []
        for idx, (xyxy, conf, cls_id, track_id) in enumerate(
            zip(xyxy_list, conf_list, cls_list, id_list)
        ):
            x1 = max(0, min(w - 1, int(round(xyxy[0]))))
            y1 = max(0, min(h - 1, int(round(xyxy[1]))))
            x2 = max(x1 + 1, min(w, int(round(xyxy[2]))))
            y2 = max(y1 + 1, min(h, int(round(xyxy[3]))))

            in_roi = bbox_in_roi((x1, y1, x2, y2), roi_polygon, anchor="bottom_center")
            if not in_roi and not include_outside_roi:
                continue

            tid = int(track_id) if track_id is not None else -(idx + 1)
            tracked.append(
                TrackedVehicle(
                    track_id=tid,
                    bbox=(x1, y1, x2, y2),
                    confidence=float(conf),
                    class_name=VEHICLE_CLASS_MAP.get(int(cls_id), "vehicle"),
                    in_roi=in_roi,
                )
            )
        return tracked
