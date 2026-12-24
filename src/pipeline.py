"""End-to-end Algerian Parking ANPR pipeline: ROI -> Track -> Plate -> Deskew/CLAHE -> OCR -> Vote -> Log."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from src.config import AppConfig, CameraConfig
from src.detection import PlateDetection, PlateDetector, TrackedVehicle, VehicleTracker
from src.ingestion import RTSPStreamReader, draw_roi_overlay
from src.ocr import OCRRead, PlateOCR
from src.postprocess.dz_plate_validator import vote_track_plates
from src.preprocess import (
    PlateQuality,
    PlateSuperResolver,
    enhance_plate_clahe,
    fuse_multiframe_plates,
    preprocess_plate,
)
from src.storage import ParkingDatabase

logger = logging.getLogger(__name__)

# Serialize heavy CPU inference across multi-camera workers so PyTorch/ONNX
# thread pools do not oversubscribe CPU cores and stall frame latency.
_INFERENCE_LOCK = threading.Lock()


class PlateCooldownTracker:
    """Suppresses duplicate gate logs for the same plate within `cooldown_sec` (default 60s)."""

    def __init__(self, cooldown_sec: float = 60.0) -> None:
        self.cooldown_sec = float(cooldown_sec)
        self._last_seen: Dict[Tuple[str, str], float] = {}

    def is_on_cooldown(self, camera_id: str, plate_key: str, now: Optional[float] = None) -> bool:
        ts = time.monotonic() if now is None else now
        prev = self._last_seen.get((camera_id, plate_key))
        return prev is not None and (ts - prev) < self.cooldown_sec

    def mark_logged(self, camera_id: str, plate_key: str, now: Optional[float] = None) -> None:
        ts = time.monotonic() if now is None else now
        self._last_seen[(camera_id, plate_key)] = ts


@dataclass
class TrackState:
    track_id: int
    first_seen: float
    last_seen: float
    reads: List[Tuple[str, float]] = field(default_factory=list)
    raw_reads: List[Tuple[str, float]] = field(default_factory=list)
    raw_crops: List[Any] = field(default_factory=list)
    best_crop: Any = None
    best_sr_crop: Any = None
    best_crop_score: float = -1.0
    best_plate_width_px: int = 0
    ocr_attempts: int = 0
    mfsr_ran: bool = False
    finalized: bool = False
    final_plate: str = ""
    final_status: str = ""


@dataclass
class FrameResult:
    annotated_frame: Any
    vehicles: List[TrackedVehicle]
    plate_detections: List[PlateDetection]
    new_events: List[Dict[str, Any]]
    new_alerts: List[Dict[str, Any]]
    processing_ms: float


class ANPRPipeline:
    """Processes frames for one camera lane using the 5-stage pipeline from docs/GUIDE.md."""

    def __init__(
        self,
        config: AppConfig,
        db: Optional[ParkingDatabase] = None,
        vehicle_tracker: Optional[VehicleTracker] = None,
        plate_detector: Optional[PlateDetector] = None,
        ocr: Optional[PlateOCR] = None,
    ) -> None:
        self.config = config
        self.db = db or ParkingDatabase(config.database_path)
        self.snapshots_dir = Path(config.snapshots_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.vehicle_tracker = vehicle_tracker or VehicleTracker(
            model_path=config.detection.vehicle_model,
            tracker=config.detection.tracker,
            min_conf=config.detection.min_vehicle_conf,
        )
        self.plate_detector = plate_detector or PlateDetector(
            model_path=config.detection.plate_model,
            min_conf=config.detection.min_plate_conf,
            min_plate_width_px=config.detection.min_plate_width_px,
        )
        self.ocr = ocr or PlateOCR(
            engine=config.ocr.engine,
            digits_only=config.ocr.digits_only,
        )
        self.super_resolver = (
            PlateSuperResolver(
                model_path=config.preprocess.superres_model,
                trigger_below_width_px=config.preprocess.superres_trigger_below_px,
            )
            if config.preprocess.enable_superres
            else None
        )
        self.cooldown = PlateCooldownTracker(config.parking.debounce_cooldown_sec)
        self._tracks: Dict[int, TrackState] = {}

    def _save_snapshot(self, crop, camera_id: str, label: str) -> str:
        if crop is None or getattr(crop, "size", 0) == 0:
            return ""
        import cv2

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        safe_label = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in label) or "unknown"
        filename = f"{camera_id}_{stamp}_{safe_label}.jpg"
        path = self.snapshots_dir / filename
        cv2.imwrite(str(path), crop)
        return str(path.as_posix())

    def _finalize_valid_track(
        self,
        track: TrackState,
        camera: CameraConfig,
        plate_formatted: str,
        plate_raw: str,
        consensus_conf: float,
        now: float,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        track.finalized = True
        track.final_plate = plate_formatted

        if self.cooldown.is_on_cooldown(camera.id, plate_raw, now=now):
            track.final_status = "cooldown"
            return None, None

        self.cooldown.mark_logged(camera.id, plate_raw, now=now)
        latency_ms = int(round((now - track.first_seen) * 1000.0))
        snap_img = track.best_sr_crop if track.best_sr_crop is not None else track.best_crop
        snap_path = self._save_snapshot(snap_img, camera.id, plate_formatted)

        wl = self.db.check_whitelist(
            plate_raw,
            max_fuzzy_distance=self.config.parking.enable_fuzzy_whitelist_distance,
        )

        if wl.status == "authorized":
            track.final_status = "authorized"
            event = self.db.log_gate_event(
                plate_number=plate_formatted,
                camera_id=camera.id,
                direction=camera.direction,
                confidence=consensus_conf,
                authorized=True,
                matched_plate=wl.matched_plate,
                match_distance=0,
                shadow_mode=self.config.parking.shadow_mode,
                latency_ms=latency_ms,
                snapshot_path=snap_path,
            )
            return event, None

        if wl.status == "fuzzy_review":
            # Guide Step 5: never silently guess a 1-digit-off plate; ask the security guard
            track.final_status = "fuzzy_review"
            alert = self.db.create_guard_alert(
                raw_plate=plate_formatted,
                suggested_plate=wl.matched_plate,
                reason=f"1-digit difference from authorized plate ({wl.owner_name})",
                camera_id=camera.id,
                direction=camera.direction,
                confidence=consensus_conf,
                snapshot_path=snap_path,
            )
            return None, alert

        track.final_status = "unauthorized"
        event = self.db.log_gate_event(
            plate_number=plate_formatted,
            camera_id=camera.id,
            direction=camera.direction,
            confidence=consensus_conf,
            authorized=False,
            matched_plate=None,
            match_distance=None,
            shadow_mode=self.config.parking.shadow_mode,
            latency_ms=latency_ms,
            snapshot_path=snap_path,
        )
        alert = self.db.create_guard_alert(
            raw_plate=plate_formatted,
            suggested_plate=None,
            reason="Unauthorized / unrecognized vehicle",
            camera_id=camera.id,
            direction=camera.direction,
            confidence=consensus_conf,
            snapshot_path=snap_path,
        )
        return event, alert

    def _flush_expired_tracks(
        self,
        camera: CameraConfig,
        now: float,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        events: List[Dict[str, Any]] = []
        alerts: List[Dict[str, Any]] = []
        timeout = self.config.parking.track_timeout_sec
        expired_ids = [
            tid
            for tid, st in self._tracks.items()
            if (now - st.last_seen) > timeout
        ]

        for tid in expired_ids:
            st = self._tracks.pop(tid)
            if st.finalized:
                continue

            # Try voting with relaxed min_votes=2 before escalating to Guard Review
            voted = vote_track_plates(st.reads, min_votes=min(2, self.config.ocr.min_frame_votes))
            if voted is not None:
                plate, conf = voted
                if conf >= self.config.ocr.min_consensus_conf * 0.85:
                    ev, al = self._finalize_valid_track(st, camera, plate.formatted, plate.raw, conf, now)
                    if ev:
                        events.append(ev)
                    if al:
                        alerts.append(al)
                    continue

            # Car left lane without a confident valid DZ plate -> Guard Review card
            if st.best_crop is not None and st.raw_reads:
                best_raw, best_conf = max(st.raw_reads, key=lambda r: (len(r[0]), r[1]))
                snap_path = self._save_snapshot(st.best_crop, camera.id, best_raw or f"car_{tid}")
                alert = self.db.create_guard_alert(
                    raw_plate=best_raw or "UNREADABLE",
                    suggested_plate=None,
                    reason="Low-confidence, dirty, glare, or non-standard plate",
                    camera_id=camera.id,
                    direction=camera.direction,
                    confidence=best_conf,
                    snapshot_path=snap_path,
                )
                alerts.append(alert)

        return events, alerts

    def process_frame(
        self,
        frame,
        camera: CameraConfig,
        now: Optional[float] = None,
        draw_annotations: bool = True,
    ) -> FrameResult:
        """Process a single BGR video frame through all 5 stages."""
        import cv2

        t0 = time.perf_counter()
        ts = time.monotonic() if now is None else now
        annotated = frame.copy() if draw_annotations else frame

        if draw_annotations and camera.roi_polygon:
            draw_roi_overlay(annotated, camera.roi_polygon)

        vehicles = self.vehicle_tracker.track(
            frame,
            roi_polygon=camera.roi_polygon,
            include_outside_roi=False,
        )

        all_plate_dets: List[PlateDetection] = []
        new_events: List[Dict[str, Any]] = []
        new_alerts: List[Dict[str, Any]] = []

        for veh in vehicles:
            st = self._tracks.get(veh.track_id)
            if st is None:
                st = TrackState(track_id=veh.track_id, first_seen=ts, last_seen=ts)
                self._tracks[veh.track_id] = st
            else:
                st.last_seen = ts

            if not st.finalized:
                plate_dets = self.plate_detector.detect_in_vehicle(frame, veh.bbox)
                all_plate_dets.extend(plate_dets)

                for pdet in plate_dets:
                    px1, py1, px2, py2 = pdet.bbox
                    raw_crop = frame[py1:py2, px1:px2]
                    if raw_crop.size == 0:
                        continue

                    # Convert full-frame corners to crop-local coordinates if present
                    local_corners = None
                    if pdet.corners is not None:
                        local_corners = [(cx - px1, cy - py1) for cx, cy in pdet.corners]

                    processed, quality = preprocess_plate(
                        raw_crop,
                        corners=local_corners,
                        enable_deskew=self.config.preprocess.enable_deskew,
                        enable_clahe=self.config.preprocess.enable_clahe,
                        enable_superres=self.config.preprocess.enable_superres,
                        super_resolver=self.super_resolver,
                        min_width_px=self.config.detection.min_plate_width_px,
                        min_blur_variance=self.config.preprocess.min_blur_variance,
                        max_glare_ratio=self.config.preprocess.max_glare_ratio,
                    )

                    if quality.width_px > st.best_plate_width_px:
                        st.best_plate_width_px = quality.width_px

                    if not quality.is_usable:
                        continue

                    if len(st.raw_crops) < max(3, self.config.preprocess.multiframe_sr_frames + 1):
                        st.raw_crops.append(raw_crop.copy())

                    st.ocr_attempts += 1
                    ocr_read: OCRRead = self.ocr.read_plate(processed)
                    crop_score = (1.0 if ocr_read.is_valid_dz else 0.0) + ocr_read.confidence + (quality.width_px / 500.0)
                    if crop_score > st.best_crop_score:
                        st.best_crop_score = crop_score
                        st.best_crop = raw_crop.copy()
                        st.best_sr_crop = processed.copy()

                    if ocr_read.digits:
                        st.raw_reads.append((ocr_read.digits, ocr_read.confidence))
                    if ocr_read.is_valid_dz:
                        st.reads.append((ocr_read.digits, ocr_read.confidence))

                    # True Multi-Frame Super-Resolution (MFSR): align & fuse multiple frames
                    if (
                        self.config.preprocess.enable_multiframe_sr
                        and not st.mfsr_ran
                        and len(st.raw_crops) >= 3
                    ):
                        st.mfsr_ran = True
                        fused = fuse_multiframe_plates(
                            st.raw_crops,
                            max_frames=self.config.preprocess.multiframe_sr_frames,
                        )
                        if fused is not None:
                            if self.super_resolver is not None:
                                fused = self.super_resolver.upscale(fused)
                            if self.config.preprocess.enable_clahe:
                                fused = enhance_plate_clahe(fused)
                            mfsr_read = self.ocr.read_plate(fused)
                            if mfsr_read.digits:
                                st.raw_reads.append((mfsr_read.digits, min(1.0, mfsr_read.confidence * 1.15)))
                            if mfsr_read.is_valid_dz:
                                # MFSR combines multiple optical frames -> strong vote weight
                                st.reads.append((mfsr_read.digits, min(1.0, mfsr_read.confidence * 1.25)))
                                st.best_sr_crop = fused.copy()
                            elif st.best_sr_crop is None:
                                st.best_sr_crop = fused.copy()

                    # Check multi-frame consensus vote
                    voted = vote_track_plates(
                        st.reads,
                        min_votes=self.config.ocr.min_frame_votes,
                    )
                    if voted is not None:
                        plate, consensus_conf = voted
                        if consensus_conf >= self.config.ocr.min_consensus_conf:
                            ev, al = self._finalize_valid_track(
                                st,
                                camera,
                                plate.formatted,
                                plate.raw,
                                consensus_conf,
                                ts,
                            )
                            if ev:
                                new_events.append(ev)
                            if al:
                                new_alerts.append(al)
                            break

                    # Prevent stationary / parked cars in ROI from running OCR forever
                    if st.ocr_attempts >= 10:
                        st.finalized = True
                        st.final_status = "review"
                        if st.best_crop is not None and st.raw_reads:
                            best_raw, best_conf = max(st.raw_reads, key=lambda r: (len(r[0]), r[1]))
                            snap_img = st.best_sr_crop if st.best_sr_crop is not None else st.best_crop
                            snap_path = self._save_snapshot(snap_img, camera.id, best_raw or f"car_{veh.track_id}")
                            new_alerts.append(
                                self.db.create_guard_alert(
                                    raw_plate=best_raw or "UNREADABLE",
                                    suggested_plate=None,
                                    reason="Low-confidence, dirty, glare, or stationary vehicle",
                                    camera_id=camera.id,
                                    direction=camera.direction,
                                    confidence=best_conf,
                                    snapshot_path=snap_path,
                                )
                            )
                        break

            if draw_annotations:
                vx1, vy1, vx2, vy2 = veh.bbox
                box_color = (50, 220, 120) if st.final_status == "authorized" else (
                    (0, 170, 255) if st.final_status in ("fuzzy_review", "unauthorized") else (255, 190, 40)
                )
                cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), box_color, 2)
                label = f"Car #{veh.track_id}"
                if st.final_plate:
                    label += f" | {st.final_plate}"
                elif st.reads:
                    label += f" | votes:{len(st.reads)}/{self.config.ocr.min_frame_votes}"
                cv2.putText(
                    annotated,
                    label,
                    (vx1, max(20, vy1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    box_color,
                    2,
                    cv2.LINE_AA,
                )

        if draw_annotations:
            for pdet in all_plate_dets:
                px1, py1, px2, py2 = pdet.bbox
                cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 255, 255), 2)

        exp_events, exp_alerts = self._flush_expired_tracks(camera, ts)
        new_events.extend(exp_events)
        new_alerts.extend(exp_alerts)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if draw_annotations:
            mode_tag = "SHADOW" if self.config.parking.shadow_mode else "LIVE"
            hud = f"{camera.id} [{mode_tag}] | {elapsed_ms:.0f}ms | det:{self.plate_detector.mode}"
            cv2.putText(
                annotated,
                hud,
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (240, 240, 240),
                2,
                cv2.LINE_AA,
            )

        return FrameResult(
            annotated_frame=annotated,
            vehicles=vehicles,
            plate_detections=all_plate_dets,
            new_events=new_events,
            new_alerts=new_alerts,
            processing_ms=elapsed_ms,
        )

    def flush_all(self, camera: CameraConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Force-flush remaining tracks at end of an offline recording replay."""
        future = time.monotonic() + self.config.parking.track_timeout_sec + 10.0
        return self._flush_expired_tracks(camera, future)


class LiveCameraWorker:
    """Runs RTSPStreamReader + ANPRPipeline in a background thread for live API streaming."""

    def __init__(self, camera: CameraConfig, config: AppConfig, db: ParkingDatabase) -> None:
        self.camera = camera
        self.config = config
        self.db = db
        self.reader = RTSPStreamReader(
            source=camera.rtsp_url,
            camera_id=camera.id,
            target_fps=camera.target_fps,
        )
        self.pipeline = ANPRPipeline(config=config, db=db)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_raw = None
        self._latest_annotated = None
        self._last_processing_ms = 0.0
        self._last_error = ""

    def start(self) -> "LiveCameraWorker":
        self.reader.start()
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"anpr-worker-{self.camera.id}",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        self.reader.stop()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def update_roi(self, roi_polygon: List[Tuple[int, int]]) -> None:
        with self._lock:
            self.camera.roi_polygon = [(int(x), int(y)) for x, y in roi_polygon]

    def get_latest_frame(self, annotated: bool = True):
        with self._lock:
            frame = self._latest_annotated if annotated else self._latest_raw
            return None if frame is None else frame.copy()

    def status_dict(self) -> Dict[str, Any]:
        s = self.reader.stats
        with self._lock:
            roi = [[x, y] for x, y in self.camera.roi_polygon]
            proc_ms = self._last_processing_ms
            worker_err = self._last_error
        return {
            "camera_id": self.camera.id,
            "direction": self.camera.direction,
            "source": s.source,
            "connected": s.connected,
            "width": s.width,
            "height": s.height,
            "measured_fps": s.measured_fps,
            "target_fps": self.camera.target_fps,
            "frames_read": s.frames_read,
            "reconnects": s.reconnects,
            "frame_age_sec": s.frame_age_sec,
            "processing_ms": proc_ms,
            "plate_detector_mode": self.pipeline.plate_detector.mode,
            "superres_mode": self.pipeline.super_resolver.mode if self.pipeline.super_resolver else "off",
            "shadow_mode": self.config.parking.shadow_mode,
            "roi_polygon": roi,
            "last_error": worker_err or s.last_error,
        }

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            frame, _ = self.reader.read_latest(wait_new=True, timeout=1.0, respect_target_fps=True)
            if frame is None:
                continue
            try:
                with self._lock:
                    cam_snapshot = CameraConfig(
                        id=self.camera.id,
                        rtsp_url=self.camera.rtsp_url,
                        target_fps=self.camera.target_fps,
                        direction=self.camera.direction,
                        roi_polygon=list(self.camera.roi_polygon),
                    )
                with _INFERENCE_LOCK:
                    res = self.pipeline.process_frame(frame, cam_snapshot, draw_annotations=True)
                with self._lock:
                    self._latest_raw = frame
                    self._latest_annotated = res.annotated_frame
                    self._last_processing_ms = res.processing_ms
                    self._last_error = ""
            except Exception as exc:
                logger.exception("[%s] Pipeline processing error", self.camera.id)
                with self._lock:
                    self._latest_raw = frame
                    self._latest_annotated = frame
                    self._last_error = str(exc)
