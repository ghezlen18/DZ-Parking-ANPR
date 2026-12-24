"""Phase 1 Gate Camera Audit tool (Section 5 & Phase 1 of docs/GUIDE.md).

Connects to the configured camera (or --rtsp URL), measures live FPS, resolution,
night glare/brightness, detects vehicles & plates inside ROI, and reports whether
detected plates meet the >= 90 px width requirement.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

# Allow running directly as `python scripts/audit_camera.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.detection import PlateDetector, VehicleTracker
from src.ingestion import RTSPStreamReader, draw_roi_overlay, mask_rtsp_credentials
from src.preprocess import evaluate_plate_quality


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit parking gate IP camera for DZ-Parking-ANPR.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--camera", default=None, help="Camera ID from config.yaml (defaults to first)")
    parser.add_argument("--rtsp", default=None, help="Override RTSP/HTTP/video source URL")
    parser.add_argument("--duration", type=float, default=15.0, help="Audit duration in seconds")
    parser.add_argument("--no-models", action="store_true", help="Skip YOLO plate-width check (stream test only)")
    parser.add_argument("--out-dir", default="data/snapshots", help="Directory to save audit snapshots")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cam = None
    if args.camera:
        cam = next((c for c in cfg.cameras if c.id == args.camera), None)
    elif cfg.cameras:
        cam = cfg.cameras[0]

    source = args.rtsp or (cam.rtsp_url if cam else "")
    camera_id = cam.id if cam else "manual_cam"
    roi_polygon = cam.roi_polygon if cam else []

    if not source:
        print("ERROR: No camera RTSP URL configured. Set CAM_PARKING_ENTRY_RTSP_URL in .env or pass --rtsp.")
        return 1

    print(f"[Audit] Connecting to {camera_id}: {mask_rtsp_credentials(source)}")
    reader = RTSPStreamReader(source=source, camera_id=camera_id, target_fps=10).start()

    # Wait up to 8 seconds for first frame
    first_frame = None
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        frame, _ = reader.read_latest(wait_new=True, timeout=0.5, respect_target_fps=False)
        if frame is not None:
            first_frame = frame
            break

    if first_frame is None:
        print(f"FAIL: Could not receive any video frame from {mask_rtsp_credentials(source)}")
        print(f"      Last error: {reader.stats.last_error}")
        print("      Check: 1) Credentials & RTSP path in .env  2) Port 554 open  3) Camera RTSP enabled in web UI")
        reader.stop()
        return 2

    import cv2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = first_frame.shape[:2]
    print(f"[Audit] Connected! Resolution: {w}x{h} (source FPS={reader.stats.source_fps:.1f})")

    raw_snap = out_dir / f"{camera_id}_audit_raw.jpg"
    cv2.imwrite(str(raw_snap), first_frame)
    print(f"[Audit] Saved raw frame snapshot: {raw_snap}")

    tracker = None
    plate_det = None
    if not args.no_models:
        print("[Audit] Loading YOLO11n + PlateDetector for live pixel-width & glare check...")
        tracker = VehicleTracker(
            model_path=cfg.detection.vehicle_model,
            tracker=cfg.detection.tracker,
            min_conf=cfg.detection.min_vehicle_conf,
        )
        plate_det = PlateDetector(
            model_path=cfg.detection.plate_model,
            min_conf=cfg.detection.min_plate_conf,
            min_plate_width_px=cfg.detection.min_plate_width_px,
        )

    samples = 0
    vehicle_hits = 0
    plate_widths = []
    blur_vars = []
    glare_ratios = []
    brightness_vals = []
    best_annotated = first_frame.copy()
    if roi_polygon:
        draw_roi_overlay(best_annotated, roi_polygon)
    found_plate_frame = False

    t_end = time.monotonic() + args.duration
    print(f"[Audit] Sampling live stream for {args.duration:.0f}s...")
    while time.monotonic() < t_end:
        frame, _ = reader.read_latest(wait_new=True, timeout=1.0, respect_target_fps=True)
        if frame is None:
            continue
        samples += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness_vals.append(float(gray.mean()))

        annotated = frame.copy()
        if roi_polygon:
            draw_roi_overlay(annotated, roi_polygon)

        if tracker is not None and plate_det is not None:
            vehicles = tracker.track(frame, roi_polygon=roi_polygon, include_outside_roi=True)
            for v in vehicles:
                color = (0, 220, 120) if v.in_roi else (140, 140, 140)
                cv2.rectangle(annotated, (v.bbox[0], v.bbox[1]), (v.bbox[2], v.bbox[3]), color, 2)
                if not v.in_roi:
                    continue
                vehicle_hits += 1
                plates = plate_det.detect_in_vehicle(frame, v.bbox)
                for p in plates:
                    px1, py1, px2, py2 = p.bbox
                    crop = frame[py1:py2, px1:px2]
                    q = evaluate_plate_quality(crop, min_width_px=cfg.detection.min_plate_width_px)
                    plate_widths.append(q.width_px)
                    blur_vars.append(q.blur_variance)
                    glare_ratios.append(q.glare_ratio)
                    cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 255, 255), 2)
                    cv2.putText(
                        annotated,
                        f"{q.width_px}px blur:{q.blur_variance:.0f} glare:{q.glare_ratio:.0%}",
                        (px1, max(18, py1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    best_annotated = annotated
                    found_plate_frame = True
        if not found_plate_frame:
            best_annotated = annotated

    stats = reader.stats
    reader.stop()

    ann_snap = out_dir / f"{camera_id}_audit_annotated.jpg"
    cv2.imwrite(str(ann_snap), best_annotated)

    print("\n================ CAMERA AUDIT REPORT ================")
    print(f"Camera ID          : {camera_id}")
    print(f"Resolution         : {w}x{h}")
    print(f"Measured FPS       : {stats.measured_fps:.1f} FPS (frames sampled: {samples}, reconnects: {stats.reconnects})")
    if brightness_vals:
        avg_bright = sum(brightness_vals) / len(brightness_vals)
        lighting = "NIGHT / LOW-LIGHT" if avg_bright < 70 else ("BRIGHT DAY" if avg_bright > 165 else "NORMAL")
        print(f"Scene Brightness   : {avg_bright:.1f}/255 ({lighting})")
    print(f"ROI Polygon Points : {len(roi_polygon)} vertices")
    print(f"Annotated Snapshot : {ann_snap}")

    if plate_widths:
        max_w = max(plate_widths)
        avg_w = sum(plate_widths) / len(plate_widths)
        avg_blur = sum(blur_vars) / len(blur_vars)
        max_glare = max(glare_ratios)
        print(f"Vehicles in ROI    : {vehicle_hits} frame detections")
        print(f"Plate Width (px)   : avg={avg_w:.1f}px | max={max_w}px  (Guide target: >= 90px)")
        print(f"Plate Sharpness    : avg Laplacian var={avg_blur:.1f}  (target: >= 35)")
        print(f"Max Plate Glare    : {max_glare:.0%}  (target: < 85%)")
        if max_w < 90:
            print("WARN: Plates look smaller than 90px wide — zoom in camera or move closer to barrier.")
        else:
            print("PASS: Plate pixel width meets the >= 90px requirement!")
        if max_glare > 0.70:
            print("WARN: High plate glare detected — enable HLC (Highlight Compensation) and faster shutter (<= 1/500s).")
        if avg_blur < 40:
            print("WARN: Motion blur detected — increase shutter speed (<= 1/500s) in camera web UI.")
    else:
        print("NOTE: No vehicles crossed the ROI during the audit window. Re-run when a car enters or verify ROI polygon.")
    print("=====================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
