"""Offline clip replay & evaluation runner (Week-1 Offline Test from docs/GUIDE.md).

Replays a recorded MP4 clip through the full ANPRPipeline, prints all detected plates,
latencies, and alerts, and optionally exports an annotated review video.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CameraConfig, load_config
from src.pipeline import ANPRPipeline
from src.storage import ParkingDatabase


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay a recorded gate video through DZ-Parking-ANPR.")
    parser.add_argument("video", help="Path to MP4/AVI video file")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--camera", default=None, help="Camera ID whose ROI polygon to apply")
    parser.add_argument("--no-roi", action="store_true", help="Disable ROI polygon filtering")
    parser.add_argument("--stride", type=int, default=2, help="Process every Nth frame (default 2)")
    parser.add_argument("--save-annotated", default=None, help="Optional output annotated MP4 path")
    parser.add_argument("--db", default=None, help="Override SQLite DB path (use :memory: for dry run)")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"ERROR: Video file not found: {video_path}")
        return 1

    import cv2

    cfg = load_config(args.config)
    base_cam = None
    if args.camera:
        base_cam = next((c for c in cfg.cameras if c.id == args.camera), None)
    elif cfg.cameras:
        base_cam = cfg.cameras[0]

    cam = CameraConfig(
        id=base_cam.id if base_cam else "offline_replay",
        rtsp_url=str(video_path),
        target_fps=base_cam.target_fps if base_cam else 10,
        direction=base_cam.direction if base_cam else "entry",
        roi_polygon=[] if args.no_roi else (base_cam.roi_polygon if base_cam else []),
    )

    db = ParkingDatabase(args.db or cfg.database_path)
    pipeline = ANPRPipeline(config=cfg, db=db)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        return 2

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if args.save_annotated:
        out_path = Path(args.save_annotated)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_fps = max(1.0, src_fps / max(1, args.stride))
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))

    frame_idx = 0
    processed = 0
    all_events = []
    all_alerts = []
    latencies = []
    t_start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame_idx += 1
        if frame_idx % max(1, args.stride) != 0:
            continue

        sim_time = frame_idx / max(1.0, src_fps)
        res = pipeline.process_frame(frame, cam, now=sim_time, draw_annotations=(writer is not None))
        processed += 1
        latencies.append(res.processing_ms)
        all_events.extend(res.new_events)
        all_alerts.extend(res.new_alerts)
        if writer is not None:
            writer.write(res.annotated_frame)

    exp_events, exp_alerts = pipeline.flush_all(cam)
    all_events.extend(exp_events)
    all_alerts.extend(exp_alerts)

    cap.release()
    if writer is not None:
        writer.release()

    total_sec = time.perf_counter() - t_start
    avg_ms = sum(latencies) / max(1, len(latencies))

    print("\n================ OFFLINE REPLAY SUMMARY ================")
    print(f"Video              : {video_path} ({w}x{h} @ {src_fps:.1f} FPS)")
    print(f"Frames Processed   : {processed}/{frame_idx} in {total_sec:.1f}s (avg {avg_ms:.1f} ms/frame)")
    print(f"Gate Events Logged : {len(all_events)}")
    for ev in all_events:
        tag = "AUTHORIZED" if ev["authorized"] else "UNAUTHORIZED"
        print(f"  - [{tag}] {ev['plate_number']} (conf={ev['confidence']:.2f}, latency={ev['latency_ms']}ms)")
    print(f"Guard Alerts Raised: {len(all_alerts)}")
    for al in all_alerts:
        print(f"  - [ALERT #{al['id']}] raw={al['raw_plate']} suggested={al['suggested_plate']} ({al['reason']})")
    print("========================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
