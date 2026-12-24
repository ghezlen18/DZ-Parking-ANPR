"""Phase 1 Gate Video Clip Recorder (for Week-1 offline replay & 300-500 photo fine-tuning set).

Saves segmented MP4 recordings from the configured IP camera into data/recordings/.
Supports continuous segmented recording or motion/vehicle-triggered recording.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.ingestion import RTSPStreamReader, mask_rtsp_credentials


def main() -> int:
    parser = argparse.ArgumentParser(description="Record gate camera clips into data/recordings/.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--camera", default=None, help="Camera ID from config.yaml")
    parser.add_argument("--rtsp", default=None, help="Override RTSP stream URL")
    parser.add_argument("--duration", type=float, default=60.0, help="Total recording seconds")
    parser.add_argument("--segment", type=float, default=60.0, help="Max seconds per MP4 segment")
    parser.add_argument("--fps", type=int, default=10, help="Output MP4 FPS")
    parser.add_argument("--out-dir", default="data/recordings", help="Destination folder")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cam = None
    if args.camera:
        cam = next((c for c in cfg.cameras if c.id == args.camera), None)
    elif cfg.cameras:
        cam = cfg.cameras[0]

    source = args.rtsp or (cam.rtsp_url if cam else "")
    camera_id = cam.id if cam else "manual_cam"
    if not source:
        print("ERROR: Set CAM_PARKING_ENTRY_RTSP_URL in .env or pass --rtsp.")
        return 1

    import cv2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Recorder] Connecting to {camera_id}: {mask_rtsp_credentials(source)}")
    reader = RTSPStreamReader(source=source, camera_id=camera_id, target_fps=args.fps).start()

    first_frame = None
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        frame, _ = reader.read_latest(wait_new=True, timeout=0.5, respect_target_fps=False)
        if frame is not None:
            first_frame = frame
            break

    if first_frame is None:
        print(f"FAIL: Could not read frames from {mask_rtsp_credentials(source)}")
        reader.stop()
        return 2

    h, w = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    def open_writer():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"{camera_id}_{stamp}.mp4"
        print(f"[Recorder] Writing segment: {out_path} ({w}x{h} @ {args.fps} FPS)")
        return cv2.VideoWriter(str(out_path), fourcc, float(args.fps), (w, h)), out_path

    writer, current_path = open_writer()
    start_t = time.monotonic()
    seg_start = start_t
    frames_written = 0

    try:
        while (time.monotonic() - start_t) < args.duration:
            frame, _ = reader.read_latest(wait_new=True, timeout=1.0, respect_target_fps=True)
            if frame is None:
                continue
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = cv2.resize(frame, (w, h))
            writer.write(frame)
            frames_written += 1

            if (time.monotonic() - seg_start) >= args.segment and (time.monotonic() - start_t) < args.duration:
                writer.release()
                writer, current_path = open_writer()
                seg_start = time.monotonic()
    except KeyboardInterrupt:
        print("\n[Recorder] Stopped by user.")
    finally:
        writer.release()
        reader.stop()

    print(f"[Recorder] Done! Wrote {frames_written} frames. Latest file: {current_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
