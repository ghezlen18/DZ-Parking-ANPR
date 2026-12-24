"""Extract vehicle & plate crop images from recorded gate MP4 clips into data/plates_dataset/.

Helps build the 300-500 real Algerian gate photo dataset recommended in docs/GUIDE.md
for a 15-minute YOLO11n-Plate fine-tune on Kaggle/Colab.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.detection import PlateDetector, VehicleTracker


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract vehicle & plate crops from recorded gate clips.")
    parser.add_argument("videos", nargs="+", help="One or more MP4 video files")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--out-dir", default="data/plates_dataset/raw_crops")
    parser.add_argument("--stride", type=int, default=5, help="Sample every Nth frame")
    parser.add_argument("--max-per-track", type=int, default=5, help="Max saved crops per tracked car")
    args = parser.parse_args()

    import cv2

    cfg = load_config(args.config)
    roi = cfg.cameras[0].roi_polygon if cfg.cameras else []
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

    out_dir = Path(args.out_dir)
    veh_dir = out_dir / "vehicles"
    plate_dir = out_dir / "plates"
    veh_dir.mkdir(parents=True, exist_ok=True)
    plate_dir.mkdir(parents=True, exist_ok=True)

    saved_vehicles = 0
    saved_plates = 0

    for video_arg in args.videos:
        vpath = Path(video_arg)
        if not vpath.exists():
            print(f"SKIP (not found): {vpath}")
            continue

        cap = cv2.VideoCapture(str(vpath))
        per_track_counts = {}
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            if frame_idx % max(1, args.stride) != 0:
                continue

            vehicles = tracker.track(frame, roi_polygon=roi, include_outside_roi=False)
            for v in vehicles:
                cnt = per_track_counts.get(v.track_id, 0)
                if cnt >= args.max_per_track:
                    continue
                per_track_counts[v.track_id] = cnt + 1

                vx1, vy1, vx2, vy2 = v.bbox
                vcrop = frame[vy1:vy2, vx1:vx2]
                if vcrop.size > 0:
                    cv2.imwrite(str(veh_dir / f"{vpath.stem}_f{frame_idx}_id{v.track_id}.jpg"), vcrop)
                    saved_vehicles += 1

                for pidx, p in enumerate(plate_det.detect_in_vehicle(frame, v.bbox, max_candidates=1)):
                    px1, py1, px2, py2 = p.bbox
                    pcrop = frame[py1:py2, px1:px2]
                    if pcrop.size > 0:
                        cv2.imwrite(
                            str(plate_dir / f"{vpath.stem}_f{frame_idx}_id{v.track_id}_p{pidx}.jpg"),
                            pcrop,
                        )
                        saved_plates += 1
        cap.release()

    print(f"[Dataset] Saved {saved_vehicles} vehicle crops -> {veh_dir}")
    print(f"[Dataset] Saved {saved_plates} plate crops   -> {plate_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
