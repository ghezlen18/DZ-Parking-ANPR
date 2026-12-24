"""FastAPI backend for live gate monitoring, ROI calibration, whitelist CRUD, and guard review."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from src.config import AppConfig, load_config, save_camera_roi
from src.pipeline import LiveCameraWorker
from src.storage import ParkingDatabase

STATIC_DIR = Path(__file__).resolve().parent / "static"


class WhitelistCreate(BaseModel):
    plate_number: str = Field(..., min_length=5, examples=["123456-122-25"])
    owner_name: str = Field(..., min_length=1, examples=["Ahmed Benali"])
    vehicle_description: str = Field("", examples=["White Renault Symbol"])
    active: bool = True


class ROIUpdate(BaseModel):
    roi_polygon: List[List[int]] = Field(..., min_length=3)


class AlertConfirmRequest(BaseModel):
    resolved_plate: Optional[str] = None


class RuntimeState:
    def __init__(self) -> None:
        self.config: Optional[AppConfig] = None
        self.db: Optional[ParkingDatabase] = None
        self.workers: Dict[str, LiveCameraWorker] = {}

    def start(self, config_path: Optional[str] = None, start_cameras: bool = True) -> None:
        cfg_path = config_path or os.environ.get("DZ_ANPR_CONFIG", "configs/config.yaml")
        self.config = load_config(cfg_path)
        self.db = ParkingDatabase(self.config.database_path)
        self.workers = {}
        if start_cameras:
            for cam in self.config.cameras:
                worker = LiveCameraWorker(camera=cam, config=self.config, db=self.db)
                worker.start()
                self.workers[cam.id] = worker

    def stop(self) -> None:
        for worker in self.workers.values():
            worker.stop()
        self.workers.clear()
        if self.db is not None:
            self.db.close()
            self.db = None


state = RuntimeState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_cams = os.environ.get("DZ_ANPR_DISABLE_CAMERAS", "0") != "1"
    state.start(start_cameras=start_cams)
    try:
        yield
    finally:
        state.stop()


app = FastAPI(
    title="DZ-Parking-ANPR Guard Dashboard",
    version="0.1.0",
    lifespan=lifespan,
)


def _require_db() -> ParkingDatabase:
    if state.db is None:
        raise HTTPException(status_code=503, detail="Database not initialized")
    return state.db


@app.get("/", response_class=HTMLResponse)
def dashboard_home():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>DZ-Parking-ANPR API Running</h1>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "shadow_mode": state.config.parking.shadow_mode if state.config else True,
        "cameras": [w.status_dict() for w in state.workers.values()],
    }


@app.get("/api/cameras")
def list_cameras() -> List[Dict[str, Any]]:
    return [w.status_dict() for w in state.workers.values()]


@app.get("/api/cameras/{camera_id}/snapshot")
def camera_snapshot(camera_id: str, annotated: bool = True):
    worker = state.workers.get(camera_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")
    frame = worker.get_latest_frame(annotated=annotated)
    if frame is None:
        raise HTTPException(status_code=503, detail="No video frame received yet from camera")

    import cv2

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode JPEG snapshot")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/api/cameras/{camera_id}/stream")
def camera_mjpeg_stream(camera_id: str, annotated: bool = True, max_width: int = 960):
    worker = state.workers.get(camera_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")

    import cv2

    def frame_generator():
        while True:
            frame = worker.get_latest_frame(annotated=annotated)
            if frame is not None:
                h, w = frame.shape[:2]
                if max_width > 0 and w > max_width:
                    scale = max_width / float(w)
                    frame = cv2.resize(frame, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                    )
            time.sleep(0.18)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.put("/api/cameras/{camera_id}/roi")
def update_camera_roi(camera_id: str, payload: ROIUpdate) -> Dict[str, Any]:
    worker = state.workers.get(camera_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")

    polygon = [(int(pt[0]), int(pt[1])) for pt in payload.roi_polygon]
    worker.update_roi(polygon)
    if state.config and state.config.config_path:
        save_camera_roi(camera_id, polygon, config_path=state.config.config_path)
    return {"camera_id": camera_id, "roi_polygon": [[x, y] for x, y in polygon], "saved": True}


# ── Whitelist CRUD ──────────────────────────────────────────────────────────────


@app.get("/api/whitelist")
def list_whitelist() -> List[Dict[str, Any]]:
    return _require_db().list_authorized_vehicles()


@app.post("/api/whitelist")
def create_whitelist_entry(payload: WhitelistCreate) -> Dict[str, Any]:
    try:
        return _require_db().add_authorized_vehicle(
            plate_number=payload.plate_number,
            owner_name=payload.owner_name,
            vehicle_description=payload.vehicle_description,
            active=payload.active,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/whitelist/{vehicle_id}")
def delete_whitelist_entry(vehicle_id: int) -> Dict[str, Any]:
    deleted = _require_db().remove_authorized_vehicle(vehicle_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    return {"deleted": True, "id": vehicle_id}


# ── Gate Events & Guard Review Alerts ───────────────────────────────────────────


@app.get("/api/events")
def list_events(limit: int = 50) -> List[Dict[str, Any]]:
    return _require_db().list_gate_events(limit=limit)


@app.get("/api/alerts")
def list_alerts(status: Optional[str] = "pending", limit: int = 50) -> List[Dict[str, Any]]:
    return _require_db().list_guard_alerts(status=status, limit=limit)


@app.post("/api/alerts/{alert_id}/confirm")
def confirm_alert(alert_id: int, payload: AlertConfirmRequest) -> Dict[str, Any]:
    shadow = state.config.parking.shadow_mode if state.config else True
    result = _require_db().confirm_guard_alert(
        alert_id=alert_id,
        resolved_plate=payload.resolved_plate,
        shadow_mode=shadow,
    )
    if result is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    return result


@app.post("/api/alerts/{alert_id}/dismiss")
def dismiss_alert(alert_id: int) -> Dict[str, Any]:
    ok = _require_db().dismiss_guard_alert(alert_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"dismissed": True, "id": alert_id}


@app.get("/api/snapshots/{filename}")
def get_snapshot_image(filename: str):
    safe_name = Path(filename).name
    snap_dir = Path(state.config.snapshots_dir if state.config else "data/snapshots").resolve()
    target = (snap_dir / safe_name).resolve()
    if snap_dir not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(target, media_type="image/jpeg")
