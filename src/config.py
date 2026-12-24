"""Configuration loader with .env support and ${ENV_VAR} substitution."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Any, List, Optional, Tuple

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - lightweight CI environment
    load_dotenv = None

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass
class CameraConfig:
    id: str
    rtsp_url: str
    target_fps: int = 10
    direction: str = "entry"
    roi_polygon: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class DetectionConfig:
    vehicle_model: str = "yolo11n.pt"
    plate_model: str = "models/yolo11n_dz_plate.pt"
    tracker: str = "bytetrack.yaml"
    min_vehicle_conf: float = 0.45
    min_plate_conf: float = 0.50
    min_plate_width_px: int = 85


@dataclass
class PreprocessConfig:
    enable_deskew: bool = True
    enable_clahe: bool = True
    enable_superres: bool = True
    superres_model: str = "models/realesr-general-x4v3.onnx"
    superres_trigger_below_px: int = 240
    enable_multiframe_sr: bool = True
    multiframe_sr_frames: int = 5
    min_blur_variance: float = 20.0
    max_glare_ratio: float = 0.88


@dataclass
class OCRConfig:
    engine: str = "rapidocr"
    digits_only: bool = True
    min_frame_votes: int = 3
    min_consensus_conf: float = 0.80


@dataclass
class ParkingConfig:
    valid_wilaya_min: int = 1
    valid_wilaya_max: int = 58
    enable_fuzzy_whitelist_distance: int = 1
    debounce_cooldown_sec: int = 60
    shadow_mode: bool = True
    track_timeout_sec: float = 4.0


@dataclass
class AppConfig:
    cameras: List[CameraConfig]
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    parking: ParkingConfig = field(default_factory=ParkingConfig)
    database_path: str = "data/parking_anpr.db"
    snapshots_dir: str = "data/snapshots"
    recordings_dir: str = "data/recordings"
    config_path: Optional[str] = None


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


def _sqlite_path_from_url(database_url: str) -> str:
    prefix = "sqlite:///"
    if database_url.startswith(prefix):
        return database_url[len(prefix):]
    return database_url


def load_config(
    config_path: str | Path = "configs/config.yaml",
    env_path: str | Path = ".env",
) -> AppConfig:
    """Load YAML configuration and resolve ${ENV_VAR} placeholders from .env / environment."""
    env_file = Path(env_path)
    if env_file.exists():
        if load_dotenv is not None:
            load_dotenv(env_file, override=False)
        else:
            for line in env_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, val = stripped.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

    cfg_file = Path(config_path)
    if not cfg_file.exists():
        fallback = Path("configs/config.example.yaml")
        if fallback.exists():
            cfg_file = fallback
        else:
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    expanded = _expand_env(raw)

    cameras: List[CameraConfig] = []
    for cam in expanded.get("cameras", []):
        rtsp_url = str(cam.get("rtsp_url", "")).strip()
        if not rtsp_url:
            continue
        polygon = [(int(pt[0]), int(pt[1])) for pt in cam.get("roi_polygon", [])]
        cameras.append(
            CameraConfig(
                id=str(cam["id"]),
                rtsp_url=rtsp_url,
                target_fps=int(cam.get("target_fps", 10)),
                direction=str(cam.get("direction", "entry")),
                roi_polygon=polygon,
            )
        )

    det_raw = expanded.get("detection", {})
    detection = DetectionConfig(
        vehicle_model=str(det_raw.get("vehicle_model", "yolo11n.pt")),
        plate_model=str(det_raw.get("plate_model", "models/yolo11n_dz_plate.pt")),
        tracker=str(det_raw.get("tracker", "bytetrack.yaml")),
        min_vehicle_conf=float(det_raw.get("min_vehicle_conf", 0.45)),
        min_plate_conf=float(det_raw.get("min_plate_conf", 0.50)),
        min_plate_width_px=int(det_raw.get("min_plate_width_px", 85)),
    )

    pre_raw = expanded.get("preprocess", {})
    preprocess = PreprocessConfig(
        enable_deskew=bool(pre_raw.get("enable_deskew", True)),
        enable_clahe=bool(pre_raw.get("enable_clahe", True)),
        enable_superres=bool(pre_raw.get("enable_superres", True)),
        superres_model=str(pre_raw.get("superres_model", "models/realesr-general-x4v3.onnx")),
        superres_trigger_below_px=int(pre_raw.get("superres_trigger_below_px", 240)),
        enable_multiframe_sr=bool(pre_raw.get("enable_multiframe_sr", True)),
        multiframe_sr_frames=int(pre_raw.get("multiframe_sr_frames", 5)),
        min_blur_variance=float(pre_raw.get("min_blur_variance", 20.0)),
        max_glare_ratio=float(pre_raw.get("max_glare_ratio", 0.88)),
    )

    ocr_raw = expanded.get("ocr", {})
    ocr = OCRConfig(
        engine=str(ocr_raw.get("engine", "rapidocr")),
        digits_only=bool(ocr_raw.get("digits_only", True)),
        min_frame_votes=int(ocr_raw.get("min_frame_votes", 3)),
        min_consensus_conf=float(ocr_raw.get("min_consensus_conf", 0.80)),
    )

    park_raw = expanded.get("parking", {})
    parking = ParkingConfig(
        valid_wilaya_min=int(park_raw.get("valid_wilaya_min", 1)),
        valid_wilaya_max=int(park_raw.get("valid_wilaya_max", 58)),
        enable_fuzzy_whitelist_distance=int(park_raw.get("enable_fuzzy_whitelist_distance", 1)),
        debounce_cooldown_sec=int(park_raw.get("debounce_cooldown_sec", 60)),
        shadow_mode=bool(park_raw.get("shadow_mode", True)),
        track_timeout_sec=float(park_raw.get("track_timeout_sec", 4.0)),
    )

    db_url = os.environ.get("DATABASE_URL", "sqlite:///./data/parking_anpr.db")
    return AppConfig(
        cameras=cameras,
        detection=detection,
        preprocess=preprocess,
        ocr=ocr,
        parking=parking,
        database_path=_sqlite_path_from_url(db_url),
        config_path=str(cfg_file),
    )


def save_camera_roi(
    camera_id: str,
    roi_polygon: List[Tuple[int, int]],
    config_path: str | Path = "configs/config.yaml",
) -> None:
    """Persist an updated ROI polygon for a camera in the YAML config without touching ${ENV_VAR}."""
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    updated = False
    for cam in raw.get("cameras", []):
        if cam.get("id") == camera_id:
            cam["roi_polygon"] = [[int(x), int(y)] for x, y in roi_polygon]
            updated = True
            break

    if not updated:
        raise KeyError(f"Camera '{camera_id}' not found in {config_path}")

    cfg_file.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
