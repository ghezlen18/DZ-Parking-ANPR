from pathlib import Path

from src.config import load_config, save_camera_roi
from src.ingestion.roi import bbox_in_roi, point_in_polygon, scale_polygon
from src.ingestion.rtsp_reader import mask_rtsp_credentials


def test_point_and_bbox_in_roi_polygon():
    lane = [(100, 200), (500, 200), (600, 600), (50, 600)]
    assert point_in_polygon((300, 400), lane) is True
    assert point_in_polygon((10, 10), lane) is False

    # Car bottom-center inside gate lane
    assert bbox_in_roi((220, 150, 380, 450), lane, anchor="bottom_center") is True
    # Street car passing above the lane
    assert bbox_in_roi((220, 50, 380, 180), lane, anchor="bottom_center") is False
    # Empty polygon means unrestricted
    assert bbox_in_roi((10, 10, 40, 40), []) is True


def test_scale_polygon_and_mask_credentials():
    scaled = scale_polygon([(100, 200), (500, 400)], (1000, 500), (2000, 1000))
    assert scaled == [(200, 400), (1000, 800)]

    masked = mask_rtsp_credentials("rtsp://admin:supersecret@192.0.2.10:554/stream1")
    assert masked == "rtsp://***:***@192.0.2.10:554/stream1"
    assert "supersecret" not in masked


def test_load_config_and_save_roi_preserves_env_placeholder(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CAM_TEST_URL=rtsp://user:pass@192.0.2.10:554/stream1\n"
        "DATABASE_URL=sqlite:///./data/test.db\n",
        encoding="utf-8",
    )
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "cameras:\n"
        "  - id: entry_01\n"
        "    rtsp_url: '${CAM_TEST_URL}'\n"
        "    target_fps: 10\n"
        "    direction: entry\n"
        "    roi_polygon: [[10, 20], [100, 20], [100, 200], [10, 200]]\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("CAM_TEST_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    cfg = load_config(cfg_file, env_file)
    assert len(cfg.cameras) == 1
    assert cfg.cameras[0].rtsp_url == "rtsp://user:pass@192.0.2.10:554/stream1"

    new_roi = [(50, 60), (400, 60), (450, 500), (20, 500)]
    save_camera_roi("entry_01", new_roi, cfg_file)

    raw_text = cfg_file.read_text(encoding="utf-8")
    assert "${CAM_TEST_URL}" in raw_text
    assert "pass@" not in raw_text

    reloaded = load_config(cfg_file, env_file)
    assert reloaded.cameras[0].roi_polygon == new_roi
