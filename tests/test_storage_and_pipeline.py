import pytest

from src.config import AppConfig, CameraConfig, OCRConfig, ParkingConfig
from src.detection.plate_detector import PlateDetection
from src.detection.vehicle_tracker import TrackedVehicle
from src.ocr.plate_ocr import OCRRead
from src.pipeline import ANPRPipeline, PlateCooldownTracker
from src.storage.database import ParkingDatabase, levenshtein_distance


def test_whitelist_exact_fuzzy_and_guard_alert_confirmation(tmp_path):
    db = ParkingDatabase(tmp_path / "test_parking.db")
    try:
        added = db.add_authorized_vehicle("123456 122 25", "Karim M.", "Peugeot 208")
        assert added["plate_number"] == "123456-122-25"

        # Exact match
        m_exact = db.check_whitelist("123456-122-25", max_fuzzy_distance=1)
        assert m_exact.status == "authorized"
        assert m_exact.distance == 0

        # 1-digit glare error -> fuzzy_review (never auto-authorized!)
        assert levenshtein_distance("12345612225", "12345812225") == 1
        m_fuzzy = db.check_whitelist("123458-122-25", max_fuzzy_distance=1)
        assert m_fuzzy.status == "fuzzy_review"
        assert m_fuzzy.matched_plate == "123456-122-25"
        assert m_fuzzy.distance == 1

        # Completely unknown vehicle
        m_unauth = db.check_whitelist("998877-119-16", max_fuzzy_distance=1)
        assert m_unauth.status == "unauthorized"

        # Guard alert -> 1-click confirm logs to gate_events
        alert = db.create_guard_alert(
            raw_plate="123458-122-25",
            suggested_plate="123456-122-25",
            reason="1-digit difference",
            camera_id="parking_entry_gate_01",
            direction="entry",
            confidence=0.88,
        )
        res = db.confirm_guard_alert(alert["id"], resolved_plate="123456-122-25")
        assert res is not None
        assert res["resolved_plate"] == "123456-122-25"
        assert res["gate_event"]["authorized"] == 1
        assert len(db.list_guard_alerts(status="pending")) == 0
        assert len(db.list_gate_events()) == 1
    finally:
        db.close()


def test_plate_cooldown_tracker():
    tracker = PlateCooldownTracker(cooldown_sec=60.0)
    assert tracker.is_on_cooldown("cam1", "12345612225", now=100.0) is False
    tracker.mark_logged("cam1", "12345612225", now=100.0)
    assert tracker.is_on_cooldown("cam1", "12345612225", now=130.0) is True
    assert tracker.is_on_cooldown("cam1", "12345612225", now=161.0) is False


def test_pipeline_multi_frame_voting_and_cooldown(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    class StubTracker:
        def track(self, frame, roi_polygon=(), include_outside_roi=False):
            return [TrackedVehicle(track_id=7, bbox=(100, 100, 500, 420), confidence=0.92, class_name="car")]

    class StubPlateDetector:
        mode = "stub"

        def detect_in_vehicle(self, frame, vehicle_bbox, max_candidates=2):
            return [PlateDetection(bbox=(200, 320, 420, 370), confidence=0.90, backend="stub")]

    class StubOCR:
        def __init__(self):
            self.seq = [
                ("123456 122 25", 0.94),
                ("123458 122 25", 0.70),  # single-frame glare glitch
                ("123456 122 25", 0.95),
            ]
            self.idx = 0

        def read_plate(self, crop):
            raw, conf = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            digits = raw.replace(" ", "")
            return OCRRead(raw_text=raw, digits=digits, confidence=conf, is_valid_dz=True, formatted="123456-122-25")

    db = ParkingDatabase(tmp_path / "pipeline.db")
    db.add_authorized_vehicle("123456-122-25", "Salim K.", "Hyundai i10")

    cam = CameraConfig(id="entry_01", rtsp_url="dummy", roi_polygon=[(50, 50), (600, 50), (600, 460), (50, 460)])
    cfg = AppConfig(
        cameras=[cam],
        ocr=OCRConfig(min_frame_votes=3, min_consensus_conf=0.80),
        parking=ParkingConfig(debounce_cooldown_sec=60, shadow_mode=True),
        database_path=str(tmp_path / "pipeline.db"),
        snapshots_dir=str(tmp_path / "snapshots"),
    )

    # Create a sharp synthetic frame with dark text on light plate strip so quality filter passes
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    cv2.rectangle(frame, (200, 320), (420, 370), (235, 235, 235), -1)
    cv2.putText(frame, "123456 122 25", (206, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)

    pipeline = ANPRPipeline(
        config=cfg,
        db=db,
        vehicle_tracker=StubTracker(),
        plate_detector=StubPlateDetector(),
        ocr=StubOCR(),
    )

    events = []
    for i in range(4):
        res = pipeline.process_frame(frame, cam, now=10.0 + i * 0.2, draw_annotations=True)
        events.extend(res.new_events)

    assert len(events) == 1
    assert events[0]["plate_number"] == "123456-122-25"
    assert events[0]["authorized"] == 1
    assert events[0]["snapshot_path"] != ""
    db.close()


def test_multiframe_fusion_and_superres_fallback():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from src.preprocess.superres import PlateSuperResolver, fuse_multiframe_plates

    base = np.full((24, 96, 3), 235, dtype=np.uint8)
    cv2.putText(base, "123456 122 25", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1)
    # Create 3 slightly shifted noisy frames simulating a moving distant car
    frames = [base]
    for dx in (1, -1):
        M = np.float32([[1, 0, dx * 0.5], [0, 1, 0]])
        frames.append(cv2.warpAffine(base, M, (96, 24), borderMode=cv2.BORDER_REPLICATE))

    fused = fuse_multiframe_plates(frames, max_frames=3, upscale_factor=2.5)
    assert fused is not None
    assert fused.shape[1] >= 120

    sr = PlateSuperResolver(model_path="models/nonexistent_test_sr.onnx")
    assert sr.mode == "lanczos"
    up = sr.upscale(base)
    assert up.shape[1] > base.shape[1]
