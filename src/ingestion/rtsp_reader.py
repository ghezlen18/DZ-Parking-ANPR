"""Auto-reconnecting RTSP / video stream reader that always serves the newest frame."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import threading
import time
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class StreamStats:
    camera_id: str
    source: str
    connected: bool = False
    width: int = 0
    height: int = 0
    source_fps: float = 0.0
    measured_fps: float = 0.0
    frames_read: int = 0
    reconnects: int = 0
    last_frame_ts: float = 0.0
    last_error: str = ""

    @property
    def frame_age_sec(self) -> float:
        if self.last_frame_ts <= 0:
            return -1.0
        return round(max(0.0, time.time() - self.last_frame_ts), 3)


def mask_rtsp_credentials(url: str) -> str:
    """Hide username:password in RTSP/HTTP URLs before logging or returning over API."""
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    if "@" not in rest:
        return url
    _, host_part = rest.rsplit("@", 1)
    return f"{scheme}://***:***@{host_part}"


class RTSPStreamReader:
    """Background thread reader for live RTSP/HTTP cameras with automatic reconnect.

    Continuously drains OpenCV's internal buffer so consumers always receive the
    most recent frame (no growing latency queue on CPU setups).
    """

    def __init__(
        self,
        source: str,
        camera_id: str = "cam_01",
        target_fps: int = 10,
        reconnect_initial_sec: float = 1.5,
        reconnect_max_sec: float = 15.0,
        use_tcp: bool = True,
    ) -> None:
        self.source = source
        self.camera_id = camera_id
        self.target_fps = max(1, int(target_fps))
        self.reconnect_initial_sec = reconnect_initial_sec
        self.reconnect_max_sec = reconnect_max_sec
        self.use_tcp = use_tcp

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_frame = None
        self._latest_frame_id = 0
        self._last_consumed_id = 0
        self._last_read_return_ts = 0.0

        self.stats = StreamStats(
            camera_id=camera_id,
            source=mask_rtsp_credentials(source),
        )

    def start(self) -> "RTSPStreamReader":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"rtsp-reader-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def read_latest(
        self,
        wait_new: bool = False,
        timeout: float = 1.0,
        respect_target_fps: bool = True,
    ) -> Tuple[Optional[object], float]:
        """Return ``(frame_copy, timestamp)`` for the newest available frame."""
        if respect_target_fps and self.target_fps > 0:
            min_interval = 1.0 / float(self.target_fps)
            elapsed = time.monotonic() - self._last_read_return_ts
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)

        deadline = time.monotonic() + timeout
        while not self._stop_event.is_set():
            with self._lock:
                has_frame = self._latest_frame is not None
                is_new = self._latest_frame_id > self._last_consumed_id
                if has_frame and (not wait_new or is_new):
                    self._last_consumed_id = self._latest_frame_id
                    frame = self._latest_frame.copy()
                    ts = self.stats.last_frame_ts
                    self._last_read_return_ts = time.monotonic()
                    return frame, ts
            if not wait_new or time.monotonic() >= deadline:
                return None, 0.0
            time.sleep(0.01)
        return None, 0.0

    def _open_capture(self):
        import cv2

        if self.use_tcp and self.source.lower().startswith("rtsp://"):
            # TCP transport avoids UDP packet-loss artifacts on CCTV LANs
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"

        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.source)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _capture_loop(self) -> None:
        backoff = self.reconnect_initial_sec
        fps_window_start = time.monotonic()
        fps_window_frames = 0

        while not self._stop_event.is_set():
            cap = self._open_capture()
            if not cap.isOpened():
                self.stats.connected = False
                self.stats.last_error = f"Unable to open stream {self.stats.source}"
                logger.warning("[%s] %s; retrying in %.1fs", self.camera_id, self.stats.last_error, backoff)
                self._stop_event.wait(backoff)
                backoff = min(self.reconnect_max_sec, backoff * 1.5)
                self.stats.reconnects += 1
                continue

            self.stats.connected = True
            self.stats.last_error = ""
            self.stats.width = int(cap.get(3))   # CAP_PROP_FRAME_WIDTH
            self.stats.height = int(cap.get(4))  # CAP_PROP_FRAME_HEIGHT
            self.stats.source_fps = float(cap.get(5) or 0.0)  # CAP_PROP_FPS
            backoff = self.reconnect_initial_sec
            logger.info(
                "[%s] Stream connected (%dx%d @ %.1f FPS)",
                self.camera_id,
                self.stats.width,
                self.stats.height,
                self.stats.source_fps,
            )

            consecutive_failures = 0
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 15:
                        self.stats.connected = False
                        self.stats.last_error = "Stream frame read failed; reconnecting"
                        logger.warning("[%s] %s", self.camera_id, self.stats.last_error)
                        break
                    time.sleep(0.02)
                    continue

                consecutive_failures = 0
                now = time.time()
                with self._lock:
                    self._latest_frame = frame
                    self._latest_frame_id += 1
                    self.stats.frames_read += 1
                    self.stats.last_frame_ts = now
                    if self.stats.width == 0:
                        self.stats.height, self.stats.width = frame.shape[:2]

                fps_window_frames += 1
                elapsed = time.monotonic() - fps_window_start
                if elapsed >= 2.0:
                    self.stats.measured_fps = round(fps_window_frames / elapsed, 2)
                    fps_window_frames = 0
                    fps_window_start = time.monotonic()

            cap.release()
            if not self._stop_event.is_set():
                self.stats.reconnects += 1
                self._stop_event.wait(backoff)
                backoff = min(self.reconnect_max_sec, backoff * 1.5)

    def __enter__(self) -> "RTSPStreamReader":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
