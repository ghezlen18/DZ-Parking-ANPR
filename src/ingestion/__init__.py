"""Video ingestion & gate lane ROI filtering."""

from src.ingestion.roi import bbox_in_roi, draw_roi_overlay, point_in_polygon, scale_polygon
from src.ingestion.rtsp_reader import RTSPStreamReader, StreamStats, mask_rtsp_credentials

__all__ = [
    "RTSPStreamReader",
    "StreamStats",
    "bbox_in_roi",
    "draw_roi_overlay",
    "mask_rtsp_credentials",
    "point_in_polygon",
    "scale_polygon",
]
