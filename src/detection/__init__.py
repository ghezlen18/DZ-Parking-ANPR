"""Vehicle tracking and license plate localization."""

from src.detection.plate_detector import PlateDetection, PlateDetector
from src.detection.vehicle_tracker import TrackedVehicle, VehicleTracker

__all__ = [
    "PlateDetection",
    "PlateDetector",
    "TrackedVehicle",
    "VehicleTracker",
]
