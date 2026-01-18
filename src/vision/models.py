from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any

BBox = Tuple[float, float, float, float]
Point = Tuple[float, float]

@dataclass
class Zone:
    name: str
    points: List[Point]

    @classmethod
    def from_any(cls, obj: Dict[str, Any]) -> "Zone":
        pts = obj.get("points") or obj.get("polygon") or obj.get("pts") or []
        return cls(name=obj.get("name", "Zone"), points=pts)

@dataclass
class Track:
    id: int
    bbox: BBox
    cls: str
    conf: float
    zones: List[str] = field(default_factory=list)
    keypoints: Optional[list] = None
    posture: Optional[str] = None

@dataclass
class Detection:
    bbox: BBox
    cls: str
    conf: float
    keypoints: Optional[list] = None
    posture: Optional[str] = None

__all__ = ["Zone", "Track", "Detection", "BBox", "Point"]
