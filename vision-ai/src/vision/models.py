from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

BBox = Tuple[float, float, float, float]
Point = Tuple[float, float]
Keypoint = Tuple[float, float, float]

__all__ = ["Zone", "Track", "Detection"]

@dataclass
class Zone:
    name: str
    points: List[Point]


@dataclass
class RuleCondition:
    zone: str
    cls: str
    count_gt: int


@dataclass
class Rule:
    name: str
    condition: RuleCondition
    actions: List[str]


@dataclass
class Track:
    id: int
    bbox: BBox
    cls: str
    conf: float
    age: int = 0
    hits: int = 0
    miss: int = 0
    zones: List[str] = field(default_factory=list)
    keypoints: Optional[List[Keypoint]] = None
    posture: Optional[str] = None


class Detection:
    """Minimal container compatible with legacy tests and the pipeline."""

    def __init__(
        self,
        *,
        bbox: Optional[BBox] = None,
        xyxy: Optional[BBox] = None,
        cls: Any = None,
        conf: Optional[float] = None,
        track_id: Optional[int] = None,
        keypoints: Optional[List[Keypoint]] = None,
        posture: Optional[str] = None,
        **extra: Any,
    ):
        if bbox is None and xyxy is None:
            raise TypeError("Detection requires bbox= or xyxy=")
        coords = xyxy if xyxy is not None else bbox
        self.xyxy: BBox = tuple(coords)  # type: ignore[arg-type]
        self.bbox: BBox = self.xyxy
        self.cls = cls
        self.conf = conf
        self.track_id = track_id
        self.keypoints = keypoints
        self.posture = posture
        for key, value in extra.items():
            setattr(self, key, value)

    def __repr__(self) -> str:  # pragma: no cover - helper for debugging
        return f"Detection(cls={self.cls!r}, conf={self.conf}, bbox={self.bbox})"


def rule_from_dict(data: dict) -> Rule:
    cond = data.get("if", {})
    return Rule(
        name=data.get("name", "Unnamed"),
        condition=RuleCondition(
            zone=cond.get("zone", ""),
            cls=cond.get("cls", "person"),
            count_gt=int(cond.get("count_gt", 1)),
        ),
        actions=list(data.get("then", [])),
    )


def zone_from_dict(data: dict) -> Zone:
    return Zone(name=data.get("name", "Zone"), points=[tuple(pt) for pt in data.get("points", [])])
