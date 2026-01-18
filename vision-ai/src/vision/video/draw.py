from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import cv2
import numpy as np

from vision.models import Track, Zone
from vision.utils.geometry import scale_points

_ZONE_COLORS = {
    "ok": (0, 200, 0),
    "hot": (0, 0, 255),
}

POSE_PAIRS = [
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


def draw_tracks(frame: np.ndarray, tracks: Sequence[Track], pose_overlay: bool = False) -> None:
    for track in tracks:
        x1, y1, x2, y2 = map(int, track.bbox)
        color = (0, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"ID {track.id} {track.cls} {track.conf:.2f}"
        if getattr(track, "posture", None):
            label += f" ({track.posture})"
        cv2.putText(frame, label, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if pose_overlay and track.keypoints:
            draw_pose(frame, track.keypoints)


def draw_zones(frame: np.ndarray, zones: Sequence[Zone], hot: Iterable[str]) -> None:
    height, width = frame.shape[:2]
    hot_set = set(hot)
    for zone in zones:
        pts = np.array(scale_points(zone.points, width, height), dtype=np.int32)
        color = _ZONE_COLORS["hot" if zone.name in hot_set else "ok"]
        if len(pts) >= 3:
            cv2.polylines(frame, [pts], True, color, 2)
        cv2.putText(
            frame,
            zone.name,
            (int(pts[0][0]), int(pts[0][1]) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )


def draw_hud(frame: np.ndarray, stats: Dict[str, str]) -> None:
    height, width = frame.shape[:2]
    lines = [f"FPS: {stats.get('fps', '0')}", f"Tracks: {stats.get('tracks', '0')}"]
    if stats.get("zones"):
        lines.append(f"Zones: {stats['zones']}")
    if stats.get("last_alert"):
        lines.append(f"Alert: {stats['last_alert']}")
    if stats.get("recording"):
        lines.append("REC")
    origin = (width - 250, 20)
    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (origin[0], origin[1] + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )


def draw_pose(frame: np.ndarray, keypoints: Sequence[Sequence[float]]) -> None:
    for i, j in POSE_PAIRS:
        if i >= len(keypoints) or j >= len(keypoints):
            continue
        xi, yi = int(keypoints[i][0]), int(keypoints[i][1])
        xj, yj = int(keypoints[j][0]), int(keypoints[j][1])
        cv2.line(frame, (xi, yi), (xj, yj), (255, 255, 0), 2)
    for kp in keypoints:
        if len(kp) < 2:
            continue
        cv2.circle(frame, (int(kp[0]), int(kp[1])), 3, (0, 200, 255), -1)
