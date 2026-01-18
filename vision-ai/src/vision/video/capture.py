from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import cv2
import numpy as np


@dataclass
class VideoConfig:
    source: Union[int, str] = 0
    width: int = 1280
    height: int = 720
    backend: str = "avfoundation"
    fps: int = 30
    capture_timeout_ms: int = 300
    warmup_frames: int = 5
    source_type: str = "camera"
    max_queue: int = 2
    file_loop: bool = False


_BACKEND_MAP = {
    "avfoundation": cv2.CAP_AVFOUNDATION,
    "v4l2": cv2.CAP_V4L2,
    "gstreamer": cv2.CAP_GSTREAMER,
    "any": 0,
}


class VideoCapture:
    def __init__(self, cfg: VideoConfig):
        self.cfg = cfg
        self.cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        backend = _BACKEND_MAP.get(self.cfg.backend.lower(), 0)
        self.cap = cv2.VideoCapture(self.cfg.source, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open source {self.cfg.source}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        for _ in range(self.cfg.warmup_frames):
            self.cap.read()

    def read(self) -> Tuple[bool, np.ndarray]:
        if not self.cap:
            self.open()
        assert self.cap is not None
        ok, frame = self.cap.read()
        return ok, frame

    def release(self) -> None:
        if self.cap:
            self.cap.release()
            self.cap = None
