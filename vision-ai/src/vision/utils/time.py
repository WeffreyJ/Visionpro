from __future__ import annotations

import time
from datetime import datetime, timezone


def now() -> float:
    return time.time()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def fps_counter(prev_ts: float, frame_count: int) -> float:
    elapsed = max(now() - prev_ts, 1e-6)
    return frame_count / elapsed
