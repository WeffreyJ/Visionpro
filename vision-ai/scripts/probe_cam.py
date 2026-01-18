"""Probe connected camera devices on macOS / Linux.

Usage: python scripts/probe_cam.py --limit 5
"""

from __future__ import annotations

import argparse
import time
from typing import List

import cv2


def probe_device(idx: int, backend: int | None = None) -> bool:
    cap = cv2.VideoCapture(idx, backend or 0)
    if not cap.isOpened():
        return False
    grabbed, _ = cap.read()
    cap.release()
    return grabbed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--backend", type=int, default=0)
    args = parser.parse_args()

    hits: List[int] = []
    for i in range(args.limit):
        ok = probe_device(i, backend=args.backend)
        status = "OK" if ok else "--"
        print(f"Device {i}: {status}")
        if ok:
            hits.append(i)
        time.sleep(0.1)

    if not hits:
        print("No cameras responded.")


if __name__ == "__main__":
    main()
