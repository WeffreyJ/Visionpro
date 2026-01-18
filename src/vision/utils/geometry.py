from typing import List, Tuple
import numpy as np
import cv2

Point = Tuple[float, float]
BBox  = Tuple[float, float, float, float]

def point_in_polygon(p: Point, poly: List[Point]) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    if n < 3:
        return False
    x0, y0 = poly[-1]
    for i in range(n):
        x1, y1 = poly[i]
        cond = ((y1 > y) != (y0 > y)) and (x < (x0 - x1) * (y - y1) / ((y0 - y1) or 1e-9) + x1)
        if cond:
            inside = not inside
        x0, y0 = x1, y1
    return inside

def bottom_center(bbox_norm: Tuple[float, float, float, float]) -> Point:
    x1, y1, x2, y2 = bbox_norm
    return ((x1 + x2) / 2.0, y2)

def bbox_centroid(b: BBox) -> Point:
    x1, y1, x2, y2 = b
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    b_area = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    denom = a_area + b_area - inter
    return inter / denom if denom > 0 else 0.0

def poly_rect_overlap_fraction(poly_norm: List[Point], bbox_px: BBox, frame_size: Tuple[int, int]) -> float:
    W, H = frame_size
    x1, y1, x2, y2 = bbox_px
    if x2 <= x1 or y2 <= y1:
        return 0.0
    scale = max(1, W // 320)
    w2, h2 = max(1, W // scale), max(1, H // scale)
    poly = np.array([(int(x * W / scale), int(y * H / scale)) for (x, y) in poly_norm], dtype=np.int32)
    m_poly = np.zeros((h2, w2), dtype=np.uint8)
    if len(poly) >= 3:
        cv2.fillPoly(m_poly, [poly], 1)
    m_rect = np.zeros_like(m_poly)
    cv2.rectangle(m_rect, (int(x1 // scale), int(y1 // scale)), (int(x2 // scale), int(y2 // scale)), 1, -1)
    inter = int((m_poly & m_rect).sum())
    rect_area = int(m_rect.sum())
    return float(inter) / float(rect_area) if rect_area > 0 else 0.0
