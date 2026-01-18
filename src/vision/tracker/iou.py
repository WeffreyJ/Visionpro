from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from vision.utils.geometry import iou as iou_fn

BBox = Tuple[float, float, float, float]

@dataclass
class TState:
    bbox: BBox
    cls: str
    conf: float
    age: int = 0
    hits: int = 0
    keypoints: Optional[list] = None
    posture: Optional[str] = None

class IoUTracker:
    def __init__(self, *args, **kwargs):
        if args:
            if len(args) == 1:
                iou_thresh = float(args[0])
                max_age = int(kwargs.get("max_age", 10))
                min_hits = int(kwargs.get("min_hits", 2))
            elif len(args) == 3:
                iou_thresh = float(args[0])
                max_age = int(args[1])
                min_hits = int(args[2])
            else:
                raise TypeError("IoUTracker(*args) expects 1 or 3 positional args")
        else:
            iou_thresh = kwargs.get("iou_thresh", kwargs.get("iou_threshold", 0.3))
            max_age = kwargs.get("max_age", 10)
            min_hits = kwargs.get("min_hits", 2)
        self.iou_thresh = float(iou_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.next_id = 1
        self.tracks: Dict[int, TState] = {}

    def update(self, dets: List[dict]) -> List[dict]:
        for tid in list(self.tracks):
            self.tracks[tid].age += 1

        unmatched = set(range(len(dets)))

        for tid, st in list(self.tracks.items()):
            best = -1
            best_iou = 0.0
            for j in list(unmatched):
                v = iou_fn(st.bbox, dets[j]["bbox"])
                if v > best_iou:
                    best_iou = v
                    best = j
            if best >= 0 and best_iou >= self.iou_thresh:
                d = dets[best]
                unmatched.remove(best)
                st.bbox = d["bbox"]
                st.cls = d["cls"]
                st.conf = d["conf"]
                st.keypoints = d.get("keypoints")
                st.posture = d.get("posture")
                st.age = 0
                st.hits += 1
            elif st.age > self.max_age:
                del self.tracks[tid]

        for j in sorted(unmatched):
            d = dets[j]
            self.tracks[self.next_id] = TState(
                d["bbox"], d["cls"], d["conf"], age=0, hits=1,
                keypoints=d.get("keypoints"), posture=d.get("posture")
            )
            self.next_id += 1

        out = []
        for tid, st in self.tracks.items():
            if st.hits >= self.min_hits or st.age == 0:
                out.append({
                    "id": tid,
                    "bbox": st.bbox,
                    "cls": st.cls,
                    "conf": st.conf,
                    "keypoints": st.keypoints,
                    "posture": st.posture,
                })
        return out
