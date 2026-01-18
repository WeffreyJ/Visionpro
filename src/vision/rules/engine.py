from dataclasses import dataclass
from typing import List, Tuple, Optional
from vision.models import Zone
from vision.utils.geometry import point_in_polygon, bottom_center, bbox_centroid
from vision.utils.geometry import poly_rect_overlap_fraction

def _in_zone_membership(track: dict, zone: Zone, membership: str, overlap_min: float, frame_size: Tuple[int,int]) -> bool:
    W,H = frame_size
    x1,y1,x2,y2 = track["bbox"]
    if membership == "bbox_centroid":
        cx,cy = bbox_centroid((x1,y1,x2,y2))
        return point_in_polygon((cx/W, cy/H), zone.points)
    if membership == "bbox_overlap":
        frac = poly_rect_overlap_fraction(zone.points, (x1,y1,x2,y2), (W,H))
        return frac >= overlap_min
    if membership == "pose_head":
        kps = track.get("keypoints") or []
        def gp(i):
            return (float(kps[i][0]), float(kps[i][1])) if i < len(kps) and kps[i] is not None else None
        nose = gp(0)
        if nose:
            return point_in_polygon((nose[0]/W, nose[1]/H), zone.points)
        cx,cy = bbox_centroid((x1,y1,x2,y2))
        return point_in_polygon((cx/W, cy/H), zone.points)
    bx,by = bottom_center((x1/W, y1/H, x2/W, y2/H))
    return point_in_polygon((bx,by), zone.points)

def eval_rules(tracks: List[dict], zones: List[Zone], rules: List[dict], frame_size: Tuple[int,int], zones_cfg: Optional[dict]=None) -> List[dict]:
    W,H = frame_size
    zones_cfg = zones_cfg or {}
    default_membership = zones_cfg.get("membership","bottom_center")
    default_overlap_min = float(zones_cfg.get("overlap_min", 0.10))

    for t in tracks:
        t.setdefault("zones", [])

    alerts: List[dict] = []
    for r in rules:
        cond = r.get("if", {})
        zname = cond.get("zone")
        cls = cond.get("cls")
        cnt_gt = int(cond.get("count_gt", 0))
        membership = cond.get("membership", default_membership)
        overlap_min = float(cond.get("overlap_min", default_overlap_min))

        z = next((z for z in zones if z.name == zname), None) if zname else None

        candidates = []
        for t in tracks:
            if cls and t.get("cls") != cls:
                continue
            if z is not None:
                if _in_zone_membership(t, z, membership, overlap_min, (W,H)):
                    if zname not in t["zones"]:
                        t["zones"].append(zname)
                    candidates.append(t)
            else:
                candidates.append(t)

        if len(candidates) > cnt_gt:
            alerts.append({"rule": r["name"], "actions": r.get("then", []), "if": cond})
    return alerts

@dataclass
class RuleEngineConfig:
    pass

class RuleEngine:
    def __init__(self, cfg: Optional[RuleEngineConfig] = None, zones_cfg: Optional[dict]=None):
        self.cfg = cfg
        self.zones_cfg = zones_cfg or {}
    def evaluate(self, tracks: List[dict], zones: List[Zone], rules: List[dict], frame_size: Tuple[int,int]) -> List[dict]:
        return eval_rules(tracks, zones, rules, frame_size, self.zones_cfg)

evaluate = eval_rules
__all__ = ["eval_rules","evaluate","RuleEngine","RuleEngineConfig"]
