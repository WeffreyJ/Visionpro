from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import typer
import yaml
from loguru import logger

from vision.detector.yolo import DetectorConfig, PoseConfig, YoloDetector
from vision.models import Track, Zone, zone_from_dict
from vision.recorder.recorder import (
    auto_prune,
    auto_prune_by_size,
    is_recording,
    start_recording,
)
from vision.rules.engine import RuleEngine, RuleEngineConfig, get_membership_point
from vision.tracker.iou import IoUTracker, TrackerConfig
from vision.utils import time as time_utils
from vision.utils.geometry import bbox_center, point_in_poly, poly_rect_overlap_fraction
from vision.utils.time import now_iso
from vision.video.capture import VideoCapture, VideoConfig
from vision.vis.visualizer import Visualizer

app = typer.Typer(help="Vision AI CLI")


def load_yaml(path: Path) -> Dict:
    with path.open() as f:
        return yaml.safe_load(f)


def load_zones(path: Path) -> List[Zone]:
    if not path.exists():
        return []
    data = json.loads(path.read_text() or "[]")
    return [zone_from_dict(entry) for entry in data]


def save_zones(path: Path, zones: List[Zone]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for zone in zones:
        payload.append(
            {
                "name": zone.name,
                "points": [[float(x), float(y)] for x, y in zone.points],
            }
        )
    path.write_text(json.dumps(payload, indent=2))


def _pose_head_point_from_track(track: Track, width: int, height: int) -> Optional[Tuple[float, float]]:
    keypoints = getattr(track, "keypoints", None) or []
    if width <= 0 or height <= 0 or not keypoints:
        return None

    def norm(idx: int) -> Optional[Tuple[float, float]]:
        if idx >= len(keypoints):
            return None
        kp = keypoints[idx]
        if kp is None or len(kp) < 2:
            return None
        return (float(kp[0]) / width, float(kp[1]) / height)

    nose = norm(0)
    if nose:
        return nose
    candidates: List[Tuple[float, float]] = []
    for idx in (0, 1, 2, 3, 4):
        pt = norm(idx)
        if pt:
            candidates.append(pt)
    if candidates:
        avg_x = sum(x for x, _ in candidates) / len(candidates)
        avg_y = sum(y for _, y in candidates) / len(candidates)
        return (avg_x, avg_y)
    return None


def assign_zones(
    tracks: Iterable[Track],
    zones: Iterable[Zone],
    width: int,
    height: int,
    membership_mode: str = "bottom_center",
    overlap_min: float = 0.10,
) -> None:
    width = max(1, int(width))
    height = max(1, int(height))
    mode = (membership_mode or "bottom_center").lower()
    for track in tracks:
        memberships: List[str] = []
        if mode == "bbox_overlap":
            for zone in zones:
                frac = poly_rect_overlap_fraction(zone.points, track.bbox, (width, height))
                if frac >= overlap_min:
                    memberships.append(zone.name)
        else:
            if mode == "bbox_centroid":
                cx, cy = bbox_center(track.bbox)
                point = (cx / width, cy / height)
            elif mode == "pose_head":
                point = _pose_head_point_from_track(track, width, height)
                if point is None:
                    cx, cy = bbox_center(track.bbox)
                    point = (cx / width, cy / height)
            else:
                x1, y1, x2, y2 = track.bbox
                point = (((x1 + x2) / 2) / width, max(y1, y2) / height)
            if point:
                for zone in zones:
                    if point_in_poly(point, zone.points):
                        memberships.append(zone.name)
        track.zones = memberships


def compute_zone_counts(tracks: Iterable[Track]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for track in tracks:
        if getattr(track, "cls", "") != "person":
            continue
        for zone_name in track.zones:
            counts[zone_name] = counts.get(zone_name, 0) + 1
    return counts


def tracks_to_dicts(tracks: Iterable[Track]) -> List[Dict[str, object]]:
    return [
        {
            "id": track.id,
            "bbox": track.bbox,
            "cls": track.cls,
            "conf": track.conf,
            "zones": list(track.zones),
            "keypoints": track.keypoints,
            "posture": track.posture,
        }
        for track in tracks
    ]


def save_snapshot(frame, thumbs_dir: Path) -> Path:
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    snap_path = thumbs_dir / f"snap_{ts}.png"
    try:
        cv2.imwrite(str(snap_path), frame)
    except Exception:
        return snap_path
    return snap_path




MEMBERSHIP_ORDER = ["bottom_center", "bbox_centroid", "bbox_overlap", "pose_head"]


def cycle_membership(current: str) -> str:
    current = (current or MEMBERSHIP_ORDER[0]).lower()
    if current not in MEMBERSHIP_ORDER:
        return MEMBERSHIP_ORDER[0]
    idx = MEMBERSHIP_ORDER.index(current)
    return MEMBERSHIP_ORDER[(idx + 1) % len(MEMBERSHIP_ORDER)]


def ensure_default_files(paths_cfg: Dict[str, str]) -> None:
    zones_path = Path(paths_cfg.get("zones", "configs/zones.json"))
    rules_path = Path(paths_cfg.get("rules", "configs/rules.json"))
    alerts_path = Path(paths_cfg.get("alerts_log", "logs/alerts.jsonl"))
    if not zones_path.exists():
        zones_path.parent.mkdir(parents=True, exist_ok=True)
        zones_path.write_text(
            json.dumps(
                [
                    {
                        "name": "ZoneA",
                        "points": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
                    }
                ],
                indent=2,
            )
        )
        logger.warning("Created default zones at %s", zones_path)
    if not rules_path.exists():
        rules_path.parent.mkdir(parents=True, exist_ok=True)
        rules_path.write_text(
            json.dumps(
                [
                    {
                        "name": "Example",
                        "if": {"zone": "ZoneA", "cls": "person", "count_gt": 1},
                        "then": ["alert"],
                    }
                ],
                indent=2,
            )
        )
        logger.warning("Created default rules at %s", rules_path)
    if not alerts_path.exists():
        alerts_path.parent.mkdir(parents=True, exist_ok=True)
        alerts_path.write_text("")
        logger.warning("Initialized alerts log at %s", alerts_path)


def draw_zone_hits_overlay(frame, zones_px, zone_hits: Dict[str, int]) -> None:
    if not zone_hits:
        return
    for name, pts in zones_px:
        if not pts:
            continue
        cx = int(sum(p[0] for p in pts) / len(pts))
        cy = int(sum(p[1] for p in pts) / len(pts))
        hits = zone_hits.get(name)
        if hits:
            cv2.putText(
                frame,
                f"{name}:{hits}",
                (cx - 20, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
            )

def live_pipeline(
    config_path: Path,
    source: Optional[int],
    video_path: Optional[Path],
    frames: Optional[int],
    no_ui: bool,
    diag: Optional[int] = None,
):
    cfg = load_yaml(config_path)
    paths = cfg.get("paths", {})
    ensure_default_files(paths)
    zones_cfg = cfg.get("zones", {})
    current_membership = zones_cfg.get("membership", MEMBERSHIP_ORDER[0])
    zones_path = Path(paths.get("zones", "configs/zones.json"))
    video_cfg = cfg.get("video", {})
    if source is not None:
        video_cfg["source"] = source
    if video_path is not None:
        video_cfg["source"] = str(video_path)

    video_source = video_cfg.get("source", 0)
    if isinstance(video_source, str):
        video_source = os.path.expanduser(video_source)
    video_cfg["source"] = video_source

    recorder_cfg = cfg.get("recorder", {})
    clips_dir = paths.get("clips_dir", "media/clips")
    thumbs_dir = Path(paths.get("thumbs_dir", "media/thumbs"))
    diag_interval = diag or 0
    zone_hit_totals: Dict[str, int] = {}
    auto_prune(clips_dir, days=recorder_cfg.get("retain_days", 7))
    max_gb = recorder_cfg.get("max_gb")
    if max_gb:
        try:
            auto_prune_by_size(clips_dir, float(max_gb))
        except (TypeError, ValueError):
            logger.warning("recorder.max_gb must be numeric; got %s", max_gb)

    det_cfg = cfg.get("detector", {})
    pose_cfg = det_cfg.get("pose", {}) or {}
    pose_enabled = bool(pose_cfg.get("enabled", False))
    pose_cfg_no_thresholds = {k: v for k, v in pose_cfg.items() if k != "thresholds"}
    detector = YoloDetector(
        DetectorConfig(
            model=det_cfg.get("model", "yolov8n.pt"),
            imgsz=det_cfg.get("imgsz", 640),
            conf=det_cfg.get("conf", 0.4),
            iou=det_cfg.get("iou", 0.5),
            classes=det_cfg.get("classes"),
            device=det_cfg.get("device", "cpu"),
            pose=PoseConfig(**pose_cfg_no_thresholds),
        ),
        pose_thresholds=pose_cfg.get("thresholds"),
    )
    tracker = IoUTracker(TrackerConfig(**cfg.get("tracker", {})))
    rule_engine = RuleEngine(
        RuleEngineConfig(
            path=Path(paths.get("rules", "configs/rules.json")),
            debounce_frames=cfg.get("rules", {}).get("debounce_frames", 3),
        )
    )

    visualizer: Optional[Visualizer] = None
    if not no_ui:
        visualizer = Visualizer(cfg)
        visualizer.set_membership_label(current_membership)

    zones = load_zones(zones_path)
    if visualizer:
        visualizer.sync_zones(zones)
    capture = VideoCapture(VideoConfig(**video_cfg))
    zone_history: List[List[Dict[str, Any]]] = []
    zone_future: List[List[Dict[str, Any]]] = []

    def snapshot_zones_state():
        return [
            {"name": zone.name, "points": [list(pt) for pt in zone.points]}
            for zone in zones
        ]

    def restore_zones_state(state: List[Dict[str, Any]]):
        return [zone_from_dict(entry) for entry in state]

    def push_history():
        zone_history.append(snapshot_zones_state())
        zone_future.clear()


    ok, first_frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError("Failed to read initial frame from source")

    height, width = first_frame.shape[:2]
    if visualizer:
        visualizer.begin(width, height)

    frame_idx = 0
    last_ts = time_utils.now()
    last_alert: Optional[str] = None
    pending_frame = first_frame
    rec_proc = None
    violated: set[str] = set()
    alerts_path = Path(paths.get("alerts_log", "logs/alerts.jsonl"))
    events_path = Path(paths.get("events", "configs/events.json"))

    try:
        while True:
            if pending_frame is None:
                ok, pending_frame = capture.read()
                if not ok:
                    logger.warning("Frame grab failed")
                    break
            frame = pending_frame
            pending_frame = None

            now_ts = time_utils.now()
            dt = now_ts - last_ts
            last_ts = now_ts
            if visualizer:
                visualizer.update_fps(dt)

            frame_idx += 1
            height, width = frame.shape[:2]

            detections = detector.infer(frame, pose=pose_enabled)
            tracks = tracker.update(detections)
            assign_zones(
                tracks,
                zones,
                width,
                height,
                membership_mode=current_membership,
                overlap_min=float(zones_cfg.get("overlap_min", 0.10)),
            )
            logger.info(
                f"zones-assign: membership={current_membership} "
                f"tracks={[(t.id, list(getattr(t, 'zones', []))) for t in tracks]}"
            )
            track_payload = tracks_to_dicts(tracks)
            logger.info(f"payload-zones: {[tp.get('zones', []) for tp in track_payload]}")
            for track_dict in track_payload:
                point = get_membership_point(track_dict, current_membership, (width, height))
                if point:
                    track_dict["debug_point"] = (int(point[0] * width), int(point[1] * height))
            alerts, hot_zones = rule_engine.evaluate(
                track_payload,
                frame_idx=frame_idx,
                zones=zones,
                frame_size=(width, height),
                zones_cfg=zones_cfg,
            )
            if alerts:
                last_alert = alerts[-1]["rule"]
            if isinstance(hot_zones, (list, tuple, set)):
                violated = {z for z in hot_zones if z}
            else:
                violated = set()
            if not violated:
                violated = {
                    (alert.get("if") or {}).get("zone")
                    for alert in alerts
                    if (alert.get("if") or {}).get("zone")
                }
            logger.info(f"rules: alerts={alerts} hot_zones={list(violated)}")
            if visualizer:
                ops = visualizer.consume_zone_ops()
                if ops:
                    push_history()
                    changed = False
                    for op in ops:
                        if op.get("type") == "edit":
                            zone = next((z for z in zones if z.name == op.get("name")), None)
                            if zone:
                                zone.points = [tuple(pt) for pt in op.get("points", [])]
                                changed = True
                        elif op.get("type") == "rename":
                            zone = next((z for z in zones if z.name == op.get("name")), None)
                            if zone and op.get("new_name"):
                                zone.name = op["new_name"]
                                changed = True
                    if changed:
                        save_zones(zones_path, zones)
                        zones = load_zones(zones_path)
                        visualizer.sync_zones(zones)
            zone_counts = compute_zone_counts(tracks)

            for alert in alerts:
                clip_path = None
                if "record" in alert.get("actions", []):
                    if not is_recording(rec_proc):
                        try:
                            rec_proc, clip_path = start_recording(
                                video_source,
                                recorder_cfg.get("seconds", 10),
                                clips_dir,
                                alert["rule"],
                            )
                        except OSError as exc:
                            logger.error("Failed to start recording: {}", exc)
                            rec_proc = None
                            clip_path = None
                payload = {"ts": now_iso(), "rule": alert["rule"], "clip": clip_path}
                alerts_path.parent.mkdir(parents=True, exist_ok=True)
                with alerts_path.open("a") as fh:
                    fh.write(json.dumps(payload) + "\n")
                events_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    events = json.loads(events_path.read_text() or "[]")
                except (json.JSONDecodeError, FileNotFoundError):
                    events = []
                events.append(payload)
                events_path.write_text(json.dumps(events, indent=2))
                zname = (alert.get("if") or {}).get("zone")
                if zname:
                    violated.add(zname)
                    zone_hit_totals[zname] = zone_hit_totals.get(zname, 0) + 1

            if rec_proc and not is_recording(rec_proc):
                rec_proc = None

            is_record = is_recording(rec_proc)

            zones_px: List[Tuple[str, List[Tuple[int, int]]]] = []
            for zone in zones:
                pts = [(int(x * width), int(y * height)) for x, y in zone.points]
                zones_px.append((zone.name, pts))
            zones_pts = [pts for _, pts in zones_px]

            if diag_interval and frame_idx % diag_interval == 0:
                alert_names = [alert["rule"] for alert in alerts]
                logger.info(
                    f"diag frame={frame_idx} detections={len(detections)} "
                    f"tracks={len(track_payload)} alerts={alert_names} "
                    f"membership={current_membership}"
                )

            if visualizer:
                visualizer.set_membership_label(current_membership)
                display_frame = frame.copy()
                pose_overlay_flag = pose_enabled and getattr(visualizer, "pose_overlay_on", True)
                visualizer.render(
                    display_frame,
                    track_payload,
                    zones_pts,
                    zone_counts,
                    last_alert or "",
                    is_record,
                    pose_overlay=pose_overlay_flag,
                )
                for name, pts in zones_px:
                    if len(pts) < 3:
                        continue
                    poly = np.array(pts, dtype=np.int32)
                    color = (0, 0, 220) if name in violated else (0, 220, 0)
                    cv2.polylines(display_frame, [poly], True, color, 2)
                if getattr(visualizer, "show_zone_hits", False):
                    draw_zone_hits_overlay(display_frame, zones_px, zone_hit_totals)
                visualizer.present(display_frame)
                actions = visualizer.poll_keys()
                if actions.get("toggle_help"):
                    visualizer.toggle_help()
                if actions.get("toggle_bottom_center"):
                    visualizer.toggle_bottom_center()
                if actions.get("toggle_testpoint"):
                    visualizer.toggle_testpoint()
                if actions.get("toggle_hits"):
                    visualizer.toggle_zone_hits()
                if actions.get("snapshot"):
                    save_snapshot(display_frame, thumbs_dir)
                if actions.get("cycle_membership"):
                    current_membership = cycle_membership(current_membership)
                    zones_cfg["membership"] = current_membership
                    assign_zones(
                        tracks,
                        zones,
                        width,
                        height,
                        membership_mode=current_membership,
                        overlap_min=float(zones_cfg.get("overlap_min", 0.10)),
                    )
                    track_payload = tracks_to_dicts(tracks)
                if actions.get("undo_geometry") and zone_history:
                    zone_future.append(snapshot_zones_state())
                    zones = restore_zones_state(zone_history.pop())
                    save_zones(zones_path, zones)
                    visualizer.sync_zones(zones)
                    continue
                if actions.get("redo_geometry") and zone_future:
                    zone_history.append(snapshot_zones_state())
                    zones = restore_zones_state(zone_future.pop())
                    save_zones(zones_path, zones)
                    visualizer.sync_zones(zones)
                    continue
                if actions.get("start_edit"):
                    visualizer.start_edit(zones_pts)
                if actions.get("start_rename"):
                    visualizer.start_rename(zones_pts)
                if actions["toggle_draw"]:
                    visualizer.toggle_draw()
                if actions["undo"]:
                    visualizer.undo()
                if actions["clear"]:
                    visualizer.clear()
                if actions["toggle_hud"]:
                    visualizer.toggle_hud()
                if actions.get("toggle_pose") and pose_enabled:
                    visualizer.toggle_pose()
                if actions["finish"]:
                    zone_data = visualizer.finish_polygon()
                    if zone_data:
                        push_history()
                        zones.append(zone_from_dict(zone_data))
                        save_zones(zones_path, zones)
                        visualizer.sync_zones(zones)
                if actions["reload"]:
                    zones = load_zones(zones_path)
                    rule_engine.load_rules()
                    zone_history.clear()
                    zone_future.clear()
                    visualizer.sync_zones(zones)
                if actions["quit"]:
                    break

            if frames and frame_idx >= frames:
                break
    finally:
        capture.release()
        if visualizer:
            visualizer.close()
        if rec_proc and is_recording(rec_proc):
            rec_proc.terminate()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


@app.command()
def live(
    source: Optional[int] = typer.Option(None, help="Camera index"),
    video: Optional[Path] = typer.Option(None, help="Video file path"),
    frames: Optional[int] = typer.Option(None, help="Stop after N frames"),
    no_ui: bool = typer.Option(False, help="Disable HighGUI window"),
    config: Path = typer.Option(Path("configs/default.yaml"), help="Config path"),
    diag: Optional[int] = typer.Option(None, help="Print diagnostics every N frames"),
):
    """Run the live vision pipeline."""
    live_pipeline(config, source, video, frames, no_ui, diag)


def run_live() -> None:
    typer.run(live)


def run_api() -> None:
    """Start optional FastAPI server exposing status endpoints."""
    try:
        from fastapi import FastAPI
        import uvicorn
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Install vision-ai[api] to use the API server") from exc

    fastapi_app = FastAPI()
    state: Dict[str, str] = {"status": "idle"}

    @fastapi_app.get("/health")
    def health():  # type: ignore
        return {"ok": True}

    @fastapi_app.get("/state")
    def get_state():  # type: ignore
        return state

    uvicorn.run(fastapi_app, host="0.0.0.0", port=8000)
