import argparse, json, time, yaml, cv2, numpy as np, os
from pathlib import Path
from vision.detector.yolo import YoloDetector
from vision.tracker.iou import IoUTracker
from vision.rules.engine import eval_rules
from vision.video.capture import open_source, read_frame
from vision.vis.visualizer import Visualizer
import numpy as np
from vision.models import Zone

CFG_DEFAULT=Path('configs/default.yaml')
def load_cfg(p:Path)->dict: return yaml.safe_load(p.read_text())
def load_zones(p:Path)->list[Zone]: return [Zone(**z) for z in json.loads(p.read_text())]
def load_rules(p:Path)->list[dict]: return json.loads(p.read_text())

def run_pipeline(cfg:dict, headless=False, max_frames=0):
    paths,video,detc,trk=cfg['paths'],cfg['video'],cfg['detector'],cfg['tracker']
    zones_path=Path(paths['zones']); rules_path=Path(paths['rules']); default_cfg_path=CFG_DEFAULT
    import logging
    logger=logging.getLogger(__name__)
    logger.info(
        "config-paths: cwd=%s zones=%s rules=%s default=%s",
        os.getcwd(),
        os.path.abspath(zones_path),
        os.path.abspath(rules_path),
        os.path.abspath(default_cfg_path) if 'default_cfg_path' in locals() else 'NA'
    )
    zones=load_zones(zones_path); rules=load_rules(rules_path)
    cap=open_source(video['source'], video.get('backend','avfoundation'), video['width'], video['height'])
    ok, frame=read_frame(cap)
    if not ok: return
    H,W=frame.shape[:2]
    vis=None if headless else Visualizer(cfg)
    if vis: vis.begin(W,H)
    detector=YoloDetector(detc['model'],detc['imgsz'],detc['conf'],detc['iou'],classes=detc.get('classes'), pose=detc.get('pose',{}).get('enabled',False), pose_model=detc.get('pose',{}).get('model'))
    tracker=IoUTracker(trk['iou_thresh'], trk['max_age'], trk['min_hits'])
    last_alert=None; is_recording=False; n=0; t0=time.time(); violated=set()
    while True:
        ok, frame=read_frame(cap)
        if not ok: break
        H,W=frame.shape[:2]
        dets=detector.detect(frame)
        tracks=tracker.update(dets)
        zone_counts={}
        for t in tracks:
            for zname in t.get("zones", []):
                if t["cls"]=="person":
                    zone_counts[zname]=zone_counts.get(zname,0)+1
        zones_px=[]
        for z in zones:
            pts=[(int(x*W), int(y*H)) for (x,y) in z.points]
            zones_px.append(np.array(pts, dtype=np.int32))
        if vis:
            dt=time.time()-t0; vis.update_fps(dt); t0=time.time()
            frame=vis.render(frame, tracks, zones_px, zone_counts, last_alert, is_recording)
            a=vis.poll_keys()
            if a["quit"]: break
            if a["toggle_draw"]: vis.toggle_draw()
            if a["undo"]: vis.undo()
            if a["clear"]: vis.clear()
            if a["finish"]:
                nz=vis.finish_polygon()
                if nz:
                    zones.append(Zone(**nz))
                    Path(paths['zones']).write_text(json.dumps([{"name":z.name,"points":z.points} for z in zones], indent=2))
            if a["reload"]:
                zones=load_zones(Path(paths['zones'])); rules=load_rules(Path(paths['rules']))
            if a.get('delete'):
                cur = vis.get_cursor() if vis else (0,0)
                if zones:
                    import math
                    def centroid(pts):
                        xs=sum(x for x,y in pts)/len(pts); ys=sum(y for x,y in pts)/len(pts); return (xs,ys)
                    W2,H2=W,H
                    zones_px2=[(i, [(x*W2,y*H2) for (x,y) in z.points]) for i,z in enumerate(zones)]
                    idx,dist=min(((i, math.hypot(cur[0]-centroid(pts)[0], cur[1]-centroid(pts)[1])) for i,pts in zones_px2), key=lambda k:k[1])
                    if dist<=40:
                        zones.pop(idx)
                        Path(paths['zones']).write_text(json.dumps([{"name":z.name,"points":z.points} for z in zones], indent=2))
        n+=1
        if max_frames and n>=max_frames: break
    cap.release()
    if vis: vis.close()

def cli():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='cmd', required=True)
    live=sub.add_parser('live')
    live.add_argument('--config', default=str(CFG_DEFAULT))
    live.add_argument('--source', default=None)
    live.add_argument('--video', default=None)
    live.add_argument('--frames', type=int, default=0)
    live.add_argument('--no-ui', action='store_true')
    a=p.parse_args()
    cfg=load_cfg(Path(a.config))
    if a.source is not None: cfg['video']['source']=int(a.source)
    if a.video: cfg['video']['source']=a.video
    run_pipeline(cfg, headless=a.no_ui, max_frames=a.frames)
