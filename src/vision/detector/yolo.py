from typing import List, Dict, Any
class YoloDetector:
    def __init__(self, model_path:str, imgsz=640, conf=0.35, iou=0.45, classes=None, pose=False, pose_model=None):
        from ultralytics import YOLO
        self.pose=pose
        self.model=YOLO(pose_model if pose else model_path)
        self.args=dict(imgsz=imgsz, conf=conf, iou=iou, classes=classes)
    def detect(self, frame)->List[Dict[str,Any]]:
        r=self.model.predict(frame, verbose=False, **self.args)[0]
        out=[]; names=r.names
        if hasattr(r,'keypoints') and r.keypoints is not None:
            for b,k in zip(r.boxes, r.keypoints):
                x1,y1,x2,y2=map(float, b.xyxy[0].tolist()); cls_id=int(b.cls[0].item()); conf=float(b.conf[0].item())
                out.append({"bbox":(x1,y1,x2,y2),"cls":names[cls_id],"conf":conf,"keypoints":k.xy[0].tolist()})
        else:
            for b in r.boxes:
                x1,y1,x2,y2=map(float, b.xyxy[0].tolist()); cls_id=int(b.cls[0].item()); conf=float(b.conf[0].item())
                out.append({"bbox":(x1,y1,x2,y2),"cls":names[cls_id],"conf":conf})
        return out
