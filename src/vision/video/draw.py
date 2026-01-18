import cv2
def draw_overlays(frame, tracks):
    for t in tracks:
        x1,y1,x2,y2=map(int,t["bbox"])
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame,f"{t['id']}:{t['cls']} {t['conf']:.2f}",(x1,max(12,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)
    return frame
