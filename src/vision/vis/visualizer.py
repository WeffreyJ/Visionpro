import cv2, time
import numpy as np

class Visualizer:
    def __init__(self, cfg:dict):
        self.cfg = cfg or {}
        self.win = "Vision AI"
        self.W = 0; self.H = 0
        self.cursor = (0,0)
        self._ema_fps = 0.0
        self.show_hud = bool(self.cfg.get("visualizer",{}).get("hud", True))
        self.pose_overlay_on = True
        self.show_help = False
        self.debug_bottom_center_on = bool(self.cfg.get("visualizer",{}).get("debug_bottom_center", False))
        self.debug_testpoint_on = False
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win, self._on_mouse)

    def _on_mouse(self, event,x,y,flags,param):
        self.cursor = (int(x), int(y))

    def update_fps(self, dt):
        fps = 1.0/max(1e-9, dt)
        a = 0.9
        self._ema_fps = a*self._ema_fps + (1-a)*fps if self._ema_fps>0 else fps

    def _draw_hud(self, frame, zone_counts, last_alert, is_recording):
        if not self.show_hud: return
        h = 18
        y = 20
        def put(txt):
            nonlocal y
            cv2.putText(frame, txt, (8,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            y += h
        put(f"FPS: {self._ema_fps:.1f}")
        if zone_counts:
            put("Zones: " + ", ".join(f"{k}:{v}" for k,v in zone_counts.items()))
        if last_alert:
            put(f"Last: {last_alert}")
        if is_recording:
            cv2.circle(frame, (20, y+4), 6, (0,0,255), -1)
            cv2.putText(frame, "REC", (34,y+8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
        if self.show_help:
            put("Keys: z draw | f finish | u undo | c clear | r reload | x delete | p pose | b bottom | k testpt | ? help | q quit")

    def render(self, frame, tracks, zones_px, zone_counts, last_alert, is_recording):
        if frame is None: return frame
        self.H, self.W = frame.shape[:2]
        for t in tracks or []:
            x1,y1,x2,y2 = map(int, t.get("bbox",(0,0,0,0)))
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 1)
            label = f"{t.get('id','?')}:{t.get('cls','?')} {t.get('conf',0):.2f}"
            if t.get("posture"):
                label += f" ({t['posture']})"
            cv2.putText(frame, label, (x1, max(12,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        self._draw_hud(frame, zone_counts or {}, last_alert, is_recording)
        cv2.imshow(self.win, frame)
        return frame

    def poll_keys(self):
        k = cv2.waitKey(1) & 0xFF
        a = {"quit":False,"toggle_draw":False,"clear":False,"undo":False,"finish":False,"reload":False,"toggle_hud":False,"delete":False,"toggle_pose":False,"toggle_help":False,"snapshot":False,"toggle_bottom_center":False,"toggle_testpoint":False}
        if k == 255: return a
        if k == ord('q'): a["quit"]=True
        elif k == ord('z'): a["toggle_draw"]=True
        elif k == ord('c'): a["clear"]=True
        elif k == ord('u'): a["undo"]=True
        elif k == ord('f'): a["finish"]=True
        elif k == ord('r'): a["reload"]=True
        elif k == ord('h'): a["toggle_hud"]=True
        elif k == ord('x'): a["delete"]=True
        elif k == ord('p'): a["toggle_pose"]=True
        elif k == ord('?'): a["toggle_help"]=True
        elif k == ord('s'): a["snapshot"]=True
        elif k == ord('b'): a["toggle_bottom_center"]=True
        elif k == ord('k'): a["toggle_testpoint"]=True
        return a

    def get_cursor(self):
        return self.cursor

    def close(self):
        try: cv2.destroyWindow(self.win)
        except: cv2.destroyAllWindows()
