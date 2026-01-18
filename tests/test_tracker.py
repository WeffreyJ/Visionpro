from vision.tracker.iou import IoUTracker
def test_tracker_id_stability():
    t=IoUTracker(iou_thresh=0.1, max_age=2, min_hits=1)
    d1={"bbox":(0,0,10,10),"cls":"person","conf":0.9}
    out1=t.update([d1]); assert out1
    tid=out1[0]["id"]
    d2={"bbox":(1,0,11,10),"cls":"person","conf":0.9}
    out2=t.update([d2])
    assert any(o["id"]==tid for o in out2)
