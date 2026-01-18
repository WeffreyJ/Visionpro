from vision.models import Detection
from vision.tracker.iou import IoUTracker, TrackerConfig


def test_tracker_id_stability():
    tracker = IoUTracker(TrackerConfig(iou_thresh=0.1, max_age=2, min_hits=1))
    d1 = Detection(bbox=(0, 0, 10, 10), cls="person", conf=0.9)
    out1 = tracker.update([d1])
    assert out1
    tid = out1[0].id
    d2 = Detection(bbox=(1, 0, 11, 10), cls="person", conf=0.9)
    out2 = tracker.update([d2])
    assert any(track.id == tid for track in out2)
