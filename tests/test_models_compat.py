from vision.models import Detection
def test_detection_shim():
    d=Detection(bbox=(0,0,1,1), cls="person", conf=0.9)
    assert d.cls=="person" and d.conf>0
