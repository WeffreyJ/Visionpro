from vision.models import Detection


def test_detection_shim():
    det = Detection(bbox=(0.0, 0.0, 1.0, 1.0), cls="person", conf=0.9)
    assert det.cls == "person"
    assert det.conf > 0
