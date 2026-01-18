import cv2

BACKEND={'avfoundation':cv2.CAP_AVFOUNDATION,'any':cv2.CAP_ANY}

def open_source(source, backend='avfoundation', width=1280, height=720):
    if isinstance(source,int):
        cap=cv2.VideoCapture(source, BACKEND.get(backend,cv2.CAP_ANY))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,height)
        ok,_=cap.read()
        if not ok:
            cap.release()
            cap=cv2.VideoCapture(source, cv2.CAP_ANY)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,height)
    else:
        cap=cv2.VideoCapture(str(source))
    return cap

def read_frame(cap):
    return cap.read()
