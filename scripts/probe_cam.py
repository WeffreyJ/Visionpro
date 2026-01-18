import cv2
for idx in range(0,6):
    cap=cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
    ok,_=cap.read()
    if not ok:
        cap.release()
        cap=cv2.VideoCapture(idx, cv2.CAP_ANY)
        ok,_=cap.read()
    print(f"index {idx}: {'OK' if ok else 'no'}")
    cap.release()
