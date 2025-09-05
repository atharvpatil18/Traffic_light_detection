import cv2
import numpy as np

cap = cv2.VideoCapture(0)

def detect(msk, name, col, img):
    cont, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cont:
        if cv2.contourArea(c) > 150:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(img, (x, y), (x+w, y+h), col, 2)
            cv2.putText(img, name, (x, y-10), cv2.FONT_HERSHEY_DUPLEX, 0.6, col, 2)

while True:
    ok, f = cap.read()
    if not ok: break

    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)

    r1, r2 = np.array([0,120,70]), np.array([10,255,255])
    r3, r4 = np.array([170,120,70]), np.array([180,255,255])
    y1, y2 = np.array([15,100,100]), np.array([35,255,255])
    g1, g2 = np.array([36,80,80]), np.array([90,255,255])

    mask_r = cv2.inRange(hsv, r1, r2) | cv2.inRange(hsv, r3, r4)
    mask_y = cv2.inRange(hsv, y1, y2)
    mask_g = cv2.inRange(hsv, g1, g2)

    detect(mask_r, "RED", (0,0,255), f)
    detect(mask_y, "YELLOW", (0,255,255), f)
    detect(mask_g, "GREEN", (0,255,0), f)

    cv2.imshow("Traffic", f)
    if cv2.waitKey(1) == ord('q'): break

cap.release()
cv2.destroyAllWindows()
