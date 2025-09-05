import streamlit as st
import cv2
import numpy as np
from tempfile import NamedTemporaryFile
import warnings

warnings.filterwarnings("ignore")

st.title("Traffic Light Detection")

vid = st.file_uploader("Upload a video", type=["mp4", "avi"])

def mark_lights(msk, lbl, col, frm):
    conts, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in conts:
        if cv2.contourArea(c) > 150:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frm, (x, y), (x+w, y+h), col, 2)
            cv2.putText(frm, lbl, (x, y-10), cv2.FONT_HERSHEY_PLAIN, 1, col, 2)

if vid is not None:
    tmp = NamedTemporaryFile(delete=False)
    tmp.write(vid.read())

    cap = cv2.VideoCapture(tmp.name)
    disp = st.empty()

    while cap.isOpened():
        ok, frm = cap.read()
        if not ok:
            break

        hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)

        r1, r2 = np.array([0,120,70]), np.array([10,255,255])
        r3, r4 = np.array([170,120,70]), np.array([180,255,255])
        y1, y2 = np.array([15,100,100]), np.array([35,255,255])
        g1, g2 = np.array([36,80,80]), np.array([90,255,255])

        mask_r = cv2.inRange(hsv, r1, r2) | cv2.inRange(hsv, r3, r4)
        mask_y = cv2.inRange(hsv, y1, y2)
        mask_g = cv2.inRange(hsv, g1, g2)

        mark_lights(mask_r, "RED", (0,0,255), frm)
        mark_lights(mask_y, "YELLOW", (0,255,255), frm)
        mark_lights(mask_g, "GREEN", (0,255,0), frm)

        disp.image(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

    cap.release()
