"""Real-time heart-rate estimation from a webcam (rPPG).

Run:   python main.py        (press Esc to quit)

Pipeline per frame:
  face detection (Haar cascade) -> forehead region -> mean green value
Every few frames:
  last ~10 s of samples -> rppg.estimate_bpm() -> BPM, quality, waveform
"""
import time
from collections import deque

import cv2
import numpy as np
import matplotlib.pyplot as plt

from rppg import estimate_bpm, status_for

WINDOW_SECONDS = 10      # length of signal used for each estimate
UPDATE_EVERY = 15        # recompute BPM every N frames (keeps the UI smooth)
MIN_QUALITY = 0.15       # below this the pulse signal is too noisy to trust

# Use OpenCV's bundled cascade, fall back to the copy in this repo
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)
if face_cascade.empty():
    face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open webcam.")

values, times = deque(), deque()
bpm_history = deque(maxlen=5)          # median of recent estimates = stable display
bpm, quality, status = None, 0.0, "Analyzing..."

plt.ion()
fig, ax = plt.subplots(figsize=(6, 2.5))
frame_no = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    now = time.time()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))

    if len(faces):
        # use the largest face only
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # forehead region: few facial muscles, little hair, good blood supply
        fx, fy = x + int(w * 0.3), y + int(h * 0.1)
        fw, fh = int(w * 0.4), int(h * 0.15)
        roi = frame[fy:fy + fh, fx:fx + fw]
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)

        if roi.size:
            values.append(float(np.mean(roi[:, :, 1])))   # green channel
            times.append(now)
            while times and now - times[0] > WINDOW_SECONDS:
                values.popleft()
                times.popleft()

    if frame_no % UPDATE_EVERY == 0 and len(values) > 30:
        est, filtered, quality = estimate_bpm(list(values), list(times))
        if est is not None and quality >= MIN_QUALITY:
            bpm_history.append(est)
        if bpm_history:
            bpm = float(np.median(bpm_history))
        status = status_for(bpm)
        if filtered is not None:
            ax.clear()
            ax.plot(filtered, color="crimson")
            ax.set_title(f"Filtered pulse signal (quality {quality:.2f})")
            ax.set_yticks([])
            plt.pause(0.001)

    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
    text_bpm = f"BPM: {bpm:.0f}" if bpm else "BPM: --"
    cv2.putText(frame, text_bpm, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Status: {status}", (30, 95), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.putText(frame, f"Signal quality: {quality:.2f}   Camera fps: {fps:.1f}",
                (30, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if not len(faces):
        cv2.putText(frame, "No face detected - face the camera, keep still",
                    (30, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Heart Rate Monitor (Esc to quit)", frame)
    frame_no += 1
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
