import cv2
import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

# Face detector
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)

signal = []
fps = 30

plt.ion()
fig, ax = plt.subplots()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    bpm = 0
    status = "Analyzing..."

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        fx = x + int(w * 0.3)
        fy = y + int(h * 0.1)
        fw = int(w * 0.4)
        fh = int(h * 0.15)

        roi = frame[fy:fy+fh, fx:fx+fw]
        cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (0, 255, 0), 2)

        if roi.size != 0:
            green = roi[:, :, 1]
            avg = np.mean(green)

            signal.append(avg)

            if len(signal) > 300:
                signal.pop(0)

            if len(signal) > 100:
                data = np.array(signal)

                # Normalize
                data = (data - np.mean(data)) / np.std(data)

                # Smooth (moving average)
                smooth = np.convolve(data, np.ones(5)/5, mode='valid')

                # Peak detection
                peaks, _ = find_peaks(smooth, distance=10)

                bpm = len(peaks) * (60 / (len(signal)/fps))

                # Status logic
                if bpm < 60:
                    status = "Low"
                elif 60 <= bpm <= 100:
                    status = "Normal"
                elif bpm > 100:
                    status = "Elevated"

                # Plot signal
                ax.clear()
                ax.plot(smooth)
                ax.set_title("Pulse Signal")
                plt.pause(0.01)

    cv2.putText(frame, f'BPM: {int(bpm)}',
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.putText(frame, f'Status: {status}',
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 0), 2)

    cv2.imshow("Heart Rate Monitor PRO", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()