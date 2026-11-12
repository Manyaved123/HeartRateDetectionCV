# Heart Rate Detection from a Webcam (rPPG)

Contactless heart-rate measurement with an ordinary webcam, using **remote photoplethysmography (rPPG)**. Each heartbeat pushes blood into the skin and changes how much green light it absorbs. That change is invisible to the eye but measurable in video.

## How it works

```
webcam frame ─► face detection (Haar cascade) ─► forehead region ─► mean green value
                                                                        │
             last ~10 s of samples (with real timestamps) ◄──────────────┘
                    │
                    ├─ resample to an even time grid (webcams don't run at exactly 30 fps)
                    ├─ detrend (removes slow lighting / movement drift)
                    ├─ band-pass filter 0.7–4 Hz  (= 42–240 BPM)
                    └─ FFT → strongest frequency in band → BPM
```

- **Forehead ROI:** few facial muscles, little hair, good blood supply, so a cleaner signal.
- **Spectral (FFT) estimate** rather than counting peaks, which is much less sensitive to noise.
- **Signal-quality score** (share of in-band power at the peak). Estimates below 0.15 are ignored.
- **Median of recent estimates** for a stable on-screen value.
- Live display of BPM, status (Low / Normal / Elevated), signal quality, measured camera fps, and the filtered pulse waveform.

## Accuracy check (synthetic signals)

`test_rppg.py` builds green-channel-like signals with a *known* heart rate, slow lighting drift, noise and irregular frame timing, then checks the estimator:

| True BPM | Estimated | Old peak-counting method |
|---|---|---|
| 55 | 55.0 | – |
| 72 | 72.0 | 119 |
| 95 | 94.0 | – |
| 130 | 129.0 | – |

These are synthetic tests. Real-world accuracy depends on lighting, skin tone, motion and camera quality, and should be validated against a pulse oximeter or chest strap.

## Run it

```bash
pip install -r requirements.txt
python test_rppg.py     # check the signal processing
python main.py          # live webcam (press Esc to quit)
```

For best results, sit still in even, bright, non-flickering light, face the camera, and wait about 10 seconds for the first reading.

## Project structure

```
main.py          webcam loop: face + forehead detection, display
rppg.py          signal processing: resampling, filtering, FFT heart-rate estimate
test_rppg.py     tests on synthetic signals with known heart rate
haarcascade_frontalface_default.xml   fallback face-detector model
```

## Limitations and next steps

- Sensitive to head motion and changing light. Possible next steps: chrominance-based methods (CHROM / POS) that combine all three colour channels, and face landmarks (e.g. MediaPipe) for a steadier ROI.
- Validate against a reference device and report the error (MAE) on a public rPPG dataset such as UBFC-rPPG.

> For educational use only. This is not a medical device.

## Tech

Python · OpenCV · NumPy · SciPy · Matplotlib
