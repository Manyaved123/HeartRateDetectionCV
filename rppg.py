"""Signal processing for remote photoplethysmography (rPPG).

Each heartbeat slightly changes how much light the skin absorbs, which shows
up as a tiny periodic change in the green channel of a face video. This module
turns a noisy series of green-channel averages into a heart-rate estimate.

Steps:
  1. resample the samples onto an even time grid, using the real timestamps
     (webcams rarely deliver exactly the fps they advertise)
  2. remove the slow trend (lighting drift, small head movements)
  3. band-pass filter to 0.7-4.0 Hz, i.e. 42-240 beats per minute
  4. take the frequency with the strongest power in that band -> BPM
"""
import numpy as np
from scipy.signal import butter, filtfilt, detrend

MIN_BPM, MAX_BPM = 42, 240
LOW_HZ, HIGH_HZ = MIN_BPM / 60.0, MAX_BPM / 60.0


def resample_uniform(values, times, fs=None):
    """Interpolate irregularly timed samples onto a uniform grid."""
    times = np.asarray(times, float)
    values = np.asarray(values, float)
    duration = times[-1] - times[0]
    if fs is None:
        fs = (len(times) - 1) / duration
    grid = np.arange(times[0], times[-1], 1.0 / fs)
    return np.interp(grid, times, values), fs


def bandpass(x, fs, low=LOW_HZ, high=HIGH_HZ, order=3):
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, min(high / nyq, 0.99)], btype="band")
    return filtfilt(b, a, x)


def estimate_bpm(values, times, min_seconds=5.0):
    """Return (bpm, filtered_signal, signal_quality) or (None, None, 0)
    if there is not enough data yet.

    signal_quality = share of in-band spectral power at the peak frequency
    (higher = cleaner pulse; below ~0.15 the estimate is unreliable).
    """
    if len(values) < 30 or times[-1] - times[0] < min_seconds:
        return None, None, 0.0
    x, fs = resample_uniform(values, times)
    x = detrend(x)
    if np.std(x) == 0:
        return None, None, 0.0
    x = (x - x.mean()) / x.std()
    filtered = bandpass(x, fs)

    # zero-padded FFT for finer frequency resolution
    n = max(len(filtered), int(fs * 60))
    spectrum = np.abs(np.fft.rfft(filtered * np.hanning(len(filtered)), n=n)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
    if not band.any():
        return None, None, 0.0
    peak = np.argmax(spectrum[band])
    bpm = freqs[band][peak] * 60.0
    # quality: power within +-0.1 Hz of the peak / total in-band power
    near = band & (np.abs(freqs - freqs[band][peak]) <= 0.1)
    quality = spectrum[near].sum() / spectrum[band].sum()
    return float(bpm), filtered, float(quality)


def status_for(bpm):
    if bpm is None:
        return "Analyzing..."
    if bpm < 60:
        return "Low"
    if bpm <= 100:
        return "Normal"
    return "Elevated"
