"""Checks the BPM estimator on synthetic signals with a known heart rate.
Run:  python test_rppg.py
"""
import numpy as np
from rppg import estimate_bpm


def synthetic(bpm, seconds=10, fps=28.7, noise=0.5, drift=2.0, jitter=0.004, seed=0):
    """Green-channel-like signal: weak pulse + slow lighting drift + noise,
    sampled with irregular timestamps like a real webcam."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fps)
    t = np.cumsum(1 / fps + rng.normal(0, jitter, n))
    pulse = 0.3 * np.sin(2 * np.pi * bpm / 60 * t)
    trend = drift * np.sin(2 * np.pi * 0.05 * t)
    return 120 + pulse + trend + rng.normal(0, noise, n), t


def test_recovers_known_rates():
    for true_bpm in [55, 72, 95, 130]:
        v, t = synthetic(true_bpm)
        bpm, _, q = estimate_bpm(v, t)
        assert abs(bpm - true_bpm) < 4, (true_bpm, bpm)
        print(f"true {true_bpm:>3} bpm -> estimated {bpm:5.1f} bpm (quality {q:.2f})")


def test_needs_enough_data():
    v, t = synthetic(72, seconds=2)
    assert estimate_bpm(v, t)[0] is None


def test_naive_peak_counting_is_worse():
    """The original method (count peaks, assume 30 fps) on the same signal."""
    from scipy.signal import find_peaks
    v, t = synthetic(72)
    d = (v - v.mean()) / v.std()
    smooth = np.convolve(d, np.ones(5) / 5, mode="valid")
    peaks, _ = find_peaks(smooth, distance=10)
    naive = len(peaks) * (60 / (len(v) / 30))
    new, _, _ = estimate_bpm(v, t)
    print(f"true 72 bpm -> old method {naive:.0f} bpm, new method {new:.1f} bpm")
    assert abs(new - 72) < abs(naive - 72)


if __name__ == "__main__":
    test_recovers_known_rates()
    test_needs_enough_data()
    test_naive_peak_counting_is_worse()
    print("all tests passed")
