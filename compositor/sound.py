"""What the orb hears: how strong the bass and the upper voice of a sound are, over time."""
import subprocess

import numpy as np

from .video import ClipError

RATE = 120  # values per second


def _follow(x, attack=0.012, release=0.11):
    up, down = 1 - np.exp(-1 / (RATE * attack)), 1 - np.exp(-1 / (RATE * release))
    out, y = np.empty_like(x), 0.0
    for i, v in enumerate(x):
        y += (v - y) * (up if v > y else down)
        out[i] = y
    return out


def _ease(x, seconds):
    """Rounds off every jump, without delay."""
    t = np.arange(-round(3 * seconds * RATE), round(3 * seconds * RATE) + 1) / RATE
    k = np.exp(-0.5 * (t / seconds) ** 2)
    return np.convolve(np.pad(x, len(t) // 2, mode="edge"), k / k.sum(), "valid")


def listen(path, lead=0.0, ease=0.0):
    """→ {rate, low, high}, both 0..1 against the loudest moments of the file; `lead` seconds of silence come first.
    `ease` seconds of smoothing: 0 follows every hit, 0.5 and up only breathes with the sound."""
    sr = 48000
    done = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True)
    y = np.frombuffer(done.stdout, np.float32)
    if done.returncode or not len(y):
        raise ClipError(f"Cannot read sound from {path}: {done.stderr.decode().strip()[-200:]}")
    size, hop = 2048, sr // RATE
    y = np.pad(y, (size // 2, size))
    window, f = np.hanning(size), np.fft.rfftfreq(size, 1 / sr)
    bands = []
    for lo, hi in ((25, 180), (350, 6000)):
        pick = (f >= lo) & (f < hi)
        e = np.array([np.sqrt((np.abs(np.fft.rfft(y[i:i + size] * window))[pick] ** 2).sum()) for i in range(0, len(y) - size, hop)])
        e = np.clip(e / max(np.percentile(e, 97), 1e-6), 0, 1.2) ** 1.8  # wider steps between quiet and loud
        e = np.concatenate([np.zeros(round(lead * RATE)), _follow(e)])
        bands.append((_ease(e, ease) if ease > 0 else e).round(4).tolist())
    return {"rate": RATE, "low": bands[0], "high": bands[1]}
