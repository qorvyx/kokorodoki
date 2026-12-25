"""Speed for engines without a speed input: WSOLA time-stretch that keeps the pitch"""

import numpy as np

from kokorodoki.config import SAMPLE_RATE

FRAME_MS = 30.0
TOLERANCE_MS = 10.0


def stretch(
    audio: np.ndarray, speed: float, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """The audio played speed times faster, at the same pitch"""
    if speed == 1:
        return audio
    x = np.asarray(audio, dtype=np.float32)
    target = int(round(len(x) / speed))
    if len(x) == 0:
        return x
    n = int(sample_rate * FRAME_MS / 1000) // 2 * 2
    hs = n // 2
    ha = hs * speed
    tol = int(sample_rate * TOLERANCE_MS / 1000)
    # Periodic Hann: sums to 1 at 50% overlap, so the loudness is kept
    win = np.hanning(n + 1)[:n].astype(np.float32)
    pad = tol + n
    tail = pad + 2 * n + int(np.ceil(2 * ha))
    xp = np.concatenate([np.zeros(pad, np.float32), x, np.zeros(tail, np.float32)])
    # Frame k is centred on input sample k * ha
    start = pad - hs
    frames = int(np.ceil(len(x) / ha)) + 1
    y = np.zeros(frames * hs + n, np.float32)
    delta = 0
    for k in range(frames):
        a = start + int(round(k * ha)) + delta
        y[k * hs : k * hs + n] += win * xp[a : a + n]
        # Next frame: the spot near its nominal place that best continues this one
        natural = xp[a + hs : a + hs + n]
        nominal = start + int(round((k + 1) * ha))
        region = xp[nominal - tol : nominal + tol + n]
        delta = int(np.argmax(np.correlate(region, natural, "valid"))) - tol
    out = y[hs : hs + target]
    if len(out) < target:
        out = np.pad(out, (0, target - len(out)))
    return out
