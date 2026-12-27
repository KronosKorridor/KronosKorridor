"""Creates the sounds on first launch (hum, gate, end, hiss). Everything else is a recording in data/."""

import os, wave
import numpy as np

SR = 32000


def write_pose(path, a, volume=0.8):
    a = a / max(abs(a).max(), 1e-6) * volume
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((a * 32767).astype('<i2').tobytes())


def low(a, n):
    return np.convolve(a, np.hanning(n) / np.hanning(n).sum(), 'same')


def generate(folder):
    os.makedirs(folder, exist_ok=True)
    for q in range(3):  # quiet hiss of gas flowing in, loops seamlessly
        path = os.path.join(folder, f'hiss{q}.wav')
        if os.path.exists(path):
            continue
        g = np.random.default_rng(20 + q)
        n = SR * 3
        f = np.fft.rfftfreq(n, 1 / SR)
        m = 5200 + 900 * q
        shell = np.exp(-((np.log(np.maximum(f, 1) / m) / 0.55) ** 2)) + 0.25 * np.exp(-(((f - m * 1.55) / 700) ** 2))
        a = np.fft.irfft(np.fft.rfft(g.normal(size=n)) * shell, n)
        w = np.fft.irfft(np.fft.rfft(g.normal(size=n)) * np.exp(-((f / 9) ** 2)), n)
        write_pose(path, a * (1 + 0.16 * w / abs(w).max()), 0.6)
    if os.path.exists(os.path.join(folder, 'gate.wav')):
        return
    r = np.random.default_rng(3)
    t = lambda s: np.arange(int(SR * s)) / SR
    p = lambda n: os.path.join(folder, n + '.wav')
    x = t(1.6)
    write_pose(
        p('end'),
        (np.sin(2 * np.pi * (70 * x - 12 * x**2)) + 0.5 * np.sin(2 * np.pi * (105 * x - 20 * x**2))) * np.exp(-x * 2)
        + low(r.normal(size=len(x)), 200) * 3 * np.exp(-x * 3),
    )
    n = SR * 4
    x = np.arange(n) / SR
    write_pose(
        p('hum'),
        np.sin(2 * np.pi * 50 * x)
        + 0.5 * np.sin(2 * np.pi * 100 * x)
        + 0.25 * np.sin(2 * np.pi * 150.25 * x) * np.sin(2 * np.pi * 0.5 * x),
        0.35,
    )
    x = t(0.9)
    write_pose(
        p('gate'),
        sum(np.sin(2 * np.pi * f * x) * np.exp(-x * 4) * (x > i * 0.09) for i, f in enumerate((440, 554, 659, 880))),
        0.5,
    )
