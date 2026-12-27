"""If a ball sticks over the mouth, voice and breath sound muffled: the recordings exist a second time for this, with the mouth closed."""

import glob, os, wave
import numpy as np
from balls import MOUTH
from reverb import SR, read_wav

VERSION = 'mouth3'


def _filter(x, breath):
    """voice: only humming through the nose, the consonants disappear. Breath: a narrow snort through the nose"""
    n = len(x)
    N = 1 << int(np.ceil(np.log2(n + SR // 10)))
    f = np.maximum(np.fft.rfftfreq(N, 1 / SR), 1.0)
    X = np.fft.rfft(x, N)
    ridge = lambda m, b: np.exp(-((np.log2(f / m) / b) ** 2))
    low = lambda g, k: 1 / np.sqrt(1 + (f / g) ** (2 * k))
    rise = 1 / (1 + (60 / f) ** 4)
    w = (
        low(1500, 3) * (0.25 + 1.5 * ridge(850, 0.55)) * rise
        if breath
        else low(700, 4) * (0.6 + 1.5 * ridge(400, 0.5)) * (1 - 0.7 * ridge(900, 0.25)) / (1 + (170 / f) ** 4)  # high enough to stay a woman's voice
        + 0.060 * ridge(1500, 0.3)
        + 0.012 * ridge(2300, 0.25)
    )
    y = np.fft.irfft(X * w, N)[:n]
    volume = np.sqrt((x**2).mean()) * (0.80 if breath else 1.15)
    y *= volume / max(1e-6, np.sqrt((y**2).mean()))
    if not breath:
        y *= 0.35 + 0.65 * np.clip(np.arange(n) / (SR * 0.09), 0, 1) ** 0.7  # the sound first builds up behind the ball
    if not breath:
        y = np.tanh(y * 1.6) / 1.6  # no outward pressure: points become soft
    r = min(n // 4, SR // 100)
    y[:r] *= np.linspace(0, 1, r)
    y[-r:] *= np.linspace(1, 0, r)
    return y / max(1.0, abs(y).max() / 0.97)


def generate(data, folder):
    """create the muffled versions of all voice and breath recordings (first launch only); returns (name, file)"""
    o = os.path.join(folder, VERSION)
    os.makedirs(o, exist_ok=True)
    L = []
    for p in sorted(glob.glob(os.path.join(data, 'voice_*.ogg')) + glob.glob(os.path.join(data, 'breath_*.ogg'))):
        name = os.path.basename(p)[:-4]
        target = os.path.join(o, name.replace('_', '_muffled-') + '.wav')
        if not os.path.exists(target):
            y = _filter(read_wav(p), name.startswith('breath'))
            with wave.open(target + '.new', 'wb') as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes((y * 32767).astype('<i2').tobytes())
            os.replace(target + '.new', target)
        L.append(('muffled-' + name.split('_')[1].rstrip('0123456789'), target))
    return L


def covered(body, balls, player_pos, previous):
    """Is a ball lying on the mouth? Once it is there, it may slip a little"""
    j = body.index['head']
    m = body.to_world(j, body.heads[j] + MOUTH) + player_pos
    return any(
        not b.dying
        and b.kind in (1, 2)
        and (
            b.kind == 2
            and b.mouth
            or float(np.linalg.norm(b.pos - m)) < b.r * (1.08 if previous else 0.96) + (0.02 if previous else 0.008)
        )
        for b in balls
    )
