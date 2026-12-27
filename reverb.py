"""Room reverb by room size: the measurements of the room give a response (first echoes of the walls, then dense reverb); every
recording is convolved with it in the background and plays quietly next to the dry sound. Small chambers sound short and dense, large
rooms and the corridor later and longer. The reverb comes from all sides; the direction is still given by the dry sound.
"""

import os, shutil, threading, wave
import numpy as np
from panda3d.core import Datagram, Filename, MovieAudio

SR, SPEED_OF_SOUND, HIGH, ABSORPTION = (
    24000,
    343.0,
    3.55,
    0.15,
)  # sample rate, speed of sound, ceiling height, absorption of the metal walls


def response(width, length, gait=False):
    """Room response (stereo) of a room in m; corridor = without end walls"""
    V, F = width * length * HIGH, 2 * (width * length + length * HIGH + (0 if gait else width * HIGH))
    absorption = F * ABSORPTION
    duration = 0.161 * V / absorption * (1.7 if gait else 1.0)
    n = int(SR * min(3.2, duration * 1.15 + 0.1))
    h = np.zeros((2, n))
    r = np.random.default_rng(5)
    # first echoes: mirror images of the source at walls, floor and ceiling
    q, o = np.array([0.12 * width, 1.4, 1.4]), np.array([-0.10 * width, -0.6, 1.5])
    L = np.array([width, length, HIGH])
    I = range(-3, 4)
    for i in I:
        for j in ([0] if gait else I):
            for k in I:
                m = np.array([i, j, k])
                count = abs(m).sum()
                if not 0 < count <= 4:
                    continue
                p = np.where(m % 2 == 0, q, -q)
                p[2] = q[2] if k % 2 == 0 else HIGH - q[2]
                p = p + m * L
                w = p - o
                d = float(np.linalg.norm(w))
                side = w[0] / d
                for c, s in ((0, -1), (1, 1)):
                    t = int((d / SPEED_OF_SOUND + 0.0003 * (1 - s * side)) * SR)
                    if t < n:
                        h[c, t] += 0.42 * (1 + 0.6 * s * side) * 0.86**count / d
    # reverb: noise that fades with fewer highs; sets in when the echoes get dense
    t = np.arange(n) / SR
    start = np.sqrt(V) / 1000 * 1.3
    on = np.clip((t - start * 0.4) / start, 0, 1) ** 1.5
    f = np.fft.rfftfreq(n, 1 / SR)
    strength = np.sqrt(0.11 * (36.0 / absorption) ** 0.7)
    for c in (0, 1):
        x = np.fft.rfft(r.normal(size=n))
        s = sum(
            np.fft.irfft(x * np.exp(-((np.log2(np.maximum(f, 20) / m) / 0.9) ** 2)), n)
            * 10 ** (-3 * t / (duration * z))
            * a
            for m, z, a in ((250, 1.1, 0.8), (1000, 1.0, 1.0), (3500, 0.62, 0.7), (8000, 0.32, 0.35))
        )
        s *= on
        h[c] += s * strength / np.sqrt((s**2).sum())
    return h, duration


def read_wav(path):
    """Unpack a recording with Panda: mono, SR"""
    a = MovieAudio.get(Filename.fromOsSpecific(path)).open()
    k, sr = a.audioChannels(), a.audioRate()
    parts = []
    total_mass = int(a.length() * sr) + sr // 10
    while sum(map(len, parts)) < total_mass * k:
        g = Datagram()
        a.readSamples(4096, g)
        b = np.frombuffer(g.getMessage(), '<i2')
        if not len(b):
            break
        parts.append(b)
    x = np.concatenate(parts)[: int(a.length() * sr) * k].reshape(-1, k).mean(1) / 32768
    m = int(len(x) * SR / sr)
    return np.interp(np.arange(m) * sr / SR, np.arange(len(x)), x)


class Reverb:
    def __init__(self, game, folder):
        self.s = game
        self.folder = folder
        self.paths = {}
        self.da = {}
        self.name = None
        self.running = 0
        self.dried = {}

    def knows(self, play_sound, path):
        self.paths[id(play_sound)] = path

    def room(self, width, length, gait=False):
        """new room: create the reverb versions in the background, take finished ones from the cache"""
        name = 'gait' if gait else f'{width:.1f}x{length:.1f}'
        if name == self.name:
            return
        self.name = name
        self.da = {}
        self.running += 1
        threading.Thread(target=self._compute, args=(name, width, length, gait, self.running), daemon=True).start()

    def _compute(self, name, width, length, gait, running):
        try:
            o = os.path.join(self.folder, name)
            os.makedirs(o, exist_ok=True)
            os.utime(o)
            h = None
            old = sorted((q.path for q in os.scandir(self.folder) if q.is_dir()), key=os.path.getmtime)[
                :-4
            ]  # keep only the last four rooms
            for q in old:
                shutil.rmtree(q, ignore_errors=True)
            for p in sorted(set(self.paths.values())):
                if running != self.running:
                    return
                target = os.path.join(o, os.path.basename(p)[:-4] + '.wav')
                if not os.path.exists(target):
                    if h is None:
                        h, _ = response(width, length, gait)
                    if p not in self.dried:
                        self.dried[p] = read_wav(p).astype('f4')
                    x = self.dried[p]
                    n = len(x) + h.shape[1]
                    N = 1 << int(np.ceil(np.log2(n)))
                    X = np.fft.rfft(x, N)
                    y = np.stack([np.fft.irfft(X * np.fft.rfft(c, N), N)[:n] for c in h], 1)
                    with wave.open(target + '.new', 'wb') as w:
                        w.setnchannels(2)
                        w.setsampwidth(2)
                        w.setframerate(SR)
                        w.writeframes((np.clip(y, -1, 1) * 32767).astype('<i2').tobytes())
                    os.replace(target + '.new', target)
                if running == self.running:
                    self.da[p] = target
        except Exception as e:
            print('No reverb:', e)

    def play_clip(self, play_sound, volume, rise):
        p = self.paths.get(id(play_sound))
        a = self.da.get(p)
        if a is None or volume <= 0:
            return
        if isinstance(a, str):
            a = self.da[p] = self.s.loader.loadSfx(Filename.fromOsSpecific(a))
        a.setVolume(float(min(1.0, volume)))
        a.setPlayRate(rise)
        a.play()
