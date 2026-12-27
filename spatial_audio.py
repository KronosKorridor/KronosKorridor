"""Spatial audio: every sound gets a place. For headphones OpenAL Soft (part of Panda3D) computes binaural sound with HRTF; the reverb is made in reverb.py."""

import os
import numpy as np
from panda3d.core import Filename

MAX_HISSING = 16  # at most this many balls hiss at the same time, the loudest first


EARS = 15.0  # ear distance in cm the head data was measured with


def heads(source, target, cm):
    """Writes the HRTF data with a different ear distance: the travel times to both ears grow with the distance (format MinPHR02 of OpenAL Soft)"""
    b = bytearray(open(source, 'rb').read())
    kind_code, sides, length, fields = b[12:16]
    o, n = 16, 0
    for _ in range(fields):
        e = b[o + 2]
        n += sum(b[o + 3 : o + 3 + e])
        o += 3 + e
    o += n * length * (2, 3)[kind_code] * (sides + 1)
    z = np.frombuffer(b, np.uint8, n * (sides + 1), o)
    b[o : o + len(z)] = np.clip(np.rint(z * (cm / EARS)), 0, 62).astype(np.uint8).tobytes()
    with open(target, 'wb') as f:
        f.write(b)


def configure_openal(folder, headphones, ears=EARS, source=None):
    """must run before the first sound: OpenAL Soft reads this file at startup"""
    try:
        o = os.path.join(folder, 'heads')
        os.makedirs(o, exist_ok=True)
        path = os.path.join(folder, 'spatial_audio.ini')
        settings = 'Built-In 48000hz'
        if headphones and source:
            heads(source, os.path.join(o, 'ears.mhr'), ears)
            settings = 'ears'
        with open(path, 'w', encoding='utf-8') as f:
            f.write(
                '[general]\nhrtf = %s\nstereo-mode = %s\nhrtf-paths = %s,\ndefault-hrtf = %s\nfrequency = 48000\nsources = 128\nresampler = cubic\n[reverb]\nboost = -5\n'
                % (*(('true', 'headphones') if headphones else ('false', 'speakers')), o, settings)
            )
        os.environ['ALSOFT_CONF'] = path
        os.environ.pop('ALSOFT_DEFAULT_REVERB', None)  # the reverb comes from reverb.py, matching the room size
    except (OSError, ValueError, IndexError):
        pass


class SpatialAudio:
    def __init__(self, game, hiss_paths):
        self.s = game
        self.ear, self.front, self.rise = np.zeros(3), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
        self.m = game.sfxManagerList[0]
        self.m.setConcurrentSoundLimit(0)
        self.free = [self.load(hiss_paths[i % len(hiss_paths)], 1.0) for i in range(MAX_HISSING)]
        self.hiss = {}
        for a in self.free:
            a.setLoop(True)

    def load(self, path, near=2.2):
        a = self.s.loader.loadSound(self.m, Filename.fromOsSpecific(path), positional=True)
        a.set3dMinDistance(near)
        return a

    @staticmethod
    def apply(a, p):
        a.set3dAttributes(float(p[0]), float(p[1]), float(p[2]), 0, 0, 0)

    def hear(self, eye, facing, character, me):
        """Ears: at the head in first person, otherwise between camera and character, facing the same way as the camera"""
        b = facing / max(1e-6, float(np.linalg.norm(facing)))
        o = eye
        if not me:
            w = character - eye
            l = float(np.linalg.norm(w))
            o = eye + w * max(0.0, 1 - 1.3 / max(l, 1.3))
        r = np.cross(b, [0, 0, 1.0])
        r = r / max(1e-6, float(np.linalg.norm(r)))
        h = np.cross(r, b)
        self.ear, self.front, self.rise = o, b, h
        self.m.audio3dSetListenerAttributes(*map(float, o), 0, 0, 0, *map(float, b), *map(float, h))
        self.m.update()

    def own(self, forward, low):
        """A place fixed to her own head: stays exactly in the middle when looking around"""
        return self.ear + self.front * forward - self.rise * low

    def hissing(self, dt, balls, volume):
        """Every growing ball hisses at its place, the faster it grows the louder"""
        wanted = {}
        for b in balls:
            old = getattr(b, 'heard_r', b.r)
            b.heard_r = b.r
            v = max(0.0, b.r - old) / max(dt, 1e-4)
            b.pull = getattr(b, 'pull', 0.0) + (min(1.0, v / 0.03) ** 0.5 - getattr(b, 'pull', 0.0)) * (
                1 - np.exp(-dt * 7)
            )
            if b.pull > 0.06 and volume > 0:
                wanted[id(b)] = (b.pull / max(1.0, float(np.linalg.norm(b.pos - self.ear))), b)
        attached = dict(
            sorted(wanted.items(), key=lambda q: -q[1][0] * (1.4 if q[0] in self.hiss else 1.0))[:MAX_HISSING]
        )
        for i in [i for i in self.hiss if i not in attached]:
            a = self.hiss.pop(i)
            a.stop()
            self.free.append(a)
        for i, (_, b) in attached.items():
            new = i not in self.hiss
            if new:
                self.hiss[i] = self.free.pop(0)
            a = self.hiss[i]
            self.apply(a, b.pos)
            a.setVolume(float(min(1.0, 0.55 * volume * b.pull)))
            if new:
                a.setPlayRate(float(1.12 - 0.9 * min(0.3, b.r) + 0.12 * np.sin(b.seed)))
                a.play()
