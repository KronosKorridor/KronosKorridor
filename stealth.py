"""Stealth mode: the corridor lies in half darkness and searchlights sweep across the floor. The cannons only fire when a light catches you while you are moving.
Stand still or crawl through slowly and you stay unseen; between the lights you may run."""

import math
import numpy as np
from panda3d.core import BitMask32, ColorBlendAttrib, LVector3f, LVector4f
from balls import HALF_WIDTH, HEIGHT
from traps import SEGMENT_LENGTH, box

FIRST = 16.0  # distance of the first light (m)
HIDE_FROM_MIRROR, DARK = BitMask32.bit(3), 0.42  # brightness of the ceiling light
CALM, SNEAK = 0.35, 1.7  # below this speed nobody sees you; up to here you are noticed only slowly


class Stealth:
    def __init__(self, game):
        self.s = game
        self.all_items = []
        self.shapes = None
        self.reset()

    def reset(self):
        for f in self.all_items:
            f['np'].removeNode()
        self.all_items = []
        self.next_y = FIRST
        self.dark = DARK
        self.seen, self.alarm, self.count, self.in_light = 0.0, 0.0, 0, False

    def _light_cone(self, parent):
        """visible cone of light and its spot on the floor"""
        if self.shapes is None:
            a = np.linspace(0, 2 * math.pi, 41)
            V = np.array([[math.cos(w), math.sin(w), t] for t in (0.0, 0.5, 1.0) for w in a])
            F = [
                q
                for k in (0, 41)
                for i in range(k, k + 40)
                for q in ((i, i + 1, i + 41), (i + 1, i + 42, i + 41))
            ]
            disc = np.array([[0, 0, 0]] + [[1.12 * math.cos(w), 1.12 * math.sin(w), 0] for w in a])
            G = [(0, i, i + 1) for i in range(1, 41)]
            self.shapes = []
            for kind, v, f in ((1.0, V, F), (0.0, disc, G)):
                p = self.s.traps.mesh('light', np.array(f), vertex=v)
                p.setShader(self.s.sh['searchlight'])
                p.setShaderInputs(is_cone=kind, to=LVector4f(0, 0, 0, 1))
                p.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OOne, ColorBlendAttrib.OOne))
                p.setBin('fixed', 20)
                p.setDepthWrite(False)
                p.setTwoSided(True)
                p.hide(HIDE_FROM_MIRROR)
                self.shapes.append(p)
        lamp = self.s.traps.add_mesh(parent, [box((-0.12, -0.12, 0), (0.12, 0.12, 0.12)), box((-0.07, -0.07, -0.02), (0.07, 0.07, 0), 3)])
        return self.shapes[0].copyTo(parent), self.shapes[1].copyTo(parent), lamp

    def add_light(self, y=None, amplitude=None):
        """A lamp under the ceiling with a cone of light; `phase` moves it from side to side or forwards and backwards"""
        s, r = self.s, self.s.rng
        y = self.next_y if y is None else y
        n = s.render.attachNewNode('searchlight')
        level = min(1.0, y / 400)
        f = dict(
            np=n,
            y=y,
            r=r.uniform(0.95, 1.25) + 0.25 * level,
            t=r.uniform(0, 6.28),
            speed=r.choice((-1, 1)) * (r.uniform(0.6, 0.95) + 0.5 * level),
            along=r.random() < 0.35,
            amplitude=amplitude if amplitude is not None else HALF_WIDTH - 0.9,
            place=np.zeros(2),
        )
        f['cone'], f['spot'], f['lamp'] = self._light_cone(n)
        self.all_items.append(f)
        self.next_y = y + max(4.2, r.uniform(6.5, 9.0) - 2.5 * level)
        return f

    def update(self, dt, running, endless=True):
        s = self.s
        while endless and self.next_y < s.y + 44:
            self.add_light()
        for f in [f for f in self.all_items if f['y'] < s.y - 14 and endless]:
            f['np'].removeNode()
            self.all_items.remove(f)
        speed = float(np.hypot(*s.v))
        caught = False
        for f in self.all_items:
            f['t'] += dt * f['speed'] * (0.35 if self.alarm > 0 else 1.0)  # after an alarm the lights search more slowly
            a = math.sin(f['t']) * f['amplitude']
            f['place'][:] = (0.45 * a, f['y'] + 0.8 * a) if f['along'] else (a, f['y'] + 0.7 * math.sin(f['t'] * 0.53))
            if math.hypot(s.x - f['place'][0], s.y - f['place'][1]) < f['r'] + 0.10:
                caught = True
        self.in_light = caught
        moving = speed > CALM or s.z > 0 or s.struggle > 0
        self.alarm = max(0.0, self.alarm - dt)
        if caught and moving and running and s.struggle <= 0:
            self.seen += dt * (0.7 if speed < SNEAK and s.z <= 0 else 3.4)
        else:
            self.seen = max(0.0, self.seen - dt * 0.45)
        if self.seen >= 1:
            self.seen, self.alarm = 0.0, 3.0
            self.count += 1
            self.fire()

    def fire(self):
        """Discovered: the nearest cannons fire one after another"""
        s = self.s
        s.info_time = 2.0
        s.t_info.setText('Spotted!')
        s.play_sound('gate', 0.8, 0.7)
        s.voice('startle', 0.6)
        near = sorted(s.segments, key=lambda z: abs(z['i'] * SEGMENT_LENGTH + 1.5 - s.y - 1.5))[:3]
        for i, (z, q) in enumerate([(z, q) for z in near for q in (0, 1)][: 4 + (s.distance > 120) + (s.distance > 240)]):
            z['charging'][q] = 0.45 + 0.24 * i

    def draw(self, dt):
        s = self.s
        near = min(self.all_items, key=lambda f: math.hypot(s.x - f['place'][0], s.y - f['place'][1]), default=None)
        for f in self.all_items:
            x, y = map(float, f['place'])
            hot = f['r'] + 0.10 > math.hypot(s.x - x, s.y - y) and self.seen > 0
            red = 1.0 if self.alarm > 0 or hot else 0.0
            f['spot'].setPos(x, y, 0.014)
            f['spot'].setScale(f['r'], f['r'], 1)
            f['lamp'].setPos(0, f['y'], HEIGHT - 0.12)
            v = np.array([x, y - f['y'], -(HEIGHT - 0.12)])
            f['cone'].setPos(0, f['y'], HEIGHT - 0.12)
            f['cone'].setShaderInput('to', LVector4f(*map(float, v), f['r']))
            f['np'].setShaderInput('tone', LVector3f(1.0, 0.10, 0.07) if red else LVector3f(0.55, 0.85, 1.0))
        s.render.setShaderInput('blackout', self.dark)
        if near is not None and abs(near['y'] - s.y) < 12:  # the nearest one really lights up her and the room
            x, y = map(float, near['place'])
            u = np.array([x, y - near['y'], -(HEIGHT - 0.12)])
            u /= np.linalg.norm(u)
            s.render.setShaderInputs(
                lamp=LVector4f(0, near['y'], HEIGHT - 0.12, 0.55), lamp_dir=LVector3f(*map(float, u))
            )

    def text(self):
        s = self.s
        eye = 'IN THE LIGHT - freeze!' if self.in_light else 'hidden'
        return f'{int(s.distance)} m', f'{eye}   ·   spotted {self.count}   ·   BEST {int(s.best)} m'
