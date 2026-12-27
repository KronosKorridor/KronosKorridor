"""Three game modes: blackout (corridor with a flashlight), escape room (pressure plates need balls as weight) and shrinking chamber (the walls close in)."""

import math
import numpy as np
from panda3d.core import LVector3f, LVector4f
from balls import ON_WALL, HEIGHT
from chamber import WORLD
from traps import box, RED

brighter, PANEL = 1, 0


class Blackout:
    def __init__(self, game):
        self.s = game
        self.reset()

    def reset(self):
        self.time = 0.0
        self.light = 1.0
        self.next_one = 24.0
        self.r = None
        self.s.render.setShaderInputs(blackout=1.0, lamp=LVector4f(0))

    def update(self, dt):
        """First the light flickers, then it is off; now and then the power returns for a moment"""
        self.time += dt
        t = self.time
        zigzag = math.sin(t * 37) + math.sin(t * 23.3) > 0.1
        if self.s.mode == 'end':
            wanted = 0.45
        elif t < 1.3:
            wanted = 1.0
        elif t < 2.6:
            wanted = 1.0 if zigzag else 0.15
        elif t > self.next_one:
            wanted = 0.7 if zigzag else 0.1
            self.next_one = t + self.s.rng.uniform(20, 34) if t > self.next_one + 0.9 else self.next_one
        else:
            wanted = 0.0
        self.light += (wanted - self.light) * (1 - math.exp(-dt * 30))

    def draw(self, dt, eye, u):
        """the flashlight shines where you look"""
        s = self.s
        u = u / max(1e-6, float(np.linalg.norm(u)))
        self.r = u if self.r is None else self.r + (u - self.r) * (1 - math.exp(-dt * 18))
        self.r = self.r / np.linalg.norm(self.r)
        sideways = np.array([math.cos(s.yaw), math.sin(s.yaw), 0.0])
        place = (
            eye + sideways * 0.16 - [0, 0, 0.14]
            if s.pov
            else np.array([s.x, s.y, max(0.35, 1.32 - 0.55 * min(2.0, s.lying))]) + sideways * 0.20 + self.r * 0.22
        )
        s.render.setShaderInputs(
            blackout=max(0.045, self.light),
            lamp=LVector4f(*map(float, place), min(1.0, max(0.0, 1.05 - self.light))),
            lamp_dir=LVector3f(*map(float, self.r)),
        )


class EscapeRoom:
    """Three pressure plates, each needs a certain number of balls on the body. Once all are pressed, the door opens"""

    GIANT_FROM, PRESSING = 0.46, 1.3

    def __init__(self, game):
        self.s = game
        self.done_count = 0
        self.plates = []
        self.parts = []
        self.is_open = False

    def reset(self):
        for p in self.parts:
            p.removeNode()
        self.parts, self.plates, self.is_open = [], [], False
        s = self.s
        if not s.escape:
            return
        r = s.rng
        n0 = self.done_count // 2
        self.hint = 0.0
        self.side = r.choice((-1, 1))
        self.door = np.array([self.side * min(1.85, s.half_width - 0.85), s.half_length])
        for n in (1 + min(3, n0), 2 + min(3, n0), 3 + min(3, n0)):
            for _ in range(200):
                p = np.array(
                    [
                        r.uniform(-s.half_width + 1.0, s.half_width - 1.0),
                        r.uniform(-s.half_length + 1.1, s.half_length - 1.1),
                    ]
                )
                if (
                    np.hypot(*p) > 1.1
                    and not s.pillars.near(p, 0.75)
                    and np.hypot(*(p - self.door)) > 1.7
                    and all(np.hypot(*(p - q['place'])) > 1.7 for q in self.plates)
                ):
                    break
            self.plates.append(dict(place=p, n=n, pressure=0.0, active=False, np=None))
            self._plate(self.plates[-1])
        self._door()

    def _plate(self, p):
        """frame on the floor, inside it one field per ball needed"""
        if p['np'] is not None:
            self.parts.remove(p['np'])
            p['np'].removeNode()
        g = self.GIANT_FROM
        kind = 9 if p['active'] else RED
        K = [
            box(a, b, kind)
            for a, b in (
                ((-g, -g, 0), (g, -g + 0.05, 0.014)),
                ((-g, g - 0.05, 0), (g, g, 0.014)),
                ((-g, -g, 0), (-g + 0.05, g, 0.014)),
                ((g - 0.05, -g, 0), (g, g, 0.014)),
            )
        ]
        K.append(box((-g + 0.05, -g + 0.05, 0), (g - 0.05, g - 0.05, 0.008)))
        n = p['n']
        for i in range(n):
            w = 2 * math.pi * i / n
            x, y = (0.20 * math.cos(w), 0.20 * math.sin(w)) if n > 1 else (0.0, 0.0)
            K.append(
                box(
                    (x - 0.055, y - 0.055, 0),
                    (x + 0.055, y + 0.055, 0.013),
                    9 if p['active'] or i < p.get('da', 0) else RED,
                )
            )
        p['np'] = self.s.traps.add_mesh(self.s.render, K, glow=2.2)
        p['np'].setPos(float(p['place'][0]), float(p['place'][1]), 0)
        self.parts.append(p['np'])

    def _door(self):
        s = self.s
        x, y = self.door
        kind = 9 if self.is_open else RED
        b, h, t = 0.56, 2.15, 0.10
        K = [
            box(a, c, kind)
            for a, c in (
                ((-b, -t, 0), (-b + 0.06, 0, h)),
                ((b - 0.06, -t, 0), (b, 0, h)),
                ((-b, -t, h - 0.06), (b, 0, h)),
            )
        ] + [box((-b + 0.06, -0.05, 0), (b - 0.06, 0, h - 0.06), 5 if self.is_open else 1)]
        if self.is_open:
            K += [box((-0.30, -1.1 - i * 0.5, 0), (0.30, -0.95 - i * 0.5, 0.012), 9) for i in range(3)]
        else:
            K += [box((-b + 0.06, -0.07, z), (b - 0.06, -0.05, z + 0.03), RED) for z in (0.7, 1.4)]
        p = s.traps.add_mesh(s.render, K, glow=3.0)
        p.setPos(float(x), float(y) - 0.10, 0)
        self.parts.append(p)
        self.door_np = p

    def update(self, dt, running):
        s = self.s
        self.hint = max(0.0, self.hint - dt)
        if not running:
            return
        n = len(s.balls.on_body())
        for p in self.plates:
            if p['active']:
                continue
            on_top = max(abs(p['place'] - [s.x, s.y])) < self.GIANT_FROM + 0.08 and s.z <= 0
            da = min(n, p['n'])
            if da != p.get('da', 0):
                p['da'] = da
                self._plate(p)
            if on_top and n >= p['n']:
                p['pressure'] += dt / self.PRESSING
                if p['pressure'] >= 1:
                    p['active'] = True
                    self._plate(p)
                    s.play_sound('gate', 0.7)
                    is_open = sum(not q['active'] for q in self.plates)
                    s.info_time = 2.0
                    s.t_info.setText(
                        f'Switch pressed!  Remaining: {is_open}' if is_open else 'The door is open - get out!'
                    )
                    if not is_open:
                        self.is_open = True
                        self.parts.remove(self.door_np)
                        self.door_np.removeNode()
                        self._door()
            else:
                p['pressure'] = max(0.0, p['pressure'] - dt)
                if on_top and self.hint <= 0:
                    self.hint = 2.0
                    s.info_time = 1.6
                    s.t_info.setText(
                        f'Too light: need {p["n"] - n} more balls'
                        if p['n'] - n > 1
                        else 'Too light: 1 more ball needed'
                    )
        if self.is_open and abs(s.x - self.door[0]) < 0.6 and s.y > self.door[1] - 0.85:
            self.done_count += 1
            s.room_done()

    def text(self):
        return (
            f'Room {self.done_count + 1}   ·   Switches {sum(p["active"] for p in self.plates)}/3',
            f'BEST {int(self.s.best_scores["escape"])}',
        )


class ShrinkingChamber:
    """The walls close in. Every ball torn off stops them for a moment"""

    SPEED, START_RADIUS, LEVEL = 0.020, 1.30, 0.05

    def __init__(self, game):
        self.s = game
        self.hold = 0.0
        self.count = 0
        self.sound_in = 0.0

    def reset(self):
        self.hold = 2.5
        self.count = 0
        self.sound_in = 0.0
        self.done = False

    def update(self, dt, running):
        s = self.s
        n = len(s.balls.on_body())
        if n < self.count and running:
            self.hold = min(7.0, self.hold + 2.5 * (self.count - n))
        self.count = n
        self.hold = max(0.0, self.hold - dt)
        if not running or self.hold > 0 or self.done:
            return
        v = self.SPEED * (1 + min(1.0, s.time / 150)) * dt * max(1.0, max(s.half_width, s.half_length) / 5)
        b, l = max(self.START_RADIUS, s.half_width - v), max(self.START_RADIUS, s.half_length - v)
        self._tighter(b, l)
        self.sound_in -= dt
        if self.sound_in <= 0:
            self.sound_in = 3.4
            i = int(s.half_length - abs(s.y) < s.half_width - abs(s.x))  # the slab nearest to her thuds into its next notch
            place = np.array([s.x, s.y, 0.8])
            place[i] = math.copysign((s.half_width, s.half_length)[i], place[i])
            s.play_sound('wall', 0.75, place=place)
        if b == l == self.START_RADIUS:
            self.done = True

    def _tighter(self, b, l):
        s = self.s
        old = np.array([s.half_width, s.half_length])
        new = np.array([b, l])
        s.half_width, s.half_length = b, l
        B = s.balls
        B.w, B.ly = b, l
        s.ragdoll.walls(b, l)
        s.wall_margin = np.minimum(s.wall_margin, 0.6)

        def with_(p):  # what sticks to the wall comes along with it
            for i in (0, 1):
                if p is not None and abs(p[i]) > old[i] - 1e-3:
                    p[i] = math.copysign(new[i] - max(0.0, old[i] - abs(p[i])), p[i])

        for q in B.all_items:
            if q.kind == ON_WALL and q.anchor is not None:
                forward = q.anchor.copy()
                with_(q.anchor)
                q.pos = q.pos + (q.anchor - forward)
            q.pos[:2] = np.clip(q.pos[:2], -new, new)
        for f in B.bonds:
            if f.gb == WORLD:
                for i in (0, 1):
                    if abs(f.pb[i]) > old[i] - 0.06:
                        f.pb[i] = math.copysign(new[i] - (old[i] - abs(f.pb[i])), f.pb[i])
        s.room_tighter(b, l, self.LEVEL)

    def text(self):
        s = self.s
        return f'{2 * s.half_width:.1f} x {2 * s.half_length:.1f} m' + (
            '   ·   walls on hold' if self.hold > 0 or self.done else ''
        )
