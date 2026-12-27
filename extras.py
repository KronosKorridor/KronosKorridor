"""Extras: drones that float around the character and shoot, and slime trails on the floor that slow her down."""

import math, random
import numpy as np
from panda3d.core import LVector4f, PTA_LVecBase4f
from balls import HALF_WIDTH, HEIGHT, ON_BODY

MAX_SPOTS, DURATION = 24, 16.0  # there are at most this many slime spots, and they stay this long (s)


class Drones:
    def __init__(self, game, mesh, icosphere, light):
        self.s = game
        self.all_items = []
        V, F, N, C = [], [], [], []

        def add_trap(v, f, n, kind):
            F.append(np.asarray(f) + sum(map(len, V)))
            V.append(v)
            N.append(n)
            c = np.zeros((len(v), 4))
            c[:, 0] = kind
            C.append(c)

        def ring(place, R, r, kind, n=36, m=8):
            a, b = np.meshgrid(
                np.linspace(0, 2 * math.pi, n, False), np.linspace(0, 2 * math.pi, m, False), indexing='ij'
            )
            a, b = a.ravel(), b.ravel()
            q = np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], 1)
            v = np.stack([np.cos(a), np.sin(a), a * 0], 1) * R + q * r + place
            f = [(i * m + j, ((i + 1) % n) * m + j, i * m + (j + 1) % m) for i in range(n) for j in range(m)] + [
                (((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m)
                for i in range(n)
                for j in range(m)
            ]
            add_trap(v, f, q, kind)

        v, f = icosphere(3)
        v = np.array(v, float)
        add_trap(
            v * [0.17, 0.17, 0.085],
            f,
            v / [0.17, 0.17, 0.085] / np.linalg.norm(v / [0.17, 0.17, 0.085], axis=1)[:, None],
            1,
        )
        add_trap(v * 0.042 + [0, 0, -0.075], f, v, 4)
        ring([0, 0, 0], 0.178, 0.012, 4)
        for i in range(3):
            a = i * 2 * math.pi / 3
            o = np.array([math.cos(a), math.sin(a), 0.12]) * 0.27
            o[2] = 0.03
            ring(o, 0.085, 0.010, 1)
            add_trap(v * [0.022, 0.022, 0.03] + o, f, v, 1)
        for i in range(3):  # two red ones, and for defence mode a green one that is on your side
            color = np.concatenate(C)
            if i == 2:
                color[color[:, 0] == 4, 0] = 9
            p = mesh(
                'drone',
                np.concatenate(F),
                vertex=np.concatenate(V),
                normal=np.concatenate(N),
                texcoord=np.full((sum(map(len, V)), 2), 0.5),
                color=color,
            )
            p.setShader(game.sh['room'])
            p.setShaderInputs(light=light, glow=4.0)
            p.setTwoSided(True)
            p.reparentTo(game.render)
            p.hide()
            if i < 2:
                self.all_items.append(dict(np=p, off=0.0, hits=0))
            else:
                self.friendly = p
                p.setScale(0.62)

    def reset(self):
        for i, d in enumerate(self.all_items):
            d.update(
                place=np.array([self.s.x + (-1.5, 1.5)[i], self.s.y + 2.5, 2.4]),
                v=np.zeros(3),
                angles=i * math.pi + 0.6,
                waiting=4.0 + 2.2 * i,
                charging=0.0,
            )

    def update(self, dt, active, shooting, length, rate, width):
        s = self.s
        for i, d in enumerate(self.all_items):
            if not active or d['off'] > 0:
                d['np'].hide()
                continue
            d['np'].show()
            d['angles'] += dt * (0.32, -0.26)[i]
            a = d['angles']
            distance = 2.5 + 0.4 * math.sin(s.time * 0.5 + i * 2)
            target = np.array(
                [
                    s.x + math.cos(a) * distance,
                    s.y + math.sin(a) * distance + (0 if length else 1.6),
                    2.25 + 0.22 * math.sin(s.time * 1.3 + i * 2.1),
                ]
            )
            facing = np.array([-math.sin(s.yaw), math.cos(s.yaw)])
            u = target[:2] - [s.x, s.y]
            q = float(u @ facing)  # not between camera and character
            if q < 0:
                target[:2] -= facing * q * 1.4
            for b in s.giants:  # avoid giant balls
                v = target - b.pos
                l = max(0.01, float(np.linalg.norm(v)))
                if l < b.r + 0.4:
                    target = b.pos + v / l * (b.r + 0.4)
            lo, hi = np.array([-width + 0.55, -length + 0.55 if length else -1e9, 1.5]), np.array(
                [width - 0.55, length - 0.55 if length else 1e9, HEIGHT - 0.5]
            )
            target = np.clip(target, lo, hi)
            d['v'] += ((target - d['place']) * 5.0 - d['v'] * 3.2) * dt
            l = float(np.linalg.norm(d['v']))
            d['v'] *= min(1.0, 7.0 / max(l, 0.01))
            d['place'] = s.pillars.push_out(np.clip(d['place'] + d['v'] * dt, lo, hi), 0.35)
            if shooting:
                d['waiting'] -= dt * rate
                if d['waiting'] <= 0:
                    d['waiting'] = s.rng.uniform(4.5, 7.5)
                    d['charging'] = 0.8
                if d['charging'] > 0:
                    d['charging'] -= dt
                    if d['charging'] <= 0:
                        s._shoot(dict(place=d['place'] - [0, 0, 0.1]), None)
                        d['v'] = d['v'] + [0, 0, 0.8]
            d['np'].setPos(*map(float, d['place']))
            d['np'].setHpr(
                math.degrees(a) * 2, max(-25, min(25, -6 * float(d['v'][1]))), max(-25, min(25, 6 * float(d['v'][0])))
            )
            d['np'].setShaderInput('glow', 4.0 if d['charging'] <= 0 else 5.0 + 20 * abs(math.sin(d['charging'] * 20)))


class Slime:
    """spots [x, y, radius, age, own track]: they appear where balls land or melt, and behind the character when balls stick to the legs"""

    def __init__(self, game):
        self.s = game
        self.pta = PTA_LVecBase4f([LVector4f(0)] * MAX_SPOTS)
        self.reset()
        game.render.setShaderInputs(slime=self.pta, n_slime=0)

    def reset(self):
        self.all_items = []
        self.smooth_shape = False
        self.s.render.setShaderInput('n_slime', 0)
        self.last_point = np.array([1e9, 1e9])
        self.warned = self.ice_warned = False

    def spot(self, x, y, r, own=False, ice=False):
        for f in self.all_items:  # nearby spots merge
            if f[5] == ice and math.hypot(f[0] - x, f[1] - y) < 0.5 * f[2] and not own:
                f[2] = min(0.75, f[2] + 0.08)
                f[3] = min(f[3], 1.0)
                return
        self.all_items.append([x, y, r, 0.0, own, ice])
        self.all_items = self.all_items[-MAX_SPOTS:]

    def update(self, dt, active, splat, ice=False):
        """returns how much the slime slows her down right now (0..1); self.slippery: she is standing on ice"""
        s = self.s
        if not active:
            self.all_items = [f for f in self.all_items if f[5]]
        if not ice:
            self.all_items = [f for f in self.all_items if not f[5]]
        if not active and not ice:
            self.smooth_shape = False
            s.render.setShaderInput('n_slime', 0)
            return 0.0
        for f in self.all_items:
            f[3] += dt
        self.all_items = [f for f in self.all_items if f[3] < DURATION and abs(f[1] - s.y) < 30]
        for b in splat:
            if b.anchor is not None and b.anchor[2] == 0 and b.pos[2] < 0.4:
                if b.ice and ice:
                    self.spot(b.pos[0], b.pos[1], random.uniform(0.55, 0.75), ice=True)
                elif active:
                    self.spot(b.pos[0], b.pos[1], random.uniform(0.32, 0.46))
        for b in s.balls.all_items:
            if b.dying and not b.melted and b.pos[2] < b.r * 1.4:
                b.melted = True
                if b.ice and ice:
                    self.spot(b.pos[0], b.pos[1], min(0.9, 0.45 + b.r), ice=True)
                elif active:
                    self.spot(b.pos[0], b.pos[1], min(0.7, 0.25 + b.r))
        me = np.array([s.x, s.y])
        if active and np.linalg.norm(me - self.last_point) > 0.28 and s.z <= 0:
            if any(b.kind == ON_BODY and b.rel[2] < 0.55 for b in s.balls.all_items):
                self.spot(s.x, s.y, random.uniform(0.13, 0.19), True)
            self.last_point = me
        for i, f in enumerate(self.all_items):
            self.pta[i] = LVector4f(
                f[0], f[1], f[2] * min(1.0, 0.35 + f[3] * 2.5), min(1.0, (DURATION - f[3]) / 4) * (-1 if f[5] else 1)
            )
        s.render.setShaderInput('n_slime', len(self.all_items))
        self.smooth_shape = s.z <= 0 and any(
            f[5] and math.hypot(f[0] - s.x, f[1] - s.y) < f[2] * 0.95 and f[3] < DURATION - 2 for f in self.all_items
        )
        return float(
            s.z <= 0
            and any(
                not f[5]
                and math.hypot(f[0] - s.x, f[1] - s.y) < f[2] * 0.9 + 0.05
                and (not f[4] or f[3] > 1.5)
                and f[3] < DURATION - 2
                for f in self.all_items
            )
        )
