"""Defence mode: the balls come in waves in the chamber and you shoot back. A small green drone floats above
your shoulder and fires where the crosshair points. Balls burst, cannons and enemy drones are out of action for a while.
"""

import math
import numpy as np
from direct.gui.DirectGui import DirectFrame
from panda3d.core import MouseButton
from balls import HEIGHT, FLYING, ON_BODY, GIANT_RADIUS

SPEED, INTERVAL, COST, CHARGING = (
    34.0,
    0.16,
    0.07,
    0.30,
)  # shot: m/s, interval (s), energy per shot, energy regained per second
CANNON_OUT, DRONE_OUT = 9.0, 12.0  # this long (s) whatever was hit stays quiet
FULL_HIT = 3  # a cannon or drone needs this many hits


class Defence:
    def __init__(self, game, ray_mesh):
        self.s = game
        self.beams = []
        self.np = game.drones.friendly
        self.button = False
        self.meshes = [ray_mesh() for _ in range(16)]
        self.cross = DirectFrame(parent=game.aspect2d, frameSize=(0, 0, 0, 0), frameColor=(0, 0, 0, 0))
        F = (0.45, 1, 0.65, 0.9)
        for g in (
            (-0.032, -0.012, -0.0025, 0.0025),
            (0.012, 0.032, -0.0025, 0.0025),
            (-0.0025, 0.0025, -0.032, -0.012),
            (-0.0025, 0.0025, 0.012, 0.032),
        ):
            DirectFrame(parent=self.cross, frameSize=g, frameColor=F)
        DirectFrame(parent=self.cross, frameSize=(-0.07, 0.07, -0.064, -0.056), frameColor=(0, 0, 0, 0.45))
        self.bar = DirectFrame(parent=self.cross, frameSize=(0, 0.14, -0.064, -0.056), pos=(-0.07, 0, 0), frameColor=F)
        self.reset()

    def reset(self):
        s = self.s
        self.wave, self.points, self.energy, self.interval, self.pause, self.rest, self.waiting = (
            1,
            0,
            1.0,
            0.4,
            3.0,
            self.amount(1),
            0.0,
        )
        self.beams = []
        self.place = np.array([s.x + 0.5, s.y, 1.8])
        self.empty = False
        self.announced = False
        for k in s.cannons:
            k['off'] = 0.0
            k['hits'] = 0
        for d in s.drones.all_items:
            d['off'] = 0.0
            d['hits'] = 0
        self.set_visible(False)

    @staticmethod
    def amount(wave):
        return 5 + 3 * wave  # balls per wave

    @property
    def drones(self):
        return self.wave >= 3  # from here on two drones shoot as well

    def set_visible(self, active):
        if active:
            self.np.show()
            self.cross.show()
        else:
            self.np.hide()
            self.cross.hide()
            [n.hide() for n in self.meshes]

    # ---- Waves
    def update(self, dt, running):
        s = self.s
        for k in s.cannons:
            k['off'] = max(0.0, k['off'] - dt)
        for d in s.drones.all_items:
            d['off'] = max(0.0, d['off'] - dt)
        if running and s.struggle <= 0:
            self._wave(dt)
        self._drone(dt)
        self._fire(dt, running)
        self._fly(dt)

    def _wave(self, dt):
        s = self.s
        if self.pause > 0:
            if not self.announced:
                self.announced = True
                s.info_time = 2.4
                s.t_info.setText(f'Wave {self.wave}')
            self.pause -= dt
            return
        if self.rest > 0:
            self.waiting -= dt
            k = [
                q
                for q in s.cannons
                if q['charging'] <= 0 and q['off'] <= 0 and math.hypot(q['place'][0] - s.x, q['place'][1] - s.y) > 1.2
            ]
            if self.waiting <= 0 and k and len(s.balls.all_items) < s.pause_from:
                s.rng.choice(k)['charging'] = 0.65
                self.rest -= 1
                self.waiting = max(0.5, 2.5 - 0.22 * self.wave) * s.rng.uniform(0.7, 1.3)
        elif all(k['charging'] <= 0 for k in s.cannons) and not any(
            b.kind == FLYING and not b.dying for b in s.balls.all_items
        ):
            self.points += 5 * self.wave
            self.wave += 1
            self.rest = self.amount(self.wave)
            self.pause, self.announced, self.waiting = 3.4, False, 0.0
            for b in sorted(s.balls.on_body(), key=lambda b: -b.r)[:2]:
                s.balls.drop(b)  # reward: two balls drop off
            s.play_sound('gate', 0.7)
            self.energy = 1.0

    # ---- Aiming and shooting
    def _drone(self, dt):
        """floats above the right shoulder, in first person just inside the view"""
        s = self.s
        v = np.array([-math.sin(s.yaw), math.cos(s.yaw)])
        r = np.array([v[1], -v[0]])
        a, b = (0.52, 0.62) if s.pov else (0.55, 0.10)
        z = np.r_[np.array([s.x, s.y]) + r * a + v * b, 1.82 + 0.04 * math.sin(s.time * 2.1)]
        self.place = self.place + (z - self.place) * (1 - math.exp(-dt * 9))
        self.place = np.clip(
            self.place,
            [-s.half_width + 0.3, -s.half_length + 0.3, 0.5],
            [s.half_width - 0.3, s.half_length - 0.3, HEIGHT - 0.3],
        )

    def target(self):
        """Point below the crosshair: nearest ball, cannon or drone on the line of sight, otherwise the wall"""
        s = self.s
        o, u = s.cam_state[0], s.cam_state[1] - s.cam_state[0]
        u = u / np.linalg.norm(u)
        near = 0.0 if s.pov else max(0.0, float((np.array([s.x, s.y, 1.2]) - o) @ u))
        p = self.lead(o, u)
        if p is not None:
            return p
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(
                abs(u) > 1e-6,
                (np.where(u > 0, [s.half_width, s.half_length, HEIGHT], [-s.half_width, -s.half_length, 0.0]) - o) / u,
                1e9,
            )
        distance = max(1.0, float(t[t > 0].min())) if (t > 0).any() else 10.0
        for p, r in (
            [(b.pos, b.r + 0.08) for b in s.balls.all_items if b.kind != ON_BODY and not b.dying]
            + [(k['place'], 0.42) for k in s.cannons]
            + [(d['place'], 0.30) for d in s.drones.all_items if self.drones_an(d)]
        ):
            q = p - o
            l = float(q @ u)
            if near < l < distance + 0.5 and np.linalg.norm(q - u * l) < r:
                distance = l
        return o + u * distance

    def lead(self, o, u):
        """Aim assist: a flying ball close to the crosshair -> the point at which the shot will meet it"""
        s = self.s
        best_index, near = None, 1.0
        for b in s.balls.all_items:
            if b.kind != FLYING or b.dying:
                continue
            q = b.pos - o
            l = float(q @ u)
            m = float(np.linalg.norm(q - u * l)) / (b.r + 0.10 + 0.045 * max(l, 0.0))
            if l > 0.5 and m < near:
                best_index, near = b, m
        if best_index is None:
            return None
        p = best_index.pos
        for _ in range(3):
            t = float(np.linalg.norm(p - self.place)) / SPEED
            p = best_index.pos + best_index.v * t - np.array([0, 0, s.balls.g / 2 * t * t])
        return p

    def drones_an(self, d):
        return (self.drones or self.s.settings['drones']) and d['off'] <= 0

    def _fire(self, dt, running):
        s = self.s
        m = s.mouseWatcherNode
        will = self.button or s.pad.shot or m is not None and (m.isButtonDown(MouseButton.one()) or m.isButtonDown('f'))
        self.interval = max(0.0, self.interval - dt)
        self.energy = min(1.0, self.energy + CHARGING * dt)
        if self.empty and self.energy > 0.35:
            self.empty = False  # empty: reload briefly
        if not (will and running and s.struggle <= 0 and s.cam_state is not None) or self.interval > 0 or self.empty:
            return
        if self.energy < COST:
            self.empty = True
            return
        u = self.target() - self.place
        l = float(np.linalg.norm(u))
        if l < 0.05 or len(self.beams) >= len(self.meshes):
            return
        self.interval = INTERVAL
        self.energy -= COST
        self.beams.append([self.place + u / l * 0.22, u / l, 0.0])
        self.place = self.place - u / l * 0.05
        s.play_sound('shot', 0.30, 1.9, place=self.place)

    def _fly(self, dt):
        s = self.s
        stays = []
        for p, u, t in self.beams:
            away = SPEED * dt
            hits, wo = None, away
            for kind, items in (
                ('ball', [(b, b.pos, b.r + 0.10) for b in s.balls.all_items if b.kind != ON_BODY and not b.dying]),
                ('cannon', [(k, k['place'], 0.40) for k in s.cannons]),
                ('drone', [(d, d['place'], 0.27) for d in s.drones.all_items if self.drones_an(d)]),
            ):
                for thing, m, r in items:
                    q = m - p
                    l = min(away, max(0.0, float(q @ u)))
                    if l <= wo and np.linalg.norm(q - u * l) < r:
                        hits, wo = (kind, thing), l
            if hits:
                self._hits(*hits)
                continue
            p = p + u * away
            if t < 1.2 and abs(p[0]) < s.half_width and abs(p[1]) < s.half_length and 0 < p[2] < HEIGHT:
                stays.append([p, u, t + dt])
        self.beams = stays

    def _hits(self, kind, d):
        s = self.s
        if kind == 'ball':
            if d.r > GIANT_RADIUS:
                d.r *= 0.72
                d.wobble = 1.0
                s.play_sound('splat', 0.6, place=d.pos)
                return  # large ones lose air first
            self.points += 2 if d.kind == FLYING else 1
            d.dying = 0.01
            d.melted = True
            s.play_sound('release', 0.7, 1.25, place=d.pos)
            return
        if d['off'] > 0:
            return
        d['hits'] += 1
        s.play_sound('splat', 0.5, 1.5, place=d['place'])
        if d['hits'] >= FULL_HIT:
            d['hits'] = 0
            d['charging'] = 0.0
            d['off'] = CANNON_OUT if kind == 'cannon' else DRONE_OUT
            self.points += 5
            s.play_sound('gate', 0.45, 1.4)
            s.info_time = 1.3
            s.t_info.setText('Cannon disabled!' if kind == 'cannon' else 'Drone shot down!')

    # ---- Image
    def draw(self, active, playing):
        if not active:
            return
        s = self.s
        self.np.show()
        self.cross.show() if playing else self.cross.hide()
        self.np.setPos(*map(float, self.place))
        self.np.setHpr(s.time * 50 % 360, 0, 0)
        self.np.setShaderInput('glow', 1.2 if self.empty else 4.0)
        self.bar['frameColor'] = (1, 0.3, 0.2, 0.9) if self.empty else (0.45, 1, 0.65, 0.9)
        self.bar.setScale(max(0.001, self.energy), 1, 1)
        for i, n in enumerate(self.meshes):
            if i < len(self.beams):
                p, u, _ = self.beams[i]
                n.show()
                n.setPos(*map(float, p))
                n.lookAt(*map(float, p + u))
            else:
                n.hide()

    def text(self):
        return f'Wave {self.wave}', f'Score {self.points}   ·   BEST {int(self.s.best_scores["defence"])}'
