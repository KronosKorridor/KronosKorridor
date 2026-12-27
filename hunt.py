"""Hunt mode: here you are the shooter: one of the cannons in the wall, another one every round. You turn the barrel and fire sticky balls at the character, who is played by the computer.
With Tab you move on to the cannon you are aiming at.
She dodges, jumps, slides and tears off balls, first of all those that hold her to floor or wall. Once she is stuck fast, the next round starts and she reacts faster.
When the time runs out, she has escaped."""

import math
import random
import numpy as np
from direct.gui.DirectGui import DirectFrame
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import MouseButton, Point2, Point3, TextNode
from cannons import NORMAL
from gadgets import MUZZLE
from balls import Ball, launch, HEIGHT, START_RADIUS, FLYING, ON_BODY

DURATION = 120.0  # seconds per round
FLIGHT_SPEED, INTERVAL, COST, CHARGING = (
    15.0,
    0.22,
    0.125,
    0.30,
)  # shot: m/s, interval (s), supply per ball, supply regained per second
TURN = 1.15  # the barrel swivels this far to each side (radians)
CHANGE = 0.8  # seconds until you can move on to another cannon again
AIMED = 0.30  # this close to the crosshair (radians) a cannon counts as aimed at


class Hunt:
    def __init__(self, game):
        self.s = game
        self.button = False
        self.done_count = 0
        self.last_hole = None
        self.escaped = False
        self.ki = random.Random()
        self.held_keys = {}
        self.am_pull = False
        self.cross = DirectFrame(parent=game.aspect2d, frameSize=(0, 0, 0, 0), frameColor=(0, 0, 0, 0))
        F = (1, 0.55, 0.30, 0.95)
        for g in (
            (-0.036, -0.014, -0.0025, 0.0025),
            (0.014, 0.036, -0.0025, 0.0025),
            (-0.0025, 0.0025, -0.036, -0.014),
            (-0.0025, 0.0025, 0.014, 0.036),
            (-0.002, 0.002, -0.002, 0.002),
        ):
            DirectFrame(parent=self.cross, frameSize=g, frameColor=F)
        DirectFrame(parent=self.cross, frameSize=(-0.08, 0.08, -0.070, -0.060), frameColor=(0, 0, 0, 0.45))
        self.bar = DirectFrame(parent=self.cross, frameSize=(0, 0.16, -0.070, -0.060), pos=(-0.08, 0, 0), frameColor=F)
        self.mark = OnscreenText('', parent=game.aspect2d, scale=0.046, fg=(0.45, 0.85, 1, 1), shadow=(0, 0, 0, 0.8), align=TextNode.ACenter)
        self.mark.hide()
        self.aimed = None
        self.cross.hide()

    @property
    def round_no(self):
        return self.done_count + 1

    def reset(self):
        if self.escaped:
            self.done_count = 0
        self.escaped = False
        self.rest = DURATION
        self.ball_pool, self.interval, self.empty = 1.0, 0.5, False
        s = self.s
        self.hole, self.place, self.middle = None, np.array([0.0, -s.half_length]), 0.0
        self.yaw, self.pitch = 0.0, -0.08
        self.held_keys = {}
        self.target = np.zeros(2)
        self.think = self.feint = 0.0
        self.side = 1.0
        self.running = np.zeros(2)
        self.tap_timer = 0.0
        self.left = False
        self.tired = False
        self.seen = {}
        self.leap = 0.0
        self.aimed, self.changing = None, 0.0

    # ---- The human player: one of the cannons in the wall, bolted down. It can only turn and shoot
    def _mount(self):
        """picks the cannon for this round: at chest height and not right in a corner. Every round it is another one"""
        s = self.s
        if any(k is self.hole for k in s.cannons):
            return
        wide = np.array([s.half_width, s.half_length])
        corner = lambda k: float(np.sort(wide - abs(np.array(k['place'][:2], float)))[1])  # distance to the next corner
        good = [k for k in s.cannons if corner(k) > 0.45 * wide.min()] or s.cannons
        self._take(self.ki.choice([k for k in good if k['index'] != self.last_hole] or good))

    def _take(self, hole):
        self.hole = hole
        self.last_hole = self.hole['index']
        self.normal = np.array(NORMAL[self.hole['away']], float)
        self.pivot = np.array(self.hole['place'], float)
        self.place = self.pivot[:2] + self.normal[:2] * 0.3
        self.middle = self.yaw = math.atan2(-self.normal[0], self.normal[1])
        self.pitch = -0.08

    def _look_for_cannon(self):
        """the other cannon closest to the crosshair, if one is being aimed at"""
        o, u = self.camera_pos(), self.facing()
        best, self.aimed = AIMED, None
        for k in self.s.cannons:
            v = np.array(k['place'], float) - o
            l = float(np.linalg.norm(v))
            if k is self.hole or l < 0.5:
                continue
            angle = math.acos(max(-1.0, min(1.0, float(v @ u) / l)))
            if angle < best:
                best, self.aimed = angle, k

    def change_cannon(self):
        """Tab: from now on you are the cannon you are aiming at. It first looks straight into the room"""
        self._look_for_cannon()
        if self.aimed is None or self.changing > 0:
            return
        self._take(self.aimed)
        self.s.report.cannons += 1
        self.aimed, self.changing = None, CHANGE
        self.interval = max(self.interval, 0.25)
        self.think = 0.0  # she has to find a new place, too
        self.s.play_sound('gate', 0.35)

    def look_around(self, dx, dy):
        self.yaw = min(self.middle + TURN, max(self.middle - TURN, self.yaw - dx))
        self.pitch = min(0.7, max(-1.0, self.pitch - dy))

    def facing(self):
        return np.array(
            [
                -math.sin(self.yaw) * math.cos(self.pitch),
                math.cos(self.yaw) * math.cos(self.pitch),
                math.sin(self.pitch),
            ]
        )

    def camera_pos(self):
        """The sight sits on top of the barrel"""
        self._mount()
        return self.pivot + self.normal * 0.06 + [0, 0, 0.19]

    def update(self, dt, running):
        s = self.s
        self._mount()
        self.interval = max(0.0, self.interval - dt)
        self.changing = max(0.0, self.changing - dt)
        self._look_for_cannon()
        self.ball_pool = min(1.0, self.ball_pool + CHARGING * dt)
        if self.empty and self.ball_pool > 0.4:
            self.empty = False
        if not running:
            self.held_keys = {}
            return
        if s.struggle <= 0:
            self.rest -= dt
        if self.rest <= 0:
            self.rest = 0.0
            s.she_escapes()
            return
        m = s.mouseWatcherNode
        if (
            (self.button or s.pad.shot or m is not None and (m.isButtonDown(MouseButton.one()) or m.isButtonDown('f')))
            and self.interval <= 0
            and not self.empty
            and len(s.balls.all_items) < s.pause_from
        ):
            self._shooting()
        self._think(dt)

    def aim_point(self):
        """Point below the crosshair: her body or the wall behind it"""
        s = self.s
        o, u = self.camera_pos(), self.facing()
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(
                abs(u) > 1e-6,
                (np.where(u > 0, [s.half_width, s.half_length, HEIGHT], [-s.half_width, -s.half_length, 0.0]) - o) / u,
                1e9,
            )
        distance = max(0.8, min(float(t[t > 0].min()), s.pillars.ray(o, u)))
        P = o + u * np.linspace(0.4, distance, max(90, int(distance / 0.07)))[:, None]
        d = s.body.distance_to(P - [s.x, s.y, 0.0])[0]
        active = np.nonzero(d < 0.06)[0]
        return P[active[0]] if len(active) else o + u * distance

    def _shooting(self):
        if self.ball_pool < COST:
            self.empty = True
            return
        s = self.s
        u = self.facing()
        p = self.pivot + u * MUZZLE
        p = np.clip(
            p, [-s.half_width + 0.1, -s.half_length + 0.1, 0.1], [s.half_width - 0.1, s.half_length - 0.1, HEIGHT - 0.1]
        )
        z = self.aim_point()
        v, _T = launch(p, z, FLIGHT_SPEED, s.balls.g)
        s.barrels.fire(self.hole, None, v)
        b = Ball(p, v, self.ki.uniform(0.25, 0.29), r=START_RADIUS)
        b.shot = True
        s.types.dress(b, thrown=True)
        s.balls.all_items.append(b)
        s.report.shots += 1
        self.interval = INTERVAL
        self.ball_pool -= COST
        s.play_sound('shot', 0.7, place=p)

    # ---- The computer player: dodge, run away, break free
    def _think(self, dt):
        s, r = self.s, self.ki
        me = np.array([s.x, s.y])
        n = self.round_no
        deadline = max(0.10, 0.36 - 0.035 * n)
        w = np.zeros(2)
        urgent = 0.0
        self.leap = max(0.0, self.leap - dt)
        for b in s.balls.all_items:  # approaching balls: where do they come closest to her?
            if b.kind != FLYING or b.dying or b.age < deadline:
                continue
            q = b.pos[:2] - me
            v = b.v[:2] - s.v
            vv = float(v @ v)
            if vv < 1:
                continue
            t = float(-(q @ v) / vv)
            if not 0 < t < 0.9:
                continue
            m = q + v * t
            start = float(np.hypot(*m))
            h = float(b.pos[2] + b.v[2] * t - s.balls.g / 2 * t * t)
            if start > 0.75:
                continue
            sideways = np.array([-v[1], v[0]]) / math.sqrt(vv)
            x = float(sideways @ m)
            g = (1.2 - t) * 2.2
            w -= sideways * (math.copysign(1.0, x) if abs(x) > 0.06 else self.side) * g
            urgent = max(urgent, g)
            if self.leap <= 0 and t < 0.32:
                self.leap = 0.5
                self.am_pull = True
                if h < 0.55 and r.random() < 0.35 + 0.08 * n:
                    s.jump()
                elif h > 1.15 and r.random() < 0.25 + 0.06 * n:
                    s.slide()
                self.am_pull = False
        zu = self.place - me
        distance = max(0.1, float(np.hypot(*zu)))
        facing = np.array([-math.sin(self.yaw), math.cos(self.yaw)])
        self.feint -= dt
        if self.feint <= 0:
            self.feint = r.uniform(0.35, 1.1)
            self.side = -self.side if r.random() < 0.7 else self.side
        if float(facing @ -zu) / distance > 0.94:  # you are aiming at her: zigzag
            w += np.array([-zu[1], zu[0]]) / distance * self.side * 1.1
            urgent = max(urgent, 0.8)
        self.think -= dt
        edge = np.array([s.half_width, s.half_length]) - 0.75
        stuck = [
            b for b in s.balls.all_items if b.kind not in (FLYING, ON_BODY) and not b.dying and b.pos[2] - b.r < 1.8
        ]
        if self.think <= 0 or np.hypot(*(self.target - me)) < 0.4:
            self.think = r.uniform(0.6, 1.2)
            Z = np.array([[r.uniform(-1, 1), r.uniform(-1, 1)] for _ in range(18)]) * edge
            value = np.minimum(np.hypot(*(Z - self.place).T), 6.0) + 0.25 * np.array([r.random() for _ in Z])
            for b in stuck:  # avoid balls on walls and floor, also on the way there
                u = Z - me
                t = np.clip(((b.pos[:2] - me) * u).sum(1) / np.maximum((u * u).sum(1), 1e-6), 0, 1)
                value -= 3.0 * (np.hypot(*(me + t[:, None] * u - b.pos[:2]).T) < b.r + 0.45)
            u = Z - me
            t = np.clip((u @ zu) / np.maximum((u * u).sum(1), 1e-6), 0, 1)
            value -= 2.5 * (np.hypot(*(me + t[:, None] * u - self.place).T) < 1.6)
            if s.pillars.columns:  # pillars: nothing in the way, and gladly out of your sight
                value -= 4.0 * np.array([s.pillars.near(q, 0.45) for q in Z]) + 1.0 * s.pillars.covered(Z, me)
                value += (0.8 + 0.35 * min(n, 6)) * s.pillars.covered(Z, self.place)
            self.target = Z[int(np.argmax(value))]
        z = self.target - me
        l = float(np.hypot(*z))
        w += z / max(l, 0.1) * min(1.0, l * 2) * (0.9 if distance < 5 else 0.55)
        for b in stuck:
            q = me - b.pos[:2]
            d = float(np.hypot(*q))
            e = b.r + 0.60 - d
            if e > 0:
                w += q / max(d, 0.05) * e * 5
        for c in s.pillars.columns:
            q = me - c[:2]
            d = float(np.hypot(*q))
            if d < c[2] + 0.55:  # around it, not against it
                q = q / max(d, 0.05)
                side = np.array([-q[1], q[0]])
                w += q * (c[2] + 0.55 - d) * 6 + side * math.copysign(0.7, float(side @ z))
        w += np.where(abs(me) > edge, -np.sign(me), 0) * 1.6
        self.running = self.running + (w - self.running) * (1 - math.exp(-dt * (7 + n)))
        l = float(np.hypot(*self.running))
        s.yaw = 0.0
        self.held_keys = (
            {'right': self.running[0], 'forward': self.running[1], 'sprint': urgent > 0.5 or distance < 2.6, 'walk': 0}
            if l > 0.22
            else {}
        )
        # Breaking free: tugs in turn, rests when the stamina is gone
        if s.struggle > 0:
            interval = 4.3 + 0.4 * n
        elif s.balls.on_body():
            self.tired = s.stamina < (0.75 if self.tired else 0.22)
            interval = 0.0 if self.tired or urgent > 1.2 and not s.stuck_to_room else 3.4 + 0.35 * n
        else:
            interval = 0.0
        self.tap_timer += dt * min(9.0, interval) * r.uniform(0.6, 1.4)
        if self.tap_timer >= 1:
            self.tap_timer -= 1
            self.left = not self.left
            s.taps.append('left' if self.left else 'right')

    # ---- Image
    def draw(self, playing):
        q, s = Point2(), self.s
        k = self.aimed if playing and self.changing <= 0 else None
        if k is not None and s.camLens.project(s.cam.getRelativePoint(s.render, Point3(*map(float, k['place'][:2]), float(k['place'][2]) + 0.45)), q):
            self.mark.setText('LB' if s.pad.enabled else 'TAB')
            self.mark.setPos(q.x * s.getAspectRatio(), q.y)
            self.mark.show()
        else:
            self.mark.hide()
        self.cross.show() if playing else self.cross.hide()
        self.bar['frameColor'] = (1, 0.2, 0.2, 0.9) if self.empty else (1, 0.55, 0.30, 0.95)
        self.bar.setScale(max(0.001, self.ball_pool), 1, 1)

    def text(self):
        return (
            f'Round {self.round_no}   {int(self.rest) // 60}:{int(self.rest) % 60:02d}',
            f'BEST {int(self.s.best_scores["hunt"])}',
        )
