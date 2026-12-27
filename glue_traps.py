"""Glue traps on the floor: whatever touches them gets stuck - exactly that one limb. It cannot be pulled away until it is torn off with A and D.
Every stuck limb hangs on an invisible ball, so the same rules apply as for large sticky balls."""

import math
import numpy as np
from panda3d.core import LVector4f, PTA_LVecBase4f
from balls import Ball, ON_WALL
from chamber import LEG_L, WORLD, StickState

COUNT = 12  # the floor shows at most this many spots
FREE = 2.2  # this long (s) a freed limb does not stick again
USED_UP = 3  # after this many times breaking free the patch has dried out


class GlueTraps:
    def __init__(self, game):
        self.s = game
        self.pta = PTA_LVecBase4f([LVector4f(0)] * COUNT)
        self.reset()
        game.render.setShaderInputs(glue=self.pta, n_glue=0)

    def reset(self):
        self.all_items = []
        self.holds = {}
        self.calm = {}
        self.warned = False
        self.next_y = None
        self.fixed = False  # own levels: no patches besides the ones placed
        self.s.render.setShaderInput('n_glue', 0)

    def spot(self, x, y, r):
        self.all_items.append(dict(place=np.array([x, y], float), r=r, da=0.0, away=False, free=0))

    def _free_spot(self, x, y, r):
        """not on switches, traps or gates and not right below her"""
        s = self.s
        p = np.array([x, y])
        if np.hypot(x - s.x, y - s.y) < r + 0.75 or any(
            np.hypot(*(p - f['place'])) < r + f['r'] + 0.55 for f in self.all_items
        ):
            return False
        if s.escape and any(np.hypot(*(p - q['place'])) < r + 0.75 for q in s.escape_room.plates):
            return False
        if s.trap_course and any(abs(f['y'] - y) < 2.2 + r for f in s.traps.all_items):
            return False
        return s.chamber or abs((y + 40) % 80 - 40) > 2.0

    def _lay_down(self):
        s, z = self.s, self.s.rng
        if s.chamber:
            wanted = max(1, min(6, round(s.half_width * s.half_length * 4 / 17)))
            if sum(not f['away'] for f in self.all_items) < wanted:
                for _ in range(12):
                    r = z.uniform(0.34, 0.50)
                    x, y = z.uniform(-1, 1) * (s.half_width - r - 0.25), z.uniform(-1, 1) * (s.half_length - r - 0.25)
                    if self._free_spot(x, y, r):
                        self.spot(x, y, r)
                        break
            return
        if self.next_y is None:
            self.next_y = s.y + 9.0
        while self.next_y < s.y + 32:
            for _ in range(6):
                r = z.uniform(0.38, 0.58)
                x, y = z.uniform(-1, 1) * (s.half_width - r - 0.5), self.next_y + z.uniform(-1.5, 1.5)
                if self._free_spot(x, y, r):
                    self.spot(x, y, r)
                    break
            self.next_y += z.uniform(5.5, 9.0)

    def update(self, dt, active, running):
        """returns the body parts that have just got stuck"""
        s, B, k = self.s, self.s.balls, self.s.body
        if not active:
            if self.all_items or self.holds:
                ids = {id(b) for b, _ in self.holds.values()}
                B.bonds = [f for f in B.bonds if id(f.ball) not in ids]
                self.reset()
            return []
        hangs = {id(f.ball) for f in B.bonds}
        for g, (b, f) in list(self.holds.items()):  # torn off or slipped off
            if id(b) not in hangs:
                del self.holds[g]
                self.calm[g] = FREE
                f['free'] += 1
                f['away'] |= f['free'] >= USED_UP
        self.calm = {g: t - dt for g, t in self.calm.items() if t > dt}
        if running and not self.fixed:
            self._lay_down()
        for f in self.all_items:
            hold = any(q is f for _, q in self.holds.values())
            f['da'] = min(1.0, f['da'] + dt * 1.2) if not f['away'] or hold else f['da'] - dt * 0.7
        self.all_items = [
            f
            for f in self.all_items
            if f['da'] > 0
            and (self.fixed or f['place'][1] > s.y - 12)
            and abs(f['place'][0]) < s.half_width
            and (not s.chamber or abs(f['place'][1]) < s.half_length)
        ]
        new = (
            self._touches()
            if running and s.struggle <= 0 and B.shield <= 0 and s.z <= 0.03 and not s.falling_in
            else []
        )
        near = sorted(self.all_items, key=lambda f: abs(f['place'][1] - s.y - 4))[:COUNT]
        for i, f in enumerate(near):
            t = f['da']
            self.pta[i] = LVector4f(*f['place'], f['r'] * (0.5 + 0.5 * t), t)
        s.render.setShaderInput('n_glue', len(near))
        return new

    def _touches(self):
        s, B, k = self.s, self.s.balls, self.s.body
        me = np.array([s.x, s.y, 0.0])
        f_an = [
            f
            for f in self.all_items
            if f['da'] > 0.6 and not f['away'] and np.hypot(*(f['place'] - me[:2])) < f['r'] + 1.3
        ]
        if not f_an:
            return []
        top = k.ka[:, 2] < k.ke[:, 2]
        P = np.where(top[:, None], k.ka, k.ke)
        r = np.where(top, k.kr[:, 0], k.kr[:, 1])
        low = P[:, 2] - r
        new = []
        for i in np.argsort(low):
            if low[i] > 0.035:
                break
            g = B.limb_groups[int(k.kb[i])]
            if g in self.holds or g in self.calm:
                continue
            for f in f_an:
                if np.hypot(*(P[i, :2] + me[:2] - f['place'])) > f['r'] * 0.92:
                    continue
                kn = int(k.kb[i])
                q = P[i] - [0, 0, r[i]]
                w = np.array([q[0] + me[0], q[1] + me[1], min(0.0, q[2])])
                b = Ball(w, target=0.2, r=0.2)
                b.kind = ON_WALL
                b.anchor = w.copy()
                previous = B.stuck()
                B.bonds.append(
                    StickState(
                        b,
                        g,
                        kn,
                        k.to_local(kn, q),
                        WORLD,
                        -1,
                        w,
                        float(np.linalg.norm(q + me - w)),
                        np.array([0, 0, -1.0]),
                    )
                )
                B.bonds[-1].sluggish = True
                B.newly_stuck += sorted(B.stuck() - previous)
                self.holds[g] = (b, f)
                new.append(g)
                break
        return new
