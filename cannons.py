"""Swivelling cannons: when switched on they come out of the holes and point exactly where they are about to shoot.
For this every shot has a seed: while aiming it already produces the same trajectory that the shot really takes later.
"""

import math, random
import numpy as np
import gadgets
from traps import HIDE_FROM_MIRROR
from balls import HALF_WIDTH

NORMAL = [
    np.array(n, float) for n in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))
]  # this is how the hole points into the room
SEGMENT_LENGTH, VIEW, PIT_DEPTH = (
    3.0,
    13.0,
    0.62,
)  # corridor piece, how far they are extended, how deep they sit in the wall when retracted


class Cannons:
    def __init__(self, game, mesh):
        self.s = game
        pick_preset = gadgets.build_up(game, mesh, gadgets.cannon(), game.render, 'cannon')
        pick_preset.setScale(gadgets.SIZE)
        pick_preset.setPos(0, 0, -50)
        pick_preset.hide()
        self.ball_pool = []
        self.pick_preset = pick_preset
        self.barrels = {}

    def reset(self):
        for r in self.barrels.values():
            self._away(r)
        self.barrels = {}

    def _away(self, r):
        r['np'].hide()
        self.ball_pool.append(r['np'])

    def _holes(self):
        s = self.s
        if s.chamber:
            return [
                (
                    ('k', k['index']),
                    k,
                    None,
                    np.array(k['place'], float),
                    NORMAL[k['away']],
                    k['charging'],
                    k.get('seed', 0.0),
                    k.get('off', 0.0) if s.resists else 0.0,
                )
                for k in s.cannons
            ]
        return [
            (
                (k['i'], q),
                k,
                q,
                np.array([(-1, 1)[q] * (HALF_WIDTH - 0.02), k['i'] * SEGMENT_LENGTH + 1.5, 1.45]),
                NORMAL[q],
                k['charging'][q],
                k['seed'][q],
                0.0,
            )
            for k in s.segments
            if abs(k['i'] * SEGMENT_LENGTH + 1.5 - s.y) < VIEW
            for q in (0, 1)
        ]

    def update(self, dt):
        s = self.s
        own = s.hunt.hole if s.hunting else None  # hunt: this barrel is the player
        shown = s.settings['cannons'] or s.awakening
        active = (shown or own is not None) and s.mode in ('running', 'end', 'pause')
        da = set()
        for key, k, q, place, n, charging, seed, off in self._holes() if active else ():
            if not shown and k is not own:
                continue
            da.add(key)
            r = self.barrels.get(key)
            if r is None:
                np_ = self.ball_pool.pop() if self.ball_pool else self.pick_preset.copyTo(s.render)
                np_.setZ(-50)
                np_.show()
                r = self.barrels[key] = dict(np=np_, outside=0.0, u=n.copy(), push=0.0)
            r['place'], r['n'] = place, n
            start = np.array([s.x, s.y]) - place[:2]
            lengthwise = min(max(float(start @ n[:2]), 0.0), 0.55)
            near = (
                float(np.hypot(*(start - n[:2] * lengthwise))) < 0.5
                or s.cam_state is not None
                and float(np.linalg.norm(s.cam_state[0] - place - n * 0.3)) < 0.75
                or k.get('asleep', False)
            ) and k is not own  # standing next to it you do not bump into it: it retracts
            r['outside'] += ((0.0 if near else 1.0) - r['outside']) * (1 - math.exp(-dt * (9 if near else 3.5)))
            r['push'] *= math.exp(-dt * 7)
            if off > 0:
                wanted = n * 0.8 + [0, 0, -0.6]  # shot down: hangs limply
            elif charging > 0:
                wanted = s.trajectory(k, q, random.Random(seed))[1]
            elif k is own:
                wanted = s.hunt.facing()
            elif s.hunting:
                wanted = n
            else:
                wanted = np.array([s.x, s.y, 1.05 if s.lying < 0.5 else 0.4]) - place
            wanted = self._free(wanted, n)
            r['u'] = r['u'] + (wanted - r['u']) * (1 - math.exp(-dt * (60 if k is own else 16 if charging > 0 else 2.5)))
            r['u'] /= np.linalg.norm(r['u'])
            self._put_at(r)
            hidden = k is own and not s.settings['own_barrel'] and s.mode != 'end'
            r['np'].hide() if hidden else r['np'].show()
        for key in [key for key in self.barrels if key not in da]:
            self._away(self.barrels.pop(key))

    @staticmethod
    def _free(u, n):
        """not further than about 68 degrees to the side"""
        u = u / max(1e-6, float(np.linalg.norm(u)))
        c = float(u @ n)
        if c < 0.37:
            q = u - n * c
            u = n * 0.37 + q * (0.929 / max(1e-6, float(np.linalg.norm(q))))
        return u

    def _put_at(self, r):
        f = r['outside']
        u = r['u'] * f + r['n'] * (1 - f)
        u /= np.linalg.norm(u)
        p = r['place'] - r['n'] * (PIT_DEPTH * (1 - f) - 0.02) - u * 0.07 * r['push']
        r['np'].setPos(*map(float, p))
        r['np'].setHpr(
            math.degrees(math.atan2(-u[0], u[1])), math.degrees(math.asin(max(-1.0, min(1.0, float(u[2]))))), 0.0
        )
        r['np'].setShaderInput('glow', 3.5 + 30 * r['push'])

    def muzzle(self, k, q):
        """Where the ball leaves the barrel; None if none is extended here right now"""
        r = self.barrels.get(('k', k.get('index')) if q is None else (k['i'], q))
        return None if r is None or r['outside'] < 0.5 else r['place'] + r['u'] * gadgets.MUZZLE

    def fire(self, k, q, v):
        r = self.barrels.get(('k', k.get('index')) if q is None else (k['i'], q))
        if r is not None:
            r['u'] = self._free(v, r['n'])
            r['push'] = 1.0
            self._put_at(r)
