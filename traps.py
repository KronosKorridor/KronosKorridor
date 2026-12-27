"""The trap course mode: laser barriers, pressure plates and trapdoors in the corridor.
Lasers and red plates trigger an extra volley, green plates switch the cannons off for a moment, and whoever falls through a trapdoor comes back with three balls on the body.
"""

import math
import numpy as np
from panda3d.core import BitMask32, LVector4f, PTA_LVecBase4f
from balls import HALF_WIDTH, ON_WALL

PANEL, RED = 1, 4  # materials in the room shader
MAX_HATCHES, PIT_DEPTH = 6, 2.6  # the floor shader knows this many holes; depth of the shafts
SEGMENT_LENGTH, HIDE_FROM_MIRROR = 3.0, BitMask32.bit(3)  # as in game.py
LEVELS = (0.2, 0.6, 1.0, 1.4, 1.8)


def box(a, b, kind=PANEL, inside=False):
    """Box with face normals of its own; inside = shaft without a lid, seen from the inside"""
    a, b = np.array(a, float), np.array(b, float)
    V, N = [], []
    for i in range(3):
        for s in (0, 1):
            if inside and i == 2 and s:
                continue
            j, k = (i + 1) % 3, (i + 2) % 3
            e = np.zeros((4, 3))
            e[:, i] = (a, b)[s][i]
            e[:, j] = [a[j], b[j], b[j], a[j]]
            e[:, k] = [a[k], a[k], b[k], b[k]]
            n = np.zeros(3)
            n[i] = (2 * s - 1) * (-1 if inside else 1)
            V.append(e)
            N.append(np.repeat(n[None], 4, 0))
    return np.concatenate(V), np.concatenate(N), kind


class Traps:
    def __init__(self, game, mesh, light):
        self.s, self.mesh, self.light = game, mesh, light
        self.all_items = []
        self.pta = PTA_LVecBase4f([LVector4f(0)] * MAX_HATCHES)
        self.count = 0
        game.render.setShaderInputs(hatch=self.pta, n_hatches=0)
        self.reset()

    def reset(self):
        for f in self.all_items:
            f['np'].removeNode()
        self.all_items = []
        self.next_y = 14.0
        self.pause = 0.0
        self.previous_kind = None
        self.s.render.setShaderInput('n_hatches', 0)

    # ---- Building
    def add_mesh(self, parents, parts, green=False, glow=5.0, mirrored=True):
        V = np.concatenate([t[0] for t in parts])
        q = np.arange(len(V)).reshape(-1, 4)
        c = np.zeros((len(V), 4))
        c[:, 0] = np.concatenate([np.full(len(t[0]), t[2]) for t in parts])
        p = self.mesh(
            'trap',
            np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]),
            vertex=V,
            normal=np.concatenate([t[1] for t in parts]),
            texcoord=np.full((len(V), 2), 0.5),
            color=c,
        )
        p.setShader(self.s.sh['gate' if green else 'room'])
        p.setShaderInput('glow', glow)
        p.setTwoSided(True)
        p.reparentTo(parents)
        if not green:
            p.setShaderInput('light', self.light)
        if not mirrored:
            p.hide(HIDE_FROM_MIRROR)
        return p

    def add_trap(self, kind=None, at=None, x=None):
        """The next random trap, or for own levels exactly this one at `at` metres; x = sideways position of gap, plate or trapdoor"""
        r, s = self.s.rng, self.s
        y = self.next_y if at is None else at
        t = s.gate_y
        while t < y - 3:
            t += 80
        if at is None and abs(t - y) < 3.5:
            y = t + 3.5  # not in the middle of a gate
        kinds = ['bottom', 'top', 'gate', 'plates', 'hatches'] + ['blink', 'hatches'] * (y > 45)
        kind = kind or r.choice([a for a in kinds if a != self.previous_kind])
        self.previous_kind = kind
        moves, single = kind == 'moving_gate', dict(good_plate=True, bad_plate=False).get(kind)
        kind = dict(moving_gate='gate', good_plate='plates', bad_plate='plates', hatch='hatches').get(kind, kind)
        n = s.render.attachNewNode(kind)
        n.setY(y)
        f = dict(kind=kind, y=y, np=n, t=r.uniform(0, 3), sharpness=True)
        self.all_items.append(f)
        if kind in ('bottom', 'top', 'blink', 'gate'):
            f['rise'] = {'bottom': (0.28,) if y < 150 else (0.16, 0.32), 'top': (1.12, 1.45, 1.78)}.get(kind, LEVELS)
            top = max(f['rise']) + 0.18
            self.add_mesh(
                n,
                [
                    box((q * (HALF_WIDTH - 0.07) - 0.07, -0.09, 0), (q * (HALF_WIDTH - 0.07) + 0.07, 0.09, top))
                    for q in (-1, 1)
                ],
            )
            f['beam'] = [
                self.add_mesh(n, [box((0, -0.011, z - 0.011), (1, 0.011, z + 0.011), RED) for z in f['rise']], glow=6.0)
                for _ in range(2 if kind == 'gate' else 1)
            ]
            if kind == 'gate':
                f['center'] = r.uniform(-1.9, 1.9) if x is None else x
                f['amplitude'] = (1.6 if moves else 0.0) if at is not None else 0.0 if y < 90 else r.uniform(0.5, 1.1)
                f['posts'] = [self.add_mesh(n, [box((-0.05, -0.07, 0), (0.05, 0.07, top))]) for _ in range(2)]
            self.fit_beams(f)
        elif kind == 'plates':
            w = [True, False, r.random() < 0.4]
            r.shuffle(w)
            f['plates'] = []
            for x, good in zip((-2.1, 0, 2.1), w) if single is None else [(x, single)]:
                a, b, d, z = 0.78, 0.55, 0.05, 0.012
                frame = [((-a, -b), (a, -b + d)), ((-a, b - d), (a, b)), ((-a, -b), (-a + d, b)), ((a - d, -b), (a, b))]
                T = [box((*p, 0), (*q, z), RED) for p, q in frame]
                if good:
                    T += [
                        box((-0.2, -0.2, 0), (0.2, 0.2, z), RED)
                    ]  # green: full square, red: cross - can be told apart without colour too
                else:
                    for v in (-1, 1):
                        c = math.cos(v * 0.7), math.sin(v * 0.7)
                        V, N, A = box((-0.42, -0.035, 0), (0.42, 0.035, z), RED)
                        T.append((V @ np.array([[c[0], c[1], 0], [-c[1], c[0], 0], [0, 0, 1]]), N, A))
                p = self.add_mesh(n, T, green=good, glow=2.2 if good else 3.5, mirrored=False)
                p.setX(x)
                f['plates'].append(dict(np=p, x=x, good=good, active=True))
        else:
            panels = r.sample((-2.1, 0, 2.1), 1 if y < 60 else 2) if at is None else [x]
            f['hatches'] = []
            for x in panels:
                a, b = 0.98, 0.80
                p = n.attachNewNode('hatch')
                p.setX(x)
                hem = self.add_mesh(
                    p,
                    [
                        box(u, v, RED)
                        for q in (-1, 1)
                        for u, v in (
                            ((q * a - 0.02, -b, 0), (q * a + 0.02, b, 0.008)),
                            ((-a, q * b - 0.02, 0), (a, q * b + 0.02, 0.008)),
                        )
                    ],
                    glow=0.9,
                    mirrored=False,
                )
                seam = self.add_mesh(p, [box((-0.012, -b, 0), (0.012, b, 0.008))], mirrored=False)
                lids = []
                for q in (-1, 1):
                    k = p.attachNewNode('lid')
                    k.setX(q * a)
                    self.add_mesh(k, [box((min(0, -q * a), -b, -0.05), (max(0, -q * a), b, -0.004))], mirrored=False)
                    k.hide()
                    lids.append(k)
                pit = self.add_mesh(
                    p,
                    [box((-a, -b, -PIT_DEPTH), (a, b, 0), inside=True)]
                    + [
                        box((-a, q * b - 0.01, z), (a, q * b + 0.01, z + 0.03), RED)
                        for q in (-1, 1)
                        for z in (-0.5, -1.3, -2.1)
                    ],
                    glow=2.5,
                    mirrored=False,
                )
                pit.hide()
                f['hatches'].append(
                    dict(np=p, hem=hem, seam=seam, lids=lids, pit=pit, x=x, a=a, b=b, time=None, is_open=0.0)
                )
        if at is not None:
            return
        self.next_y = y + r.uniform(8.5, 12.5) * max(0.62, 1 - y / 700)

    def fit_beams(self, f):
        """Fit the rays to their span; returns the ranges (x0, x1)"""
        if f['kind'] != 'gate':
            f['beam'][0].setX(-HALF_WIDTH)
            f['beam'][0].setSx(2 * HALF_WIDTH)
            f['pick_zone'] = [(-HALF_WIDTH, HALF_WIDTH)]
            return
        m = min(2.3, max(-2.3, f['center'] + f['amplitude'] * math.sin(f['t'] * 0.9)))
        f['pick_zone'] = [(-HALF_WIDTH, m - 0.95), (m + 0.95, HALF_WIDTH)]
        for p, q, (a, b), x in zip(f['beam'], f['posts'], f['pick_zone'], (m - 0.95, m + 0.95)):
            p.setX(a)
            p.setSx(b - a)
            q.setX(x)

    # ---- Flow
    def update(self, dt, running, endless=True):
        s = self.s
        self.pause = max(0.0, self.pause - dt)
        me = np.array([s.x, s.y, 0.0])
        while endless and self.next_y < s.y + 48:
            self.add_trap()
        for f in [f for f in self.all_items if endless and f['y'] < s.y - 14]:
            f['np'].removeNode()
            self.all_items.remove(f)
        hole = []
        for f in self.all_items:
            f['t'] += dt
            near = abs(f['y'] - s.y) < 1.4
            if 'beam' in f:
                active = f['sharpness']
                if f['kind'] == 'blink':
                    p = f['t'] % 3.0
                    active = active and p < 1.5
                    g = (
                        6.0 if p < 1.5 else (1.2 * (int(p * 16) % 2) if p > 2.6 else 0.0)
                    )  # flickers briefly before it turns on again
                    for q in f['beam']:
                        q.setShaderInput('glow', g if f['sharpness'] else 0.05)
                        q.show() if g > 0 or not f['sharpness'] else q.hide()
                if f['kind'] == 'gate' and f['sharpness'] and f['amplitude']:
                    self.fit_beams(f)
                if active and near and running and not s.falling_in and s.struggle <= 0:
                    x = np.arange(s.x - 0.9, s.x + 0.91, 0.09)
                    x = x[[any(a <= q <= b for a, b in f['pick_zone']) for q in x]]
                    if len(x):
                        P = np.array([(q, f['y'], z) for z in f['rise'] for q in x]) - me
                        if s.body.distance_to(P)[0].min() < 0.01:
                            f['sharpness'] = False
                            [q.setShaderInput('glow', 0.05) for q in f['beam']]
                            self.volley('Laser!  Extra volley')
            for q in f.get('plates', ()):
                if (
                    q['active']
                    and running
                    and s.z <= 0
                    and not s.falling_in
                    and abs(q['x'] - s.x) < 0.80
                    and abs(f['y'] - s.y) < 0.58
                ):
                    q['active'] = False
                    q['np'].setShaderInput('glow', 0.12)
                    if q['good']:
                        self.pause = 6.0
                        s.info_time = 2.0
                        s.t_info.setText('Cannons off!')
                        s.play_sound('gate', 0.7, 1.3)
                        [z.__setitem__('charging', [0, 0]) for z in s.segments]
                    else:
                        self.volley('Wrong plate!  Extra volley')
            for q in f.get('hatches', ()):
                self.hatch(f, q, dt, running, hole)
        for i, l in enumerate(hole[:MAX_HATCHES]):
            self.pta[i] = LVector4f(*l)
        s.render.setShaderInput('n_hatches', min(MAX_HATCHES, len(hole)))

    def hatch(self, f, q, dt, running, hole):
        s = self.s
        on_top = abs(q['x'] - s.x) < q['a'] - 0.06 and abs(f['y'] - s.y) < q['b'] - 0.06 and s.z <= 0.02 and running
        if q['time'] is None:
            if on_top and s.struggle <= 0 and not s.falling_in:
                q['time'] = 0.0
                s.play_sound('splat', 0.5, 0.5)
            return
        q['time'] += dt
        t = q['time']
        opened = 0.28 < t < 4.5
        q['hem'].setShaderInput('glow', 9.0 if t < 0.28 and int(t * 30) % 2 else 3.0 if opened else 0.9)
        if opened and q['is_open'] == 0:
            s.play_sound('gate', 0.6, 0.55)
            q['pit'].show()
            q['seam'].hide()
            [k.show() for k in q['lids']]
        q['is_open'] = min(1.0, q['is_open'] + dt / 0.16) if opened else max(0.0, q['is_open'] - dt / 0.4)
        for v, k in zip((-1, 1), q['lids']):
            k.setR(-v * 96 * q['is_open'] ** 2)
        if q['is_open'] > 0:
            hole.append((q['x'], f['y'], q['a'], q['b']))
            for b in s.balls.all_items:  # whatever lay on the lid falls in too
                if (
                    b.kind == ON_WALL
                    and not b.dying
                    and b.pos[2] < b.r * 1.2
                    and abs(b.pos[0] - q['x']) < q['a']
                    and abs(b.pos[1] - f['y']) < q['b']
                ):
                    b.dying = 0.01
                    b.melted = True
            if opened and q['is_open'] > 0.5 and on_top and not s.falling_in and s.struggle <= 0:
                s.fall_into_pit(q['x'], f['y'], q)
        elif t > 4.5:
            q['time'] = None
            q['pit'].hide()
            q['seam'].show()
            [k.hide() for k in q['lids']]

    def volley(self, text):
        """the nearest cannons fire shortly one after another"""
        s = self.s
        s.info_time = 2.0
        s.t_info.setText(text)
        s.voice('startle', 0.6)
        s.play_sound('gate', 0.8, 0.7)
        self.pause = 0.0
        near = sorted(
            (z for z in s.segments if abs(z['i'] * SEGMENT_LENGTH + 1.5 - s.y) > 1.5),
            key=lambda z: abs(z['i'] * SEGMENT_LENGTH + 1.5 - s.y),
        )[:3]
        for i, (z, q) in enumerate(
            [(z, q) for z in near for q in (0, 1)][: 3 + (s.distance > 100) + (s.distance > 220)]
        ):
            z['charging'][q] = 0.4 + 0.22 * i
