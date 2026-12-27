"""Special balls and what they do: late fuses, mother balls, decoys, twins, merging, hardening. Plus everything that belongs to it:
salvos (decoy and barrage), tearing off in full run and the emergency discharge.

Which types occur is set on the page "Ball types" (settings['types']): 0 = off, 1 = rare, 2 = normal, 3 = often.
To add a type: a name in KINDS, what it does in `BallTypes.update`, its look in the shader GOO_F (`special`). See docs/EXTENDING.md."""

import math
import numpy as np
from panda3d.core import LVector4f, PTA_LVecBase4f
from balls import Ball, FLYING, FREE, ON_BODY, ON_WALL, launch, norm
from chamber import ARM_L, Bond, HEAD, TORSO, LEG_L, LEG_R, StickState

KINDS = ('late', 'mother', 'decoy', 'twins')
CHANCE = (0.0, 0.08, 0.17, 0.32)  # share of the shots: off, rare, normal, often
HARD_AFTER = (0.0, 50.0, 28.0, 15.0)  # seconds until a ball is completely hard: off, slow, normal, fast
DEFAULTS = dict(late=0, mother=0, decoy=0, twins=0, merge=False, harden=0, tie=False, awakening=True)
SMALL = 0.10  # size of a late fuse before it swells
FUSE = (3.5, 5.5)  # seconds until it swells
MERGE_AFTER = 3.5  # seconds two balls have to touch before they grow into one
BODY_LIMIT = {TORSO: 0.27, LEG_L: 0.33, LEG_R: 0.33}  # merged balls do not get bigger than this on the body, arms 0.29
POINTS = 24  # points of a strand (as many as in the shader STRAND_V)
THICK = 0.020  # the middle of the thread keeps this far away from the skin
STRAND = 1.0  # its length at rest (m)
PIECE = STRAND / (POINTS - 1)
HINTS = dict(
    late='Late fuse: tear it off before it swells!',
    mother='Mother ball: it bursts into small ones!',
    decoy='Decoy: do not touch it!',
    twins='Twins: mind the strand between them!',
)


class Strand:
    """The tough thread between two twin balls: a chain of points. Whatever a point touches - a body, a pillar, another ball - it
    stays stuck to, so the thread wraps around things instead of slipping through. It cannot be stretched by a flying ball:
    that one swings around on the rest of it."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.P = a.pos + (b.pos - a.pos) * np.linspace(0, 1, POINTS)[:, None]
        self.old = self.P - a.v * (1 / 60)
        self.stuck = {}  # point -> (body, bone, place in the coordinates of the bone), (ball, None, direction) or (None, None, place)
        self.near = {}  # body -> nearest bone of every point and its place there: so it moves along with arms and legs
        self.balls = {}  # where the other balls were in the last step
        self.tight = 0.0
        self.whole, self.held = True, 0.0  # held: seconds since it has come to rest on her

    def alive(self, items):
        return all(id(x) in items and not x.dying and x.kind != FREE for x in (self.a, self.b))

    def follow(self, bodies, balls=None):
        """stuck points move with what they stick to"""
        where = {id(k): place for k, place in bodies}
        for j, (k, bone, p) in list(self.stuck.items()):
            if k is None:
                self.P[j] = p
            elif bone is None:
                if k.dying or k.kind not in (ON_BODY, ON_WALL) or balls is not None and id(k) not in balls:
                    del self.stuck[j]
                else:
                    self.P[j] = k.pos + p * k.r
            elif id(k) in where:
                self.P[j] = k.to_world(bone, p) + where[id(k)]
            else:
                del self.stuck[j]

    def _solve(self, P, fixed):
        """every section between two stuck points keeps its length"""
        f = np.nonzero(fixed)[0]
        n = np.diff(f)
        rest = np.repeat(np.maximum(PIECE, 0.98 * np.linalg.norm(P[f[1:]] - P[f[:-1]], axis=1) / n), n)
        w = np.where(fixed, 0.0, 1.0)
        i = np.arange(POINTS)
        left, right = f[np.searchsorted(f, i, 'right') - 1], f[np.minimum(np.searchsorted(f, i), len(f) - 1)]
        for q in range(10):
            for odd in (0, 1):
                i = np.arange(odd, POINTS - 1, 2)
                d = P[i + 1] - P[i]
                l = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
                e = d * (np.maximum(l - rest[i], 0) / l / np.maximum(w[i] + w[i + 1], 1))[:, None]
                P[i] += e * w[i][:, None]
                P[i + 1] -= e * w[i + 1][:, None]
            if q in (0, 5):  # never further from the next stuck point than the thread reaches
                for end, r in ((left, rest[np.maximum(left, 0) - (left == POINTS - 1)]), (right, rest[np.maximum(right - 1, 0)])):
                    d = P - P[end]
                    l = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
                    P -= d * (np.maximum(l - r * abs(np.arange(POINTS) - end), 0) / l * w)[:, None]
        P[1:-1] += (w[1:-1] * 0.30)[:, None] * ((P[:-2] + P[2:]) / 2 - P[1:-1])  # a little stiff: it does not crumple

    @staticmethod
    def _out(k, p, start=None):
        """the nearest place on the skin, and the bone there; in a fold where there is none: the place it came from"""
        for _ in range(8):
            d, i, out = k.distance_to(p, True)
            if d[0] >= THICK - 1e-3:
                return p, int(k.kb[i[0]])
            p = p + out[0] * (THICK + 5e-4 - d[0])
        if start is not None and k.distance_to(start, True)[0][0] > k.distance_to(p, True)[0][0]:
            p = start
        return p, int(k.kb[k.distance_to(p, True)[1][0]])

    @staticmethod
    def _first(start, way, distance):
        """walks along the way in small steps; for every point the first place where it is inside, or -1"""
        n = min(16, max(1, math.ceil(float(np.linalg.norm(way, axis=1).max()) / 0.016)))
        q = start + way * (np.arange(1, n + 1) / n)[:, None, None]
        inside = distance(q.reshape(-1, 3)).reshape(n, -1)
        return q, np.where(inside.any(0), inside.argmax(0), -1)

    def move(self, dt, g, bodies, columns, balls):
        """returns (body, place) or (None, pillar) if the thread is touching one, or None"""
        self._hold()
        ends = self.a.pos, self.b.pos
        before = self.P.copy()
        v = np.clip(self.P - self.old, -0.2, 0.2) * math.exp(-dt * 2.5)
        self.follow(bodies, {id(b) for b in balls})
        fixed = np.zeros(POINTS, bool)
        fixed[[0, -1, *self.stuck]] = True
        P = self.P + np.where(fixed[:, None], 0, v)
        P[~fixed, 2] -= g * dt * dt
        P[0], P[-1] = ends
        self._solve(P, fixed)
        P[1:-1, 2] = np.maximum(P[1:-1, 2], 0.02)
        touched = None
        # points inside the twin balls themselves cannot be seen and touch nothing
        hidden = (np.linalg.norm(P - ends[0], axis=1) < self.a.r * 0.8) | (np.linalg.norm(P - ends[1], axis=1) < self.b.r * 0.8)
        free = np.nonzero(~fixed & ~hidden)[0]
        for k, place in bodies:
            held = [j for j, q in self.stuck.items() if q[0] is k]
            if held:
                touched = k, place
                deep = k.distance_to(P[held] - place, True)[0] < THICK - 0.008
                for j in np.array(held)[deep]:  # knee or elbow bent: it slides out of the fold
                    p, bone = self._out(k, P[j] - place)
                    P[j] = p + place
                    self.stuck[int(j)] = k, bone, k.to_local(bone, p)
            if abs(P[:, :2] - place[:2]).max(1).min() > 1.3:
                self.near.pop(id(k), None)
                continue
            if len(free):
                start = before[free] - place
                if id(k) in self.near:
                    bones, local = self.near[id(k)]
                    M = k.M[bones[free]]
                    start = np.einsum('nij,nj->ni', M[:, :, :3], local[free]) + M[:, :, 3]
                q, first = self._first(start, P[free] - place - start, lambda x: k.distance_to(x, True)[0] < THICK)
                for m in np.nonzero(first >= 0)[0]:
                    j, p = int(free[m]), q[first[m], m]
                    p, bone = self._out(k, p, start[m])  # out again, on the side it came from
                    P[j] = p + place
                    touched = k, place
                    self.stuck[j] = k, bone, k.to_local(bone, p)
            self._round(P, k, place, hidden)
            bones = k.kb[k.distance_to(P - place, True)[1]]
            M = k.M[bones]
            self.near[id(k)] = bones, np.einsum('nji,nj->ni', M[:, :, :3], P - place - M[:, :, 3])
        for c in columns:
            if abs(P[:, :2] - c[:2]).max(1).min() > 1.2:
                continue
            free = [j for j in range(1, POINTS - 1) if j not in self.stuck and not hidden[j]]
            if free:
                R = c[2] + THICK
                q, first = self._first(before[free], P[free] - before[free], lambda x: np.hypot(x[:, 0] - c[0], x[:, 1] - c[1]) < R)
                for m in np.nonzero(first >= 0)[0]:
                    p = q[first[m], m].copy()
                    u = p[:2] - c[:2]
                    p[:2] = c[:2] + u / max(1e-6, math.hypot(*u)) * R
                    P[free[m]] = p
                    self.stuck[free[m]] = None, None, p
            if any(q[0] is None and math.hypot(*(q[2][:2] - c[:2])) < c[2] + 0.1 for q in self.stuck.values()):
                touched = touched or (None, c)
        for b in balls:
            was, self.balls[id(b)] = self.balls.get(id(b), b.pos), b.pos.copy()
            if b is self.a or b is self.b or b.kind not in (ON_BODY, ON_WALL) or b.dying:
                continue
            free = [j for j in range(1, POINTS - 1) if j not in self.stuck and not hidden[j]]
            if not free or np.linalg.norm(P[free] - b.pos, axis=1).min() > b.r + 0.3:
                continue
            start = before[free] - was
            start *= np.maximum(1, (b.r + THICK) / np.maximum(np.linalg.norm(start, axis=1), 1e-6))[:, None]  # it has only grown over it
            q, first = self._first(start, P[free] - b.pos - start, lambda x: np.linalg.norm(x, axis=1) < b.r)
            for m in np.nonzero(first >= 0)[0]:
                p = q[first[m], m]
                u = p / max(1e-6, float(norm(p)))
                P[free[m]] = b.pos + u * b.r
                self.stuck[free[m]] = b, None, u
        self.old = before
        self.P = P
        return touched

    def _round(self, P, k, place, hidden):
        """a long stretch would cut straight through a thigh or the waist: a neighbour gives way and lies on the curve in between"""
        length = np.linalg.norm(np.diff(P, axis=0), axis=1)
        for _ in range(3):
            gaps = np.nonzero((length > 1.6 * PIECE) & ~(hidden[1:] & hidden[:-1]))[0]
            if not len(gaps):
                return
            m = (P[gaps] + P[gaps + 1]) / 2 - place
            d = k.distance_to(m, True)[0]
            q = int(d.argmin())
            if d[q] > 0.004:
                return
            i = int(gaps[q])
            before = length[i - 1] if i > 0 else 9.0
            after = length[i + 1] if i + 1 < POINTS - 1 else 9.0
            j = i if before < after else i + 1
            if not 0 < j < POINTS - 1:
                return
            p, bone = self._out(k, m[q])
            P[j] = p + place
            self.stuck[j] = k, bone, k.to_local(bone, p)
            length = np.linalg.norm(np.diff(P, axis=0), axis=1)

    def ties(self, k, groups):
        """which limbs of this body the thread holds together: (group, bone, place) twice"""
        L = []
        for x, j in ((self.a, 0), (None, None), (self.b, POINTS - 1)):
            if x is None:
                L += [(j, bone, p) for j, (q, bone, p) in sorted(self.stuck.items()) if q is k]
            elif x.kind == ON_BODY:
                L.append((j, x.bones, x.l_anchor))
        for (i, a, p), (j, b, q) in zip(L, L[1:]):
            if groups[a] != groups[b] and norm(k.to_world(a, p) - k.to_world(b, q)) < 0.40:
                yield (groups[a], a, p), (groups[b], b, q)

    def torn(self):
        """pulled apart too far"""
        return np.linalg.norm(np.diff(self.P, axis=0), axis=1).max() > 0.40

    def span(self, wall_first):
        """tied to wall or floor: the last fixed place, the first one on her body, and how much thread lies in between"""
        on, wall = (self.b, self.a) if wall_first else (self.a, self.b)
        order = sorted(self.stuck, reverse=not wall_first)
        end, last = (0, POINTS - 1) if wall_first else (POINTS - 1, 0)
        p, hers = wall.pos, on.pos
        for j in order:
            k = self.stuck[j][0]
            if k is None or getattr(k, 'kind', None) == ON_WALL:
                p, end = self.P[j], j
            else:
                hers, last = self.P[j], j
                break
        return p, hers, PIECE * abs(last - end)

    def _hold(self):
        """a flying ball does not get further than the thread reaches"""
        a, b = self.a, self.b
        if not self.stuck and a.kind == FLYING and b.kind == FLYING:
            d = b.pos - a.pos
            l = max(1e-6, float(norm(d)))
            if l > STRAND:
                u = d / l
                a.pos = a.pos + u * (l - STRAND) / 2
                b.pos = b.pos - u * (l - STRAND) / 2
                e = max(0.0, float((b.v - a.v) @ u)) / 2
                a.v, b.v = a.v + u * e, b.v - u * e
            return
        for x, first in ((a, True), (b, False)):
            if x.kind != FLYING:
                continue
            if self.stuck:
                j = min(self.stuck) if first else max(self.stuck)
                p, reach = self.P[j], PIECE * (j if first else POINTS - 1 - j)
            else:
                p, reach = (b if first else a).pos, STRAND
            d = x.pos - p
            l = max(1e-6, float(norm(d)))
            reach = max(0.12, reach)
            if l > reach:
                u = d / l
                x.pos = p + u * reach
                x.v = x.v - u * max(0.0, float(x.v @ u))


class Tie(Bond):
    """The thread holds two limbs together, until one of the twin balls is torn off"""

    sluggish = True  # gives way later than a ball does
    length = property(lambda self: self.l0)

    def alive(self):
        return self.strand.whole and self.ball.kind == ON_BODY and not self.ball.dying


class BallTypes:
    def __init__(self, game):
        self.s = game
        self.pool = []
        self.known = set()  # types whose hint has been shown already
        self.reset()

    def reset(self):
        self.strands = []
        self.salvo = []  # shots to come: [seconds, cannon, side, target]
        self.slow = 0.0  # how much strands slow her down (0..1)
        self.pull = np.zeros(2)
        self.next_barrage = 26.0
        self.charge = 0.0  # emergency discharge: 1 = ready
        self.used = False
        self.wait = 0.0  # seconds until she can tear off in full run again
        self.next_look = 0.0
        for p, _ in self.pool:
            p.hide()

    # ---- settings
    def level(self, name):
        """how often a type occurs right now; the awakening trap brings them in one phase at a time"""
        s = self.s
        w = s.settings['types']
        n = w[name]
        if s.awakening and name != 'tie':  # the rule for the strand is yours alone
            if w['awakening'] and name != 'harden':  # switched off means off
                n = n or (True if name == 'merge' else 2)
            n = n if s.trap.brings(name) else 0
        return int(n)

    # ---- shots
    def dress(self, b, thrown=False):
        """makes some of the shots special. thrown: aimed by hand, so a decoy stays on its course"""
        s, r = self.s, self.s.rng
        if s.mode != 'running':
            return
        q = r.random()
        for name in KINDS:
            if name == 'decoy' and (s.tagging or s.resists or sum(x.type == 'decoy' for x in s.balls.all_items) >= 3):
                continue
            q -= CHANCE[self.level(name)]
            if q < 0:
                break
        else:
            return
        size = b.target / 0.28
        b.ice = False
        if name == 'late':
            b.type, b.fuse, b.full, b.target = 'late', r.uniform(*FUSE), b.target, SMALL * size
        elif name == 'mother':
            b.type, b.r, b.target = 'mother', 0.135 * size, 0.135 * size
        elif name == 'decoy':
            b.type, b.r, b.target, b.leap = 'decoy', 0.12 * size, 0.12 * size, 0
            if not thrown:
                z = self._decoy_place()
                b.v = launch(b.pos, z, 11.0, s.balls.g)[0]
        else:
            u = np.array([-b.v[1], b.v[0], 0.0]) / max(1e-6, math.hypot(*b.v[:2]))
            x = Ball(b.pos - u * 0.16, b.v - u * 0.7, b.target, r=b.r)
            b.pos, b.v = b.pos + u * 0.16, b.v + u * 0.7
            x.type = b.type = 'twins'
            x.shot, x.leap, x.owner = b.shot, b.leap, b.owner
            s.balls.all_items.append(x)
            self.strands.append(Strand(b, x))
            del self.strands[:-6]

    def _decoy_place(self):
        """on the floor, where she wants to go"""
        s, r = self.s, self.s.rng
        me = np.array([s.x, s.y])
        way = float(np.hypot(*s.v))
        for _ in range(12):
            w = math.atan2(s.v[1], s.v[0]) + r.uniform(-0.6, 0.6) if way > 1 else r.uniform(0, 6.283)
            p = me + np.array([math.cos(w), math.sin(w)]) * r.uniform(1.4, 2.8 + 0.5 * way)
            p = np.clip(p, [-s.half_width + 0.4, -s.half_length + 0.4 if s.chamber else -1e9], [s.half_width - 0.4, s.half_length - 0.4 if s.chamber else 1e9])
            if math.hypot(*(p - me)) > 1.0 and not s.pillars.near(p, 0.3):
                break
        return np.array([p[0], p[1], 0.06])

    def _guns(self):
        """everything that can fire: (cannon, side, place); side is None in the chamber"""
        s = self.s
        if s.chamber:
            own = s.hunt.hole if s.hunting else None
            return [(k, None, k['place']) for k in s.cannons if k is not own and not k.get('off', 0) > 0]
        from game import SEGMENT_LENGTH

        L = [(k, q, np.array([(-1, 1)[q] * s.half_width, k['i'] * SEGMENT_LENGTH + 1.5, 1.45])) for k in s.segments for q in (0, 1)]
        return [x for x in L if 2 < abs(x[2][1] - s.y) < 11]

    def trigger(self, target=None):
        """A decoy was touched: after a second the cannons fire at her - or at the place where another ball hit it"""
        s = self.s
        guns = self._guns()
        s.rng.shuffle(guns)
        for i, (k, q, _p) in enumerate(guns[: 8 if s.chamber else 6]):
            self.salvo.append([1.0 + 0.05 * i, k, q, target])
        s.play_sound('wall', 0.8, 1.5)
        s.info_time = 1.4
        s.t_info.setText('Decoy triggered!' if target is None else 'The trap falls for its own decoy!')

    def barrage(self):
        """Hole after hole fires, a wave that runs around the room: keep running ahead of it"""
        s = self.s
        guns = self._guns()
        if not s.chamber or not guns or self.salvo:
            return
        guns.sort(key=lambda g: math.atan2(g[2][1], g[2][0]))
        start, turn = s.rng.randrange(len(guns)), s.rng.choice((-1, 1))
        n = min(len(guns), 16)
        for i in range(n):
            k, q, _p = guns[(start + turn * i) % len(guns)]
            self.salvo.append([1.1 + i * min(0.22, 2.6 / n), k, q, 'here'])
        s.play_sound('wall', 0.9, 0.8)
        s.info_time = 1.8
        s.t_info.setText('BARRAGE - keep running!')

    def _fire(self, dt):
        s = self.s
        for x in list(self.salvo):
            x[0] -= dt
            t, k, q, target = x
            if t < 0.9:
                ring = k['np'] if q is None else k['rings'][q]
                ring.setShaderInput('glow', 6.0 + 24 * abs(math.sin(t * 20)))
            if t <= 0:
                self.salvo.remove(x)
                if len(s.balls.all_items) > s.pause_from + 14 and s.chamber:
                    continue
                if isinstance(target, str):
                    target = np.array([s.x, s.y, s.rng.choice((0.4, 0.8, 1.2))])
                s._shoot(k, q, target, special=False)

    # ---- every frame
    def update(self, dt, running):
        s = self.s
        sets = [(s.balls, s.body, np.array([s.x, s.y, 0.0]))]
        if s.tagging and s.rival is not None:
            sets.append((s.rival.balls, s.rival.k, s.rival.pos))
        speed = self.level('harden')
        merge = bool(self.level('merge'))
        self.next_look -= dt
        look = self.next_look <= 0
        if look:
            self.next_look = 0.25
        for B, k, me in sets:
            B.hardening = speed > 0
            for b in list(B.all_items):
                if b.dying:
                    continue
                if b.into is not None:
                    self._flow(B, b, dt)
                    continue
                if speed and b.kind == ON_BODY and b.age > 2.0:
                    b.hard = min(1.0, b.hard + dt / HARD_AFTER[speed])
                if not b.type:
                    continue
                if b.type not in self.known and b.kind != FREE and running and s.info_time <= 0:
                    self.known.add(b.type)
                    s.info_time = 2.6
                    s.t_info.setText(HINTS[b.type])
                if b.type == 'late':
                    self._late(b, dt)
                elif b.type == 'mother' and b.kind != FLYING:
                    self._burst(B, b, me)
                elif b.type == 'decoy':
                    self._decoy(b, sets, running)
            if merge and look:
                self._merge(B)
        self._strands(dt, sets)
        if running and s.struggle <= 0:
            self._fire(dt)
            free = s.chamber and not (s.hunting or s.tagging or s.resists)
            if free and s.settings['barrage'] and not s.awakening and s.time > 15:
                self.next_barrage -= dt
                if self.next_barrage <= 0:
                    self.next_barrage = s.rng.uniform(22, 34)
                    self.barrage()
        elif not running:
            self.salvo = []
        self.wait = max(0.0, self.wait - dt)

    def _late(self, b, dt):
        """sits there small and harmless, then swells within half a second"""
        if b.kind == FLYING:
            return
        if b.kind == FREE:
            b.type = ''
            return
        b.fuse -= dt
        if b.fuse <= 0 and b.push == 1.0:
            b.push = 1.0 / max(0.004, self.s.balls.growth_wall if b.kind == ON_WALL else self.s.balls.growth) * 0.36
            b.target = b.full
            b.wobble = 1.0
            self.s.play_sound('splat', 0.9, 0.7, place=b.pos)
        elif b.fuse <= 0 and (b.r > b.target - 0.012 or b.fuse < -1.5):
            b.push, b.type = 1.0, ''

    def _burst(self, B, b, me):
        """the mother ball splits up: some of the small ones stay on her, the others fly around"""
        s, r = self.s, self.s.rng
        b.type, size = '', b.r / 0.135
        on_her = b.kind == ON_BODY
        n = r.randint(5, 6)
        away = b.pos - b.anchor if b.anchor is not None else np.array([0.0, 0.0, 1.0])
        if on_her:
            away = np.array([b.pos[0] - me[0], b.pos[1] - me[1], 0.3])
        away = away / max(1e-6, float(norm(away)))
        for i in range(n):
            q = np.array([r.gauss(0, 1) for _ in range(3)])
            q /= max(1e-6, float(norm(q)))
            x = Ball(b.pos + q * 0.10 * size, away * r.uniform(1.0, 2.6) + q * 1.9 + [0, 0, 1.2], r.uniform(0.14, 0.18) * size, r=0.05 * size)
            x.shot, x.counted, x.owner = b.shot, True, ''
            B.all_items.append(x)
            if on_her and i < 3:
                x.pos = b.pos + q * r.uniform(0.15, 0.30)
                B.stick(x, me)
            elif B is not s.balls:  # what misses the opponent belongs to the room again
                B.all_items.remove(x)
                s.balls.all_items.append(x)
        if on_her:
            b.r, b.target = 0.06 * size, 0.16 * size
        else:
            b.dying = 0.01
        b.wobble = 1.0
        s.play_sound('splat', 0.9, 1.25, place=b.pos)
        s.play_sound('release', 0.5, 1.3, place=b.pos)

    def _decoy(self, b, sets, running):
        s = self.s
        if b.kind == FREE or not running or s.struggle > 0:
            return
        B, k, me = sets[0]
        if abs(b.pos[1] - me[1]) < 1.6 and float(k.distance_to(b.pos - [me[0], me[1], s.z])[0][0]) < b.r + 0.03:
            b.dying = 0.01
            return self.trigger()
        if b.kind == ON_WALL:
            for x in B.all_items:
                if x.kind == FLYING and x.age > 0.1 and x.type != 'decoy' and norm(x.pos - b.pos) < x.r + b.r + 0.05:
                    b.dying = 0.01
                    return self.trigger(b.pos + [0, 0, 0.05])

    # ---- merging
    def _merge(self, B):
        """balls that touch for a while grow into one: it holds more firmly, but comes off in one go"""
        tied = {id(q) for f in B.bonds for q in ((f.other,) if not isinstance(f, StickState) else (f.ball,)) if q is not None}
        tied_wall = tied | {id(f.ball) for f in B.bonds}
        busy = {id(x.into) for x in B.all_items if x.into is not None}
        ok = lambda b: not (b.dying or b.type or b.mouth or b.wall_fixed or b.into is not None or id(b) in busy) and b.r > 0.06
        for kind in (ON_BODY, ON_WALL):
            L = [b for b in B.all_items if b.kind == kind and ok(b) and b.age > 2 and (kind == ON_BODY or id(b) not in tied_wall)]
            if len(L) < 2:
                continue
            P, R = np.array([b.pos for b in L]), np.array([b.r for b in L])
            D = np.linalg.norm(P[:, None] - P[None], axis=2)
            touching = np.argwhere(np.triu(D < 0.93 * (R[:, None] + R), 1))
            taken = set()
            for i, j in touching:
                a, b = (L[i], L[j]) if L[i].r >= L[j].r else (L[j], L[i])
                if id(a) in taken or id(b) in taken or id(b) in tied:
                    continue
                r = (a.r**3 + b.r**3) ** (1 / 3)
                if kind == ON_BODY:
                    g = B.limb_groups[a.bones]
                    if g == HEAD or g != B.limb_groups[b.bones] or r > BODY_LIMIT.get(g, 0.29) * B.size_factor:
                        continue
                else:
                    same = [abs(a.anchor[n] - b.anchor[n]) < 1e-3 for n in range(3)] if a.anchor is not None and b.anchor is not None else [False]
                    if not any(same) or a.column is not b.column or r > (0.9 if B.endless else 0.44):
                        continue
                t = b.touching.get(id(a), 0.0) + 0.25
                b.touching = {id(a): t}
                if t >= MERGE_AFTER:
                    b.into, b.flow, b.touching = a, (a.r, b.r, 0.0), {}
                    a.hard = (a.hard * a.r**3 + b.hard * b.r**3) / (a.r**3 + b.r**3)
                    a.wobble = b.wobble = 0.7
                    taken |= {id(a), id(b)}
                    self.s.play_sound('can_stick', 0.45, 0.6, place=a.pos)

    def _flow(self, B, b, dt):
        """the smaller ball b is drawn into the bigger one, the volume stays the same"""
        a = b.into
        if a.dying or a.kind != b.kind:
            b.into = None
            return
        ra, rb, t = b.flow
        t = min(1.0, t + dt / 1.1)
        b.flow = ra, rb, t
        b.r = b.target = max(0.02, rb * (1 - t))
        a.r = max(a.r, (ra**3 + rb**3 * (1 - (1 - t) ** 3)) ** (1 / 3))
        a.target = max(a.target, a.r)
        if b.kind == ON_WALL and a.column is None:
            for i in (0, 1):
                if abs(a.anchor[i] - b.anchor[i]) > 1e-3:
                    shift = (a.pos[i] - b.pos[i]) * min(1.0, dt * 2.5)
                    b.pos[i] += shift
                    b.anchor[i] += shift
        if t >= 1:
            a.parts += b.parts
            a.wobble = 0.8
            has = {f.gb for f in B.bonds if f.ball is a}
            for f in [f for f in B.bonds if f.ball is b]:  # what it held is now held by the big one
                if f.gb in has:
                    B.bonds.remove(f)
                    continue
                f.l0, f.ball = f.length, a
                f.r0 = f.radius(a, f.other)
                has.add(f.gb)
            b.into, b.dying = None, 0.95

    # ---- strands
    def _strands(self, dt, sets):
        s = self.s
        self.slow, self.pull = 0.0, np.zeros(2)
        if not self.strands:
            return
        items = {id(b) for B, _, _ in sets for b in B.all_items}
        bodies = self.bodies = [(k, np.asarray(me, float) + ([0, 0, s.z] if B is s.balls else [0, 0, 0])) for B, k, me in sets]
        keep = []
        others = [b for B, _, _ in sets for b in B.all_items if b.kind in (ON_BODY, ON_WALL)]
        for f in self.strands:
            f.whole = False
            if not f.alive(items):
                s.play_sound('release', 0.35, 1.5, place=f.P[POINTS // 2])
                continue
            touched = None
            here = [b for b in others if norm(b.pos - f.P[POINTS // 2]) < 1.6]
            for _ in range(2):
                touched = f.move(dt / 2, s.balls.g, bodies, s.pillars.columns, here) or touched
            kinds = f.a.kind, f.b.kind
            if touched and FLYING in kinds:  # it wraps around her or a pillar: the balls swing in from both sides
                for b in (f.a, f.b):
                    if b.kind == FLYING:
                        z = np.array([touched[1][0], touched[1][1], b.pos[2] - 0.02]) - b.pos
                        b.v = b.v * math.exp(-dt * 7) + z / max(0.05, float(norm(z))) * 60 * dt
            if abs(f.P[:, 1] - s.y).min() < 2:
                if kinds == (ON_BODY, ON_BODY) and f.a in s.balls.all_items:
                    self.slow += 0.16
                elif kinds.count(ON_BODY) == 1 and ON_WALL in kinds:  # tied to wall or floor like on a rubber band
                    on, wall = (f.a, f.b) if f.a.kind == ON_BODY else (f.b, f.a)
                    if on in s.balls.all_items:
                        p, hers, reach = f.span(wall is f.a)
                        v = p[:2] - hers[:2]
                        l = max(1e-6, float(np.hypot(*v)))
                        e = l - 1.1 * max(0.25, reach)
                        if e > 0:
                            self.pull += v / l * min(2.6, 3.4 * e)
                            f.tight += dt * (1 + e)
                elif kinds == (ON_WALL, ON_WALL) and touched and touched[0] is s.body:
                    self.slow += 0.6  # across the path: she tears through it
                    f.tight += 1.6 * dt * (np.hypot(*s.v) > 0.3)
            if f.tight > 1.4 or f.torn():
                s.play_sound('release', 0.6, 1.3, place=f.P[POINTS // 2])
                continue
            f.whole = True
            keep.append(f)
            if self.level('tie'):
                self._tie(f, dt, sets, kinds)
        self.strands = keep
        self.slow = min(0.65, self.slow)

    def _tie(self, f, dt, sets, kinds):
        """optional rule: the thread ties arms, legs and body together"""
        f.held = 0.0 if FLYING in kinds else f.held + dt
        if f.held < 0.4:
            return
        for B, k, _ in sets:
            ball = next((x for x in (f.a, f.b) if x.kind == ON_BODY and any(x is y for y in B.all_items)), None)
            if ball is None:
                continue
            here = [x for x in B.bonds if isinstance(x, Tie) and x.strand is f]
            tied = {frozenset((x.ga, x.gb)) for x in here}
            for (ga, a, p), (gb, b, q) in f.ties(k, B.limb_groups):
                pair = frozenset((ga, gb))
                if pair in tied or len(tied) >= 2 or not B._allowed(ga, k.names[a], gb, k.names[b], 0.2):
                    continue
                if ga < ARM_L:  # the limb comes first, what holds it second
                    ga, a, p, gb, b, q = gb, b, q, ga, a, p
                v = k.to_world(a, p) - k.to_world(b, q)
                l = max(float(norm(v)), 1e-4)
                frame = k.M[b if gb in (TORSO, HEAD) else k.index['spine03'], :, :3]
                previous = B.stuck()
                x = Tie(ball, ga, a, np.array(p, float), gb, b, np.array(q, float), l, frame.T @ v / l)
                x.strand = f
                B.bonds.append(x)
                B.newly_stuck += sorted(B.stuck() - previous)
                tied.add(pair)

    def draw(self):
        from game import strand_mesh

        s = self.s
        while len(self.pool) < len(self.strands):
            p = strand_mesh(POINTS)
            p.reparentTo(s.render)
            p.setShader(s.sh['strand'])
            s._everywhere(p)
            p.setTwoSided(True)
            a = PTA_LVecBase4f([LVector4f(0)] * POINTS)
            p.setShaderInputs(points=a, cold=0.0, field=(0.0, 0.0), opacity=1.0, special=LVector4f(0))
            self.pool.append((p, a))
        for i, (p, a) in enumerate(self.pool):
            if i >= len(self.strands):
                p.hide()
                continue
            p.show()
            f = self.strands[i]
            f.follow(self.bodies)
            for j, q in enumerate(f.P):
                t = abs(2 * j / (POINTS - 1) - 1)
                a[j] = LVector4f(float(q[0]), float(q[1]), float(q[2]), 0.015 + 0.022 * t**3)

    def look(self, b):
        """for the shader: type, brightness, how matt"""
        t, x = self.s.time, 0.0
        if b.type == 'late':
            x = 0.12 + 0.08 * math.sin(t * 4 + b.seed)
            if b.kind != FLYING and b.fuse < 1.6:
                x = 0.35 + 0.65 * abs(math.sin((1.6 - b.fuse) * (5 + 4 * (1.6 - b.fuse))))
        elif b.type == 'decoy':
            x = 0.55 + 0.45 * math.sin(t * 2.2 + b.seed)
        elif b.type == 'mother':
            x = 1.0
        return LVector4f({'late': 1, 'mother': 2, 'decoy': 3}.get(b.type, 0), x, b.hard, 0)

    # ---- what helps her
    def can_rip(self):
        s = self.s
        return (
            s.settings['momentum']
            and s.mode == 'running'
            and not s.hunting
            and s.struggle <= 0
            and self.wait <= 0
            and s.lying <= 0
            and s.stumble <= 0
            and s.z <= 0
            and not s.stuck_to_room
            and float(np.hypot(*s.v)) > 2.6
            and bool(s.balls.on_body())
        )

    def rip(self):
        """In full run she throws herself free: up to three balls come off, the soft ones first. Then she stumbles."""
        s = self.s
        if not self.can_rip():
            return
        power = 1.2 + 0.45 * float(np.hypot(*s.v))  # the faster, the more
        n = 0
        for b in sorted(s.balls.on_body(), key=lambda b: s.balls.tough(b)):
            power -= s.balls.tough(b)
            if power < 0 or n == 3:
                break
            s.balls.drop(b)
            b.v[:2] += s.v * 0.8
            n += 1
        s.report.shed(n)
        self.wait = 5.0
        s.stumble = 0.001
        s.v *= 0.55
        s.balls.shield = max(s.balls.shield, 0.5)
        s.info_time = 1.4
        s.t_info.setText(f'Torn off in full run: {n}' if n else 'They are too hard already')
        s.play_sound('release', 0.9)
        s.voice('groan', 0.6)

    def dodged(self):
        if self.s.settings['discharge'] and not self.used:
            ready = self.charge >= 1
            self.charge = min(1.0, self.charge + 0.085)
            if self.charge >= 1 and not ready:
                self.s.play_sound('gate', 0.35, 1.3)

    def discharge(self):
        """Emergency discharge, once per round: blasts everything soft off her. What is hard or merged stays"""
        s = self.s
        if s.mode != 'running' or s.hunting or not s.settings['discharge'] or self.used or self.charge < 1 or s.struggle > 0:
            return
        self.used, self.charge = True, 0.0
        L = [b for b in s.balls.on_body() if b.hard < 0.5 and b.parts == 1]
        for b in L:
            s.balls.drop(b)
            u = b.pos - [s.x, s.y, 1.0]
            b.v = u / max(0.1, float(norm(u))) * 4.5 + [0, 0, 1.5]
        s.balls.release_giants()
        s.report.shed(len(L))
        s.balls.shield = max(s.balls.shield, 1.3)
        s.hits = 1.0
        s.info_time = 1.6
        s.t_info.setText(f'DISCHARGE!  {len(L)} balls blasted off')
        s.play_sound('wall', 1.0, 1.7)
        s.play_sound('release', 1.0, 0.8)

    def hint(self):
        """the line at the bottom right"""
        s, pad = self.s, self.s.pad.enabled
        L = []
        if self.can_rip():
            L.append(('D-pad left' if pad else 'E') + ':  Tear off in full run')
        if s.settings['discharge'] and not self.used and not s.hunting:
            L.append(('D-pad right' if pad else 'X') + ':  DISCHARGE' if self.charge >= 1 else f'Discharge  {self.charge * 100:.0f} %')
        return '\n'.join(L)
