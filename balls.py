"""Soft, sticky balls. Every ball is a balloon: the shader grows its skin outwards from the centre
until it touches the body, a neighbouring ball, a wall or the floor. That way nothing can pass through anything else."""

import math, random
import numpy as np

HALF_WIDTH, HEIGHT = 3.60, 3.55  # usable half width / height of the corridor
MAX_PLANES = 14
MOUTH = np.array([0.0, 0.113, -0.032])  # centre of the mouth from the head joint
FLYING, ON_WALL, ON_BODY, FREE = range(4)  # FREE: torn off, falls to the floor
GRAVITY = 9.81  # the same gravity as for the body
START_RADIUS = 0.062  # radius when fired
GROWTH = 0.024  # growth on the body in m per second (from small to full about 9 s)
GIANT_RADIUS, GIANT_CORE = 0.32, 0.80  # from this radius on a loose ball is an obstacle; share of the solid core
FULL_LOAD = 9  # this many fully grown balls pin the character completely

_i = np.arange(48) + 0.5
_phase = np.arccos(1 - 2 * _i / 48)
DIRECTIONS = np.stack(
    [
        np.cos(math.pi * (1 + 5**0.5) * _i) * np.sin(_phase),
        np.sin(math.pi * (1 + 5**0.5) * _i) * np.sin(_phase),
        np.cos(_phase),
    ],
    1,
)


def norm(v):
    """Length of a single vector (much faster than numpy's norm for three numbers)"""
    return math.sqrt(v @ v)


def launch(start, target, speed, g):
    """Initial velocity and flight time of a throw. Far throws fly faster: a slow one would need such a high arc that it hits the ceiling"""
    T = max(0.05, float(norm(target - start)) / speed)
    T = min(T, math.sqrt(5.0 / max(g, 0.1)))
    v = (target - start) / T
    v[2] += g / 2 * T
    return v, T


class Ball:
    def __init__(self, pos, speed=None, target=0.28, r=START_RADIUS):
        self.pos = np.array(pos, float)  # world position
        self.v = np.zeros(3) if speed is None else np.array(speed, float)
        self.kind = FLYING if speed is not None else ON_WALL
        self.owner = ''  # tag mode: who threw it; it cannot stick to that person right away
        self.r = r
        self.flat = 0  # 1 = has only just splatted on
        self.push = 1.0  # growth factor
        self.target = target
        self.age = 0.0
        self.wobble = 0.0
        self.pulls = 0.0  # magnetic balls: 1 = being attracted right now, fades slowly
        self.pressure = 1.0  # volume compensation when it is squeezed
        self.anchor = None  # sticking point (world)
        self.bones = -1
        self.seed = random.random() * 100
        self.dying = 0.0
        self.opacity = 1.0  # opacity when it blocks the camera's view of her
        self.melted = False  # has already left a slime spot
        self.leap = 0  # it bounces this many times before it sticks
        self.pressing = False  # is pressing on the character, who cannot give way
        self.bud_timer = 0.0  # time until another small ball from a giant ball sticks to the body
        self.mouth = False  # sticks over the mouth
        self.start = False  # shaken off the body: bursts in a moment
        self.planes = []
        self.near = False
        self.ice = False  # ice ball: makes the floor slippery
        self.calm = 0.0  # this long it attracts no other ball after being torn off
        self.type = ''  # special ball: late, mother, decoy, twins (see ball_types.py)
        self.fuse, self.full = 0.0, target  # late fuse: seconds until it swells, and to which size
        self.hard = 0.0  # 0 = soft, comes off easily; 1 = hardened
        self.parts = 1  # this many balls have merged into it
        self.into, self.flow, self.touching = None, (0.0, 0.0, 0.0), {}  # merging: flows into this ball right now
        self.column = None  # sticks to this pillar
        self.shot = self.counted = self.landed = False  # for the round report: fired at her, has hit her, has missed
        self.wall_fixed = False  # sticks to the wall as well: stays where it is, even in front of the face


class Balls:
    def __init__(self, body):
        self.k = body
        self.all_items = []
        self.round_no = 0
        self.growth = GROWTH
        self.growth_wall = 0.011
        self.w = HALF_WIDTH  # half room width
        self.ly = None  # half room length if there are end walls
        self.h = HEIGHT  # up to here balls can fly; higher on maps with a high ceiling
        self.g, self.factor, self.size_factor = GRAVITY, 1.0, 1.0  # sandbox: gravity, growth, ball size
        self.bounced = []  # what has just bounced (for the sound)
        self.endless = False  # loose balls grow as long as they exist
        self.growth_endless, self.giant_max = 0.05, 1.3
        self.magnet = False  # balls attract each other (see ChamberBalls._magnet)
        self.pull = np.zeros(2)  # resulting pull on the character (m/s)
        self.direct = True  # you stick to giant balls yourself, otherwise with a small ball in between
        self.stay = False  # chamber: balls never dissolve on their own
        self.shield = 0.0  # right after breaking free nothing sticks for a moment
        self.half, self.pending = False, 0.0  # first half of a frame: only flying balls need the finer step
        self.hardening = False  # rule: balls on the body harden
        self.columns = []  # pillars of the Pillar Hall: x, y, radius
        self.other = None  # tag mode: the opponent, whom the player's balls can hit

    @staticmethod
    def weight(b):
        """0 = just hit, 1 = fully grown; a merged ball weighs as much as its parts did"""
        return min(float(b.parts), (b.r / 0.28) ** 2 * b.parts ** (1 / 3))

    def tough(self, b):
        """How hard is it to tear this ball off? 1 = normal"""
        return (0.75 + 1.1 * b.hard if self.hardening else 1.0) * (1 + 0.30 * (b.parts - 1))

    def raw_load(self):
        """load without a lid: can go above 1"""
        return sum(self.weight(b) for b in self.on_body()) / FULL_LOAD

    def burden(self):
        return min(1.0, self.raw_load())

    def grow(self, b, dt, speed):
        # evenly like a balloon, slower towards the end
        b.r = min(max(b.target, b.r), b.r + speed * b.push * min(1.0, 0.35 + (b.target - b.r) * 9) * dt)

    sticks = True  # balls may hold her to the room (switchable in the corridor)

    def giants(self):
        return [b for b in self.all_items if b.kind in (ON_WALL, FREE) and b.r > GIANT_RADIUS and not b.dying]

    def bounce(self, b, player_pos):
        """Mirror chamber: the ball bounces off walls, floor and ceiling and hardly loses speed"""
        m = b.r * 0.8
        lo = np.array([-self.w + m, -self.ly + m if self.ly else -1e9, m])
        hi = np.array([self.w - m, self.ly - m if self.ly else 1e9, HEIGHT - m])
        outside = (b.pos < lo) & (b.v < 0) | (b.pos > hi) & (b.v > 0)
        if not outside.any():
            return
        b.pos = np.clip(b.pos, lo, hi)
        b.v[outside] *= -0.88
        b.leap -= 1
        b.wobble = 1.0
        self.bounced.append(b)
        speed = float(norm(b.v))
        wanted = max(6.5, min(10.0, speed))  # slow balls get new momentum
        if outside[2] and b.pos[2] < 1.0:
            b.v[2] = max(b.v[2], 3.2)
        if random.random() < 0.45:  # every second one roughly aims at the character after the bounce
            z = player_pos + [random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5), random.uniform(0.3, 1.4)] - b.pos
            l = float(norm(z))
            T = l / wanted
            v = z / T
            v[2] += self.g / 2 * T
            if not ((outside & (v * b.v < 0)).any()):
                b.v = v
                return
        b.v *= wanted / max(speed, 0.1)

    def on_body(self):
        return [b for b in self.all_items if b.kind == ON_BODY and not b.dying]

    def stick(self, b, player_pos):
        """From now on the ball sticks to the nearest point on the body."""
        p = b.pos - player_pos
        d, i, n = self.k.distance_to(p, True)
        b.bones = int(self.k.kb[i[0]])
        b.kind = ON_BODY
        b.column = None
        small, b.target = b.target, max(b.target, b.full) if b.type == 'late' else b.target
        b.pressure = 1.0
        b.mouth = False
        b.target = min(b.target, 0.29 * self.size_factor)
        b.r = min(b.r, 0.24 * self.size_factor)
        name = self.k.names[b.bones]
        if b.wall_fixed:
            b.target = min(b.target, 0.24)
        elif name in ('head', 'neck'):
            # on the head only at the sides or back, the eyes stay free. A hit from the front sticks as a small ball over the mouth
            b.target = min(b.target, 0.15)
            m = self.k.to_world(self.k.index['head'], self.k.heads[self.k.index['head']] + [0, -0.01, 0.05])
            q = self.k.M[self.k.index['head'], :, :3].T @ (p - m)
            if q[1] > 0.05 and abs(q[0]) < 0.75 * q[1] and not any(x is not b and x.mouth for x in self.on_body()):
                b.mouth = True
                b.target = min(b.target, 0.078)
                b.r = min(b.r, 0.06)
                p = self.k.to_world(
                    self.k.index['head'], self.k.heads[self.k.index['head']] + MOUTH + [0, 0.10, -0.012]
                )
            else:
                q = np.array([math.copysign(max(abs(q[0]), 0.1), q[0]), min(q[1], -0.03) - 0.03, max(q[2], -0.02)])
                p = m + self.k.M[self.k.index['head'], :, :3] @ q / norm(q) * 0.30
            d, i, n = self.k.distance_to(p, True)
            b.bones = int(self.k.kb[i[0]])
        elif name[:4] in ('clav', 'uarm') or name in ('spine01', 'spine02'):
            b.target = min(b.target, 0.21 * self.size_factor)
        if b.type == 'late':
            b.full, b.target = b.target, min(b.target, small)
        # the centre sits at a good half radius: clearly pressed on, but always outside
        stuck = p - n[0] * d[0]
        b.l_anchor = self.k.to_local(b.bones, stuck)
        b.l_norm = self.k.M[b.bones, :, :3].T @ n[0]
        b.distance = min(0.05, max(0.0, d[0] - b.r))  # if it sticks to another ball it stays further out
        b.rel = p
        b.wobble, b.age = 1.0, 0.0

    def drop(self, b):
        """The ball comes off the body: it falls, bounces a little and then deflates"""
        a = b.pos - b.anchor if b.anchor is not None else np.zeros(3)
        l = max(float(norm(a)), 1e-3)
        b.kind = FREE
        b.v = a / l * 1.3 + [random.uniform(-0.4, 0.4), random.uniform(-0.4, 0.4), 0.7]
        b.age = 0.0
        b.wobble = 1.0
        b.anchor = None
        b.start = True  # shaken off: always bursts, even if the other balls stay

    def _fall_pose(self, b, dt):
        b.v[2] -= self.g * dt
        b.v *= math.exp(-dt * 0.5)
        b.pos = b.pos + b.v * dt
        m = b.r * 0.92
        if b.pos[2] < m:
            b.pos[2] = m
            if b.v[2] < -0.5:
                b.wobble = min(1.0, -b.v[2] * 0.3)
                b.v[2] *= -0.42
            else:
                b.v[2] = 0.0
            b.v[:2] *= 0.8 if b.v[2] else math.exp(-dt * 1.2)
        for i, w in ((0, self.w),) + (((1, self.ly),) if self.ly else ()):
            if abs(b.pos[i]) > w - m:
                b.pos[i] = math.copysign(w - m, b.pos[i])
                b.v[i] *= -0.4
        for c in self.columns:
            u = b.pos[:2] - c[:2]
            l = max(1e-6, math.hypot(*u))
            if l < c[2] + m:
                u = u / l
                b.pos[:2] = c[:2] + u * (c[2] + m)
                b.v[:2] -= u * min(0.0, float(b.v[:2] @ u)) * 1.4
        if b.age > (1.3 if b.start else 2.2) and not b.dying:
            if b.start or not self.stay:
                b.dying = 0.01
            elif b.pos[2] <= m + 1e-6 and np.hypot(*b.v[:2]) < 0.25:  # stays where it is and sticks again
                b.kind, b.v[:], b.age, b.flat = ON_WALL, 0, 9.0, 0
                b.anchor = np.array([b.pos[0], b.pos[1], 0.0])

    def _sweep(self, b, before, player_pos):
        """fast balls cover half a metre per step: stop them at the first point where they touch a body instead of letting them pass through"""
        way = b.pos - before
        l = float(norm(way))
        if l < 0.12:
            return
        bodies = [(self.k, player_pos)] if b.owner != 'player' else []
        if self.other is not None and b.owner == 'player':
            bodies.append((self.other.k, self.other.pos))
        for k, place in bodies:
            q = np.asarray(place[:2], float) - before[:2]
            t = min(1.0, max(0.0, float(q @ way[:2]) / l**2))
            if np.hypot(*(way[:2] * t - q)) > 1.6:
                continue
            P = before + way * np.linspace(0, 1, 2 + int(l / 0.05))[:, None]
            hit = np.nonzero(k.distance_to(P - place, True)[0] < b.r)[0]
            if len(hit):
                b.pos = P[hit[0]]
                return

    def _hits_column(self, b, before):
        """A flying ball touches a pillar: it stays there"""
        m = b.r * 0.62
        u = b.pos[:2] - before[:2]
        for c in self.columns:
            R = c[2] + m
            q = before[:2] - c[:2]
            a, h, d = float(u @ u), float(q @ u), float(q @ q) - R * R
            if d > 0:
                D = h * h - a * d
                if a < 1e-12 or D < 0 or not 0 <= (t := (-h - math.sqrt(D)) / a) <= 1:
                    continue
                b.pos = before + (b.pos - before) * t
            n = b.pos[:2] - c[:2]
            n = n / max(1e-6, math.hypot(*n))
            b.pos[:2] = c[:2] + n * R
            b.pos[2] = min(max(b.pos[2], m), HEIGHT - m)
            b.kind, b.v[:], b.wobble, b.age, b.flat, b.column = ON_WALL, 0, 0.6, 0.0, 1, c
            b.anchor = np.array([*(c[:2] + n * c[2]), b.pos[2]])
            return True
        return False

    def nudge(self, b, direct, f, player_pos):
        """The ball hits the body (direct) or the ball f that already sticks to it; True = it now sticks to the body"""
        self.stick(b, player_pos)
        return True

    def update(self, dt, player_pos, rotation_between=0.0):
        """Moves everything; returns (newly stuck to the body, newly stuck to a wall)."""
        new, splat = [], []
        if rotation_between:  # sticking balls turn along with the character
            c, s = math.cos(rotation_between), math.sin(rotation_between)
            for b in self.all_items:
                if b.kind == ON_BODY:
                    b.rel = np.array([c * b.rel[0] - s * b.rel[1], s * b.rel[0] + c * b.rel[1], b.rel[2]])
        k = self.k
        alive = [b for b in self.all_items if b.kind in (FLYING, ON_WALL) and not b.dying]
        for b in self.all_items:
            if b.kind == FREE:
                if self.endless and not b.start and not b.dying:
                    b.r += self.growth_endless * self.factor * dt
                self._fall_pose(b, dt)
        for b in self.all_items:
            b.age += dt
            b.wobble *= math.exp(-dt * 3.2)
            if b.dying:
                b.dying += dt * 2.5
        self.all_items = [b for b in self.all_items if b.dying < 1 and abs(b.pos[1] - player_pos[1]) < 60]
        for b in alive:
            if b.kind == FLYING:
                b.v[2] -= self.g * dt
                before = b.pos.copy()
                b.pos += b.v * dt
                self._sweep(b, before, player_pos)
                if b.leap > 0:
                    self.bounce(b, player_pos)
                x, z, m = b.pos[0], b.pos[2], b.r * 0.62
                if self.columns and self._hits_column(b, before):
                    splat.append(b)
                    continue
                if self.ly and abs(b.pos[1]) > self.ly - m and b.pos[1] * b.v[1] > 0:
                    b.pos[1] = math.copysign(self.ly - m, b.pos[1])
                    b.pos[2] = np.clip(z, m, self.h - m)
                    b.kind, b.v[:], b.wobble, b.age, b.flat = ON_WALL, 0, 0.6, 0.0, 1
                    b.anchor = np.array([b.pos[0], math.copysign(self.ly, b.pos[1]), b.pos[2]])
                    splat.append(b)
                elif abs(x) > self.w - m and x * b.v[0] > 0 or z < m or z > self.h - m:
                    b.pos[0], b.pos[2] = np.clip(x, -self.w + m, self.w - m), np.clip(z, m, self.h - m)
                    b.kind, b.v[:], b.wobble, b.age, b.flat = ON_WALL, 0, 0.6, 0.0, 1
                    b.anchor = b.pos.copy()
                    if self.w - abs(b.pos[0]) < b.pos[2]:
                        b.anchor[0] = math.copysign(self.w, b.pos[0])
                    else:
                        b.anchor[2] = 0
                    splat.append(b)
            else:
                if self.endless:
                    if abs(b.pos[1] - player_pos[1]) < 30 and not b.pressing:
                        b.r = min(self.giant_max, b.r + self.growth_endless * self.factor * dt)
                elif abs(b.pos[1] - player_pos[1]) < 22:
                    self.grow(b, dt, self.growth_wall * self.factor)
                # splats flat and then bulges into a dome
                m = b.r * (0.60 - 0.42 * math.exp(-b.age * 1.1) * b.flat)
                b.pressure = 1 + 0.35 * math.exp(-b.age * 1.1) * b.flat
                if b.column is not None:
                    n = b.anchor[:2] - b.column[:2]
                    b.pos[:2] = b.column[:2] + n / max(1e-6, math.hypot(*n)) * (b.column[2] + m)
                elif b.flat:
                    if b.anchor[2] == 0:
                        b.pos[2] = m
                    elif abs(b.anchor[0]) == self.w:
                        b.pos[0] = math.copysign(self.w - m, b.anchor[0])
                    elif self.ly and abs(b.anchor[1]) == self.ly:
                        b.pos[1] = math.copysign(self.ly - m, b.anchor[1])
                b.pos[0], b.pos[2] = np.clip(b.pos[0], -self.w + m, self.w - m), np.clip(b.pos[2], m, HEIGHT - m)
        self.shield = max(0.0, self.shield - dt)
        # hits: body or balls that already stick
        stuck = self.on_body()
        giants = self.giants() if self.endless else []
        for b in alive:  # shots disappear in giant balls instead of getting stuck inside
            if b.kind == FLYING and b.age > 0.25 and giants:
                for g in giants:
                    if norm(b.pos - g.pos) < g.r * 0.85:
                        b.dying = 0.01
                        g.wobble = max(g.wobble, 0.5)
                        break
        self._giants(giants, stuck, dt, player_pos, new)
        near = [b for b in alive if not b.dying and b.owner != 'player' and b.type != 'decoy' and b not in giants and abs(b.pos[1] - player_pos[1]) < 1.4]
        if near and self.shield <= 0:
            P = np.array([b.pos for b in near]) - player_pos
            d, _, _ = k.distance_to(P, True)
            for b, p, a in zip(near, P, d):
                r = b.r * (0.85 if b.kind == ON_WALL else 1.1)
                f = None if a < r else next((f for f in stuck if norm(p - f.rel) < (r + f.r) * 0.80), None)
                if (a < r or f is not None) and self.nudge(b, a < r, f, player_pos):
                    new.append(b)
        self.pending += dt
        if not self.half:
            self._body_balls(self.pending, player_pos)
            self._neighbours(player_pos)
            self.pending = 0.0
        return new, splat

    def _giants(self, giants, stuck, dt, player_pos, new):
        """giant balls do not move onto the body: whoever touches them sticks to them with exactly that body part (direct) or through a small ball in between"""
        for b in giants:
            b.bud_timer = max(0.0, b.bud_timer - dt)
            b.pressing = False
            if abs(b.pos[1] - player_pos[1]) > b.r + 1.4:
                continue
            d = float(self.k.distance_to(b.pos - player_pos)[0][0])
            b.pressing = d < b.r * GIANT_CORE - 0.05
            if (
                d > b.r * GIANT_CORE + 0.035
                or b.bud_timer > 0
                or self.shield > 0
                or b.dying
                or b.kind == FREE
                and (b.start or b.pos[2] > b.r * 1.05)
            ):
                continue
            if not (
                self.direct and self.sticks
            ):  # game rule: a small ball stays on the body and hangs on the big one (without sticking in the corridor: on the body only)
                n = self.k.distance_to(b.pos - player_pos)[2][0]
                p = b.pos - n * (d - 0.05)
                b.bud_timer = 1.6
                if any(norm(q.pos - p) < q.r + 0.10 for q in stuck):
                    continue
                x = Ball(p, target=0.24, r=0.085)
                self.all_items.append(x)
                self.stick(x, player_pos)
                self.connect(x, b, p, player_pos)
                b.wobble = max(b.wobble, 0.4)
                new.append(x)
                continue
            if self.stick_to(b, player_pos):
                b.bud_timer = 0.45
                b.wobble = max(b.wobble, 0.5)
                new.append(b)

    def stick_to(self, b, player_pos):
        return False

    def _body_balls(self, dt, player_pos):
        stuck = self.on_body()
        if not stuck:
            return
        k = self.k
        for b in stuck:
            self.grow(b, dt, self.growth * self.factor)
        n = len(stuck)
        R = np.array([b.r for b in stuck])
        A = np.array([k.to_world(b.bones, b.l_anchor) for b in stuck])
        N = np.array([k.M[b.bones, :, :3] @ b.l_norm for b in stuck])
        target = A + N * (R * 0.62 + np.array([b.distance for b in stuck]))[:, None]
        old = np.array([b.rel for b in stuck])
        P = old + (target - old) * (1 - math.exp(-dt * 26))
        h = k.index['head']
        face = k.to_world(h, k.heads[h] + [0, 0.02, 0.05])
        facing = k.M[h, :, :3] @ np.array([0, 0.97, 0.24]) if k.eyes is None else k.eyes
        away = np.array([not b.wall_fixed for b in stuck])
        for _ in range(5):
            # balls push each other aside (they may flatten)
            if n > 1:
                D = P[:, None] - P[None]
                L = np.linalg.norm(D, axis=2) + np.eye(n) * 9
                U = np.clip((R[:, None] + R[None]) * 0.66 - L, 0, None)
                P += (D / np.maximum(L, 1e-5)[..., None] * U[..., None]).sum(1) * 0.35
            # never into the body
            d, _, q = k.distance_to(P, True)
            # keep the view clear: balls in front of the face move aside
            v = P - face
            front = v @ facing
            sideways = v - front[:, None] * facing
            l = np.linalg.norm(sideways, axis=1) + 1e-6
            P += sideways / l[:, None] * (np.clip(R * 0.95 + 0.05 - l, 0, None) * (front > 0.02) * away * 0.5)[:, None]
            P += q * np.clip(R * 0.50 - d, 0, None)[:, None]
            P[:, 2] = np.maximum(P[:, 2], R * 0.45)
            x = P[:, 0] + player_pos[0]
            P[:, 0] += np.clip(x, -self.w + R * 0.45, self.w - R * 0.45) - x
            if self.ly:
                y = P[:, 1] + player_pos[1]
                P[:, 1] += np.clip(y, -self.ly + R * 0.45, self.ly - R * 0.45) - y
            for c in self.columns:
                q = P[:, :2] + player_pos[:2] - c[:2]
                l = np.maximum(np.hypot(q[:, 0], q[:, 1]), 1e-6)
                P[:, :2] += q / l[:, None] * np.maximum(c[2] + R * 0.45 - l, 0)[:, None]
        for b, p, a in zip(stuck, P, A):
            b.rel, b.pos, b.anchor = p, p + player_pos, a + player_pos
        # preserve the volume: measure one ball exactly per frame, in turn
        self.round_no += 1
        b = stuck[self.round_no % n]
        b.pressure += (self._squeeze(b, player_pos) - b.pressure) * 0.5

    def _squeeze(self, b, player_pos):
        t = np.zeros(len(DIRECTIONS))
        c = b.pos - player_pos
        for _ in range(6):
            d, _, _ = self.k.distance_to(c + DIRECTIONS * t[:, None], True)
            t = np.minimum(t + np.maximum(d, 0), b.r)
        for n, w in b.planes:
            s = DIRECTIONS @ n
            t = np.where(s > 0.02, np.minimum(t, max(w - n @ b.pos, 0) / np.maximum(s, 0.02)), t)
        return min(1.28, max(np.mean((t / b.r) ** 3), 0.35) ** (-1 / 3))

    def _neighbours(self, player_pos):
        """Separating planes between neighbours and room limits (point p is allowed if n*p <= w)."""
        all_items = self.all_items
        if not all_items:
            return
        P = np.array([b.pos for b in all_items])
        R = np.array([b.r * b.pressure * (1 - b.dying) for b in all_items])
        D = P[None] - P[:, None]
        L = np.sqrt(np.einsum('ijk,ijk->ij', D, D))
        touching = (L < (R[:, None] + R) * 1.12) & (L > 1e-4)
        far = np.maximum(L, 1e-4)
        N = D / far[..., None]
        a = np.clip((L * L + (R * R)[:, None] - R * R) / (2 * far), L * 0.15, L * 0.85)
        W = np.einsum('ijk,ik->ij', N, P) + a - 0.003
        for i, b in enumerate(all_items):
            e = []
            r = R[i] * 1.12
            if P[i, 2] < r:
                e.append((np.array([0, 0, -1.0]), -0.004))
            if P[i, 2] > HEIGHT - r:
                e.append((np.array([0, 0, 1.0]), HEIGHT))
            if P[i, 0] < -self.w + r:
                e.append((np.array([-1.0, 0, 0]), self.w))
            if P[i, 0] > self.w - r:
                e.append((np.array([1.0, 0, 0]), self.w))
            if self.ly and abs(P[i, 1]) > self.ly - r:
                e.append((np.array([0, math.copysign(1.0, P[i, 1]), 0]), self.ly))
            for c in self.columns:
                x, y = c[0] - P[i, 0], c[1] - P[i, 1]
                l = math.hypot(x, y)
                if 1e-6 < l < c[2] + r:
                    n = np.array([x / l, y / l, 0.0])
                    e.append((n, float(n[0] * c[0] + n[1] * c[1]) - c[2]))
            j = np.nonzero(touching[i])[0]
            for q in j[np.argsort(L[i, j])][: MAX_PLANES - len(e)]:
                e.append((N[i, q], W[i, q]))
            b.planes = e
            b.near = abs(P[i, 1] - player_pos[1]) < 1.5 + max(0.3, b.r)
