"""The chamber mode: balls stick to everything they touch. When a ball grows until it reaches the floor, a wall or a
second body part, a bond is created: both sides stay connected, the growing ball only pushes them apart."""

import math
import numpy as np
from balls import Balls, norm, GIANT_CORE, FLYING, FREE, ON_WALL, ON_BODY, HALF_WIDTH, HEIGHT

HALF_LENGTH = 4.5  # half length of the chamber (width and height as in the corridor)
DETACH = 0.10  # from this radius on a ball connects two body parts
STICKS_TO_ROOM_FROM = 0.075  # it sticks to floor and walls even earlier
HEAD, TORSO, ARM_L, ARM_R, LEG_L, LEG_R, WORLD = range(7)
LIMB_NAMES = {HEAD: 'Head', ARM_L: 'Left arm', ARM_R: 'Right arm', LEG_L: 'Left leg', LEG_R: 'Right leg', TORSO: 'Body'}
ROOM_FULL = 70  # with this many balls the cannons pause (only if the balls stay)
MAX_LOOSE = 12  # this many loose balls stay on floor and walls, the oldest disappear


def limb_of(name):
    if name in ('head', 'neck'):
        return HEAD
    if '.' not in name or name[:4] == 'clav':
        return TORSO
    leg = name[:-2] in ('thigh', 'shin', 'foot', 'toe')
    return (LEG_L if leg else ARM_L) + (name[-1] == 'R')


class Bond:
    """Connection from point pa on bone a to pb on bone b (b = -1: fixed point in the room)"""

    def __init__(self, ball, ga, a, pa, gb, b, pb, length, direc, other=None):
        self.ball, self.ga, self.a, self.pa, self.gb, self.b, self.pb = ball, ga, a, pa, gb, b, pb
        self.stretched = 0.0
        self.l0, self.r0, self.direc, self.other = length, self.radius(ball, other), direc, other

    @staticmethod
    def radius(b, c):
        return b.r + (c.r if c is not None and c.kind == ON_BODY else 0.0)

    @property
    def length(self):
        # a ball between body and floor is flattened by the weight: it lifts nobody into the air
        g = max(0.0, self.radius(self.ball, self.other) - self.r0)
        return self.l0 + (
            0.8 * g if self.gb != WORLD else min(0.10, 0.45 * g) if self.ga >= ARM_L else min(0.04, 0.2 * g)
        )

    def alive(self):
        return (
            self.ball.kind == ON_BODY
            and not self.ball.dying
            and (self.other is None or self.other.kind != FREE and not self.other.dying)
        )


class StickState(Bond):
    """A body part sticks directly to a giant ball. When it is torn off, the ball stays where it is"""

    length = property(lambda self: self.l0)

    def alive(self):
        return self.ball.kind in (ON_WALL, FREE) and not self.ball.dying


class ChamberBalls(Balls):
    reach, pull_strength = (
        2.8,
        60.0,
    )  # magnetic balls: from this distance (m) and this strong; in the chamber they fly further and are rarer

    def __init__(self, body):
        super().__init__(body)
        self.ly = HALF_LENGTH
        self.growth = 0.0125
        self.growth_wall = 0.006
        self.growth_endless, self.giant_max = 0.02, 1.7
        self.bonds = []
        self.newly_stuck = []  # newly_stuck: groups that have just got stuck
        self.limb_groups = [limb_of(n) for n in body.names]

    # ---- Who is attached to what
    def stuck(self):
        return {g for f in self.bonds for g in (f.ga, f.gb) if g != WORLD} - ({TORSO, HEAD} - self.stuck_to_room())

    def legs_free(self):
        """The bonds only tie arms, torso and head to each other, or an arm to a thigh: nothing keeps her from walking normally"""
        for f in self.bonds:
            legs = {f.ga, f.gb} & {LEG_L, LEG_R}
            if f.gb == WORLD or isinstance(f, StickState) or len(legs) == 2:
                return False
            if legs and not (
                {f.ga, f.gb} & {ARM_L, ARM_R} and self.k.names[f.a if f.ga in legs else f.b].startswith('thigh')
            ):
                return False
        return True

    def stuck_to_room(self):
        return {f.ga for f in self.bonds if f.gb == WORLD}

    def hold(self, g):
        """How firmly is group g stuck? Every connection counts, the first ones most: 0 = free, 1 = completely stuck"""
        n = sum({id(f.ball): 1 + isinstance(f, StickState) + (f.ball.parts > 1) for f in self.bonds if g in (f.ga, f.gb)}.values())
        return (0.0, 0.45, 0.75, 0.90, 1.0)[min(4, n)]

    def raw_load(self):
        """every ball torn off makes her lighter at once - even if more balls still stick to the same limb"""
        n = self.stuck()
        g = sum(self.weight(b) for b in self.on_body())
        return sum((0.08 if q in (TORSO, HEAD) else 0.15) * self.hold(q) for q in n) + 0.50 * (1 - np.exp(-g / 5))

    def _bind(self, b, gb, bones, pb, other=None, player_pos=None):
        k = self.k
        ga = self.limb_groups[b.bones]
        if any(f.ball is b and f.gb == gb and not hasattr(f, 'strand') and (f.other is other or gb != WORLD) for f in self.bonds):
            return
        A = k.to_world(b.bones, b.l_anchor)
        B = pb - player_pos if bones < 0 else k.to_world(bones, pb)
        v = A - B
        l = max(norm(v), 1e-4)
        frame = np.eye(3) if bones < 0 else k.M[bones if gb in (TORSO, HEAD) else k.index['spine03'], :, :3]
        previous = self.stuck()
        self.bonds.append(
            Bond(b, ga, b.bones, b.l_anchor.copy(), gb, bones, np.array(pb, float), l, frame.T @ v / l, other)
        )
        self.newly_stuck += sorted(self.stuck() - previous)
        b.wobble = max(b.wobble, 0.6)

    def nudge(self, b, direct, f, player_pos):
        if b.kind == ON_WALL:
            if (
                not direct
            ):  # a ball on the body touches one on the wall: both stick together, the wall ball stays where it is
                if f.r > DETACH * 0.8:
                    self._bind(f, WORLD, -1, b.pos.copy(), b, player_pos)
                return False
            w = (b.pos if b.anchor is None else b.anchor).copy()
            b.wall_fixed = True
            self.stick(b, player_pos)
            self._bind(b, WORLD, -1, w, None, player_pos)
            return True
        return super().nudge(b, direct, f, player_pos)

    def connect(self, x, b, p, player_pos):
        self._bind(x, WORLD, -1, p, b, player_pos)

    @staticmethod
    def _allowed(ga, na, gb, nb, r):
        """neighbours that belong together anyway do not count as a connection"""
        if ga == gb or {ga, gb} == {HEAD, TORSO}:
            return False
        if TORSO in (ga, gb) and 'thigh' in (na[:5], nb[:5]):
            return False
        if TORSO in (ga, gb) and 'uarm' in (na[:4], nb[:4]):
            return r > 0.16
        if na[:5] == nb[:5] == 'thigh':
            return r > 0.13
        return True

    def stretch(self, dt, player_pos):
        """connections stretched too far slip off; if the ball touches something afterwards it sticks there again"""
        k = self.k
        for f in self.bonds:
            B = f.pb - player_pos if f.b < 0 else k.to_world(f.b, f.pb)
            d = abs(norm(k.to_world(f.a, f.pa) - B) - f.length)
            f.stretched = (
                f.stretched + dt
                if d > (0.45 if getattr(f, 'sluggish', False) else 0.12)
                else max(0.0, f.stretched - 2 * dt)
            )
        for f in self.bonds:
            if f.stretched >= 0.35:
                f.ball.calm = 1.5
        self.bonds = [f for f in self.bonds if f.stretched < 0.35]

    def _magnet(self, dt, player_pos):
        """balls attract each other: flying ones curve, wall balls pull at her, and what comes close on the body pulls limbs together"""
        self.pull = np.zeros(2)
        if not self.magnet:
            return
        for f in self.bonds:
            wanted = getattr(f, 'wanted', None)
            if wanted is not None and f.l0 > wanted and f.stretched < 0.06:
                f.l0 = max(wanted, f.l0 - 0.35 * min(1.0, 0.30 / f.ball.r) * dt)  # big balls pull slowly
        near = [b for b in self.all_items if not b.dying and abs(b.pos[1] - player_pos[1]) < 6]
        for b in near:
            b.calm = max(0.0, b.calm - dt)
            b.pulls *= math.exp(-dt * 2.0)
        stuck = [b for b in near if b.kind == ON_BODY]
        wall = [b for b in near if b.kind == ON_WALL]
        target = stuck + wall
        if target:
            P, R = np.array([b.pos for b in target]), np.array([b.r for b in target])
            for b in near:  # flying and bouncing balls
                if b.kind not in (FLYING, FREE) or b.age < 0.08:
                    continue
                v = P - b.pos
                l = np.linalg.norm(v, axis=1)
                w = np.where(l < self.reach, np.minimum(26.0, self.pull_strength * R / np.maximum(l, 0.25) ** 1.5), 0.0)
                a = (v / np.maximum(l, 0.05)[:, None] * w[:, None]).sum(0)
                g = float(norm(a))
                b.v = b.v + a * min(1.0, 34.0 / max(g, 1e-6)) * dt
                if g > 3:
                    b.pulls = 1.0
                    target[int(np.argmax(w))].pulls = 1.0
        if stuck and wall:
            P, R = np.array([b.pos for b in wall]), np.array([b.r for b in wall])
            for b in stuck:
                v = P - b.pos
                l = np.linalg.norm(v, axis=1)
                w = np.where(l < 1.7, 9.0 * R * b.r / np.maximum(l, 0.35) ** 2, 0.0)
                self.pull += (v[:, :2] / np.maximum(l, 0.05)[:, None] * w[:, None]).sum(0)
            g = float(np.hypot(*self.pull))
            self.pull *= min(1.0, 0.7 / max(g, 1e-6))
        for f in self.bonds:
            if hasattr(f, 'wanted'):
                f.ball.pulls = max(f.ball.pulls, 0.8)
        if self.shield > 0:
            return
        size_factor = [b for b in stuck if b.r > STICKS_TO_ROOM_FROM and b.age > 0.6 and b.calm <= 0]
        k = self.k
        for i, b in enumerate(size_factor):
            for e in size_factor[i + 1 :] + [e for e in wall if e.r > STICKS_TO_ROOM_FROM and self.sticks]:
                active = e.kind == ON_BODY
                l = float(norm(b.pos - e.pos))
                s = b.r + e.r
                gap = l - 0.85 * s
                if not 0 < gap < min(0.26, 0.9 * s):
                    continue
                if active and len({self.limb_groups[b.bones], self.limb_groups[e.bones]} & {LEG_L, LEG_R}) == 1:
                    continue  # legs only to each other: pulled to the arms or torso she would fold over head first
                if active and not self._allowed(
                    self.limb_groups[b.bones],
                    k.names[b.bones],
                    self.limb_groups[e.bones],
                    k.names[e.bones],
                    min(b.r, e.r),
                ):
                    continue
                n = len(self.bonds)
                if active:
                    self._bind(b, self.limb_groups[e.bones], e.bones, e.l_anchor, e, player_pos)
                else:
                    self._bind(b, WORLD, -1, e.pos.copy(), e, player_pos)
                if len(self.bonds) > n:
                    f = self.bonds[-1]
                    f.wanted = max(0.05, f.l0 - gap)

    def update(self, dt, player_pos, rotation_between=0.0):
        self._magnet(dt, player_pos)
        self.stretch(dt, player_pos)
        self.bonds = [f for f in self.bonds if f.alive()]
        used = {id(q) for f in self.bonds for q in (f.other, f.ball)}
        free = sorted(
            (b for b in self.all_items if b.kind == ON_WALL and not b.dying and id(b) not in used), key=lambda b: -b.age
        )
        if not self.stay:
            for b in free[: max(0, len(free) - MAX_LOOSE)]:
                b.dying = 0.01
        return super().update(dt, player_pos, rotation_between)

    def _body_balls(self, dt, player_pos):
        super()._body_balls(dt, player_pos)
        k, da = self.k, self.on_body()
        if not da:
            return
        # balls with a bond stay attached on both sides
        for f in self.bonds:
            if isinstance(f, StickState) or hasattr(f, 'strand'):
                continue
            b = f.ball
            B = f.pb if f.b < 0 else k.to_world(f.b, f.pb) + player_pos
            v = B - b.pos
            l = norm(v)
            r = b.r * 0.8 + (f.other.r * 0.7 if f.other is not None else 0)
            if l > r:
                b.pos = b.pos + v / l * min(l - r, 0.5 * b.r) * 0.8
                b.rel = b.pos - player_pos
        size_factor = [b for b in da if b.r > STICKS_TO_ROOM_FROM and b.age > 0.4]
        if not size_factor:
            return
        P = np.array([b.rel for b in size_factor])
        u = k.ke - k.ka
        t = np.clip(np.einsum('nki,ki->nk', P[:, None] - k.ka, u) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
        c = k.ka + t[..., None] * u
        v = P[:, None] - c
        l = np.linalg.norm(v, axis=2)
        rad = k.kr[:, 0] * (1 - t) + k.kr[:, 1] * t
        d = l - rad
        R = np.array([b.r for b in size_factor])
        touching = np.linalg.norm(P[:, None] - P[None], axis=2) < (R[:, None] + R[None]) * 0.85
        tied = {(id(f.ball), f.gb) for f in self.bonds if not hasattr(f, 'strand')}  # what is connected already needs no second look
        for i, b in enumerate(size_factor):
            ga, na = self.limb_groups[b.bones], k.names[b.bones]
            # floor and walls
            if (id(b), WORLD) not in tied:
                p = b.pos
                m = b.r * max(1.0, b.pressure) * 1.03 + 0.012  # the visible skin counts, not the base radius
                for start, w in (
                    (p[2], (p[0], p[1], 0.0)),
                    (self.w - abs(p[0]), (np.copysign(self.w, p[0]), p[1], p[2])),
                    ((self.ly or 1e9) - abs(p[1]), (p[0], np.copysign(self.ly or 1e9, p[1]), p[2])),
                    (HEIGHT - p[2], (p[0], p[1], HEIGHT)),
                ):
                    if start < m:
                        self._bind(b, WORLD, -1, np.array(w, float), None, player_pos)
                        break
                else:
                    for column in self.columns:
                        away = p[:2] - column[:2]
                        far = max(math.hypot(*away), 1e-6)
                        if far - column[2] < m:
                            self._bind(b, WORLD, -1, np.array([*(column[:2] + away / far * column[2]), p[2]]), None, player_pos)
                            break
            if b.r <= DETACH:
                continue
            # other body parts
            for q in np.nonzero(d[i] < b.r * 0.95)[0]:
                kn = int(k.kb[q])
                gb = self.limb_groups[kn]
                if (id(b), gb) not in tied and self._allowed(ga, na, gb, k.names[kn], b.r):
                    tied.add((id(b), gb))
                    self._bind(
                        b, gb, kn, k.to_local(kn, c[i, q] + v[i, q] / max(l[i, q], 1e-6) * rad[i, q]), None, player_pos
                    )
            # ball against ball
            for q in np.nonzero(touching[i, i + 1 :])[0]:
                e = size_factor[i + 1 + q]
                if e.r <= DETACH:
                    continue
                gb = self.limb_groups[e.bones]
                if (id(b), gb) not in tied and self._allowed(ga, na, gb, k.names[e.bones], min(b.r, e.r)):
                    tied.add((id(b), gb))
                    self._bind(b, gb, e.bones, e.l_anchor, e, player_pos)

    def stick_to(self, b, player_pos):
        """the nearest body part that is still free gets stuck to the giant ball b"""
        k = self.k
        p = b.pos - player_pos
        u = k.ke - k.ka
        t = np.clip(np.einsum('ki,ki->k', p - k.ka, u) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
        c = k.ka + t[:, None] * u
        v = p - c
        l = np.linalg.norm(v, axis=1)
        d = l - k.kr[:, 0] * (1 - t) - k.kr[:, 1] * t
        da = {f.ga for f in self.bonds if isinstance(f, StickState) and f.ball is b}
        for i in np.argsort(d):
            if d[i] > b.r * GIANT_CORE + 0.035:
                return False
            kn = int(k.kb[i])
            g = self.limb_groups[kn]
            if g in da:
                continue
            n = v[i] / max(l[i], 1e-6)
            q = p - n * d[i]
            w = b.pos - n * min(d[i], b.r * GIANT_CORE)
            previous = self.stuck()
            if b.kind == FREE:
                b.kind, b.v[:], b.flat = ON_WALL, 0, 0
                b.anchor = np.array([b.pos[0], b.pos[1], 0.0])
            self.bonds.append(
                StickState(b, g, kn, k.to_local(kn, q), WORLD, -1, w, float(norm(q + player_pos - w)), n)
            )
            self.newly_stuck += sorted(self.stuck() - previous)
            return True
        return False

    def release_giants(self, b=None):
        """torn off one (or all) giant balls; they only stick again after a moment"""
        for f in self.bonds:
            if isinstance(f, StickState) and b in (None, f.ball):
                f.ball.bud_timer = 1.8
                f.ball.wobble = 1.0
        self.bonds = [f for f in self.bonds if not (isinstance(f, StickState) and b in (None, f.ball))]

    def weakest(self, room_first=False):
        """the ball that gives way next: small, soft ones first"""
        items = room_first and [f.ball for f in self.bonds if f.gb == WORLD] or [f.ball for f in self.bonds] or self.on_body()
        return min(items, key=lambda b: b.r * self.tough(b)) if items else None

    def tear_off(self, room_first=False):
        """The weakest connection gives way; returns the body parts that are free as a result. room_first: what holds her to floor and walls comes off before anything else"""
        b = self.weakest(room_first)
        if b is None:
            return None
        previous = self.stuck()
        if b.kind == ON_BODY:
            self.drop(b)
        else:
            self.release_giants(b)
        self.bonds = [f for f in self.bonds if f.alive()]
        return previous - self.stuck()


class CorridorBalls(ChamberBalls):
    """Corridor: balls only stick to the body and hold her nowhere, giant balls included. With sticking = True everything works as in the chamber"""

    can_stick = False
    reach, pull_strength = 1.8, 34.0
    sticks = property(lambda self: self.can_stick)

    def __init__(self, body):
        super().__init__(body)
        o = Balls(body)
        for n in ('ly', 'growth', 'growth_wall', 'growth_endless', 'giant_max'):
            setattr(self, n, getattr(o, n))

    def _kind(self):
        return ChamberBalls if self.can_stick else Balls

    def nudge(self, *a):
        return self._kind().nudge(self, *a)

    def _body_balls(self, *a):
        self._kind()._body_balls(self, *a)

    def connect(self, *a):
        if self.can_stick:
            ChamberBalls.connect(self, *a)

    def raw_load(self):
        return ChamberBalls.raw_load(self) if self.can_stick else Balls.raw_load(self) + 0.10 * len(self.stuck())

    def update(self, dt, player_pos, rotation_between=0.0):
        self._magnet(dt, player_pos)
        self.stretch(dt, player_pos)
        self.bonds = [
            f for f in self.bonds if f.alive() and (self.can_stick or f.gb != WORLD or getattr(f, 'sluggish', False))
        ]  # switched off: only glue traps still hold
        return Balls.update(self, dt, player_pos, rotation_between)
