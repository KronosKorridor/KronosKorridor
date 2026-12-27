"""The body as real physics: thirteen heavy parts with joints, joint limits and muscles (Bullet, included in Panda3D).
The recordings only supply the pose she wants to take. What really happens is decided by gravity, floor, balls and bonds.
"""

import math
import numpy as np
from panda3d.bullet import (
    BulletWorld,
    BulletRigidBodyNode,
    BulletCapsuleShape,
    BulletCylinderShape,
    BulletPlaneShape,
    ZUp,
    BulletConeTwistConstraint,
    BulletHingeConstraint,
    BulletSphericalConstraint,
    BulletSphereShape,
    ZUp,
)
from panda3d.core import BitMask32, loadPrcFileData, LPoint3f, LQuaternionf, LVector3f, NodePath, TransformState
from balls import GIANT_CORE, norm
from runner import GRAVITY, matrix_to_quat, nlerp, quat_to_matrix, rotation_between

loadPrcFileData('', 'bullet-filter-algorithm groups-mask')
PELVIS, BELLY, CHEST, HEAD = range(4)
ROOM = 20
SPEED, TURN = 6.5, 16.0  # the limbs move (m/s) and turn (rad/s) at most this fast
BALANCE, LIFT, PULL, IDLE = 0.10, 0.12, 11.0, 0.5  # balance, pushing up; how fast and how firmly the muscles follow
_ = lambda v: LVector3f(float(v[0]), float(v[1]), float(v[2]))


def rotation_vector(R):
    """Rotation matrices (n,3,3) -> axis times angle"""
    q = matrix_to_quat(R)
    q *= np.where(q[:, :1] < 0, -1, 1)
    s = np.linalg.norm(q[:, 1:], axis=1)
    return q[:, 1:] * np.where(s > 1e-6, 2 * np.arctan2(s, q[:, 0]) / np.maximum(s, 1e-6), 2.0)[:, None]


def turned(w):
    """axis times angle (n,3) -> rotation matrices"""
    a = np.linalg.norm(w, axis=1)
    s = np.where(a > 1e-6, np.sin(a / 2) / np.maximum(a, 1e-6), 0.5)
    return quat_to_matrix(np.c_[np.cos(a / 2), w * s[:, None]])


def quat(R):
    w, x, y, z = matrix_to_quat(np.asarray(R)[None])[0]
    return LQuaternionf(float(w), float(x), float(y), float(z))


def cross(a, b):
    """Cross product of two single vectors"""
    (x, y, z), (u, v, w) = a, b
    return np.array([y * w - z * v, z * u - x * w, x * v - y * u])


def lying(p, q):
    return TransformState.makePosQuatScale(p, q, LVector3f(1))


class Ragdoll:
    def __init__(self, k, width, length=None):
        self.k = k
        h, index = k.heads, k.index
        self.active = False
        self.place = np.zeros(3)
        self.dt = 1 / 60
        self.climb = 1.9
        self.drag = np.zeros(1)
        self.firm = 0.0  # 1 = glued fast all over: bonds and balls may squeeze her but no longer make her tremble
        self.v_before = None
        self.led = 0.0  # 1 = the animation leads torso and legs, only the arms are physics (see follow)
        self.transition = 1.0
        self.hold = 1.0
        self.impact = self.missing = 0.0
        self.old_N = {}
        self.bonds = {}
        self.giants = {}
        # part: (bone, pivot, centre of mass, kg, parent, muscle strength Nm)
        T = [
            ('root', h[0], np.array([0, 0.08, 0.93]), 11.0, -1, 0),
            ('spine03', h[index['spine04']], np.array([0, 0.07, 1.06]), 9.0, PELVIS, 170),
            ('spine01', h[index['spine02']], np.array([0, 0.07, 1.29]), 15.0, BELLY, 150),
            ('head', h[index['neck']], np.array([0, 0.09, 1.60]), 5.0, CHEST, 28),
        ]
        for s in ('.L', '.R'):
            a, b, c, d, e, f, g = (h[index[x + s]] for x in ('uarm', 'larm', 'hand', 'thigh', 'shin', 'foot', 'toe'))
            n = len(T)
            T += [
                ('uarm' + s, a, (a + b) / 2, 2.0, CHEST, 65),
                ('larm' + s, b, b * 0.4 + c * 0.6, 1.5, n, 38),
                ('thigh' + s, d, d * 0.55 + e * 0.45, 8.0, PELVIS, 200),
                ('shin' + s, e, e * 0.55 + f * 0.45, 3.4, n + 2, 150),
                ('foot' + s, f, (f + g) / 2, 1.2, n + 3, 45),
            ]
        self.parts = T
        N = len(T)
        self.bones = np.array([index[t[0]] for t in T])
        self.pivots = np.array([t[1] for t in T])
        self.com = np.array([t[2] for t in T])
        self.masses = np.array([t[3] for t in T])
        self.parents = np.array([t[4] for t in T])
        self.strength = np.array([t[5] for t in T], float)
        self.total_mass = self.masses.sum()
        names = [t[0] for t in T]

        def part_load(n):  # bone -> part
            if n in ('root', 'spine05'):
                return PELVIS
            if n in ('spine04', 'spine03'):
                return BELLY
            if n in ('neck', 'head'):
                return HEAD
            if '.' not in n or n[:4] == 'clav':
                return CHEST
            return names.index({'hand': 'larm', 'toe': 'foot'}.get(n[:-2], n[:-2]) + n[-2:])

        self.part_load = np.array([part_load(n) for n in k.names])
        self.neighbour = np.eye(N, dtype=bool)
        for i in range(1, N):
            self.neighbour[i, self.parents[i]] = self.neighbour[self.parents[i], i] = True
        self.neighbour[[6, 11], BELLY] = self.neighbour[BELLY, [6, 11]] = True
        w = self.world = BulletWorld()
        w.setGravity(LVector3f(0, 0, -GRAVITY))
        self.g = GRAVITY
        self.np = NodePath('ragdoll')
        self.body = []
        self.wall_parts = []
        self.walls(width, length)
        self.stuck = BulletRigidBodyNode('stuck')
        w.attachRigidBody(self.stuck)
        n0 = k.bare if hasattr(k, 'bare') else dict(kb=k.kb, ka0=k.ka0, ke0=k.ke0, ground_r=k.ground_r)
        for i, (name, p, c, m, e, f) in enumerate(T):
            b = BulletRigidBodyNode(name)
            b.setMass(m)
            for q in np.nonzero(self.part_load[n0['kb']] == i)[0]:
                x, y, r = n0['ka0'][q], n0['ke0'][q], float(n0['ground_r'][q].mean()) - 0.004
                if r <= 0:
                    continue  # cones that only keep balls away
                l = float(norm(y - x))
                R = rotation_between((0, 0, 1), y - x) if l > 1e-4 else np.eye(3)
                if name == 'head' and r < 0.041:
                    continue  # the ponytail gives no support
                b.addShape(BulletCapsuleShape(r, l, ZUp), lying(LPoint3f(*map(float, (x + y) / 2 - c)), quat(R)))
            r = {PELVIS: 0.13, BELLY: 0.12, CHEST: 0.15, HEAD: 0.11}.get(i, 0.06 + 0.02 * (name[:5] == 'thigh'))
            l = 0.1 if i < 4 else float(np.linalg.norm(c - p)) * 2
            I = m * (l * l / 12 + r * r * 0.5) + 0.004
            b.setInertia(LVector3f(I, I, I))
            f_ = getattr(self, 'I', [])
            f_.append(I)
            self.I = f_
            b.setIntoCollideMask(BitMask32.bit(i))
            b.setFriction(0.75)
            b.setRestitution(0.0)
            b.setLinearDamping(0.04)
            b.setAngularDamping(0.25)
            b.setDeactivationEnabled(False)
            w.attachRigidBody(b)
            self.body.append(b)
            self.drag = np.zeros(len(self.body))
            self.np.attachNewNode(b)
        self.I = np.array(self.I)
        heavy = dict(
            root=0.32, spine03=0.28, spine01=0.40, head=0.06, uarm=0.045, larm=0.035, thigh=0.22, shin=0.10, foot=0.03
        )  # a little more sluggish than the bare bone: keeps the joints calm
        self.I = np.array([heavy[n.split('.')[0]] for n in names])
        self.I0 = self.I.copy()
        # who may collide with whom? Arms with torso, head, legs and each other, lower legs and feet with each other, everything with the room
        kind = [n.split('.')[0] for n in names]
        pairs = {('larm', x) for x in ('root', 'spine03', 'spine01', 'head', 'thigh', 'shin', 'larm')} | {
            ('uarm', 'root'),
            ('uarm', 'thigh'),
            ('shin', 'shin'),
            ('shin', 'foot'),
            ('foot', 'foot'),
            ('shin', 'root'),
            ('shin', 'spine01'),
            ('thigh', 'spine01'),
        }
        for i in range(N):
            w.setGroupCollisionFlag(i, ROOM, True)
            for j in range(i, N):
                w.setGroupCollisionFlag(i, j, i != j and ((kind[i], kind[j]) in pairs or (kind[j], kind[i]) in pairs))

        # joints: centre of the range of motion and how far it goes to each side
        def cones(i, center, s1, s2, twist):
            e = self.parents[i]
            d = self.com[i] - self.pivots[i]
            Fb = rotation_between((1, 0, 0), d)
            Fa = rotation_between(d, center) @ Fb
            c = BulletConeTwistConstraint(
                self.body[i],
                self.body[e],
                lying(LPoint3f(*map(float, self.pivots[i] - self.com[i])), quat(Fb)),
                lying(LPoint3f(*map(float, self.pivots[i] - self.com[e])), quat(Fa)),
            )
            c.setLimit(s1, s2, twist, 1.0, 0.3, 1.0)
            w.attachConstraint(c, True)

        def hinges(i, axis_rotation, lo, hi):
            e = self.parents[i]
            c = BulletHingeConstraint(
                self.body[e],
                self.body[i],
                LPoint3f(*map(float, self.pivots[i] - self.com[e])),
                LPoint3f(*map(float, self.pivots[i] - self.com[i])),
                _(axis_rotation),
                _(axis_rotation),
                True,
            )
            c.setLimit(lo, hi, 0.9, 0.3, 0.0)
            w.attachConstraint(c, True)  # True: connected parts do not collide; return c

        cones(BELLY, (0, 0.15, 1), 28, 28, 22)
        cones(CHEST, (0, 0.15, 1), 28, 28, 22)
        cones(HEAD, (0, 0.25, 1), 48, 42, 55)
        for q, s in enumerate((-1, 1)):
            n = 4 + 5 * q
            cones(n, (s * 0.75, 0.55, -0.45), 92, 92, 70)
            a, v = k.hinges[2 * q]
            hinges(n + 1, a * v, -28, 98)
            cones(n + 2, (s * 0.22, 0.62, -0.78), 78, 62, 38)
            a, v = k.hinges[2 * q + 1]
            hinges(n + 3, a * v, -4, 140)
            cones(n + 4, self.com[n + 4] - self.pivots[n + 4], 38, 24, 18)
        self.R = np.tile(np.eye(3), (N, 1, 1))
        self.P = self.com.copy()

    # ---- Converting between skeleton and parts
    def walls(self, width, length=None):
        """Floor and walls, also again when they move"""
        for b in self.wall_parts:
            self.world.removeRigidBody(b)
        self.wall_parts = []
        for n, p in (
            [((0, 0, 1), 0.0)]
            + [((-s, 0, 0), -width) for s in (-1, 1)]
            + ([((0, -s, 0), -length) for s in (-1, 1)] if length else [])
        ):
            b = BulletRigidBodyNode('room')
            b.addShape(BulletPlaneShape(LVector3f(*n), p))
            b.setFriction(0.85)
            b.setIntoCollideMask(BitMask32.bit(ROOM))
            self.world.attachRigidBody(b)
            self.wall_parts.append(b)

    def columns(self, L):
        """the pillars of the Pillar Hall as solid cylinders"""
        for c in L:
            b = BulletRigidBodyNode('column')
            b.addShape(BulletCylinderShape(max(0.1, c[2] - 0.02), 4.0, ZUp))
            b.setFriction(0.5)
            b.setIntoCollideMask(BitMask32.bit(ROOM))
            b.setTransform(TransformState.makePos(LVector3f(float(c[0]), float(c[1]), 1.9)))
            self.world.attachRigidBody(b)

    def from_skeleton(self, M, place):
        R = M[self.bones, :, :3].copy()
        P = np.zeros((len(R), 3))
        D = np.zeros((len(R), 3))
        D[0] = M[0, :, :3] @ self.pivots[0] + M[0, :, 3] + place
        P[0] = D[0] + R[0] @ (self.com[0] - self.pivots[0])
        for i in range(1, len(R)):
            e = self.parents[i]
            D[i] = P[e] + R[e] @ (self.pivots[i] - self.com[e])
            P[i] = D[i] + R[i] @ (self.com[i] - self.pivots[i])
        return R, P

    def begin(self, M0, place0, M1, place1, dt):
        """Takes over pose and momentum from the animation (previous and current frame)"""
        for n, _b, _r in self.giants.values():
            self.world.removeRigidBody(n)  # fit giant balls again: a limb may have got into one while running
        self.giants = {}
        R0, P0 = self.from_skeleton(M0, place0)
        R, P = self.from_skeleton(M1, place1)
        v = (P - P0) / dt
        w = rotation_vector(R @ R0.transpose(0, 2, 1)) / dt
        for b, r, p, x, y in zip(self.body, R, P, v, w):
            b.setTransform(lying(LPoint3f(*map(float, p)), quat(r)))
            b.setLinearVelocity(_(x * min(1.0, 6 / max(1e-6, np.linalg.norm(x)))))
            b.setAngularVelocity(_(y * min(1.0, 10 / max(1e-6, np.linalg.norm(y)))))
            b.clearForces()
        self.active = True
        self.R, self.P, self.V = R, P, v
        self.v_before = None
        self.led = 0.0
        self.fresh = True
        self.transition = 0.0
        self.hold = 1.0
        self.q0 = self.k.shown_pose.copy()
        self.old_M = M1.copy()
        for i, n in enumerate(
            self.k.names
        ):  # take over the arms as they are seen right now (the hook arm differs from the recording)
            if n[:4] in ('uarm', 'larm', 'hand'):
                self.q0[i] = matrix_to_quat((M1[self.k.parents[i], :, :3].T @ M1[i, :, :3])[None])[0]

    def finish(self):
        for f in self.bonds.values():
            for c, _q in f[0]:
                self.world.removeConstraint(c)
        self.bonds = {}
        self.active = False
        self.led = 0.0
        self.straight_aus = True

    def read_state(self):
        for i, b in enumerate(self.body):
            t = b.getTransform()
            p, q = t.getPos(), t.getQuat()
            self.P[i] = p
            self.q[i] = (q[0], q[1], q[2], q[3])
        self.R = quat_to_matrix(self.q)
        return self.R

    def _bind(self, bonds):
        da = {id(f): f for f in bonds}
        for i in [i for i in self.bonds if i not in da]:
            for c, _q in self.bonds.pop(i)[0]:
                self.world.removeConstraint(c)
        for i, f in da.items():
            a = self.part_load[f.a]
            b = -1 if f.b < 0 else self.part_load[f.b]
            if a == b:
                continue
            if (
                i in self.bonds and self.bonds[i][5] is not f
            ):  # same memory address but a different bond: release the old one
                for c, _q in self.bonds.pop(i)[0]:
                    self.world.removeConstraint(c)
            if i not in self.bonds:
                A = self.P[a] + self.R[a] @ (f.pa - self.com[a])
                B = f.pb if b < 0 else self.P[b] + self.R[b] @ (f.pb - self.com[b])
                d = self.R[a].T @ (B - A)
                l = float(norm(d))
                sideways = [np.zeros(3)]
                if b < 0:  # a whole sticky patch holds to the room: the limb cannot tilt around one point
                    n = cross(self.R[a] @ d, [0.31, 0.94, 0.14])
                    n = n / max(1e-6, norm(n)) * 0.5 * min(0.25, f.ball.r)
                    sideways = [n, -n]
                cs = []
                for n in sideways:
                    m = self.R[a].T @ n
                    c = BulletSphericalConstraint(
                        self.body[a],
                        self.stuck if b < 0 else self.body[b],
                        LPoint3f(*map(float, f.pa - self.com[a] + d + m)),
                        LPoint3f(*map(float, B + n if b < 0 else f.pb - self.com[b])),
                    )
                    self.world.attachConstraint(c, False)
                    cs.append((c, m))
                self.bonds[i] = (cs, a, f.pa - self.com[a], d / max(l, 1e-5), l - f.length, f)
            cs, a, pa, d, plus, _f = self.bonds[i]
            for c, m in cs:
                c.setPivotA(LPoint3f(*map(float, pa + d * (f.length + plus) + m)))

    def _slow_down(self):
        """no limb gets faster than a human can move it or a fall would make it, with big balls on it even slower"""
        if self.firm > 0.01:
            calm = math.exp(-self.h * 9 * self.firm)
            for b in self.body:
                b.setLinearVelocity(b.getLinearVelocity() * calm)
                b.setAngularVelocity(b.getAngularVelocity() * calm)
        drag = self.drag
        whole = float(drag.max())
        if whole > 0:  # the centre of mass cannot be jerked to the side either
            v = sum(np.array(b.getLinearVelocity()) * g for b, g in zip(self.body, self.masses)) / self.total_mass
            before = v if self.v_before is None else self.v_before
            wanted = v.copy()
            for i, limit in ((slice(0, 2), 30 - 18 * whole), (slice(2, 3), 30.0)):
                d = v[i] - before[i]
                wanted[i] = before[i] + d * min(1.0, limit * self.dt / max(1e-6, float(norm(d))))
            wanted[:2] *= min(1.0, (SPEED - 2.7 * whole) / max(1e-6, float(np.hypot(*wanted[:2]))))
            for b in self.body:
                b.setLinearVelocity(b.getLinearVelocity() + _(wanted - v))
            self.v_before = wanted
        else:
            self.v_before = None
        m = self.body[0].getLinearVelocity()
        l = m.length()
        top = SPEED * (1 - 0.5 * whole)
        if l > top:
            m = m * (top / l)
            self.body[0].setLinearVelocity(m)
        z = (
            float(sum(b.getLinearVelocity()[2] * g for b, g in zip(self.body, self.masses)) / self.total_mass)
            - self.climb * (1 - 0.6 * whole)
        )
        if z > 0:  # balls and bonds can deform her but not throw her into the air as a whole
            for b in self.body:
                v = b.getLinearVelocity()
                v[2] -= z
                b.setLinearVelocity(v)
            m = self.body[0].getLinearVelocity()
        for b, x in zip(self.body[1:], np.maximum(drag[1:], 0.6 * whole)):
            fastest, turn = SPEED * (1 - 0.72 * x), TURN * (1 - 0.65 * x)
            v = b.getLinearVelocity() - m
            l = v.length()
            w = b.getAngularVelocity()
            d = w.length()
            if l > fastest:
                b.setLinearVelocity(m + v * (fastest / l))
            if d > turn:
                b.setAngularVelocity(w * (turn / d))

    def set_gravity(self, g):
        if g != self.g:
            self.g = g
            self.world.setGravity(LVector3f(0, 0, -g))

    def obstacles(self, ball_list):
        """giant balls in the room are solid, springy obstacles"""
        da = {id(b): b for b in ball_list}
        for i in [i for i, (n, b, _r) in self.giants.items() if da.get(i) is not b]:
            self.world.removeRigidBody(self.giants.pop(i)[0])
        for i, b in da.items():
            r = b.r * GIANT_CORE
            free = float(
                self.k.distance_to(np.asarray(b.pos, float) - self.place)[0][0]
            )  # if a limb is already inside, it pushes it out slowly instead of flinging it away
            r = min(r, max(0.05, free, self.giants[i][2] + 0.5 * self.dt if i in self.giants else 0.0))
            if i in self.giants and abs(self.giants[i][2] - r) > 0.012:
                self.world.removeRigidBody(self.giants.pop(i)[0])
            if i not in self.giants:
                n = BulletRigidBodyNode('giant')
                n.addShape(BulletSphereShape(r))
                n.setFriction(0.6)
                n.setIntoCollideMask(BitMask32.bit(ROOM))
                self.world.attachRigidBody(n)
                self.giants[i] = (n, b, r)
            self.giants[i][0].setTransform(TransformState.makePos(_(b.pos)))

    def tilt(self):
        """How tilted is the torso? 0 = upright, 1.57 = horizontal"""
        o = self.P[3] - self.P[0]
        return math.atan2(math.hypot(o[0], o[1]), o[2])

    def support(self):
        """Where is she standing? Returns the way from the centre of mass to the support area (horizontal) and how high the feet are"""
        s = (self.P * self.masses[:, None]).sum(0) / self.total_mass
        a, b = self.P[8, :2], self.P[13, :2]
        za, zb = self.P[8, 2], self.P[13, 2]
        if za > zb + 0.16:
            a = b  # this foot is in the air and carries nothing
        elif zb > za + 0.16:
            b = a
        u = b - a
        t = min(1.0, max(0.0, float((s[:2] - a) @ u) / max(1e-6, float(u @ u))))
        return a + u * t - s[:2], float(min(za, zb))

    def _push_apart(self, i, F, p):
        self.body[i].applyForce(_(F), LPoint3f(*map(float, p - self.P[i])))

    def _inertia_at(self, i, p, n):
        """How hard it is to move part i at point p in direction n (kg)"""
        x = cross(p - self.P[i], n)
        return 1 / (1 / self.masses[i] + (x @ x) / self.I[i])

    def _key_down(self, who, i, j, p, n, low, hard, sluggish, limit):
        """Springy pressure on part i in direction n (counterforce on j, -1 = room), never stiffer than the mass can take calmly"""
        m = self._inertia_at(i, p, n)
        V = self._speed(i, p)
        if j >= 0:
            V = V - self._speed(j, p)
            m = 1 / (1 / m + 1 / self._inertia_at(j, p, n))
        w = 1 / max(1.0, (self.count[i] + (self.count[j] if j >= 0 else 0)) / 3)
        N = float(
            np.clip(
                min(hard, 0.16 * w * m / self.dt**2) * low - min(sluggish, 0.30 * w * m / self.dt) * (V @ n), 0, limit
            )
        )
        N = self.old_N.get(who, 0.0) * 0.6 + N * 0.4
        self.new_N[who] = N
        F = n * N
        if j < 0:
            s = V - n * (V @ n)
            F = F - s * min(0.2 * m / self.dt, 0.6 * N / max(float(norm(s)), 1e-6))
        self._push_apart(i, F, p)
        if j >= 0:
            self._push_apart(j, -F, p)

    def _speed(self, i, p):
        return self.V[i] + cross(self.HALF_WIDTH[i], p - self.P[i])

    def _push_balls(self, kn, pos, r, room):
        """balls are soft balloons: they push limbs, floor, walls and each other away like springs"""
        o = self.part_load[kn] if len(kn) else ()
        # big balls have a lot of air resistance: 0 = none, 1 = the limb can only be moved slowly
        self.drag = self.drag * math.exp(-self.dt * 2.5)  # fades: when a big ball comes off, the tension is not released in one jerk
        for i, x in zip(o, r):
            self.drag[i] = max(self.drag[i], min(1.0, max(0.0, x - 0.22) / 0.40))
        I = self.I0.copy()
        for i, p, x in zip(o, pos, r):  # balls have weight: they make the limb sluggish and pull it down
            m = 1.1 * min(1.0, (x / 0.28) ** 2)
            d = p - self.P[i]
            I[i] += m * (d @ d + 0.4 * x * x)
            self._push_apart(i, np.array([0, 0, -m * self.g]), p)
        for i in np.nonzero(abs(I - self.I) > 0.03 * self.I)[0]:
            self.body[i].setInertia(LVector3f(float(I[i])))
            self.I[i] = I[i]
        if not len(kn):
            return
        k = self.k
        t2 = self.part_load[k.kb]
        g = np.nonzero(k.ground_r[:, 0] > 0)[0]
        a, u = k.ka[g] + self.place, (k.ke - k.ka)[g]
        t = np.clip(np.einsum('nki,ki->nk', pos[:, None] - a, u) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
        c = a + t[..., None] * u
        v = c - pos[:, None]
        l = np.linalg.norm(v, axis=2) + 1e-6
        low = r[:, None] * 0.86 + k.ground_r[g, 0] - l
        low[self.neighbour[o][:, t2[g]]] = 0
        contacts = []
        near = self.neighbour[np.ix_(o, o)] | (
            np.linalg.norm(pos[:, None] - pos[None], axis=2) >= (r[:, None] + r[None]) * 0.80
        )
        for i in range(len(kn)):
            m = np.nonzero(low[i] > 0)[0]
            best_index = {}  # only the deepest spot per part
            for x in m[np.argsort(low[i, m])]:
                best_index[int(t2[g[x]])] = x
            for j, x in best_index.items():
                contacts.append(((i, 'k', j), j, o[i], c[i, x], v[i, x] / l[i, x], low[i, x], 1300, 30, 130))
            for e in range(i + 1, len(kn)):
                if near[i, e]:
                    continue
                d = pos[e] - pos[i]
                x = norm(d) + 1e-6
                q = (r[i] + r[e]) * 0.80 - x
                if q > 0:
                    contacts.append(((i, 'b', e), o[e], o[i], (pos[i] + pos[e]) / 2, d / x, q, 900, 25, 100))
            for y, (n, w) in enumerate(room):
                q = r[i] * 0.86 - (n @ pos[i] - w)
                if q > 0:
                    contacts.append(((i, 'r', y), o[i], -1, pos[i] - n * r[i] * 0.8, n, q, 2000, 90, 260))
        self.count = np.zeros(len(self.body))
        self.new_N = {}
        for x in contacts:
            self.count[x[1]] += 1
            self.count[x[2]] += x[2] >= 0
        for x in contacts:
            self._key_down(*x)
        self.old_N = self.new_N

    def follow(self, dt, place, muscle, ball_list, bonds, room):
        """The legs are free and only the arms are tied to the body: torso and legs move exactly as animated, so she walks normally,
        and the arms hang on them as physics. Takes over from the full physics gently."""
        k = self.k
        self.dt = max(dt, 1 / 120)
        self.q = np.zeros((len(self.body), 4))
        self.read_state()
        self.place = place
        self.V = np.array([b.getLinearVelocity() for b in self.body])
        self.HALF_WIDTH = np.array([b.getAngularVelocity() for b in self.body])
        self._bind(bonds)
        pose = k.shown_pose.copy()
        R1, P1 = self.from_skeleton(k.M, place)
        if self.fresh:  # straight from the animation: nothing to adapt
            self.led = 1.0
        if self.led == 0.0 or self.fresh:
            self.off_R, self.off_P = self.R @ R1.transpose(0, 2, 1), self.P[0] - P1[0]
        self.fresh = False
        f = math.exp(-dt * 9)
        self.led = min(1.0, self.led + dt / 0.3)
        self.off_R, self.off_P = turned(rotation_vector(self.off_R) * f), self.off_P * f
        Z = k.M[self.bones, :, :3].copy()
        R1 = self.off_R @ R1
        P1[0] += self.off_P
        for i in range(1, len(R1)):
            e = self.parents[i]
            P1[i] = P1[e] + R1[e] @ (self.pivots[i] - self.com[e]) + R1[i] @ (self.com[i] - self.pivots[i])
        previous = k.M.copy()
        k.M[:] = self.old_M
        k.ka, k.ke = k._cones_world()
        self._push_balls(*ball_list, room)
        k.M[:] = previous
        forces = [(b.getTotalForce(), b.getTotalTorque()) for b in self.body]
        n = max(1, math.ceil(dt * 235))
        h = self.h = dt / n
        led = [0, 1, 2, 3, 6, 7, 8, 11, 12, 13]
        R0, P0 = self.R.copy(), self.P.copy()
        turn = rotation_vector(R1 @ R0.transpose(0, 2, 1))
        e = self.parents
        arms = np.array([4, 5, 9, 10])
        rel = Z[e[arms]].transpose(0, 2, 1) @ Z[arms]

        def lead(a):
            R = turned(turn * a) @ R0
            for i in led:
                b = self.body[i]
                b.setTransform(lying(LPoint3f(*map(float, P0[i] + (P1[i] - P0[i]) * a)), quat(R[i])))
                b.setLinearVelocity(_((P1[i] - P0[i]) / dt))
                b.setAngularVelocity(_(turn[i] / dt))

        for s in range(n):
            lead(s / n)
            self.read_state()
            w = np.array([b.getAngularVelocity() for b in self.body])
            d = rotation_vector(self.R[e[arms]] @ rel @ self.R[arms].transpose(0, 2, 1))
            J = (d * PULL - (w[arms] - w[e[arms]])) * (IDLE * self.I[arms])[:, None]
            J *= np.minimum(1.0, self.strength[arms] * muscle * h / np.maximum(np.linalg.norm(J, axis=1), 1e-9))[:, None]
            for i, x in zip(arms, J):
                if s:
                    self.body[i].applyCentralForce(forces[i][0])
                    self.body[i].applyTorque(forces[i][1])
                self.body[i].applyTorqueImpulse(_(x))
            self.world.doPhysics(h, 1, h)
            self._slow_down()
        lead(1.0)
        self.read_state()
        self.V = np.array([b.getLinearVelocity() for b in self.body])
        self.impact = self.missing = 0.0
        self._apply_blend(dt, Z, pose)

    def step(self, dt, place, v, hold, muscle, jerk, ball_list, bonds, room, support=1.0, lift_um=0.0):
        """balance: how well she keeps her balance (0 = falls freely), muscle: how strongly the limbs seek their pose. Returns the new position (x, y)."""
        k = self.k
        self.led, self.fresh = 0.0, False
        self.dt = max(dt, 1 / 120)
        self.q = np.zeros((len(self.body), 4))
        self.read_state()
        self.place = place
        self.V = np.array([b.getLinearVelocity() for b in self.body])
        self.HALF_WIDTH = np.array([b.getAngularVelocity() for b in self.body])
        self._bind(bonds)
        Z = k.M[self.bones, :, :3].copy()
        height = float((k.M[0, :, :3] @ self.pivots[0] + k.M[0, :, 3])[2]) + lift_um  # desired pose and pelvis height
        e = self.parents[1:]
        rel = Z[e].transpose(0, 2, 1) @ Z[1:]
        n = max(1, math.ceil(dt * 235))
        h = self.h = dt / n
        vz0 = float(self.V[:3, 2].mean())
        previous = k.M.copy()
        k.M[:] = self.old_M
        k.ka, k.ke = k._cones_world()
        self._push_balls(*ball_list, room)
        k.M[:] = previous
        forces = [(b.getTotalForce(), b.getTotalTorque()) for b in self.body]
        for s in range(n):
            if s:
                self.read_state()
                self.V = np.array([b.getLinearVelocity() for b in self.body])
                self.HALF_WIDTH = np.array([b.getAngularVelocity() for b in self.body])
                for b, (f, t) in zip(self.body, forces):
                    b.applyCentralForce(f)
                    b.applyTorque(t)
            # muscles: every joint turns with limited strength towards the desired pose
            f = rotation_vector(self.R[e] @ rel @ self.R[1:].transpose(0, 2, 1))
            wr = self.HALF_WIDTH[1:] - self.HALF_WIDTH[e]
            J = (f * PULL - wr) * (IDLE / (1 / self.I[1:] + 1 / self.I[e]))[:, None]
            g = np.linalg.norm(J, axis=1)
            lim = self.strength[1:] * muscle * h
            J *= np.minimum(1.0, lim / np.maximum(g, 1e-9))[:, None]
            total_ = np.zeros((len(self.body), 3))
            total_[1:] += J
            np.subtract.at(total_, e, J)
            skewed = float(np.linalg.norm(rotation_vector((Z[PELVIS] @ self.R[PELVIS].T)[None])))
            if hold > 0.01:  # balance: pelvis and chest are held upright, but only with human strength
                for i, x in ((PELVIS, 1.0), (CHEST, 0.5)):
                    q = rotation_vector((Z[i] @ self.R[i].T)[None])[0]
                    q = q * 9.0
                    q *= min(1.0, (3.0 + 9 * max(0.0, hold - 0.75) * 4) / max(1e-6, float(norm(q))))
                    q = (q - self.HALF_WIDTH[i]) * BALANCE
                    l = 210 * hold * x * h
                    g = norm(q)
                    total_[i] += q * min(1.0, l / max(g, 1e-9))
                z = self.P[0] + self.R[0] @ (self.pivots[0] - self.com[0])
                self.missing = height - z[2]
                amplitude = float(np.clip(self.missing * 7, -1.8, 1.8 if hold > 0.9 else 1.0)) - self.V[0, 2]
                lift = (
                    min(1.0, max(0.0, (hold - 0.28) / 0.35)) * min(1.0, max(0.0, (1.15 - skewed) / 0.5)) * support
                )  # first turn onto the belly, then push up
                Fz = float(np.clip(self.total_mass * (self.g * h * 0.92 + amplitude * LIFT), 0, 1500 * h) * lift)
                dv = (v - self.V[0, :2]) * self.total_mass * 0.12
                g = norm(dv)
                dv = dv * min(1.0, 620 * hold * h / max(g, 1e-9))
                for i, x in ((PELVIS, 0.6), (CHEST, 0.4)):
                    self.body[i].applyCentralImpulse(LVector3f(float(dv[0] * x), float(dv[1] * x), Fz * x))
            if abs(jerk) > 0.02:
                total_[CHEST] += (self.R[CHEST] @ [0, 0, 1]) * jerk * 45 * h
                total_[PELVIS] -= (self.R[PELVIS] @ [0, 0, 1]) * jerk * 30 * h
            for b, x in zip(self.body, total_):
                b.applyTorqueImpulse(_(x))
            before = [b.getTransform() for b in self.body] if self.firm > 0.01 else ()
            self.world.doPhysics(h, 1, h)
            self._slow_down()
            if before:  # bonds that pull against each other shift the limbs directly: follow them slowly instead of twitching
                part = 1 - math.exp(-h * (75 + 500 * (1 - self.firm) ** 2))
                for b, t in zip(self.body, before):
                    n_ = b.getTransform()
                    q, q0 = n_.getQuat(), t.getQuat()
                    q = q0 + ((q if q.dot(q0) >= 0 else -q) - q0) * part
                    q.normalize()
                    b.setTransform(lying(LPoint3f(t.getPos() + (n_.getPos() - t.getPos()) * part), q))
        self.read_state()
        self.impact = max(0.0, float(np.mean([b.getLinearVelocity()[2] for b in self.body[:3]])) - vz0 - 0.8)
        return self._apply_blend(dt, Z)

    def _apply_blend(self, dt, Z, pose=None):
        """Parts -> skeleton: bones always keep their length, torso and neck bend evenly"""
        k, R = self.k, self.R
        q = k.last.copy()
        index = k.index
        c, s = math.cos(-k.facing), math.sin(-k.facing)
        rel = matrix_to_quat(
            np.concatenate(
                [
                    (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R[0])[None],
                    R[self.parents[1:]].transpose(0, 2, 1) @ R[1:],
                ]
            )
        )
        one = np.array([[1.0, 0, 0, 0]])
        q[0] = rel[0]
        for i, bs in (
            (BELLY, ('spine05', 'spine04', 'spine03')),
            (CHEST, ('spine02', 'spine01')),
            (HEAD, ('neck', 'head')),
        ):
            for b in bs:
                q[index[b]] = nlerp(one, rel[i : i + 1], 1 / len(bs))[0]
        for i in range(4, len(R)):
            b = self.bones[i]
            q[b] = rel[i]
            if k.names[b][:4] == 'uarm':
                q[b] = matrix_to_quat(
                    (quat_to_matrix(q[k.parents[b]][None])[0].T @ quat_to_matrix(rel[i : i + 1])[0])[None]
                )[
                    0
                ]  # the collarbone follows the recording
        if self.transition < 1:
            self.transition = min(1.0, self.transition + dt / 0.22)
            x = self.transition
            x = x * x * (3 - 2 * x)
            w = nlerp(self.q0[:1], q[:1], x)[0]
            q = nlerp(self.q0, q, x)
            q[0] = w
        if pose is not None:  # the animation leads everything but the arms
            m = np.array([n[:4] not in ('uarm', 'larm') for n in k.names])
            q[m] = nlerp(q[m], pose[m], self.led)
        w = self.P[0] + R[0] @ (self.pivots[0] - self.com[0])
        k.place_free(q, np.array([0, 0, w[2]]))
        self.old_M = k.M.copy()
        k.shown_pose = q
        return w[:2]
