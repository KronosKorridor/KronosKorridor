"""The runner: skeleton, procedural animation and body shape (cones) for the balls."""

import math
import numpy as np
import body_shape

DEG = math.pi / 180
GRAVITY = 9.81  # one gravity for everything


def turn(axis_rotation, angles):
    """Rotation matrix about any axis (angle in degrees)."""
    x, y, z = np.asarray(axis_rotation, float) / np.linalg.norm(axis_rotation)
    c, s = math.cos(angles * DEG), math.sin(angles * DEG)
    k = 1 - c
    return np.array(
        [
            [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
        ]
    )


X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def rotation_between(a, b):
    """Smallest rotation that turns direction a into direction b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    n = np.linalg.norm(v)
    return np.eye(3) if n < 1e-6 else turn(v, math.degrees(math.atan2(n, a @ b)))


def as_array(pta):
    """a list of vectors for the graphics card as a numpy array: filling it is much faster than element by element"""
    return np.asarray(memoryview(pta))


def hand_over_body(k, bones, cones):
    """bones and body parts of the skeleton k for the graphics card"""
    M = k.M.reshape(-1, 4)
    as_array(bones)[: len(M)] = M
    c, n = as_array(cones), len(k.ka)
    c[: 2 * n : 2, :3], c[: 2 * n : 2, 3] = k.ka, k.kr_tight[:, 0]
    c[1 : 2 * n : 2, :3], c[1 : 2 * n : 2, 3] = k.ke, k.kr_tight[:, 1]


def matrix_to_quat(R):
    """Rotation matrices (n,3,3) -> quaternions (n,4) as w,x,y,z"""
    R = np.asarray(R)
    d = np.stack(
        [
            1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2],
            1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2],
            1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2],
            1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2],
        ],
        1,
    )
    a, b, c = R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]
    e, f, g = R[:, 0, 1] + R[:, 1, 0], R[:, 0, 2] + R[:, 2, 0], R[:, 1, 2] + R[:, 2, 1]
    k = np.stack(
        [
            np.stack([d[:, 0], a, b, c], 1),
            np.stack([a, d[:, 1], e, f], 1),
            np.stack([b, e, d[:, 2], g], 1),
            np.stack([c, f, g, d[:, 3]], 1),
        ],
        1,
    )
    q = k[np.arange(len(R)), d.argmax(1)]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def quat_to_matrix(q):
    w, x, y, z = q.T
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        1,
    ).reshape(-1, 3, 3)


def nlerp(a, b, t):
    """Cross-fade; t may be a number or one value per bone"""
    t = np.broadcast_to(np.asarray(t, float), (len(a),))[:, None]
    q = a * (1 - t) + b * np.where((a * b).sum(1, keepdims=True) < 0, -1, 1) * t
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def blend_cycles(a, b, t):
    return {k: a[k] * (1 - t) + b[k] * t for k in a}


def _p(**k):
    d = dict(
        rx=0,
        ry=0,
        rz=0,
        sx=0,
        sy=0,
        sz=0,
        kx=0,
        kz=0,
        hL=0,
        kL=0,
        fL=0,
        aL=4,
        hR=0,
        kR=0,
        fR=0,
        aR=4,
        oL=(-0.22, 0, -1),
        oR=(0.22, 0, -1),
        swL=0,
        swR=0,
        eL=20,
        eR=20,
    )
    d.update(k)
    return {n: np.asarray(v, float) for n, v in d.items()}


STAND_POSE = _p(
    rz=-4,
    sz=5,
    sx=2,
    kx=3,
    hL=5,
    kL=9,
    fL=4,
    aL=6,
    hR=1,
    kR=3,
    fR=2,
    aR=5,
    oL=(-0.30, 0, -1),
    oR=(0.30, 0, -1),
    swL=-4,
    swR=4,
    eL=2,
    eR=5,
)
JUMP = _p(
    sx=-12,
    hL=78,
    kL=88,
    fL=-10,
    hR=-8,
    kR=62,
    fR=-25,
    swL=-35,
    swR=55,
    eL=70,
    eR=60,
    oL=(-0.55, 0, -1),
    oR=(0.55, 0, -1),
)
SLIDE_POSE = _p(
    rx=38,
    sx=6,
    kx=-34,
    hL=58,
    kL=12,
    fL=12,
    hR=78,
    kR=112,
    aL=6,
    aR=16,
    oL=(-0.9, -0.5, -0.6),
    oR=(0.7, 0.2, -0.8),
    swL=0,
    swR=20,
    eL=15,
    eR=50,
)


def _ease_step(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class Spring:
    """Damped spring that swings after a point on the bone. Returns the deflection in bone space."""

    def __init__(self, bones, point, interval, damping, limit, axes=(1, 1, 1)):
        self.b, self.point, self.w, self.d, self.limit, self.axes = (
            bones,
            np.array(point, float),
            2 * math.pi * interval,
            damping,
            limit,
            np.array(axes, float),
        )
        self.hold = 1.0
        self.o, self.u, self.a, self.off = (
            np.zeros(3),
            np.zeros(3),
            None,
            np.zeros(3),
        )  # deflection, speed of the spring, last anchor point

    def step(self, dt, M, place):
        a = M[self.b, :, :3] @ self.point + M[self.b, :, 3] + place
        if dt <= 0:
            return self.off
        if self.a is None or np.linalg.norm(a - self.a) > 0.6:
            self.a = a
            self.o[:] = 0
            self.u[:] = 0
            self.u += 0
            self.va = np.zeros(3)
        g = np.array([0, 0, -9.81])
        g = (
            g - M[self.b, :, :3] @ g
        )  # the rest shape already hangs upright: only what gravity pulls differently in this position counts
        va = (a - self.a) / dt
        n = max(1, math.ceil(dt * 240))
        h = dt / n
        for i in range(n):
            v = self.va + (va - self.va) * (i + 1) / n
            self.u += h * (g - self.w**2 * self.o - 2 * self.d * self.w * (self.u - v))
            self.o += h * (self.u - v)
        self.a, self.va = a, va
        x = M[self.b, :, :3].T @ self.o * self.axes
        l = np.linalg.norm(x)
        self.off = x * (self.limit * math.tanh(l / self.limit) / l) if l > 1e-7 else x * 0
        return self.off


class Body:
    def __init__(self, data, motion=None, skin=None):
        self.skin_points = skin  # mesh points of the skin: the tight shape for the balls is fitted to them
        self.heads = data['heads'].astype(float)
        self.parents = data['parents']
        self.names = ['root', 'spine05', 'spine04', 'spine03', 'spine02', 'spine01', 'neck', 'head'] + [
            b + s for s in ('.L', '.R') for b in ('clav', 'uarm', 'larm', 'hand', 'thigh', 'shin', 'foot', 'toe')
        ]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.M = np.zeros((len(self.names), 3, 4))
        self._fit_cones(data, data['end'])
        self.phase, self.facing, self.time = 0.0, 0.0, 0.0
        self.direction, self.eyes = 1, None  # -1 = steps backwards; view direction in first person
        if motion is None:
            return  # only for the export tool
        b = motion
        self.cycles = [
            (b[n + '_q'].astype(float), float(b[n + '_stride']), b[n + '_air'].astype(float))
            for n in ('walk', 'jog', 'sprint')
        ]
        self.fix = {n: self.to_quats(p) for n, p in (('stand', STAND_POSE), ('leap', JUMP), ('slide', SLIDE_POSE))}
        self.ground = {n: b[n + '_q'].astype(float) for n in ('fall', 'rise', 'lie', 'stumble', 'crawl')}
        self.hold = self.last = self.shown_pose = self.fix['stand']
        self.crawl_phase = 0.0
        self.limbs = [
            (nr0 + '.' + s, [self.index[b + '.' + s] for b in bs])
            for s in 'LR'
            for nr0, bs in (('uarm', ('uarm', 'larm', 'hand')), ('thigh', ('thigh', 'shin', 'foot', 'toe')))
        ]
        self.gentle = True  # False: the physics lead and the pelvis follows
        self.stand_z, self.landing, self.blend = (
            None,
            0.0,
            1.0,
        )  # pelvis height at take-off, cushioning after landing, blend out of the physics
        self.hinges = [
            (
                (np.cross(self.heads[self.index['larm.' + s]] - self.heads[self.index['uarm.' + s]], Y), 1.0)
                if n
                else (np.array(X, float), -1.0)
            )
            for s in 'LR'
            for n in (1, 0)
        ]
        self.hinges = [(a / np.linalg.norm(a), v) for a, v in self.hinges]
        self.push = np.zeros(
            (4, 3)
        )  # this is how far the balls push each limb away (rotation vector in the parent bone)
        self.put(self.fix['stand'])

    # ---- Body shape: rounded cones fitted closely around the real meshes ----
    def _fit_cones(self, d, end):
        V, B = [], []
        for n in ('skin', 'suit', 'gloves', 'shoes', 'foot'):
            V.append(d[n + '_v'])
            B.append(np.take_along_axis(d[n + '_i'], d[n + '_w'].argmax(1)[:, None], 1)[:, 0])
        V, B = np.concatenate(V).astype(float), np.concatenate(B)
        index, h = self.index, self.heads
        k = []  # (bone, a, b, ra, rb)

        def limb(b, a, e, sel=None, q=96):
            p = V[B == index[b]] if sel is None else V[sel]
            u = e - a
            t = np.clip((p - a) @ u / (u @ u), 0, 1)
            r = np.linalg.norm(p - a - t[:, None] * u, axis=1)
            m = [
                np.percentile(r[(t >= lo) & (t <= hi)], q) if ((t >= lo) & (t <= hi)).sum() > 5 else r.max()
                for lo, hi in ((0, 0.4), (0.6, 1))
            ]
            k.append((index[b], a, e, m[0], m[1]))

        # torso: stacked cross rolls, as wide and deep as the body at that height
        torso = np.isin(
            B,
            [
                index[n]
                for n in (
                    'root',
                    'spine05',
                    'spine04',
                    'spine03',
                    'spine02',
                    'spine01',
                    'clav.L',
                    'clav.R',
                    'thigh.L',
                    'thigh.R',
                )
            ],
        )
        for z in np.arange(0.80, 1.44, 0.055):
            s = torso & (abs(V[:, 2] - z) < 0.02) & (abs(V[:, 0]) < 0.20)
            p = V[s]
            if len(p) < 8:
                continue
            y0, y1 = np.percentile(p[:, 1], [1, 99])
            r = (y1 - y0) / 2
            w = max(np.percentile(abs(p[:, 0]), 98) - r * 0.92, 0.01)
            bone = 0 if z < 1.0 else min(range(1, 6), key=lambda i: abs((h[i, 2] + h[min(i + 1, 6), 2]) / 2 - z))
            c = np.array([0, (y0 + y1) / 2, z])
            k.append((bone, c - [w, 0, 0], c + [w, 0, 0], r, r))
        for s in ('.L', '.R'):
            limb('uarm' + s, h[index['uarm' + s]], h[index['larm' + s]])
            limb('larm' + s, h[index['larm' + s]], h[index['hand' + s]])
            hd = V[B == index['hand' + s]]
            u = h[index['hand' + s]] - h[index['larm' + s]]
            u /= np.linalg.norm(u)
            limb(
                'hand' + s,
                h[index['hand' + s]] + u * 0.03,
                h[index['hand' + s]] + u * (np.percentile((hd - h[index['hand' + s]]) @ u, 100) - 0.03),
                q=100,
            )
            limb('thigh' + s, h[index['thigh' + s]] - [0, 0, 0.06], h[index['shin' + s]])
            limb('shin' + s, h[index['shin' + s]], h[index['foot' + s]])
            f = np.isin(B, [index['foot' + s], index['toe' + s]])
            p = V[f]
            x = np.median(p[:, 0])
            # high heels: one cone slanting from the heel down to the ball of the foot, a thin one for the heel
            scale_color = d['shoes_v'][np.sign(d['shoes_v'][:, 0]) == np.sign(x)]
            low = float(scale_color[:, 2].min())
            y0, y1 = scale_color[:, 1].min(), scale_color[:, 1].max()
            start = scale_color[(scale_color[:, 2] < low + 0.01) & (scale_color[:, 1] < y0 + 0.05)].mean(0)
            self.ground_z = low
            top = np.array([start[0], y0 + 0.034, low + 0.108])
            limb(
                'foot' + s,
                top,
                np.array([np.median(scale_color[scale_color[:, 1] > y1 - 0.09][:, 0]), y1 - 0.055, low + 0.026]),
                f,
                90,
            )
            k.append((index['foot' + s], np.array([start[0], start[1], low + 0.007]), top, 0.006, 0.012))
            inside = (top + k[-2][2]) / 2
            for _ in range(2):  # reserve: put_on_shoes() lays them along the sole edges and the toe of the chosen model
                k.append((index['foot' + s], inside, inside + [0, 0.002, 0], 0.002, 0.002))
        limb('neck', h[index['neck']], h[index['head']] + [0, 0.0, 0.0], q=90)
        kp = V[B == index['head']]
        hz = d['hair_v']
        ponytail = hz[(hz[:, 1] < kp[:, 1].min() - 0.015)]
        k.append(
            (
                index['head'],
                np.array([0, ponytail[ponytail[:, 2] > 1.55][:, 1].mean(), 1.60]),
                np.array([0, ponytail[ponytail[:, 2] < 1.45][:, 1].mean(), ponytail[:, 2].min() + 0.03]),
                0.040,
                0.035,
            )
        )
        hair = hz[hz[:, 1] >= kp[:, 1].min() - 0.015]
        everything = np.concatenate([kp, hair])
        y0, y1, top, chin = (
            everything[:, 1].min(),
            everything[:, 1].max(),
            everything[:, 2].max(),
            kp[kp[:, 1] > kp[:, 1].mean() + 0.04][:, 2].min(),
        )
        k.append(
            (
                index['head'],
                np.array([0, y0 + 0.078, top - 0.080]),
                np.array([0, y1 - 0.085, top - 0.082]),
                0.070,
                0.065,
            )
        )  # skull
        k.append(
            (
                index['head'],
                np.array([0, y1 - 0.070, chin + 0.045]),
                np.array([0, y1 - 0.075, top - 0.10]),
                0.040,
                0.060,
            )
        )  # face
        for s in ('.L', '.R'):
            k.append(
                (
                    index['spine01'],
                    h[index['neck']] * [0, 1, 1] + [0, 0, -0.045],
                    h[index['uarm' + s]] * [0.8, 1, 1] + [0, 0, 0.0],
                    0.045,
                    0.045,
                )
            )  # shoulder
        for v in (-1, 1):
            k.append(
                (index['spine02'], np.array([v * 0.158, 0.0, 1.27]), np.array([v * 0.158, 0.045, 1.275]), 0.026, 0.026)
            )  # side of the top
        self.kb = np.array([q[0] for q in k])
        self.kb2 = self.kb.copy()  # bone at the second end
        self.ka0 = np.array([q[1] for q in k])
        self.ke0 = np.array([q[2] for q in k])
        self.kr = np.array([[q[3], q[4]] for q in k]) + 0.004
        # fine tuning: every cone grows until it really encloses its mesh points
        V, B = np.concatenate([V, hair, ponytail])[::2], None
        self.ka, self.ke = self.ka0, self.ke0
        for _ in range(3):
            a, i, _n = self.distance_to(V)
            for q in range(len(k)):
                g = a[i == q]
                if len(g) > 8:
                    self.kr[q] += max(0, np.percentile(g, 99.7))
        # margin at the torso for bending
        self.kr[np.isin(self.kb, [index[n] for n in ('spine04', 'spine03', 'spine02', 'spine01')])] += 0.012
        self.sole = (
            np.isin(self.kb, [index['foot.L'], index['foot.R']])[:, None] * 0.012
        )  # margin around the sole, does not count when the foot touches down
        fk = np.isin(self.kb, [index['foot.L'], index['foot.R']])
        self.kr[fk, 0] = np.where(self.ka0[fk, 2] < self.ground_z + 0.02, 0.010, self.kr[fk, 0])
        self.ground_r = self.kr.copy()
        self.ground_r[fk] = np.minimum(self.kr[fk], np.c_[self.ka0[fk, 2], self.ke0[fk, 2]] - self.ground_z)
        self.ground_r[fk, 1] = np.where(self.ka0[fk, 2] < self.ground_z + 0.02, 0.006, self.ground_r[fk, 1])
        self.edges = np.nonzero(fk)[0].reshape(2, 4)[:, 2:]  # per foot (left, right) the two cones for the shoe edges
        self.kr[self.edges] = self.ka0[self.edges][..., :2] * 0 + 0.004
        self.ground_r[self.edges] = -1.0  # she never stands on them
        # contact area: without margins and without clothing
        self.kr = self.kr + self.sole
        self._tight_fit(None, 0)
        self._barefoot(d)

    def _barefoot(self, d):
        """Second foot shape without shoes: one cone from the heel to the ball, one along the toes"""
        SHAPE = ('kb', 'kb2', 'ka0', 'ke0', 'kr', 'ground_r', 'sole', 'tight_bare')
        self.tight_bare = self.kr_tight.copy()
        self.shapes = [{n: getattr(self, n).copy() for n in SHAPE} for _ in range(2)]
        f = self.shapes[1]
        v = d['barefoot_v']
        low = float(v[:, 2].min())
        for s in ('.L', '.R'):
            b = self.index['foot' + s]
            vz = np.sign(self.heads[b][0])
            p = v[(v[:, 0] * vz > 0) & (v[:, 2] < low + 0.055)]
            y0, y1 = p[:, 1].min(), p[:, 1].max()
            q = np.nonzero(self.kb == b)[0]
            m = lambda y: float(np.median(p[abs(p[:, 1] - y) < 0.02][:, 0]))
            heel, ball_of_foot, toe = (
                np.array([m(y0 + 0.03), y0 + 0.036, low + 0.036]),
                np.array([m(y1 - 0.075), y1 - 0.075, low + 0.026]),
                np.array([m(y1 - 0.02), y1 - 0.018, low + 0.014]),
            )
            for i, (a, e, ra, re) in zip(q, ((heel, ball_of_foot, 0.036, 0.026), (ball_of_foot, toe, 0.026, 0.014))):
                f['ka0'][i], f['ke0'][i] = a, e
                f['ground_r'][i] = ra, re
                f['tight_bare'][i] = ra, re
                f['kr'][i] = ra + 0.012, re + 0.012
                f['sole'][i] = 0.012
            f['ka0'][q[2:]], f['ke0'][q[2:]] = ball_of_foot, ball_of_foot + [0, 0.002, 0]
        self.raw, self.skin_raw, self.body_form = (
            [{n: x.copy() for n, x in f.items()} for f in self.shapes],
            self.skin_points,
            {},
        )

    def shape(self, body_form):
        """Applies the chosen body shape (see body_shape.py) to both sets of cones. set_clothing() must be called again afterwards."""
        self.body_form = dict(body_form)
        self.shapes = [{n: x.copy() for n, x in f.items()} for f in self.raw]
        self.skin_points = self.skin_raw
        if not any(body_form.values()):
            return
        w = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        for f in self.shapes:
            u = f['ke0'] - f['ka0']
            u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
            h = np.where(abs(u[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
            s = np.cross(u, h)
            s /= np.linalg.norm(s, axis=1, keepdims=True)
            t = np.cross(u, s)
            for o, end in enumerate(('ka0', 'ke0')):  # deform a ring on the surface: centre and radius follow from it
                r = f['tight_bare'][:, o]
                ring = f[end][:, None] + r[:, None, None] * (
                    np.cos(w)[None, :, None] * s[:, None] + np.sin(w)[None, :, None] * t[:, None]
                )
                new = body_shape.deform(ring.reshape(-1, 3), body_form).reshape(ring.shape)
                f[end] = f[end] + (new - ring).mean(1)
                d = np.linalg.norm(new - f[end][:, None], axis=2).mean(1) - r
                for n in ('kr', 'tight_bare', 'ground_r'):
                    f[n][:, o] += d
        if self.skin_raw is None:
            return
        self.skin_points = body_shape.deform(self.skin_raw, body_form)
        f = self.shapes[0]
        for n, x in f.items():
            setattr(self, n, x.copy())
        self.ka, self.ke = self.ka0, self.ke0
        d, i, _n = self.distance_to(self.skin_points)
        for q in range(len(self.kb)):  # the wide shape must still enclose the skin
            if (i == q).sum() > 8:
                self.kr[q] += max(0, np.percentile(d[i == q], 99.5))
        self._tight_fit(None, 0)
        leg = np.isin(self.kb, [self.index['foot.L'], self.index['foot.R']])
        for f in self.shapes:
            f['kr'][~leg] = self.kr[~leg]
            f['tight_bare'][~leg] = self.tight_bare[~leg]

    def set_clothing(self, points, skirt=None, barefoot=False):
        """For the balls, clothing that stands off the body (skirt, flared trousers) counts as part of the body. skirt = height of the hem:
        the fabric stretched between both thighs gets cross rolls that are attached to one leg each, left and right."""
        self.bare = self.shapes[int(barefoot)]
        self.foot_basis = None
        for n, x in self.bare.items():
            setattr(self, n, x.copy())
        if skirt:
            # middle, plus one row each at the front and back right below the fabric
            a = np.array(
                [(-0.105, 0.115, z) for z in np.linspace(skirt + 0.02, 0.90, 4)]
                + [(-0.05, y, skirt + h) for y in (0.182, 0.055) for h in (0.015, 0.075, 0.145)]
            )
            k = len(a)
            e = a * [-1, 1, 1]
            self.kb = np.r_[self.kb, np.full(k, self.index['thigh.L'])]
            self.kb2 = np.r_[self.kb2, np.full(k, self.index['thigh.R'])]
            self.ka0, self.ke0 = np.r_[self.ka0, a], np.r_[self.ke0, e]
            self.kr = np.r_[self.kr, np.r_[np.full((4, 2), 0.075), np.full((6, 2), 0.034)]]
            self.ground_r, self.sole = (
                np.r_[self.ground_r, np.full((k, 2), -1.0)],
                np.r_[self.sole, np.zeros((k, self.sole.shape[1]))],
            )
            if any(self.body_form.values()):
                self.ka0[-k:], self.ke0[-k:] = (body_shape.deform(q[-k:], self.body_form) for q in (self.ka0, self.ke0))
        self.ka, self.ke = self._cones_world()
        self.kr_tight = self.tight_bare.copy()
        if points is None:
            self._remember_feet(barefoot)
            return
        if any(self.body_form.values()):
            points = body_shape.deform(points, self.body_form)
        ka, ke = self.ka, self.ke
        self.ka, self.ke = self.ka0, self.ke0
        for _ in range(3):
            d, i, _n = self.distance_to(points)
            for q in range(len(self.kb)):
                m = i == q
                if m.sum() < 9:
                    continue
                u = self.ke0[q] - self.ka0[q]
                t = (points[m] - self.ka0[q]) @ u / max(u @ u, 1e-9)
                for e, f in ((0, t < 0.5), (1, t >= 0.5)):
                    if f.sum() > 8:
                        self.kr[q, e] += max(0, np.percentile(d[m][f], 99.5) + 0.002)
        if skirt:
            self.kr[-6:] += 0.010  # margin for the bulge when the legs are spread
        self._tight_fit(points[::3], 10 if skirt else 0)
        self.ka, self.ke = ka, ke

    def set_hair_cone(self, v):
        """The cone at the back of the head follows the hairstyle: a ponytail or long hair keeps balls away, with short hair it disappears inside the head"""
        i = self.ponytail = (
            getattr(self, 'ponytail', None)
            if getattr(self, 'ponytail', None) is not None
            else int(np.nonzero(self.kb == self.index['head'])[0][0])
        )
        f = self.shapes[0]
        if not hasattr(self, 'ponytail_0'):
            self.ponytail_0 = f['ka0'][i].copy(), f['ke0'][i].copy()
        a, e = (x.copy() for x in self.ponytail_0)
        if v is not None:
            h = v[(v[:, 1] < a[1] + 0.05) & (abs(v[:, 0]) < 0.05)]
            low = float(h[:, 2].min()) if len(h) else 9.0
            bottom = h[h[:, 2] < low + 0.06] if len(h) else h
            a = np.array([0, 0.045, 1.60])
            e = (
                np.array([0, float(bottom[:, 1].mean()) + 0.03, low + 0.03])
                if low < 1.46
                else np.array([0, 0.045, 1.56])
            )
        for q in [self, *self.shapes, getattr(self, 'bare', None)]:
            if q is None:
                continue
            A, E = (q.ka0, q.ke0) if q is self else (q['ka0'], q['ke0'])
            A[i], E[i] = a, e
        self.ka, self.ke = self._cones_world()

    # Shoes apply independently of the clothing: only the cones of the feet are swapped
    shoe = None

    shoe_points = None  # points of the right shoe

    def _remember_feet(self, barefoot):
        self.leg_cones = np.nonzero(np.isin(self.kb, [self.index[n + s] for n in ('shin', 'thigh') for s in ('.L', '.R')]))[0]
        self.leg_basis = {n: getattr(self, n)[self.leg_cones].copy() for n in ('kr', 'kr_tight')}
        i = self.fk = np.nonzero(np.isin(self.shapes[0]['kb'], [self.index['foot.L'], self.index['foot.R']]))[0]
        self.foot_basis = int(barefoot), {n: getattr(self, n)[i].copy() for n in ('kr', 'kr_tight', 'ground_r')}
        self.put_on_shoes(*(self.shoe or (bool(barefoot), 0.0)))

    def put_on_shoes(self, flat, platform, points=None):
        """flat = barefoot; platform = thickness of the platform sole (m) by which she stands higher; points = mesh points of the right shoe"""
        if points is not None:
            self.shoe_points = points
        self.shoe = bool(flat), float(platform)
        if getattr(self, 'foot_basis', None) is None:
            return self._remember_feet(False)  # still the base shape
        i = self.fk
        kind, basis = self.foot_basis
        old, f = self.shapes[kind], self.shapes[int(flat)]
        new = {n: f[n][i].copy() for n in ('ka0', 'ke0', 'sole', 'tight_bare', 'kr', 'ground_r')}
        if platform and not flat:
            abs_ = new['ka0'][:, 2] < self.ground_z + 0.02
            new['ka0'][abs_, 2] -= platform
            new['ke0'][~abs_, 2] -= platform / 2
            for n in ('tight_bare', 'kr', 'ground_r'):
                new[n][~abs_, 1] += platform / 2
        self.bare = {n: x.copy() for n, x in self.shapes[kind].items()}
        for n, x in new.items():
            self.bare[n][i] = x
        for n in ('ka0', 'ke0', 'sole', 'tight_bare', 'ground_r'):
            getattr(self, n)[i] = new[n]
        self.kr[i] = new['kr'] + np.maximum(basis['kr'] - old['kr'][i], 0)
        self.kr_tight[i] = new['tight_bare'] + np.maximum(basis['kr_tight'] - old['tight_bare'][i], 0)
        for n, x in self.leg_basis.items():
            getattr(self, n)[self.leg_cones] = x
        if not flat and self.shoe_points is not None and len(self.shoe_points):
            self._enclose_shoe(self.shoe_points)
        self.ka, self.ke = self._cones_world()

    def _outside(self, points, cones):
        """How far do the points stick out of these cones (tight radii)? -> distance, index of the nearest cone"""
        a, u, r = self.ka0[cones], self.ke0[cones] - self.ka0[cones], self.kr_tight[cones]
        w = points[:, None] - a
        t = np.clip((w * u).sum(2) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
        d = np.linalg.norm(w - u * t[..., None], axis=2) - r[:, 0] * (1 - t) - r[:, 1] * t
        return d.min(1), cones[d.argmin(1)]

    def _enclose_shoe(self, points):
        """Balls must not swallow the shoe: two cones follow the parts of sole and toe that stick out, legs grow as thick as the boot shaft"""
        mirror = np.array([-1.0, 1.0, 1.0])
        foot = points[points[:, 2] < 0.14]
        main = [i for i in self.fk if i not in self.edges and self.ka0[i, 0] > 0]
        d, _ = self._outside(foot, np.array(main))
        out = foot[d > 0.004]
        axis_a, axis_e = self.ka0[main[0]], self.ke0[main[0]]
        for side in (0, 1):
            t = np.clip((out[:, 1] - axis_a[1]) / (axis_e[1] - axis_a[1]), 0, 1)
            x = axis_a[0] + (axis_e[0] - axis_a[0]) * t
            part = out[(out[:, 0] > x) == bool(side)]
            if len(part) < 12:
                continue
            c = part.mean(0)
            u = np.linalg.svd(part - c, full_matrices=False)[2][0]
            s = (part - c) @ u
            r = float(np.clip(np.ptp(part[:, 2]) * 0.30, 0.010, 0.020))
            a, e = (c + u * np.percentile(s, q) for q in (4, 96))
            inward = np.array([(axis_a[0] + axis_e[0]) / 2 - c[0], 0, 0])
            inward = np.sign(inward) * (r - 0.003)
            # small random search: the straight cone gives way until as little as possible of the curved edge sticks out
            P, rng = part[:: max(1, len(part) // 160)], np.random.default_rng(1)

            def cost(q):
                u = q[3:6] - q[:3]
                t = np.clip((P - q[:3]) @ u / max(u @ u, 1e-9), 0, 1)
                over = np.linalg.norm(P - q[:3] - u * t[:, None], axis=1) - q[6]
                return float((np.maximum(over - 0.002, 0) ** 2).mean() ** 0.5 + 0.3 * over.max() + 0.12 * q[6])

            # two starting points: along all protruding points, and along the edge of the sole from back to front
            far = part[abs(part[:, 0] - (axis_a[0] + axis_e[0]) / 2).argsort()[-len(part) // 3 :]]
            y0, y1 = far[far[:, 1].argmin()], part[part[:, 1].argmax()]
            results = []
            for q0 in (np.r_[a + inward, e + inward, r], np.r_[y0 + inward, y1 + inward, r]):
                best, c0 = q0, cost(q0)
                for k in range(240):
                    q = best + rng.normal(size=7) * (0.010 * 0.985**k + 0.0004)
                    q[6] = np.clip(q[6], 0.008, 0.022)
                    c1 = cost(q)
                    if c1 < c0:
                        best, c0 = q, c1
                results.append((c0, *best))
            best = np.array(min(results)[1:])
            a, e, r = best[:3], best[3:6], float(best[6])
            for i, m in ((self.edges[1, side], 1), (self.edges[0, side], mirror)):
                self.ka0[i], self.ke0[i] = a * m, e * m
                self.kr_tight[i] = r
                self.kr[i] = r + 0.008
        shaft = points[points[:, 2] > 0.14]
        legs = np.array([i for i in self.leg_cones if self.kb[i] == self.kb2[i] and self.ka0[i, 0] > 0])
        across = np.array([i for i in self.leg_cones if self.kb[i] == self.kb2[i] and self.ka0[i, 0] < 0])
        if len(shaft) < 30 or not len(legs) or not len(across):
            return
        d, near = self._outside(shaft, legs)
        for i in legs:
            u = self.ke0[i] - self.ka0[i]
            t = (shaft - self.ka0[i]) @ u / (u @ u)
            # the same part of the other leg: the nearest one, because a reshaped body is never mirrored exactly
            other = across[np.argmin(np.linalg.norm(self.ka0[across] - self.ka0[i] * mirror, axis=1) + np.linalg.norm(self.ke0[across] - self.ke0[i] * mirror, axis=1))]
            for q, m in enumerate((t < 0.5, t >= 0.5)):
                g = d[m & (near == i)]
                if len(g) > 20:
                    more = float(np.clip(np.percentile(g, 95), 0, 0.02))
                    for n in ('kr', 'kr_tight'):
                        getattr(self, n)[i, q] += more
                        getattr(self, n)[other, q] += more

    def take_over(self, cones, barefoot=False):
        """ready-made cones (see tailor.py) instead of set_clothing()"""
        self.bare = self.shapes[int(barefoot)]
        for q in (self.bare, cones):
            for n, x in q.items():
                setattr(self, n, x.copy())
        self.ka, self.ke = self._cones_world()
        self._remember_feet(barefoot)

    def _tight_fit(self, points, fabric_rolls):
        """Tight shape for the balls: kr encloses the body with a margin (for falling and the floor), kr_tight lies right in the visible surface.
        This way balls nestle up without a gap. fabric_rolls: that many cones at the end hold the skirt"""
        n = len(self.kb) - fabric_rolls
        r = self.kr.copy()
        P = self.skin_points
        if P is None:
            self.kr_tight = r
            return
        if points is not None:
            r[:n] = self.tight_bare[:n]
        a, u = self.ka0[:n], (self.ke0 - self.ka0)[:n]
        for _ in range(12 if points is None else 2):
            P = P if points is None else points  # wide fabric parts like flared trousers: only grow from here on
            t = np.clip(np.einsum('nki,ki->nk', P[:, None] - a, u) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
            d = np.linalg.norm(P[:, None] - a - t[..., None] * u, axis=2) - (r[:n, 0] * (1 - t) + r[:n, 1] * t)
            i = d.argmin(1)
            z = np.arange(len(P))
            d, t = d[z, i], t[z, i]
            for q in range(n):
                for e, f in ((0, (i == q) & (t < 0.5)), (1, (i == q) & (t >= 0.5))):
                    if f.sum() > 5:
                        w = np.percentile(d[f], 70)
                        r[q, e] = max(0.012, min(self.kr[q, e], r[q, e] + (0.7 * w if points is None else max(0.0, w))))
                    elif points is None:
                        r[q, e] = max(0.012, r[q, e] * 0.94)  # adds nothing to the surface
        if fabric_rolls:
            r[n:] -= 0.010
        self.kr_tight = r
        if points is None:
            self.tight_bare = r.copy()

    # ---- Pose ----
    def to_quats(self, p):
        """angle description -> quaternion per bone"""
        h, index = self.heads, self.index
        R = {'root': turn(Z, p['rz']) @ turn(X, p['rx']) @ turn(Y, p['ry'])}
        for b in ('spine05', 'spine03', 'spine02', 'spine01'):
            R[b] = turn(Z, p['sz'] / 4) @ turn(X, p['sx'] / 4) @ turn(Y, p['sy'] / 4)
        R['neck'] = R['head'] = turn(X, p['kx'] / 2) @ turn(Z, p['kz'] / 2)
        for s, v in (('L', -1), ('R', 1)):
            a = h[index['larm.' + s]] - h[index['uarm.' + s]]
            R['uarm.' + s] = turn(X, p['sw' + s]) @ rotation_between(a, p['o' + s])
            R['larm.' + s] = turn(np.cross(a, Y), p['e' + s])
            R['thigh.' + s] = turn(Y, -v * p['a' + s]) @ turn(X, p['h' + s])
            R['shin.' + s] = turn(X, -p['k' + s])
            R['foot.' + s] = turn(X, p['f' + s])
        return matrix_to_quat([R.get(n, np.eye(3)) for n in self.names])

    def put(self, q, offset=0.0):
        """Assembles the skeleton from local rotations, puts it on the floor and turns it into the facing direction."""
        h, M, L = self.heads, self.M, quat_to_matrix(q)
        M[0, :, :3], M[0, :, 3] = L[0], h[0] - L[0] @ h[0]
        for i in range(1, len(L)):
            p = self.parents[i]
            g = M[p, :, :3] @ L[i]
            M[i, :, :3], M[i, :, 3] = g, M[p, :, :3] @ h[i] + M[p, :, 3] - g @ h[i]
        a, e = self._cones_world()
        M[:, 2, 3] += offset + 0.004 - min((a[:, 2] - self.ground_r[:, 0]).min(), (e[:, 2] - self.ground_r[:, 1]).min())
        c, s = math.cos(self.facing), math.sin(self.facing)
        M[:] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ M
        self.ka, self.ke = self._cones_world()

    def place_free(self, q, root_index):
        """Like place, but the pelvis sits exactly where the physics have it; only nothing may go below the floor"""
        self.put(q)
        d = root_index[2] - (self.M[0, :, :3] @ self.heads[0] + self.M[0, :, 3])[2]
        if d > 0:
            self.M[:, 2, 3] += d
            self.ka, self.ke = self._cones_world()

    def _cones_world(self):
        m, m2 = self.M[self.kb], self.M[self.kb2]
        return (
            np.einsum('kij,kj->ki', m[:, :, :3], self.ka0) + m[:, :, 3],
            np.einsum('kij,kj->ki', m2[:, :, :3], self.ke0) + m2[:, :, 3],
        )

    def distance_to(self, P, tight=False):
        """Distance of every point to the body surface (n,), nearest cone and outward direction. tight: shape without margin that the balls rest against"""
        kr = self.kr_tight if tight else self.kr
        P = np.atleast_2d(P)
        a, u = self.ka, self.ke - self.ka
        uu = (u * u).sum(1)
        w = P @ u.T - (a * u).sum(1)  # everything as products of whole tables: this is called very often
        t = np.minimum(np.maximum(w / np.maximum(uu, 1e-9), 0), 1)
        l2 = (P * P).sum(1)[:, None] - 2 * (P @ a.T) + (a * a).sum(1) + t * (t * uu - 2 * w)
        d = np.sqrt(np.maximum(l2, 0)) - (kr[:, 0] + (kr[:, 1] - kr[:, 0]) * t)
        i = d.argmin(1)
        v = P - a[i] - t[np.arange(len(P)), i][:, None] * u[i]
        return d.min(1), i, v / np.maximum(np.sqrt((v * v).sum(1)), 1e-6)[:, None]

    def outside(self, p, free, heads, distance=0.27):
        """Keeps the eye point p at least `free` metres away from the body, but at most `far` metres from the centre of the head. Her own head does not count, it is invisible in first person."""
        m = self.kb != self.index['head']
        a, u, r = self.ka[m], (self.ke - self.ka)[m], self.kr[m]
        p = np.array(p, float)
        for _ in range(16):
            t = np.clip(((p - a) * u).sum(1) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
            v = p - a - t[:, None] * u
            l = np.linalg.norm(v, axis=1)
            d = l - (r[:, 0] * (1 - t) + r[:, 1] * t)
            i = int(d.argmin())
            if d[i] >= free - 1e-3:
                break
            p = p + v[i] / max(l[i], 1e-6) * (free - d[i])
            w = p - heads
            p = heads + w * min(1.0, distance / max(1e-6, float(np.linalg.norm(w))))
        return p

    def air(self, P, without):
        """Distance of every point to the visible surface, leaving out the bone `without`"""
        m = self.kb != without
        a, u, r = self.ka[m], (self.ke - self.ka)[m], np.maximum(self.kr, self.kr_tight)[m]
        t = np.clip(np.einsum('nki,ki->nk', P[:, None] - a, u) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
        return (np.linalg.norm(P[:, None] - a - t[..., None] * u, axis=2) - r[:, 0] * (1 - t) - r[:, 1] * t).min(1)

    def to_local(self, b, p):
        return self.M[b, :, :3].T @ (p - self.M[b, :, 3])

    def to_world(self, b, p):
        return self.M[b, :, :3] @ p + self.M[b, :, 3]

    # ---- Movement ----
    def interval(self, index, phase):
        q, away, air = self.cycles[index]
        x = (phase % 1) * len(q)
        i = int(x) % len(q)
        j = (i + 1) % len(q)
        t = x - int(x)
        return nlerp(q[i], q[j], t), air[i] * (1 - t) + air[j] * t

    def trail(self, name, x):
        """Frame at position x = 0..1 of a recording"""
        q = self.ground[name]
        x = min(max(x, 0.0), 1.0) * (len(q) - 1)
        i = min(int(x), max(0, len(q) - 2))
        return nlerp(q[i], q[min(i + 1, len(q) - 1)], x - i)

    def _ball_pressure(self, dt, balls):
        """Balls and limbs push each other: if something is in the way, the arm or leg gives way."""
        self.push *= math.exp(-dt * 2.5)
        if not len(balls[0]):
            return
        kn, P, R = balls
        torso = np.nonzero(self.kb < 8)[0]
        ka, u = self.ka[torso], self.ke[torso] - self.ka[torso]
        for g, (name, chain) in enumerate(self.limbs):
            i = self.index[name]
            g0 = self.M[i, :, :3] @ self.heads[i] + self.M[i, :, 3]
            own = np.isin(kn, chain)
            w = np.zeros(3)
            # her own balls bump against the torso and take the limb along
            for p, r in zip(P[own], R[own]):
                t = np.clip(((p - ka) * u).sum(1) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
                v = p - ka - u * t[:, None]
                l = np.linalg.norm(v, axis=1)
                d = l - (self.kr[torso, 0] * (1 - t) + self.kr[torso, 1] * t)
                k = d.argmin()
                low = r * 0.82 - d[k]
                h = p - g0
                if low > 0:
                    w += np.cross(h, v[k] / max(l[k], 1e-6)) / max(h @ h, 0.04) * low
            # other balls press against the limb
            for k in np.nonzero(np.isin(self.kb, chain))[0]:
                a, x = self.ka[k], self.ke[k] - self.ka[k]
                Q = P[~own]
                if not len(Q):
                    break
                t = np.clip((Q - a) @ x / max(x @ x, 1e-9), 0, 1)
                c = a + t[:, None] * x
                v = c - Q
                l = np.linalg.norm(v, axis=1) + 1e-6
                low = np.clip(R[~own] * 0.82 + self.kr[k].mean() - l, 0, None)
                h = c - g0
                w += (np.cross(h, v / l[:, None]) * (low / np.maximum((h * h).sum(1), 0.04))[:, None]).sum(0)
            l = np.linalg.norm(w)
            if l > 1.5:
                w *= 1.5 / l
            self.push[g] += self.M[self.parents[i], :, :3].T @ w * dt * 30
            l = np.linalg.norm(self.push[g])
            m = 1.25 if name[0] == 'u' else 0.6
            if l > m:
                self.push[g] *= m / l

    def animate(
        self,
        dt,
        speed,
        burden,
        part_load,
        leap=0.0,
        slide_amount=0.0,
        lying=0.0,
        tilt=0.0,
        jerk=0.0,
        rise=False,
        stumble=0.0,
        balls=((), (), ()),
    ):
        """speed in m/s, load and parts['L'/'R' + 'leg'/'arm'] = stuck amount 0..1.
        stance: 0 = stands, 1 = on all fours, 2 = lies; rising = is getting up; stumble = progress 0..1"""
        self.time += dt
        z, index, h0 = self.time, self.index, self.heads[0]
        # Blend the recordings to match the speed; the step length sets the rhythm so the feet do not slide
        limits = (0.0, 1.35, 2.9, 4.6)
        self.gait = getattr(self, 'gait', speed)
        self.gait += (speed - self.gait) * (1 - math.exp(-dt * 9))
        gait = max(0.0, self.gait)  # the pose follows jumps in speed smoothly
        k = min(int(np.searchsorted(limits, gait, 'right')) - 1, 2)
        t = min(1.0, (gait - limits[k]) / (limits[k + 1] - limits[k]))
        leg = (part_load['Lleg'] + part_load['Rleg']) / 2
        away = self.cycles[0][1] if k == 0 else self.cycles[k - 1][1] * (1 - t) + self.cycles[k][1] * t
        self.phase = (self.phase + self.direction * dt * speed / (away * (1 - 0.45 * min(1, leg)))) % 1
        # standing: breathing, shifting the weight
        calm = self.fix['stand'].copy()
        breath = math.sin(z * 1.7)
        for b, a, w in (
            ('spine02', X, 1.2 * breath),
            ('spine05', Y, 1.4 * math.sin(z * 0.6)),
            ('head', Z, 5 * math.sin(z * 0.43)),
            ('uarm.L', Y, 1.5 * breath),
            ('uarm.R', Y, -1.5 * breath),
        ):
            calm[index[b]] = self._apply(calm[index[b]], a, w)
        q2, l2 = self.interval(k, self.phase)
        q1, l1 = (calm, 0.0) if k == 0 else self.interval(k - 1, self.phase)
        q, air = nlerp(q1, q2, t), l1 * (1 - t) + l2 * t
        if leap > 0:
            q = nlerp(q, self.fix['leap'], min(1, leap * 3) * 0.8)
        if slide_amount > 0:
            q = nlerp(q, self.fix['slide'], slide_amount)
        if stumble > 0:
            q = nlerp(q, self.trail('stumble', stumble), min(1, 5 * stumble, 4 * (1 - stumble)))
        l = self.landing  # knees and hips absorb the landing
        if l > 0.01:
            for s in 'LR':
                q[index['thigh.' + s]] = self._apply(q[index['thigh.' + s]], X, 36 * l)
                q[index['shin.' + s]] = self._apply(q[index['shin.' + s]], X, -66 * l)
                q[index['foot.' + s]] = self._apply(q[index['foot.' + s]], X, 28 * l)
            q[index['spine05']] = self._apply(q[index['spine05']], X, -16 * l)
        # falling, crawling, lying, getting up
        target = 1.0 if abs(lying - 1) < 0.02 else 0.0
        self.crawl_phase += (target - self.crawl_phase) * (1 - math.exp(-dt * 7))
        if lying > 0:
            if lying <= 1:
                b = self.trail('rise', 1 - lying) if rise else self.trail('fall', lying * 0.6)
            else:
                b = nlerp(
                    self.trail('fall', 0.6 + 0.4 * min(1, (lying - 1) * 1.6)),
                    self.ground['lie'][0],
                    min(1, max(0, (lying - 1.4) / 0.6)),
                )
            if self.crawl_phase > 0.01:
                self.phase_k = (getattr(self, 'phase_k', 0.0) + self.direction * dt * speed / 0.75) % 1
                kq = self.ground['crawl']
                x = self.phase_k * len(kq)
                i = int(x) % len(kq)
                b = nlerp(b, nlerp(kq[i], kq[(i + 1) % len(kq)], x - int(x)), self.crawl_phase)
            q = nlerp(q, b, min(1, lying * 4))
            q[index['head']] = self._apply(q[index['head']], X, 24 * min(1, lying))  # head up, looking forward
        # Balls make exactly the limb sluggish that they grow on: it stays where it is instead of moving into a fixed pose
        stiff = np.zeros(len(q))
        for s in 'LR':
            for g, bs in (('leg', ('thigh', 'shin', 'foot')), ('arm', ('clav', 'uarm', 'larm', 'hand'))):
                for b in bs:
                    stiff[index[f'{b}.{s}']] = 0.75 * min(1, part_load[s + g])
        change = min(
            1.0, 2.2 * abs(lying - round(lying)) + (0.5 if lying > 0 else 0)
        )  # when falling and getting up they give way more
        stiff *= 1 - 0.6 * change
        self.hold = nlerp(self.hold, q, 1 - np.exp(-dt * (7 * (1 - stiff) ** 2 + 0.8)))
        q = nlerp(q, self.hold, stiff)
        self._ball_pressure(dt, balls)
        for g, (name, _) in enumerate(self.limbs):
            l = float(np.linalg.norm(self.push[g]))
            if l > 1e-3:
                e = self.push[g] / l
                a = index[name]
                q[a] = self._cross_rolls(q[a], e, l / DEG)
        # effort and resistance
        w1, w2 = (
            math.sin(z * 5.3) * 0.6 + math.sin(z * 8.9) * 0.4,
            math.sin(z * 6.7 + 1) * 0.6 + math.sin(z * 3.9) * 0.4,
        )
        m = burden * 5
        for b, a, w in (
            ('spine03', Z, m * w1),
            ('spine01', X, -burden * 9 * (1 - min(1, lying)) + m * 0.6 * w2),
            ('head', Z, m * 1.5 * w1),
            ('head', X, m * w2),
            ('uarm.L', X, m * 1.3 * w2),
            ('uarm.R', X, m * 1.3 * w1),
            ('root', Y, tilt),
            ('root', Z, -9 * jerk),
            ('spine03', Y, 9 * jerk),
            ('spine02', Z, -12 * jerk),
            ('spine05', X, -7 * abs(jerk)),
            ('head', Y, 8 * jerk),
            ('uarm.L', X, 22 * jerk),
            ('uarm.R', X, -22 * jerk),
            ('larm.L', X, 10 * abs(jerk)),
            ('larm.R', X, 10 * abs(jerk)),
        ):
            q[index[b]] = self._apply(q[index[b]], a, w)
        air *= max(0, 1 - 4 * lying) * (1 - slide_amount) * (1 - min(1, leg))
        if lying > 0 or stumble > 0 or burden > 0.3:
            q = nlerp(self.last, q, 1 - math.exp(-dt * 22))
        self.last = q
        if self.blend < 1:  # out of the physics back into the movement
            self.blend = min(1.0, self.blend + dt / 0.4)
            x = self.blend
            q = nlerp(self.q_old, q, x * x * (3 - 2 * x))
        previous = float((self.M[0, :, :3] @ h0 + self.M[0, :, 3])[2]) if self.gentle else 0.0
        w = max(0.0, 1 - 4 * lying) * (1 - slide_amount) * (1 - min(1, 3 * stumble)) * (1 - min(1, 3 * leap))
        q = self._level_feet(q, w, part_load, min(1.0, gait / 1.2))
        self.shown_pose = q
        self.put(q, air)
        o = self.to_world(index['head'], self.heads[index['head']]) - self.to_world(0, h0)
        self.target_tilt = math.atan2(math.hypot(o[0], o[1]), o[2])  # this is how tilted the recording wants the torso
        # the pelvis cushions small jumps in height when the supporting foot changes
        b = float((self.M[0, :, :3] @ self.heads[0] + self.M[0, :, 3])[2])
        w = getattr(self, 'pelvis_z', b)
        if abs(b - w) > 0.15:
            w = b
        w += (b - w) * (1 - math.exp(-dt * 35))
        d = min(0.03, max(-0.02, w - b))
        self.pelvis_z = b + d
        self.M[:, 2, 3] += d
        self.ka[:, 2] += d
        self.ke[:, 2] += d
        # jump: not the lowest foot but the pelvis follows the ballistic path; the legs are tucked up below it
        z = (self.M[0, :, :3] @ h0 + self.M[0, :, 3])[2]
        if leap > 0:
            d = max(0.0, (self.stand_z or z) + leap - z)
            self.M[:, 2, 3] += d
            self.ka, self.ke = self._cones_world()
        else:
            self.stand_z = z
            d = min(
                0.45, previous - 3.2 * dt - z
            )  # after landing or getting up the pelvis sinks quickly instead of dropping within one frame
            if d > 0:
                self.M[:, 2, 3] += d
                self.ka, self.ke = self._cones_world()

    def _level_feet(self, q, w, part_load, moving):
        """The recordings were made in trainers: there the foot rolls over its outer edge and tips inwards. In heels nobody walks like that,
        so the sole is kept level sideways, points forward and touches down flat with heel and ball together; only pushing off is left as recorded."""
        if w <= 0:
            return q
        heels = not (self.shoe or (False, 0.0))[0]
        q = q.copy()
        for s, v in (('L', -1), ('R', 1)):
            u = w * (1 - min(1, part_load[s + 'leg']))
            if u <= 0:
                continue
            a, b, c = (self.index[n + '.' + s] for n in ('thigh', 'shin', 'foot'))
            q[a] = self._apply(q[a], Y, -v * (2.4 if heels else 1.0) * moving * u)  # the feet do not cross the centre line
            P = np.eye(3)
            chain = [b]
            while chain[-1] != 0:
                chain.append(self.parents[chain[-1]])
            for i in reversed(chain):
                P = P @ quat_to_matrix(q[i][None])[0]
            R = P @ quat_to_matrix(q[c][None])[0]
            # split into turn (z), pitch (x, positive = toes up) and tipping sideways (y)
            pitch = math.asin(max(-1.0, min(1.0, R[2, 1])))
            yaw, roll = math.atan2(-R[0, 1], R[1, 1]), math.atan2(-R[2, 0], R[2, 2])
            pitch, yaw, roll = pitch / DEG, yaw / DEG, roll / DEG
            up = 0.3 + 3.7 * moving if heels else 16.0
            if pitch > 0:
                pitch = up * math.tanh(pitch / up)
            elif heels:  # a small tilt while standing on it is taken out, pushing off and swinging stay
                pitch = pitch * _ease_step((-pitch - 6) / 22)
            yaw = -v * 4 + max(-7.0, min(7.0, yaw + v * 4)) * 0.6
            target = turn(Z, yaw) @ turn(X, pitch) @ turn(Y, roll * (0.12 if heels else 0.45))
            q[c] = nlerp(q[c][None], matrix_to_quat((P.T @ target)[None]), u)[0]
        return q

    @staticmethod
    def _apply(q, axis_rotation, grad):
        """adds a small extra rotation"""
        h = grad * DEG / 2
        s = math.sin(h)
        w, x, y, z = q
        a, b, c, d = math.cos(h), axis_rotation[0] * s, axis_rotation[1] * s, axis_rotation[2] * s
        return np.array(
            [
                a * w - b * x - c * y - d * z,
                a * x + b * w + c * z - d * y,
                a * y - b * z + c * w + d * x,
                a * z + b * y - c * x + d * w,
            ]
        )

    @staticmethod
    def _cross_rolls(q, axis_rotation, grad):
        """like _mul, but the rotation acts in the space of the parent bone"""
        h = grad * DEG / 2
        s = math.sin(h)
        a, b, c, d = math.cos(h), axis_rotation[0] * s, axis_rotation[1] * s, axis_rotation[2] * s
        w, x, y, z = q
        return np.array(
            [
                a * w - b * x - c * y - d * z,
                a * x + b * w + c * z - d * y,
                a * y - b * z + c * w + d * x,
                a * z + b * y - c * x + d * w,
            ]
        )
