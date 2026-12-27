"""Builds shoes and stockings around the pointed foot and writes them to data/shoes.npz.

    python shoemaker.py                   all models
    python shoemaker.py pumps sandal      only these (the others stay as they are)

Needs numpy, scipy, scikit-image and bpy. foot_* and barefoot_* must already be in data/character.npz (export_foot.py, export_barefoot.py).

How a shoe is made: the leg is available as a distance field (d = distance to the skin, positive outside). Every part is a formula over
that space, for example "between 0.2 and 2.4 mm above the skin and below the edge line". Marching cubes turns it into a mesh.
A new model is a function with @model(...) that hands over its parts with self.part(field, zone). Zones: 0 shoe, 1 heel & sole, 2 straps & laces, 3 metal.
"""

import json, os, pickle, sys
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from scipy.ndimage import (
    distance_transform_edt as edt,
    gaussian_filter as soft,
    gaussian_filter1d as soft1,
    map_coordinates,
)
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

HERE = os.path.dirname(os.path.abspath(__file__))
Z = os.path.join(HERE, '..', 'data', '')
FIG, BODY_COLS = np.load(Z + 'character.npz'), np.load(Z + 'body.npz')
NAMES = json.load(open(Z + 'character.json'))['bones']
NR = {n: i for i, n in enumerate(NAMES)}
SOLE = 0.0028  # thickness of the outsole without a platform


def on(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


class Room:
    """Distance field of the right leg on a grid, plus coordinates along and around the leg"""

    def __init__(self, foot, bottom, top, h, tip=None, kind='is_open'):
        self.h, self.foot = h, foot
        lo, hi = np.array([0.0 if top > 0.5 else 0.085, -0.030, bottom]), np.array([0.262, 0.305, top])
        self.lo = lo
        n = np.ceil((hi - lo) / h).astype(int)
        g = [lo[i] + h * np.arange(n[i]) for i in range(3)]
        self.g = g
        self.n = n
        self.x, self.y, self.z = (q.astype('f4') for q in np.meshgrid(*g, indexing='ij', sparse=True))
        P = []
        for v, t, i, w, m in (
            (FIG[foot + '_v'], FIG[foot + '_t'], FIG[foot + '_i'], FIG[foot + '_w'], lambda z: z < 0.215),
            (BODY_COLS['v'], BODY_COLS['t'], BODY_COLS['i'], BODY_COLS['w'], lambda z: (z > 0.19) & (z < 0.9)),
        ):
            r = (v[t][:, :, 0].min(1) > -0.004) & m(v[t][:, :, 2].max(1))
            arm = np.isin(i[t[:, 0]][:, 0], [NR[q + s] for q in ('uarm', 'larm', 'hand') for s in ('.L', '.R')])
            r &= ~arm
            P.append((v, t[r], i, w))
        tree = [BVHTree.FromPolygons(v.tolist(), t.tolist()) for v, t, _, _ in P]
        inside = np.zeros(n, bool)
        for a, y in enumerate(g[1]):
            for b, z in enumerate(g[2]):
                bv = tree[int(z > 0.205)]
                x = lo[0] - 0.02
                k = []
                for _ in range(24):
                    q = bv.ray_cast((x, y + 1e-5, z + 1e-5), (1, 0, 0), 0.4)
                    if q[0] is None:
                        break
                    x = q[0][0] + 1e-5
                    k.append(x)
                for p, q in zip(k[::2], k[1::2]):
                    inside[max(0, int(np.ceil((p - lo[0]) / h))) : max(0, int(np.floor((q - lo[0]) / h)) + 1), a, b] = (
                        True
                    )
        field = lambda m: (edt(~m) - edt(m)).astype('f4') * h
        d = field(inside)
        self.bare = soft(d, 0.9)
        ra = 0.006 if kind == 'is_open' else 0.014
        zu = np.minimum(d, field(field(d < ra) < -ra))
        self.d = soft(zu, 1.9 if kind == 'is_open' else 2.7)  # closed: no gaps between the toes
        if tip:
            self.d = smin(self.d, tip(self), 0.004 if kind == 'peep' else 0.016)
        # skin for the joint weights
        V, HALF_WIDTH = [], []
        for (v, t, i, w), s in zip(P, (True, False)):
            u = np.unique(t)
            u = u[(v[u, 2] < 0.205) == s]
            m = np.zeros((len(u), len(NAMES)))
            np.put_along_axis(m, i[u].astype(int), w[u], 1)
            V.append(v[u])
            HALF_WIDTH.append(m)
        self.outline = np.minimum(self.d, insole(self)) if foot == 'foot' and not tip and top < 0.5 else self.d
        self.skin, self.weight = np.concatenate(V), np.concatenate(HALF_WIDTH)
        self.tree = cKDTree(self.skin)
        self._axis()
        self._sole()

    def _axis(self):
        k = (
            np.array(
                [
                    (0.155, 0.285, -0.046),
                    (0.158, 0.245, -0.045),
                    (0.166, 0.175, -0.035),
                    (0.169, 0.125, 0.012),
                    (0.170, 0.094, 0.075),
                    (0.166, 0.092, 0.16),
                    (0.152, 0.102, 0.33),
                    (0.139, 0.108, 0.501),
                    (0.118, 0.095, 0.70),
                    (0.097, 0.082, 0.90),
                ]
            )
            if self.foot == 'foot'
            else np.array(
                [
                    (0.170, 0.290, 0.030),
                    (0.170, 0.250, 0.031),
                    (0.170, 0.19, 0.037),
                    (0.169, 0.135, 0.052),
                    (0.169, 0.094, 0.098),
                    (0.166, 0.092, 0.17),
                    (0.152, 0.102, 0.33),
                    (0.139, 0.108, 0.501),
                    (0.118, 0.095, 0.70),
                    (0.097, 0.082, 0.90),
                ]
            )
        )
        t = np.linspace(0, len(k) - 1, 900)
        a = np.stack([np.interp(t, np.arange(len(k)), k[:, i]) for i in range(3)], 1)
        a = np.stack([soft1(a[:, i], 26, mode='nearest') for i in range(3)], 1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
        u = np.gradient(a, axis=0)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        q = np.array([1.0, 0, 0]) - u * u[:, :1]
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        v = np.cross(q, u)
        v *= np.sign(v[:, 1:].sum(1))[:, None] * 1.0
        self.a, self.s, self.sideways, self.front, self.lengthwise = a, s, q, v, u
        self.start = cKDTree(a)

    def lying(self, p):
        """-> distance from the tip of the toes along the leg, sideways offset (positive = outside), forward offset"""
        off = []
        for q in np.array_split(
            p, max(1, len(p) // 60000)
        ):  # softly averaged nearest point of the axis: nothing jumps at the bend of the foot
            n = slice(None, None, 14)
            d = ((q[:, None] - self.a[n][None]) ** 2).sum(2)
            g = np.exp(-(d - d.min(1, keepdims=True)) / (2 * 0.011**2))
            s = (g @ self.s[n]) / g.sum(1)
            i = np.clip(np.searchsorted(self.s, s), 0, len(self.s) - 1)
            r = q - self.a[i]
            off.append(
                np.c_[s + (r * self.lengthwise[i]).sum(1), (r * self.sideways[i]).sum(1), (r * self.front[i]).sum(1)]
            )
        return np.concatenate(off).T

    def meet(self, p, n, w, d=0.003):
        """Where the plane (strap) through p with normal n meets the leg at angle w -> position, surface normal"""
        s0 = self.lying(np.array([p], float))[0][0]
        n = np.array(n, float) / np.linalg.norm(n)
        return min(
            (self.point(s, w, d) for s in np.linspace(s0 - 0.04, s0 + 0.04, 41)), key=lambda q: abs((q[0] - p) @ n)
        )

    def field_lying(self):
        if not hasattr(self, 'V'):
            m = self.d < 0.016
            i = np.argwhere(m)
            p = self.lo + i * self.h
            q = self.lying(p)
            self.V, self.L, self.F = (np.full(self.d.shape, w, 'f4') for w in (9.0, 9.0, -9.0))
            for f, w in zip((self.V, self.L, self.F), q):
                f[m] = w
        return self.V, self.L, self.F

    def _sole(self):
        inn = self.outline < 0
        zs = np.full(self.n[1], np.nan)
        for j in range(self.n[1]):
            q = np.nonzero(inn[:, j].any(0))[0]
            if len(q):
                zs[j] = self.g[2][q[0]] + np.interp(0, [-1, 1], [-0.5, 0.5]) * self.h
        good = np.nonzero(~np.isnan(zs))[0]
        self.y0, self.y1 = self.g[1][good[0]], self.g[1][good[-1]]
        zs = np.interp(self.g[1], self.g[1][good], zs[good])
        # at the back of the heel it goes up again: there the sole stays on the extended line
        raw = zs.copy()
        a = np.searchsorted(self.g[1], self.y0 + 0.020)
        st = (zs[a + 12] - zs[a]) / (self.g[1][a + 12] - self.g[1][a]) * 0.55
        zs[:a] = zs[a] + st * (self.g[1][:a] - self.g[1][a])
        b = np.searchsorted(self.g[1], self.y1 - 0.012)
        zs[b:] = zs[b]
        zs = soft1(zs, 0.004 / self.h)
        self.zs = np.minimum(zs, soft1(raw, 1) + 0.0) if 0 else zs
        self.ground = float(self.zs.min())
        self.top = self.zs.astype('f4')[None, :, None]
        self.cos = (1 / np.sqrt(1 + np.gradient(self.zs, self.h) ** 2)).astype('f4')[None, :, None]
        self.hs = (self.z - self.top) * self.cos
        fp = ((self.outline < 0) & (self.hs < 0.015)).any(2)
        f2 = soft((edt(~fp) - edt(fp)).astype('f4') * self.h, (5.0, 9.0))
        self.fp = smax(f2, (self.y0 + 0.012 - self.y[:, :, 0]).astype('f4'), 0.010)[:, :, None]
        mx = np.array(
            [np.nanmean(np.where(fp[:, j], self.g[0], np.nan)) if fp[:, j].any() else np.nan for j in range(self.n[1])]
        )
        good = ~np.isnan(mx)
        self.mx = soft1(np.interp(self.g[1], self.g[1][good], mx[good]), 0.012 / self.h)

    def swatch(self, f, p, arrange=1):
        return map_coordinates(
            np.broadcast_to(f, self.d.shape), ((p - self.lo) / self.h).T, order=arrange, mode='nearest'
        )

    def point(self, s, w, d=0.0025):
        """Point at distance s, angle w (0 = front, + outside), d above the skin. -> position, normal"""
        i = np.clip(np.searchsorted(self.s, s), 0, len(self.s) - 1)
        r = self.front[i] * np.cos(w) + self.sideways[i] * np.sin(w)
        t = np.linspace(0, 0.11, 220)
        p = self.a[i] + t[:, None] * r
        q = self.swatch(self.d, p)
        k = np.nonzero(q > d)[0]
        k = k[0] if len(k) else -1
        p = p[k]
        e = np.eye(3) * 0.003
        n = np.array([self.swatch(self.d, (p + a)[None])[0] - self.swatch(self.d, (p - a)[None])[0] for a in e])
        return p, n / np.linalg.norm(n)


ROOM = {}


def cap(r, y, center, width, height, end):
    """Cap in front of and above the toes: ellipses with half width and height at the positions y, resting on the sole"""
    i = lambda q: soft1(np.interp(r.g[1], y, q), 0.004 / r.h).astype('f4')[None, :, None]
    b, h, m = i(width), i(height), i(center)
    zm = i(U + [-0.0622] * (len(y) - len(U))) + h * 0.97
    q = np.sqrt(((r.x - m) / b) ** 2 + ((r.z - zm) / h) ** 2)
    return smax((q - 1) * np.minimum(b, h), np.maximum(r.y - end, 0.112 - r.y), 0.006).astype('f4')


Y = [0.110, 0.125, 0.145, 0.165, 0.18]
U = [-0.016, -0.036, -0.0545, -0.0600, -0.0618]  # underside of the foot up to the ball, -.0622 in front of it


def pointed_cap(r):
    return cap(
        r,
        Y + [0.20, 0.215, 0.230, 0.242, 0.252, 0.257],
        [0.1750, 0.1750, 0.1765, 0.1765, 0.1735, 0.1660, 0.1625, 0.160, 0.158, 0.157, 0.157],
        [0.004, 0.034, 0.0425, 0.0432, 0.0400, 0.0330, 0.0268, 0.0198, 0.0132, 0.0072, 0.0035],
        [0.003, 0.013, 0.0180, 0.0172, 0.0152, 0.0134, 0.0120, 0.0102, 0.0084, 0.0062, 0.0042],
        0.2580,
    )


def round_cap(r):
    return cap(
        r,
        Y + [0.20, 0.212, 0.221, 0.227, 0.231, 0.234],
        [0.1750, 0.1750, 0.1765, 0.1768, 0.1750, 0.1705, 0.168, 0.1665, 0.166, 0.166, 0.166],
        [0.004, 0.034, 0.0440, 0.0455, 0.0445, 0.0415, 0.0370, 0.0305, 0.0230, 0.0150, 0.007],
        [0.003, 0.013, 0.0190, 0.0190, 0.0182, 0.0178, 0.0168, 0.0152, 0.0134, 0.0112, 0.009],
        0.2350,
    )


def peep_cap(r):
    """Follows the foot itself, so that the edge of the opening lies on the toes instead of standing off"""
    v = FIG['foot_v']
    v = v[(v[:, 0] > 0) & (v[:, 2] < 0.1)]
    y = np.r_[0.150, 0.160, 0.170, 0.180, np.linspace(0.187, v[:, 1].max() - 0.002, 5)]
    x0, x1, top = np.array(
        [(q[:, 0].min(), q[:, 0].max(), q[:, 2].max()) for q in (v[abs(v[:, 1] - i) < 0.004] for i in y)]
    ).T
    return cap(
        r,
        [0.110, 0.125] + list(y),
        [0.1750, 0.1750] + list((x0 + x1) / 2),
        [0.004, 0.030] + list((x1 - x0) / 2 + 0.0006),
        [0.003, 0.010] + list(np.minimum((top + 0.0622) / 2, 0.0175) + 0.0004),
        float(v[:, 1].max()),
    )


def insole(r):
    return cap(
        r,
        Y + [0.195, 0.203, 0.208, 0.212, 0.2145, 0.216],
        [0.1750, 0.1750, 0.1765, 0.1768, 0.1745, 0.1690, 0.1650, 0.1625, 0.161, 0.161, 0.161],
        [0.004, 0.034, 0.0440, 0.0450, 0.0430, 0.0370, 0.0315, 0.0250, 0.0180, 0.0105, 0.005],
        [0.004] * 11,
        0.2170,
    )  # only the outline of the sole for open shoes


def room(kind='is_open', upper_side=False):
    k = (kind, upper_side)
    if k not in ROOM:
        sp = {'is_open': None, 'peep': peep_cap, 'pointed': pointed_cap, 'round_toe': round_cap, 'flat': None}[kind]
        f = 'barefoot' if kind == 'flat' else 'foot'
        place = os.environ.get('SHOE_STORE')
        file_name = place and os.path.join(
            place, f'space_{kind}_{int(upper_side)}.pkl'
        )  # for quick experiments: keep the spaces in a cache
        if file_name and os.path.exists(file_name):
            ROOM[k] = pickle.load(open(file_name, 'rb'))
        else:
            ROOM[k] = (
                Room(f, 0.125, 0.80, 0.0021, None, kind)
                if upper_side
                else Room(f, -0.150 if f == 'foot' else 0.0, 0.235, 0.0011, sp, kind)
            )
            if file_name:
                ROOM[k].field_lying()
                pickle.dump(ROOM[k], open(file_name, 'wb'), 4)
    return ROOM[k]


MODELS = {}


def model(name, title, kind='is_open', platform=0.0, **style):
    def start(f):
        MODELS[name] = dict(name=name, title=title, kind=kind, platform=platform, add_mesh=f, **style)
        return f

    return start


class Shoe:
    def __init__(self, m):
        self.m = m
        self.r = room(m['kind'])
        self.platform = m['platform']
        self.parts = []
        self.top = None

    # ---- Building blocks (all fields: negative inside)
    def sheet(self, g, a=0.0003, b=0.0024, seam=None, r=None):
        """Upper: a layer from a to b above the skin where g > 0 (g = distance to the edge in metres)"""
        r = r or self.r
        f = smax(np.maximum(a - r.d, r.d - b), -g, 0.0012)
        if r.lo[2] < 0.1 and not self.m['name'].startswith('stocking'):
            f = np.maximum(f, -0.0004 - r.hs)  # ends inside the sole, otherwise its colour shows through from below
        return f

    def strap_plane(self, p, n, width):
        """g of a strap: section with a plane through p, normal n"""
        r = self.r
        n = np.array(n, float)
        n /= np.linalg.norm(n)
        return width / 2 - abs((r.x - p[0]) * n[0] + (r.y - p[1]) * n[1] + (r.z - p[2]) * n[2])

    def heel(
        self,
        top=(0.0190, 0.0230),
        center=(0.0056, 0.0064),
        bottom=(0.0042, 0.0046),
        waist=0.36,
        y_top=0.032,
        y_bottom=0.022,
        squareness=2.0,
    ):
        """Heel from the heel seat down to the floor; half axes (across, along) at the top, at the waist and at the bottom"""
        r = self.r
        j = np.searchsorted(r.g[1], r.y0 + y_top)
        zo = r.zs[j]
        zu = r.ground - SOLE - self.platform
        t = np.clip((zo - r.z) / (zo - zu), -0.25, 1)
        e = np.clip(1 - np.maximum(t, 0) / waist, 0, 1) ** 1.9
        u = np.clip((t - waist) / (1 - waist), 0, 1)
        b, l = (center[i] * (1 - u) + bottom[i] * u + (top[i] - center[i]) * e for i in (0, 1))
        cy = r.y0 + y_bottom + (y_top - y_bottom) * (1 - np.clip(t, 0, 1)) ** 1.3 + (l - center[1]) * 0.35
        cx = r.mx[j]
        q = (np.abs((r.x - cx) / b) ** squareness + np.abs((r.y - cy) / l) ** squareness) ** (1 / squareness)
        f = (q - 1) * np.minimum(b, l)
        return smax(smax(np.maximum(f, zu - r.z), r.hs - 0.0002, 0.002), r.fp - 0.0012, 0.003)

    def sole(self, edge=0.0014, rear=0.112, cap=0.0, slant=0.0):
        """Insole and outsole along the foot line, at the front as a platform down to the floor"""
        r = self.r
        plate = smax(np.maximum(r.hs - 0.0012, -r.hs - SOLE), r.fp - edge, 0.0016)
        if self.platform <= 0.001:
            return plate
        zu = r.ground - SOLE - self.platform
        y = r.y
        front = r.y1 - 0.050
        toe_rise = 0.16 * np.clip(y - front, 0, 1) ** 1 * on(y, front, r.y1) + 0.0
        upper_side = r.z - (r.top + 0.0012)
        wall = r.fp - edge - 0.0008 - slant * np.clip(r.top - r.z, 0, 1)
        there = r.y0 + rear + 0.30 * np.clip(r.top.min() - r.z, -0.02, 1) * 0.5
        block = smax(smax(np.maximum(upper_side, zu + toe_rise - r.z), wall, 0.0022), there - y, 0.005)
        return smin(plate, block, 0.004)

    def tube(self, target, points, radius, n=8, is_open=True):
        """Cord along a smooth line through the points, drawn into the field `target`"""
        k = np.array(points, float)
        r = self.r
        if len(k) > 2:
            t = np.linspace(0, len(k) - 1, n * (len(k) - 1) + 1)
            i = np.clip(t.astype(int), 0, len(k) - 2)
            u = (t - i)[:, None]
            e = np.concatenate([[2 * k[0] - k[1]], k, [2 * k[-1] - k[-2]]])
            a, b, c, d = e[i], e[i + 1], e[i + 2], e[i + 3]
            k = 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u**2 + (3 * b - a - 3 * c + d) * u**3)
        for a, b in zip(k[:-1], k[1:]):
            S, (x, y, z) = self.box(np.minimum(a, b), np.maximum(a, b), radius + 0.004)
            if S is None:
                continue
            u = b - a
            t = np.clip(((x - a[0]) * u[0] + (y - a[1]) * u[1] + (z - a[2]) * u[2]) / max(u @ u, 1e-12), 0, 1)
            f = np.sqrt((x - a[0] - t * u[0]) ** 2 + (y - a[1] - t * u[1]) ** 2 + (z - a[2] - t * u[2]) ** 2) - radius
            target[S] = np.minimum(target[S], f)

    def box(self, lo, hi, edge, r=None):
        r = r or self.r
        a = np.clip(np.floor((lo - edge - r.lo) / r.h).astype(int), 0, r.n)
        b = np.clip(np.ceil((hi + edge - r.lo) / r.h).astype(int) + 1, 0, r.n)
        if (b - a).min() < 2:
            return None, (0, 0, 0)
        S = tuple(slice(i, j) for i, j in zip(a, b))
        return S, (r.x[S[0]], r.y[:, S[1]], r.z[:, :, S[2]])

    def empty(self):
        return np.full(self.r.d.shape, 0.02, 'f4')

    def eyelet(self, target, p, n, size_factor=0.0030, thick=0.0010):
        S, (x, y, z) = self.box(p, p, 0.012)
        if S is None:
            return
        a = (x - p[0]) * n[0] + (y - p[1]) * n[1] + (z - p[2]) * n[2]
        r2 = np.sqrt(np.maximum((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2 - a * a, 0))
        target[S] = np.minimum(target[S], np.sqrt((r2 - size_factor) ** 2 + (a * 0.8) ** 2) - thick)

    def buckle(self, target, p, n, t, long=0.0075, wide=0.0062, thick=0.0013):
        """Frame with a prong; t = direction of the strap"""
        t = t - n * (t @ n)
        t /= np.linalg.norm(t)
        b = np.cross(n, t)
        S, (x, y, z) = self.box(p, p, 0.018)
        if S is None:
            return
        c = lambda u: (x - p[0]) * u[0] + (y - p[1]) * u[1] + (z - p[2]) * u[2]
        T, B, N = c(t), c(b), c(n) - 0.0008
        q0, q1 = abs(T) - long + 0.002, abs(B) - wide + 0.002
        k = np.sqrt(np.maximum(q0, 0) ** 2 + np.maximum(q1, 0) ** 2) + np.minimum(np.maximum(q0, q1), 0) - 0.002
        frame = np.sqrt(k**2 + N**2) - thick
        thorn = np.sqrt((T - np.clip(T, -long, long)) ** 2 + B**2 + (N - 0.0005) ** 2) - 0.0009
        target[S] = np.minimum(target[S], np.minimum(frame, thorn))

    def lacing(
        self, positions, width_, metal, cord, thick=0.0012, hook=False, bow=True, height=0.0026, center=0.0, cross=True
    ):
        """Pairs of eyelets along the front edge, crossed laces in between, a bow on top. width(s) = half the distance of the eyelets (m)"""
        r = self.r
        L, R = [], []
        for s in positions:
            for items, vz in ((L, -1), (R, 1)):
                w = vz * (0.05 if center == 0 else width_(s) / 0.045)
                for _ in range(24):  # look for the angle at which the eyelet has the desired distance from the middle
                    p, n = r.point(s, w + center, height)
                    i = np.searchsorted(r.s, s)
                    l = abs((p - r.a[min(i, len(r.a) - 1)]) @ r.sideways[min(i, len(r.a) - 1)]) if center == 0 else 9.0
                    if l >= width_(s):
                        break
                    w += vz * 0.07
                self.eyelet(metal, p, n, *((0.0036, 0.0017) if r.h > 0.0015 else (0.0030, 0.0010)))
                items.append((p, n))
        away = []
        for i in range(len(L) - 1):
            for a, b in ((L[i], R[i + 1]), (R[i], L[i + 1])):
                m = (a[0] + b[0]) / 2
                q = r.lying(m[None])
                w = np.arctan2(q[1][0], q[2][0])
                m2, _ = r.point(q[0][0], w, height + 0.0016)
                m = m if (m - m2) @ r.front[np.searchsorted(r.s, q[0][0]) - 1] > 0 else m2
                self.tube(
                    cord, [a[0] + a[1] * 0.0004, m + a[1] * (0.0012 if a is L[i] else 0.0), b[0] + b[1] * 0.0004], thick
                )
        self.tube(cord, [L[0][0], (L[0][0] + R[0][0]) / 2 + L[0][1] * 0.001, R[0][0]], thick)
        if bow:
            p = (L[-1][0] + R[-1][0]) / 2
            n = L[-1][1] + R[-1][1]
            n /= np.linalg.norm(n)
            q = np.array([1.0, 0, 0])
            q -= n * (q @ n)
            q /= np.linalg.norm(q)
            u = np.array([0, 0, 1.0])
            p = p + n * 0.003
            self.tube(cord, [L[-1][0], p, R[-1][0]], thick)
            for vz in (-1, 1):
                self.tube(
                    cord,
                    [
                        p,
                        p + q * vz * 0.014 + n * 0.006 + u * 0.004,
                        p + q * vz * 0.028 + n * 0.004 - u * 0.006,
                        p + q * vz * 0.022 + n * 0.004 - u * 0.018,
                        p + q * vz * 0.006 + n * 0.003 - u * 0.003,
                        p,
                    ],
                    thick * 0.92,
                )
                self.tube(
                    cord,
                    [
                        p,
                        p + q * vz * 0.010 + n * 0.005 - u * 0.010,
                        p + q * vz * 0.015 + n * 0.005 - u * 0.032,
                        p + q * vz * 0.012 + n * 0.004 - u * 0.054,
                    ],
                    thick * 0.92,
                )
            self.tube(cord, [p - q * 0.003, p + q * 0.003], thick * 1.9)
        return L, R

    # ---- Hand over the result
    def part(self, f, zone, edge=None, seam=None, share=0.085, lining=0.0, r=None, rigid=False, pattern=None):
        """Extract a mesh from the field f. edge = distance to the cut edge, seam = distance to a seam (for edge and stitching in the light), lining > 0: the inside up to this height gets zone 2"""
        r = r or self.r
        f = np.broadcast_to(f, r.d.shape).astype('f4').copy()
        for a in range(3):
            S = [slice(None)] * 3
            S[a] = [0, -1]
            f[tuple(S)] = np.maximum(f[tuple(S)], 0.001)
        if f.min() > 0:
            print('   empty part', self.m['name'], zone)
            return
        v, t, _, _ = marching_cubes(f, 0.0)
        v = v * r.h + r.lo
        m = bpy.data.meshes.new('x')
        m.from_pydata(v.tolist(), [], t.tolist())
        o = bpy.data.objects.new('x', m)
        bpy.context.scene.collection.objects.link(o)
        x = o.modifiers.new('d', 'DECIMATE')
        x.ratio = share * (0.6 if zone == 1 else 1.0)
        g = bpy.context.evaluated_depsgraph_get()
        g.update()
        e = o.evaluated_get(g).to_mesh()
        e.calc_loop_triangles()
        v = np.array([q.co for q in e.vertices])
        t = np.array([q.vertices for q in e.loop_triangles])
        bpy.data.objects.remove(o)
        bpy.data.meshes.remove(m)
        smooth_shape = soft(f, 0.9)
        p = (v - r.lo) / r.h
        n = np.stack(
            [
                map_coordinates(smooth_shape, (p + a).T, order=1, mode='nearest')
                - map_coordinates(smooth_shape, (p - a).T, order=1, mode='nearest')
                for a in np.eye(3) * 0.8
            ],
            1,
        )
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        k = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        vz = np.sign((k * n[t].sum(1)).sum())
        t = t if vz > 0 else t[:, ::-1]
        d, i = r.tree.query(v, 8, workers=4)
        g = 1 / (d + 0.002) ** 2
        g /= g.sum(1, keepdims=True)
        HALF_WIDTH = (r.weight[i] * g[:, :, None]).sum(1)
        if rigid or zone == 1:
            depth = on(-r.swatch(r.hs, v), -0.004, 0.004)[:, None] if not rigid else 1.0
            hard = np.zeros(len(NAMES))
            hard[NR['foot.R']] = 1
            front = (on(v[:, 1], 0.10, 0.16) * (0.0 if self.platform > 0.012 else 1.0))[:, None]
            HALF_WIDTH = HALF_WIDTH * (1 - depth * (1 - front)) + hard * depth * (1 - front)
        s, l, w = r.lying(v)
        kl = np.full((len(v), 4), 0.02)
        kl[:, 0] = zone
        kl[:, 3] = 0
        if edge is not None:
            kl[:, 1] = r.swatch(edge, v)
        if seam is not None:
            kl[:, 2] = r.swatch(seam, v)
        if lining:
            kl[:, 3] = r.swatch(r.d, v) < lining
        if pattern is not None:
            kl[:, 3] = pattern
        self.parts.append(
            self.seam_open_(
                dict(v=v, n=n, HALF_WIDTH=HALF_WIDTH, kl=kl, uv=np.c_[np.arctan2(l, w) / (2 * np.pi), s], t=t)
            )
        )

    @staticmethod
    def seam_open_(q):
        """at the back the angle jumps from +1/2 to -1/2: duplicate points there"""
        t, u = q['t'], q['uv'][:, 0]
        w = u[t]
        spr = (w.max(1) - w.min(1)) > 0.5
        m = spr[:, None] & (w < 0)
        new, wo = np.unique(t[m], return_inverse=True)
        t = t.copy()
        n = len(u)
        t[m] = n + wo.ravel()
        r = {k: np.concatenate([q[k], q[k][new]]) for k in ('v', 'n', 'HALF_WIDTH', 'kl', 'uv')}
        r['uv'][n:, 0] += 1
        r['t'] = t
        return r

    def done(self):
        q, n = {k: np.concatenate([t[k] for t in self.parts]) for k in ('v', 'n', 'HALF_WIDTH', 'kl', 'uv')}, 0
        T = []
        for t in self.parts:
            T.append(t['t'] + n)
            n += len(t['v'])
        i = np.argsort(-q['HALF_WIDTH'], 1)[:, :4]
        w = np.take_along_axis(q['HALF_WIDTH'], i, 1)
        w /= w.sum(1, keepdims=True)
        m = self.m
        return dict(
            v=(
                np.round(q['v'] * 1e5).astype('i4').astype('i4')
                if q['v'].max() > 0.32
                else np.round(q['v'] * 1e5).astype('i2')
            ),
            n=np.round(q['n'] * 127).astype('i1'),
            i=i.astype('u1'),
            w=np.round(w * 255).astype('u1'),
            kl=q['kl'].astype('f2'),
            uv=q['uv'].astype('f4'),
            t=np.concatenate(T).astype('u2' if n < 65536 else 'u4'),
        )


exec(open(os.path.join(HERE, 'shoe_models.py')).read())


def stockings():
    """Stocking: foot with closed toes (pointed and flat), leg exactly on the skin, plus lacing for the back.
    Which part of it is visible (ankle sock, knee sock, over-knee ...) is cut by shoes.py in the game"""
    off = {}
    for name, kind in (('stocking_heel', 'is_open'), ('stocking_flat', 'flat')):
        s = Shoe(dict(name=name, kind=kind, platform=0.0))
        r = s.r
        s.part(np.maximum(r.d - 0.0016, r.z - 0.206), 0, share=0.2)
        s.parts[-1]['HALF_WIDTH'] = s.parts[-1]['HALF_WIDTH']
        off[name] = s.done()
    r = room('is_open')
    m = BODY_COLS
    t = m['t']
    i, w = m['i'], m['w']
    arm = np.isin(i[t[:, 0]][:, 0], [NR[q + x] for q in ('uarm', 'larm', 'hand') for x in ('.L', '.R')])
    t = t[(m['v'][t][:, :, 0].min(1) > -0.004) & (m['v'][t][:, :, 2].max(1) < 0.90) & ~arm]
    u, z = np.unique(t, return_inverse=True)
    v = m['v'][u].astype(float) + m['n'][u] * 0.0016
    HALF_WIDTH = np.zeros((len(u), len(NAMES)))
    np.put_along_axis(HALF_WIDTH, i[u].astype(int), w[u], 1)
    a, l, f = r.lying(v)
    s = Shoe(dict(name='stocking_leg', kind='is_open', platform=0.0))
    s.parts.append(
        s.seam_open_(
            dict(
                v=v,
                n=m['n'][u].astype(float),
                HALF_WIDTH=HALF_WIDTH,
                kl=np.zeros((len(u), 4)),
                uv=np.c_[np.arctan2(l, f) / (2 * np.pi), a],
                t=z.reshape(-1, 3),
            )
        )
    )
    off['stocking_leg'] = s.done()
    s = Shoe(dict(name='stocking_cord', kind='is_open', platform=0.0))
    s.r = r = room('is_open', True)
    a0, a1 = (r.lying(np.array([p]))[0][0] for p in ((0.152, 0.06, 0.375), (0.120, 0.03, 0.655)))
    m, c = s.empty(), s.empty()
    s.lacing(
        np.linspace(a0, a1, 11),
        lambda q: 0.006 + 0.018 * np.sqrt(np.clip((q - a0) / 0.09, 0, 1)),
        m,
        c,
        0.0013,
        height=0.0024,
        center=np.pi,
    )
    s.part(m, 3, share=0.4)
    s.part(c, 2, share=0.4)
    off['stocking_cord'] = s.done()
    return off


def build(n):
    s = Shoe(MODELS[n])
    s.m['add_mesh'](s)
    return n, s.done()


if __name__ == '__main__':
    from multiprocessing import get_context

    settings = sys.argv[1:] or list(MODELS)
    off = Z + 'shoes.npz'
    old = dict(np.load(off)) if os.path.exists(off) else {}
    if 'stockings' in settings or not sys.argv[1:]:
        settings = [n for n in settings if n != 'stockings']
        for n, q in stockings().items():
            old = {a: b for a, b in old.items() if not a.startswith(n + '.')}
            old.update({n + '.' + a: b for a, b in q.items()})
            print(n, len(q['v']), 'Dots')
    for a in sorted({MODELS[n]['kind'] for n in settings}):
        room(a)
    with get_context('fork').Pool(3, maxtasksperchild=1) as p:
        for n, q in p.imap_unordered(build, settings, 1):
            old = {a: b for a, b in old.items() if not a.startswith(n + '.')}
            old.update({n + '.' + a: b for a, b in q.items()})
            print(n, len(q['v']), 'Dots', len(q['t']), 'triangles', flush=True)
    np.savez_compressed(off, **old)
    print('%.1f MB' % (os.path.getsize(off) / 1e6))
