"""Outfits: sewing patterns on the body mesh.

Every garment is a shell made of the body mesh itself (same points, same joint weights), so nothing can poke through.
The cut is a distance in metres at every point: > 0 is fabric, < 0 is open. Measurements in the rest pose: x right, y forward, z up.
"""

import numpy as np

ZONES = 4
VERSION = 'cut_4_0a'  # count up with every change to the cuts: then everything is sewn again
BRIEFS, SHEER_OUTFIT = 100, 18  # outfit number of the briefs below; outfit with sheer side panels
MATERIAL = {  # name: (roughness, metal, clear coat, grain, glow); a grain below 0 selects a pattern: -1 ribs, -2 jeans, -3 lace, -4 rhinestones, -5 plaid, -6 sequins
    'Matte': (0.95, 0, 0, 0, 0),
    'Fabric': (0.95, 0, 0, 0.12, 0),
    'Silk': (0.42, 0.25, 0, 0, 0),
    'Leather': (0.45, 0, 0.35, 1, 0),
    'Patent': (0.25, 0, 1, 0, 0),
    'Metallic': (0.3, 1, 0.15, 0, 0),
    'Glowing': (0.8, 0, 0, 0, 1),
    'Glitter': (0.22, 0.55, 0.5, 2.4, 0),
    'Ribbed': (0.9, 0, 0, -1, 0),
    'Jeans': (1.0, 0, 0, -2, 0),
    'Lace': (0.8, 0, 0, -3, 0),
    'Rhinestones': (0.6, 0, 0, -4, 0),
    'Plaid': (0.95, 0, 0, -5, 0),
    'Sequins': (0.5, 0, 0, -6, 0),
}
S, GREY = (0.022, 0.023, 0.027), (0.045, 0.047, 0.053)  # black, dark grey
# name, names of the zones (main, second, accent, shoes), colours, materials
OUTFITS = [
    dict(
        name='Runner',
        zones=('Suit', 'Sides & gloves', 'Stripes', 'High heels'),
        colors=[(0.015, 0.21, 0.26), (0.018, 0.020, 0.026), (1, 0.26, 0.04), (0.10, 0.104, 0.112)],
        materials=['Matte', 'Matte', 'Glowing', 'Matte'],
    ),
    dict(
        name='Cutout Body',
        shoe='ankle_boot',
        stocking=4,
        zones=('Body', 'Arm warmers', 'Hem', 'Ankle boots'),
        colors=[S, S, GREY, S],
        materials=['Silk', 'Patent', 'Leather', 'Leather'],
    ),
    dict(
        name='Leather Set',
        shaft_to=0.36,
        zones=('Top', 'Flared pants', 'Seams', 'High heels'),
        colors=[S, S, GREY, S],
        materials=['Leather', 'Leather', 'Leather', 'Leather'],
    ),
    dict(
        name='Patent Dress',
        skirt=0.655,
        zones=('Dress', 'Side panels', 'Zipper', 'High heels'),
        colors=[S, S, (0.55, 0.56, 0.6), S],
        materials=['Patent', 'Patent', 'Metallic', 'Patent'],
    ),
    dict(
        name='Catsuit',
        foot=True,
        zones=('Suit', 'Corsage', 'Piping', 'High heels'),
        colors=[S, S, GREY, S],
        materials=['Matte', 'Fabric', 'Patent', 'Matte'],
    ),
    dict(
        name='Halter Dress',
        skirt=0.665,
        zones=('Top', 'Ruched skirt', 'Hems', 'High heels'),
        colors=[(0.030, 0.031, 0.035), (0.030, 0.031, 0.035), (0.034, 0.035, 0.040), S],
        materials=['Fabric', 'Fabric', 'Fabric', 'Leather'],
    ),
    dict(
        name='Sports Bikini',
        zones=('Top', 'Bottoms', 'Hems', None),
        colors=[(0.006, 0.20, 0.24), (0.006, 0.20, 0.24), S, S],
        materials=['Matte', 'Matte', 'Matte', 'Matte'],
        barefoot=True,
    ),
    dict(
        name='Bikini',
        zones=('Top', 'Bottoms', 'Ties', None),
        colors=[(0.36, 0.012, 0.05), (0.36, 0.012, 0.05), S, S],
        materials=['Matte', 'Matte', 'Matte', 'Leather'],
        barefoot=True,
    ),
    dict(
        name='Strappy Body',
        shoe='mule',
        zones=('Cups & bottoms', 'Ties', 'Seams', 'High heels'),
        colors=[(0.004, 0.028, 0.42), (0.005, 0.040, 0.56), (0.02, 0.09, 0.70), S],
        materials=['Silk', 'Silk', 'Matte', 'Leather'],
    ),
    dict(
        name='Patent Set',
        shoe='maryjane',
        zones=('Patent', 'Chains & rings', 'Straps', 'High heels'),
        colors=[S, (0.72, 0.74, 0.78), (0.008, 0.008, 0.010), S],
        materials=['Patent', 'Metallic', 'Matte', 'Patent'],
    ),
    dict(
        name='Latex Body',
        zones=('Latex', 'Flowers', 'Seams & straps', 'High heels'),
        colors=[(0.27, 0.085, 0.40), (0.80, 0.10, 0.42), (0.11, 0.03, 0.19), (0.27, 0.085, 0.40)],
        materials=['Patent', 'Matte', 'Matte', 'Patent'],
    ),
    dict(
        name='Rhinestone Set',
        shoe='strappy',
        zones=('Top', 'Bottoms', 'Rhinestone bands', 'High heels'),
        colors=[(0.80, 0.80, 0.86), (0.80, 0.80, 0.84), (0.80, 0.80, 0.86), (0.80, 0.80, 0.86)],
        materials=['Rhinestones', 'Matte', 'Rhinestones', 'Glitter'],
    ),
    dict(
        name='White Mini Dress',
        skirt=0.735,
        zones=('Dress', None, 'Hems', 'High heels'),
        colors=[(0.80, 0.80, 0.82), (0.80, 0.80, 0.82), (0.72, 0.72, 0.75), (0.80, 0.80, 0.82)],
        materials=['Matte', 'Matte', 'Matte', 'Leather'],
    ),
    dict(
        name='Ribbed Bikini',
        tightness_to=0.85,
        zones=('Top', 'Bottoms', 'Underwire & ties', None),
        colors=[(0.80, 0.80, 0.82), (0.80, 0.80, 0.82), (0.74, 0.74, 0.77), S],
        materials=['Ribbed', 'Ribbed', 'Matte', 'Leather'],
        barefoot=True,
    ),
    dict(
        name='Top & Jeans',
        pants=0.212,
        shoe='platform',
        zones=('Top', 'Jeans', 'Lace', 'High heels & hooks'),
        colors=[(0.012, 0.012, 0.014), (0.085, 0.135, 0.205), (0.020, 0.020, 0.024), (0.30, 0.31, 0.34)],
        materials=['Fabric', 'Jeans', 'Lace', 'Metallic'],
    ),
    dict(
        name='Plaid Shirt',
        pants=0.212,
        zones=('Shirt', 'Jeans', 'Collar & knot', 'High heels'),
        colors=[(0.026, 0.030, 0.125), (0.018, 0.036, 0.085), (0.050, 0.050, 0.20), S],
        materials=['Plaid', 'Jeans', 'Plaid', 'Leather'],
    ),
    dict(
        name='Lace Bikini',
        zones=('Bikini', 'Lace', 'Bows & edges', None),
        colors=[(0.78, 0.30, 0.56), (0.010, 0.009, 0.012), (0.012, 0.010, 0.014), S],
        materials=['Matte', 'Lace', 'Matte', 'Leather'],
        barefoot=True,
    ),
    dict(
        name='Sequin Top',
        pants=0.212,
        tightness_to=0.55,
        zones=('Corsage', 'Jeans', 'Seams & edges', 'High heels'),
        colors=[(0.46, 0.006, 0.028), (0.020, 0.021, 0.025), (0.20, 0.005, 0.015), S],
        materials=['Sequins', 'Jeans', 'Matte', 'Patent'],
    ),
    dict(
        name='Corset Dress',
        zones=('Centre & cups', 'Side panels', 'Seams & hem', 'High heels'),
        colors=[(0.74, 0.74, 0.78), (0.36, 0.32, 0.33), (0.66, 0.66, 0.70), (0.62, 0.62, 0.66)],
        materials=['Matte', 'Fabric', 'Matte', 'Patent'],
        skirt=0.735,
    ),
    dict(
        name='Chain Set',
        tightness_to=0.8,
        zones=('Set & Sleeve', 'Silver & Chains', 'Straps & Choker', None),
        colors=[(0.52, 0.008, 0.020), (0.76, 0.77, 0.83), (0.40, 0.006, 0.014), S],
        materials=['Metallic', 'Metallic', 'Patent', 'Leather'],
        barefoot=True,
    ),
]
YM = 0.085  # centre of the body in y


def _ease_in(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _and(*a):
    return np.minimum.reduce(np.broadcast_arrays(*a))


def _or(*a):
    return np.maximum.reduce(np.broadcast_arrays(*a))


class Tailor:
    def __init__(self, k, heads, names):
        self.done, self.lines, self.stuck = {}, {}, None
        self.v, self.t = k['v'].astype(float), k['t']
        self.i, self.w = k['i'], k['w']
        self.heads, self.index = heads, {n: i for i, n in enumerate(names)}
        # merge the duplicate points at the texture seams again
        _, first, self.zu = np.unique(np.round(self.v, 5), axis=0, return_index=True, return_inverse=True)
        self.zu = self.zu.ravel()
        self.p = self.v[first]
        self.d = self.zu[self.t]
        self.d = self.d[
            (self.d[:, 0] != self.d[:, 1]) & (self.d[:, 1] != self.d[:, 2]) & (self.d[:, 0] != self.d[:, 2])
        ]
        # without head and hands but twice as fine: clean cut edges
        ai, aw = self.i[first], self.w[first]
        without = ((np.isin(ai, [self.index['hand.L'], self.index['hand.R']]) * aw).sum(1) > 0.97) | (
            self.p[:, 2] > 1.53
        )
        d = self.d[~without[self.d].any(1)]
        e = np.sort(np.concatenate([d[:, [0, 1]], d[:, [1, 2]], d[:, [2, 0]]]), 1)
        e, z = np.unique(e, axis=0, return_inverse=True)
        n0 = len(self.p)
        m = z.ravel().reshape(3, -1) + n0
        self.p = np.concatenate([self.p, self.p[e].mean(1)])
        self.d = np.concatenate(
            [np.c_[d[:, 0], m[0], m[2]], np.c_[d[:, 1], m[1], m[0]], np.c_[d[:, 2], m[2], m[1]], m.T]
        )
        self.n0 = n0
        full = np.zeros((n0, len(names)))
        np.put_along_axis(full, ai.astype(int), aw, 1)
        wm = full[e].mean(1)
        im = np.argsort(-wm, 1)[:, :4]
        wm = np.take_along_axis(wm, im, 1)
        self.ai, self.aw = np.concatenate([ai, im]), np.concatenate([aw, wm / wm.sum(1, keepdims=True)])
        k2 = np.concatenate([self.d[:, [0, 1]], self.d[:, [1, 2]], self.d[:, [2, 0]]])
        k2 = np.unique(np.sort(k2, 1), axis=0)
        self.a, self.b = np.r_[k2[:, 0], k2[:, 1]], np.r_[k2[:, 1], k2[:, 0]]
        self.grad = np.maximum(np.bincount(self.a, minlength=len(self.p)), 1)
        self.pn = self.normals(self.p)
        self.skin = self.p
        share = lambda *b: (np.isin(self.ai, [self.index[x + s] for x in b for s in ('.L', '.R')]) * self.aw).sum(1)
        self.arm = share('uarm', 'larm', 'hand')
        self.hand = share('hand')
        lose = np.bincount(self.a, minlength=len(self.p)) == 0
        for _ in range(14):
            self.arm = np.where(
                lose, self.arm, self.arm * 0.4 + 0.6 * np.bincount(self.a, self.arm[self.b], len(self.arm)) / self.grad
            )  # smooth armholes
        x, y, z = self.p.T
        self.ax = abs(x)
        self.skin_arm = self.arm
        # distance along the arm from the shoulder
        g = [heads[self.index[n + '.R']] for n in ('uarm', 'larm', 'hand')]
        q = np.c_[self.ax, y, z]
        best = np.full(len(q), 9.0)
        self.away = np.zeros(len(q))
        s0 = 0
        for n, (a, b) in enumerate(zip(g, g[1:] + [g[2] + (g[2] - g[1])])):
            u = b - a
            l = np.linalg.norm(u)
            t = (q - a) @ u / l**2
            t = np.clip(t, None if n == 0 else 0, None if n == 2 else 1)
            e = np.linalg.norm(q - a - t[:, None] * u, axis=1)
            s = e < best
            best[s] = e[s]
            self.away[s] = s0 + t[s] * l
            s0 += l
        self.wrist = np.linalg.norm(g[1] - g[0]) + np.linalg.norm(g[2] - g[1])
        zz = [heads[self.index[n + '.R']] for n in ('foot', 'shin', 'thigh')]
        self.bx = np.interp(z, [q[2] for q in zz], [abs(q[0]) for q in zz])
        self.by = np.interp(z, [q[2] for q in zz], [q[1] for q in zz])

    def normals(self, p, d=None):
        d = self.d if d is None else d
        n = np.zeros_like(p)
        f = np.cross(p[d[:, 1]] - p[d[:, 0]], p[d[:, 2]] - p[d[:, 0]])
        for c in range(3):
            np.add.at(n, d[:, c], f)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def _stretch(self, intensity):
        """Fabric stretches: smooths the shell (strength = passes per point) but always stays outside the skin."""
        p = self.p + self.pn * 0.0035
        for r in range(int(intensity.max())):
            m = np.stack([np.bincount(self.a, p[self.b, c], len(p)) for c in range(3)], 1) / self.grad[:, None]
            s = np.clip(intensity - r, 0, 1)[:, None] * 0.6
            p = p * (1 - s) + m * s
            t = ((p - self.p) * self.pn).sum(1)
            p += self.pn * np.clip(0.0035 - t, 0, None)[:, None]
        return p

    def _cups(self, q):
        """light normals of the shell; over the breast tip the fabric is stretched smooth and shows no outline"""
        n = self._calm(self.normals(q))
        soft = self._calm(n, 260)
        x, y, z = self.p.T
        w = np.zeros(len(n))
        for s in (-1, 1):
            m = np.nonzero(
                (z > 1.20) & (z < 1.31) & (y > YM) & (self.arm < 0.3) & (np.sign(x) == s) & (self.ax > 0.04)
            )[0]
            w = np.maximum(w, _ease_in(np.linalg.norm(self.p - self.p[m[y[m].argmax()]], axis=1), 0.046, 0.018))
        n = n * (1 - w[:, None]) + soft * w[:, None]
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    def _calm(self, n, factor=18):
        """calmed surface: stretched fabric reflects evenly"""
        for _ in range(factor):
            n = (
                n * 0.4
                + 0.6 * np.stack([np.bincount(self.a, n[self.b, c], len(n)) for c in range(3)], 1) / self.grad[:, None]
            )
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    # ---- Cuts: return fabric, zone 2, accent, extra (>0 folds, <0 boot shaft)
    def _parts(self):
        x, y, z = self.p.T
        ax = self.ax
        front_side = _ease_in(y, 0.06, 0.11)
        torso = 0.5 - self.arm
        sleeveless = lambda pz, px: _and(np.interp(z, pz, px) - ax, (0.35 - self.arm) * 0.1)
        return x, y, z, ax, front_side, torso, sleeveless

    def _armhole(self, shoulder, low=0.14):
        """Armhole as one smooth curve: shoulder = width on top of the shoulder"""
        t = np.clip((1.45 - self.p[:, 2]) / 0.17, 0, None)
        a = shoulder + low * t**2.2 - self.ax
        b = (0.42 - self.arm) * 0.12
        h = np.maximum(0.030 - abs(a - b), 0) / 0.030
        return np.minimum(a, b) - h * h * 0.0075

    def _strap(self, name, points, wide, end=None):
        """Narrow strap along a line on the skin (right half, gets mirrored). width = half width at the start, end = at the end"""
        if name not in self.lines:
            k = np.array(points, float)
            t = np.linspace(0, len(k) - 1, 8 * (len(k) - 1) + 1)
            i = np.clip(t.astype(int), 0, len(k) - 2)
            u = (t - i)[:, None]
            e = np.concatenate([[2 * k[0] - k[1]], k, [2 * k[-1] - k[-2]]])
            a, b, c, d = e[i], e[i + 1], e[i + 2], e[i + 3]
            q = 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u**2 + (3 * b - a - 3 * c + d) * u**3)
            h = self.skin[self.skin_arm < 0.5]
            h = h[h[:, 2] > 1.1]
            h = h[h[:, 0] > -0.01]
            q = h[np.argmin(((q[:, None] - h[None]) ** 2).sum(2), 1)]
            for _ in range(5):
                q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
            self.lines[name] = q
        q = self.lines[name]
        r = np.full(len(self.p), -1.0)
        near = np.nonzero(self.p[:, 2] > q[:, 2].min() - 0.03)[0]
        p = np.c_[self.ax, self.p[:, 1:]][near]
        n = self.pn[near] * np.c_[np.where(self.p[near, 0] < 0, -1.0, 1.0), np.ones((len(near), 2))]
        a, u = q[:-1], np.diff(q, axis=0)
        w = p[:, None] - a
        t = np.clip((w * u).sum(2) / np.maximum((u * u).sum(1), 1e-12), 0, 1)
        d = w - t[..., None] * u
        h = (d * n[:, None]).sum(2)
        d2 = (d * d).sum(2) - 0.85 * h * h * (abs(h) < 0.012)
        j = d2.argmin(1)
        z = np.arange(len(near))
        away = (j + t[z, j]) / len(u)
        r[near] = wide + ((end or wide) - wide) * away - np.sqrt(np.maximum(d2[z, j], 0))
        return r

    NAPE = [
        (0.060, 0.075, 1.462),
        (0.048, 0.055, 1.478),
        (0.026, 0.046, 1.488),
        (0.0, 0.044, 1.491),
    ]  # from the bend of the shoulder around the neck to the nape

    def cutout_body(self):
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        empty = np.full(len(x), -1.0)
        upper = _and(self._armhole(0.090), 1.505 - 0.20 * (y - 0.045) - z)
        self.stuck = np.where(z > 1.43, 4, 99)
        drops = (
            np.where(
                y > YM, 1 - np.hypot(ax / (0.034 * np.clip(1 - (z - 1.283) * 5, 0.4, 1.10)), (z - 1.283) / 0.056), -1
            )
            * 0.035
        )
        body = _and(upper, -drops, self._briefs(front_side, 9.0, 1.004), (0.3 - self.arm) * 0.2)
        cuff = _and(self.away - 0.235, self.wrist + 0.062 - self.away, (self.arm - 0.5) * 0.2)
        accent = _and(0.0045 - abs(drops), body + 0.002)
        return (
            _or(body, cuff),
            cuff,
            accent,
            np.ones(len(x)),
            10 + 34 * _and(_ease_in(z, 1.16, 1.22), 1 - _ease_in(z, 1.36, 1.42)) * front_side,
        )

    def leather_set(self):
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        outer = sleeveless([1.27, 1.33, 1.39, 1.45], [0.30, 0.150, 0.118, 0.102])
        v = 0.006 + (z - 1.25) * 0.56
        vv = _or((ax - v) * 0.88, 1.25 - z)
        hh = _or(ax - 0.084, 1.30 - z)
        g = _ease_in(y, 0.05, 0.12)
        inside = vv * g + hh * (1 - g)
        top = _and(outer, inside, z - 1.135, 1.47 - z)
        pants = _and(1.055 - z, (0.3 - self.arm) * 0.2, z - 0.40)
        seam = _or(
            _and(0.0035 - abs(ax - self.bx), z - 0.06, 0.92 - z, abs(y - self.by) - 0.02),
            0.0035 - abs(z - 1.195) - (y < YM) - np.clip(ax - 0.10, 0, 1),
            0.009 - (1.055 - z) - 9 * (z > 1.06),
        )
        hem = _and(0.006 - top, top)
        return (
            _or(top, pants),
            pants,
            _or(_and(seam, _or(top, pants)), hem),
            np.ones(len(x)),
            10 + 16 * _ease_in(z, 1.14, 1.2) * front_side,
        )

    def patent_dress(self):
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        self.stuck = np.where(z > 1.43, 3, 99)
        set_clothing = _and(self._armhole(0.100), 1.505 - 0.24 * (y - 0.045) - z, z - 0.715, (0.3 - self.arm) * 0.2)
        seam = _and(
            0.0022 - abs(ax - np.interp(z, [0.7, 0.95, 1.1, 1.25, 1.38], [0.11, 0.105, 0.075, 0.085, 0.10])),
            set_clothing,
        )
        zip_ = _and(0.0055 - ax, y - YM, set_clothing + 0.01)
        hem = _and(0.004 - set_clothing, set_clothing)
        side = _and(ax - np.interp(z, [0.7, 0.95, 1.1, 1.25, 1.38], [0.11, 0.105, 0.075, 0.085, 0.10]), set_clothing)
        return (
            set_clothing,
            side,
            _or(zip_, seam * 0 - 1, hem * 0 - 1),
            np.ones(len(x)),
            14 + 60 * _and(_ease_in(z, 1.12, 1.2), 1 - _ease_in(z, 1.38, 1.44)) * front_side,
        )

    def catsuit(self):
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        off = np.where(y > YM, np.minimum(0.004 + (z - 1.225) * 0.33 - ax, (z - 1.225) * 1.0), -1.0)
        suit = _and(1.462 - z, -off, _or(self.wrist + 0.035 - self.away, 0.5 - self.arm))
        seam_x = np.interp(z, [0.80, 0.92, 1.03, 1.12, 1.215], [0.150, 0.125, 0.072, 0.068, 0.095])
        corsage = _and(seam_x - ax, 1.195 + 0.25 * np.clip(ax - 0.03, 0, 0.07) - z, z - (0.83 + ax * 0.9), y - YM)
        line = lambda d, b=0.0028: b - abs(d)
        bends = _and(
            line(
                z
                - (
                    1.196
                    - 0.9 * np.clip(0.075 - ax, 0, 1) * 0
                    - 0.030 * np.cos(np.clip((ax - 0.075) / 0.07, -1, 1) * 1.57)
                )
            ),
            y - YM,
            0.148 - ax,
        )
        seam = _and(line(ax - seam_x), 1.19 - z, z - 0.83, y - YM)
        hip = _and(line((z - (0.83 + ax * 0.9)) * 0.75), y - YM, ax - 0.03, 0.15 - ax)
        leg = _and(line(y - self.by - 0.004, 0.004), ax - self.bx, z - 0.10, 0.86 - z)
        arm = _and(
            line(y - np.interp(self.away, [0, 0.27, 0.5], [0.087, 0.093, 0.23]), 0.004),
            self.away - 0.05,
            (self.arm - 0.5),
            np.where(z > 1.0, 1, 1),
        )
        pull = _and(0.0045 - ax, y - YM, 1.225 - z, z - 0.86)
        edge = _and(0.006 + off, -off, z - 1.215)
        return (
            suit,
            corsage,
            _and(_or(bends, seam, hip, leg, arm, pull, edge), suit),
            np.ones(len(x)),
            np.full(len(x), 11.0),
        )

    def halter_dress(self):
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        # two crossed panels at the front, only a choker and a narrow bridge at the back
        outer = np.interp(z, [1.24, 1.29, 1.35, 1.42, 1.46], [0.30, 0.145, 0.088, 0.062, 0.070]) - ax
        hole = (1 - np.hypot(ax / 0.032, (z - 1.290) / 0.052)) * 0.024
        bottom = z - (1.150 - 0.040 * _ease_in(ax, 0.09, 0.14))
        front = _and(outer, bottom, -hole, 1.468 - z, (y - YM) * 0.7 + 0.01)
        band = _and(z - 1.438, 1.468 - z, 0.1 - ax)
        strap = _and(z - 1.165, 1.215 - z, YM + 0.02 - y)
        side = _and(ax - np.interp(z, [1.08, 1.13, 1.19], [0.085, 0.105, 0.10]), 1.2 - z, z - 1.05)
        upper = _and(_or(front, band, strap, side), (0.3 - self.arm) * 0.2)
        skirt = _and(1.085 + 0.012 * front_side - z, z - 0.690, (0.3 - self.arm) * 0.2)
        everything = _or(upper, skirt)
        cross = _and(0.0028 - abs(x * 0.8 - (z - 1.40) * 0.45), y - YM, z - 1.385, front)
        accent = _or(_and(0.005 - upper, upper, skirt * -1 + 0.005), cross)
        self.only_top = _or(
            upper, _and(skirt, 1.05 - z)
        )  # the skirt is a mesh of its own (_ruched_skirt), with short pants in its colour below
        return (
            everything,
            skirt,
            accent,
            1.0 + _ease_in(ax, 0.075, 0.012) * _ease_in(abs(z - 1.225), 0.060, 0.025) * (y > YM),
            12 + 40 * _and(_ease_in(z, 1.17, 1.22), 1 - _ease_in(z, 1.31, 1.36)) * front_side,
        )

    def _leg_line(self, front_side, side):
        """Leg opening exactly in the groin: from the crotch (z = .82) along the groin fold to the height `side` at the hip; below the buttocks at the back"""
        ax = self.ax
        return np.interp(
            ax, [0.010, 0.024, 0.045, 0.08, 0.12, 0.165], [0.798, 0.812, 0.840, 0.884, 0.934, side]
        ) * front_side + np.interp(
            ax, [0.010, 0.024, 0.06, 0.10, 0.135, 0.165], [0.798, 0.806, 0.814, 0.846, 0.905, side]
        ) * (
            1 - front_side
        )

    def _briefs(self, front_side, waistband, side):
        """Briefs that end exactly in the groin fold (where the leg bends away from the torso when running) and curve over the buttocks at the back.
        waistband = height at the front centre, side = leg opening at the hip"""
        z, ax = self.p[:, 2], self.ax
        rise = waistband + 0.034 * _ease_in(ax, 0.02, 0.16) + 0.034 * (1 - front_side) * (1 - _ease_in(ax, 0.06, 0.16))
        groin = np.interp(
            ax,
            [0.010, 0.022, 0.035, 0.050, 0.070, 0.090, 0.120, 0.165],
            [0.800, 0.817, 0.846, 0.874, 0.902, 0.927, 0.956, side],
        )
        bends = np.interp(
            ax, [0.010, 0.024, 0.050, 0.080, 0.110, 0.140, 0.165], [0.800, 0.808, 0.822, 0.848, 0.886, 0.932, side]
        )
        return _and((z - groin * front_side - bends * (1 - front_side)) * 0.72, rise - z, (0.3 - self.arm) * 0.2)

    def sport_bikini(self):
        """bustier with a round neckline and narrow straps crossed at the back"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        g = _ease_in(y, 0.05, 0.12)
        cup = _and(
            np.interp(z, [1.26, 1.285, 1.31, 1.345, 1.45], [0.30, 0.165, 0.126, 0.1000, 0.0865]) - ax,
            (0.35 - self.arm) * 0.1,
            (1.292 + 5.5 * np.clip(ax - 0.012, 0, 0.10) ** 2 * 1.6) * g + 1.205 * (1 - g) - z,
            z - 1.152,
        )
        t_front = _and(0.0085 - abs(ax - np.interp(z, [1.30, 1.45], [0.098, 0.078])), z - 1.29, y - 0.06)
        t_rear = _and(
            0.0085 - abs(ax - np.interp(z, [1.19, 1.45], [0.012, 0.080])) * 0.93, z - 1.185, 1.475 - z, 0.075 - y
        )
        straps = _and(_or(t_front, t_rear), (0.45 - self.arm) * 0.2)
        pants = self._briefs(front_side, 0.950, 0.962)
        everything = _or(cup, straps, pants)
        hem = _and(0.005 - _or(cup, pants), _or(cup, pants) + 0.004)
        return (
            everything,
            pants,
            _or(hem, _and(straps, 0.001 - cup)),
            np.ones(len(x)),
            14
            + 66 * _and(_ease_in(z, 1.13, 1.2), 1 - _ease_in(z, 1.36, 1.42)) * front_side
            + 40 * (1 - _ease_in(ax, 0.05, 0.09)) * (1 - _ease_in(z, 0.90, 0.96)),
        )

    def bikini(self):
        """Triangle top with a narrow neck strap and back band; bottoms with ties at the hip"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        center = np.interp(z, [1.16, 1.36, 1.45], [0.084, 0.078, 0.062])
        half = np.interp(z, [1.158, 1.19, 1.25, 1.31, 1.355], [0.070, 0.069, 0.058, 0.030, 0.005])
        triangle = _and((half - abs(ax - center)) * 0.85, z - 1.158, (y - YM) * 0.7 + 0.012, 1.37 - z)
        band = _or(
            self._strap(
                'bikini', [(0.079, 0.17, 1.340), (0.074, 0.14, 1.390), (0.067, 0.115, 1.435)] + self.NAPE, 0.0050
            ),
            _and(0.0050 - abs(z - 1.166), (0.4 - self.arm) * 0.2),
        )
        pants = self._briefs(front_side, 0.934, 0.990)
        hip = _and(0.0060 - abs(z - np.interp(ax, [0.10, 0.165], [0.952, 0.968])), ax - 0.100, (0.3 - self.arm) * 0.2)
        everything = _or(triangle, band, pants, hip)
        inside = _or(triangle, pants)
        return (
            everything,
            pants,
            _or(_and(_or(band, hip), 0.001 - inside), _and(0.0032 - inside, inside + 0.003)),
            np.ones(len(x)),
            14
            + 66 * _and(_ease_in(z, 1.13, 1.2), 1 - _ease_in(z, 1.36, 1.42)) * front_side
            + 40 * (1 - _ease_in(ax, 0.05, 0.09)) * (1 - _ease_in(z, 0.90, 0.96)),
        )

    def _smooth_shape(self, front_side):
        z, ax = self.p[:, 2], self.ax
        return (
            14
            + 66 * _and(_ease_in(z, 1.13, 1.2), 1 - _ease_in(z, 1.33, 1.39)) * front_side
            + 40 * (1 - _ease_in(ax, 0.05, 0.09)) * (1 - _ease_in(z, 0.90, 0.96))
        )

    def _cup(self, inside, outer):
        """Closed cups with a curved upper edge: height in the middle and at the strap; a narrow band at the back"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        g = _ease_in(y, 0.05, 0.12)
        edge = (
            inside
            + (outer - inside) * np.sin(np.clip(ax / 0.115, 0, 1) * np.pi / 2)
            - 1.1 * np.clip(ax - 0.115, 0, 0.2)
        )
        return _and((edge * g + 1.180 * (1 - g) - z) * 0.85, z - 1.143, (0.36 - self.arm) * 0.2)

    def strappy_body(self):
        """choker, wide straps to the cups, crossed bands over the bare belly, briefs with a V-neckline"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        v = (y - YM) * 0.7 + 0.012
        center = np.interp(z, [1.15, 1.30, 1.44], [0.087, 0.083, 0.052])
        half = np.interp(
            z, [1.145, 1.17, 1.22, 1.27, 1.315, 1.35, 1.45], [0.076, 0.078, 0.074, 0.059, 0.033, 0.0175, 0.0175]
        )
        cup = _and((half - abs(ax - center)) * 0.85, z - 1.146, 1.455 - z, v)
        neck = _and(z - 1.436, 1.474 - z, 0.11 - ax)
        outer = _and(0.0060 - abs(ax - np.interp(z, [1.26, 1.445], [0.140, 0.078])) * 0.9, z - 1.25, 1.45 - z, v)
        underbust = _and(0.013 - abs(z - 1.152), (0.4 - self.arm) * 0.2)
        slant = _and(
            0.0165 - np.minimum(abs(z - 1.078 - 0.46 * x), abs(z - 1.078 + 0.46 * x)) * 0.9, v, (0.4 - self.arm) * 0.2
        )
        waist = _and(0.0165 - abs(z - 1.010), 0.012 - v, (0.3 - self.arm) * 0.2)
        pants = _and(
            self._briefs(front_side, 1.10, 1.004),
            1.018 - z,
            np.maximum((ax - 0.42 * (z - 0.938)) * 0.9, 0.02 - v),
            (0.3 - self.arm) * 0.2,
        )
        band = _or(neck, _and(cup, 0.0175 - abs(ax - center)), outer, underbust, slant, waist)
        everything = _or(cup, band, pants)
        inside = _or(cup, pants)
        return (
            everything,
            band,
            _and(0.0030 - inside, inside + 0.002, -_or(neck, underbust, slant)),
            np.ones(len(x)),
            self._smooth_shape(front_side),
        )

    def patent_set(self):
        """patent bikini with straps to the neck, waist belt, chains and leg straps"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        v = (y - YM) * 0.7 + 0.012
        cup = self._cup(1.215, 1.318)
        ring = lambda h, r: _and(0.0032 - abs(np.hypot(x, z - h) - r), v)
        straps = _and(0.0055 - abs(ax - 0.103), z - 1.17, (0.45 - self.arm) * 0.2)
        harness = _and(
            _or(
                _and(0.0052 - abs(ax - 0.055 * np.clip((z - 1.375) / 0.075, 0, 1)) * 0.85, z - 1.370),
                _and(0.0050 - abs(z - 1.362 + 0.50 * ax) * 0.9, 0.108 - ax),
            ),
            v,
            1.462 - z,
        )
        nape = _and(0.0055 - abs(z - 1.457), 0.078 - ax, 0.075 - y)
        belt = _and(0.0085 - abs(z - 1.078), (0.3 - self.arm) * 0.2)
        pants = self._briefs(front_side, 0.932, 0.990)
        hip = _and(0.0060 - abs(z - np.interp(ax, [0.10, 0.165], [0.950, 0.968])), ax - 0.098, (0.3 - self.arm) * 0.2)
        leg = _and(_or(0.0065 - abs(z - 0.708), 0.0065 - abs(z - 0.676)), ax - 0.02, (0.3 - self.arm) * 0.2)
        garters = _and(0.0062 - abs(ax - 0.158), z - 0.676, 0.975 - z, y - YM + 0.02)
        chain = _and(
            0.0034
            - abs(z - 1.060 + 0.105 * (ax / 0.15) ** 0.75 + 0.030 * np.sin(np.clip(ax / 0.15, 0, 1) * np.pi)) * 0.75,
            0.152 - ax,
            v,
        )
        perpendicular = _and(0.0034 - ax, z - 1.20, 1.352 - z, v)
        metal = _or(ring(1.362, 0.012), ring(1.078, 0.014), chain, perpendicular, ring(1.192, 0.010))
        strap = _or(straps, harness, nape, belt, hip, leg, garters)
        patent = _or(cup, pants)
        everything = _or(patent, strap, metal)
        return (
            everything,
            metal,
            _and(_or(_and(strap, 0.001 - patent), _and(0.0035 - patent, patent + 0.002)), 0.001 - metal),
            np.ones(len(x)),
            self._smooth_shape(front_side),
        )

    def latex_body(self):
        """Opaque latex body: straight upper edge, thin straps, panel seams, high leg opening, flowers at the neckline"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        g = _ease_in(y, 0.05, 0.12)
        body = _and(
            (
                np.interp(
                    ax, [0, 0.012, 0.030, 0.055, 0.080, 0.120, 0.165], [1.226, 1.236, 1.266, 1.297, 1.314, 1.318, 1.296]
                )
                * g
                + 1.205 * (1 - g)
                - z
            )
            * 0.85,
            self._briefs(front_side, 9.0, 1.005),
            (0.36 - self.arm) * 0.2,
        )
        straps = _and(0.0048 - abs(ax - 0.106), z - 1.19, (0.45 - self.arm) * 0.2)
        seam = _and(
            0.0026
            - abs(ax - np.interp(z, [0.82, 0.95, 1.07, 1.16, 1.25, 1.32], [0.045, 0.085, 0.062, 0.070, 0.088, 0.095])),
            body,
        )
        dx, dz = ax - 0.088, z - 1.292
        w = np.arctan2(dz, dx)
        r = np.hypot(dx, dz)
        flower = _and((0.027 * (0.80 + 0.20 * np.cos(5 * w)) - r) * 0.8, body, y - YM)
        return (
            _or(body, straps),
            flower,
            _and(
                _or(_and(straps, 0.001 - body), seam, _and(0.0045 - body, body), _and(0.007 - r, flower)),
                0.5 * (r - 0.030) + 0.5 * abs(r - 0.030) + 0.001,
            ),
            np.ones(len(x)),
            self._smooth_shape(front_side),
        )

    def rhinestone_costume(self):
        """Stage costume: rhinestone cups, choker with rays, fanned straps around the waist, V-shaped briefs"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        v = (y - YM) * 0.7 + 0.012
        cup = self._cup(1.205, 1.325)
        neck = _and(z - 1.432, 1.476 - z, 0.11 - ax)
        onto = np.clip((1.44 - z) / 0.15, 0, 1)
        beam = -np.ones(len(x))
        for target in (0.0, 0.034, 0.070, 0.108):
            beam = _or(beam, 0.0046 - abs(ax - target * (0.30 + 0.70 * onto)) * 0.95)
        beam = _and(beam, z - 1.20, 1.445 - z, v)
        straps = _and(0.0068 - abs(ax - 0.106), z - 1.17, (0.45 - self.arm) * 0.2)
        fan = -np.ones(len(x))
        t = np.sin(
            np.clip(np.arctan2(ax, y - 0.098), 0, np.pi / 2)
        )  # angle around the waist: at the side all bands are at their height and continue horizontally at the back
        for a, b in ((1.142, 1.088), (1.142, 1.064), (0.940, 1.040), (0.940, 1.016)):
            fan = _or(fan, 0.0046 - abs(z - a - (b - a) * t) * 0.88)
        fan = _and(fan, (0.3 - self.arm) * 0.2)
        pants = _and(self._briefs(front_side, 0.932, 0.964), 0.932 + 0.36 * ax - z + (1 - front_side) * 0.04)
        trim = _and(z - 0.888 - 0.42 * ax, pants, v)
        everything = _or(cup, neck, beam, straps, fan, pants)
        return (
            everything,
            pants,
            _or(neck, _and(_or(beam, straps), 0.001 - cup), fan, trim),
            np.ones(len(x)),
            self._smooth_shape(front_side),
        )

    def bandage_dress(self):
        """Tight, all-white mini dress with soft ruching, V-neck and wide straps; the skirt comes from _skirt"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        g = _ease_in(y, 0.05, 0.12)
        v = _or((ax - 0.003 - (z - 1.245) * 0.39) * 0.93, 1.245 - z)
        h = (
            1 - np.hypot(ax / 0.083, np.minimum(z - 1.462, 0) / 0.085)
        ) * -0.083  # round neckline at the back, meets the V exactly on the shoulder
        set_clothing = _and(self._armhole(0.122, 0.11), v * g + h * (1 - g), z - 0.765, (0.3 - self.arm) * 0.2)
        return (
            set_clothing,
            np.full(len(x), -1.0),
            _and(0.0050 - set_clothing, set_clothing, z - 1.1),
            np.full(len(x), 3.0),
            self._smooth_shape(front_side),
        )

    def ribbed_bikini(self):
        """Ribbed underwired bikini with neck straps; briefs V-shaped at the front with a high, wide band at the hip"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        center = np.interp(z, [1.15, 1.22, 1.30, 1.37], [0.088, 0.094, 0.092, 0.077])
        half = np.interp(z, [1.150, 1.18, 1.25, 1.31, 1.37], [0.080, 0.073, 0.058, 0.036, 0.012])
        cup = _and((half - abs(ax - center)) * 0.85, z - 1.150, (y - YM) * 0.7 + 0.012, 1.372 - z)
        nape = self._strap(
            'ribs', [(0.083, 0.16, 1.345), (0.075, 0.135, 1.390), (0.067, 0.115, 1.435)] + self.NAPE, 0.0150, 0.0075
        )
        underwire = _and(0.0055 - abs(z - 1.153), (0.4 - self.arm) * 0.2)
        rise = 0.938 + 0.62 * np.clip(ax - 0.012, 0, 0.12) * front_side + 0.062 * (1 - front_side)
        pants = _and(self._briefs(front_side, 1.10, 1.004), rise - z)
        inside = _or(cup, pants)
        everything = _or(inside, nape, underwire)
        return (
            everything,
            pants,
            _or(_and(_or(nape, underwire), 0.004 - inside), _and(0.0045 - inside, inside + 0.002)),
            np.ones(len(x)),
            self._smooth_shape(front_side),
        )

    def top_and_jeans(self):
        """Halter top with a deep V, lace edge and wide band, open at the bottom centre; with tight jeans"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        v = (y - YM) * 0.7 + 0.012
        edge = np.interp(z, [1.155, 1.20, 1.26, 1.33, 1.40, 1.46], [0.003, 0.018, 0.036, 0.048, 0.054, 0.057])
        wave = 0.0032 * np.sin(z * 2 * np.pi / 0.026) * _ease_in(z, 1.17, 1.20)
        outer = np.interp(z, [1.20, 1.26, 1.33, 1.40, 1.46], [0.30, 0.150, 0.112, 0.086, 0.074])
        front_part = _and((ax - edge - wave) * 0.92, outer - ax, v, 1.430 - z, z - 1.095, (0.4 - self.arm) * 0.2)
        rear = _and(z - 1.095, 1.185 - z, 0.012 - v, (0.4 - self.arm) * 0.2)
        nape = self._strap('top', [(0.071, 0.13, 1.405), (0.066, 0.112, 1.436)] + self.NAPE, 0.0100, 0.0085)
        self.stuck = np.where((z > 0.92) & (z < 1.03), 2, 99)
        waistband = _and(
            z - 1.095,
            1.160 - z,
            v,
            _or(ax - 0.0012, z - 9),
            ax - 0.55 * np.clip(1.126 - z, 0, 1),
            (0.4 - self.arm) * 0.2,
        )
        top = _or(front_part, rear, nape, waistband)
        jeans = _and(0.985 + 0.012 * (1 - front_side) - z, z - 0.212, (0.3 - self.arm) * 0.2)
        tip = _and(0.013 - (ax - edge - wave) * 0.92, front_part, z - 1.162)
        pocket = _and(0.0014 - abs(z - 0.925 + 0.55 * (ax - 0.10)) * 0.87, ax - 0.085, 0.150 - ax, front_side - 0.5)
        front_slit = _and(0.0014 - abs(x - 0.012), z - 0.885, 0.965 - z, front_side - 0.5)
        seam = _and(0.0016 - abs(y - self.by), ax - self.bx, z - 0.22, 0.95 - z)
        belt = 0.0014 - abs(z - 0.952)
        hook = _or(*[0.0050 - np.hypot(ax, z - h) for h in (1.150, 1.134)])
        hook = _and(hook, v)
        return (
            _or(top, jeans, hook),
            jeans,
            _or(tip, _and(_or(pocket, front_slit, seam, belt), jeans)),
            np.where(hook > -0.003, -np.sign(hook + 0.0) * 1.0, 1.0),
            self._smooth_shape(front_side),
        )

    def plaid_shirt(self):
        """Open plaid shirt, knotted in front of the belly: collar, chest pockets, rolled-up sleeves; with dark jeans"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        v = (y - YM) * 0.7 + 0.012
        long = self.wrist * 0.60 - self.away
        edge = np.interp(z, [1.135, 1.20, 1.28, 1.36, 1.43, 1.47], [0.000, 0.013, 0.028, 0.042, 0.058, 0.072])
        is_open = np.where(y > YM, edge - ax, -1.0)
        bottom = z - (1.085 + 0.045 * _ease_in(ax, 0.11, 0.02) * front_side)
        shirt = _and(1.476 - z, -is_open, _or(long, 0.5 - self.arm), bottom)
        knot = _and((1 - np.hypot(ax / 0.024, (z - 1.122) / 0.017)) * 0.017, v)
        away = np.clip((1.118 - z) / 0.075, 0, 1)
        tip = _and(
            (0.004 + 0.013 * np.sin(np.clip(away * 1.15, 0, 1) * np.pi)) - abs(ax - 0.042 * away) * 0.85,
            1.122 - z,
            z - 1.046,
            v,
        )
        collar = _and(_or(_and(0.024 - (ax - edge) * 0.9, z - 1.375), _and(z - 1.452, YM + 0.03 - y)), shirt)
        cuff = _and(0.050 - long, self.arm - 0.5, shirt)
        fold = _and(0.0016 - abs(long - 0.050), self.arm - 0.5)
        tx, tz = abs(ax - 0.100), z - 1.262
        pocket = _and(0.0015 - abs(np.maximum(tx - 0.034, abs(tz) - 0.040)), v, shirt)
        lid = _and(0.0015 - abs(tz - 0.020 + 0.25 * (0.034 - tx)), 0.034 - tx, v)
        jeans = _and(0.985 + 0.012 * (1 - front_side) - z, z - 0.212, (0.3 - self.arm) * 0.2)
        seams = _and(
            _or(
                0.0014 - abs(z - 0.952),
                _and(0.0014 - abs(x - 0.012), z - 0.885, 0.965 - z, front_side - 0.5),
                _and(0.0016 - abs(y - self.by), ax - self.bx, z - 0.22, 0.95 - z),
            ),
            jeans,
        )
        self.stuck = np.where((z > 0.92) & (z < 1.03), 2, 99)
        self.job = (
            np.where(_or(shirt, tip) > -0.02, 0.0045, 0.0)
            + 0.006 * _ease_in(collar, -0.004, 0.004)
            + 0.005 * _ease_in(cuff, -0.004, 0.004)
            + 0.016 * _ease_in(knot, -0.004, 0.012)
            + 0.005 * _ease_in(tip, -0.003, 0.004)
        )
        return (
            _or(shirt, knot, tip, jeans),
            jeans,
            _or(collar, cuff * (fold < 0) + np.minimum(cuff, -0.001) * (fold >= 0), knot, tip, pocket, lid, seams),
            np.ones(len(x)),
            self._smooth_shape(front_side) + 10 * _ease_in(z, 1.05, 1.12),
        )

    def lace_bikini(self):
        """Triangle bikini covered with lace on the inside, bow in the middle; briefs with a lace band and bows at the hip"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        v = (y - YM) * 0.7 + 0.012
        center = np.interp(z, [1.15, 1.22, 1.33, 1.45], [0.088, 0.088, 0.083, 0.062])
        half = np.interp(z, [1.152, 1.18, 1.25, 1.31, 1.365], [0.080, 0.078, 0.062, 0.035, 0.007])
        cup = _and((half - abs(ax - center)) * 0.85, z - 1.152, v, 1.367 - z)
        nape = self._strap(
            'tip', [(0.081, 0.165, 1.345), (0.075, 0.14, 1.390), (0.067, 0.115, 1.435)] + self.NAPE, 0.0078, 0.0055
        )
        band = _and(0.0058 - abs(z - 1.158), (0.4 - self.arm) * 0.2)
        wave = 0.0035 * np.sin(z * 2 * np.pi / 0.024)
        inside = _and(
            np.interp(z, [1.15, 1.20, 1.26, 1.32, 1.35], [0.112, 0.098, 0.076, 0.062, 0.050]) + wave - ax,
            cup,
            1.345 - z,
        )
        pants = self._briefs(front_side, 0.936, 0.990)
        hip = _and(0.0060 - abs(z - np.interp(ax, [0.10, 0.165], [0.953, 0.968])), ax - 0.100, (0.3 - self.arm) * 0.2)
        waistband = _and(
            z
            - (0.912 + 0.034 * _ease_in(ax, 0.02, 0.16) + 0.034 * (1 - front_side) * (1 - _ease_in(ax, 0.06, 0.16)))
            + wave * 0
            + 0.003 * np.sin(ax * 2 * np.pi / 0.024),
            pants,
        )
        bow = lambda a, b, g: _and(
            _or(
                _and(0.0025 * g + 0.42 * a - abs(b), 0.026 * g - a),
                _and(0.0042 * g - abs(a + 0.45 * b) * 0.9, -b, 0.030 * g + b),
            ),
            0.0 * a + 0.03,
        )
        front_part = _and(bow(ax, z - 1.158, 1.0), v)
        side = _and(bow(abs(y - 0.105), z - 0.966, 0.85), ax - 0.11, 0.3 - self.arm)
        center2 = _and(bow(ax, z - 0.930, 0.6), v)
        everything = _or(cup, nape, band, pants, hip, front_part, side, center2)
        loop = _or(front_part, side, center2)
        self.job = 0.005 * _ease_in(loop, -0.002, 0.004)
        return (
            everything,
            _or(inside, waistband),
            _or(loop, _and(0.0028 - _or(cup, pants), _or(cup, pants) + 0.002, z - 0)),
            np.ones(len(x)),
            self._smooth_shape(front_side),
        )

    def sequin_top(self):
        """Strapless corset with a sweetheart neckline and boning seams, covered in sequins; with black jeans"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        g = _ease_in(y, 0.05, 0.12)
        edge = np.interp(ax, [0, 0.03, 0.075, 0.115, 0.16], [1.200, 1.227, 1.271, 1.273, 1.258]) * g + 1.225 * (1 - g)
        bottom = z - (0.990 - 0.030 * _ease_in(ax, 0.09, 0) * front_side)
        top = _and((edge - z) * 0.9, bottom, (0.36 - self.arm) * 0.2)
        stab = _or(
            *[
                0.0016 - abs(ax - np.interp(z, [0.96, 1.07, 1.16, 1.25, 1.32], q))
                for q in ([0.045, 0.034, 0.040, 0.062, 0.070], [0.105, 0.085, 0.088, 0.118, 0.128])
            ],
            0.0016 - ax,
        )
        jeans = _and(1.000 - z, z - 0.212, (0.3 - self.arm) * 0.2)
        hem = _and(0.0050 - top, top)
        seams = _and(
            _or(
                _and(0.0013 - abs(z - 0.925 + 0.55 * (ax - 0.10)) * 0.87, ax - 0.085, 0.150 - ax, front_side - 0.5),
                _and(0.0013 - abs(x - 0.012), z - 0.885, 0.975 - z, front_side - 0.5),
                _and(0.0015 - abs(y - self.by), ax - self.bx, z - 0.22, 0.95 - z),
            ),
            jeans,
            -top,
        )
        self.job = 0.0030 * _ease_in(top, -0.004, 0.003)
        return (
            _or(top, jeans),
            _and(jeans, 0.0005 - top),
            _or(_and(stab, top), hem, seams),
            np.ones(len(x)),
            self._smooth_shape(front_side),
        )

    def corset_dress(self):
        """Strapless, tight mini dress: shaped cups with an underwire seam, light centre panel, contrasting side panels; the skirt comes from _skirt"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        g = _ease_in(y, 0.05, 0.12)
        edge = np.interp(
            ax, [0, 0.02, 0.055, 0.090, 0.125, 0.16], [1.232, 1.246, 1.306, 1.322, 1.308, 1.284]
        ) * g + 1.240 * (1 - g)
        set_clothing = _and((edge - z) * 0.9, z - 0.765, (0.36 - self.arm) * 0.2)
        below = np.interp(ax, [0, 0.02, 0.06, 0.095, 0.13, 0.155], [1.196, 1.180, 1.157, 1.155, 1.172, 1.200])
        center = np.interp(z, [0.80, 0.95, 1.06, 1.15, 1.20], [0.092, 0.094, 0.066, 0.078, 0.085])
        sides = _and(ax - center, _or(below - z, 0.02 - (y - YM)), set_clothing)
        seam = _and(
            _or(
                _and(0.0018 - abs(z - below) * 0.9, (y - YM) - 0.02),
                _and(0.0014 - abs(ax - center), _or(below - z, YM - y)),
                _and(0.0013 - abs(ax - 0.088), z - below, (y - YM) - 0.02),
                0.0016 - ax - 9 * (y > YM),
            ),
            set_clothing,
        )
        return (
            set_clothing,
            sides,
            _or(seam, _and(0.0055 - (edge - z) * 0.9, set_clothing)),
            np.ones(len(x)),
            self._smooth_shape(front_side),
        )

    @staticmethod
    def _stroke(u, w, points, wide):
        """curved ornamental line, wide in the middle, pointed at both ends"""
        k = np.array(points, float)
        t = np.linspace(0, len(k) - 1, 6 * (len(k) - 1) + 1)
        i = np.clip(t.astype(int), 0, len(k) - 2)
        f = (t - i)[:, None]
        e = np.concatenate([[2 * k[0] - k[1]], k, [2 * k[-1] - k[-2]]])
        a, b, c, d = e[i], e[i + 1], e[i + 2], e[i + 3]
        q = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
        off = np.full(np.shape(u), -1.0)
        n = len(q) - 1
        for j in range(n):
            g = q[j + 1] - q[j]
            s = np.clip(((u - q[j][0]) * g[0] + (w - q[j][1]) * g[1]) / max(1e-12, float(g @ g)), 0, 1)
            off = np.maximum(
                off,
                wide * np.sin(np.pi * np.clip((j + s) / n, 0.02, 0.98)) ** 0.8
                - np.hypot(u - q[j][0] - s * g[0], w - q[j][1] - s * g[1]),
            )
        return off

    def _thorns(self, u, w, g=1.0):
        """Pointed thorn tendril, about 7 g cm tall: two crossed blades, thorns branching off, a few rhinestones"""
        b = 0.0015 * g
        r = np.full(np.shape(u), -1.0)
        near = np.hypot(u, w) < 0.055 * g
        if not near.any():
            return r
        U, HALF_WIDTH = np.broadcast_arrays(u, w)
        U, HALF_WIDTH = U[near], HALF_WIDTH[near]
        S_ = lambda k, *p: self._stroke(U, HALF_WIDTH, [(x * g, y * g) for x, y in p], b * k)
        q = _or(
            S_(1.25, (-0.012, -0.036), (0.002, -0.016), (0.007, 0.006), (0.001, 0.040)),
            S_(1.1, (0.013, -0.030), (-0.001, -0.014), (-0.008, 0.006), (-0.003, 0.028)),
            S_(0.9, (0.005, -0.006), (0.014, 0.002), (0.017, 0.013), (0.014, 0.027)),
            S_(0.9, (-0.005, -0.004), (-0.015, 0.004), (-0.019, 0.014), (-0.017, 0.025)),
            S_(0.8, (0.007, 0.008), (0.013, 0.012), (0.024, 0.010)),
            S_(0.8, (-0.007, 0.008), (-0.013, 0.010), (-0.025, 0.005)),
            S_(0.8, (0.002, -0.016), (0.012, -0.013), (0.021, -0.004)),
            S_(0.8, (-0.002, -0.017), (-0.011, -0.015), (-0.020, -0.007)),
            S_(0.7, (0.003, 0.020), (0.008, 0.024), (0.009, 0.035)),
            S_(0.7, (-0.006, 0.012), (0.000, 0.018), (0.002, 0.030)),
        )
        r[near] = _or(
            q,
            *[
                0.0013 - np.hypot(U - x * g, HALF_WIDTH - y * g)
                for x, y in ((0.026, 0.020), (-0.025, 0.016), (0.022, -0.016), (-0.022, -0.020), (0.002, 0.046))
            ],
        )
        return r

    def chain_set(self):
        """Red metallic set with silver edges and thorn tendrils, choker and a long sleeve on the left; chains, ring and spikes come from _jewellery"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        v = (y - YM) * 0.7 + 0.012
        center = np.interp(z, [1.150, 1.20, 1.28, 1.37], [0.086, 0.087, 0.094, 0.102])
        half = np.interp(z, [1.150, 1.175, 1.22, 1.29, 1.345, 1.368], [0.062, 0.068, 0.066, 0.046, 0.018, 0.005])
        cup = _and((half - abs(ax - center)) * 0.85, z - 1.152, v, 1.368 - z)
        strap = _and(0.0085 - abs(z - 1.172), 0.034 - ax, ax - 0.010, v)
        straps = _and(0.0058 - abs(ax - 0.103), z - 1.17, (0.45 - self.arm) * 0.2)
        rear = _and(0.0068 - abs(z - 1.164), 0.03 - v, (0.4 - self.arm) * 0.2)
        hb = self._choker(y)
        neck = _and(z - hb + 0.012, hb + 0.012 - z, 0.075 - ax)
        rise = 0.935 + 0.26 * np.clip(ax - 0.010, 0, 0.13) * front_side + 0.049 * (1 - front_side)
        pants = _and(self._briefs(front_side, 1.10, 0.996), rise - z)
        hip = _and(0.0062 - abs(z - np.interp(ax, [0.10, 0.165], [0.960, 0.978])), ax - 0.104, (0.3 - self.arm) * 0.2)
        left = np.where(x < 0, 1.0, -1.0) * 0.1
        cuff = _and(self.away - 0.115, self.wrist + 0.004 - self.away, (self.arm - 0.5) * 0.2, left)
        # tendrils: on each cup outside, at the front of the briefs, five times down the arm
        tendril = _and(
            _or(
                self._thorns((ax - 0.104) * 0.86 + (z - 1.255) * 0.5, (z - 1.255) * 0.86 - (ax - 0.104) * 0.5, 1.1),
                self._thorns(ax - 0.055, z - 1.200, 0.5),
            ),
            cup - 0.004,
        )
        subject = _and(self._thorns(x, z - 0.890, 0.85), pants - 0.004, v)
        arm = -np.ones(len(x))
        sideways = (y - self.by) if np.ndim(self.by) else y
        for i, m in enumerate((0.175, 0.245, 0.315, 0.385, 0.450)):
            arm = _or(arm, self._thorns((sideways - 0.012 * (-1) ** i) * 1.0, m - self.away, 0.95))
        arm = _and(arm, cuff - 0.008)
        edge = _or(
            _and(0.0052 - cup, cup + 0.002, _or(1.176 - z, ax - center - 0.02)),
            _and(0.0072 - (rise - z), pants + 0.002),
            _and(_or(0.012 - (self.away - 0.115), 0.012 - (self.wrist + 0.004 - self.away)), cuff + 0.002),
        )
        red = _or(cup, pants, cuff)
        bands = _or(straps, rear, neck, hip)
        everything = _or(red, bands, strap)
        silver = _or(edge, strap, tendril, subject, arm)
        return (
            everything,
            silver,
            _and(bands, 0.001 - red),
            np.ones(len(x)),
            self._smooth_shape(front_side)
            + 90 * _and(_ease_in(z, 1.16, 1.20), 1 - _ease_in(z, 1.32, 1.37)) * front_side,
        )

    @staticmethod
    def _choker(y):
        return 1.462 + 0.52 * np.clip(
            0.100 - y, 0, 0.09
        )  # height of the middle of the band: low at the front, high at the neck

    def _jewellery(self):
        """Chains, spikes, ring, stone and eyelets as real little bodies; every point hangs on the skin that is closest to it"""
        import gadgets

        h = self.skin[self.skin_arm < 0.4]
        parts = []

        def onto(x, z, front_side=True, start=0.0045):  # a point just above the skin
            g = h[(h[:, 1] > 0.06) == front_side]
            edge = g[abs(g[:, 2] - z) < 0.012][:, 0]
            x = float(np.clip(x, edge.min() + 0.003, edge.max() - 0.003))  # never beside the body
            d = np.maximum(abs(g[:, 0] - x) / 0.012, abs(g[:, 2] - z) / 0.010)
            m = g[d < max(1.0, d.min() + 0.2)]
            return np.array([x, (m[:, 1].max() + start) if front_side else (m[:, 1].min() - start), z])

        def line(p, n=60):
            k = np.array(p, float)
            t = np.linspace(0, len(k) - 1, n)
            i = np.clip(t.astype(int), 0, len(k) - 2)
            f = (t - i)[:, None]
            e = np.concatenate([[2 * k[0] - k[1]], k, [2 * k[-1] - k[-2]]])
            a, b, c, d = e[i], e[i + 1], e[i + 2], e[i + 3]
            return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)

        def limb(o, u, n, l, b, d):  # oval chain link: centre, long axis, surface normal
            q = np.cross(n, u)
            w = np.linspace(0, 2 * np.pi, 13)
            P = o + u * (np.cos(w) * l)[:, None] + q * (np.sin(w) * b)[:, None]
            T = u * (-np.sin(w) * l)[:, None] + q * (np.cos(w) * b)[:, None]
            T /= np.linalg.norm(T, axis=1)[:, None]
            e = np.cross(T, n)
            a = np.linspace(0, 2 * np.pi, 7)
            N = e[:, None] * np.cos(a)[None, :, None] + n * np.sin(a)[None, :, None]
            return gadgets._grid(P[:, None] + N * d, N, (1, 1, 1, 1), 0.0)

        def chain(p, l=0.0056, b=0.0034, d=0.00095, outer=None):
            q = line(p, 160)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            n = max(2, int(s[-1] / (l * 1.5)))
            m = np.stack([np.interp((np.arange(n) + 0.5) * s[-1] / n, s, q[:, i]) for i in range(3)], 1)
            u = np.gradient(m, axis=0)
            u /= np.linalg.norm(u, axis=1)[:, None]
            for i in range(n):
                r = m[i] - [0, 0.085, m[i][2]]
                r = r - u[i] * (r @ u[i])
                r /= np.linalg.norm(r)
                c = np.cross(u[i], r)
                parts.append(limb(m[i], u[i], r * 0.94 + c * 0.34 if i % 2 else (r * 0.34 + c * 0.94), l, b, d))
            return q

        def tip(p, l=0.034, d=0.0022):
            p = np.array(p, float)
            parts.append(limb(p - [0, 0, 0.003], np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), 0.0036, 0.0022, 0.0006))
            parts.append(
                gadgets.tube(
                    [p - [0, 0, 0.005], p - [0, 0, 0.009], p - [0, 0, 0.010 + l * 0.5], p - [0, 0, 0.010 + l]],
                    [0.0009, d, d * 0.62, 0.0002],
                    (1, 1, 1, 1),
                    8,
                )
            )

        ring = onto(0.0, 1.172, start=0.010)
        ring[1] = max(ring[1], onto(0.022, 1.172)[1] + 0.001)
        w = np.linspace(0, 2 * np.pi, 33)
        parts.append(
            gadgets.tube(
                np.stack([ring[0] + 0.0165 * np.cos(w), np.full(33, ring[1]), ring[2] + 0.0165 * np.sin(w)], 1),
                0.0021,
                (1, 1, 1, 1),
                10,
            )
        )
        for s in (-1, 1):  # two curves below the breasts, one curve each at the hip towards the back
            a, b = onto(s * 0.148, 1.160), ring + [s * 0.012, 0.001, -0.011]
            P = [a]
            for t in (0.25, 0.5, 0.75):
                m = a + (b - a) * t
                m[2] -= 0.062 * (1 - (2 * t - 1) ** 2)
                m[1] = max(m[1] - 0.030 * (1 - (2 * t - 1) ** 2), onto(m[0], m[2])[1])
                P.append(m)
            q = chain(P + [b])
            [tip(q[i], l) for i, l in ((38, 0.026), (75, 0.034), (112, 0.028))]
            f, e = onto(s * 0.108, 0.957), onto(s * 0.100, 0.966, False)
            z = h[(h[:, 0] * s > 0) & (abs(h[:, 2] - 0.888) < 0.012)]
            side = z[np.argmax(z[:, 0] * s)] + [s * 0.006, 0, 0]
            m1, m2 = onto(s * 0.142, 0.905), onto(s * 0.140, 0.912, False)
            chain([f, m1, side, m2, e])
            q = chain([f, f + [0, 0.001, -0.018], f + [0, 0.001, -0.034]], 0.0045, 0.0028, 0.0008)
            tip(q[-1], 0.030)
            parts.append(
                limb(f + [0, 0.001, 0.002], np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), 0.0095, 0.0095, 0.0015)
            )
        stone = ring + [0, 0.001, -0.050]
        chain([ring + [0, 0.001, -0.017], stone + [0, 0, 0.013]], 0.0045, 0.0028, 0.0008)
        parts.append(limb(stone, np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), 0.0120, 0.0105, 0.0016))
        chain([stone - [0, 0, 0.013], stone - [0, 0, 0.036]], 0.0045, 0.0028, 0.0008)
        tip(stone - [0, 0, 0.036], 0.040, 0.0026)
        neck = h[(abs(h[:, 2] - self._choker(h[:, 1])) < 0.008) & (abs(h[:, 0]) < 0.075)]
        for wide, low in ((0.040, 1.388), (0.046, 1.366), (0.052, 1.338)):  # three necklaces
            a = onto(wide, 1.454)
            P = [a] + [onto(wide * c * 1.12, low + (1.450 - low) * c**2.4) for c in (0.72, 0.36)] + [onto(0.0, low)]
            q = chain(
                P + [p * [-1, 1, 1] for p in P[-2::-1]],
                *((0.0062, 0.0036, 0.0011) if low < 1.35 else (0.0048, 0.0029, 0.0008)),
            )
            if low < 1.35:
                [tip(q[i], l) for i, l in ((58, 0.024), (80, 0.034), (102, 0.024))]
        center = np.array([0, (neck[:, 1].max() + neck[:, 1].min()) / 2])
        for i in range(11):  # eyelets in the choker, one exactly at the front
            w = i * 2 * np.pi / 11
            u = np.array([np.sin(w), np.cos(w)])
            d = (neck[:, :2] - center) @ u
            sideways = abs((neck[:, :2] - center) @ [u[1], -u[0]])
            o = center + u * (d[(sideways < 0.012) & (d > 0)].max() + 0.0036)
            n = np.array([*u, 0.0])
            o = np.array([*o, self._choker(o[1])])
            parts.append(limb(o, np.array([0, 0, 1.0]), n, 0.0062, 0.0062, 0.0017))
        silver = gadgets.add_trap(*parts)
        red = gadgets.moved(gadgets.ball(1.0, (1, 1, 1, 1)), np.diag([0.0095, 0.0055, 0.0110]), stone)
        v = np.concatenate([silver[0], red[0]])
        n = np.concatenate([silver[1], red[1]])
        n /= np.linalg.norm(n, axis=1)[:, None]
        m = len(silver[0])
        kl = np.zeros((len(v), 4))
        kl[:, 0] = 0.05
        kl[:, 1] = -1
        kl[:m, 1] = 0.05
        kl[:, 2] = -1
        kl[:, 3] = 1
        _, first, zu = np.unique(np.round(np.c_[v, n * 0.01], 5), axis=0, return_index=True, return_inverse=True)
        v, n, kl = v[first], n[first], kl[first]
        near = np.nonzero((self.arm < 0.4) & (self.p[:, 2] > 0.8))[0]
        i = np.concatenate(
            [
                near[((t[:, None] - self.p[near][None]) ** 2).sum(2).argmin(1)]
                for t in np.array_split(v, max(1, len(v) // 400))
            ]
        )
        return dict(
            vertex=v,
            normal=n,
            gi=self.ai[i].astype('f4'),
            gw=self.aw[i] / self.aw[i].sum(1, keepdims=True),
            kl=kl,
            t=zu.ravel().reshape(-1, 3),
        )

    def slip(self):
        """opaque briefs worn below the sheer sides of the corset dress"""
        x, y, z, ax, front_side, torso, sleeveless = self._parts()
        pants = self._briefs(front_side, 0.945, 0.955)
        return pants, np.full(len(x), -1.0), _and(0.0040 - pants, pants), np.ones(len(x)), np.full(len(x), 8.0)

    def cut(self, index):
        return (
            self.slip()
            if index == BRIEFS
            else (
                None,
                self.cutout_body,
                self.leather_set,
                self.patent_dress,
                self.catsuit,
                self.halter_dress,
                self.sport_bikini,
                self.bikini,
                self.strappy_body,
                self.patent_set,
                self.latex_body,
                self.rhinestone_costume,
                self.bandage_dress,
                self.ribbed_bikini,
                self.top_and_jeans,
                self.plaid_shirt,
                self.lace_bikini,
                self.sequin_top,
                self.corset_dress,
                self.chain_set,
            )[index]()
        )

    # ---- Skirt: a tube around both legs
    def _skirt(self, top, bottom, zone2, folds, lines_=22, n=96, distance=1.0):
        near = self.arm < 0.3
        p = self.p[near]
        phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r = np.c_[np.sin(phi), np.cos(phi)]
        zs = np.linspace(top, bottom, lines_)
        R = []
        for z in zs:
            q = p[abs(p[:, 2] - z) < 0.014][:, :2] - [0, YM]
            h = (q @ r.T).max(0)
            c = np.cos(phi[:, None] - phi[None])
            R.append(np.where(c > 0.1, h[None] / np.maximum(c, 0.1), 9).min(1))
        R = np.array(R)
        for _ in range(3):
            R[1:-1] = np.maximum(R[1:-1], (R[:-2] + R[2:]) / 2)
        if not distance:  # stretched fabric has no corners
            k = max(1, n // 24)
            g = np.hanning(2 * k + 3)[1:-1]
            g /= g.sum()
            R = sum(np.roll(R, i - k, 1) * a for i, a in enumerate(g))
        R += (0.0045 + 0.007 * distance * np.linspace(0, 1, lines_) ** 0.7)[:, None]
        v = np.concatenate([np.c_[r * R[i][:, None] + [0, YM], np.full(n, z)] for i, z in enumerate(zs)])
        j = np.arange(n)
        f = np.concatenate(
            [
                np.r_[
                    np.c_[i * n + j, i * n + (j + 1) % n, (i + 1) * n + j],
                    np.c_[i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j],
                ]
                for i in range(lines_ - 1)
            ]
        )
        # weights: pelvis at the top, thighs further down, stretched between both at the front and back
        x, z = v[:, 0], v[:, 2]
        pelvis = _ease_in(z, 0.83, 0.985)
        right = _ease_in(x, -0.055, 0.055)
        i4 = np.tile(
            [self.index['root'], self.index['thigh.L'], self.index['thigh.R'], self.index['spine05']], (len(v), 1)
        )
        loin = _ease_in(z, 0.96, 1.06)
        w4 = np.c_[pelvis * (1 - loin), (1 - pelvis) * (1 - right), (1 - pelvis) * right, pelvis * loin]
        edge = z - bottom
        kl = np.c_[
            np.full(len(v), 1.0),
            np.full(len(v), 1.0 if zone2 else -1.0),
            0.004 - edge if folds else np.full(len(v), -1.0),
            np.full(len(v), 2.0 if folds else 1.0),
        ]
        if not folds:  # patent dress: zipper and side panels run all the way
            a = abs(x)
            forward = v[:, 1] > YM
            kl[:, 2] = np.where(forward, 0.0055 - a, -1.0)
            kl[:, 1] = a - np.interp(z, [0.7, 0.95], [0.11, 0.105])
        return dict(vertex=v, normal=self.normals(v, f), gi=i4.astype('f4'), gw=w4, kl=kl, t=f)

    def _ruched_skirt(self, top, bottom, lines_=150, n=208):
        """Tight skirt ruched at the side seams: many single folds start at the seam, run to the middle with a slight sag and become wider and flatter on the way"""
        r = self._skirt(top, bottom, True, True, lines_, n, distance=0.0)
        v = r['vertex']
        z = v[:, 2]
        phi = np.arctan2(v[:, 0], v[:, 1] - YM)
        g = np.random.default_rng(11)
        h = np.zeros(len(v))
        HEIGHT = top - bottom
        for side in (-1, 1):
            for front_side in (0, 1):
                u = np.abs(phi) if front_side else np.pi - np.abs(phi)
                u = np.where(
                    np.sign(phi) == side, np.pi / 2 - u, np.pi / 2 + u
                )  # arc from the seam: 0 = seam, pi/2 = middle
                hier = (np.abs(phi) <= np.pi / 2) == bool(front_side)
                count = 34
                for k in range(count):
                    z0 = bottom + HEIGHT * (k + 0.5 + g.uniform(-0.45, 0.45)) / count
                    long = g.choice(
                        (g.uniform(0.4, 0.9), g.uniform(1.2, 2.0), g.uniform(2.0, 3.0), g.uniform(2.0, 3.0))
                    )
                    hang = g.uniform(-0.004, 0.030) * _ease_in(np.array(z0), bottom, bottom + 0.1)
                    kink = g.uniform(-0.010, 0.010)
                    center = z0 - hang * np.sin(np.clip(u, 0, np.pi)) + kink * np.sin(u * 2.3 + k)
                    wide = 0.0042 + 0.0052 * np.clip(u / 1.2, 0, 1)
                    d = (z - center) / wide
                    profil = np.where(d > 0, np.exp(-((d / 0.75) ** 2)), np.exp(-((d / 1.35) ** 2)))
                    height = (
                        g.uniform(0.0022, 0.0046)
                        * np.clip(1 - u / long, 0, 1) ** 0.7
                        * (1 - 0.30 * np.clip(u / 1.4, 0, 1))
                    )
                    h = np.maximum(h, profil * height * hier) + 0.35 * np.minimum(h, profil * height * hier)
        seam = np.abs(np.abs(phi) - np.pi / 2)
        pull_on = np.exp(-((seam / 0.035) ** 2))
        calm = _ease_in(z, top, top - 0.016) * _ease_in(z, bottom, bottom + 0.010)
        h = h * calm
        outer = r['normal'] * [1, 1, 0.2]
        outer /= np.linalg.norm(outer, axis=1, keepdims=True)
        v = v + outer * (h - 0.0022 * pull_on * calm + 0.0006 - 0.0040 * _ease_in(z, top - 0.008, top))[:, None]
        v[:, 2] += 0.0035 * _ease_in(z, bottom + 0.03, bottom) * np.sin(phi * 3 + 1.0) * np.sin(phi * 7.0)
        r['vertex'] = v
        r['normal'] = self.normals(v, r['t'])
        # depth of the valleys (average of the surroundings minus own height) for the shadows between the folds
        q = h.reshape(lines_, n)
        m = sum(np.roll(np.pad(q, ((9, 9), (0, 0)), 'edge'), s, 0)[9:-9] for s in range(-7, 8)) / 15
        valley = np.clip((m - q) / 0.0016, 0, 1).ravel()
        r['kl'][:, 1] = 0.02 + 0.02 * (1 - valley)
        r['kl'][:, 2] = np.maximum(0.0045 - (z - bottom), z - (top - 0.010))
        r['kl'][:, 3] = 4.0
        return r

    def build(self, index):
        """index 1..19 -> skin mask (per mesh point) and list of fabric meshes"""
        if index in self.done:
            return self.done[index][0], [dict(n) for n in self.done[index][1]]  # sewn once, back at once
        self.stuck = None
        fabric, z2, accent, extra, intensity = self.cut(index)
        skin2 = z2
        intensity = np.broadcast_to(
            np.where((self.p[:, 2] > 0.8) & (self.arm < 0.5), np.maximum(intensity, 16), 10), len(self.p)
        )
        q = self._stretch(
            intensity if self.stuck is None else np.minimum(intensity, self.stuck)
        )  # firm: here the fabric fits tightly and does not span hollows
        if index in (14, 15, 17):  # the waistband lies flat on the skin instead of standing off at the hip
            z = self.p[:, 2]
            b = (_ease_in(z, 0.925, 0.975) * (z < 1.02) * (self.arm < 0.3))[:, None]
            q = q * (1 - b) + (self.p + self.pn * 0.0014) * b
        old, self.p, self.ax = self.p, q, abs(q[:, 0])
        skin, (fabric, z2, accent, extra, _k) = fabric, self.cut(index)
        self.p, self.ax = old, abs(old[:, 0])
        inside = abs(self.p[:, 0]) > 0.0012
        q[:, 0] = np.where(
            inside & (self.arm < 0.5),
            np.sign(self.p[:, 0]) * np.maximum(q[:, 0] * np.sign(self.p[:, 0]), 0.0012),
            q[:, 0],
        )  # at the crotch the two sides do not pass through each other
        tight = (
            self._skirt(1.09, OUTFITS[index]['skirt'], False, False, lines_=30, distance=0.0)
            if index in (3, 12, 18)
            else None
        )
        meshes = [self._refined(index, q, fabric, tight)]
        if index == 2:
            meshes.append(self._trouser_leg())
        if index == 19:
            meshes.append(self._jewellery())
        if index == 3:
            meshes.append(self._off(tight))
        if index == 12:  # the bandages run all the way through, with a narrow hem at the bottom
            r = self._off(tight)
            r['kl'][:, 1] = -1.0
            r['kl'][:, 2] = -1.0
            r['kl'][:, 3] = 3.0
            meshes.append(r)
        if index == 5:
            meshes.append(self._ruched_skirt(1.092, OUTFITS[5]['skirt']))
        if index == 18:  # centre panel and side panels run through to the wide hem
            r = self._off(tight)
            v = r['vertex']
            a = abs(v[:, 0])
            hem = 0.016 - (v[:, 2] - OUTFITS[18]['skirt'])
            b = np.interp(v[:, 2], [0.80, 0.95, 1.06], [0.092, 0.094, 0.066])
            r['kl'][:, 1] = a - b
            r['kl'][:, 2] = _or(0.0016 - abs(a - b), hem)
            meshes.append(r)
            pants = self.cut(BRIEFS)[0]
            meshes.append(self._refined(BRIEFS, self.p + self.pn * 0.0016, pants))
            skin = _or(_and(skin, -skin2), pants)  # the skin stays visible below the side panels
        for q in meshes[1:]:
            if index != 2:
                q['kl'][:, 3] = np.where(
                    q['kl'][:, 3] == 1.0, 0.98, q['kl'][:, 3]
                )  # .98 = skirt: no folds at the groin
        if index != 18:
            skin = np.minimum(skin, fabric)
        skin = np.where(
            (skin < 0) & (self.arm < 0.85), np.minimum(skin, (0.35 - self.arm) * 0.5), skin
        )  # no fabric shadow on the inside of the arms
        self.done[index] = skin[: self.n0][self.zu], [dict(n) for n in meshes]
        return self.done[index][0], meshes

    @staticmethod
    def _off(tight, top=0.935, n=96):
        """lower part of the tight skirt; above it the top already has the same shape (see _fit)"""
        z = tight['vertex'][::n, 2]
        k = int(np.argmax(z < top))
        r = {a: (b[k * n :].copy() if a != 't' else b[(b >= k * n).all(1)] - k * n) for a, b in tight.items()}
        row = np.arange(len(r['vertex'])) // n
        r['vertex'] = r['vertex'] + r['normal'] * (0.0008 + 0.0008 * np.minimum(1, row / 3))[:, None]
        return r

    def _fit(self, tight, v, n, gw, arm, n_=96):
        """tight dress: at the hip the top blends smoothly into the shape, light and movement of the skirt"""
        zs = tight['vertex'][::n_, 2]
        m = len(zs)
        b = (_ease_in(v[:, 2], 1.075, 0.945) * (arm < 0.3))[:, None]
        phi = np.arctan2(v[:, 0], v[:, 1] - YM) % (2 * np.pi) / (2 * np.pi) * n_
        t = np.clip((zs[0] - v[:, 2]) / (zs[0] - zs[-1]) * (m - 1), 0, m - 1.001)
        i, j = t.astype(int), phi.astype(int) % n_
        fi, fj = (t - i)[:, None], (phi % 1)[:, None]
        GREY = np.zeros((len(tight['vertex']), len(self.index)))
        np.put_along_axis(GREY, tight['gi'].astype(int), tight['gw'], 1)
        fetch = (
            lambda A: (A[i * n_ + j] * (1 - fj) + A[i * n_ + (j + 1) % n_] * fj) * (1 - fi)
            + (A[(i + 1) * n_ + j] * (1 - fj) + A[(i + 1) * n_ + (j + 1) % n_] * fj) * fi
        )
        w = fetch(tight['vertex'])
        w[:, 2] = v[:, 2]
        return v * (1 - b) + w * b, n * (1 - b) + fetch(tight['normal']) * b, gw * (1 - b) + fetch(GREY) * b

    def _refined(self, index, q, fabric, tight=None):
        """Shell as a mesh, subdivided twice at all cut edges, seams and trims: the cut is computed again at the new points"""
        s = fabric > -0.03
        f = self.d[s[self.d].any(1)]
        used = np.unique(f)
        new = np.full(len(q), -1)
        new[used] = np.arange(len(used))
        f = new[f]
        gw = np.zeros((len(used), len(self.index)))
        np.put_along_axis(gw, self.ai[used].astype(int), self.aw[used], 1)
        FIELD = ('arm', 'hand', 'away', 'bx', 'by')
        old = {n: getattr(self, n) for n in FIELD + ('p', 'ax', 'pn')}
        X = dict(p=q[used], pn=self.pn[used], n=self._cups(q)[used], gw=gw, **{n: old[n][used] for n in FIELD})
        try:
            for level in range(3):
                for n in FIELD + ('p', 'pn'):
                    setattr(self, n, X[n])
                self.ax = abs(self.p[:, 0])
                self.job = None
                w = self.cut(index)[:4]
                job = self.job
                if level == 2:
                    break
                edge = (
                    (abs(w[0]) < (0.012, 0.005)[level])
                    | ((abs(w[1]) < (0.006, 0.003)[level]) | (abs(w[2]) < (0.006, 0.003)[level])) & (w[0] > -0.004)
                    | (abs(w[3]) < 0.7) & (w[0] > -0.004)
                )
                detail = edge[f].any(1)
                k = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
                e, z = np.unique(k, axis=0, return_inverse=True)
                z = z.ravel().reshape(3, -1)
                active = np.zeros(len(e), bool)
                active[z[:, detail].ravel()] = True
                nr_e = np.full(len(e), -1)
                nr_e[active] = np.arange(active.sum()) + len(X['p'])
                m = nr_e[z]
                h = e[active]
                X = {n: np.concatenate([x, x[h].mean(1)]) for n, x in X.items()}
                parts = []
                count = (m >= 0).sum(0)
                t = count == 0
                parts.append(f[t])
                t = count == 3
                a, b, c, start, bc, ca = *f[t].T, *m[:, t]
                parts += [np.c_[a, start, ca], np.c_[b, bc, start], np.c_[c, ca, bc], np.c_[start, bc, ca]]
                for r in range(3):  # Transition without holes: triangles with one or two split sides
                    g, mm = np.roll(f, -r, 1), np.roll(m, -r, 0)
                    t = (count == 1) & (mm[0] >= 0)
                    a, b, c, start = *g[t].T, mm[0, t]
                    parts += [np.c_[a, start, c], np.c_[start, b, c]]
                    t = (count == 2) & (mm[2] < 0)
                    a, b, c, start, bc = *g[t].T, mm[0, t], mm[1, t]
                    parts += [np.c_[start, b, bc], np.c_[a, start, bc], np.c_[a, bc, c]]
                f = np.concatenate(parts)
            v = self.p if job is None else self.p + self.pn * job[:, None]
            if tight is not None:
                v, X['n'], X['gw'] = self._fit(tight, v, X['n'], X['gw'], X['arm'])
                self.p, self.ax = v, abs(v[:, 0])
                w = list(np.broadcast_arrays(*self.cut(index)[:4]))
                w[0] = np.minimum(w[0], v[:, 2] - 0.905)
        finally:
            for n, x in old.items():
                setattr(self, n, x)
        if index == 5:
            w = list(np.broadcast_arrays(*w))
            w[0] = self.only_top
        i4 = np.argsort(-X['gw'], 1)[:, :4]
        w4 = np.take_along_axis(X['gw'], i4, 1)
        n = X['n'] / np.maximum(np.linalg.norm(X['n'], axis=1, keepdims=True), 1e-9)
        if job is not None:  # applied parts get a bulge of their own in the light
            thick = _ease_in(job, 0.0045, 0.0075)[:, None]
            n = n * (1 - 0.6 * thick) + 0.6 * thick * self.normals(v, f)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return dict(
            vertex=v,
            normal=n,
            gi=i4.astype('f4'),
            gw=w4 / np.maximum(w4.sum(1, keepdims=True), 1e-9),
            kl=np.stack(np.broadcast_arrays(*w), 1),
            t=f,
        )

    def _trouser_leg(self, n=40, lines_=16):
        """lower part of the flared trousers as a tube of its own so that the hem hangs over the shoe"""
        V, F, X, Wt = [], [], [], []
        phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r = np.c_[np.sin(phi), np.cos(phi)]
        zs = np.linspace(0.47, -0.030, lines_)
        for s, e in ((-1, 'L'), (1, 'R')):
            b = len(V) * n * lines_
            zz = [self.heads[self.index[k + '.R']] for k in ('foot', 'shin')]
            for z in zs:
                f = _ease_in(-z, -0.50, -0.0)
                mx = np.interp(z, [q[2] for q in zz], [abs(q[0]) for q in zz])
                my = np.interp(z, [q[2] for q in zz], [q[1] for q in zz]) + 0.018 * f
                near = (abs(self.p[:, 2] - z) < 0.02) & (np.sign(self.p[:, 0]) == s) & (self.arm < 0.3)
                q = self.p[near][:, :2] - [s * mx, my]
                h = (q @ r.T).max(0) if near.sum() > 5 and z > 0.12 else np.full(n, 0.045)
                R = np.maximum(h - 0.014 + 0.021 * _ease_in(-z, -0.46, -0.36), 0.034 + 0.084 * f)
                X.append(np.c_[r * R[:, None] + [s * mx, my], np.full(n, z)])
                fu = 0.55 * _ease_in(-z, -0.12, -0.03)
                ob = float((self.aw * (self.ai == self.index['thigh.' + e]))[near].sum(1).mean()) if z > 0.3 else 0.0
                Wt.append(np.tile([(1 - fu) * (1 - ob), fu, ob, 0], (n, 1)))
                V.append(
                    np.tile([self.index['shin.' + e], self.index['foot.' + e], self.index['thigh.' + e], 0], (n, 1))
                )
            b = 0 if s < 0 else n * lines_
            j = np.arange(n)
            F += [
                np.r_[
                    np.c_[b + i * n + j, b + i * n + (j + 1) % n, b + (i + 1) * n + j],
                    np.c_[b + i * n + (j + 1) % n, b + (i + 1) * n + (j + 1) % n, b + (i + 1) * n + j],
                ]
                for i in range(lines_ - 1)
            ]
        v, f = np.concatenate(X), np.concatenate(F)
        seam = 0.003 - abs(abs(v[:, 0]) - np.interp(v[:, 2], [0.083, 0.5], [0.169, 0.139]))
        return dict(
            vertex=v,
            normal=self.normals(v, f),
            gi=np.concatenate(V).astype('f4'),
            gw=np.concatenate(Wt),
            kl=np.c_[np.ones(len(v)), np.ones(len(v)), _or(seam, 0.006 - (v[:, 2] + 0.030)), np.ones(len(v))],
            t=f,
        )

    def check(self, index):
        """Smallest fabric coverage (m) at the places that must always be covered: breast tips and crotch/buttock cleft."""
        fabric = self.cut(index)
        fabric = fabric[0]
        x, y, z = self.p.T
        bust = (z > 1.20) & (z < 1.31) & (y > YM) & (self.arm < 0.3)
        front_side = np.full(2, 0)
        for i, s in enumerate((-1, 1)):
            m = np.nonzero(bust & (np.sign(x) == s) & (self.ax > 0.04))[0]
            front_side[i] = m[y[m].argmax()]
        tip = np.min([np.linalg.norm(self.p - self.p[k], axis=1) for k in front_side], 0) < 0.028
        step = (self.ax < 0.022) & (z > 0.819) & (z < 0.93) & (self.arm < 0.3)
        return (
            round(float(fabric[tip].min()), 4),
            round(float(fabric[step].min()), 4),
            [self.p[k].round(3).tolist() for k in front_side],
        )
