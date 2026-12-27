"""The Pillar Hall: slim columns in the chamber. They stop shots and hide her from the cannons, but every ball that hits one stays on it.
`columns` holds x, y and radius of each one; everything that has to know about them asks this class."""

import math
import numpy as np
from maps import CYAN, RED, RIB, WALL, Parts

RADIUS = 0.30


class Pillars:
    def __init__(self, game):
        self.s = game
        self.columns = []
        self.nodes = []
        self.template = None

    def build(self):
        """as many as the room has space for, at most eight; the middle always stays free"""
        s = self.s
        for p in self.nodes:
            p[0].removeNode()
        self.nodes, self.columns = [], []
        b, l = s.half_width, s.half_length
        if s.chamber and s.map_name == 'pillars' and not s.shrinking and b >= 2.5 and l >= 2.5:
            x = min(3.2, max(1.35, b * 0.44))
            n = 1 if l < 3.2 else 2 if l < 4.2 else 4
            gap = min(4.0, 2 * (l - 1.3) / max(1, n - 1))
            for i in range(n):
                for side in (-1, 1):
                    self.columns.append(np.array([side * x, (i - (n - 1) / 2) * gap, RADIUS]))
            if self.template is None:
                self.template = self._mesh()
            for c in self.columns:
                p = self.template.copyTo(s.render)
                p.setPos(float(c[0]), float(c[1]), 0)
                p.setShaderInput('solid', 1.0)
                self.nodes.append([p, 1.0])
        s.balls.columns = self.columns

    def _mesh(self):
        p = Parts()
        R = RADIUS
        p.tube((0, 0, 0), (0, 0, 4.2), R - 0.012, WALL, 0.5, n=32, caps=False)
        for z, h, q in ((0, 0.28, 0.10), (3.27, 0.95, 0.10), (1.62, 0.10, 0.012)):
            p.tube((0, 0, z), (0, 0, z + h), R + q, RIB, 0.6, n=32)
        for z, q, color in ((0.28, 0.07, CYAN), (3.22, 0.07, CYAN), (1.655, 0.016, RED)):
            p.tube((0, 0, z), (0, 0, z + 0.032), R + q, color, glow=2.8, n=32)
        for i in range(8):
            w = i * math.pi / 4 + 0.39
            a = np.array([math.cos(w), math.sin(w)]) * (R - 0.018)
            p.tube((*a, 0.3), (*a, 3.25), 0.022, RIB, 0.6, n=8)
        return p.node(self.s.make_mesh, self.s.sh['device'])

    def near(self, p, margin):
        return any(math.hypot(p[0] - c[0], p[1] - c[1]) < c[2] + margin for c in self.columns)

    def push_out(self, p, margin):
        """keeps a point (x, y, ...) out of all columns, in place"""
        for c in self.columns:
            u = p[:2] - c[:2]
            l = float(np.hypot(*u))
            if l < c[2] + margin:
                p[:2] = c[:2] + (u / l if l > 1e-6 else np.array([1.0, 0.0])) * (c[2] + margin)
        return p

    def ray(self, o, u):
        """distance to the first column along the ray, very large if it hits none"""
        best = 1e9
        a = float(u[0] ** 2 + u[1] ** 2)
        if a < 1e-9:
            return best
        for c in self.columns:
            m = np.asarray(o[:2], float) - c[:2]
            b = float(m @ u[:2])
            d = b * b - a * (float(m @ m) - c[2] ** 2)
            if d > 0:
                t = (-b - math.sqrt(d)) / a
                if t > 0:
                    best = min(best, t)
        return best

    def covered(self, P, eye):
        """for every point: does a column stand between it and the eye?"""
        P = np.atleast_2d(P)[:, :2]
        eye = np.asarray(eye[:2], float)
        out = np.zeros(len(P), bool)
        for c in self.columns:
            u = P - eye
            t = np.clip(((c[:2] - eye) * u).sum(1) / np.maximum((u * u).sum(1), 1e-6), 0, 1)
            out |= np.hypot(*(eye + t[:, None] * u - c[:2]).T) < c[2]
        return out

    def push_body(self, k, me, v, dt):
        """she is stopped by whatever touches a column first; returns the new place and velocity"""
        z = np.linspace(0.12, 1.7, 9)
        for c in self.columns:
            u = me[:2] - c[:2]
            l = float(np.hypot(*u))
            if l > 1.3 + c[2] or l < 1e-3:
                continue
            P = np.stack([np.full(9, c[0]) - me[0], np.full(9, c[1]) - me[1], z - me[2]], 1)
            e = c[2] - float(k.distance_to(P)[0].min())
            e = max(e, c[2] + 0.12 - l)
            if e > 0:
                u = u / l
                me[:2] += u * min(e, (5 + float(np.hypot(*v))) * dt)
                q = float(v @ u)
                if q < 0:
                    v = v - u * q
        return me, v

    def draw(self, dt):
        """a column between the camera and her becomes see-through"""
        s = self.s
        if not self.nodes or s.cam_state is None:
            return
        eye, me = np.asarray(s.cam_state[0], float), np.array([[s.x, s.y]])
        for x, c in zip(self.nodes, self.columns):
            hides = False
            if s.mode in ('running', 'pause', 'end') and not s.pov and not s.hunting:
                u = me[0] - eye[:2]
                t = float((c[:2] - eye[:2]) @ u) / max(1e-6, float(u @ u))
                hides = t < 0.97 and float(np.hypot(*(eye[:2] + max(0.0, t) * u - c[:2]))) < c[2] + 0.22 and t > -0.4
            x[1] += ((0.05 if hides else 1.0) - x[1]) * (1 - math.exp(-dt * 10))
            x[0].setShaderInput('solid', x[1])
