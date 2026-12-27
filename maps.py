"""Maps: other surroundings for every mode. A map consists of pieces 3 m long that replace the walls and the ceiling of the corridor:
`wall(p, variant)` is built with its surface at x = 0, the room lies at x < 0 and everything behind it at x > 0; y runs from -1.5 to 1.5, z upwards.
`roof(p, half, variant)` covers the room from -half to +half. Holes, floor and rules stay the same, so a new map works in every mode at once.

To add one, write a wall and a roof function and enter them in MAPS. See docs/EXTENDING.md."""

import math
import numpy as np

HOLE_Z, L = 1.45, 1.5  # height of the cannon holes; half the length of a piece
WALL, RIB, DARK, BLACK, STEEL = (0.13, 0.17, 0.23), (0.05, 0.06, 0.08), (0.02, 0.025, 0.035), (0.004, 0.004, 0.006), (0.30, 0.34, 0.40)
ICE, CYAN, RED, GREEN = (0.60, 0.85, 1.0), (0.12, 0.55, 1.0), (1.0, 0.06, 0.04), (0.08, 1.0, 0.42)


class Parts:
    """collects boxes, pipes and spheres and turns them into one mesh; glow > 0 makes a part shine"""

    def __init__(self):
        self.V, self.N, self.F, self.C, self.G, self.count = [], [], [], [], [], 0

    def add(self, V, N, F, color, metal=0.25, glow=0.0):
        n = len(V)
        self.V.append(V)
        self.N.append(N)
        self.F.append(np.asarray(F) + self.count)
        self.C.append(np.tile(np.sqrt(np.clip([*color, metal], 0, 1)) * 255, (n, 1)))
        self.G.append(np.tile([glow, 0.0], (n, 1)))
        self.count += n

    def box(self, a, b, color=WALL, metal=0.25, glow=0.0, turn=0.0, around=(0, 0)):
        """turn: rotated around the y axis at the point `around` (x, z)"""
        a, b = np.minimum(a, b).astype(float), np.maximum(a, b).astype(float)
        V, N, F = [], [], []
        for i in range(3):
            for s in (0, 1):
                j, k = (i + 1) % 3, (i + 2) % 3
                e = np.zeros((4, 3))
                e[:, i] = (a, b)[s][i]
                e[:, j] = [a[j], b[j], b[j], a[j]] if s else [a[j], a[j], b[j], b[j]]
                e[:, k] = [a[k], a[k], b[k], b[k]] if s else [a[k], b[k], b[k], a[k]]
                n = np.zeros(3)
                n[i] = 2 * s - 1
                q = 4 * len(V)
                F += [(q, q + 1, q + 2), (q, q + 2, q + 3)]
                V.append(e)
                N.append(np.repeat(n[None], 4, 0))
        V, N = np.concatenate(V), np.concatenate(N)
        if turn:
            c, s = math.cos(turn), math.sin(turn)
            M, o = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), np.array([around[0], 0, around[1]])
            V, N = (V - o) @ M.T + o, N @ M.T
        self.add(V, N, F, color, metal, glow)

    def tube(self, a, b, r, color=WALL, metal=0.4, glow=0.0, r2=None, n=20, caps=True):
        a, b, r2 = np.array(a, float), np.array(b, float), r if r2 is None else r2
        u = (b - a) / np.linalg.norm(b - a)
        x = np.cross(u, [0, 0, 1.0] if abs(u[2]) < 0.9 else [1.0, 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(u, x)
        w = np.linspace(0, 2 * math.pi, n + 1)
        d = np.outer(np.cos(w), x) + np.outer(np.sin(w), y)
        i = np.arange(n)
        F = np.concatenate([np.stack([i, i + 1, i + n + 2], 1), np.stack([i, i + n + 2, i + n + 1], 1)])
        self.add(np.concatenate([a + d * r, b + d * r2]), np.concatenate([d, d]), F, color, metal, glow)
        for p, rr, s in ((a, r, -1), (b, r2, 1)) if caps else ():
            f = np.stack([i * 0, i + 1, i + 2], 1)
            self.add(np.concatenate([[p], p + d * rr]), np.tile(u * s, (n + 2, 1)), f[:, ::s], color, metal, glow)

    def ball(self, c, r, color=(0.010, 0.012, 0.018), metal=0.55, rows=9):
        w, h = np.meshgrid(np.linspace(0, 2 * math.pi, 2 * rows + 1), np.linspace(-math.pi / 2, math.pi / 2, rows + 1))
        N = np.stack([np.cos(h) * np.cos(w), np.cos(h) * np.sin(w), np.sin(h)], -1).reshape(-1, 3)
        k = 2 * rows + 1
        F = [q for i in range(rows) for j in range(2 * rows) for a in [i * k + j] for q in ((a, a + 1, a + k + 1), (a, a + k + 1, a + k))]
        self.add(N * r + c, N, F, color, metal)

    def arc(self, c, r, thick, height, a0, a1, color, metal=0.3, glow=0.0, n=24):
        """piece of a ring lying flat"""
        w = np.linspace(a0, a1, n + 1)
        d = np.stack([np.cos(w), np.sin(w), 0 * w], 1)
        i = np.arange(n)
        quad = lambda o: np.concatenate([np.stack([i, i + 1, i + o + 1], 1), np.stack([i, i + o + 1, i + o], 1)])
        up = np.array([0, 0, height])
        for P, Q, N in (
            (d * r, d * r + up, d),
            (d * (r - thick), d * (r - thick) + up, -d),
            (d * (r - thick) + up, d * r + up, d * 0 + [0, 0, 1.0]),
            (d * (r - thick), d * r, d * 0 - [0, 0, 1.0]),
        ):
            self.add(np.concatenate([P, Q]) + c, np.concatenate([N, N]), quad(n + 1), color, metal, glow)

    def node(self, mesh, shader):
        p = mesh(
            'map',
            np.concatenate(self.F),
            vertex=np.concatenate(self.V),
            normal=np.concatenate(self.N),
            texcoord=np.concatenate(self.G),
            color=np.concatenate(self.C),
        )
        p.setShader(shader)
        p.setShaderInput('glow', 1.0)
        p.setTwoSided(True)
        return p


# ---- Shared parts
def hole(p):
    """rim and dark mouth of a cannon hole; the red ring in front of it comes from the game"""
    p.tube((-0.015, 0, HOLE_Z), (0.10, 0, HOLE_Z), 0.47, RIB, 0.5, n=32)
    p.tube((-0.07, 0, HOLE_Z), (0.05, 0, HOLE_Z), 0.36, RIB, 0.5, n=32)
    p.tube((-0.102, 0, HOLE_Z), (0.05, 0, HOLE_Z), 0.262, BLACK, 0.0, n=32)  # just in front of the ring


def panel(p, a, b, z0, z1, color=WALL):
    """wall plate with a joint around it"""
    p.box((0.05, a, z0), (0.16, b, z1), DARK)
    p.box((0.0, a + 0.03, z0 + 0.03), (0.10, b - 0.03, z1 - 0.03), color)


def skirting(p, color=RED, glow=3.2):
    p.box((-0.05, -L, 0), (0.10, L, 0.16), RIB)
    p.box((-0.056, -L, 0.09), (-0.04, L, 0.115), color, glow=glow)


def seeded(variant):
    return np.random.default_rng(11 + variant)


# ---- Hangar: low armoured walls, above them the high hall with its big towers
def hangar_wall(p, variant):
    skirting(p)
    hole(p)
    for a, b in ((-L, -0.52), (0.52, L)):
        panel(p, a, b, 0.16, 2.35)
    panel(p, -0.52, 0.52, 0.16, 0.92, RIB)
    panel(p, -0.52, 0.52, 1.98, 2.35, RIB)
    p.box((-0.06, -L, 2.35), (0.5, L, 2.62), RIB)
    p.box((-0.066, -L, 2.46), (-0.05, L, 2.50), ICE, glow=4.0)
    for y in (-L, L):
        p.box((-0.05, y - 0.09, 0), (0.2, y + 0.09, 2.5), RIB)
    p.box((0.3, -L, 2.45), (8.6, L, 2.55), RIB)
    # the hall behind: outer wall, slanting beam, light strips
    p.box((8.4, -L, 2.5), (8.6, L, 8.2), WALL)
    p.box((8.30, -L + 0.2, 6.6), (8.40, L - 0.2, 6.76), ICE, glow=4.0)
    p.box((8.30, -L + 0.2, 3.1), (8.40, L - 0.2, 3.18), RED, glow=3.0)
    p.box((8.0, -L - 0.2, 2.5), (8.5, -L + 0.2, 8.6), RIB)
    r = seeded(variant)
    if variant == 1:  # cannon tower
        p.tube((3.6, 0, 2.5), (3.6, 0, 4.6), 1.0, WALL, 0.3, r2=0.70, n=10)
        p.arc((3.6, 0, 4.5), 0.80, 0.10, 0.12, 0, 2 * math.pi, RED, glow=3.0)
        p.ball((3.6, 0, 5.2), 0.75, WALL, 0.35, rows=12)
        d = np.array([-0.93, 0, -0.36])
        o = np.array([3.6, 0, 5.2])
        p.tube(o, o + d * 2.1, 0.36, STEEL, 0.6, r2=0.28)
        p.tube(o + d * 1.75, o + d * 2.2, 0.40, RIB)
        p.tube(o + d * 2.16, o + d * 2.23, 0.36, RED, glow=3.5)
        p.tube(o + d * 2.2, o + d * 2.25, 0.27, BLACK, 0.0)
    elif variant == 2:  # stacked crates
        for x, y, z, s in ((1.7, -0.6, 2.55, 1.15), (2.9, 0.5, 2.55, 1.3), (2.2, -0.1, 3.75, 1.0)):
            p.box((x - s / 2, y - s / 2, z), (x + s / 2, y + s / 2, z + s), WALL, 0.3)
            for q in (0.08, 0.82):
                p.box((x - s * 0.515, y - s * 0.515, z + s * q), (x + s * 0.515, y + s * 0.515, z + s * (q + 0.1)), RIB)
            p.box((x - s * 0.52, y - s * 0.25, z + s * 0.48), (x + s * 0.52, y + s * 0.25, z + s * 0.52), CYAN, glow=3.0)
    elif variant == 3:
        for _ in range(3):
            q = r.uniform(0.45, 0.85)
            p.ball((r.uniform(1.4, 5.5), r.uniform(-0.8, 0.8), 2.5 + q * 0.85), q, rows=12)


def hangar_roof(p, half, variant):
    w = half + 8.6
    p.box((-w, -L, 9.7), (w, L, 9.9), DARK)
    for s in (-1, 1):  # slanting roof
        p.box((s * (w - 2.4), -L, 8.85), (s * (w + 0.2), L, 8.95), DARK, turn=s * 0.62, around=(s * (w - 1.1), 8.9))
        p.box((s * (w - 3.0), -L - 0.18, 8.5), (s * (w + 0.2), -L + 0.18, 9.1), RIB, turn=s * 0.62, around=(s * (w - 1.1), 8.8))
    p.box((-w + 1.8, -L - 0.18, 9.0), (w - 1.8, -L + 0.18, 9.7), RIB)
    n = max(1, round(w / 5))
    for i in range(-n, n + 1):
        x = i * (w - 3) / (n + 0.5)
        p.box((x - 1.3, -0.17, 9.4), (x + 1.3, 0.17, 9.5), ICE, glow=5.0)


# ---- Ball depot: shelves full of balls to the left and right
def depot_wall(p, variant):
    skirting(p, CYAN, 3.0)
    hole(p)
    r = seeded(variant)
    p.box((0.9, -L, 0), (1.0, L, 3.6), DARK)
    p.tube((0.08, 0, HOLE_Z), (0.9, 0, HOLE_Z), 0.44, RIB)
    for s in (-1, 1):  # posts and the plate that carries the hole
        p.box((-0.03, s * L - 0.07, 0), (0.12, s * L + 0.07, 3.6), STEEL, 0.6)
        p.box((0.0, s * 0.62 - 0.04, 0), (0.10, s * 0.62 + 0.04, 3.6), RIB)
    for z in (0.16, 1.24, 2.36, 3.42):
        p.box((-0.03, -L, z - 0.05), (0.95, L, z + 0.04), STEEL, 0.6)
        p.box((-0.036, -L, z - 0.022), (-0.02, L, z + 0.012), CYAN if z != 2.36 else ICE, glow=3.0)
    for z, h in ((0.20, 1.0), (1.28, 1.0), (2.40, 0.96)):
        for y in (-1.06, 1.06) + ((0.0,) if z != 1.28 else ()):
            if r.random() < 0.9:
                q = r.uniform(0.33, 0.41) if y else r.uniform(0.36, 0.45)
                p.ball((0.47, y + r.uniform(-0.03, 0.03), z + q * 0.97), q)


def depot_roof(p, half, variant):
    p.box((-half - 1, -L, 3.95), (half + 1, L, 4.05), DARK)
    p.box((-half - 1, -L - 0.10, 3.60), (half + 1, -L + 0.10, 3.95), RIB)
    n = max(1, round(half / 2.6))
    for i in range(n):
        x = (i - (n - 1) / 2) * 2 * half / n
        p.box((x - 0.9, -0.14, 3.80), (x + 0.9, 0.14, 3.88), ICE, glow=5.0)
    for x in (-half * 0.5, half * 0.5):  # overhead conveyor with balls hanging from it
        p.box((x - 0.06, -L, 3.68), (x + 0.06, L, 3.76), STEEL, 0.7)
        p.box((x - 0.065, -L, 3.70), (x + 0.065, L, 3.71), RED, glow=2.0)


# ---- Laboratory: glass tanks in niches, monitors, pipes
def lab_wall(p, variant):
    skirting(p, CYAN, 3.0)
    hole(p)
    panel(p, -0.55, 0.55, 0.16, 0.92, RIB)
    panel(p, -0.55, 0.55, 1.98, 3.6, WALL)
    r = seeded(variant)
    for s in (-1, 1):
        a, b = sorted((s * 0.55, s * L))
        m = (a + b) / 2
        p.box((-0.02, s * 0.58 - 0.05, 0), (0.95, s * 0.58 + 0.05, 3.6), RIB)
        if (variant + (s > 0)) % 2:  # tank
            p.box((0.85, a, 0), (0.95, b, 3.6), DARK)
            p.tube((0.46, m, 0.1), (0.46, m, 0.55), 0.44, RIB, 0.5)
            p.tube((0.46, m, 2.75), (0.46, m, 3.6), 0.44, RIB, 0.5)
            for z in (0.56, 2.68):
                p.tube((0.46, m, z), (0.46, m, z + 0.06), 0.45, CYAN if variant != 3 else RED, glow=3.5)
            p.tube((0.46, m, 0.6), (0.46, m, 2.7), 0.36, (0.02, 0.10, 0.17), 0.8, caps=False)
            for w in range(-1, 2, 2):  # light edges of the glass
                p.box((0.055, m + w * 0.17 - 0.012, 0.66), (0.065, m + w * 0.17 + 0.012, 2.6), (0.25, 0.65, 0.9), glow=0.8)
            for _ in range(4):
                q = r.uniform(0.07, 0.19)
                p.ball((0.10 + q * 0.4, m + r.uniform(-0.12, 0.12), r.uniform(0.9, 2.5)), q, rows=7)
        else:  # monitor
            panel(p, a, b, 0.16, 3.6)
            p.box((-0.03, m - 0.40, 1.35), (0.02, m + 0.40, 2.05), RIB)
            p.box((-0.036, m - 0.37, 1.38), (-0.028, m + 0.37, 2.02), (0.01, 0.05, 0.09), glow=1.0)
            for i in range(6):
                h = r.uniform(0.08, 0.45)
                p.box((-0.042, m - 0.31 + i * 0.11, 1.45), (-0.035, m - 0.25 + i * 0.11, 1.45 + h), CYAN if i != 4 else GREEN, glow=2.4)
    p.box((-0.04, -L - 0.08, 0), (0.12, -L + 0.08, 3.6), RIB)


def lab_roof(p, half, variant):
    p.box((-half - 1, -L, 3.70), (half + 1, L, 3.80), WALL)
    p.box((-half - 1, -L - 0.09, 3.56), (half + 1, -L + 0.09, 3.72), RIB)
    p.box((-0.75, -1.1, 3.62), (0.75, 1.1, 3.71), RIB)
    p.box((-0.65, -1.0, 3.60), (0.65, 1.0, 3.625), ICE, glow=4.5 if variant != 2 else 1.6)
    for s in (-1, 1):
        for i, q in enumerate((0.10, 0.07, 0.05)):
            x = s * (half - 0.45 - i * 0.28)
            p.tube((x, -L, 3.60 - q * 0.4), (x, L, 3.60 - q * 0.4), q, (WALL, STEEL, RIB)[i], 0.5, n=12, caps=False)
            p.tube((x, 0.4, 3.60 - q * 0.4), (x, 0.52, 3.60 - q * 0.4), q * 1.3, RIB, 0.5, n=12)


# ---- Reactor hall: low parapet, behind it the round reactor shaft with glowing rings
def reactor_wall(p, variant):
    skirting(p)
    hole(p)
    panel(p, -0.62, 0.62, 0.16, 0.92, RIB)
    p.box((0.0, -0.62, 0.92), (0.16, -0.46, 2.0), RIB)
    p.box((0.0, 0.46, 0.92), (0.16, 0.62, 2.0), RIB)
    p.box((0.0, -0.62, 1.94), (0.16, 0.62, 2.1), RIB)
    for s in (-1, 1):  # railing: free view into the shaft
        a, b = sorted((s * 0.62, s * L))
        panel(p, a, b, 0.16, 0.62)
        for z in (0.85, 1.12, 2.04):
            p.tube((0.05, a, z), (0.05, b, z), 0.025, STEEL, 0.7, n=8, caps=False)
        p.box((-0.02, s * L - 0.05, 0), (0.12, s * L + 0.05, 2.1), RIB)
    p.box((-0.03, -L, 2.08), (0.18, L, 2.16), CYAN, glow=1.6)
    p.box((9.0, -L, -5.0), (9.2, L, 14), WALL)  # far side of the shaft
    for z in (-3.0, 0.4, 3.8, 7.2, 10.6):
        p.box((8.7, -L, z), (9.0, L, z + 0.4), RIB)
        p.box((8.66, -L, z + 0.14), (8.72, L, z + 0.24), CYAN if z != 0.4 else RED, glow=3.0)
        if (variant + int(z)) % 2:
            p.tube((8.8, 0, z + 1.9), (9.0, 0, z + 1.9), 0.62, RED, glow=2.6)
            p.tube((8.76, 0, z + 1.9), (9.0, 0, z + 1.9), 0.52, BLACK, 0.0)
    p.box((0.1, -L, -5.2), (9.2, L, -5.0), (0.02, 0.05, 0.10), 0.9)
    if variant == 1:  # reactor column
        p.tube((4.6, 0, -5), (4.6, 0, 14), 1.05, RIB, 0.5, n=32, caps=False)
        for z in range(-4, 14, 2):
            p.arc((4.6, 0, z), 1.35, 0.32, 0.55, 0, 2 * math.pi, WALL, n=36)
            p.arc((4.6, 0, z + 0.72), 1.20, 0.15, 0.20, 0, 2 * math.pi, ICE if z % 4 else RED, glow=4.0, n=36)
    elif variant == 3:  # catwalk
        p.box((0.2, -0.7, -1.2), (9, 0.7, -1.1), RIB)
        for y in (-0.7, 0.7):
            p.tube((0.2, y, -0.1), (9, y, -0.1), 0.03, STEEL, 0.7, n=8)
            p.box((0.2, y - 0.03, -1.16), (9, y + 0.03, -1.10), CYAN, glow=2.6)
    r = seeded(variant)
    for _ in range(3):
        q = r.uniform(0.4, 1.0)
        p.ball((r.uniform(1.5, 7.5), r.uniform(-0.6, 0.6), -5 + q * 0.7), q, rows=10)


def reactor_roof(p, half, variant):
    w = half + 9.2
    p.box((-w, -L, 14.0), (w, L, 14.2), DARK)
    p.box((-w, -L - 0.2, 13.2), (w, -L + 0.2, 14.0), RIB)
    for s in (-1, 1):  # light beams along the platform
        x = s * half * 0.62
        p.box((x - 0.16, -L, 4.55), (x + 0.16, L, 4.75), RIB)
        p.box((x - 0.10, -L + 0.15, 4.52), (x + 0.10, L - 0.15, 4.56), ICE, glow=5.0)
        p.box((x - 0.05, -0.05, 4.7), (x + 0.05, 0.05, 14), RIB)


# ---- Tower: at the bottom of a high shaft, platforms and lights far above
def tower_wall(p, variant):
    skirting(p)
    hole(p)
    r = seeded(variant)
    H = 22
    p.box((-0.04, -L - 0.11, 0), (0.3, -L + 0.11, H), RIB)
    for a, b in ((-L, -0.55), (0.55, L)):
        panel(p, a, b, 0.16, 3.3)
    panel(p, -0.55, 0.55, 0.16, 0.92, RIB)
    panel(p, -0.55, 0.55, 1.98, 3.3)
    for z in range(0, 5):
        z0 = 3.3 + z * 3.8
        p.box((-0.10, -L, z0), (0.3, L, z0 + 0.35), RIB)
        p.box((-0.115, -L, z0 + 0.13), (-0.09, L, z0 + 0.21), ICE if z != 1 else RED, glow=4.0)
        panel(p, -L, L, z0 + 0.35, z0 + 3.8)
        if (z + variant) % 2:
            p.tube((-0.06, 0, z0 + 2.1), (0.1, 0, z0 + 2.1), 0.52, RIB, n=28)
            p.tube((-0.07, 0, z0 + 2.1), (0.1, 0, z0 + 2.1), 0.42, RED, glow=2.8, n=28)
            p.tube((-0.08, 0, z0 + 2.1), (0.1, 0, z0 + 2.1), 0.34, BLACK, 0.0, n=28)
    z = 4.6 + 3.8 * (variant % 4)  # platform with balls on it
    p.box((-1.7, -1.2, z), (0.05, 1.2, z + 0.18), RIB)
    p.box((-1.74, -1.2, z + 0.04), (-1.69, 1.2, z + 0.14), CYAN if variant % 2 else RED, glow=3.2)
    p.tube((0.0, 0, z - 1.1), (-1.4, 0, z), 0.07, STEEL, 0.6, n=8)
    q = r.uniform(0.35, 0.6)
    p.ball((-0.8, r.uniform(-0.5, 0.5), z + 0.16 + q * 0.9), q)


def tower_roof(p, half, variant):
    p.box((-half - 0.4, -L, 22), (half + 0.4, L, 22.2), DARK)
    n = max(1, round(half / 3))
    for i in range(n):
        x = (i - (n - 1) / 2) * 2 * half / n
        p.box((x - 0.9, -1.2, 21.8), (x + 0.9, 1.2, 21.95), ICE, glow=6.0)
    if variant % 2:  # cross beam with a cable
        p.box((-half, -0.12, 10.6), (half, 0.12, 10.9), RIB)
        p.tube((half * 0.35, 0, 5.2), (half * 0.35, 0, 10.6), 0.03, STEEL, 0.6, n=8)
        p.ball((half * 0.35, 0, 4.9), 0.42)


# ---- Pillar Hall: half columns along the walls; the free-standing ones come from pillars.py
def pillars_wall(p, variant):
    skirting(p, CYAN)
    hole(p)
    for a, b in ((-L, -0.55), (0.55, L)):
        panel(p, a, b, 0.16, 3.6)
        p.box((-0.012, a + 0.16, 2.55), (0.02, b - 0.16, 2.58), CYAN if variant % 2 else ICE, glow=1.8)
    panel(p, -0.55, 0.55, 0.16, 0.92, RIB)
    panel(p, -0.55, 0.55, 1.98, 3.6)
    p.tube((0.06, -L, 0), (0.06, -L, 3.7), 0.17, WALL, 0.5, n=24, caps=False)
    for z, h in ((0, 0.28), (3.2, 0.5)):
        p.tube((0.06, -L, z), (0.06, -L, z + h), 0.22, RIB, 0.6, n=24)
    p.tube((0.06, -L, 1.655), (0.06, -L, 1.685), 0.178, RED, glow=2.6, n=24)


def pillars_roof(p, half, variant):
    p.box((-half - 1, -L, 3.68), (half + 1, L, 3.80), DARK)
    p.box((-half - 1, -L - 0.13, 3.50), (half + 1, -L + 0.13, 3.70), RIB)
    n = max(2, round(half / 1.7))
    for i in range(n):
        x = (i - (n - 1) / 2) * 2 * half / n
        p.box((x - 0.13, -L, 3.52), (x + 0.13, L, 3.70), RIB)
        if i < n - 1:
            m = x + half / n
            p.box((m - 0.42, -0.75, 3.62), (m + 0.42, 0.75, 3.70), RIB)
            p.box((m - 0.34, -0.67, 3.60), (m + 0.34, 0.67, 3.63), ICE, glow=4.0)


VARIANTS = 4
MAPS = {  # key: name, wall, roof, height up to which balls can fly, extra pieces behind the corners
    'corridor': ('Corridor', None, None, 3.55, 0),
    'hangar': ('Hangar', hangar_wall, hangar_roof, 9.0, 3),
    'depot': ('Ball Depot', depot_wall, depot_roof, 3.55, 1),
    'lab': ('Laboratory', lab_wall, lab_roof, 3.55, 1),
    'reactor': ('Reactor', reactor_wall, reactor_roof, 13.0, 3),
    'pillars': ('Pillar Hall', pillars_wall, pillars_roof, 3.55, 1),
    'tower': ('Tower', tower_wall, tower_roof, 20.0, 0),
}


class Maps:
    def __init__(self, game, mesh):
        self.s, self.mesh = game, mesh
        self.walls, self.roofs = {}, {}
        self.active = None

    def wall(self, name, i):
        """the pieces are built once and then only placed; which one comes where depends on its number"""
        k = name, i % VARIANTS
        if k not in self.walls:
            p = Parts()
            MAPS[name][1](p, k[1])
            self.walls[k] = p.node(self.mesh, self.s.sh['device'])
        return self.walls[k]

    def roof(self, name, half, i):
        k = name, round(half, 3), i % VARIANTS
        if k not in self.roofs:
            if len(self.roofs) > 60:
                self.roofs.clear()
            p = Parts()
            MAPS[name][2](p, half, k[2])
            self.roofs[k] = p.node(self.mesh, self.s.sh['device'])
        return self.roofs[k]

    def piece(self, parent, name, half, i):
        """both walls and the roof of a piece of corridor, its middle at y = 0 of a new node"""
        n = parent.attachNewNode('map_piece')
        for s in (-1, 1):
            p = n.attachNewNode('wall')
            p.setPos(s * half, 0, 0)
            p.setH(0 if s > 0 else 180)
            self.wall(name, i * 2 + (s > 0) + (i // 2)).instanceTo(p)
        self.roof(name, half, i).instanceTo(n)
        return n

    def end_walls(self, parent, name, wide, long, spacing):
        """the two short sides of a chamber"""
        m = math.ceil((wide - spacing / 2) / spacing) + MAPS[name][4]
        for s in (-1, 1):
            for i in range(-m, m + 1):
                p = parent.attachNewNode('end_wall')
                p.setPos(i * spacing, s * long, 0)
                p.setH(90 * s)
                self.wall(name, i + 5 * (s > 0) + 8).instanceTo(p)
