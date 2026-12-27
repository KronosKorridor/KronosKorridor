"""Parts for cannons, hook pistol, hook and rope: everything is computed from lathed bodies, bevelled profiles and tubes.
A part is (points, normals, colours), three rows make a triangle. Colour: red, green, blue, metallic shine (0..1); glow is stored in the texture coordinate.
"""

import math
import numpy as np

PANEL, STEEL, brighter, RUBBER = (
    (0.030, 0.036, 0.046, 0.55),
    (0.095, 0.115, 0.14, 0.85),
    (0.30, 0.35, 0.40, 0.95),
    (0.016, 0.018, 0.022, 0.08),
)
CYAN, RED = (0.05, 0.75, 1.0, 0.0), (1.0, 0.06, 0.04, 0.0)


def part_load(v, n, color, light=0.0):
    v, n = np.asarray(v, float), np.asarray(n, float)
    return v, n, np.repeat(np.array([color], float), len(v), 0), np.full(len(v), float(light))


def add_trap(*parts):
    return tuple(np.concatenate(x) for x in zip(*parts))


def moved(t, turn=None, place=(0, 0, 0)):
    v, n = (t[0], t[1]) if turn is None else (t[0] @ np.asarray(turn, float).T, t[1] @ np.asarray(turn, float).T)
    return (v + np.asarray(place, float), n, *t[2:])


def spinner(axis_rotation, w):
    a = np.array(axis_rotation, float)
    a /= np.linalg.norm(a)
    C = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(w) * C + (1 - math.cos(w)) * C @ C


def _grid(P, N, color, light):
    """Grid of points (rows, columns, 3) to triangles"""
    corners = [(0, 0), (0, 1), (1, 1), (0, 0), (1, 1), (1, 0)]
    a, b = P.shape[0] - 1, P.shape[1] - 1
    return part_load(
        np.stack([P[i : a + i, j : b + j] for i, j in corners], 2).reshape(-1, 3),
        np.stack([N[i : a + i, j : b + j] for i, j in corners], 2).reshape(-1, 3),
        color,
        light,
    )


def lathe(profil, color, n=40, light=0.0, axis_rotation='y'):
    """Lathed body around the y axis. profile: (y, radius); edges stay sharp"""
    p = np.array(profil, float)
    w = np.linspace(0, 2 * math.pi, n + 1)
    parts = []
    for a, b in zip(p[:-1], p[1:]):
        d = b - a
        if np.hypot(*d) < 1e-7:
            continue
        r, y = -d[0], d[1]
        l = math.hypot(r, y)
        ring = lambda q: np.stack([np.cos(w) * q[1], np.full(n + 1, q[0]), np.sin(w) * q[1]], 1)
        N = np.stack([np.cos(w) * -r / l, np.full(n + 1, -y / l), np.sin(w) * -r / l], 1)
        parts.append(_grid(np.stack([ring(a), ring(b)]), np.stack([N, N]), color, light))
    t = add_trap(*parts)
    return moved(t, [[0, 1, 0], [1, 0, 0], [0, 0, 1]]) if axis_rotation == 'x' else t


def ball(r, color, place=(0, 0, 0)):
    a, b = np.linspace(-math.pi / 2, math.pi / 2, 21), np.linspace(0, 2 * math.pi, 41)
    N = np.stack(
        [np.cos(a)[:, None] * np.cos(b), np.cos(a)[:, None] * np.sin(b), np.repeat(np.sin(a)[:, None], 41, 1)], 2
    )
    return moved(_grid(N * r, N, color, 0.0), None, place)


def profil(outline, width, color, bevel=0.004, light=0.0):
    """Side outline (y, z), convex or slightly hollow, counterclockwise; extruded sideways (x), edges bevelled"""
    p = np.array(outline, float)
    e = np.roll(p, -1, 0) - p
    q = np.stack([e[:, 1], -e[:, 0]], 1)
    q /= np.linalg.norm(q, axis=1)[:, None]
    g = q + np.roll(q, 1, 0)
    g /= np.maximum(0.35, (g * g).sum(1) / 2)[:, None]
    inside = p - g * bevel
    h = width / 2
    m = len(p)
    V, N = [], []

    def quad(a, b, c, d, n):
        V.extend((a, b, c, a, c, d))
        N.extend([np.array(n, float) / np.linalg.norm(n)] * 6)

    for i in range(m):
        j = (i + 1) % m
        n = q[i]
        quad(*[(x, *p[k]) for x, k in ((-h + bevel, i), (h - bevel, i), (h - bevel, j), (-h + bevel, j))], (0, *n))
        for s in (-1, 1):
            quad((s * (h - bevel), *p[i]), (s * (h - bevel), *p[j]), (s * h, *inside[j]), (s * h, *inside[i]), (s, *n))
    center = inside.mean(0)
    free = list(range(m))  # lid: cut ears, so that hollow outlines come out right as well
    cross = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    while len(free) > 2:
        for k in range(len(free)):
            a, b, c = (inside[free[(k + o) % len(free)]] for o in (-1, 0, 1))
            if cross(a, b, c) > 0 and not any(
                min(cross(a, b, x), cross(b, c, x), cross(c, a, x)) > 0 for x in (inside[f] for f in free)
            ):
                break
        for s in (-1, 1):
            V.extend((s * h, *x) for x in (a, b, c))
            N.extend([(s, 0, 0)] * 3)
        free.pop(k)
    return part_load(V, N, color, light)


def tube(P, R, color, n=14, light=0.0, rope=False):
    """Tube along the points P; rope: three twisted strands"""
    P = np.array(P, float)
    R = np.broadcast_to(np.asarray(R, float), len(P))
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    e = np.cross(T, [0.21, 0.31, 0.93])
    e /= np.linalg.norm(e, axis=1)[:, None]
    g = np.cross(T, e)
    w = np.linspace(0, 2 * math.pi, n + 1)
    N = e[:, None] * np.cos(w)[None, :, None] + g[:, None] * np.sin(w)[None, :, None]
    r = np.repeat(R[:, None], n + 1, 1)
    if rope:
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))][:, None]
        r = r * (1 + 0.22 * np.cos(3 * w + l * 260))
        N2 = N + 0.8 * np.sin(3 * w + l * 260)[..., None] * np.cross(T[:, None], N)
        N2 /= np.linalg.norm(N2, axis=2)[..., None]
    return _grid(P[:, None] + N * r[..., None], N2 if rope else N, color, light)


# ---- The things themselves
def cannon():
    """Swivelling barrel with a ball joint; pivot at the origin, shoots along +y. The muzzle lies at MUZZLE"""
    t = [
        ball(0.205, STEEL),
        lathe([(-0.02, 0.2075), (0.02, 0.2075)], PANEL),
        lathe(
            [
                (0.10, 0.0),
                (0.10, 0.150),
                (0.16, 0.158),
                (0.30, 0.158),
                (0.315, 0.146),
                (0.335, 0.146),
                (0.35, 0.158),
                (0.37, 0.158),
                (0.385, 0.118),
                (0.66, 0.108),
                (0.67, 0.128),
                (0.70, 0.134),
                (0.80, 0.134),
                (0.812, 0.126),
                (0.812, 0.098),
            ],
            PANEL,
        ),
        lathe([(0.812, 0.098), (0.62, 0.078), (0.60, 0.0)], RUBBER),
        lathe([(0.8125, 0.100), (0.8135, 0.112), (0.8125, 0.122)], RED, light=1.0),
        lathe([(0.318, 0.1475), (0.332, 0.1475)], RED, light=0.7),
    ]
    for i in range(6):  # cooling fins on the barrel
        y = 0.42 + i * 0.036
        t.append(lathe([(y, 0.112), (y + 0.003, 0.129), (y + 0.013, 0.129), (y + 0.016, 0.112)], STEEL, 32))
    for s in (-1, 1):  # recoil dampers and rails
        t += [
            tube([(s * 0.150, 0.14, -0.055), (s * 0.150, 0.36, -0.055)], 0.027, STEEL),
            tube([(s * 0.150, 0.36, -0.055), (s * 0.136, 0.68, -0.050)], 0.013, brighter),
            tube([(s * 0.150, 0.345, -0.055), (s * 0.150, 0.37, -0.055)], 0.031, PANEL),
        ]
        t.append(
            moved(
                profil([(0.12, -0.028), (0.34, -0.028), (0.34, 0.028), (0.17, 0.040), (0.12, 0.028)], 0.026, STEEL),
                None,
                (s * 0.160, 0, 0.055),
            )
        )
    t.append(
        moved(
            profil([(0.14, 0.0), (0.64, 0.0), (0.60, 0.030), (0.36, 0.052), (0.17, 0.052)], 0.060, STEEL, 0.006),
            None,
            (0, 0, 0.128),
        )
    )
    t.append(
        moved(
            profil([(0.20, 0.0), (0.33, 0.0), (0.33, 0.006), (0.20, 0.006)], 0.018, RED, 0.001, 0.8),
            None,
            (0, 0, 0.1795),
        )
    )
    return add_trap(*t)


SIZE = 0.64  # the cannon is modelled large and scaled down by this much
MUZZLE = 0.84 * SIZE


def pistol():
    """Hook pistol: grip in the hand at the origin, barrel along +y, up is +z. The rope comes out at ROPE"""
    t = [
        profil(
            [
                (-0.105, 0.040),
                (-0.092, 0.022),
                (0.070, 0.022),
                (0.128, 0.034),
                (0.150, 0.046),
                (0.150, 0.074),
                (0.110, 0.090),
                (-0.060, 0.092),
                (-0.100, 0.074),
            ],
            0.044,
            PANEL,
            0.007,
        )
    ]  # housing
    t.append(profil([(-0.070, 0.088), (0.092, 0.088), (0.070, 0.103), (-0.045, 0.104)], 0.026, STEEL, 0.004))
    t.append(
        profil([(-0.030, 0.1035), (0.052, 0.1035), (0.048, 0.1075), (-0.026, 0.1075)], 0.010, CYAN, 0.001, 1.0)
    )  # rail with a light strip
    t.append(
        profil(
            [
                (-0.046, 0.030),
                (-0.080, -0.080),
                (-0.074, -0.094),
                (-0.036, -0.098),
                (-0.028, -0.088),
                (-0.008, 0.000),
                (0.004, 0.030),
            ],
            0.034,
            RUBBER,
            0.008,
        )
    )  # grip
    for i in range(5):
        z = -0.012 - i * 0.014
        y = -0.036 + (z + 0.02) * 0.305
        t.append(
            profil(
                [(y - 0.025, z - 0.003), (y + 0.026, z - 0.003), (y + 0.026, z + 0.003), (y - 0.025, z + 0.003)],
                0.0365,
                PANEL,
                0.001,
            )
        )  # grip grooves
    t.append(profil([(-0.078, -0.092), (-0.034, -0.097), (-0.033, -0.107), (-0.080, -0.103)], 0.038, STEEL, 0.004))
    w = np.linspace(-0.1, math.pi + 0.15, 18)
    t.append(
        tube(np.stack([w * 0, 0.030 + 0.031 * np.cos(-w), 0.018 - 0.040 * np.sin(w)], 1), 0.0036, STEEL, 10)
    )  # trigger guard
    t.append(
        tube(
            [(0, 0.022, 0.024), (0, 0.0155, 0.013), (0, 0.0135, 0.003), (0, 0.0165, -0.006), (0, 0.0235, -0.012)],
            [0.0052, 0.005, 0.0046, 0.004, 0.003],
            brighter,
            10,
        )
    )
    t.append(
        moved(
            lathe(
                [
                    (0.140, 0.0),
                    (0.140, 0.027),
                    (0.150, 0.029),
                    (0.185, 0.029),
                    (0.192, 0.024),
                    (0.232, 0.021),
                    (0.236, 0.024),
                    (0.250, 0.024),
                    (0.254, 0.020),
                    (0.254, 0.0125),
                ],
                STEEL,
            ),
            None,
            (0, 0, 0.060),
        )
    )
    t.append(moved(lathe([(0.254, 0.0125), (0.20, 0.011), (0.20, 0)], RUBBER), None, (0, 0, 0.060)))
    t.append(moved(lathe([(0.160, 0.0296), (0.168, 0.0296)], CYAN, light=1.0), None, (0, 0, 0.060)))
    for a in range(6):  # cooling slots at the front of the barrel
        r = spinner((0, 1, 0), a * math.pi / 3)
        t.append(
            moved(
                moved(profil([(0.196, 0.021), (0.230, 0.019), (0.230, 0.025), (0.196, 0.027)], 0.005, PANEL, 0.001), r),
                None,
                (0, 0, 0.060),
            )
        )
    t.append(
        moved(
            lathe(
                [
                    (-0.034, 0.0),
                    (-0.034, 0.030),
                    (-0.030, 0.034),
                    (-0.024, 0.034),
                    (-0.022, 0.022),
                    (0.022, 0.022),
                    (0.024, 0.034),
                    (0.030, 0.034),
                    (0.034, 0.030),
                    (0.034, 0.0),
                ],
                STEEL,
                axis_rotation='x',
            ),
            None,
            (0, -0.030, 0.058),
        )
    )  # rope drum crosswise in the housing
    for s in (-1, 1):
        t.append(
            moved(
                lathe(
                    [(s * 0.0345, 0.017), (s * 0.0350, 0.021), (s * 0.0345, 0.025)], CYAN, light=0.9, axis_rotation='x'
                ),
                None,
                (0, -0.030, 0.058),
            )
        )
        t.append(
            moved(
                lathe(
                    [(s * 0.034, 0.0), (s * 0.040, 0.0), (s * 0.040, 0.008), (s * 0.034, 0.009)][::s],
                    brighter,
                    6,
                    axis_rotation='x',
                ),
                None,
                (0, -0.030, 0.058),
            )
        )
        t.append(
            moved(
                profil([(0.045, 0.034), (0.118, 0.040), (0.126, 0.060), (0.045, 0.066)], 0.004, STEEL, 0.001),
                None,
                (s * 0.0235, 0, 0),
            )
        )
        t.append(
            moved(
                profil([(0.052, 0.047), (0.104, 0.048), (0.104, 0.052), (0.052, 0.052)], 0.002, CYAN, 0.0003, 0.8),
                None,
                (s * 0.0262, 0, 0),
            )
        )
    t.append(profil([(0.100, 0.088), (0.114, 0.084), (0.110, 0.112), (0.104, 0.112)], 0.005, brighter, 0.001))
    t += [
        moved(
            profil([(-0.062, 0.100), (-0.050, 0.100), (-0.052, 0.113), (-0.060, 0.113)], 0.005, brighter, 0.001),
            None,
            (s * 0.007, 0, 0),
        )
        for s in (-1, 1)
    ]  # rear and front sight
    return add_trap(*t)


ROPE = np.array([0, 0.254, 0.060])


def hook():
    """Four-armed grapnel; the tips point along +y and stick in the wall at y = 0"""
    t = [
        lathe(
            [
                (-0.215, 0.0),
                (-0.215, 0.009),
                (-0.200, 0.017),
                (-0.060, 0.017),
                (-0.050, 0.024),
                (-0.030, 0.024),
                (-0.015, 0.010),
                (-0.010, 0),
            ],
            STEEL,
            24,
        ),
        lathe([(-0.170, 0.0178), (-0.158, 0.0178)], CYAN, 24, 0.9),
    ]
    u = np.linspace(0, 1, 18)
    for i in range(4):
        P = np.stack(
            [0.014 + 0.105 * np.sin(u * 2.35) ** 0.9, -0.045 - 0.085 * np.sin(u * math.pi) + 0.060 * u, u * 0], 1
        )
        P[0, 0] = 0.014
        t.append(
            moved(
                tube(P, np.interp(u, [0, 0.75, 1], [0.0095, 0.0075, 0.0012]), brighter, 10),
                spinner((0, 1, 0), i * math.pi / 2 + 0.5),
            )
        )
    return add_trap(*t)


def rope():
    """One metre of rope along +y, stretched to the right length"""
    P = np.zeros((361, 3))
    P[:, 1] = np.linspace(0, 1, 361)
    return tube(P, 0.0062, (0.055, 0.075, 0.095, 0.25), 10, rope=True)


def build_up(game, mesh, t, parents, name='device'):
    v, n, f, l = t
    p = mesh(
        name,
        np.arange(len(v)).reshape(-1, 3),
        vertex=v,
        normal=n,
        texcoord=np.stack([l, l * 0], 1),
        color=np.clip(np.sqrt(f) * 255, 0, 255),
    )
    p.setShader(game.sh['device'])
    p.setShaderInput('glow', 5.0)
    p.setTwoSided(True)
    p.reparentTo(parents)
    return p
