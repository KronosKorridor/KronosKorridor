"""Concept pictures: python3 scene.py <gameplay|trap|lost|ego> <A|B> target.png [samples] [scale]"""

import bpy, sys, math, random
from mathutils import Vector as V, noise

shot, style, out = sys.argv[1:4]
samples = int(sys.argv[4]) if len(sys.argv) > 4 else 24
scale = int(sys.argv[5]) if len(sys.argv) > 5 else 50
random.seed(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
C = S.collection
P = dict(
    A=dict(
        wall=(0.60, 0.57, 0.52),
        rib=(0.20, 0.21, 0.24),
        floor=(0.16, 0.17, 0.19),
        light=(1, 0.80, 0.56),
        acc=(1, 0.22, 0.03),
        suit=(0.02, 0.30, 0.36),
        fog=(0.5, 0.36, 0.24),
    ),
    B=dict(
        wall=(0.13, 0.17, 0.23),
        rib=(0.05, 0.06, 0.08),
        floor=(0.05, 0.06, 0.08),
        light=(0.42, 0.74, 1),
        acc=(1, 0.05, 0.04),
        suit=(0.85, 0.40, 0.04),
        fog=(0.06, 0.13, 0.22),
    ),
)[style]


def mat(name, col, rough=0.5, metal=0, emit=0, coat=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*col, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    b.inputs['Coat Weight'].default_value = coat
    b.inputs['Coat Roughness'].default_value = 0.12
    if emit:
        b.inputs['Emission Color'].default_value = (*col, 1)
        b.inputs['Emission Strength'].default_value = emit
    return m


WALL = mat('wall', P['wall'], 0.45)
RIB = mat('rib', P['rib'], 0.35, 0.7)
FLOOR = mat('floor', P['floor'], 0.22, 0.2)
LIGHT = mat('light', P['light'], emit=9)
ACC = mat('acc', P['acc'], emit=7)
HOLE = mat('fetch', (0.01, 0.01, 0.012), 0.6)
GOO = mat('goo', (0.012, 0.012, 0.016), 0.30, coat=0.6)
SUIT = mat('suit', P['suit'], 0.5)
DARK = mat('dark', (0.03, 0.035, 0.045), 0.5)
HELM = mat('helmet', (0.8, 0.8, 0.78), 0.25, coat=0.5)
VISOR = mat('visor', (0.02, 0.03, 0.04), 0.05, 0.6)
GO = mat('go', (0.1, 1, 0.45), emit=6)


def mesh(name, v, f, m, smooth=False):
    d = bpy.data.meshes.new(name)
    d.from_pydata(v, [], f)
    d.materials.append(m)
    d.update()
    if smooth:
        d.polygons.foreach_set('use_smooth', [True] * len(d.polygons))
    o = bpy.data.objects.new(name, d)
    C.objects.link(o)
    return o


def mod(o, t, **k):
    x = o.modifiers.new(t, t)
    for a, b in k.items():
        setattr(x, a, b)
    return o


def box(c, s, m, bev=0.02):
    x, y, z = c
    a, b, h = (i / 2 for i in s)
    v = [(x + i * a, y + j * b, z + k * h) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    o = mesh('box', v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], m)
    return mod(o, 'BEVEL', width=bev, segments=2) if bev else o


def tube(a, b, r1, r2, n=20, caps=True):
    a, b = V(a), V(b)
    d = (b - a).normalized()
    u = d.orthogonal().normalized()
    w = d.cross(u)
    v = []
    f = []
    rings = []
    HEIGHT = 5
    if caps:
        rings += [
            (a - d * r1 * math.cos(t), r1 * math.sin(t)) for t in [math.pi / 2 * i / HEIGHT for i in range(HEIGHT)]
        ]
    rings += [(a, r1), (b, r2)]
    if caps:
        rings += [
            (b + d * r2 * math.sin(t), r2 * math.cos(t))
            for t in [math.pi / 2 * i / HEIGHT for i in range(1, HEIGHT + 1)]
        ]
    for c, r in rings:
        v += [
            tuple(c + (u * math.cos(2 * math.pi * i / n) + w * math.sin(2 * math.pi * i / n)) * max(r, 1e-4))
            for i in range(n)
        ]
    for k in range(len(rings) - 1):
        f += [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for i in range(n)]
    f += [tuple(range(n))[::-1], tuple((len(rings) - 1) * n + i for i in range(n))]
    return v, f


def sphere(c, r, seed=0, amp=0.0, sq=(1, 1, 1), seg=48):
    v = []
    f = []
    n = seg
    h = seg // 2
    for j in range(h + 1):
        for i in range(n):
            t = math.pi * j / h
            p = 2 * math.pi * i / n
            d = V((math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)))
            k = r * (
                1
                + amp
                * sum(
                    math.sin(
                        d.dot(V((math.cos(seed * q + q), math.sin(seed * q * 1.7), math.cos(seed * 2.3 + q * 2))))
                        * (1.6 + q * 0.5)
                        + seed * q
                    )
                    for q in (1, 2, 3)
                )
                / 2
            )
            v.append(tuple(V(c) + V((d.x * k * sq[0], d.y * k * sq[1], d.z * k * sq[2]))))
    for j in range(h):
        f += [(j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n) for i in range(n)]
    return v, f


def fuse(parts, m, vox=0.03, it=6, name='fuse'):
    v = []
    f = []
    for a, b in parts:
        o = len(v)
        v += a
        f += [tuple(i + o for i in q) for q in b]
    ob = mesh(name, v, f, m, True)
    mod(ob, 'REMESH', mode='VOXEL', voxel_size=vox, use_smooth_shade=True)
    return mod(ob, 'SMOOTH', factor=0.5, iterations=it)


def goo(balls, vox=0.035, it=7):
    return fuse([sphere(c, r, i + len(balls), 0.05) for i, (c, r) in enumerate(balls)], GOO, vox, it, 'goo')


def ball(c, r, s=0):
    return mesh('ball', *sphere(c, r, s, 0.045), GOO, True)


def strand(a, b, r=0.05):
    a, b = V(a), V(b)
    m = (a + b) / 2 - V((0, 0, 0.06 * (a - b).length))
    q = r * 0.35
    return [tube(a, m, r, q, 14), tube(m, b, q, r, 14)]


# --- Corridor (octagonal) ---
HALF_WIDTH, HEIGHT, CUT = 2.5, 3.7, 1.0
SEGMENT_LENGTH = 3.0
L = 16
prof = [
    (-HALF_WIDTH, 0),
    (-HALF_WIDTH, HEIGHT - CUT),
    (-HALF_WIDTH + CUT, HEIGHT),
    (HALF_WIDTH - CUT, HEIGHT),
    (HALF_WIDTH, HEIGHT - CUT),
    (HALF_WIDTH, 0),
]


def shell(y0, y1, k, m, th=0):
    pr = [(x * (1 - k / HALF_WIDTH), z if z == 0 else z - k) for x, z in prof]
    v = [(x, y, z) for y in (y0, y1) for x, z in pr]
    n = len(pr)
    f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    o = mesh('shell', v, f, m)
    return mod(o, 'SOLIDIFY', thickness=th, offset=1) if th else o


def add_port(side, y, z, opened=True, r=0.26):
    x = side * (HALF_WIDTH - 0.0)
    d = -side
    for a, b, rr, m in (
        (0, 0.07, r + 0.11, RIB),
        (0.0, 0.085, r + 0.035, ACC if opened else RIB),
        (0.0, 0.10, r, HOLE),
    ):
        o = mesh('add_port', *tube((x, y, z), (x + d * b, y, z), rr, rr, 40, False), m)
        mod(o, 'BEVEL', width=0.012, segments=2, limit_method='ANGLE')


ports = []
for s in range(-3, L):
    y = s * SEGMENT_LENGTH
    shell(y + 0.02, y + SEGMENT_LENGTH - 0.02, 0, WALL)
    shell(y - 0.16, y + 0.16, 0.17, RIB, 0.17)
    for sd in (-1, 1):
        box((sd * (HALF_WIDTH - 0.03), y + SEGMENT_LENGTH / 2, 0.22), (0.08, SEGMENT_LENGTH - 0.5, 0.30), RIB)  # base
        box((sd * (HALF_WIDTH - 0.03), y + SEGMENT_LENGTH / 2, 2.52), (0.05, SEGMENT_LENGTH - 0.5, 0.05), RIB)
        o = box((0, 0, 0), (0.05, SEGMENT_LENGTH - 0.7, 0.20), LIGHT, 0.01)
        o.location = (sd * (HALF_WIDTH - CUT / 2 - 0.02), y + SEGMENT_LENGTH / 2, HEIGHT - CUT / 2 - 0.02)
        o.rotation_euler = (0, sd * math.radians(-45) + math.pi / 2 * 0, 0)
        for q in (-0.75, 0.75):
            box((sd * (HALF_WIDTH - 0.012), y + SEGMENT_LENGTH / 2 + q, 1.42), (0.03, 1.18, 1.9), WALL, 0.03)
        op = (s * 2 + (sd > 0)) % 3 != 2
        add_port(sd, y + SEGMENT_LENGTH / 2, 1.45, op)
        ports.append((sd, y + SEGMENT_LENGTH / 2, 1.45, op))
    box((0, y + SEGMENT_LENGTH / 2, -0.05), (2 * HALF_WIDTH, SEGMENT_LENGTH - 0.04, 0.1), FLOOR, 0.015)
    for sd in (-1, 1):
        box(
            (sd * 1.75, y + SEGMENT_LENGTH / 2, 0.004),
            (0.05, SEGMENT_LENGTH - 0.6, 0.012),
            ACC if style == 'B' else LIGHT,
            0,
        )
yE = L * SEGMENT_LENGTH
box((0, yE, HEIGHT / 2), (2 * HALF_WIDTH, 0.2, HEIGHT), RIB)
box((0, yE - 0.15, 1.3), (1.9, 0.1, 2.6), GO, 0.05)
box((0, yE - 0.2, 1.3), (1.6, 0.1, 2.3), WALL, 0.05)


# --- Character ---
def hero(J, loc=(0, 0, 0)):
    O = V(loc)
    g = lambda k: tuple(O + V(J[k]))
    T = lambda a, b, r, q: tube(g(a), g(b), r, q)
    body = [T('hip', 'chest', 0.155, 0.205), T('chest', 'neck', 0.17, 0.08)]
    for s in 'LR':
        body += [
            T('chest', 'sh' + s, 0.13, 0.105),
            T('sh' + s, 'el' + s, 0.095, 0.072),
            T('hip', 'th' + s, 0.14, 0.135),
            T('th' + s, 'kn' + s, 0.13, 0.092),
        ]
    fuse(body, SUIT, 0.018, 5)
    for s in 'LR':
        fuse([T('el' + s, 'ha' + s, 0.078, 0.062), sphere(g('ha' + s), 0.088, seg=20)], DARK, 0.016, 3)
        fuse([T('kn' + s, 'active' + s, 0.098, 0.075), T('active' + s, 'to' + s, 0.09, 0.075)], DARK, 0.016, 3)
    h = V(g('head'))
    f = V(J.get('face', (0, 1, 0))).normalized()
    mesh('helmet', *sphere(h, 0.185, sq=(0.93, 1, 1.08)), HELM, True)
    mesh('visor', *sphere(h + f * 0.045, 0.160, sq=(0.98, 1, 0.72)), VISOR, True)
    b = V(g('chest')) - f * 0.17
    box(tuple(b), (0.24, 0.10, 0.30), DARK, 0.03)
    box(tuple(b - f * 0.055), (0.05, 0.012, 0.2), ACC, 0)


RUN = dict(
    hip=(0, 0, 1.0),
    chest=(0, 0.13, 1.38),
    neck=(0, 0.18, 1.58),
    head=(0, 0.23, 1.76),
    face=(0, 1, -0.05),
    shL=(-0.23, 0.12, 1.46),
    elL=(-0.36, -0.16, 1.24),
    haL=(-0.30, -0.02, 0.98),
    shR=(0.23, 0.14, 1.46),
    elR=(0.36, 0.22, 1.20),
    haR=(0.24, 0.50, 1.36),
    thL=(-0.11, 0.03, 0.93),
    knL=(-0.12, 0.42, 0.78),
    anL=(-0.12, 0.33, 0.36),
    toL=(-0.12, 0.52, 0.30),
    thR=(0.11, -0.02, 0.93),
    knR=(0.12, -0.13, 0.52),
    anR=(0.12, -0.55, 0.36),
    toR=(0.12, -0.62, 0.18),
)
STUCK = dict(
    hip=(0, 0, 0.88),
    chest=(0.05, -0.10, 1.26),
    neck=(0.08, -0.16, 1.45),
    head=(0.10, -0.20, 1.64),
    face=(0.12, -1, 0.12),
    shL=(-0.19, -0.10, 1.36),
    elL=(-0.52, -0.16, 1.42),
    haL=(-0.80, -0.30, 1.62),
    shR=(0.29, -0.10, 1.32),
    elR=(0.60, -0.22, 1.16),
    haR=(0.86, -0.46, 1.28),
    thL=(-0.12, 0, 0.82),
    knL=(-0.26, -0.24, 0.50),
    anL=(-0.32, 0.02, 0.12),
    toL=(-0.36, -0.18, 0.08),
    thR=(0.12, 0, 0.82),
    knR=(0.28, -0.20, 0.48),
    anR=(0.36, 0.10, 0.12),
    toR=(0.42, -0.10, 0.08),
)


def area(loc, red, size, e, col):
    l = bpy.data.lights.new('a', 'AREA')
    l.energy = e
    l.color = col
    l.size = size
    o = bpy.data.objects.new('a', l)
    o.location = loc
    o.rotation_euler = red
    C.objects.link(o)


def cam(p, t, lens, dof=None):
    c = bpy.data.cameras.new('c')
    o = bpy.data.objects.new('c', c)
    C.objects.link(o)
    o.location = p
    o.rotation_euler = (V(t) - V(p)).to_track_quat('-Z', 'Y').to_euler()
    c.lens = lens
    S.camera = o
    if dof:
        c.dof.use_dof = True
        c.dof.focus_distance = dof
        c.dof.aperture_fstop = 2.0


if shot == 'gameplay':
    import character

    j = character.build('run01', (0, 0, 0), 0, extra=character.RUN_CYCLE)
    mid = lambda a, b, t: tuple(V(j(a)).lerp(V(j(b)), t))
    goo(
        [
            (mid('lowerarm01.L', 'wrist.L', 0.55), 0.13),
            (mid('upperleg02.R', 'lowerleg01.R', 0.6), 0.15),
            (mid('lowerleg01.R', 'foot.R', 0.6), 0.14),
        ],
        0.016,
        4,
    )
    for i, (p, r) in enumerate(
        [
            ((-1.75, 3.4, 1.62), 0.15),
            ((-1.05, 2.6, 1.35), 0.23),
            ((1.55, 5.6, 1.9), 0.18),
            ((0.75, 7.2, 1.1), 0.32),
            ((-0.4, 10.5, 1.7), 0.24),
            ((1.9, 11, 1.3), 0.16),
        ]
    ):
        ball(p, r, i)
    goo([((1.55, 2.3, 0.28), 0.42), ((2.0, 2.8, 0.22), 0.33)])
    goo([((-1.6, 7.0, 0.40), 0.55), ((-1.0, 7.6, 0.2), 0.32), ((-2.1, 7.5, 0.9), 0.4)])
    goo([((1.2, 13, 0.45), 0.6), ((1.9, 13.4, 0.7), 0.6)])
    goo([((-2.35, -0.6, 1.0), 0.36)])
    cam((0.95, -4.3, 2.25), (0.12, 3.2, 1.22), 27)
elif shot == 'trap':
    y0 = 1.5
    z = 1.45
    for k, (x, y, r) in enumerate(
        [(-2.25, y0, 0.13), (-1.62, y0 + 0.05, 0.22), (-0.78, y0 + 0.1, 0.35), (0.42, y0 + 0.15, 0.55)]
    ):
        ball((x, y, z - 0.02 * k * k), r, k + 3)
    goo([((1.95, 1.75, 1.45), 0.62), ((2.15, 1.1, 0.75), 0.5), ((2.1, 2.3, 0.6), 0.55)])
    fuse(
        strand((1.6, 1.3, 1.1), (1.0, 1.0, 0.02), 0.10)
        + strand((1.75, 1.0, 0.6), (1.35, 0.6, 0.02), 0.08)
        + [sphere((1.0, 1.0, 0), 0.2, sq=(1.3, 1, 0.25)), sphere((1.35, 0.6, 0), 0.18, sq=(1.3, 1, 0.25))],
        GOO,
        0.015,
        3,
    )
    cam((0.25, -3.1, 1.65), (-0.05, 1.6, 1.25), 24)
elif shot == 'lost':
    hero(STUCK)
    goo(
        [
            ((-0.36, -0.12, 0.32), 0.40),
            ((0.42, -0.02, 0.34), 0.43),
            ((0, 0.28, 0.62), 0.44),
            ((-0.44, 0.12, 0.90), 0.36),
            ((0.44, 0.10, 0.88), 0.35),
            ((-0.82, -0.06, 0.26), 0.33),
            ((0.95, 0.0, 0.30), 0.36),
            ((-0.74, -0.10, 1.42), 0.27),
            ((0.76, -0.22, 1.10), 0.27),
            ((0.06, 0.25, 1.24), 0.33),
            ((-0.02, -0.42, 0.24), 0.29),
            ((-0.10, -0.22, 0.92), 0.21),
            ((-0.42, 0.25, 1.32), 0.26),
            ((0.48, 0.2, 1.40), 0.25),
            ((-0.24, -0.27, 0.52), 0.25),
            ((0.27, -0.25, 0.50), 0.25),
            ((-1.2, 0.3, 0.2), 0.27),
            ((1.4, 0.25, 0.22), 0.28),
        ],
        0.028,
        6,
    )
    fuse(
        strand((-0.82, -0.05, 1.4), (-2.45, 0.2, 2.1), 0.09)
        + strand((0.85, -0.15, 1.1), (2.45, 0.1, 1.75), 0.09)
        + strand((0.3, 0.3, 1.4), (0.9, 0.5, 3.65), 0.07)
        + strand((-0.8, 0, 1.3), (-1.7, -0.6, 0.0), 0.08),
        GOO,
        0.016,
        3,
    )
    ball((-1.35, 1.6, 1.9), 0.27, 4)
    ball((1.5, 2.2, 1.5), 0.33, 5)
    goo([((-1.8, 3, 0.45), 0.6), ((-2.1, 2.4, 0.3), 0.45)])
    goo([((1.7, 4, 0.5), 0.65)])
    cam((-0.75, -3.3, 1.0), (0.05, 0, 1.08), 30)
elif shot == 'ego':

    def arm(el, ha, side):
        E, Hn = V(el), V(ha)
        d = (Hn - E).normalized()
        rt = d.cross(V((0, 0, 1))).normalized()
        up = rt.cross(d)
        m = E.lerp(Hn, 0.62)
        fuse([tube(E, m, 0.085, 0.066)], SUIT, 0.010, 3)
        c = mesh('cuff', *tube(m - d * 0.02, m + d * 0.05, 0.078, 0.074, 32, False), RIB)
        mod(c, 'BEVEL', width=0.01, segments=2, limit_method='ANGLE')
        pr = [tube(m, Hn, 0.060, 0.046)]
        for k in range(4):  # palm + fingers
            b = Hn + d * 0.10 + rt * (k - 1.5) * 0.031
            pr.append(tube(Hn + rt * (k - 1.5) * 0.018, b, 0.034, 0.024))
            sp = rt * (k - 1.5) * 0.016
            q = b + d * 0.055 + sp + up * 0.008
            pr += [tube(b, q, 0.021, 0.019), tube(q, q + d * 0.040 + sp * 0.6 - up * 0.022, 0.019, 0.015)]
        t = Hn + d * 0.035 - rt * side * 0.062
        pr += [tube(Hn - rt * side * 0.02, t, 0.032, 0.022), tube(t, t + d * 0.055 - rt * side * 0.018, 0.021, 0.016)]
        fuse(pr, DARK, 0.006, 3)

    arm((-0.52, 0.10, 1.10), (-0.30, 0.66, 1.42), -1)
    arm((0.54, 0.02, 1.02), (0.33, 0.60, 1.30), 1)
    goo([((-0.47, 0.34, 1.25), 0.12), ((-0.38, 0.45, 1.22), 0.08), ((0.50, 0.28, 1.10), 0.13)], 0.012, 4)
    for i, (p, r) in enumerate(
        [
            ((-0.75, 2.4, 1.75), 0.26),
            ((1.0, 3.6, 1.5), 0.3),
            ((-1.7, 5, 1.5), 0.18),
            ((0.2, 7.5, 1.6), 0.28),
            ((1.8, 8.4, 1.5), 0.18),
        ]
    ):
        ball(p, r, i)
    goo([((-1.6, 6.6, 0.4), 0.6), ((-2.1, 7.2, 0.6), 0.5)])
    goo([((1.6, 4.8, 0.3), 0.45)])
    goo([((0.9, 12, 0.4), 0.6)])
    cam((0, -0.35, 1.68), (0.05, 5, 1.38), 21)

# --- Light / render ---
for s in range(-2, L, 2):
    area((0, s * SEGMENT_LENGTH + 1.5, HEIGHT - 0.08), (0, 0, 0), 1.6, 55 if style == 'A' else 40, P['light'])
area(
    (-1.5, -4.5, 3),
    (math.radians(50), 0, math.radians(-18)),
    1.5,
    70,
    (1, 0.95, 0.9) if style == 'A' else (0.6, 0.8, 1),
)
w = bpy.data.worlds.new('w')
S.world = w
w.use_nodes = True
bg = next((n for n in w.node_tree.nodes if n.type == 'BACKGROUND'), None)
if bg:
    bg.inputs[0].default_value = (*P['fog'], 1)
    bg.inputs[1].default_value = 0.25
S.render.engine = 'CYCLES'
cy = S.cycles
cy.samples = samples
cy.use_denoising = True
cy.denoiser = 'OPENIMAGEDENOISE'
cy.max_bounces = 5
cy.sample_clamp_indirect = 4
S.render.threads_mode = 'AUTO'
S.view_settings.view_transform = 'AgX'
S.view_settings.look = 'AgX - Medium High Contrast'
S.view_settings.exposure = 0.2 if style == 'A' else 0.7
S.render.resolution_x = 1920
S.render.resolution_y = 1080
S.render.resolution_percentage = scale
S.render.filepath = out
bpy.ops.render.render(write_still=True)
