"""Realistic runner made from MakeHuman data (body, skeleton, skin) for Blender."""

import bpy, json, math, os, re
import numpy as np

D = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'sources', 'makehuman', 'data', ''
)  # see README, section "Regenerating the data"
B = np.load(D + '3dobjs/base.npz')
T = np.load(D + 'targets.npz')

V_DEPTH = -0.60
ORD = 'XYZ'


def quads(z):
    return [tuple(dict.fromkeys(map(int, f))) for f in z['fvert']]


def morph(v, name, w):
    k = 'targets/' + name
    if k + '.index' not in T.files:
        print('MISSING', name)
        return
    v[T[k + '.index']] += T[k + '.vector'].astype(np.float32) * (1e-3 if T[k + '.vector'].dtype.kind == 'i' else 1) * w


REST = B['coord'].astype(np.float64).copy()
m = 'macrodetails/'
morph(REST, m + 'caucasian-female-young', 1)
for mu, w in (('average', 0.55), ('max', 0.45)):
    morph(REST, f'{m}universal-female-young-{mu}muscle-averageweight', w)
    morph(REST, f'{m}proportions/female-young-{mu}muscle-averageweight-idealproportions', 0.55 * w)
    morph(REST, f'{m}height/female-young-{mu}muscle-averageweight-maxheight', 0.12 * w)
    morph(REST, f'breast/female-young-{mu}muscle-averageweight-maxcup-averagefirmness', 0.70 * w)
morph(REST, 'breast/breast-dist-decr', 0.42)
morph(REST, 'breast/nipple-point-decr', 1)
morph(REST, 'stomach/stomach-tone-incr', 0.55)
morph(REST, 'stomach/stomach-pregnant-decr', 0.35)
morph(REST, 'measure/measure-waist-circ-decr', 0.10)
# Face: a face of its own, only loosely in the direction of an 'adventurer'
FACE = {
    'head/head-oval': 0.45,
    'head/head-fat-decr': 0.35,
    'chin/chin-triangle': 0.45,
    'chin/chin-width-decr': 0.40,
    'chin/chin-prominent-incr': 0.15,
    'chin/chin-jaw-drop-decr': 0.2,
    'cheek/*-cheek-bones-incr': 0.60,
    'cheek/*-cheek-volume-decr': 0.30,
    'cheek/*-cheek-inner-decr': 0.2,
    'mouth/mouth-upperlip-volume-incr': 0.55,
    'mouth/mouth-lowerlip-volume-incr': 0.55,
    'mouth/mouth-upperlip-height-incr': 0.45,
    'mouth/mouth-lowerlip-height-incr': 0.40,
    'mouth/mouth-cupidsbow-incr': 0.3,
    'mouth/mouth-angles-up': 0.25,
    'nose/nose-scale-horiz-decr': 0.35,
    'nose/nose-point-width-decr': 0.3,
    'nose/nose-hump-decr': 0.3,
    'nose/nose-point-up': 0.2,
    'nose/nose-nostrils-width-decr': 0.3,
    'nose/nose-volume-decr': 0.2,
    'eyes/*-eye-scale-incr': 0.30,
    'eyes/*-eye-corner2-up': 0.30,
    'eyes/*-eye-bag-decr': 0.5,
    'eyebrows/eyebrows-angle-up': 0.25,
    'eyebrows/eyebrows-trans-up': 0.2,
}
for k, w in FACE.items():
    for sd in ('lr' if '*' in k else ' '):
        morph(REST, k.replace('*', sd), w)

rig = json.load(open(D + 'rigs/default.mhskel'))
bones = rig['bones']
HALF_WIDTH = {b: np.zeros(len(REST)) for b in bones}
for b, l in json.load(open(D + 'rigs/default_weights.mhw'))['weights'].items():
    if b in HALF_WIDTH and l:
        a = np.array(l)
        HALF_WIDTH[b][a[:, 0].astype(int)] = a[:, 1]
NAMES = list(bones)
WM = np.stack([HALF_WIDTH[b] for b in NAMES], 1)
WM /= np.maximum(WM.sum(1, keepdims=True), 1e-9)
head = {b: REST[rig['joints'][bones[b]['head']]].mean(0) for b in bones}
tail = {b: REST[rig['joints'][bones[b]['tail']]].mean(0) for b in bones}

for _b, _s in (('breast.L', 1), ('breast.R', -1)):  # slightly held towards the middle and up, with a hollow in between
    _w = np.clip(WM[:, NAMES.index(_b)] * 1.3, 0, 1)
    REST[:, 0] -= _s * 0.05 * _w
    REST[:, 1] += 0.10 * _w


def red(ax, a):
    c, s = math.cos(a), math.sin(a)
    return np.array(
        {
            'X': [[1, 0, 0], [0, c, -s], [0, s, c]],
            'Y': [[c, 0, s], [0, 1, 0], [-s, 0, c]],
            'Z': [[c, -s, 0], [s, c, 0], [0, 0, 1]],
        }[ax]
    )


def bvh(name):
    t = open(D + f'poses/{name}.bvh').read()
    h, mo = t.split('MOTION')
    ch = []
    cur = None
    for l in h.splitlines():
        p = l.split()
        if p and p[0] in ('ROOT', 'JOINT'):
            cur = p[1]
        elif p and p[0] == 'CHANNELS':
            ch += [(cur, c) for c in p[2:]]
    vals = [float(x) for x in mo.strip().splitlines()[2].split()]
    R = {}
    for (b, c), v in zip(ch, vals):
        if c.endswith('rotation'):
            R[b] = (
                R.get(b, np.eye(3)) @ red(c[0], math.radians(v))
                if ORD == 'XYZ'
                else red(c[0], math.radians(v)) @ R.get(b, np.eye(3))
            )
    K = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])  # pose files: Z up -> Y up
    return {b: K @ r @ K.T for b, r in R.items()}


def pose(R, extra=None):
    """World matrices (rotation, translation) per bone."""
    GRAVITY = {}

    def g(b):
        if b in GRAVITY:
            return GRAVITY[b]
        p = bones[b]['parent']
        r = R.get(b, np.eye(3))
        if extra and b in extra:
            r = extra[b] @ r
        if p is None:
            M = (r, head[b] - r @ head[b])
        else:
            pr, pt = g(p)
            q = pr @ r
            M = (q, pr @ head[b] + pt - q @ head[b])
        GRAVITY[b] = M
        return M

    A = np.stack([np.c_[g(b)[0], g(b)[1]] for b in NAMES])
    return A


def skin(v, w, A):
    M = np.einsum('vb,bij->vij', w, A)
    return np.einsum('vij,vj->vi', M[:, :, :3], v) + M[:, :, 3]


def proxy(path):
    L = [l.split() for l in open(D + path) if l.strip() and l[0] != '#']
    sc = [1, 1, 1]
    rows = []
    dele = set()
    mode = ''
    for l in L:
        if l[0] in ('x_scale', 'y_scale', 'z_scale'):
            i = 'xyz'.index(l[0][0])
            sc[i] = abs(REST[int(l[1])][i] - REST[int(l[2])][i]) / float(l[3])
        elif l[0] == 'verts':
            mode = 'v'
        elif l[0] == 'delete_verts':
            mode = 'd'
        elif not re.match(r'^-?\d', l[0]):
            continue
        elif mode == 'v':
            rows.append(l)
        elif mode == 'd':
            x = ' '.join(l).replace(' - ', '-').split()
            for q in x:
                a = q.split('-')
                dele |= set(range(int(a[0]), int(a[-1]) + 1))
    v = []
    w = []
    for l in rows:
        if len(l) == 1:
            i = int(l[0])
            v.append(REST[i])
            w.append(WM[i])
            continue
        i = list(map(int, l[:3]))
        k = np.array(l[3:6], float)
        o = np.array(l[6:9], float) if len(l) > 8 else np.zeros(3)
        v.append(k @ REST[i] + o * sc)
        w.append(k @ WM[i])
    z = np.load(D + path.replace('.mhclo', '.npz'))
    w = np.clip(np.array(w), 0, None)
    w /= w.sum(1, keepdims=True)
    return np.array(v), w, quads(z), z['texco'], [tuple(map(int, f)) for f in z['fuvs']], dele


def detail(top):
    """Splits every face into four (linear subdivision), weights go along."""
    v, w, f, _, _, dele = top
    V = list(v)
    Q = list(w)
    mp = {}
    out = []

    def mid(ids):
        k = tuple(sorted(ids))
        if k not in mp:
            mp[k] = len(V)
            V.append(np.mean([v[i] for i in ids], 0))
            Q.append(np.mean([w[i] for i in ids], 0))
        return mp[k]

    for q in f:
        c = mid(q)
        n = len(q)
        e = [mid((q[i], q[(i + 1) % n])) for i in range(n)]
        out += [(q[i], e[i], c, e[i - 1]) for i in range(n)]
    return np.array(V), np.array(Q), out, None, None, dele


def tight(top, distance_to=0.07, strength=0.9):
    """Pulls the top to the body and removes loose tiny parts (logos)."""
    from mathutils.bvhtree import BVHTree

    v, w, f, uv, fuv, dele = top
    v = v.copy()
    par = list(range(len(v)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for q in f:
        for b in q[1:]:
            par[find(q[0])] = find(b)
    n = {}
    for q in f:
        n[find(q[0])] = n.get(find(q[0]), 0) + 1
    keep = [i for i, q in enumerate(f) if n[find(q[0])] > 900]
    f = [f[i] for i in keep]
    fuv = None
    st = b''.join(B['fgstr'].tolist()).decode()
    k = st.index('body') if 'body' in st else 0
    g = list(B['fgidx']).index(k)
    body = [q for q, h in zip(quads(B), B['group']) if h == g]
    t = BVHTree.FromPolygons(REST.tolist(), body)
    for i in range(len(v)):
        p, no, _, d = t.find_nearest(v[i].tolist())
        if v[i][1] <= head['spine04'][1]:
            if v[i][1] < head['foot.L'][1] + 2.2 and p is not None:
                v[i] = v[i] + np.array(no) * 0.10
            continue
        low = (
            0.30 * np.clip((head['breast.L'][1] - 0.10 - v[i][1]) / 0.45, 0, 1) * np.clip((v[i][2] - 0.2) / 0.6, 0, 1)
        )  # hem lower at the front so that it fits below the breasts
        if low > 0:
            v[i][1] -= low
            p, no, _, d = t.find_nearest(v[i].tolist())
        if p is not None:
            v[i] = v[i] * (1 - strength) + (np.array(p) + np.array(no) * distance_to) * strength
    # pull the waistband higher at the back so it still covers when bending and sliding
    leg = v[:, 1] <= head['spine04'][1]
    q = 0.42 * np.clip((v[:, 1] - 0.6) / 0.8, 0, 1) * np.clip((0.35 - v[:, 2]) / 0.7, 0, 1) * leg
    for i in np.nonzero(q > 0.004)[0]:
        v[i][1] += q[i]
        p, no, _, d = t.find_nearest(v[i].tolist())
        if p is not None:
            z = min(1, q[i] / 0.12)
            v[i] = v[i] * (1 - z) + (np.array(p) + np.array(no) * 0.085) * z
    return v, w, f, uv, fuv, dele


def nodes(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree
    return m, n, next(x for x in n.nodes if x.type == 'BSDF_PRINCIPLED')


def texmat(name, img, rough=0.5, alpha=False, sss=0, tint=None, bump=0, aniso=0):
    m, n, b = nodes(name)
    t = n.nodes.new('ShaderNodeTexImage')
    t.image = bpy.data.images.load(D + img, check_existing=True)
    out = t.outputs[0]
    if tint:
        x = n.nodes.new('ShaderNodeVectorMath')
        x.operation = 'MULTIPLY'
        x.inputs[1].default_value = tint
        n.links.new(out, x.inputs[0])
        out = x.outputs[0]
    n.links.new(out, b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    if alpha:
        n.links.new(t.outputs[1], b.inputs['Alpha'])
    if sss:
        b.inputs['Subsurface Weight'].default_value = sss
        b.inputs['Subsurface Scale'].default_value = 0.008
        b.inputs['Subsurface Radius'].default_value = (1, 0.35, 0.2)
    if bump:
        q = n.nodes.new('ShaderNodeBump')
        q.inputs['Strength'].default_value = bump
        q.inputs['Distance'].default_value = 0.002
        n.links.new(t.outputs[0], q.inputs['Height'])
        n.links.new(q.outputs[0], b.inputs['Normal'])
    b.inputs['Anisotropic'].default_value = aniso
    return m


def plain(name, c, rough=0.5, coat=0, metal=0):
    m, n, b = nodes(name)
    b.inputs['Base Color'].default_value = (*c, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Coat Weight'].default_value = coat
    b.inputs['Metallic'].default_value = metal
    return m


def fabric(name, main, dark, acc):
    """Suit: attribute 'pan' = distance to the colour edge, 'str' = distance to the light strip (sharp edges)."""
    m, n, b = nodes(name)
    L = n.links.new
    N = n.nodes.new

    def step(a):
        t = N('ShaderNodeAttribute')
        t.attribute_name = a
        s = N('ShaderNodeMath')
        s.operation = 'GREATER_THAN'
        s.inputs[1].default_value = 0
        L(t.outputs['Fac'], s.inputs[0])
        return s.outputs[0]

    def mix(f, a, c):
        x = N('ShaderNodeMix')
        x.data_type = 'RGBA'
        L(f, x.inputs[0])
        for i, q in ((6, a), (7, c)):
            if isinstance(q, tuple):
                x.inputs[i].default_value = (*q, 1)
            else:
                L(q, x.inputs[i])
        return x.outputs[2]

    p, s = step('pan'), step('str')
    c = mix(s, mix(p, main, dark), acc)
    L(c, b.inputs['Base Color'])
    L(c, b.inputs['Emission Color'])
    e = N('ShaderNodeMath')
    e.operation = 'MULTIPLY'
    e.inputs[1].default_value = 2.2
    L(s, e.inputs[0])
    L(e.outputs[0], b.inputs['Emission Strength'])
    q = step('vn')
    v = N('ShaderNodeMath')
    v.operation = 'SUBTRACT'
    v.inputs[0].default_value = 1
    L(q, v.inputs[1])
    L(v.outputs[0], b.inputs['Alpha'])
    b.inputs['Roughness'].default_value = 0.6
    b.inputs['Sheen Weight'].default_value = 0.25
    x = N('ShaderNodeTexNoise')
    x.inputs['Scale'].default_value = 420
    q = N('ShaderNodeBump')
    q.inputs['Strength'].default_value = 0.12
    q.inputs['Distance'].default_value = 0.001
    L(x.outputs[0], q.inputs['Height'])
    L(q.outputs[0], b.inputs['Normal'])
    return m


def build(
    pose_name,
    loc=(0, 0, 0),
    yaw=0,
    suit=(0.015, 0.21, 0.26),
    dark=(0.018, 0.020, 0.026),
    acc=(1, 0.26, 0.04),
    hair='ponytail01',
    extra=None,
    ground=True,
    C=None,
    export=None,
):
    """yaw=0: looking towards +Y. Returns a function bone -> world position."""
    C = C or bpy.context.scene.collection
    A = pose(bvh(pose_name) if isinstance(pose_name, str) else pose_name, extra)
    cy, sy = math.cos(yaw), math.sin(yaw)
    off = np.zeros(3)

    def world(p):
        q = np.stack([-p[..., 0], p[..., 2], p[..., 1]], -1) / 10 + off
        return np.stack(
            [cy * q[..., 0] - sy * q[..., 1] + loc[0], sy * q[..., 0] + cy * q[..., 1] + loc[1], q[..., 2] + loc[2]], -1
        )

    shoe = proxy('clothes/shoes02/shoes02.mhclo')
    root = NAMES.index('root')
    c = A[root][:, :3] @ head['root'] + A[root][:, 3]
    off = np.array([c[0] / 10, -c[2] / 10, 0])
    sv = skin(shoe[0], shoe[1], A)
    off[2] = -sv[:, 1].min() / 10 if ground else 0

    def obj(name, rest, w, faces, uv, fuv, mat, sub=1, attrs=None, push=0):
        used = sorted({i for f in faces for i in f})
        mp = {o: i for i, o in enumerate(used)}
        d = bpy.data.meshes.new(name)
        d.from_pydata(world(skin(rest[used], w[used], A)).tolist(), [], [[mp[i] for i in f] for f in faces])
        d.update()
        if uv is not None:
            u = d.uv_layers.new(name='UV')
            u.data.foreach_set(
                'uv', np.array([uv[i] for f, g in zip(faces, fuv) for i in g[: len(f)]], dtype=np.float32).ravel()
            )
        for k, a in (attrs or {}).items():
            at = d.attributes.new(k, 'FLOAT', 'POINT')
            at.data.foreach_set('value', a[used].astype(np.float32))
        d.polygons.foreach_set('use_smooth', [True] * len(d.polygons))
        d.materials.append(mat)
        o = bpy.data.objects.new(name, d)
        C.objects.link(o)
        if export is not None:
            red = np.zeros((len(used), len(export['bones'])))
            for k, b in enumerate(NAMES):
                red[:, export['map'](b)] += w[used][:, k]
            for k, b in enumerate(export['bones']):
                gr = o.vertex_groups.new(name=b)
                for q in np.nonzero(red[:, k] > 0.004)[0]:
                    gr.add([int(q)], float(red[q, k]), 'REPLACE')
        if push:
            x = o.modifiers.new('p', 'DISPLACE')
            x.strength = push
            x.mid_level = 0
        if name == 'suit':
            x = o.modifiers.new('g', 'SMOOTH')
            x.factor = 0.5
            x.iterations = 10
        if sub:
            x = o.modifiers.new('s', 'SUBSURF')
            x.levels = x.render_levels = sub
        return o

    st = b''.join(B['fgstr'].tolist()).decode()
    ix = list(B['fgidx']) + [len(st)]
    GRAVITY = [st[a:b] for a, b in zip(ix, ix[1:])]
    F = quads(B)
    FU = [tuple(map(int, f)) for f in B['fuvs']]
    grp = [GRAVITY[i] for i in B['group']]
    wsum = lambda pat: sum(WM[:, i] for i, b in enumerate(NAMES) if re.search(pat, b))
    hand = wsum(r'^(wrist|finger|metacarpal)')
    wrist = np.array([(tail['lowerarm02.L'] + tail['lowerarm02.R']) / 2])[0]
    # sports top + leggings
    top = proxy('clothes/female_sportsuit01/female_sportsuit01.mhclo')
    top = tight(detail(detail(top)))
    HEIGHT = head
    x, y, z = top[0].T
    ax = np.abs(x)
    footY, kneeY, hipY, waist, neckY = (
        HEIGHT[b][1] for b in ('foot.L', 'lowerleg01.L', 'upperleg01.L', 'spine04', 'neck01')
    )
    zc = np.interp(
        y,
        [footY, kneeY, hipY, waist, neckY],
        [HEIGHT[b][2] for b in ('foot.L', 'lowerleg01.L', 'upperleg01.L', 'spine04', 'spine01')],
    )
    lx = np.interp(y, [footY, kneeY, hipY], [abs(HEIGHT[b][0]) for b in ('foot.L', 'lowerleg01.L', 'upperleg01.L')])
    leg = y < waist
    low = y <= hipY
    ang = np.degrees(np.arctan2(np.abs(z - zc), np.where(low, ax - lx, ax - 0.55)))
    # distance to the fabric edge -> even cuffs
    cnt = {}
    for f in top[2]:
        for a, b in zip(f, f[1:] + f[:1]):
            k = (min(a, b), max(a, b))
            cnt[k] = cnt.get(k, 0) + 1
    adj = {}
    for (a, b), c in cnt.items():
        if c == 1:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    big = set()
    seen = set()  # only real hems, no tiny holes in the mesh
    for a in adj:
        if a in seen:
            continue
        q = [a]
        comp = {a}
        while q:
            for n in adj[q.pop()]:
                if n not in comp:
                    comp.add(n)
                    q.append(n)
        seen |= comp
        if len(comp) > 12:
            big |= comp
    P = np.array(
        [
            top[0][a] * (1 - t) + top[0][b] * t
            for (a, b), c in cnt.items()
            if c == 1 and a in big
            for t in (0, 0.25, 0.5, 0.75)
        ]
    )
    rim = np.array([np.linalg.norm(P - p, axis=1).min() for p in top[0]])
    side = np.where(leg, (34 - ang) / 40, -1.0)
    side = np.where(leg & (y < kneeY - 1.5), -1, side)
    slv = np.where(leg, -1.0, (ax - (abs(HEIGHT['upperarm01.L'][0]) - 0.25)) / 2)
    pan = np.maximum(np.maximum(side, slv), (np.where(leg, 0.32, 0.16) - rim) / 2)
    stripe = np.where(leg & (y < hipY - 0.9) & (y > kneeY + 0.3), (5.0 - np.abs(ang - 36)) / 40, -1.0)
    # V-neck: front, from the base of the neck to just above the middle of the chest
    yv = HEIGHT['breast.L'][1] + V_DEPTH
    yn = neckY - 0.15
    zi = lambda y: np.interp(y, [waist, neckY], [HEIGHT['spine04'][2], HEIGHT['spine01'][2]])
    ya = HEIGHT['breast.L'][1] + 0.45
    arm_path = lambda w: sum(w[:, i] for i, b in enumerate(NAMES) if re.match('upperarm|lowerarm', b))

    def cut(p, w):
        """>0 = no fabric: V-neck at the front and a halter neck instead of sleeves."""
        X, Y, Z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
        t = np.clip((Y - yv) / (yn - yv), 0, 1.3)
        k = np.clip((Y - ya) / (neckY - ya), 0, 1)
        v = np.where(Z > zi(Y), np.where(Y > yv, 0.86 * t**0.72, Y - yv) - X, -1.0)
        return np.maximum(v, X - (1.58 - 0.47 * k**0.8)) / 2

    vn = np.where(leg, -1.0, cut(top[0], top[1]))
    pan = np.where(leg, pan, np.maximum((0.16 - rim) / 2, 0.05 + vn))
    # skin below the fabric slightly inwards so that nothing pokes through
    nv = np.zeros_like(REST)
    bf = np.array([q for q, g in zip(B['fvert'], B['group']) if GRAVITY[g] == 'body'], int)
    fn = np.cross(REST[bf[:, 2]] - REST[bf[:, 0]], REST[bf[:, 3]] - REST[bf[:, 1]])
    for c in range(4):
        np.add.at(nv, bf[:, c], fn)
    nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-9)
    ymin = y[~leg].min()
    below = (cut(REST, WM) < -0.04) & (REST[:, 1] > ymin + 0.12) & (REST[:, 1] < neckY) & (np.abs(REST[:, 0]) < 1.9)
    waistband = np.interp(REST[:, 2], [-0.8, -0.3, 0.5, 1.25], [1.84, 1.88, 1.42, 1.06])
    pants = (
        (REST[:, 1] < waistband - 0.10)
        & (REST[:, 1] > footY - 0.2)
        & (np.abs(REST[:, 0]) < 2.6)
        & (arm_path(WM) < 0.1)
        & (hand < 0.05)
    )
    SKIN = REST - nv * np.where(below, 0.10, np.where(pants, 0.16, 0))[:, None]
    obj(
        'suit',
        top[0],
        top[1],
        top[2],
        top[3],
        top[4],
        fabric('suit', suit, dark, acc),
        1,
        {'pan': pan, 'str': stripe, 'vn': vn},
        0.003,
    )
    if export is not None:
        lr = P[P[:, 1] > waist]
        lr = lr[lr[:, 1] < HEIGHT['breast.L'][1]]
        wr = P[(P[:, 1] < waist + 0.4) & (P[:, 1] > hipY - 0.5)]
        export.update(
            off=off.tolist(),
            yv=yv,
            yn=yn,
            neckY=neckY,
            ya=ya,
            waist=waist,
            kneeY=kneeY,
            hipY=hipY,
            footY=footY,
            zk=[HEIGHT[b][2] for b in ('foot.L', 'lowerleg01.L', 'upperleg01.L', 'spine04', 'spine01')],
            xk=[abs(HEIGHT[b][0]) for b in ('foot.L', 'lowerleg01.L', 'upperleg01.L')],
            hem=[lr[:, 1].min(), lr[:, 1].max()],
            waistband=[wr[:, 1].min(), wr[:, 1].max()],
            world=world,
        )
    dele = {k for k in top[5] if REST[k][1] < waist} | shoe[5]
    # Skin: without hidden faces; hands as gloves
    skinf = [
        i
        for i, g in enumerate(grp)
        if g == 'body' and not all(k in dele for k in F[i]) and np.mean(hand[list(F[i])]) < 0.9
    ]
    glove = [i for i, g in enumerate(grp) if g == 'body' and np.mean(hand[list(F[i])]) > 0.12]
    obj(
        'skin',
        SKIN,
        WM,
        [F[i] for i in skinf],
        B['texco'],
        [FU[i] for i in skinf],
        texmat(
            'skin',
            'skins/textures/young_lightskinned_female_diffuse2.png',
            0.48,
            sss=0.18,
            bump=0.25,
            tint=(1, 0.90, 0.83),
        ),
        2,
    )
    if export is not None:  # whole body including hands, basis for the outfits (outfits.py)
        whole = [i for i, g in enumerate(grp) if g == 'body' and not all(k in shoe[5] for k in F[i])]
        obj('body', REST, WM, [F[i] for i in whole], B['texco'], [FU[i] for i in whole], plain('body', dark), 1)
    obj('gloves', REST, WM, [F[i] for i in glove], None, None, plain('gloves', dark, 0.6), 2, push=0.0035)

    def px(name, path, mat, sub=1, data=None):
        v, w, f, uv, fuv, _ = data or proxy(path)
        return obj(name, v, w, f, uv, fuv, mat, sub)

    px(
        'shoes',
        '',
        texmat('shoe', 'clothes/shoes02/shoes02_diffuse.png', 0.55, tint=(0.5, 0.52, 0.56), bump=0.6),
        2,
        shoe,
    )
    px('eyes', 'eyes/high-poly/high-poly.mhclo', texmat('eyes', 'eyes/materials/brown_eye.png', 0.08, True), 1)
    px(
        'brows',
        'eyebrows/eyebrow002/eyebrow002.mhclo',
        texmat('brows', 'eyebrows/eyebrow002/eyebrow002.png', 0.7, True),
        1,
    )
    px(
        'lashes',
        'eyelashes/eyelashes02/eyelashes02.mhclo',
        texmat('lashes', 'eyelashes/eyelashes02/eyelashes02.png', 0.7, True),
        1,
    )
    px(
        'hair',
        f'hair/{hair}/{hair}.mhclo',
        texmat('hair', f'hair/{hair}/{hair}_diffuse.png', 0.58, True, tint=(0.62, 0.50, 0.42), bump=0.6),
        2,
    )
    i = lambda b: NAMES.index(b)
    return lambda b, end=False: world((A[i(b)][:, :3] @ (tail if end else head)[b] + A[i(b)][:, 3])[None])[0]


RX = lambda b, x=0, y=0, z=0: {b: red('Z', math.radians(z)) @ red('Y', math.radians(y)) @ red('X', math.radians(x))}
RUN_CYCLE = {**RX('spine05', -9), **RX('spine03', -9), **RX('neck02', -6)}
IDLE = {**RX('upperarm01.L', z=-22), **RX('upperarm01.R', z=22)}
