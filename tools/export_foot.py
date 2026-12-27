"""Points the bare foot of the base model the way it stands in a high heel (entries foot_* in data/character.npz).
The shoes and stockings themselves are built around this foot afterwards by shoemaker.py."""

import json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
import numpy as np, character as f

Z = os.path.join(HERE, '..', 'data', '')
TILT = math.radians(42)
j = json.load(open(Z + 'character.json'))
BO = j['bones']
off = np.array(j['off'])
old = dict(np.load(Z + 'character.npz'))
SRC = {'thigh': 'upperleg01', 'shin': 'lowerleg01', 'foot': 'foot', 'toe': 'toe1-1'}
world = lambda p: np.stack([-p[..., 0], p[..., 2], p[..., 1]], -1) / 10 + off


def target(b):
    while b:
        m = re.match(r'toe\d-', b)
        if m:
            return BO.index('toe' + b[-2:])
        for k, n in SRC.items():
            if b[:-2] == n:
                return BO.index(k + b[-2:])
        b = f.bones[b]['parent']
    return 0


# Rest pose with a pointed foot: the ankle tilts down, the toes back to horizontal
ex = {}
for s in ('.L', '.R'):
    ex['foot' + s] = f.red('X', TILT)
    for b in f.bones:
        if re.match(r'toe\d-1', b) and b.endswith(s):
            ex[b] = f.red('X', -TILT * 0.93)
A = f.pose({}, ex)
flat = f.pose({})
P = world(f.skin(f.REST, f.WM, A))
P0 = world(f.skin(f.REST, f.WM, flat))
k = old['heads']
assert abs(P0[:, 2].min()) < 0.2
_t = np.clip((P0[:, 2] - 0.125) / 0.075, 0, 1)
_t = (_t * _t * (3 - 2 * _t))[:, None]
P = P * (1 - _t) + P0 * _t  # above the ankle exactly the leg from before


def close_toes(P):
    """In a shoe the toes lie next to each other on the sole: close the gaps between them and put the tips down"""
    P = P.copy()
    for side, sign in (('.R', 1), ('.L', -1)):
        toes = []
        for t in range(1, 6):
            q = [i for i, b in enumerate(f.NAMES) if re.match(rf'toe{t}-', b) and b.endswith(side)]
            w = f.WM[:, q].sum(1) * (P[:, 2] < 0.1)
            v = P[(w > 0.9) & SKIN]
            tip = v[:, 1].max()
            e = v[abs(v[:, 1] - tip + 0.010) < 0.006]
            x = e[:, 0] * sign
            print(side, t, 'middle %.4f half %.4f lowest %.4f' % (x.mean(), (x.max() - x.min()) / 2, e[:, 2].min()))
            toes.append((w, tip, (x.min() + x.max()) / 2, (x.max() - x.min()) / 2, e[:, 2].min()))
        place = toes[0][2] + 0.0015
        for i, (w, tip, middle, half, low) in enumerate(toes):
            wide = 1.0 if i == 0 else 1.10
            if i:
                place += toes[i - 1][3] * (1.0 if i == 1 else 1.10) + half * wide - 0.0006
            u = np.clip((P[:, 1] - (tip - 0.040)) / 0.028, 0, 1)
            u = u * u * (3 - 2 * u) * w
            x = P[:, 0] * sign
            P[:, 0] += sign * u * (place - middle + (x - middle) * (wide - 1))
            P[:, 2] += u * float(np.clip(-0.0660 - low, -0.012, 0.0))
    return P


HALF_WIDTH = np.zeros((len(P), len(BO)))
for q, b in enumerate(f.NAMES):
    HALF_WIDTH[:, target(b)] += f.WM[:, q]
st = b''.join(f.B['fgstr'].tolist()).decode()
ix = list(f.B['fgidx']) + [len(st)]
GRAVITY = [st[a:b] for a, b in zip(ix, ix[1:])]
F = f.quads(f.B)
FU = [tuple(map(int, x)) for x in f.B['fuvs']]
leg = [
    i
    for i, g in enumerate(f.B['group'])
    if GRAVITY[g] == 'body' and max(P0[v][2] for v in F[i]) < 0.34 and abs(np.mean([P0[v][0] for v in F[i]])) < 0.3
]

SKIN = np.zeros(len(P), bool)  # without the invisible helper points of the base model
SKIN[[v for i in leg for v in F[i]]] = True
P = close_toes(P)


def mesh(name, v, faces, w, uv=None, fuv=None, sub=1):
    used = sorted({i for q in faces for i in q})
    mp = {o: i for i, o in enumerate(used)}
    d = bpy.data.meshes.new(name)
    d.from_pydata(np.asarray(v)[used].tolist(), [], [[mp[i] for i in q] for q in faces])
    d.update()
    if uv is not None:
        u = d.uv_layers.new(name='UV')
        u.data.foreach_set(
            'uv', np.array([uv[i] for q, g in zip(faces, fuv) for i in g[: len(q)]], dtype=np.float32).ravel()
        )
    o = bpy.data.objects.new(name, d)
    bpy.context.scene.collection.objects.link(o)
    w = np.asarray(w)[used]
    for b in range(len(BO)):
        if w[:, b].max() > 0.004:
            g = o.vertex_groups.new(name=BO[b])
            for q in np.nonzero(w[:, b] > 0.004)[0]:
                g.add([int(q)], float(w[q, b]), 'REPLACE')
    x = o.modifiers.new('s', 'SUBSURF')
    x.levels = sub
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    m = o.evaluated_get(dg).to_mesh()
    m.calc_loop_triangles()
    co = np.array([p.co for p in m.vertices])
    no = np.array([p.normal for p in m.vertices])
    q = np.zeros((len(co), len(BO)))
    for i, p in enumerate(m.vertices):
        for g in p.groups:
            q[i, BO.index(o.vertex_groups[g.group].name)] = g.weight
    ix_ = np.argsort(-q, 1)[:, :4]
    ww = np.take_along_axis(q, ix_, 1)
    ww /= np.maximum(ww.sum(1, keepdims=True), 1e-9)
    tri = np.array([t.loops for t in m.loop_triangles]).ravel()
    lv = np.array([l.vertex_index for l in m.loops])
    u = np.array([l.uv for l in m.uv_layers[0].data]) if m.uv_layers else np.zeros((len(lv), 2))
    key = np.c_[lv[tri], np.round(u[tri], 5)]
    e, inv = np.unique(key, axis=0, return_inverse=True)
    vi = e[:, 0].astype(int)
    return dict(
        v=co[vi].astype('f4'),
        n=no[vi].astype('f4'),
        uv=e[:, 1:].astype('f4'),
        i=ix_[vi].astype('u1'),
        w=ww[vi].astype('f4'),
        t=inv.reshape(-1, 3).astype('u4'),
    )


new = {
    'foot_' + a: b
    for a, b in mesh('foot', P, [F[i] for i in leg], HALF_WIDTH, f.B['texco'], [FU[i] for i in leg]).items()
}
old = {a: b for a, b in old.items() if not a.startswith('foot_')}
old.update(new)
np.savez_compressed(Z + 'character.npz', **old)
print({a: b.shape for a, b in new.items()}, 'lowest point', new['foot_v'][:, 2].min())
