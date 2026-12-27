"""Exports the character (meshes, weights, skeleton, textures) to data/character.npz."""

import sys, re, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
import numpy as np, character as f
from PIL import Image

Z = os.path.join(HERE, '..', 'data', '')
BO = ['root', 'spine05', 'spine04', 'spine03', 'spine02', 'spine01', 'neck', 'head'] + [
    b + s for s in ('.L', '.R') for b in ('clav', 'uarm', 'larm', 'hand', 'thigh', 'shin', 'foot', 'toe')
]
SRC = {
    'neck': 'neck01',
    'clav': 'clavicle',
    'uarm': 'upperarm01',
    'larm': 'lowerarm01',
    'hand': 'wrist',
    'thigh': 'upperleg01',
    'shin': 'lowerleg01',
    'foot': 'foot',
    'toe': 'toe1-1',
}
src = lambda b: (SRC.get(b.split('.')[0], b.split('.')[0]) + (b[-2:] if '.' in b else ''))


def red(b):
    while True:
        for k in BO:
            if src(k) == b:
                return BO.index(k)
        if re.match(r'toe\d-1', b):
            return BO.index('toe' + b[-2:])
        b = f.bones[b]['parent']
        if b is None:
            return 0


finger = {k: v for k, v in f.bvh('run01').items() if re.match('finger|metacarpal', k)}
ex = {'bones': BO, 'map': red}
J = f.build(finger, (0, 0, 0), 0, export=ex, ground=True)
par = [-1]
for b in BO[1:]:
    p = f.bones[src(b)]['parent']
    par.append(red(p))
heads = np.array([J(src(b)) for b in BO])
end = np.array([J(src(b), True) for b in BO])
print({b: (BO[p] if p >= 0 else None) for b, p in zip(BO, par)})
print('hem', ex['hem'], 'waistband', ex['waistband'], 'waist', ex['waist'], 'hip', ex['hipY'], 'yv', ex['yv'])
out = dict(heads=heads, end=end, parents=np.array(par))
dg = bpy.context.evaluated_depsgraph_get()
dead = 0
for o in list(bpy.context.scene.collection.objects):
    if o.name == 'skin':
        o.modifiers['s'].levels = 1
    if o.name == 'body':
        o.modifiers['s'].levels = 1
    if o.name in ('gloves', 'shoes', 'hair', 'suit'):
        o.modifiers['s'].levels = 1 if o.name != 'suit' else 0
dg.update()
for o in list(bpy.context.scene.collection.objects):
    e = o.evaluated_get(dg)
    m = e.to_mesh()
    m.calc_loop_triangles()
    co = np.empty(len(m.vertices) * 3)
    m.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    no = np.empty(len(m.vertices) * 3)
    m.vertices.foreach_get('normal', no)
    no = no.reshape(-1, 3)
    HALF_WIDTH = np.zeros((len(co), len(BO)))
    for i, v in enumerate(m.vertices):
        for g in v.groups:
            HALF_WIDTH[i, g.group] = g.weight
    ix = np.argsort(-HALF_WIDTH, 1)[:, :4]
    w = np.take_along_axis(HALF_WIDTH, ix, 1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    tri = np.empty(len(m.loop_triangles) * 3, int)
    m.loop_triangles.foreach_get('loops', tri)
    lv = np.empty(len(m.loops), int)
    m.loops.foreach_get('vertex_index', lv)
    uv = np.zeros((len(m.loops), 2))
    if m.uv_layers:
        u = np.empty(len(m.loops) * 2)
        m.uv_layers[0].data.foreach_get('uv', u)
        uv = u.reshape(-1, 2)
    key = np.c_[lv[tri], np.round(uv[tri], 5)]
    q, inv = np.unique(key, axis=0, return_inverse=True)
    vi = q[:, 0].astype(int)
    n = o.name
    out[n + '_v'] = co[vi].astype('f4')
    out[n + '_n'] = no[vi].astype('f4')
    out[n + '_uv'] = q[:, 1:].astype('f4')
    out[n + '_i'] = ix[vi].astype('u1')
    out[n + '_w'] = w[vi].astype('f4')
    out[n + '_t'] = inv.reshape(-1, 3).astype('u4')
    dead += len(tri) // 3
    print(n, len(vi), len(tri) // 3)
    e.to_mesh_clear()
np.savez_compressed(Z + 'body.npz', **{k[8:]: out.pop(k) for k in list(out) if k.startswith('body_')})
print('triangles', dead, 'Height', max(out[k][:, 2].max() for k in out if k.endswith('_v')))
np.savez_compressed(Z + 'character.npz', **out)
json.dump(
    {k: (np.array(v).tolist() if not isinstance(v, float) else v) for k, v in ex.items() if k not in ('map', 'world')},
    open(Z + 'character.json', 'w'),
)
for n, p, s in (
    ('skin', 'skins/textures/young_lightskinned_female_diffuse2.png', 2048),
    ('hair', 'hair/ponytail01/ponytail01_diffuse.png', 1024),
    ('shoes', 'clothes/shoes02/shoes02_diffuse.png', 512),
    ('eyes', 'eyes/materials/brown_eye.png', 512),
    ('brows', 'eyebrows/eyebrow002/eyebrow002.png', 512),
    ('lashes', 'eyelashes/eyelashes02/eyelashes02.png', 512),
):
    i = Image.open(f.D + p)
    i.resize((s, s), Image.LANCZOS).save(Z + n + '.png')
