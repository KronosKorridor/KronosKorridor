"""Exports all hairstyles of the MakeHuman package -> data/hair.npz and data/hair_<name>.png. Usage: python export_hair.py [names]
New hairstyle: put a folder with .mhclo and _diffuse.png into sources/makehuman/data/hair and add it to HAIRSTYLES here and in hairstyles.py.
"""

import sys, os, json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

Z = os.path.join(HERE, '..', 'data', '')
HAIRSTYLES = ['long01', 'bob01', 'bob02', 'braid01', 'short01', 'short02', 'short03']


def one(h):
    os.environ['BLENDER_SYSTEM_RESOURCES'] = os.environ.get('BLENDER_SYSTEM_RESOURCES', '')
    heads = open(os.path.join(HERE, 'export_character.py')).read().split("J = f.build(")[0]
    g = dict(__file__=os.path.join(HERE, 'export_character.py'))
    exec(compile(heads, 'export_character', 'exec'), g)
    f, bpy, BO, Image = g['f'], g['bpy'], g['BO'], g['Image']
    f.build(g['finger'], (0, 0, 0), 0, export=g['ex'], ground=True, hair=h)
    o = bpy.data.objects['hair']
    level = 0 if len(o.data.polygons) > 7000 else 1
    o.modifiers['s'].levels = level
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    m = o.evaluated_get(dg).to_mesh()
    m.calc_loop_triangles()
    n = len(m.vertices)
    co, no = np.empty(n * 3), np.empty(n * 3)
    m.vertices.foreach_get('co', co)
    m.vertices.foreach_get('normal', no)
    co, no = co.reshape(-1, 3), no.reshape(-1, 3)
    HALF_WIDTH = np.zeros((n, len(BO)))
    for i, v in enumerate(m.vertices):
        for q in v.groups:
            HALF_WIDTH[i, q.group] = q.weight
    ix = np.argsort(-HALF_WIDTH, 1)[:, :4]
    w = np.take_along_axis(HALF_WIDTH, ix, 1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    tri = np.empty(len(m.loop_triangles) * 3, int)
    m.loop_triangles.foreach_get('loops', tri)
    lv = np.empty(len(m.loops), int)
    m.loops.foreach_get('vertex_index', lv)
    u = np.empty(len(m.loops) * 2)
    m.uv_layers[0].data.foreach_get('uv', u)
    u = u.reshape(-1, 2)
    q, inv = np.unique(np.c_[lv[tri], np.round(u[tri], 5)], axis=0, return_inverse=True)
    vi = q[:, 0].astype(int)
    b = Image.open(f.D + f'hair/{h}/{h}_diffuse.png')
    b.resize((1024, 1024), Image.LANCZOS).save(Z + f'hair_{h}.png', optimize=True)
    return h, dict(
        v=co[vi].astype('f4'),
        n=no[vi].astype('f4'),
        uv=q[:, 1:].astype('f4'),
        i=ix[vi].astype('u1'),
        w=w[vi].astype('f4'),
        t=inv.reshape(-1, 3).astype('u4'),
    )


if __name__ == '__main__':
    from multiprocessing import get_context

    off = Z + 'hair.npz'
    old = dict(np.load(off)) if os.path.exists(off) else {}
    with get_context('spawn').Pool(3, maxtasksperchild=1) as p:
        for h, q in p.imap_unordered(one, sys.argv[1:] or HAIRSTYLES, 1):
            old.update({h + '.' + a: b for a, b in q.items()})
            print(
                h,
                len(q['v']),
                'Dots',
                len(q['t']),
                'triangles',
                q['v'].min(0).round(2),
                q['v'].max(0).round(2),
                flush=True,
            )
    np.savez_compressed(off, **old)
    print('%.1f MB' % (os.path.getsize(off) / 1e6))

    # The bun: the braid, rolled up into a coil at the back of the head
    q = {a: old['braid01.' + a].copy() for a in ('v', 'n', 'uv', 'i', 'w', 't')}
    v, n = q['v'], q['n']
    t = q['t']
    ponytail = (v[:, 2] < 1.462) & (v[:, 1] < 0.052)
    k = ponytail[t].any(1)  # triangles that belong to the braid
    mesh = np.arange(len(v))
    parents = mesh
    s = np.clip((1.47 - v[:, 2]) / 0.36, 0, 1)
    mx = np.interp(v[:, 2], [1.13, 1.25, 1.37, 1.46], [-0.002, -0.007, -0.006, -0.006])
    my = np.interp(v[:, 2], [1.13, 1.22, 1.31, 1.40, 1.46], [0.003, -0.007, -0.014, -0.002, 0.016])
    length = 1.47 - v[:, 2]
    put = np.linspace(0, 0.36, 400)
    r = np.interp(put, [0, 0.22, 0.36], [0.037, 0.029, 0.005])
    w = np.concatenate([[0], np.cumsum(np.diff(put) / np.maximum(r[1:], 0.008))])
    angles, radius = np.interp(length, put, w), np.interp(length, put, r)
    aus_ = np.array([0, -0.95, 0.31])
    rise = np.array([0, 0.31, 0.95])
    sideways = np.array([1.0, 0, 0])
    center = np.array([-0.002, 0.008, 1.522])
    narrow = np.interp(length, [0, 0.05, 0.36], [0.55, 0.62, 0.62])
    c, si = np.cos(angles)[:, None], np.sin(angles)[:, None]
    rad = sideways * si + rise * -c
    tang = sideways * c + rise * si
    lx, ly = (v[:, 0] - mx) * narrow, (v[:, 1] - my) * narrow
    new = center + rad * (radius + lx)[:, None] + aus_ * (0.010 - ly + 0.012 * s)[:, None]
    nn = rad * n[:, :1] - aus_ * n[:, 1:2] - tang * n[:, 2:3]
    done = ponytail & (length > 0.008)
    above = np.clip(length / 0.02, 0, 1)[:, None] * ponytail[:, None]
    q['v'] = np.where(ponytail[:, None], new, v).astype('f4')
    q['n'] = np.where(ponytail[:, None], nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6), n).astype(
        'f4'
    )
    mixed = ponytail[t].any(1) & ~ponytail[t].all(1)
    m = v[t].mean(1)
    rest = ~ponytail[t].any(1) & (m[:, 2] < 1.492) & (abs(m[:, 0]) < 0.055) & (m[:, 1] < 0.05)
    t = np.where(ponytail[t].all(1)[:, None], t[:, ::-1], t)
    q['t'] = t[~mixed & ~rest]
    heads = 7
    # rolled up mirrored: flip the winding; remove leftovers below the bun
    q['i'][ponytail] = [heads, 0, 0, 0]
    q['w'][ponytail] = [1, 0, 0, 0]
    old.update({'bun.' + a: b for a, b in q.items()})
    np.savez_compressed(off, **old)
    # Bring all pictures to the colour of the ponytail, so that "default" and the hair colours look the same with every hairstyle
    from PIL import Image

    def medium(a):
        g = a[..., 3] > 128
        return a[..., :3][g].mean(0)

    target = medium(np.asarray(Image.open(Z + 'hair.png').convert('RGBA'), float))
    for h in {a.split('.')[0] for a in old} - {'bun'}:
        p = Z + f'hair_{h}.png'
        if os.path.exists(p):
            a = np.asarray(Image.open(p).convert('RGBA'), float).copy()
            m = medium(a)
            grey = a[..., :3].mean(-1, keepdims=True) / m.mean()
            scatter = grey[a[..., 3] > 128].std()
            grey = np.maximum(1 + (grey - 1) * min(1.0, 0.42 / scatter), 0.12)
            a[..., :3] = np.clip(target * grey, 0, 255)
            print(h, 'contrast %.2f' % scatter)
            Image.fromarray(a.astype('u1')).save(p, optimize=True)
