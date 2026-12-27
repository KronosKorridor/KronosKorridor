"""Builds a 3 m corridor segment (blue look), bakes the light and a panorama reflection into data/."""

import sys, json, os, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Z = os.path.join(HERE, '..', 'data', '')
PANO = os.path.join(tempfile.gettempdir(), 'pano.exr')
sys.argv = ['x', 'bake', 'B', 'x']
q = open(os.path.join(HERE, 'scene.py')).read()
q = q[: q.index('# --- Character ---')]
for a, b in (
    ("L = 16\n", "L = 4\nMARK = {}\n"),
    ("    y = s * SEGMENT_LENGTH\n", "    y = s * SEGMENT_LENGTH\n    MARK[s] = len(C.objects)\n"),
    ("op = (s * 2 + (sd > 0)) % 3 != 2", "op = True"),
):
    assert q.count(a) == 1, a
    q = q.replace(a, b)
q = q[: q.index("yE = L * SEGMENT_LENGTH")]  # without the end wall
exec(q)
obs = list(C.objects)
mod_ = obs[MARK[0] : MARK[1]]


def area(loc, size, e, col):
    l = bpy.data.lights.new('a', 'AREA')
    l.energy = e
    l.color = col
    l.size = size
    o = bpy.data.objects.new('a', l)
    o.location = loc
    C.objects.link(o)


for s in range(-3, L):
    area((0, s * SEGMENT_LENGTH + 1.5, HEIGHT - 0.08), 1.6, 24, P['light'])
w = bpy.data.worlds.new('w')
S.world = w
w.use_nodes = True
for n in w.node_tree.nodes:
    if n.type == 'BACKGROUND':
        n.inputs[0].default_value = (*P['fog'], 1)
        n.inputs[1].default_value = 0.2
S.render.engine = 'CYCLES'
S.cycles.max_bounces = 6
S.cycles.use_denoising = True


def save(px, w, h, name, scale=6.0):
    from struct import pack
    import zlib

    a = np.sqrt(np.clip(px.reshape(h, w, 4)[::-1, :, :3] / scale, 0, 1))
    a = (a * 65535).astype('>u2')
    raw = b''.join(b'\0' + r.tobytes() for r in a)
    c = lambda t, d: pack('>I', len(d)) + t + d + pack('>I', zlib.crc32(t + d))
    open(Z + name, 'wb').write(
        b'\x89PNG\r\n\x1a\n'
        + c(b'IHDR', pack('>IIBBBBB', w, h, 16, 2, 0, 0, 0))
        + c(b'IDAT', zlib.compress(raw, 6))
        + c(b'IEND', b'')
    )


# panorama
cd = bpy.data.cameras.new('c')
co = bpy.data.objects.new('c', cd)
C.objects.link(co)
co.location = (0, 0.75, 1.35)
co.rotation_euler = (math.pi / 2, 0, 0)
cd.type = 'PANO'
try:
    cd.panorama_type = 'EQUIRECTANGULAR'
except Exception:
    cd.cycles.panorama_type = 'EQUIRECTANGULAR'
S.camera = co
S.cycles.samples = 48
S.render.resolution_x, S.render.resolution_y = 1024, 512
S.render.image_settings.file_format = 'OPEN_EXR'
S.render.filepath = PANO
bpy.ops.render.render(write_still=True)
im = bpy.data.images.load(PANO)
im.colorspace_settings.name = 'Non-Color'
px = np.empty(1024 * 512 * 4, 'f4')
im.pixels.foreach_get(px)
print('pano max', px.max(), 'medium', px.reshape(-1, 4)[:, :3].mean(0))
save(px, 1024, 512, 'environment.png')
# merge the segment
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
V_ = []
F_ = []
M_ = []
mats = [WALL, RIB, FLOOR, LIGHT, ACC, HOLE]
for o in mod_:
    e = o.evaluated_get(dg)
    m = e.to_mesh()
    b = len(V_)
    V_ += [tuple(o.matrix_world @ v.co) for v in m.vertices]
    for p in m.polygons:
        F_.append([b + i for i in p.vertices])
        M_.append(mats.index(o.data.materials[0]))
    e.to_mesh_clear()
for o in mod_:
    bpy.data.objects.remove(o)
d = bpy.data.meshes.new('seg')
d.from_pydata(V_, [], F_)
[d.materials.append(m) for m in mats]
d.polygons.foreach_set('material_index', M_)
d.update()
o = bpy.data.objects.new('seg', d)
C.objects.link(o)
bpy.context.view_layer.objects.active = o
o.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=1.1, island_margin=0.002)
bpy.ops.object.mode_set(mode='OBJECT')
N = 1536
img = bpy.data.images.new('lm', N, N, float_buffer=True)
for m in mats:
    n = m.node_tree.nodes.new('ShaderNodeTexImage')
    n.image = img
    m.node_tree.nodes.active = n
    if m in (LIGHT, ACC):
        continue
S.cycles.samples = 96
b = S.render.bake
b.use_pass_direct = b.use_pass_indirect = True
b.use_pass_color = False
b.margin = 4
bpy.ops.object.bake(type='DIFFUSE', pass_filter={'DIRECT', 'INDIRECT'})
px = np.empty(N * N * 4, 'f4')
img.pixels.foreach_get(px)
print('lm max', px.max(), 'medium', px.reshape(-1, 4)[:, :3].mean(0))
save(px, N, N, 'light.png')
d.calc_loop_triangles()
lt = np.array([t.loops[:] for t in d.loop_triangles])
mi = np.array([t.material_index for t in d.loop_triangles])
nn = np.array([t.normal[:] for t in d.loop_triangles])
uv = np.array([l.uv[:] for l in d.uv_layers[0].data])
vv = np.array([v.co[:] for v in d.vertices])
lv = np.array([l.vertex_index for l in d.loops])
np.savez_compressed(
    Z + 'corridor.npz',
    v=vv[lv[lt]].reshape(-1, 3).astype('f4'),
    n=np.repeat(nn, 3, 0).astype('f4'),
    uv=uv[lt].reshape(-1, 2).astype('f4'),
    m=np.repeat(mi, 3).astype('u1'),
)
print('triangles', len(lt))
