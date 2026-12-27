"""Character sheet: python3 character_sheet.py <body|portrait> target.png samples scale"""

import bpy, sys, math
from mathutils import Vector as V

bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
C = S.collection
import character

VERSION = 'standing02'
a, out, sm, sc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])


def area(l, t, size, e, c=(1, 1, 1)):
    d = bpy.data.lights.new('l', 'AREA')
    d.energy = e
    d.size = size
    d.color = c
    o = bpy.data.objects.new('l', d)
    o.location = l
    o.rotation_euler = (V(t) - V(l)).to_track_quat('-Z', 'Y').to_euler()
    C.objects.link(o)


if a == 'body':
    character.build(VERSION, (-1.55, 0, 0), math.pi - 0.25)
    character.build('run01', (0, 0, 0), math.pi / 2 + 0.55, extra=character.RUN_CYCLE)
    character.build(VERSION, (1.55, 0, 0), 0.35)
    t = (0, 0, 0.93)
    p = (0, -7.2, 1.35)
    lens = 62
    S.render.resolution_x, S.render.resolution_y = 1920, 1080
elif a == 'outfit':
    f = character.build(VERSION, (0, 0, 0), math.pi - 0.35)
    h = f('spine02')
    t = (0, 0, h[2] + 0.10)
    p = (0.15, -3.2, h[2] + 0.25)
    lens = 105
    S.render.resolution_x, S.render.resolution_y = 1080, 1080
else:
    f = character.build(VERSION, (0, 0, 0), math.pi - 0.45)
    h = f('head')
    t = (h[0], h[1], h[2] - 0.02)
    p = (h[0] + 0.05, h[1] - 1.35, h[2] + 0.08)
    lens = 100
    S.render.resolution_x, S.render.resolution_y = 1080, 1080
d = bpy.data.meshes.new('b')
n = 16
pr = (
    [(-6, 0)]
    + [(3 + 1.5 * math.sin(k / n * math.pi / 2), 1.5 - 1.5 * math.cos(k / n * math.pi / 2)) for k in range(n + 1)]
    + [(4.5, 7)]
)
d.from_pydata(
    [(x, y, z) for x in (-9, 9) for y, z in pr],
    [],
    [(i, i + 1, len(pr) + i + 1, len(pr) + i) for i in range(len(pr) - 1)],
)
d.polygons.foreach_set('use_smooth', [True] * len(d.polygons))
d.materials.append(character.plain('bg', (0.33, 0.31, 0.29), 0.6))
C.objects.link(bpy.data.objects.new('bg', d))
area((-3, -4, 3.6), t, 1.6, 260, (1, 0.94, 0.86))
area((3.5, -3, 2), t, 2.5, 90, (0.8, 0.9, 1))
area((2.5, 2.6, 3.2), t, 1.2, 230, (1, 0.85, 0.7))
area((-2.8, 2.4, 2.8), t, 1.2, 160, (0.7, 0.85, 1))
w = bpy.data.worlds.new('w')
S.world = w
w.use_nodes = True
for q in w.node_tree.nodes:
    if q.type == 'BACKGROUND':
        q.inputs[0].default_value = (0.5, 0.5, 0.52, 1)
        q.inputs[1].default_value = 0.25
c = bpy.data.cameras.new('c')
o = bpy.data.objects.new('c', c)
C.objects.link(o)
o.location = p
o.rotation_euler = (V(t) - V(p)).to_track_quat('-Z', 'Y').to_euler()
c.lens = lens
S.camera = o
S.render.engine = 'CYCLES'
S.cycles.samples = sm
S.cycles.use_denoising = True
S.cycles.max_bounces = 6
S.cycles.transparent_max_bounces = 24
S.view_settings.view_transform = 'AgX'
S.view_settings.look = 'AgX - Medium High Contrast'
S.render.resolution_percentage = sc
S.render.filepath = out
bpy.ops.render.render(write_still=True)
