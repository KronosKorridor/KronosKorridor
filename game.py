"""KRONOS CORRIDOR - run before you stick.   Start: python main.py"""

import glob, json, math, os, random, sys, threading

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')  # many tiny calculations: more threads would only keep the processor busy
import numpy as np
from panda3d.core import (
    AntialiasAttrib,
    BitMask32,
    CardMaker,
    ClockObject,
    CullFaceAttrib,
    FrameBufferProperties,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    InternalName,
    LVector2f,
    LVector3f,
    LVector4f,
    NodePath,
    OmniBoundingVolume,
    Plane,
    Point3,
    PTA_LVecBase4f,
    RenderState,
    SamplerState,
    Shader,
    ShaderAttrib,
    ShaderInput,
    TextNode,
    Texture,
    TransparencyAttrib,
    Vec3,
    WindowProperties,
    loadPrcFileData,
    Filename,
)


def _program_folder():
    """Finds the program folder, also inside the finished .exe."""
    k = [globals().get('__file__'), sys.executable, sys.argv[0], os.path.join(os.getcwd(), 'x')]
    for p in k:
        if p and os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(p)), 'data')):
            return os.path.dirname(os.path.abspath(p))
    raise SystemExit('Folder "data" not found - please unpack everything together.')


HERE = _program_folder()
DATA = os.path.join(HERE, 'data')
loadPrcFileData(
    '',
    '''
window-title Kronos Corridor
win-size 1600 900
sync-video 1
gl-version 3 3
textures-power-2 none
framebuffer-srgb 0
audio-volume 0.7
''',
)
from direct.filter.FilterManager import FilterManager
from direct.gui.DirectGui import DirectFrame
from direct.showbase.ShowBase import ShowBase

from defence import Defence
from hunt import Hunt
from tailor import CutStore, work
import body_shape
import shaders as S
import sounds
from balls import Ball, Balls, FLYING, ON_WALL, ON_BODY, START_RADIUS, GIANT_CORE, FULL_LOAD, HALF_WIDTH, HEIGHT, norm
from chamber import (
    ARM_L,
    ARM_R,
    LEG_L,
    LEG_R,
    LIMB_NAMES,
    CorridorBalls,
    ChamberBalls,
    HEAD,
    HALF_LENGTH,
    TORSO,
    ROOM_FULL,
)
from ragdoll import Ragdoll
from wall_mirrors import WallMirrors
from reverb import Reverb
from spatial_audio import SpatialAudio, configure_openal
from rescue import Rescue
from rival import Rival
from levels import Level, LevelEditor
from maps import MAPS, Maps
from stealth import Stealth
from language import LANGUAGES, Label, set_language
from runner import GRAVITY, Spring, Body, as_array, hand_over_body
from extras import Drones, Slime
from traps import Traps, PIT_DEPTH
from cannons import Cannons
from grappling_hook import GrapplingHook
from awakening import Awakening
from ball_types import BallTypes
from pillars import Pillars
from report import Report
from modes import EscapeRoom, ShrinkingChamber, Blackout
from photo_mode import PhotoMode
from gamepad import Gamepad
import mouth
import hairstyles
import shoes
from glue_traps import GlueTraps
from legacy import migrate, tidy
from menu import DETAILS, HAIR, SKIN, SANDBOX_DEFAULTS, Menu, load_settings
from outfits import SHEER_OUTFIT, MATERIAL, OUTFITS, Tailor

BEST_KEYS = (
    'corridor',
    'trap_course',
    'chamber',
    'mirror',
    'rescue',
    'defence',
    'hunt',
    'blackout',
    'escape',
    'shrinking',
    'stealth',
    'tag',
    'awakening',
)
SEGMENT_LENGTH, SEGMENT_COUNT = 3.0, 34  # length and number of the corridor pieces
METER_SEGMENTS = 12  # HUD fields
WALL_GAP = 0.10  # the visible wall lies this far behind the limit for bodies and balls
WIDENED = 1.2  # the walls are moved outwards by this much compared to the baked segment
HUNT_LAST_CHANCE = 0.75  # hunt: so much less she achieves in the last chance, when everything is stuck
STRUGGLE_TIME = 7.0  # seconds to break free when everything is stuck
WALK, RUN_FAST, SPRINT = 1.5, 3.5, 5.3
GATE_EVERY = 80  # a green gate every 80 m that removes a few balls
HIDE_FROM_MIRROR = BitMask32.bit(3)  # what the floor reflection should not show


def scores_path():
    d = os.path.join(os.path.expanduser('~'), '.kronos_korridor')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, 'scores.json')


def strand_mesh(points):
    """thread between twin balls: x = position along it, y = angle; the shader bends it into shape"""
    t, w = np.linspace(0, points - 1, 4 * (points - 1) + 1), np.linspace(0, 2 * math.pi, 9)
    V = np.array([(a, b, 0.0) for a in t for b in w])
    i = np.array([r * 9 + c for r in range(len(t) - 1) for c in range(8)])
    return mesh('strand', np.concatenate([np.stack([i, i + 1, i + 10], 1), np.stack([i, i + 10, i + 9], 1)]), vertex=V)


def clock_text(s):
    return f'{int(s) // 60}:{int(s) % 60:02d}'


def settings_path():
    return os.path.join(os.path.dirname(scores_path()), 'settings.json')


def neck_lid(k, z=1.4385):
    """Closes the neck where first person hides the head (rest.z > 1.44 in the shader): otherwise you would look into the body from above"""
    v, t = k['v'].astype(float), k['t']
    h = v[t][:, :, 2] - z
    t = t[(h.min(1) < 0) & (h.max(1) > 0)]
    points = []
    for a, b in ((0, 1), (1, 2), (2, 0)):  # intersection of the skin triangles with the plane
        i, j = t[:, a], t[:, b]
        q = (v[i, 2] - z) * (v[j, 2] - z) < 0
        i, j = i[q], j[q]
        f = ((z - v[i, 2]) / (v[j, 2] - v[i, 2]))[:, None]
        points.append(np.hstack([v[i] * (1 - f) + v[j] * f, i[:, None], j[:, None], f]))
    P = np.vstack(points)
    m = (P[:, :2].min(0) + P[:, :2].max(0)) / 2
    w = np.arctan2(P[:, 1] - m[1], P[:, 0] - m[0])
    l = np.hypot(*(P[:, :2] - m).T)
    n = 48
    edge = []
    for x in np.arange(n) * 2 * np.pi / n - np.pi:
        q = np.abs((w - x + np.pi) % (2 * np.pi) - np.pi) < 0.12
        edge.append(np.nonzero(q)[0][l[q].argmax()])
    R = P[edge]
    i, j, f = R[:, 3].astype(int), R[:, 4].astype(int), R[:, 5]
    g = np.where(f < 0.5, i, j)
    corners, normal, gi, gw = [], [], [], []
    for s in (0.975, 0.75, 0.4, 0.02):  # rings inwards, just below the skin; the light rounds the surface a little
        o = R[:, :3].copy()
        o[:, :2] = m + (o[:, :2] - m) * s
        r = np.hstack(
            [(R[:, :2] - m) / np.maximum(np.hypot(*(R[:, :2] - m).T), 1e-6)[:, None] * s * 0.9, np.ones((n, 1))]
        )
        corners.append(o)
        normal.append(r / np.linalg.norm(r, axis=1)[:, None])
        gi.append(k['i'][g])
        gw.append(k['w'][g])
    e = np.vstack(corners)
    front = np.nonzero((np.abs(v[:, 0]) < 0.03) & (np.abs(v[:, 2] - 1.40) < 0.02) & (v[:, 1] > m[1]))[
        0
    ]  # skin picture: a smooth patch at the front of the neck
    A = np.c_[v[front][:, [0, 2]] - [0, 1.40], np.ones(len(front))]
    M = np.linalg.lstsq(A, k['uv'][front].astype(float), rcond=None)[0]
    uv = np.c_[(e[:, :2] - m) * 0.35, np.ones(len(e))] @ M
    a = np.arange(n)
    b = (a + 1) % n
    d = np.vstack(
        [np.vstack([np.c_[a + q, b + q, b + q + n], np.c_[a + q, b + q + n, a + q + n]]) for q in (0, n, 2 * n)]
    )
    return dict(
        triangles=d,
        vertex=e,
        normal=np.vstack(normal),
        texcoord=uv,
        gi=np.vstack(gi).astype('f4'),
        gw=np.vstack(gw),
        kl=np.zeros((len(e), 4)),
    )


def mesh(name, triangles, **columns):
    """Builds a Panda mesh from numpy arrays. columns: vertex, normal, texcoord, color, gi, gw"""
    fmt = GeomVertexArrayFormat()
    parts, n = [], len(columns['vertex'])
    for k, a in columns.items():
        kind = {
            'vertex': Geom.C_point,
            'normal': Geom.C_normal,
            'texcoord': Geom.C_texcoord,
            'color': Geom.C_color,
        }.get(k, Geom.C_other)
        if k == 'color':
            fmt.addColumn(InternalName.make(k), 4, Geom.NT_uint8, kind)
            parts.append(a.astype('u1').reshape(n, -1))
        else:
            fmt.addColumn(InternalName.make(k), a.shape[1], Geom.NT_float32, kind)
            parts.append(np.ascontiguousarray(a, 'f4').view('u1').reshape(n, -1))
    f = GeomVertexFormat()
    f.addArray(fmt)
    vd = GeomVertexData(name, GeomVertexFormat.registerFormat(f), Geom.UH_static)
    vd.uncleanSetNumRows(n)
    raw = np.concatenate(parts, 1)
    h = vd.modifyArrayHandle(0)
    if fmt.getStride() != raw.shape[1]:
        raw = np.pad(raw, ((0, 0), (0, fmt.getStride() - raw.shape[1])))
    h.copyDataFrom(raw.tobytes())
    p = GeomTriangles(Geom.UH_static)
    p.setIndexType(Geom.NT_uint32)
    ia = p.modifyVertices()
    ia.uncleanSetNumRows(len(triangles) * 3)
    ia.modifyHandle().copyDataFrom(np.ascontiguousarray(triangles, 'u4').tobytes())
    g = Geom(vd)
    g.addPrimitive(p)
    k = GeomNode(name)
    k.addGeom(g)
    return NodePath(k)


def icosphere(steps):
    t = (1 + 5**0.5) / 2
    v = [
        (-1, t, 0),
        (1, t, 0),
        (-1, -t, 0),
        (1, -t, 0),
        (0, -1, t),
        (0, 1, t),
        (0, -1, -t),
        (0, 1, -t),
        (t, 0, -1),
        (t, 0, 1),
        (-t, 0, -1),
        (-t, 0, 1),
    ]
    f = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    v = [np.array(q) / np.linalg.norm(q) for q in v]
    for _ in range(steps):
        m, g = {}, []

        def center(a, b):
            k = (min(a, b), max(a, b))
            if k not in m:
                q = v[a] + v[b]
                m[k] = len(v)
                v.append(q / np.linalg.norm(q))
            return m[k]

        for a, b, c in f:
            x, y, z = center(a, b), center(b, c), center(c, a)
            g += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        f = g
    return np.array(v), np.array(f)


class Game(ShowBase):
    def __init__(self, store=False):
        self.with_store = store
        self.immediate = True
        self.is_waiting = False
        migrate(os.path.dirname(scores_path()))
        threading.Thread(target=tidy, args=(os.path.dirname(scores_path()),), daemon=True).start()
        self.settings = load_settings(settings_path())
        set_language(self.settings['language'])
        self.sound_at_start = (self.settings['headphones'], round(self.settings['ears'], 1))
        configure_openal(os.path.dirname(scores_path()), *self.sound_at_start, os.path.join(DATA, 'head48.mhr'))
        self.spatial = None
        ShowBase.__init__(self)
        self.disableMouse()
        self.setBackgroundColor(0.012, 0.026, 0.045)
        self.camLens.setNearFar(0.08, 70)
        self.cam_before, self.cam_offset = None, np.zeros(3)
        self.rng = random.Random()
        self.sound_on = True
        self.following = []
        self._setup_graphics()
        self._build_world()
        self._build_character()
        self._build_hud()
        self._setup_sound()
        self.x = self.y = self.time = 0.0
        self.giants = []
        self._mode()
        self.pillars, self.types, self.trap, self.report = Pillars(self), BallTypes(self), Awakening(self), Report(self, self.font)
        self.rescue = self.rival = None
        self.stealthy = self.tagging = self.custom = False
        self.slime_drag = self.falling_in = self.depth = self.dark_level = 0.0
        self.best_scores = dict.fromkeys(BEST_KEYS, 0)
        try:
            a = json.load(open(scores_path()))
            self.best_scores = dict(corridor=a['best'], **{q: a.get(q, 0) for q in BEST_KEYS[1:]})
        except Exception:
            pass
        self.apply_ball_material()
        self.level = Level(self, os.path.join(os.path.dirname(scores_path()), 'levels'), os.path.join(DATA, 'levels'))
        self.editor = LevelEditor(self)
        self.trying = False
        self.defence = Defence(self, self._beam)
        self.hunt = Hunt(self)
        self.menu = Menu(self, self.font)
        self.pad = Gamepad(self)
        self.photo = PhotoMode(self, self.font)
        self.saved_state = json.dumps(self.settings)
        self.exitFunc = self.on_exit
        self.taskMgr.doMethodLater(0.5, self._autosave, 'save')
        self.keys = {}
        self.pull = None
        self.editor_view = [0.0, 2.95, 0.84]
        self.head_rel = None
        self.pointer = False
        self.accept('mouse1', self._grab, [True])
        self.accept('mouse1-up', self._grab, [False])
        self.accept('mouse3', self._grab, [True, True])
        self.accept('mouse3-up', self._grab, [False])
        for n, ts in dict(
            forward=('w', 'arrow_up'),
            back=('s', 'arrow_down'),
            left=('a', 'arrow_left'),
            right=('d', 'arrow_right'),
            sprint=('shift', 'lshift', 'rshift'),
            walk=('alt', 'lalt'),
        ).items():
            for t in ts:
                self.accept(t, self._key_down, [n])
                self.accept(t + '-up', self.keys.__setitem__, [n, 0])
                for m in (
                    'shift-',
                    'control-',
                    'alt-',
                    'shift-control-',
                    'shift-alt-',
                ):  # even while Shift/Ctrl/Alt is held
                    if len(t) == 1 or t.startswith('arrow'):
                        self.accept(m + t, self._key_down, [n])
        for m in ('', 'shift-', 'control-', 'alt-'):
            self.accept(m + 'space', self.jump)
            self.accept(m + 'c', self.slide)
        self.accept('control', self.slide)
        self.accept('lcontrol', self.slide)
        self.accept('wheel_up', self.zoom_by, [-0.3])
        self.accept('wheel_down', self.zoom_by, [0.3])
        self.yaw, self.pitch, self.distance_to, self.mouse_an = 0.0, -0.10, 3.5, False
        self.accept('r', lambda: self.mode in ('running', 'end', 'pause') and self.reset())
        self.accept('enter', self._enter)
        self.accept('p', self.pause)
        self.accept('escape', self.pause)
        self.accept('t', lambda: self.mode == 'photo' and self.photo.toggle_hints())
        for t, n in (('e', 'rise'), ('q', 'down')):
            for m in ('', 'shift-'):
                self.accept(m + t, self.keys.__setitem__, [n, 1])
            self.accept(t + '-up', self.keys.__setitem__, [n, 0])
        self.accept(
            'q', lambda: (self.keys.__setitem__('down', 1), self.mode in ('pause', 'start', 'end') and self.quit_game())
        )
        self.accept('h', lambda: self.mode in ('pause', 'end') and self.open_main_menu())
        self.accept('f1', self.toggle_fps)
        self.accept('f2', self.toggle_reflections)
        self.accept('f11', self.toggle_fullscreen)
        for m in ('', 'shift-', 'control-', 'alt-'):
            self.accept(m + 'v', self.toggle_view)
            self.accept(m + 'x', self.types.discharge)
            self.accept(m + 'e', lambda: (self.keys.__setitem__('rise', 1), self.types.rip()))
            self.accept(m + 'g', self.toggle_see_through)
        for m in ('', 'shift-', 'control-'):
            self.accept(m + 'tab', lambda: self.hunting and self.mode == 'running' and self.hunt.change_cannon())
        self.accept('m', self.muted)
        self.accept('aspectRatioChanged', self._window)
        self.apply_reflections()
        self.apply_detail()
        self.apply_volume()
        self.reset()
        self.open_main_menu()
        self.taskMgr.add(self._frame, 'game')

    # ---- Graphics
    def _shader(self, v, f):
        return Shader.make(Shader.SL_GLSL, v, f)

    def _tex(self, n, clamp=False, aniso=8):
        t = self.loader.loadTexture(Filename.fromOsSpecific(os.path.join(DATA, n)))
        t.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        t.setAnisotropicDegree(aniso)
        if clamp:
            t.setWrapU(SamplerState.WM_clamp)
            t.setWrapV(SamplerState.WM_clamp)
        return t

    def _setup_graphics(self):
        r = self.render
        self.sh = {
            k: self._shader(*v)
            for k, v in dict(
                device=(S.DEVICE_V, S.DEVICE_F),
                searchlight=(S.SEARCHLIGHT_V, S.SEARCHLIGHT_F),
                character=(S.CHARACTER_V, S.CHARACTER_F),
                ball=(S.BALL_V, S.GOO_F),
                strand=(S.STRAND_V, S.GOO_F),
                room=(S.ROOM_V, S.ROOM_F),
                gate=(S.ROOM_V, S.GATE_F),
                bright=(S.FULLSCREEN_V, S.BRIGHT_F),
                image=(S.FULLSCREEN_V, S.IMAGE_F),
            ).items()
        }
        u = self._tex('environment.png', aniso=1)
        u.setWrapV(SamplerState.WM_clamp)
        self.pta_around = PTA_LVecBase4f([LVector4f(0)] * 4)
        self.pta_shadows = PTA_LVecBase4f([LVector4f(0, 0, -99, 0.01)] * 40)
        r.setShaderInputs(
            away=LVector4f(0),
            special=LVector4f(0),
            solid=1.0,
            env=u,
            shadows=self.pta_shadows,
            around_eye=self.pta_around,
            n_shadows=0,
            camera_pos=LVector3f(0),
            player_pos=LVector3f(0),
        )
        # main picture -> floating point texture with antialiasing, then bloom + colour grading
        self.fm = FilterManager(self.win, self.cam)
        t, h1, h2 = Texture('image'), Texture('h1'), Texture('h2')
        fb = FrameBufferProperties()
        fb.setFloatColor(True)
        fb.setRgbaBits(16, 16, 16, 16)
        fb.setDepthBits(24)
        fb.setMultisamples(4)
        self.ende_quad = self.fm.renderSceneInto(colortex=t, fbprops=fb)
        if self.ende_quad is None:
            fb.setMultisamples(0)
            self.ende_quad = self.fm.renderSceneInto(colortex=t, fbprops=fb)
        small = FrameBufferProperties()
        small.setFloatColor(True)
        small.setRgbaBits(16, 16, 16, 16)
        q1 = self.fm.renderQuadInto(colortex=h1, div=4, fbprops=small)
        q2 = self.fm.renderQuadInto(colortex=h2, div=4, fbprops=small)
        q1.setShader(self.sh['bright'])
        q1.setShaderInputs(source=t, step=LVector2f(0.0032, 0), threshold=1.0)
        q2.setShader(self.sh['bright'])
        q2.setShaderInputs(source=h1, step=LVector2f(0, 0.0056), threshold=0.0)
        for x in (h1, h2):
            x.setWrapU(SamplerState.WM_clamp)
            x.setWrapV(SamplerState.WM_clamp)
        self.ende_quad.setShader(self.sh['image'])
        self.ende_quad.setShaderInputs(source=t, specular=h2, red=0.0, alarm=0.0)
        r.setAntialias(AntialiasAttrib.MMultisample)
        # floor reflection at half resolution
        self.mirror_tex = Texture('mirror')
        fb = FrameBufferProperties()
        fb.setFloatColor(True)
        fb.setRgbaBits(16, 16, 16, 16)
        fb.setDepthBits(24)
        self.sp_buf = self.win.makeTextureBuffer('mirror', 800, 450, self.mirror_tex, False, fb)
        self.sp_buf.setSort(-50)
        self.sp_buf.setClearColor((0.012, 0.026, 0.045, 1))
        self.mirror_tex.setWrapU(SamplerState.WM_clamp)
        self.mirror_tex.setWrapV(SamplerState.WM_clamp)
        self.mirror_tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        self.sp_cam = self.makeCamera(self.sp_buf, lens=self.camLens)
        self.sp_cam.reparentTo(r)
        self.sp_cam.node().setCameraMask(HIDE_FROM_MIRROR)
        self.cam.node().setCameraMask(BitMask32.bit(0))
        self.sp_cam.node().setInitialState(
            RenderState.make(
                CullFaceAttrib.makeReverse(),
                ShaderAttrib.make()
                .setShaderInput(ShaderInput('pov', LVector4f(0)))
                .setShaderInput(ShaderInput('wall_mirrors', LVector4f(0), 10))
                .setShaderInput(ShaderInput('flipped', LVector4f(1), 10)),
            )
        )
        self.wall_mirrors = WallMirrors(self)
        self.hide_head = None
        self._head(False)
        self.mirror = True
        r.setShaderInputs(mirror=self.mirror_tex, with_reflection=1.0, flipped=0.0)
        self._window()

    def _head(self, away):
        """In first person only the main camera hides her own head, the floor reflection still shows it."""
        if away != self.hide_head:
            self.hide_head = away
            self.cam.node().setInitialState(
                RenderState.make(ShaderAttrib.make().setShaderInput(ShaderInput('pov', LVector4f(float(away)))))
            )

    def _window(self):
        if hasattr(self, 'mirror_tex'):
            f = self.fm.sizes[0][0]
            self.render.setShaderInput('size', LVector2f(max(self.win.getXSize() * f, 1), max(self.win.getYSize() * f, 1)))

    def _build_chamber(self, wide, long):
        """Chamber with half width and half length in metres: corridor pieces with a wall made of the same parts at both ends. Every hole is a gun"""
        if (wide, long, self.map_name) == self.room_size:
            return
        self.room_size = wide, long, self.map_name
        on_map = self.map_name != 'corridor'
        v, n, uv, m, light = self.parts_mesh
        dm = m[::3]
        center = v.reshape(-1, 3, 3).mean(1)
        ring = (dm == 4) & (center[:, 2] > 0.2)
        if self.room:
            self.room.removeNode()
        self.room = self.render.attachNewNode('chamber')
        self.holes = []
        further = v.copy()
        further[:, 0] += np.where(abs(v[:, 0]) > 0.9, np.sign(v[:, 0]) * (wide - HALF_WIDTH), 0)

        def part_load(name, selection, points, normals):
            q = np.repeat(selection, 3)
            k = int(q.sum())
            c = np.zeros((k, 4))
            c[:, 0] = m[q]
            p = mesh(name, np.arange(k).reshape(-1, 3), vertex=points[q], normal=normals[q], texcoord=uv[q], color=c)
            p.setShader(self.sh['room'])
            p.setShaderInputs(light=light, glow=5.0)
            p.setTwoSided(True)
            return p

        def add_port(p, i, place, away):
            p.setShaderInput('glow', 0.22)
            if abs(i * SEGMENT_LENGTH) < (long if away < 2 else wide) - 0.45:
                self.holes.append(
                    dict(
                        np=p,
                        place=np.array(place, float),
                        sideways=i * SEGMENT_LENGTH,
                        index=(away, i),
                        charging=0.0,
                        away=away,
                        seed=0.0,
                        follow=0,
                        latest=-1.0,
                    )
                )

        walls, ground = part_load('walls', ~ring & (dm != 2), further, n), part_load('ground', dm == 2, further, n)
        ground.hide(HIDE_FROM_MIRROR)
        rings = [part_load('ring', ring & (np.sign(center[:, 0]) == s), further, n) for s in (-1, 1)]
        pieces = math.ceil((long - SEGMENT_LENGTH / 2) / SEGMENT_LENGTH) + 1
        pieces_long = pieces + 1
        for i in range(-pieces, pieces + 1):
            p = self.room.attachNewNode('piece')
            p.setY(i * SEGMENT_LENGTH - SEGMENT_LENGTH / 2)
            if on_map:
                self.maps.piece(p, self.map_name, wide + WALL_GAP, i + 40).setY(SEGMENT_LENGTH / 2)
            else:
                walls.instanceTo(p)
            ground.instanceTo(p)
            if abs(i) < pieces:
                for q, x in enumerate(rings):
                    add_port(x.copyTo(p), i, ((-1, 1)[q] * (wide - 0.02), i * SEGMENT_LENGTH, 1.45), q)
        outer = (center[:, 0] > 2.2 + WIDENED) & (dm != 2) & (dm != 3)
        pieces = math.ceil((wide - SEGMENT_LENGTH / 2) / SEGMENT_LENGTH)
        for s in (-1, 1):
            turn = lambda a: np.stack([-s * a[:, 1], s * a[:, 0], a[:, 2]], 1)
            wall = turn(v - [2.51 + WIDENED - long - 0.10, SEGMENT_LENGTH / 2, 0])
            sideways = turn(n)
            for r in (False, True)[on_map:]:
                p = part_load('end_wall', outer & (ring == r), wall, sideways)
                for i in range(-pieces, pieces + 1):
                    x = p.copyTo(self.room)
                    x.setX(i * SEGMENT_LENGTH)
                    if r:
                        add_port(x, i, (i * SEGMENT_LENGTH, s * (long - 0.02), 1.45), 2 + (s > 0))
        if on_map:
            self.maps.end_walls(self.room, self.map_name, wide, long + WALL_GAP, SEGMENT_LENGTH)
            for i in [q * w for w in range(pieces_long, pieces_long + MAPS[self.map_name][4] + 1) for q in (-1, 1)]:
                self.maps.piece(self.room, self.map_name, wide + WALL_GAP, i + 40).setY(i * SEGMENT_LENGTH)  # hall behind the corners
        self.room.hide()
        self.wall_mirrors.size(wide + 0.06, long + 0.06)
        self.guns()

    def use_map(self):
        """put up the surroundings chosen in the menu; the mirror chamber needs its own smooth walls"""
        self.map_name = 'corridor' if self.mirrored else self.settings['map']
        self.balls_ceiling = MAPS[self.map_name][3]
        if self.map_name != self.corridor_map:
            self.corridor_map = self.map_name
            for i, s in enumerate(self.segments):
                if s['scenery'] is not None:
                    s['scenery'].removeNode()
                    s['scenery'] = None
                if self.map_name == 'corridor':
                    s['classic'].show()
                else:
                    s['classic'].hide()
                    s['scenery'] = self.maps.piece(s['np'], self.map_name, HALF_WIDTH + WALL_GAP, i)
                    s['scenery'].setY(SEGMENT_LENGTH / 2)

    def guns(self):
        """which holes shoot: all of them, in defence mode only the middle one of each wall (there they can be disabled)"""
        [k['np'].setShaderInput('glow', 0.22) for k in self.holes]
        self.cannons = [k for k in self.holes if k['index'][1] == 0 or not getattr(self, 'resists', False)]

    def _build_world(self):
        self.render.setShaderInputs(blackout=1.0, lamp=LVector4f(0), lamp_dir=LVector3f(0, 1, 0))
        d = np.load(os.path.join(DATA, 'corridor.npz'))
        v, n, uv, m = d['v'].copy(), d['n'], d['uv'], d['m']
        v[:, 0] += np.where(abs(v[:, 0]) > 0.9, np.sign(v[:, 0]) * WIDENED, 0)
        dm = m[::3]
        center = v.reshape(-1, 3, 3).mean(1)
        ring = (dm == 4) & (center[:, 2] > 0.2)
        light = self._tex('light.png', True)

        def part_load(name, s):
            q = np.repeat(s, 3)
            k = q.sum()
            c = np.zeros((k, 4))
            c[:, 0] = m[q]
            p = mesh(name, np.arange(k).reshape(-1, 3), vertex=v[q], normal=n[q], texcoord=uv[q], color=c)
            p.setShader(self.sh['room'])
            p.setShaderInputs(light=light, glow=5.0)
            p.setTwoSided(True)
            return p

        walls, ground = part_load('walls', ~ring & (dm != 2)), part_load('ground', dm == 2)
        ground.node().setIntoCollideMask(BitMask32(0))
        ground.hide(HIDE_FROM_MIRROR)
        rings = [part_load('ring', ring & (np.sign(center[:, 0]) == s)) for s in (-1, 1)]
        self.segments = []
        for i in range(SEGMENT_COUNT):
            p = self.render.attachNewNode('segment')
            classic = walls.instanceTo(p)
            ground.instanceTo(p)
            r = [x.copyTo(p) for x in rings]
            self.segments.append(dict(np=p, classic=classic, scenery=None, rings=r, charging=[0, 0], i=0, seed=[0.0, 0.0], follow=[0, 0]))
        self.parts_mesh = v, n, uv, m, light
        self.room = None
        self.room_size = None
        self.maps, self.map_name, self.corridor_map = Maps(self, mesh), 'corridor', 'corridor'
        self._build_chamber(HALF_WIDTH, HALF_LENGTH)

        # gate
        def box(a, b):
            a, b = np.array(a, float), np.array(b, float)
            e = np.array([[(a, b)[i][0], (a, b)[j][1], (a, b)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            return e, np.array(
                [
                    (0, 1, 3),
                    (0, 3, 2),
                    (4, 6, 7),
                    (4, 7, 5),
                    (0, 4, 5),
                    (0, 5, 1),
                    (2, 3, 7),
                    (2, 7, 6),
                    (0, 2, 6),
                    (0, 6, 4),
                    (1, 5, 7),
                    (1, 7, 3),
                ]
            )

        V, F = [], []
        for a, b in (
            ((-3.5, -0.05, 0), (-3.4, 0.05, 3.0)),
            ((3.4, -0.05, 0), (3.5, 0.05, 3.0)),
            ((-3.5, -0.05, 2.95), (3.5, 0.05, 3.05)),
            ((-3.5, -0.04, 0), (3.5, 0.04, 0.012)),
        ):
            e, f = box(a, b)
            F.append(f + 8 * len(V))
            V.append(e)
        V = np.concatenate(V)
        self.gate = mesh(
            'gate',
            np.concatenate(F),
            vertex=V,
            normal=V * 0 + [0, -1, 0],
            texcoord=V[:, :2],
            color=np.zeros((len(V), 4)),
        )
        self.gate.setShader(self.sh['gate'])
        self.gate.setShaderInput('glow', 5.0)
        self.gate.setTwoSided(True)
        self.gate.reparentTo(self.render)
        self.glue = GlueTraps(self)
        self.drones, self.slime = Drones(self, mesh, icosphere, light), Slime(self)
        self.gate_y = float(GATE_EVERY)
        self.traps = Traps(self, mesh, light)
        self.barrels, self.hook = Cannons(self, mesh), GrapplingHook(self, mesh)
        self.darkness, self.escape_room, self.closing_walls = Blackout(self), EscapeRoom(self), ShrinkingChamber(self)
        self.stealth = Stealth(self)

        def beam():  # green burst of light for defence mode
            v, f = icosphere(2)
            v = np.array(v, float)
            c = np.zeros((len(v), 4))
            c[:, 0] = 9
            p = mesh('beam', f, vertex=v * [0.022, 0.24, 0.022], normal=v, texcoord=np.full((len(v), 2), 0.5), color=c)
            p.setShader(self.sh['room'])
            p.setShaderInputs(light=light, glow=9.0)
            p.reparentTo(self.render)
            p.hide()
            return p

        self._beam = beam
        self.black = DirectFrame(parent=self.render2d, frameSize=(-1, 1, -1, 1), frameColor=(0, 0, 0, 1))
        self.black.setTransparency(TransparencyAttrib.MAlpha)
        self.black.hide()
        # ball pool
        self.ball_list = [icosphere(4), icosphere(3), icosphere(5)]  # normal, far away, big and close
        self.ball_pool = []
        self.transparent = self.was_transparent = False
        self.pta_cones = PTA_LVecBase4f([LVector4f(0)] * 96)
        z = np.array(
            [[math.cos(a), math.sin(a), t] for t in np.linspace(0, 1, 13) for a in np.linspace(0, 2 * math.pi, 13)[:-1]]
        )
        f = [(k * 12 + i, k * 12 + (i + 1) % 12, (k + 1) * 12 + i) for k in range(12) for i in range(12)] + [
            (k * 12 + (i + 1) % 12, (k + 1) * 12 + (i + 1) % 12, (k + 1) * 12 + i) for k in range(12) for i in range(12)
        ]

    def _everywhere(self, p):
        for n in [p] + list(p.findAllMatches('**/+GeomNode')):
            n.node().setBounds(OmniBoundingVolume())
            n.node().setFinal(True)

    def _ball_page(self):
        p = self.render.attachNewNode('ball')
        for i, (v, f) in enumerate(self.ball_list):
            q = mesh('ball', f, vertex=v)
            q.reparentTo(p)
            if i != 1:  # reflections always make do with the coarser mesh
                q.hide(HIDE_FROM_MIRROR | BitMask32.bit(5))
        p.setShader(self.sh['ball'])
        p.setTwoSided(True)
        self._everywhere(p)
        e, near = PTA_LVecBase4f([LVector4f(0)] * 14), PTA_LVecBase4f([LVector4f(0)] * 6)
        p.setShaderInputs(
            cold=0.0,
            field=LVector2f(0),
            plane=e,
            cones=self.pta_cones,
            n_cones=0,
            near_cones=near,
            n_planes=0,
            opacity=1.0,
            ball=LVector4f(0),
            anchor=LVector4f(0),
            extra=LVector4f(0),
        )
        return p, as_array(e), as_array(near), [q.node() for q in p.getChildren()]

    def _build_character(self):
        d = dict(np.load(os.path.join(DATA, 'character.npz')))
        j = json.load(open(os.path.join(DATA, 'character.json')))
        self.body_mesh = {k: v for k, v in np.load(os.path.join(DATA, 'body.npz')).items()}
        self.make_mesh = mesh
        self.shoe_meshes = shoes.MeshStore(DATA, j['bones'], d['heads'])
        d.update(self.shoe_meshes.base_form())
        self.body = Body(d, np.load(os.path.join(DATA, 'motion.npz')), self.body_mesh['v'][::6].astype(float))
        self.pta_bones = PTA_LVecBase4f([LVector4f(0)] * 72)
        self.character = self.render.attachNewNode('character')
        white = Texture()
        white.setup2dTexture(1, 1, Texture.T_unsigned_byte, Texture.F_rgba8)
        white.setClearColor((1, 1, 1, 1))
        white.clearImage()
        self.tailor = Tailor(self.body_mesh, self.body.heads, self.body.names)
        self.store = CutStore(
            self.tailor, os.path.join(os.path.dirname(scores_path()), 'cuts') if self.with_store else None
        )
        self.old, self.outfit_node = self.character.attachNewNode('runner'), self.character.attachNewNode('outfit')
        for i, n in enumerate(('suit', 'skin', 'gloves', None, 'eyes', 'brows', 'hair', 'lashes')):
            if n is None:
                continue  # shoes and stockings: shoes.py
            p = mesh(
                n,
                d[n + '_t'],
                vertex=d[n + '_v'],
                normal=d[n + '_n'],
                texcoord=d[n + '_uv'],
                gi=d[n + '_i'].astype('f4'),
                gw=d[n + '_w'],
                kl=np.zeros((len(d[n + '_v']), 4)),
            )
            if n == 'skin':
                self.skin_tex = self._tex('skin.png')
            p.reparentTo(self.old if i < 3 else self.character)
            p.setShader(self.sh['character'])
            p.setTwoSided(True)
            f = os.path.join(DATA, n + '.png')
            p.setShaderInputs(fabric=i, image=self._tex(n + '.png') if os.path.exists(f) else white)
            if n in ('brows', 'lashes', 'hair', 'eyes'):
                p.setTransparency(TransparencyAttrib.MMultisample if n == 'hair' else TransparencyAttrib.MAlpha)
            if n in ('brows', 'lashes'):
                p.setDepthOffset(1)
                p.setBin('transparent', 10)
        p = mesh('neck_lid', **neck_lid(self.body_mesh))
        p.reparentTo(self.character)
        p.setShader(self.sh['character'])
        p.setTwoSided(True)
        p.setShaderInputs(fabric=1, image=self.skin_tex)
        # bare foot: pointed for high shoes, and flat
        v, no, t = d['foot_v'], d['foot_n'], d['foot_t']
        z = v[t][:, :, 2].max(1)
        zb = d['barefoot_v'][d['barefoot_t']][:, :, 2].max(1)
        for kind, q, tri, pos in (
            (1, 'foot', t[z < 0.222], v),
            (1, 'barefoot', d['barefoot_t'][zb < 0.222], d['barefoot_v']),
        ):
            p = mesh(
                'foot_high' if q == 'foot' else 'foot_flat',
                tri,
                vertex=pos,
                normal=d[q + '_n'],
                texcoord=d[q + '_uv'],
                gi=d[q + '_i'].astype('f4'),
                gw=d[q + '_w'],
                kl=np.zeros((len(pos), 4)),
            )
            p.reparentTo(self.character)
            p.setShader(self.sh['character'])
            p.setTwoSided(True)
            p.setShaderInputs(fabric=kind, image=self.skin_tex)
        n = self.body.index
        self.pta_springs, self.pta_shape = (PTA_LVecBase4f([LVector4f(0)] * k) for k in (5, 3))
        self.sway = [
            Spring(n['spine02'], (-0.072, 0.220, 1.232), 2.25, 0.22, 0.028, (0.20, 0.25, 0.32)),
            Spring(n['spine02'], (0.072, 0.220, 1.232), 2.50, 0.22, 0.028, (0.20, 0.25, 0.32)),
            Spring(n['head'], (0, -0.045, 1.38), 1.5, 0.30, 0.075, (0.6, 0.6, 0.25)),
            Spring(n['root'], (-0.072, -0.020, 0.885), 2.85, 0.20, 0.022, (0.16, 0.22, 0.27)),
            Spring(n['root'], (0.072, -0.020, 0.885), 3.10, 0.20, 0.022, (0.16, 0.22, 0.27)),
        ]
        self.hairstyles = hairstyles.Hairstyles(DATA)
        self.hairstyle_worn = 0
        self.footwear = shoes.Footwear(self, self.character)
        self._everywhere(self.character)
        self.render.setShaderInput('shaft_to', 9.0)
        self.render.setShaderInput('stocking_to', -9.0)
        self.render.setShaderInput('boot_to', -9.0)
        self.render.setShaderInput('net_to', -9.0)
        self.render.setShaderInput('foot_bend', LVector4f(0.21, 0.06, 0.785, 0.111))
        self.render.setShaderInput('tightness_to', 1.0)
        self.cones_open = 0
        self.swatch = None
        self.render.setShaderInput('cut_field', self._field_image(np.zeros((2, 2, 4), 'f4')))
        self.pta_colors, self.pta_materials = (PTA_LVecBase4f([LVector4f(0)] * 4) for _ in range(2))
        self.outfit_worn = 0
        self.character.setShaderInputs(
            bones=self.pta_bones,
            offset=LVector3f(*j['off']),
            measure=LVector4f(j['yv'], j['yn'], j['neckY'], j['ya']),
            measure2=LVector4f(j['waist'], j['kneeY'], j['hipY'], j['footY']),
            zk=LVector4f(*j['zk'][:4]),
            xk=LVector4f(*j['xk'], 0),
            color=self.pta_colors,
            kind=self.pta_materials,
            mask=0.0,
            studio=0.0,
            spring=self.pta_springs,
            oil=float(self.settings['oil']),
            sheer=0.0,
        )
        self.character.setShaderInputs(shape=self.pta_shape)
        self.show_shape()
        self.body.shape(self.settings['shape'])
        self.wear_outfit()

    def wear_outfit(self):
        """Puts on the chosen outfit. If it is not sewn yet, the old one stays on until the tailor is done."""
        index = self.settings['outfit']
        self.is_waiting = False
        if index != self.outfit_worn:
            if index and not self.immediate and not self.store.da(index) and self.store.working():
                self.is_waiting = True
                self.store.wish(index)
                return
            for p in self.outfit_node.getChildren():
                p.removeNode()
            if index:
                self.sew(index, self.outfit_node, self.body, not self.immediate)
            else:
                self.body.set_clothing(None)
            self.outfit_worn = index
        self.old.hide() if index else self.old.show()
        self.outfit_node.show() if index else self.outfit_node.hide()
        self.apply_colors()

    def start_tailor(self):
        """From here on changing clothes no longer freezes the picture"""
        self.immediate = False
        if (
            not self.outfit_worn
        ):  # an invisibly small piece of fabric: the graphics driver compiles the fabric shader now instead of at the first change of clothes
            k = self.body_mesh
            i = k['t'][0]
            e = np.zeros((3, 4), 'f4')
            p = self.swatch = mesh(
                'swatch',
                np.array([[0, 1, 2]]),
                vertex=k['v'][i],
                normal=k['n'][i],
                texcoord=k['uv'][i],
                gi=k['i'][i].astype('f4'),
                gw=k['w'][i],
                kl=e,
            )
            p.reparentTo(self.character)
            p.setShader(self.sh['character'])
            p.setTwoSided(True)
            p.setShaderInputs(fabric=8, image=self.skin_tex, mask=1.0)
            p.setTransparency(TransparencyAttrib.MMultisample)
            self._everywhere(p)
        self.store.start(self.settings['outfit'] or 1, self.body.body_form)
        self.taskMgr.doMethodLater(0.1, self._on_tailor, 'tailor')

    def _on_tailor(self, task):
        index = self.settings['outfit']
        self.menu.wait(self.is_waiting)
        if self.is_waiting and (self.store.da(index) or not self.store.working()):
            self.wear_outfit()
            self.menu.wait(self.is_waiting)
        if self.cones_open:
            self._cones_fetch(False)
        return task.again

    def _cones_fetch(self, waiting):
        """take over the body shape under the clothing as soon as it is computed"""
        index, k = self.cones_open, self.body
        w = self.store.cones_da(index, k.body_form)
        if w is None and waiting:
            w = self.store.cones_compute(index, k)
        if w is None:
            self.store.cones_background(index, k)
            return
        k.take_over(w, OUTFITS[index].get('barefoot', False))
        self.cones_open = 0

    def done_attract(self):
        """everything must fit before the game starts"""
        if self.is_waiting:
            s, self.immediate = self.immediate, True
            self.wear_outfit()
            self.immediate = s
            self.menu.wait(False)
        if self.cones_open:
            self._cones_fetch(True)

    @staticmethod
    def _field_image(f):
        """cut field (see tailor.py) as a texture for the vertex shader"""
        t = Texture('cut_field')
        t.setup2dTexture(f.shape[1], f.shape[0], Texture.T_float, Texture.F_rgba32)
        t.setRamImage(np.ascontiguousarray(f[..., [2, 1, 0, 3]], 'f4').tobytes())
        t.setMinfilter(Texture.FT_linear)
        t.setMagfilter(Texture.FT_linear)
        t.setWrapU(Texture.WM_clamp)
        t.setWrapV(Texture.WM_clamp)
        return t

    def sew(self, index, parents, body, in_background=False):
        """Builds outfit number `index` as children of `parents` and fits the body shape to it"""
        mask, meshes = self.store.fetch(index)
        field = self._field_image(self.store.fields[index])
        k = self.body_mesh
        kl = np.zeros((len(mask), 4))
        kl[:, 0] = mask
        parts = [
            (
                1,
                mesh(
                    'skin',
                    k['t'],
                    vertex=k['v'],
                    normal=k['n'],
                    texcoord=k['uv'],
                    gi=k['i'].astype('f4'),
                    gw=k['w'],
                    kl=kl,
                ),
            )
        ]
        for q in meshes:
            t = q.pop('t')
            parts.append((8, mesh('fabric', t, texcoord=q['vertex'][:, :2], **q)))
        for i, p in parts:
            p.reparentTo(parents)
            p.setShader(self.sh['character'])
            p.setTwoSided(True)
            p.setShaderInputs(
                fabric=i,
                image=self.skin_tex,
                mask=1.0,
                cut_field=field,
                tightness_to=OUTFITS[index].get('tightness_to', 1.0),
            )
            self._everywhere(p)
            if i == 8:
                p.setTransparency(TransparencyAttrib.MMultisample)  # fabric edges take part in the antialiasing
            if i == 8 and parents is self.outfit_node and self.swatch:
                self.swatch.removeNode()
                self.swatch = None
        w = self.store.cones_da(index, body.body_form)
        if body is self.body:
            self.cones_open = 0
        if w is None and in_background:
            body.set_clothing(None)
            self.cones_open = index
            return  # until then the shape without clothing applies
        body.take_over(
            w if w is not None else self.store.cones_compute(index, body), OUTFITS[index].get('barefoot', False)
        )

    def show_shape(self):
        """body shape at once in the picture; the cones for balls and falling follow in shape_ready"""
        f = body_shape.items(self.settings['shape']) + [0.0, 0.0]
        self.pta_shape[0], self.pta_shape[1], self.pta_shape[2] = (LVector4f(*f[i : i + 4]) for i in (0, 4, 8))
        self.character.setShaderInput('oil', float(self.settings['oil']))

    def shape_ready(self):
        if self.body.body_form == self.settings['shape']:
            return
        self.body.shape(self.settings['shape'])
        self.outfit_worn = -1
        self.wear_outfit()
        if self.rescue is not None:
            self.rescue.k = None  # the rescued woman takes the new shape the next time she is dressed
        if self.rival is not None:
            self.rival.k = None

    def apply_colors(self):
        s = self.settings['style'][self.settings['outfit']]
        self.footwear.apply(self.settings, self.settings['outfit'], self.body)
        for i in range(4):
            m = MATERIAL[s['materials'][i]]
            self.pta_colors[i] = LVector4f(*s['colors'][i], m[4])
            self.pta_materials[i] = LVector4f(*m[:4])
        self.character.setShaderInputs(
            sheer=float(self.settings['sheer']) if self.settings['outfit'] == SHEER_OUTFIT else 0.0,
            skin_tone=LVector4f(*SKIN[self.settings['skin']][1], 1),
            hair_tone=LVector4f(*HAIR[self.settings['hair']][1]),
        )
        if self.hairstyle_worn != self.settings['hairstyle']:
            self.hairstyle_worn = self.settings['hairstyle']
            self.hairstyles.apply(self, self.character, self.hairstyle_worn, self.body)

    def _setup_sound(self):
        o = os.path.join(os.path.dirname(scores_path()), 'sounds')
        self.tn = {}
        try:
            sounds.generate(o)
            load = lambda p: self.loader.loadSfx(Filename.fromOsSpecific(p))
            self.reverb = Reverb(self, os.path.join(o, 'reverb'))
            R = SpatialAudio(self, [os.path.join(o, f'hiss{i}.wav') for i in range(3)])
            for n in ('end', 'hum', 'gate'):
                self.tn[n] = [load(os.path.join(o, n + '.wav'))]
            for p in sorted(
                glob.glob(os.path.join(DATA, '*_*.ogg'))
            ):  # sound_stick3.ogg -> 'stick', breath_calm1.ogg -> 'calm'
                a = R.load(p)
                self.reverb.knows(a, p)
                self.tn.setdefault(os.path.basename(p)[:-4].split('_')[1].rstrip('0123456789'), []).append(a)
            for n, p in mouth.generate(DATA, o):
                a = R.load(p)
                self.reverb.knows(a, p)
                self.tn.setdefault(n, []).append(a)
            self.spatial = R
            self.tn['hum'][0].setLoop(True)
            self.tn['hum'][0].setVolume(0.25)
            self.tn['hum'][0].play()
        except Exception as e:
            print('No sound:', e)

    def play_sound(self, n, volume=1.0, rise=1.0, place=None):
        """A random one of the recordings, but none of those played last. Without a place the sound comes from the character: voice from the head, footsteps from the feet."""
        kind = n
        if n == 'step' and place is None:
            n = self.footwear.step if self.tn.get(self.footwear.step) else n  # sounds like the shoe she is wearing
        if self.sound_on and self.tn.get(n):
            l = self.tn.get('muffled-' + n if self.mouth_covered and place is None else n) or self.tn[n]
            s = l.pop(self.voice_rng.randrange((len(l) + 1) // 2))
            l.append(s)
            if n not in ('end', 'hum', 'gate'):
                self.following = [q for q in self.following if q[0] is not s and q[0].status() == q[0].PLAYING]
                if place is None:
                    self.following.append((s, kind))
                    place = self._sound_place(kind)
                SpatialAudio.apply(s, place)
            v, h = max(0, min(1, volume * self.voice_rng.uniform(0.85, 1))), rise * self.voice_rng.uniform(0.98, 1.07)
            s.setVolume(v)
            s.setPlayRate(h)
            s.play()
            self.reverb.play_clip(s, v * self.settings['reverb'], h)
            return s

    def _sound_place(self, n):
        """Where a sound of the character comes from. In first person it is your own: breath and voice centred from the mouth, footsteps centred from below, no matter where she looks"""
        k = self.body
        if self.pov and self.mode in ('running', 'pause', 'end'):
            return self.spatial.own(
                *(
                    (0.15, 1.35)
                    if n == 'step'
                    else (0.20, 0.45) if n in ('splat', 'can_stick', 'release', 'shot') else (0.12, 0.09)
                )
            )
        if n in ('step', 'splat', 'can_stick', 'release', 'shot'):
            p = np.array([0, 0, 0.05 if n == 'step' else 0.9])
        else:
            j = k.index['head']
            p = k.to_world(j, k.heads[j] + [0, 0.10, 0.04])
        return np.array([self.x + p[0], self.y + p[1], p[2] + (self.z if n == 'step' else 0.0)])

    def voice(self, kind, volume=0.7, pause=1.0, chance=1.0):
        """A sound of the runner. Only one at a time, with at least `pause` seconds in between; the breath fades out meanwhile."""
        if self.time < self.voice_after or self.voice_rng.random() > chance:
            return
        a = self.play_sound(kind, volume * self.settings['voice'])
        if a:
            self.voice_after = self.time + pause
            self.breath_muted = True
            self.next_breath = max(0.0, a.length() - 0.50)

    def _struggle_sound(self):
        """While struggling: short grunts first; the more effort and load, the more often long strained and groaning ones"""
        q = self.voice_rng.random()
        heavy = 0.25 * self.burden + 0.5 * min(1.0, self.strength)
        return 'groan' if q < heavy * 0.55 else 'long' if q < heavy else 'short' if q > 0.88 else 'effort'

    def _breathe(self, dt, speed):
        """Breathing follows the effort: calm when standing, heavy when sprinting, under load and while breaking free. Whole breaths are played."""
        target = (
            1.0
            if self.struggle > 0
            else min(1.0, 0.10 + 0.115 * speed + 0.45 * self.burden * (1 if speed > 0.2 or self.lying > 0 else 0.6))
        )
        self.breath_need += (target - self.breath_need) * (
            1 - math.exp(-dt / (2.5 if target > self.breath_need else 6.0))
        )
        if self.breath_sound and self.breath_muted:
            self.breath_volume -= dt * 6
            self.breath_sound.setVolume(max(0.0, self.breath_volume))
            if self.breath_volume <= 0:
                self.breath_sound.stop()
                self.breath_sound = None
        zu = mouth.covered(self.body, self.balls.all_items, np.array([self.x, self.y, self.depth]), self.mouth_covered)
        if zu != self.mouth_covered:  # what is playing right now fades out and continues muffled (or free)
            self.mouth_covered = zu
            self.breath_muted = True
            self.next_breath = min(self.next_breath, 0.22)
            for a, n in self.following:
                if n in ('effort', 'short', 'long', 'startle', 'groan', 'weary'):
                    a.stop()
                    self.voice_after = 0.0
                    self.voice(n, 0.55, 0.8)
                    break
        self.next_breath -= dt
        if self.next_breath > 0 or self.mode not in ('running', 'end') or (self.mode == 'end' and self.end_time > 14):
            return
        p = self.breath_need
        rise = 0.97 + 0.13 * p
        # instead of a breath now and then a sound: against the ball on the mouth, exhausted under load or after the end
        chance = (
            0.55
            if self.mouth_covered
            else 0.30 if self.mode == 'end' else 0.22 if p > 0.55 and self.burden > 0.25 else 0.0
        )
        if self.time > self.voice_after + 1.2 and self.voice_rng.random() < chance:
            self.voice(
                self.voice_rng.choice(
                    ('groan', 'effort', 'effort', 'weary') if self.mouth_covered else ('weary', 'weary', 'groan')
                ),
                0.62 if self.mouth_covered else 0.30 + 0.25 * p,
                1.4,
            )
            return
        self.breath_muted = False
        self.breath_volume = (0.10 + 0.50 * p) * self.settings['voice']
        self.breath_sound = self.play_sound(
            'calm' if p < 0.33 else 'medium' if p < 0.68 else 'heavy', self.breath_volume, rise
        )
        self.next_breath = (((self.breath_sound.length() if self.breath_sound else 0) or 2.0) - 0.52) / rise + max(
            0.0, 1.5 - 2.6 * p
        ) * self.voice_rng.uniform(
            0.7, 1.3
        )  # pause after breathing out; when out of breath there is none

    # ---- HUD
    def _build_hud(self):
        f = self.loader.loadFont(Filename.fromOsSpecific(os.path.join(DATA, 'font.ttf')).getFullpath())
        f.setPixelsPerUnit(90)
        self.font = f
        T = lambda pos, gr, al, par, **k: Label(
            text='',
            pos=pos,
            scale=gr,
            align=al,
            parent=par,
            font=f,
            fg=(1, 1, 1, 0.95),
            shadow=(0, 0, 0, 0.6),
            mayChange=True,
            **k,
        )
        self.t_distance = T((0.07, -0.13), 0.085, TextNode.ALeft, self.a2dTopLeft)
        self.t_best = T((0.075, -0.19), 0.036, TextNode.ALeft, self.a2dTopLeft)
        self.t_stuck = T((-0.86, -0.085), 0.038, TextNode.ALeft, self.a2dTopRight)
        self.t_stuck.setText('STUCK')
        self.t_percent = T((-0.07, -0.085), 0.038, TextNode.ARight, self.a2dTopRight)
        self.t_bonds = T((-0.07, -0.20), 0.032, TextNode.ARight, self.a2dTopRight)
        self.bar = [
            DirectFrame(
                parent=self.a2dTopRight,
                frameSize=(0, 0.056, 0, 0.032),
                pos=(-0.86 + i * 0.0662, 0, -0.14),
                frameColor=(0, 0, 0, 0.45),
            )
            for i in range(METER_SEGMENTS)
        ]
        self.t_info = T((0, 0.42), 0.06, TextNode.ACenter, self.aspect2d)
        self.t_info.setFg((0.45, 1, 0.65, 1))
        self.t_aid = T((-0.06, 0.13), 0.036, TextNode.ARight, self.a2dBottomRight)
        self.struggle_frame = DirectFrame(
            parent=self.aspect2d,
            frameSize=(-0.52, 0.52, -0.022, 0.022),
            frameColor=(0, 0.01, 0.02, 0.7),
            pos=(0, 0, -0.62),
        )
        self.struggle_strength_bar = DirectFrame(
            parent=self.struggle_frame,
            frameSize=(0, 1, -0.015, 0.015),
            frameColor=(0.35, 1, 0.6, 0.95),
            pos=(-0.51, 0, 0),
        )
        self.struggle_time_bar = DirectFrame(
            parent=self.struggle_frame,
            frameSize=(0, 1, -0.004, 0.004),
            frameColor=(1, 0.25, 0.12, 0.95),
            pos=(-0.51, 0, -0.036),
        )
        self.t_struggle = T((0, 0.06), 0.062, TextNode.ACenter, self.struggle_frame)
        self.t_struggle.setText('BREAK FREE!   A - D - A - D')
        self.struggle_frame.hide()
        self.compass = self.a2dTopCenter.attachNewNode('compass')
        self.compass.setPos(0, 0, -0.13)
        self.t_arrow = T((0, -0.035), 0.10, TextNode.ACenter, self.compass)
        self.t_arrow.setText('\u25b2')
        self.t_wrong_way = T((0, 0.56), 0.075, TextNode.ACenter, self.aspect2d)
        self.t_wrong_way.setText('WRONG WAY - TURN AROUND!')
        self.t_wrong_way.setFg((1, 0.42, 0.2, 1))
        self.wrong_way = 0.0
        self.board = DirectFrame(
            parent=self.aspect2d, frameSize=(-4, 4, -0.29, 0.30), frameColor=(0, 0.01, 0.02, 0.68), pos=(0, 0, -0.71)
        )
        self.t_title = T((0, 0.13), 0.12, TextNode.ACenter, self.board)
        self.t_text = T((0, 0.035), 0.044, TextNode.ACenter, self.board)
        self.t_fps = T((0.04, 0.04), 0.035, TextNode.ALeft, self.a2dBottomLeft)
        self.fps_on = False

    def _show_board(self, title=None, text=''):
        if title is None:
            self.board.hide()
            self.report.hide()
        else:
            self.t_title.setText(title)
            self.t_text.setText(text)
            self.board.show()

    # ---- Controls
    @property
    def pov(self):
        return self.settings['pov'] and not self.hunting  # in the hunt you see through your own eyes, not through hers

    def _key_down(self, n):
        self.keys[n] = 1
        self.tap(n)

    def tap(self, n):
        """one jerk to the left or right while breaking free"""
        if (
            not self.hunting
            and n in ('left', 'right')
            and self.mode == 'running'
            and (self.struggle > 0 or self.balls.bonds or self.rescuing and self.rescue.near)
        ):
            self.taps.append(n)  # count even very short taps

    def jump(self):
        if self.mode == 'photo':
            return self.photo.next_y()
        if self.hunting and not self.hunt.am_pull:
            return  # she jumps on her own
        if (
            self.mode == 'running'
            and self.struggle <= 0
            and self.z <= 0
            and self.lying <= 0
            and self.slide_time <= 0
            and self.leg_load < 0.85
            and not self.stuck_to_room
        ):
            self.vz = 3.5 * (1 - 0.6 * self.leg_load)
            self.z = 0.001
            self.voice('short', 0.45, chance=0.55)

    def slide(self):
        if self.hunting and not self.hunt.am_pull:
            return
        if (
            self.mode == 'running'
            and self.slide_time <= 0
            and self.z <= 0.3
            and self.lying <= 0
            and self.burden < 0.7
            and np.hypot(*self.v) > 1.2
            and not self.stuck_to_room
        ):
            self.slide_time = 0.8
            self.voice('short', 0.4, chance=0.5)
            self.v *= max(1.0, 5.2 * (1 - 0.6 * self.burden) / np.hypot(*self.v))

    def zoom_by(self, d):
        if self.mode == 'photo':
            self.photo.zoom(d)
        elif self.mode == 'editor':
            self.editor.scroll(-d * 6)
        elif self.mode == 'outfit_page':
            self.editor_view[1] = min(3.1, max(0.8, self.editor_view[1] + d * 0.8))
        elif self.mode == 'end':
            self._orbit(0, 0, d) if not self.pov else None
        else:
            self.distance_to = min(5.5, max(1.8, self.distance_to + d))

    def _update_mouse(self):
        """The mouse turns the camera; the pointer is kept invisibly in the middle meanwhile."""
        active = (
            self.mode in ('running', 'photo')
            or self.mode == 'end'
            and (self.board.isHidden() or self.pov and not self.pointer)
        ) and self.win.getProperties().getForeground()
        if active != self.mouse_an:
            p = WindowProperties()
            p.setCursorHidden(active)
            if hasattr(self.win, 'requestProperties'):
                self.win.requestProperties(p)
        cx, cy = self.win.getXSize() // 2, self.win.getYSize() // 2
        if active:
            z = self.win.getPointer(0)
            x, y = z.getX(), z.getY()
            if self.win.movePointer(0, cx, cy) and self.mouse_an:
                self.look_around((x - cx) * 0.0024 * self.settings['mouse'], (y - cy) * 0.0020 * self.settings['mouse'])
        self.mouse_an = active

    def toggle_see_through(self):
        """G key: balls in the way become see-through or stay solid"""
        if self.mode not in ('running', 'pause', 'end'):
            return
        self.settings['see_through'] = not self.settings['see_through']
        self.info_time = 1.6
        self.t_info.setText('Balls in the way:  ' + ('transparent' if self.settings['see_through'] else 'solid'))

    def toggle_view(self):
        """switch between first person and chase camera"""
        if self.hunting and self.mode in ('running', 'pause'):  # hunt: V shows or hides the player's own barrel
            self.settings['own_barrel'] = not self.settings['own_barrel']
            self.menu.refresh_values()
            return
        if self.mode not in ('running', 'pause', 'options', 'end') or self.hunting:
            return
        self.settings['pov'] = not self.settings['pov']
        self.pitch = min(self.pitch, 0.55) if self.pov else max(self.pitch, -0.95)
        self.head_rel = None
        self.pointer = False
        self.menu.refresh_values()
        self.menu.hint()
        if self.mode != 'options':
            self.cam_state = None
        if self.mode == 'end' and self.pov:
            self.head_an, self.head_f, self.head_yaw, self.head_pitch, self.head_facing = (
                True,
                1.0,
                0.0,
                -0.35,
                self.body.facing,
            )
            self.head_R = None  # straight ahead from the head's orientation

    def look_around(self, dx, dy):
        if self.mode == 'photo':
            return self.photo.look_around(dx, dy)
        if self.hunting and self.mode == 'running':
            return self.hunt.look_around(dx, dy)
        if self.mode == 'end' and not self.pov:
            return self._orbit(dx, dy)
        if self.pov and self.head_an:
            self.head_yaw = min(2.0, max(-2.0, self.head_yaw - dx))
            self.head_pitch = min(1.2, max(-1.5, self.head_pitch - dy))
            return
        self.yaw -= dx
        self.pitch = (
            min(0.9 if self.lying <= 0.3 else 1.48, max(-1.48, self.pitch - dy))
            if self.pov
            else min(0.55, max(-0.95, self.pitch - dy))
        )

    EYES_PLACES = np.array(
        [(0, y, z) for z in (0.0, 0.06, 0.12, 0.18, 0.24) for y in np.linspace(-0.06, 0.24, 11)]
    )  # possible eye points in front of and above the centre of the head

    def _head_view(self, dt):
        """Stuck fast in first person: the picture tilts along with her. Up is the line from pelvis to head, forward is the chest: this way her own
        body is always straight below when looking down, even if the neck is twisted.
        head_yaw and head_pitch turn the view away from the head's orientation. Returns the view direction and the up direction of the picture.
        """
        k = self.body
        h, u = k.index['head'], k.index['spine03']
        z = (
            (k.to_world(h, k.heads[h] + [0, 0, 0.05]) if self.eye is None else self.eye)
            - 0.35 * k.to_world(u, k.heads[u])
            - 0.65 * k.to_world(0, k.heads[0])
        )
        z = z / max(1e-6, np.linalg.norm(z))
        y = k.M[k.index['spine02'], :, 1]
        y = y + k.M[h, :, 1] * 0.3
        y = y - z * (y @ z)
        y = y / max(1e-6, np.linalg.norm(y))
        R = np.stack([np.cross(y, z), y, z], 1)
        g = 1.0 if self.head_R is None else 1 - math.exp(-dt * 12)
        M = R if self.head_R is None else self.head_R * (1 - g) + R * g
        y = M[:, 1] / max(1e-6, np.linalg.norm(M[:, 1]))
        z = M[:, 2] - y * (y @ M[:, 2])
        z = z / max(1e-6, np.linalg.norm(z))
        R = self.head_R = np.stack([np.cross(y, z), y, z], 1)
        active = self.caught or self.struggle > 0 or self.lying > 0.3 and bool(self.stuck_to_room)
        self.head_free = 0.0 if active else self.head_free + dt
        active = self.mode in ('running', 'pause', 'end') and (
            active or self.head_an and self.lying > 0.3 and self.head_free < 1.0
        )
        if active and not self.head_an:  # The view stays where it was when switching; only the tilt follows smoothly
            c = math.cos(self.pitch)
            d = R.T @ np.array([-math.sin(self.yaw) * c, math.cos(self.yaw) * c, math.sin(self.pitch)])
            self.head_yaw, self.head_pitch = math.atan2(-d[0], d[1]), math.asin(max(-1.0, min(1.0, d[2])))
            self.head_facing = k.facing
        elif self.head_an and not active:
            d = R @ self._dir(self.head_yaw, self.head_pitch)[0]
            self.pitch = min(0.9, max(-1.48, math.asin(max(-1.0, min(1.0, d[2])))))
            self.yaw = math.atan2(-d[0], d[1]) if math.hypot(d[0], d[1]) > 0.25 else k.facing
        self.head_an = active
        self.head_f += (float(active) - self.head_f) * (1 - math.exp(-dt * 5))
        top = np.array([0.0, 0.0, 1.0])
        if active:
            if np.hypot(*self.v) > 0.1 and self.struggle <= 0:
                self.head_yaw -= (k.facing - self.head_facing + math.pi) % (
                    2 * math.pi
                ) - math.pi  # if she crawls towards the view, the head turns back
            self.head_facing = k.facing
            g = 1 - math.exp(-dt * 5)
            self.head_yaw += (min(2.0, max(-2.0, self.head_yaw)) - self.head_yaw) * g
            self.head_pitch += (min(1.2, max(-1.5, self.head_pitch)) - self.head_pitch) * g
            b, o = (R @ q for q in self._dir(self.head_yaw, self.head_pitch))
            k.eyes = b
            self.yaw = k.facing + min(1.3, max(-1.3, self.head_yaw))
        else:
            b, o = self._dir(self.yaw, self.pitch)
        o = (
            top * (1 - self.head_f) + o * self.head_f
            if active
            else o * (1 - self.head_f) + (R @ [0, 0, 1.0]) * self.head_f
        )
        o = o - b * (o @ b)
        l = float(np.linalg.norm(o))
        return b, o / l if l > 0.05 else R @ np.array([1.0, 0, 0])

    @staticmethod
    def _dir(w, n):
        """Rotate w to the left and n up -> view direction and top edge of the picture"""
        s, c, t, u = math.sin(w), math.cos(w), math.sin(n), math.cos(n)
        return np.array([-s * u, c * u, t]), np.array([s * t, -c * t, u])

    def _orbit(self, dx, dy, d=0.0):
        """Stuck fast: the camera can be turned freely around her. From the first mouse movement on the player controls the view"""
        if self.orbit is None:
            if abs(dx) + abs(dy) + abs(d) < 1e-4 or self.cam_state is None or self.end_time < 0.8:
                return
            u = self.cam_state[0] - np.array([self.x, self.y, 0.42])
            l = float(np.linalg.norm(u))
            self.orbit = [math.atan2(-u[0], u[1]), math.asin(u[2] / max(l, 1e-3)), min(5.5, max(1.8, l))]
        w, h, start = self.orbit
        self.orbit = [w - dx, min(1.45, max(-0.02, h + dy)), min(5.5, max(1.4, start + d))]

    def _grab(self, active, right=False):
        """Turn the character with the mouse in the editor or after losing; in first person a click into the picture brings back free looking"""
        if active and self.mouseWatcherNode.isOverRegion():
            return  # click on a button
        if self.mode == 'editor':
            return self.editor.click(right) if active else None
        if active and self.mode == 'end' and self.pov:
            self.pointer = False
            self.menu.hint()
            return
        self.pull = (
            (self.mouseWatcherNode.getMouseX(), self.mouseWatcherNode.getMouseY())
            if active and self.mode in ('outfit_page', 'end') and self.mouseWatcherNode.hasMouse()
            else None
        )

    def _enter(self):
        if self.mode == 'photo':
            return self.photo.save()
        if self.mode == 'running' and self.awakening:
            self.trap.skip()
        if self.mode in ('start', 'end', 'pause'):
            self.start_from_menu()

    def _score_key(self):
        """name under which the running mode keeps its best score"""
        for flag, key in (
            ('hunting', 'hunt'),
            ('tagging', 'tag'),
            ('resists', 'defence'),
            ('trap_course', 'trap_course'),
            ('rescuing', 'rescue'),
            ('escape', 'escape'),
            ('powerless', 'blackout'),
            ('stealthy', 'stealth'),
        ):
            if getattr(self, flag):
                return key
        return 'corridor'

    @property
    def best(self):
        return self.best_scores[self._score_key()]

    @best.setter
    def best(self, m):
        self.best_scores[self._score_key()] = m

    @property
    def best_time(self):
        return self.best_scores['awakening' if self.awakening else 'shrinking' if self.shrinking else 'mirror' if self.mirrored else 'chamber']

    @best_time.setter
    def best_time(self, t):
        self.best_scores['awakening' if self.awakening else 'shrinking' if self.shrinking else 'mirror' if self.mirrored else 'chamber'] = t

    @property
    def second(self):
        """the second character on the scene, if the mode has one"""
        return self.rival if self.tagging else self.rescue if self.rescuing else None

    def _mode(self, *active):
        """exactly these switches on, all others off"""
        for n in (
            'chamber',
            'sandbox',
            'trap_course',
            'mirrored',
            'rescuing',
            'resists',
            'hunting',
            'powerless',
            'escape',
            'shrinking',
            'stealthy',
            'tagging',
            'awakening',
            'custom',
        ):
            setattr(self, n, n in active)

    def start_chamber(self):
        self._mode('chamber')
        self.reset()

    def start_awakening(self):
        self._mode('chamber', 'awakening')
        self.reset()

    def start_mirror(self):
        self._mode('chamber', 'mirrored')
        self.reset()

    def start_corridor(self):
        self._mode()
        self.reset()

    def start_rescue(self):
        self._mode('rescuing')
        self.reset()

    def start_trap_course(self):
        self._mode('trap_course')
        self.reset()

    def start_defence(self):
        self._mode('chamber', 'resists')
        self.reset()

    def start_hunt(self):
        self._mode('chamber', 'hunting')
        self.hunt.done_count = 0
        self.reset()

    def start_blackout(self):
        self._mode('powerless')
        self.reset()

    def start_escape(self):
        self._mode('chamber', 'escape')
        self.escape_room.done_count = 0
        self.reset()

    def start_shrinking(self):
        self._mode('chamber', 'shrinking')
        self.reset()

    def start_stealth(self):
        self._mode('stealthy')
        self.reset()

    def start_tag(self):
        self._mode('chamber', 'tagging')
        if self.rival is not None:
            self.rival.wins = 0
        self.reset()

    def start_level(self):
        """play the chosen level of one's own"""
        self.trying = self.mode == 'editor'  # afterwards back into the editor
        self.editor.marker.hide()
        self._mode('custom')
        self.reset()

    def open_levels(self):
        self.level.refresh(self.level.path)
        self.editor.refresh()
        self.menu.show_page('levels')

    def open_modes(self):
        self.menu.show_page('modes')

    def level_done(self):
        """own level: through the last gate"""
        self.mode = 'end'
        self.end_shots = []
        self.duration = self.time
        self.is_new_best = self.level.is_new_best
        self.keys.update(dict.fromkeys(self.keys, 0))
        self.play_sound('gate', 0.9)

    def rival_caught(self):
        """Tag: the opponent is completely stuck - short break, then the next, harder round"""
        self.info_time = 3.0
        self.t_info.setText(f'You win round {self.rival.wins}!')
        self.play_sound('gate', 0.9)
        if self.rival.wins > self.best_scores['tag']:
            self.best_scores['tag'] = self.rival.wins
            self._best_scores_save()

    def start_sandbox(self):
        if self.mode == 'pause':
            self.pause()
        else:
            self._mode('chamber', 'sandbox', *['mirrored'] * self.settings['sandbox']['mirror'])
            self.reset()

    def open_page(self, what):
        """Sandbox and rules page: from the main menu or in the middle of the pause"""
        if self.mode != 'pause':
            self.mode = 'options'
        self.menu.refresh_values()
        self.menu.show_page(what)

    def open_photo_mode(self):
        self.photo.begin()

    def go_back(self):
        self.menu.show_page('pause') if self.mode == 'pause' else self.open_main_menu()

    def apply_sandbox(self):
        """sliders take effect at once, even in the middle of the game"""
        w = self.settings['sandbox'] if self.sandbox else SANDBOX_DEFAULTS
        b = self.balls
        b.g = GRAVITY * w['gravity']
        b.factor = w['growth']
        b.size_factor = w['size']
        self.ragdoll.set_gravity(b.g)
        return w

    def start_from_menu(self):
        if self.mode == 'start':
            self.reset()
        elif self.mode == 'end' and self.end_time > 1.5:
            self.reset()
        elif self.mode == 'pause':
            self.pause()

    def open_main_menu(self):
        self.save()
        if self.mode not in ('start', 'outfit_page', 'options'):
            if self.custom and self.trying:  # back from trying out
                self.trying = False
                return self.editor.open()
            self._mode()
            self.reset()
        self.mode = 'start'
        self.defence.set_visible(False)
        self.hunt.draw(False)
        self.cam_state = None
        self.balls.all_items = []
        self._show_board()
        self.menu.show_page('main')

    def open_outfit_editor(self):
        self.mode = 'outfit_page'
        self.cam_state = None
        self.editor_view = [0.35, 2.95, 0.84]
        self.menu.show_page('outfit_page')

    def open_ball_editor(self):
        self.mode = 'outfit_page'
        self.cam_state = None
        self.editor_view = [0.35, 2.6, 0.80]
        self.menu.show_page('ball')
        o = np.array([self.x, self.y, 0.0])
        self.balls.all_items = []
        for p, r, e in (
            ((0, 0, 0.86), 0.40, [((0.8, 0, -0.6), 0.5)]),
            ((0.50, 0, 0.30), 0.30, [((0, 0, -1), 0.0), ((-0.6, 0, 0.8), 0.19)]),
            ((-0.42, 0.10, 0.20), 0.20, [((0, 0, -1), 0.0)]),
        ):  # three balls for viewing: large, pressed against floor and neighbour, small
            b = Ball(o + p, r=r)
            b.seed = 3.0 + r
            b.planes = [(np.array(n, float) / np.linalg.norm(n), 0.0) for n, _ in e]
            b.planes = [(n, float(n @ b.pos) + (r * 0.86 if n[2] > -0.9 else b.pos[2])) for n, _ in b.planes]
            self.balls.all_items.append(b)

    def apply_ball_material(self):
        """Hand the chosen ball material to the shader"""
        m = self.settings['ball']
        self.transparent = m['transparency'] > 0.01
        self.render.setShaderInputs(
            blob_a=LVector4f(*m['color'], m['metal']),
            blob_b=LVector4f(*m['light'], m['glow']),
            blob_c=LVector4f(m['gloss'], m['roughness'], m['transparency'], m['iridescence']),
            blob_d=LVector4f(m['pattern'], 2.5 + 9.5 * m['detail'], 0, 0),
        )

    def open_settings(self):
        self.mode = 'options'
        self.menu.refresh_values()
        self.menu.show_page('options')

    def open_sound(self):
        self.mode = 'options'
        self.menu.refresh_values()
        self.menu.show_page('sound')

    def save(self):
        """write next to it first, then swap: the file survives even a crash"""
        now = json.dumps(self.settings)
        if now == self.saved_state or '--selftest' in sys.argv:
            return
        try:
            with open(settings_path() + '.new', 'w', encoding='utf-8') as d:
                d.write(now)
            os.replace(settings_path() + '.new', settings_path())
            self.saved_state = now
        except OSError as f:
            print('Settings not saved:', f)

    def _autosave(self, task):
        """every change is on disk after half a second at the latest, no matter how the game is closed"""
        self.save()
        return task.again

    def toggle_language(self):
        n = [c for c, _ in LANGUAGES]
        self.settings['language'] = n[(n.index(self.settings['language']) + 1) % len(n)]
        set_language(self.settings['language'])
        self.menu.refresh_values()

    def on_exit(self):
        self.save()
        self.store.stop()

    def quit_game(self):
        self.on_exit()
        sys.exit()

    def pause(self):
        if self.mode == 'photo':
            self.photo.finish()
        elif self.mode == 'running':
            self.mode = 'pause'
            self.menu.show_page('pause')
        elif self.mode == 'pause':
            self.mode = 'running'
            self.menu.show_page(None)
        elif self.mode == 'end' and self.pov and not self.board.isHidden():
            self.pointer = not self.pointer
            self.menu.hint()  # fetch the mouse pointer for the buttons
        elif self.menu.is_open == 'sound':
            self.open_settings()
        elif self.mode == 'editor':
            self.editor.close()
        elif self.menu.is_open == 'levels':
            self.open_modes()
        elif self.menu.is_open == 'modes':
            self.open_main_menu()
        elif self.mode in ('outfit_page', 'options'):
            self.open_main_menu()

    def apply_volume(self):
        for m in self.sfxManagerList:
            m.setVolume(self.settings['volume'])

    def toggle_fps(self):
        self.fps_on = not self.fps_on
        self.t_fps.setText('')

    def toggle_reflections(self):
        self.settings['mirror'] = not self.settings['mirror']
        self.apply_reflections()
        self.menu.refresh_values()

    def toggle_detail(self):
        """how finely the picture is calculated: the most effective switch on a slow graphics card"""
        w = self.settings
        w['detail'] = DETAILS[(DETAILS.index(w['detail']) + 1) % len(DETAILS)]
        self.apply_detail()
        self.menu.refresh_values()

    def apply_detail(self):
        self.fm.sizes[0] = (self.settings['detail'], 1, 1)
        self.fm.resizeBuffers()
        self._window()

    def apply_reflections(self):
        self.mirror = self.settings['mirror']
        self.sp_buf.setActive(self.mirror)
        self.render.setShaderInput('with_reflection', float(self.mirror))

    def toggle_fullscreen(self):
        p = WindowProperties()
        active = not self.win.isFullscreen()
        p.setFullscreen(active)
        p.setSize(self.pipe.getDisplayWidth(), self.pipe.getDisplayHeight()) if active else p.setSize(1600, 900)
        self.win.requestProperties(p)

    def muted(self):
        self.sound_on = not self.sound_on
        if self.tn.get('hum'):
            self.tn['hum'][0].setVolume(0.25 * self.sound_on)

    # ---- Flow
    def reset(self):
        self.done_attract()
        self.x = self.y = self.z = self.vz = 0.0
        self.stand_wait = 0.0
        self.giants = []
        self.cam_before, self.cam_offset = None, np.zeros(3)
        self.cam_height = 1.28
        self.v = np.zeros(2)
        self.yaw, self.pitch = 0.0, -0.10
        self.distance = 0.0
        self.breath_sound, self.breath_volume = getattr(self, 'breath_sound', None), 0.0
        self.body.facing = 0.0
        self.body.push[:] = 0
        self.body.last = self.body.hold = self.body.fix['stand']
        self.pointer = False
        (
            self.head_an,
            self.head_f,
            self.head_free,
            self.head_yaw,
            self.head_pitch,
            self.head_facing,
            self.head_forward,
            self.eye,
            self.head_R,
        ) = (False, 0.0, 0.0, 0.0, 0.0, 0.0, np.array([0, 0.11, 0]), None, None)
        self.lighter = 1.0
        self.alarm = 0.0
        self.burden = self.fall_burden = self.leg_load = self.slide_time = self.slide_amount = self.end_time = (
            self.time
        ) = self.tilt = 0.0
        self.mouth_covered = False
        self.breath_need, self.next_breath, self.voice_after, self.voice_rng, self.breath_muted = (
            0.0,
            0.5,
            0.0,
            random.Random(),
            True,
        )  # a voice with randomness of its own
        self.lying = self.stumble = 0.0
        self.rise = self.on_ground = False
        self.taps = []
        self.jam = self.attracts = self.jam_load = self.tapped_at = 0.0
        self.struggle = self.strength = self.jerk = self.jerk_target = 0.0
        self.times_freed = self.loosened = 0
        self.last = ''
        self.struggle_frame.hide()
        self.next_shot, self.info_time, self.hits, self.cam_t = 2.5, 0.0, 0.0, 3.0
        self.half_width, self.half_length = (
            (self.settings['sandbox']['width'] / 2, self.settings['sandbox']['length'] / 2)
            if self.sandbox
            else (
                (self.settings['width'] / 2, self.settings['length'] / 2) if self.chamber else (HALF_WIDTH, HALF_LENGTH)
            )
        )
        self.is_default_size = not self.chamber or self.half_width == HALF_WIDTH and self.half_length == HALF_LENGTH
        self.use_map()
        if self.chamber:
            self._build_chamber(self.half_width, self.half_length)
            self.guns()
            [k.update(charging=0.0, follow=0, latest=-1.0, asleep=False, greeted=False) for k in self.holes]
        if self.spatial:
            self.reverb.room(2 * self.half_width, 2 * self.half_length if self.chamber else 100.0, not self.chamber)
        self.pause_from = ROOM_FULL * min(
            1.4, max(0.7, self.half_width * self.half_length / (HALF_WIDTH * HALF_LENGTH))
        )  # with this many balls the cannons pause
        self.balls = (ChamberBalls if self.chamber else CorridorBalls)(self.body)
        self.balls.w = self.half_width
        self.balls.h = self.balls_ceiling
        self.balls.ly = self.half_length if self.chamber else None
        self.pillars.build()
        self.stuck_to_room = set()
        self.stuck = set()
        self.stamina = 1.0
        self.locked_facing = None
        self.cam_lift = 0.0
        self.torn = 0
        self.struggle_time = 10.0 if self.chamber else STRUGGLE_TIME
        self.struggle_frame.setZ(-0.86 if self.chamber else -0.62)
        self.ragdoll = Ragdoll(self.body, self.half_width, self.half_length if self.chamber else None)
        self.ragdoll.columns(self.pillars.columns)
        self.previous = None
        self.fall_t = 0.0
        self.hold = 1.0
        self.stood_t = 0.0
        self.landed_t = 9.0
        self.tipping = 0.0
        self.lean = np.zeros(2)
        self.wall_margin = np.full((2, 2), 0.3)
        self.landing_v = 0.0
        self.body.stand_z = None
        self.body.blend = 1.0
        self.body.shown_pose = self.body.last
        self.t_bonds.setText('')
        self.t_struggle.setText('BREAK FREE!   A - D - A - D')
        for s in self.segments:
            s['np'].hide() if self.chamber else s['np'].show()
        self.room.show() if self.chamber else self.room.hide()
        for s in self.cannons:
            s['charging'] = 0.0
            s['follow'] = 0
            s['seed'] = 0.0
        self.next_obstacle = 12.0
        self.gate_y = float(GATE_EVERY)
        self.view_shift, self.view_locked = None, False
        self.orbit = self.pull = None
        self.cam_state = None
        self.mode = 'running'
        self.charged = []
        for i, s in enumerate(self.segments):
            s['i'] = i - SEGMENT_COUNT // 2
            s['charging'] = [0, 0]
            s['seed'] = [0.0, 0.0]
            s['follow'] = [0, 0]
        if self.rescuing:
            if self.rescue is None:
                self.rescue = Rescue(self)
            self.rescue.reset()
        if self.tagging:
            if self.rival is None:
                self.rival = Rival(self)
            self.rival.reset()
        self.slime_drag = self.falling_in = self.depth = self.dark_level = 0.0
        self.glue.reset()
        self.traps.reset()
        self.drones.reset()
        self.defence.reset()
        self.hunt.reset()
        self.barrels.reset()
        self.hook.reset()
        self.darkness.reset()
        self.types.reset()
        self.trap.reset()
        self.report.reset()
        self.stealth.reset()
        self.escape_room.reset()
        self.closing_walls.reset()
        self.room.setScale(1, 1, 1)
        self.balls.growth *= 1.8 if self.hunting else 1.0
        self.slime.reset()
        self.level.reset()
        self.apply_sandbox()
        self._show_board()
        self.menu.show_page(None)
        self.wrong_way = 0.0

    def _struggle(self, dt):
        """Stuck fast: tear left/right in turn. Every jerk achieves a different amount and single balls already come off on the way."""
        self.struggle -= dt
        self.strength = max(0.0, self.strength - 0.10 * dt)
        taps, self.taps = self.taps, []
        for n in taps:
            if n != self.last:
                self.last = n
                g = self.rng.uniform(0.03, 0.072) + (0.10 if self.rng.random() < 0.05 else 0)
                self.strength += g * 0.88**self.times_freed * (1.15 - 0.15 * self.burden) * (HUNT_LAST_CHANCE if self.hunting else 1)
                if self.balls.hardening:
                    L = self.balls.on_body()
                    self.strength -= g * 0.6 * 0.25 * sum(b.hard for b in L) / max(1, len(L))
                self.jerk_target = -1.0 if n == 'left' else 1.0
                self.play_sound('step', 0.5)
                self.voice(self._struggle_sound(), 0.5 + 0.25 * self.strength, self.voice_rng.uniform(1.0, 1.7))
                for b in self.balls.on_body():
                    b.wobble = max(b.wobble, 0.35)
        self.jerk_target *= math.exp(-dt * 5)
        self.jerk += (self.jerk_target - self.jerk) * (1 - math.exp(-dt * 16))
        stuck = sorted(self.balls.on_body(), key=lambda b: (round(self.balls.tough(b), 1), -b.r))  # soft ones first
        if self.strength >= 1:
            away = stuck[: len(stuck) * 3 // 5] if self.hunting else stuck
            for b in away:
                self.balls.drop(b)
            self.report.broke_free(len(away), max(0.0, self.struggle))
            self.balls.release_giants()
            for b in self.balls.on_body():
                b.r *= 0.75  # the rest loses air
            if not self.hunting:
                self._clear_around()
            self.burden = self.balls.burden()
            self.struggle = self.strength = self.jerk_target = 0.0
            self.times_freed += 1
            self.balls.shield = 1.8
            self.next_shot = 2.2
            self.info_time = 2.0
            self.t_info.setText('You broke free!')
            self.play_sound('gate', 0.45)
            self.play_sound('release', 0.9)
            self.hits = 1.0
            self.voice_after = 0
            self.voice('long', 0.7)
        elif self.strength >= (self.loosened + 1) / 6 and self.loosened < 5:
            self.loosened += 1
            if len(stuck) > 3:
                self.play_sound('release', 0.8)
                self.lighter *= 1 - self.balls.weight(stuck[0]) / max(1e-6, sum(self.balls.weight(b) for b in stuck))
                self.balls.drop(stuck[0])
        return self.struggle > 0 or self.balls.shield > 0

    def _clear_around(self, distance=2.2):
        """After the last struggle nothing is left on her or around her, however hard it was, and she has her breath back"""
        me = np.array([self.x, self.y, 1.0])
        for b in self.balls.all_items:
            if b.kind == ON_WALL and not b.dying and norm(b.pos - me) < distance + b.r:
                b.dying = 0.01
                b.wobble = 1.0
        self.balls.bonds = [f for f in self.balls.bonds if f.alive()]
        self.stamina = 1.0

    def _pull_bonds(self, dt):
        """Chamber: A and D in turn pull at the bonds. Every jerk costs stamina, when tired it hardly achieves anything; when the bar is full, the weakest ball tears off."""
        taps, self.taps = self.taps, []
        self.stamina = min(1.0, self.stamina + dt * (0.115 - 0.05 * self.burden))
        self.tapped_at = 0.0 if taps else self.tapped_at + dt
        self.strength = max(
            0.0, self.strength - 0.06 * dt * (self.tapped_at > 0.5)
        )  # as long as she tugs there is always progress
        if not self.balls.bonds and not (self.hunting and self.balls.on_body()):
            self.strength = 0.0
            return
        weakest = self.balls.weakest(room_first=self.hunting) if taps else None
        firm = self.balls.tough(weakest) if weakest is not None else 1.0  # hardened and merged balls hold on longer
        for n in taps:
            if n != self.last:
                self.last = n
                self.strength += (
                    self.rng.uniform(0.055, 0.105)
                    * (0.25 + 0.75 * self.stamina)
                    * max(0.45, 0.96**self.torn)
                    * (1.8 - 0.8 * self.burden)
                    * (1 if self.balls.bonds else 0.5)
                    / firm
                )
                self.stamina = max(0.0, self.stamina - 0.030)
                self.jerk_target = (-1.0 if n == 'left' else 1.0) * (1 - 0.4 * self.burden)
                self.voice(self._struggle_sound(), 0.42 + 0.25 * self.strength, self.voice_rng.uniform(1.1, 1.9))
                for f in self.balls.bonds:
                    f.ball.wobble = max(f.ball.wobble, 0.35)
        self.jerk_target *= math.exp(-dt * 5)
        self.jerk += (self.jerk_target - self.jerk) * (1 - math.exp(-dt * 9))
        if self.strength >= 1:
            before = len(self.balls.on_body())
            free = self.balls.tear_off(room_first=self.hunting)
            self.strength = 0.0
            if (
                self.sandbox and not self.settings['sandbox']['pinning']
            ):  # there is no last chance here, instead a dense cluster comes off all at once
                da = self.balls.stuck()
                if self.burden > 0.8:
                    for b in self.balls.on_body():
                        self.balls.drop(b)
                    self.balls.release_giants()
                    self._clear_around()
                    free = da - self.balls.stuck()
                    self.balls.shield = 1.8
                    self.play_sound('gate', 0.45)
            self.torn += 1
            self.report.shed(max(1, before - len(self.balls.on_body())))
            self.balls.shield = max(self.balls.shield, 0.7)
            self.play_sound('release', 0.9)
            self.info_time = 1.6
            self.t_info.setText(
                ' and '.join(LIMB_NAMES[g] for g in sorted(free)) + ' free!' if free else 'Tore off one ball'
            )

    def fall_into_pit(self, x, y, hatch):
        """the trapdoor has opened beneath her"""
        self.falling_in, self.hatch = 0.001, (x, y, hatch)
        self.slide_time = self.stumble = 0.0
        self.v *= 0.3
        self.play_sound('step', 0.6)
        self.voice('long', 0.7)

    def _update_pit_fall(self, dt):
        self.falling_in += dt
        x, y, hatch = self.hatch
        self.z = min(0.30, self.z + 1.6 * dt)
        self.vz = 0.0
        self.depth = max(-PIT_DEPTH + 0.1, -0.5 * self.balls.g * self.falling_in**2)
        self.x += float(np.clip(x - self.x, -1, 1)) * min(1, 7 * dt)
        self.y += float(np.clip(y - self.y, -1, 1)) * min(1, 7 * dt)
        self.v *= math.exp(-dt * 6)
        if self.falling_in < 0.80:
            return
        # back up in the dark: she stands before the trapdoor, three balls from the bottom stick to her
        k = self.body
        self.falling_in = self.depth = self.z = self.lying = self.fall_t = self.tipping = self.slide_amount = 0.0
        self.on_ground = self.rise = False
        self.v[:] = 0
        self.previous = None
        self.dark_level = 1.0
        self.cam_state = None
        self.yaw = 0.0
        k.facing = 0.0
        self.ragdoll = Ragdoll(k, HALF_WIDTH, None)
        self.hold = 1.0
        k.blend = 1.0
        k.stand_z = None
        self.x, self.y = x, y - 2.6
        hatch['time'] = max(hatch['time'], 4.5)
        me = np.array([self.x, self.y, 0.0])
        for _ in range(3):
            w = self.rng.uniform(0, 6.28)
            b = Ball(me + [math.cos(w) * 0.4, math.sin(w) * 0.4, self.rng.uniform(0.3, 1.2)], target=0.24, r=0.09)
            self.balls.all_items.append(b)
            self.balls.stick(b, me)
        self.balls.shield = 1.5
        self.next_shot = max(self.next_shot, 1.5)
        self.info_time = 2.0
        self.t_info.setText('You fell!  Three balls stick to you')
        self.play_sound('can_stick', 1.0)

    @property
    def time_mode(self):
        return self.chamber and not (self.resists or self.hunting or self.escape or self.tagging)

    def _score(self):
        return (
            self.rival.wins
            if self.tagging
            else self.escape_room.done_count
            if self.escape
            else (
                self.hunt.done_count
                if self.hunting
                else self.defence.points if self.resists else self.rescue.count if self.rescuing else self.distance
            )
        )

    @property
    def caught(self):
        return self.mode == 'end' and not (self.hunting and self.hunt.escaped or self.custom and self.level.done)

    def room_done(self):
        """Escape room: through the door into the next, harder room"""
        n = self.escape_room.done_count
        self.play_sound('gate', 0.8)
        if n > self.best_scores['escape']:
            self.best_scores['escape'] = n
            self._best_scores_save()
        g = self.yaw
        self.reset()
        self.yaw = g
        self.dark_level = 1.0
        self.info_time = 2.4
        self.t_info.setText(f'Escaped!  Room {n + 1}')

    def room_tighter(self, b, l, level):
        """shrinking chamber: the room is rebuilt in stages and glides in between"""
        if abs(self.room_size[0] - b) >= level or abs(self.room_size[1] - l) >= level:
            old = {k['index']: k for k in self.cannons}
            self._build_chamber(b, l)
            self.room.show()
            for k in self.cannons:
                k.update(
                    {
                        n: x
                        for n, x in old.get(k['index'], {}).items()
                        if n not in ('np', 'place', 'away', 'sideways', 'index')
                    }
                )
        x, y = b / self.room_size[0], l / self.room_size[1]
        self.room.setScale(x, y, 1)
        self.pause_from = ROOM_FULL * min(1.4, max(0.35, b * l / (HALF_WIDTH * HALF_LENGTH)))
        for k in self.cannons:
            k['place'][:2] = [
                (-(b - 0.02), k['sideways'] * y),
                (b - 0.02, k['sideways'] * y),
                (k['sideways'] * x, -(l - 0.02)),
                (k['sideways'] * x, l - 0.02),
            ][k['away']]

    def she_escapes(self):
        """Hunt: time is up, she stayed free"""
        self.mode = 'end'
        self.hunt.escaped = True
        self.end_shots = []
        self.duration = self.time
        self.is_new_best = False
        self.keys.update(dict.fromkeys(self.keys, 0))
        self.play_sound('gate', 0.8)  # keep the same table: the key events write into it

    def _lost(self):
        if self.hunting:
            self.hunt.done_count += 1
        self.mode = 'end'
        self.struggle = 0
        self.play_sound('end')
        self.voice_after = 0
        self.voice('groan', 0.6, 2.0)
        self.end_shots = [0.1 + 0.16 * i for i in range(5 if self.hunting or self.tagging else 17)]
        self.duration = self.time
        self.is_new_best = (
            not self.sandbox
            and not self.custom
            and self.is_default_size
            and (self.time > self.best_time if self.time_mode else self._score() > self.best)
        )
        if self.is_new_best:
            if self.time_mode:
                self.best_time = self.time
            else:
                self.best = self._score()
            self._best_scores_save()

    def _best_scores_save(self):
        try:
            json.dump(
                {'best': self.best_scores['corridor'], **{q: self.best_scores[q] for q in BEST_KEYS[1:]}},
                open(scores_path(), 'w'),
            )
        except OSError:
            pass

    def _place_obstacles(self):
        """Further ahead small balls already stick to the floor and walls - they grow too as soon as you are near."""
        while self.next_obstacle < self.y + 45:
            y = self.next_obstacle
            r = self.rng
            for _ in range(r.randint(1, 3)):
                k = r.uniform(0.05, 0.12)
                if r.random() < 0.7:
                    p = (r.uniform(-HALF_WIDTH + 0.4, HALF_WIDTH - 0.4), y + r.uniform(-1.5, 1.5), k * 0.62)
                    a = (p[0], p[1], 0)
                else:
                    q = r.choice((-1, 1))
                    p = (q * (HALF_WIDTH - k * 0.62), y + r.uniform(-1.5, 1.5), r.uniform(0.5, 2.2))
                    a = (q * HALF_WIDTH, p[1], p[2])
                b = Ball(p, target=r.uniform(0.28, 0.46), r=k)
                b.anchor = np.array(a, float)
                self.balls.all_items.append(b)
            self.next_obstacle += r.uniform(4, 7) * max(0.45, 1 - y / 500)

    def _update_cannons(self, dt):
        """Holes light up briefly and then shoot where you are about to be - from the front as well as from behind."""
        if self.struggle <= 0 and not self.stealthy:  # stealth: the cannons only fire at whoever is seen
            self.next_shot -= (
                dt
                * (1 if not self.custom else 0 if self.traps.pause > 0 or self.falling_in else self.level.data['cannons'])
                * (1 if not self.trap_course else 0 if self.traps.pause > 0 or self.falling_in else 0.6)
                * (1 if not self.rescuing else 3.0 if self.rescue.rest <= 0 and not self.rescue.free else 0.7)
            )  # in the trap course the traps are the main thing
        if self.next_shot <= 0 and self.mode == 'running':
            self.next_shot = (
                max(0.28, 1.5 - self.distance / 300 - self.time / 260)
                / (1 + 0.5 * (np.hypot(*self.v) > 4))
                * self.rng.uniform(0.7, 1.3)
            )
            k = [
                s
                for s in self.segments
                if 2 < abs(s['i'] * SEGMENT_LENGTH + 1.5 - self.y) < 12 and max(s['charging']) <= 0
            ]
            front = [s for s in k if (s['i'] * SEGMENT_LENGTH + 1.5 - self.y) * (self.v[1] or 1) > 0]
            if k:
                s = self.rng.choice(front if front and self.rng.random() < 0.75 else k)
                q = self.rng.randrange(2)
                s['charging'][q] = 0.5
                s['seed'][q] = self.rng.random()
        for s in self.segments:
            for q in (0, 1):
                if s['charging'][q] > 0:
                    s['charging'][q] -= dt
                    if s['charging'][q] <= 0:
                        n = s['follow'][q] or self.rng.choice(
                            (1, 1, 2) if self.distance < 80 else (1, 2, 2, 3) if self.distance < 250 else (2, 3, 3, 4)
                        )
                        self._shoot(s, q, seed=s['seed'][q])
                        if self.settings['cannons']:
                            s['follow'][q] = n - 1
                            s['charging'][q] = 0.20 * (n > 1)
                            s['seed'][q] = self.rng.random()  # the barrel swings into place before every further shot
                        else:
                            [self._shoot(s, q) for _ in range(n - 1)]
                h = s['charging'][q]
                s['rings'][q].setShaderInput(
                    'glow',
                    (
                        (0.3 if self.trap_course and self.traps.pause > 0.4 else 4.0)
                        if h <= 0
                        else 5.0 + 22 * abs(math.sin(h * 22))
                    ),
                )

    def _update_chamber_cannons(self, dt):
        """Every hole gets its turn, only one at a time; it lights up first and then shoots at you, more and more often as time goes on"""
        if self.hunting or self.tagging:
            self.balls.stay = False
            [s['np'].setShaderInput('glow', 0.25) for s in self.cannons]
            return  # here only people shoot
        if self.resists:
            self.defence.update(dt, self.mode == 'running')
            self.balls.stay = not self.settings['dissolve']
        elif self.struggle <= 0:
            self.next_shot -= (
                dt
                * (self.settings['sandbox']['rate'] if self.sandbox else 1.5 if self.mirrored else 1)
                * min(2.0, max(1.0, math.sqrt(self.half_width * self.half_length / 80)))
            )  # very large rooms: more holes and therefore more shots
        if self.next_shot <= 0 and self.mode == 'running' and not self.resists:
            self.next_shot = max(2.0, 4.6 - self.time / 60) * self.rng.uniform(0.75, 1.25)
            self.balls.stay = not self.settings['dissolve']
            k = [
                s
                for s in self.cannons
                if len(self.balls.all_items) < self.pause_from + (12 if self.burden > 0.55 else 0)
                and s['charging'] <= 0
                and math.hypot(s['place'][0] - self.x, s['place'][1] - self.y) > 1.2
            ]
            if k:
                k.sort(key=lambda s: s['latest'])
                s = self.rng.choice(k[: (len(k) + 1) // 2])
                s['latest'] = self.time
                s['charging'] = 0.65
                s['seed'] = self.rng.random()
        for s in self.cannons:
            if s['charging'] > 0:
                s['charging'] -= dt
                if s['charging'] <= 0:
                    n = s['follow'] or (
                        1 + (self.defence.wave > 4) + (self.defence.wave > 8)
                        if self.resists
                        else 2 if self.time > 60 and self.rng.random() < 0.35 else 1
                    )
                    self._shoot(s, None, seed=s['seed'])
                    if self.settings['cannons']:
                        s['follow'] = n - 1
                        s['charging'] = 0.22 * (n > 1)
                        s['seed'] = self.rng.random()
                    else:
                        [self._shoot(s, None) for _ in range(n - 1)]
            s['np'].setShaderInput(
                'glow',
                (
                    0.25
                    if self.resists and s['off'] > 0
                    else 1.7 if s['charging'] <= 0 else 5.0 + 22 * abs(math.sin(s['charging'] * 22))
                ),
            )

    def trajectory(self, s, q, r, target=None):
        """Trajectory of a shot: position and initial velocity. The same seed in r gives the same shot"""
        p = self.barrels.muzzle(s, q)
        if p is None:
            p = (
                s['place'].copy()
                if q is None
                else np.array([(-1, 1)[q] * (HALF_WIDTH - 0.02), s['i'] * SEGMENT_LENGTH + 1.5, 1.45])
            )
        w = self.settings['sandbox'] if self.sandbox else SANDBOX_DEFAULTS
        T = (
            max(0.3, math.hypot(p[0] - self.x, p[1] - self.y) / 12.5 * r.uniform(0.92, 1.1))
            / w['speed']
            * (1.75 if self.resists else 1.0)
        )  # Defence: slower, so they can be shot down
        if target is None and self.mirrored and r.random() < 0.7:  # mirror chamber: mostly bank shots
            i, q = r.randrange(2), r.choice((-1, 1))
            target = np.array(
                [
                    r.uniform(-self.half_width + 0.5, self.half_width - 0.5),
                    r.uniform(-self.half_length + 0.5, self.half_length - 0.5),
                    r.uniform(0.4, 2.2),
                ]
            )
            target[i] = q * ((self.half_width, self.half_length)[i] + 0.3)
            if abs(target[i] - p[i]) < 2:
                target[i] = -target[i]
            T = max(0.3, float(np.linalg.norm(target - p)) / 11.0) / w['speed']
            T = min(T, math.sqrt(7.0 / max(self.balls.g, 0.1)))
        elif target is None and self.rescuing and self.rescue.free and r.random() < 0.3:
            target = self.rescue.pos + [
                r.uniform(-0.2, 0.2),
                self.rescue.v[1] * T + r.uniform(-0.2, 0.2),
                r.choice((0.3, 0.6, 0.9, 1.2)),
            ]
        elif target is None:
            T = min(
                T, math.sqrt(7.0 / max(self.balls.g, 0.1))
            )  # long shots fly faster, otherwise their arc would hit the ceiling
            v = self.v * T * r.uniform(0.75, 1.08)
            target = np.array(
                [
                    np.clip(self.x + v[0] + r.uniform(-0.4, 0.4), -self.half_width + 0.3, self.half_width - 0.3),
                    self.y + v[1] + r.uniform(-0.5, 0.5),
                    r.choice((0.25, 0.5, 0.75, 1.05, 1.3, 1.5) if self.lying < 0.5 else (0.2, 0.35, 0.5, 0.65)),
                ]
            )
        v = (target - p) / T
        v[2] += self.balls.g / 2 * T
        return p, v

    def _shoot(self, s, q, target=None, push=1.0, seed=None, special=True):
        w, r = self.settings['sandbox'] if self.sandbox else SANDBOX_DEFAULTS, self.rng
        if abs((s['place'][1] if q is None else s['i'] * SEGMENT_LENGTH + 1.5) - self.y) > 45:
            return
        p, v = self.trajectory(s, q, random.Random(seed) if seed is not None else r, target)
        self.barrels.fire(s, q, v)
        b = Ball(p, v, r.uniform(0.25, 0.29) * w['size'], r=START_RADIUS * w['size'])
        b.push = push
        b.ice = self.settings['ice'] and r.random() < 0.4
        self.balls.all_items.append(b)
        if self.mirrored and self.mode == 'running':
            b.leap = r.randint(2, 3) + (self.time > 45) + (self.time > 100)
        b.shot = self.mode == 'running'
        if special and target is None:
            self.types.dress(b)
        self.play_sound('shot', 0.9, place=p)

    def _frame(self, task):
        dt = min(self.clock.getDt(), 0.05)
        self._update_mouse()
        self.pad.update(dt)
        self.step(dt)
        return task.cont

    def step(self, dt):
        if self.mode == 'photo':
            self.photo.update(dt)
        elif self.mode == 'editor':
            self.time += dt
            self.editor.update(dt)
        elif self.mode != 'pause':
            self.time += dt
            self._simulate(dt)
        self._draw(dt)

    def _room_planes(self):
        """floor and walls as planes (direction, distance) for the balls on her body"""
        return [
            (np.array(n, float), -w)
            for n, w in (((0, 0, 1), 0.0), ((1, 0, 0), self.half_width), ((-1, 0, 0), self.half_width))
            + ((((0, 1, 0), self.half_length), ((0, -1, 0), self.half_length)) if self.chamber else ())
        ] + (self.second.limit() if self.second else [])

    def _what_touches(self, fb):
        """balls on the body (bones, places, sizes) and all bonds"""
        balls = (
            (np.array([b.bones for b in fb]), np.array([b.pos for b in fb]), np.array([b.r for b in fb])) if fb else ((), (), ())
        )
        return balls, self.balls.bonds

    def _simulate(self, dt):
        if self.hunting:
            self.hunt.update(dt, self.mode == 'running')
        self.hook.update(dt, self.mode == 'running')
        if self.powerless:
            self.darkness.update(dt)
        if self.stealthy or self.custom and self.stealth.all_items:
            self.stealth.update(dt, self.mode == 'running', self.stealthy)
        running, k, t = self.mode == 'running', self.body, (self.hunt.held_keys if self.hunting else self.keys).get
        sandbox = self.apply_sandbox()
        self.balls.endless = self.settings['endless']
        self.balls.direct = self.settings['direct']
        self.balls.can_stick = self.settings['stick_to_walls']
        self.balls.magnet = self.settings['magnet']
        self.giants = self.balls.giants() if self.settings['endless'] else []
        stuck = self.balls.on_body()
        # How strongly is each body part stuck?
        part_load = dict(Lleg=0.0, Rleg=0.0, Larm=0.0, Rarm=0.0)
        for b in stuck:
            n = k.names[b.bones]
            if '.' in n:
                part_load[
                    n[-1] + ('leg' if n[:-2] in ('thigh', 'shin', 'foot', 'toe') else 'arm')
                ] += 0.55 * self.balls.weight(b)
        self.leg_load = min(1.0, (part_load['Lleg'] + part_load['Rleg']) / 2 + 0.35 * self.burden)
        legs = (part_load['Lleg'] + part_load['Rleg']) / 2
        self.hangs = self.chamber or bool(self.balls.bonds)
        if not self.hangs:
            self.stuck_to_room, self.stuck = set(), set()
        else:  # what is stuck no longer follows the movement
            self.stuck_to_room, self.stuck = self.balls.stuck_to_room(), self.balls.stuck()
            for g, n in ((ARM_L, 'Larm'), (ARM_R, 'Rarm'), (LEG_L, 'Lleg'), (LEG_R, 'Rleg')):
                if g in self.stuck:
                    part_load[n] = max(min(1.0, part_load[n]), self.balls.hold(g))
            if any({f.ga, f.gb} == {LEG_L, LEG_R} for f in self.balls.bonds):
                self.leg_load = max(self.leg_load, 0.9)
        # free movement relative to the camera
        wish = np.zeros(2)
        self.lean = np.zeros(2)
        if running:
            on = np.array([t('right', 0) - t('left', 0), t('forward', 0) - t('back', 0)], float)
            if self.rescuing and self.rescue.near:
                on[0] = 0.0  # A and D are tearing her free right now instead of moving sideways
            if on.any() and self.struggle <= 0 and not self.falling_in:
                on /= np.linalg.norm(on)
                c, s = math.cos(self.yaw), math.sin(self.yaw)
                speed = (
                    (SPRINT if t('sprint', 0) else WALK if t('walk', 0) else RUN_FAST)
                    * (1 - 0.55 * self.burden)
                    * (1 - 0.55 * self.leg_load)
                )
                if self.stumble > 0:
                    speed *= 0.55
                speed *= (1 - 0.5 * self.slime_drag) * (1 - self.types.slow)  # slime on the floor, strands around her
                if self.lying > 0.3:
                    speed = (
                        min(speed, 0.8 * (1 - 0.5 * self.leg_load))
                        if self.lying == 1 or self.chamber and self.rise and not self.on_ground
                        else 0.15
                    )  # crawling only
                wish = np.array([c * on[0] - s * on[1], s * on[0] + c * on[1]]) * speed
                if any({f.ga, f.gb} == {LEG_L, LEG_R} for f in self.balls.bonds):
                    wish *= (0.30 + 0.8 * max(0.0, 0.6 - self.burden)) / max(
                        0.30 + 0.8 * max(0.0, 0.6 - self.burden), float(np.hypot(*wish))
                    )  # legs tied together: only tiny steps left
                self.lean = wish / max(1e-6, float(np.hypot(*wish)))
                if self.stuck_to_room:
                    wish *= (
                        0
                        if {LEG_L, LEG_R} <= self.stuck_to_room or self.stuck_to_room & {TORSO, HEAD}
                        else min(0.5, 0.7 / max(0.1, float(np.hypot(*wish))))
                    )  # one leg is still free: pulling and swaying works
        if self.slide_time > 0:
            self.v *= math.exp(-dt * 0.9)
        else:
            smooth_shape = self.slime.smooth_shape
            pull = (
                self.balls.pull + self.hook.pull + self.types.pull
                if running and self.struggle <= 0 and not self.falling_in and not self.stuck_to_room
                else 0.0
            )
            if self.hook.holds and not self.stuck_to_room:
                wish = wish * 0.4
            if (
                smooth_shape
                and running
                and self.lying <= 0
                and self.stumble <= 0
                and self.z <= 0
                and float(np.hypot(*(wish - self.v))) > 2.6
                and self.rng.random() < dt * 1.3
            ):
                self.stumble = 0.001
                self.play_sound('step', 0.6)
                self.voice('startle', 0.6)  # too hasty on ice
            self.v += (wish + pull - self.v) * (
                1 - math.exp(-dt * (0.9 if smooth_shape else 7.5 if self.z <= 0 else 2.0) * (1 - 0.5 * self.burden))
            )
        P = self.ragdoll
        # only the arms are tied to the body: she walks on normally, the physics just hold the arms
        led = not (
            self.on_ground or self.lying > 0 or self.struggle > 0 or self.caught or self.hook.holds
        ) and self.balls.legs_free()
        physics = P.active and not led
        if not physics:
            self.x += self.v[0] * dt
            self.y += self.v[1] * dt  # otherwise the physics decide where she is
        if self.giants and not physics:  # giant balls push her aside
            me = np.array([self.x, self.y, 0.0])
            for b in self.giants:
                if abs(b.pos[1] - self.y) > b.r + 1.2:
                    continue
                e = b.r * GIANT_CORE - float(k.distance_to(b.pos - me)[0][0])
                u = me[:2] - b.pos[:2]
                l = float(np.hypot(*u))
                if e > 0 and l > 1e-3:
                    u = u / l
                    self.x += u[0] * min(e, 4 * dt)
                    self.y += u[1] * min(e, 4 * dt)
                    q = float(self.v @ u)
                    if q < 0:
                        self.v = self.v - u * q
        if self.pillars.columns and not physics:
            me, self.v = self.pillars.push_body(k, np.array([self.x, self.y, self.z]), self.v, dt)
            self.x, self.y = float(me[0]), float(me[1])
        # At a wall she is stopped by whatever really touches first: shoulder, back, bottom, hand ...
        if not physics:
            r = k.kr
            o = (
                np.ones(len(k.kb), bool) if self.hook.kind == 'calm' else self.hook.without_arm()
            )  # the arm on the hook does not push her off the wall
            for i, limit in ((0, self.half_width),) + (((1, self.half_length),) if self.chamber else ()):
                up = max((k.ka[:, i] + r[:, 0])[o].max(), (k.ke[:, i] + r[:, 1])[o].max())
                start = -min((k.ka[:, i] - r[:, 0])[o].min(), (k.ke[:, i] - r[:, 1])[o].min())
                m = self.wall_margin[i] = np.maximum(
                    (up, start), self.wall_margin[i] - 0.7 * dt
                )  # swinging arms do not push her back and forth
                p = self.x if i == 0 else self.y
                q = min(max(p, m[1] - limit), limit - m[0])
                g = ((2.5 if abs(p) < limit - 0.15 else 6.0) + abs(self.v[i])) * dt
                q = p + min(g, max(-g, q - p))  # if an arm swings out she moves away softly instead of jumping
                if q != p:
                    if (p - q) * self.v[i] > 0:
                        self.v[i] = 0
                    if i == 0:
                        self.x = q
                    else:
                        self.y = q
        self.distance = max(self.distance, self.y)
        if self.falling_in:
            self._update_pit_fall(dt)
        elif self.z > 0 or self.vz > 0:
            self.vz -= self.balls.g * dt
            self.z = max(0.0, self.z + self.vz * dt)
            if self.z <= 0:
                self.landing_v = min(1.0, -self.vz / 4.2)
                self.landed_t = 0.0
                self.v *= 1 - 0.25 * self.landing_v
                self.vz = 0
                self.play_sound('step', 0.5)
        self.landed_t += dt
        x = self.landed_t / 0.10
        k.landing = self.landing_v * x * math.exp(1 - x) if x < 9 else 0.0
        self.slide_time = max(0, self.slide_time - dt)
        self.slide_amount += ((self.slide_time > 0.12) * 1.0 - self.slide_amount) * (1 - math.exp(-dt * 11))
        # the character turns smoothly into the running direction
        speed = float(np.hypot(*self.v))
        rotation_between = 0.0
        pov = self.pov and self.mode in ('running', 'pause')
        k.direction = 1
        k.eyes = np.array([-math.sin(self.yaw) * 0.98, math.cos(self.yaw) * 0.98, 0.2]) if pov else None
        if (
            pov
        ):  # First person: the body follows the view, sideways it only turns half way, backwards the steps run in reverse
            if self.struggle <= 0 and (
                self.lying <= 0.3 or wish.any()
            ):  # on the floor she only turns when crawling: the head looks around freely
                c, s = math.cos(self.yaw), math.sin(self.yaw)
                forward, sideways = -s * self.v[0] + c * self.v[1], c * self.v[0] + s * self.v[1]
                if forward < -0.2:
                    k.direction = -1
                    forward, sideways = -forward, -sideways
                wanted = self.yaw - (
                    float(np.clip(math.atan2(sideways, max(forward, 0.01)), -0.7, 0.7)) if speed > 0.25 else 0.0
                )
                d = (wanted - k.facing + math.pi) % (2 * math.pi) - math.pi
                rotation_between = float(
                    np.clip(
                        d * (1 - math.exp(-dt * 12 * (1 - 0.5 * self.burden) * (1 - 0.6 * min(1, self.lying)))),
                        -9 * dt,
                        9 * dt,
                    )
                )
                k.facing += rotation_between
        elif speed > 0.25 and self.mode != 'end':
            wanted = math.atan2(-self.v[0], self.v[1])
            d = (wanted - k.facing + math.pi) % (2 * math.pi) - math.pi
            rotation_between = d * (1 - math.exp(-dt * 9 * (1 - 0.6 * self.burden)))
            k.facing += rotation_between
        if self.stuck_to_room:  # stuck: the body can only turn a little further
            if self.locked_facing is None:
                self.locked_facing = k.facing - rotation_between
            lim = (
                0.12
                if self.stuck_to_room & {TORSO, HEAD}
                else (0.75, 0.75, 0.35, 0.2, 0.12)[min(4, len(self.stuck_to_room))]
            )
            n = self.locked_facing + float(np.clip(k.facing - self.locked_facing, -lim, lim))
            rotation_between += n - k.facing
            k.facing = n
            if pov and self.lying <= 0.3:
                self.yaw = k.facing + float(
                    np.clip((self.yaw - k.facing + math.pi) % (2 * math.pi) - math.pi, -1.5, 1.5)
                )
        else:
            self.locked_facing = None
        self.tilt += (
            np.clip(-rotation_between / max(dt, 1e-4) * speed * (0.15 if pov else 0.55), -9, 9) - self.tilt
        ) * (1 - math.exp(-dt * 8))
        if self.mode == 'end':
            self.end_time += dt
        # stumble, fall onto all fours, collapse, get up again
        if (
            running
            and self.lying <= 0
            and self.stumble <= 0
            and self.z <= 0
            and self.slide_amount < 0.1
            and speed > 1.1
            and (legs > 0.2 or self.burden > 0.6)  # only with something on her legs or a really heavy load
            and self.rng.random() < dt * 0.55 * max(legs, self.burden - 0.3)
        ):
            self.stumble = 0.001
            self.v *= 0.7
            self.play_sound('step', 0.6)
            self.voice('startle', 0.6)
        if self.stumble > 0:
            self.stumble = 0.0 if self.stumble >= 1 or self.lying > 0.3 else min(1.0, self.stumble + dt / 1.1)
        if not self.on_ground and (self.burden > 0.72 or self.struggle > 0 or self.caught) and self.z <= 0:
            self.on_ground = True
            self.rise = False
            self.fall_t = 0.0
            self.fall_burden = self.burden
            self.voice('startle', 0.6)
            if self.chamber and running and self.struggle <= 0:
                self.info_time = 1.6
                self.balls.newly_stuck = []
                self.t_info.setText('Too many balls - her legs give way!')
        elif (
            self.on_ground
            and self.burden < (0.55 if self.burden > self.fall_burden - 0.10 else 0.66)
            and self.struggle <= 0
            and running
            and self.fall_t > 1.2
        ):
            self.on_ground = False
            self.rise = True
        if self.on_ground:
            self.fall_t += dt
        # The pose she wants to take: 0 = stands, 1 = on all fours, 2 = lies. She only gets up as fast as the body can follow
        old = self.lying
        wanted = 2.0 if self.caught else 1.0 if self.on_ground else 0.0
        if wanted > old:
            self.lying = min(wanted, old + dt / (0.6 if old < 1 else 1.1))
        elif (
            not P.active
            or self.hold > 0.5
            and abs(P.missing) < 0.16
            and (
                not self.chamber
                or old > 0.75
                or P.tilt() < k.target_tilt + 0.45
                or self.stand_wait > 0.8
                and not self.stuck_to_room
            )
        ):
            self.lying = max(wanted, old - dt / 1.3)
        self.stand_wait = (
            self.stand_wait + dt if self.lying == old and 0 < old and not self.on_ground else 0.0
        )  # never hangs half way for long
        # physics take over as soon as she falls or something holds her
        place = np.array([self.x, self.y, 0.0])
        bonds = self.balls.bonds
        need = self.on_ground or self.lying > 0 or bool(bonds) or (P.active and k.landing > 0.05)
        fb = self.balls.on_body()
        pressure = (
            (np.array([b.bones for b in fb]), np.array([b.rel for b in fb]), np.array([b.r for b in fb]))
            if fb and not physics
            else ((), (), ())
        )
        if physics:
            k.push *= 0
        ph = k.phase
        k.gentle = not physics
        k.animate(
            dt,
            speed,
            self.burden,
            part_load,
            self.z,
            self.slide_amount,
            self.lying,
            self.tilt,
            self.jerk,
            self.rise,
            self.stumble,
            pressure,
        )
        self.hook.pose()
        if need and not P.active and self.previous is not None and self.z <= 0 and dt > 0:
            P.begin(self.previous[0], self.previous[1], k.M.copy(), place, dt)
            self.hold = 1.0
            self.stood_t = 0.0
        led = led and not self.on_ground and self.lying <= 0
        if P.active and dt > 0 and led:
            self.hold = 1.0
            self.tipping = 0.0
            P.firm = 0.0
            P.follow(dt, place, 1.0, *self._what_touches(fb), self._room_planes())
            self.stood_t = 0.0 if need else self.stood_t + dt
            if self.stood_t > 0.25:
                P.finish()
                k.blend = 0.0
                k.q_old = k.shown_pose.copy()
        elif P.active and dt > 0:
            free = (
                self.struggle > 0 or self.caught or self.on_ground and self.fall_t < 1.1
            )  # nothing holds her upright: she falls
            self.hold = (
                max(0.0, self.hold - dt / 0.16) if free else min(0.75 if self.on_ground else 1.0, self.hold + dt / 1.3)
            )
            capture_state = 0.36 * math.exp(
                -max(0.0, self.fall_t - 0.45) * 5
            )  # during a fall she catches herself, afterwards the limbs grow heavy
            muscle = (
                max(capture_state, 0.02)
                if self.caught
                else (
                    max(capture_state, 0.04 + 0.30 * (1 - self.burden) + 0.75 * min(1.0, abs(self.jerk)))
                    if self.struggle > 0
                    else max(capture_state, 0.025) if free else 0.25 + 0.75 * self.hold
                )
            )
            room = self._room_planes()
            ball_list, bonds = self._what_touches(fb)
            # balance: only legs that stand below her can carry her. If the centre of mass tips too far, she falls
            P.climb = 4.0 if self.hook.holds or self.z > 0 or self.vz > 0 else 1.9
            P.place = place
            P.obstacles(
                [b for b in self.giants if abs(b.pos[1] - self.y) < b.r + 2.5]
                + (self.second.obstacles() if self.second else [])
            )
            away, foot = P.support()
            d = float(np.hypot(*away))
            v = self.v
            support = 1.0
            is_standing = self.lying < 0.3 and not self.on_ground
            leg_stuck = self.stuck_to_room & {LEG_L, LEG_R}
            if self.hangs and self.lying < 0.6 and self.hold > 0:
                # Free legs simply take a step: while running the foot is always far from the centre of mass. Only tied legs can make her fall
                hindered = bool(leg_stuck) or any({f.ga, f.gb} == {LEG_L, LEG_R} for f in bonds)
                if hindered:
                    support = (
                        min(1.0, max(0.0, (0.44 - d) / 0.16)) if is_standing else min(1.0, max(0.35, (0.60 - d) / 0.2))
                    )
                if leg_stuck:  # the foot stays where it sticks: she only leans instead of sliding
                    game = 0.08 if len(leg_stuck) == 2 else 0.16
                    z = (away + self.lean * game * min(1.0, max(0.0, (0.34 - d) / 0.14))) * 4
                    v = z * min(1.0, 0.8 / max(1e-6, float(np.hypot(*z))))
                self.tipping = (
                    self.tipping + dt if is_standing and hindered and d > 0.34 else max(0.0, self.tipping - dt)
                )
                if self.tipping > 0.3 and running:
                    self.tipping = 0.0
                    self.on_ground = True
                    self.rise = False
                    self.fall_t = 0.0
                    self.fall_burden = self.burden
                    self.voice('startle', 0.6)
            elif leg_stuck and self.hold > 0.25:
                z = away * 2.5
                v = z * min(1.0, 0.7 / max(1e-6, float(np.hypot(*z))))  # pulls herself over her feet when getting up
            self.hook.force_open_(P)
            firm = (
                min(1.0, max(0.0, (self.burden - 0.80) / 0.15)) * (0.35 if abs(self.jerk) > 0.1 or self.struggle > 0 else 1.0)
                if len(self.stuck_to_room) >= 2 and not self.hook.holds
                else 0.0
            )
            P.firm += (firm - P.firm) * (1 - math.exp(-dt * 5))
            w = P.step(
                dt,
                place,
                v,
                self.hold,
                muscle,
                self.jerk,
                ball_list,
                bonds,
                room,
                support,
                float(np.clip(foot - 0.08, 0, 0.30)) if leg_stuck and self.lying < 0.6 else 0.0,
            )
            self.x, self.y = float(w[0]), float(w[1])
            rotation_between = 0.0
            if self.hold < 0.1:  # the facing direction follows the falling body, so that she gets up from there
                r = P.P[2] - P.P[0]
                l = math.hypot(r[0], r[1])
                if l > 0.22:
                    k.facing += float(
                        np.clip(
                            (math.atan2(-r[0], r[1]) - k.facing + math.pi) % (2 * math.pi) - math.pi, -6 * dt, 6 * dt
                        )
                    )
                self.v = P.V[0, :2].copy()
            if P.impact > 0.25:
                self.play_sound('splat', min(0.8, 0.25 + P.impact * 0.35))
                self.hits = max(self.hits, min(1.0, P.impact * 0.5))
            self.stood_t = 0.0 if need else self.stood_t + dt
            if self.stood_t > 0.25 and abs(P.missing) < 0.08:
                P.finish()
                k.blend = 0.0
                k.q_old = k.shown_pose.copy()
        self.previous = (k.M.copy(), np.array([self.x, self.y, 0.0]))
        if running and self.z <= 0 and self.slide_amount < 0.3 and speed > 0.4 and int(ph * 2) != int(k.phase * 2):
            self.play_sound('step', 0.15 + 0.05 * speed)
        place = np.array([self.x, self.y, 0.0])  # both breasts, both buttocks and the ponytail each swing on their own
        F = self.settings['shape']
        po = (1 + 0.35 * F['buttocks']) * (1 - 0.45 * F['firm'])
        bust = 1 + 0.30 * F['bust']
        for i, f in enumerate(self.sway):
            x = f.step(dt, k.M, place)
            if i != 2:  # a ball right next to it or the floor below holds that side
                m = k.to_world(f.b, f.point) + place
                near = any(np.linalg.norm(b.pos - m) < b.r + 0.11 for b in fb) or m[2] < 0.15
                f.hold += ((0.3 if near else 1.0) - f.hold) * (1 - math.exp(-dt * 12))
                x = x * f.hold * self.settings['sway'] * (bust if i < 2 else po)
            else:
                x = np.array([x[0], min(x[1], 0.015), x[2]]) * (
                    1 - 0.6 * self.burden
                )  # the hair stays outside the back
            self.pta_springs[i] = LVector4f(*x, 0)
        self.barrels.update(dt)
        if self.shrinking:
            self.closing_walls.update(dt, running)
        if self.chamber:
            self._update_chamber_cannons(dt)
        elif self.custom:
            self.traps.update(dt, running, False)
            self._update_cannons(dt)
        elif self.trap_course:
            self.traps.update(dt, running)
            self._update_cannons(dt)
        else:
            self._place_obstacles()
            self._update_cannons(dt)
            self.rescue.update(dt, running) if self.rescuing else None
        if self.tagging:
            self.rival.update(dt, running)
        new, splat = [], []
        steps = 2 if any(b.kind == FLYING for b in self.balls.all_items) else 1  # small, fast balls: finer steps
        for i in range(steps):
            self.balls.half = i < steps - 1
            a, b = self.balls.update(dt / steps, np.array([self.x, self.y, 0.0]), rotation_between if i == 0 else 0.0)
            new += a
            splat += b
        if new and self.mode == 'end':
            for b in new:
                b.push = 7.0
        elif running:
            for b in new:
                self.report.hit(b)
            for b in splat:
                if self.report.miss(b) and norm(b.pos - [self.x, self.y, 1.0]) < 3.4:
                    self.types.dodged()
        self.types.update(dt, running)
        if self.awakening:
            self.trap.update(dt, running)
        if new:
            self.play_sound(
                'can_stick', 0.75 + 0.08 * min(3, len(new)), self.voice_rng.uniform(0.88, 1.04), place=new[0].pos
            )
            self.hits = 1.0
            if running and self.struggle <= 0:
                self.voice('startle', 0.45 + 0.2 * self.burden, 3.0, 0.6)
        self._breathe(dt, speed)
        full = self.chamber and len(self.balls.all_items) >= self.pause_from
        self.drones.update(
            dt,
            (self.settings['drones'] or self.resists and self.defence.drones)
            and not self.hunting
            and not self.tagging
            and self.mode in ('running', 'end'),
            running and self.struggle <= 0 and not full,
            self.half_length if self.chamber else 0,
            sandbox['rate'],
            self.half_width,
        )
        s = self.slime.update(
            dt,
            self.settings['slime'] and self.mode in ('running', 'end'),
            splat,
            self.settings['ice'] and self.mode in ('running', 'end'),
        )
        self.slime_drag += (s - self.slime_drag) * (1 - math.exp(-dt * 8))
        if self.slime.smooth_shape and running and not self.slime.ice_warned:
            self.slime.ice_warned = True
            self.info_time = 2.0
            self.t_info.setText('Careful, slippery!')
        if s and running and not self.slime.warned:
            self.slime.warned = True
            self.info_time = 2.0
            self.t_info.setText('Slime slows you down!')
        h = self.glue.update(dt, (self.settings['glue'] or self.custom) and self.mode in ('running', 'end'), running)
        if h:
            self.play_sound('can_stick', 0.8, 0.8)
            self.hits = max(self.hits, 0.5)
            self.v *= 0.2
        for b in self.balls.bounced[:3]:
            self.play_sound('splat', 0.5, 1.35, place=b.pos)
        self.balls.bounced.clear()
        for b in splat:
            self.play_sound('splat', max(0, 0.4 - abs(b.pos[1] - self.y) * 0.02), place=b.pos)
        self.hits *= math.exp(-dt * 4)
        target = (
            self.balls.burden()
            if not self.sandbox or sandbox['pinning']
            else min(1.0, 1.21 * (1 - math.exp(-1.6 * self.balls.raw_load())))
        )  # keep playing: approaches 100 % gently and really reaches it
        # if she is almost completely stuck and nothing happens any more (room full, no ball reaches her), the glue slowly tightens: so every round ends with the last chance to break free and never in a standstill
        if (
            running
            and self.hangs
            and not self.hunting
            and self.struggle <= 0
            and self.balls.shield <= 0
            and target > 0.6
            and target > self.jam_load - 0.02
        ):
            if target > self.jam_load + 0.02:
                self.jam_load = target
                self.jam = 0.0
            self.jam += dt
            self.attracts += 0.025 * dt * (self.jam > 7 or target > 0.98) * (not self.sandbox or sandbox['pinning'])
        else:
            self.jam = self.attracts = 0.0
            self.jam_load = target
        target = min(1.0, target + self.attracts)
        self.burden = target if not self.caught else 1.0
        if running:
            self.report.peak = max(self.report.peak, self.burden)
        if self.balls.newly_stuck:
            g = self.balls.newly_stuck
            self.balls.newly_stuck = []
            if running and self.struggle <= 0:
                self.info_time = 1.6
                self.t_info.setText(' and '.join(LIMB_NAMES[q] for q in sorted(set(g))) + ' stuck!')
                self.voice('startle', 0.6, 2.0)
        if running and self.rescuing:
            self.rescue.pass_gate() if self.y > self.gate_y else None
        elif running and not self.chamber and self.y > self.gate_y:
            away = sorted(self.balls.on_body(), key=lambda b: -b.r)[:2]
            for b in away:
                self.balls.drop(b)
            self.info_time = 2.0
            if not self.custom:
                self.gate_y += GATE_EVERY
            elif self.level.pass_gate():
                self.level_done()
                running = False
            self.play_sound('gate', 0.8)
            self.t_info.setText(f'Gate!  {len(away)} balls removed' if away else 'Gate!  Clean run')
        if running and self.struggle > 0:
            self.burden = self.lighter  # every ball that comes off gives relief at once
            if not self._struggle(dt):
                self._lost()
        elif (
            running
            and self.burden >= 0.9995  # the display really shows 100 %
            and self.balls.shield <= 0
            and not (self.sandbox and not sandbox['pinning'])
        ):
            self.struggle, self.strength, self.loosened, self.last = self.struggle_time, 0.0, 0, ''
            self.lighter = 1.0
            self.taps = []
            self.slide_time = 0
            self.play_sound('can_stick', 1.0)
        elif running and (self.hangs or self.balls.bonds):
            self._pull_bonds(dt)
        if self.struggle <= 0:
            self.jerk *= math.exp(-dt * (3 if self.chamber else 10))
        if self.mode == 'end':
            while self.end_shots and self.end_time > self.end_shots[0]:  # the trap closes the bag
                self.end_shots.pop(0)
                if self.chamber:
                    self._shoot(
                        self.rng.choice(self.cannons),
                        None,
                        np.array([self.x, self.y, self.rng.choice((0.1, 0.2, 0.3, 0.45, 0.7))]),
                        7.0,
                    )
                    continue
                s = min(
                    self.segments, key=lambda s: abs(s['i'] * SEGMENT_LENGTH + 1.5 - self.y - self.rng.uniform(-3, 3))
                )
                self._shoot(
                    s,
                    self.rng.randrange(2),
                    np.array([self.x, self.y, self.rng.choice((0.1, 0.2, 0.3, 0.45, 0.7))]),
                    7.0,
                )
            if self.end_time > 3 and self.board.isHidden():
                self.report.show()
                if self.escape:
                    self._show_board(
                        'STUCK FAST', f'{self.escape_room.done_count} rooms escaped   -   Best {int(self.best)}'
                    )
                elif self.custom:
                    self._show_board(
                        'GOAL REACHED' if self.level.done else 'STUCK FAST',
                        f'{self.level.data["name"]}   -   '
                        + (
                            clock_text(self.duration) + '   -   new best!' * self.is_new_best
                            if self.level.done
                            else f'{int(self.distance)} of {int(self.level.data["length"])} m'
                        ),
                    )
                elif self.tagging:
                    self._show_board(
                        'CAUGHT',
                        f'{self.rival.wins} rounds won'
                        + ('   -   new best!' if self.is_new_best else f'   -   Best {int(self.best)}'),
                    )
                elif self.hunting:
                    self._show_board(
                        'ESCAPED' if self.hunt.escaped else 'CAUGHT',
                        (
                            f'{self.hunt.done_count} rounds won'
                            if self.hunt.escaped
                            else f'Round {self.hunt.done_count} in {clock_text(self.duration)}'
                        )
                        + ('   -   new best!' if self.is_new_best else f'   -   Best {int(self.best)}'),
                    )
                else:
                    self._show_board(
                        'STUCK FAST',
                        (
                            (
                                f'{clock_text(self.duration)} survived'
                                + (
                                    ''
                                    if self.sandbox or not self.is_default_size
                                    else (
                                        '   -   new best!'
                                        if self.is_new_best
                                        else f'   -   Best {clock_text(self.best_time)}'
                                    )
                                )
                            )
                            if self.chamber and not self.resists
                            else (
                                f'Wave {self.defence.wave}   -   Score {self.defence.points}'
                                if self.resists
                                else f'{self.rescue.count} rescued' if self.rescuing else f'{int(self.distance)} m'
                            )
                            + (
                                '   -   new best!'
                                if self.is_new_best
                                else f'   -   Best {int(self.best)}' + ' m' * (not self.resists and not self.rescuing)
                            )
                        ),
                    )
                    self.menu.show_page('end')
        self.info_time = max(0, self.info_time - dt)
        if self.escape:
            self.escape_room.update(dt, running)
        if self.tagging and running and self.rival.caught and self.rival.rest <= 0:  # next round
            g = self.yaw
            self.reset()
            self.yaw = g

    @staticmethod
    def _near_cones(balls, k, place):
        """per ball the body parts that can dent it (at most 24): the graphics card does not have to look at all the others"""
        out = [()] * len(balls)
        near = [i for i, b in enumerate(balls) if b.near]
        if near:
            P = np.array([balls[i].pos for i in near]) - [place[0], place[1], 0.0]
            u = k.ke - k.ka
            t = np.clip(np.einsum('nki,ki->nk', P[:, None] - k.ka, u) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
            d = np.linalg.norm(P[:, None] - k.ka - t[..., None] * u, axis=2) - k.kr_tight.max(1)
            for i, x in zip(near, d):
                q = np.argsort(x)[:24]
                out[i] = q[x[q] < balls[i].r * balls[i].pressure * 1.35 + 0.05]
        return out

    def _draw(self, dt):
        k = self.body
        sp = LVector3f(self.x, self.y, self.depth)
        self.dark_level = (
            max(0.0, self.dark_level - dt * 2.2)
            if not self.falling_in
            else min(1.0, max(0.0, (self.falling_in - 0.42) / 0.28))
        )
        self.black.setColorScale(1, 1, 1, self.dark_level)
        self.black.show() if self.dark_level > 0.003 else self.black.hide()
        hand_over_body(k, self.pta_bones, self.pta_cones)
        # the corridor pieces move along
        bottom = int(math.floor(self.y / SEGMENT_LENGTH)) - SEGMENT_COUNT // 2
        for s in self.segments:
            i = bottom + (s['i'] - bottom) % SEGMENT_COUNT
            if i != s['i']:
                s['i'] = i
                s['charging'] = [0, 0]
                s['follow'] = [0, 0]
            s['np'].setY(i * SEGMENT_LENGTH)
        self.gate.setY(self.gate_y)
        self.gate.show() if not self.chamber and self.gate_y - self.y < 45 else self.gate.hide()
        # balls
        view_list = [b for b in self.balls.all_items if abs(b.pos[1] - self.y) < 42]
        own_count = len(view_list)
        for q in (self.rescue, self.rival):
            if q is not None:
                q.set_visible(q is self.second)
        if self.second:
            self.second.draw()
            view_list += self.second.balls.all_items
        eye = self.cam_state[0] if self.cam_state else np.array([self.x, self.y, 1.0])
        size = lambda b: b.r / max(0.3, norm(b.pos - eye) - b.r)
        fine = {id(b) for b in sorted((b for b in view_list if b.r > 0.2 and size(b) > 0.12), key=size)[-6:]}
        none, main = BitMask32.allOff(), BitMask32.bit(0)
        forward = None
        if self.cam_state:
            forward = np.array(self.cam_state[1], float) - eye
            forward /= max(1e-6, norm(forward))
        touched = self._near_cones(view_list[:own_count], k, np.array(sp)) + (
            self._near_cones(view_list[own_count:], self.second.k, self.second.pos) if self.second else []
        )
        while len(self.ball_pool) < len(view_list):
            self.ball_pool.append(self._ball_page())
        for i, (p, planes, near, shapes) in enumerate(self.ball_pool):
            if i >= len(view_list):
                p.hide()
                continue
            b = view_list[i]
            p.show()
            is_hers = i >= own_count
            if is_hers != p.hasPythonTag('is_hers') or is_hers and p.getPythonTag('is_hers') is not self.second:  # belongs to the second character: her body dents the ball
                if is_hers:
                    p.setPythonTag('is_hers', self.second)
                    p.setShaderInput('cones', self.second.cones)
                else:
                    p.clearPythonTag('is_hers')
                    p.setShaderInput('cones', self.pta_cones)
                    p.clearShaderInput('player_pos')
            if is_hers:
                p.setShaderInput('player_pos', LVector3f(*map(float, self.second.pos)))
            far = abs(b.pos[1] - self.y) > 9
            behind = forward is not None and float((b.pos - eye) @ forward) < -1.5 * b.r - 0.4  # not in the picture at all
            for j, x in enumerate(shapes):
                on = not behind and j == (2 if id(b) in fine else 1 if far else 0)
                x.adjustDrawMask(none, none if on else main, main if on else none)
            low = self.depth if b.kind == ON_BODY and not is_hers else 0.0
            for q, (n, w) in enumerate(b.planes):
                planes[q] = n[0], n[1], n[2], w + n[2] * low
            a = b.anchor
            target = 1.0
            if (
                self.cam_state
                and np.linalg.norm(b.pos - self.cam_state[0]) < b.r * b.pressure + 1.1
                or b in self.giants
                and self.cam_state
            ):  # giant balls and balls right in front of the camera that block the view of the character become see-through
                c, R = self.cam_state[0], b.r * b.pressure
                if np.linalg.norm(b.pos - c) < R + (0.10 if b in self.giants or not self.pov else -0.02):
                    target = 0.0
                elif not self.pov and self.mode == 'running':
                    for h in (0.35, 0.9, 1.5):
                        u = np.array([self.x, self.y, self.z + h]) - c
                        q = b.pos - c - u * min(1.0, max(0.0, float((b.pos - c) @ u) / max(1e-6, float(u @ u))))
                        if np.linalg.norm(q) < R:
                            target = 0.22
            if not self.settings['see_through']:
                target = 1.0
            b.opacity += (target - b.opacity) * (1 - math.exp(-dt * 12))
            near.flat[: len(touched[i])] = touched[i]
            p.setShaderInputs(
                cold=float(b.ice),
                special=self.types.look(b),
                field=LVector2f(max(0.35, min(1.0, b.pulls)) if self.settings['magnet'] else 0.0, self.time),
                opacity=b.opacity,
                ball=LVector4f(b.pos[0], b.pos[1], b.pos[2] + low, max(0.01, b.r * b.pressure * (1 - b.dying))),
                n_planes=len(b.planes),
                n_cones=len(touched[i]),
                anchor=LVector4f(*a, 1) if a is not None else LVector4f(0),
                extra=LVector4f(self.time, b.seed, b.wobble, 1 if b.kind == ON_WALL else 0),
            )
        if self.transparent != self.was_transparent or self.transparent:  # draw see-through balls from back to front
            self.was_transparent = self.transparent
            a = self.cam_state[0] if self.cam_state else np.zeros(3)
            follow = np.argsort([-np.linalg.norm(b.pos - a) + b.r for b in view_list]) if view_list else ()
            for p, *_ in self.ball_pool:
                if self.transparent:
                    p.setTransparency(TransparencyAttrib.MPremultipliedAlpha)
                    p.setTwoSided(False)
                    p.setDepthWrite(True)
                else:
                    p.clearTransparency()
                    p.setTwoSided(True)
                    p.clearBin()
            if self.transparent:
                for q, i in enumerate(follow):
                    self.ball_pool[int(i)][0].setBin('fixed', q)
        self.types.draw()
        self.pillars.draw(dt)
        balls_visible = self.mode == 'outfit_page' and self.menu.is_open == 'ball'
        self.character.hide() if balls_visible or self.mode == 'editor' else self.character.show()
        around = []
        if self.cam_state:
            eye = np.array(self.cam_state[0], float)
            reach = lambda b: b.r * b.pressure * (1 - b.dying)
            around = [b for b in view_list if b.opacity > 0.9 and norm(b.pos - eye) < reach(b) + 0.25]
            around.sort(key=lambda b: norm(b.pos - eye) - reach(b))
        for i in range(4):
            self.pta_around[i] = LVector4f(*around[i].pos, reach(around[i])) if i < len(around) else LVector4f(0)
        # soft shadows: nearest balls + body spheres
        S_ = [(*(b.pos), b.r) for b in sorted(view_list, key=lambda b: abs(b.pos[1] - self.y) - b.r * 3)[:26]]
        for i in range(0, 0 if balls_visible else len(k.ka), 2):
            m = (k.ka[i] + k.ke[i]) / 2
            S_.append((m[0] + self.x, m[1] + self.y, m[2], float(k.kr[i].mean())))
        if self.second and abs(self.second.pos[1] - self.y) < 14:  # the second character casts soft shadows as well
            g = self.second
            S_ = (
                S_[:28]
                + [(*((g.k.ka[i] + g.k.ke[i]) / 2 + g.pos), float(g.k.kr[i].mean())) for i in range(1, len(g.k.ka), 3)][
                    :10
                ]
                + S_[28:]
            )
        for i, q in enumerate(S_[:40]):
            self.pta_shadows[i] = LVector4f(*q)
        # camera
        head_top = None
        me = np.array([self.x, self.y, self.depth if self.pov else self.depth * 0.35])

        def an_wall(z, r, d):
            """Shorten the camera distance so that it stays inside the corridor"""
            for i, lo, hi in ((0, -self.half_width + 0.22, self.half_width - 0.22), (2, 0.18, HEIGHT - 0.22)) + (
                ((1, -self.half_length + 0.22, self.half_length - 0.22),) if self.chamber else ()
            ):
                if d[i] > 1e-5:
                    r = min(r, (hi - z[i]) / d[i])
                if d[i] < -1e-5:
                    r = min(r, (lo - z[i]) / d[i])
            return z + d * max(r, 0.5)

        direction = lambda w, rise: np.array(
            [-math.sin(w) * math.cos(rise), math.cos(w) * math.cos(rise), math.sin(rise)]
        )
        self.character.setShaderInput('studio', 1.2 if self.mode == 'outfit_page' else 0.0)
        if self.mode == 'outfit_page':
            if self.pull and self.mouseWatcherNode.hasMouse():
                m = self.mouseWatcherNode
                x, y = m.getMouseX(), m.getMouseY()
                self.editor_view[0] -= (x - self.pull[0]) * 3.4
                self.editor_view[2] = min(
                    1.55, max(0.15, self.editor_view[2] - (y - self.pull[1]) * 0.5 * self.editor_view[1])
                )
                self.pull = (x, y)
            self.editor_view[0] += (self.keys.get('left', 0) - self.keys.get('right', 0)) * dt * 2.2
            w, start, rise = self.editor_view
            fov = 58
            b = direction(w, 0.06)
            half = math.tan(math.radians(fov / 2)) * start
            z = me + [0, 0, rise]
            p = z + b * start
            side = np.array([b[1], -b[0], 0]) / math.hypot(b[0], b[1])
            push = side * half * 0.36
            p = p + push
            z = z + push
            p[0] = np.clip(
                p[0], -HALF_WIDTH + 0.15, HALF_WIDTH - 0.15
            )  # the character stands to the right of the panel
        elif self.mode == 'editor':
            p, z = self.editor.camera()
            fov = 72
        elif self.mode == 'photo':
            p = self.photo.place.copy()
            z = p + self.photo.facing() * 5
            fov = self.photo.fov
        elif self.mode in ('start', 'options'):
            z = me + [0, 0, 0.62]
            p = an_wall(z, 4.2, direction(0.42 + 0.15 * math.sin(self.time * 0.35), 0.20))
            fov = 56
        elif self.mode == 'end' and not self.pov:
            # look for a view angle from which no ball hides the face
            z = me + [0, 0, 0.42]
            if self.pull and self.mouseWatcherNode.hasMouse():
                m = self.mouseWatcherNode
                x, y = m.getMouseX(), m.getMouseY()
                self._orbit(
                    (x - self.pull[0]) * 2.6 * self.settings['mouse'], (self.pull[1] - y) * 1.3 * self.settings['mouse']
                )
                self.pull = (x, y)
            if self.view_shift is None or (self.end_time > 3.2 and not self.view_locked):
                heads = k.to_world(k.index['head'], k.heads[k.index['head']] + [0, 0.05, 0.06]) + me

                def occlusion(w):
                    a = an_wall(z, 3.6, direction(k.facing + w, 0.42))
                    u = heads - a
                    l = np.linalg.norm(u)
                    u = u / l
                    return (
                        sum(
                            max(0, q.r + 0.12 - np.linalg.norm(np.cross(q.pos - a, u)))
                            for q in self.balls.all_items
                            if 0 < (q.pos - a) @ u < l
                        )
                        + abs(w) * 0.03
                        + (3.6 - min(3.6, l)) * 0.15
                    )

                self.view_locked = self.end_time > 3.2
                self.view_shift = min(np.linspace(-1.1, 1.1, 21), key=occlusion)
            p = an_wall(z, 3.6, direction(k.facing + self.view_shift + 0.05 * math.sin(self.time * 0.35), 0.42))
            fov = 56
            if self.orbit:
                b = direction(*self.orbit[:2])
                q = self.orbit[2]
                while q < 5.5 and any(
                    np.linalg.norm(z + b * q - e.pos) < e.r * e.pressure + 0.25
                    for e in self.balls.all_items
                    if e not in self.giants
                ):
                    q += 0.1  # not inside a ball
                p = an_wall(z, q, b)
        elif self.hunting and self.mode in ('running', 'pause'):
            p = self.hunt.camera_pos()
            z = p + self.hunt.facing() * 5
            fov = 80
        elif self.pov:
            # Eye height: centre of the character's head, slightly steadied against shaking, and a hand's width forward
            h = k.index['head']
            m = k.to_world(h, k.heads[h] + [0, 0.0, 0.05])
            b, head_top = self._head_view(dt)
            self.head_rel = (
                m if self.head_rel is None else self.head_rel + (m - self.head_rel) * (1 - math.exp(-dt * 14))
            )
            flex = min(1.0, max(0.0, -self.pitch - 0.3))  # the neck bends forward when looking down
            p = me + self.head_rel + direction(self.yaw, max(-0.35, min(0.35, self.pitch))) * (0.11 + 0.11 * flex)
            for _ in range(3):  # never inside her own body: out of torso and arms but still inside the room
                p = self.pillars.push_out(me + k.outside(p - me, 0.15, m), 0.10)
                p[0] = np.clip(p[0], -self.half_width + 0.12, self.half_width - 0.12)
                p[2] = max(0.14, p[2]) if not self.falling_in else p[2]
                if self.chamber:
                    p[1] = np.clip(p[1], -self.half_length + 0.12, self.half_length - 0.12)
            lies = min(1.0, max(0.0, (self.lying - 0.2) / 0.6))
            if (
                lies > 0
            ):  # on the floor the eyes sit straight in front of the face, never beside or behind the head: so the body stays at the bottom of the picture
                rise = np.array(
                    [self.half_width - 0.12, self.half_length - 0.12 if self.chamber else 1e9, HEIGHT - 0.12]
                )
                low_ = -rise
                low_[2] = 0.11
                m = me + self.head_rel
                P_ = m + self.EYES_PLACES @ self.head_R.T
                P_ = np.clip(P_, low_, rise)
                air = k.air(P_ - me, k.index['head'])
                for e in self.balls.all_items:
                    if abs(e.pos[1] - self.y) < 2:
                        air = np.minimum(air, np.linalg.norm(P_ - e.pos, axis=1) - e.r * 0.95 + 0.06)
                value = (
                    np.minimum(air, 0.13) * 8
                    - np.linalg.norm(self.EYES_PLACES - [0, 0.11, 0], axis=1)
                    - 0.3 * np.linalg.norm(self.EYES_PLACES - self.head_forward, axis=1)
                    - 5.0 * (air < 0.07)
                )
                if self.eye is None:
                    self.head_forward = self.eye_place = self.EYES_PLACES[int(value.argmax())]
                else:  # only look for a new place if it is clearly better: otherwise the picture hops to and fro
                    i = int(np.linalg.norm(self.EYES_PLACES - self.head_forward, axis=1).argmin())
                    if value.max() > value[i] + 0.35:
                        self.head_forward = self.EYES_PLACES[int(value.argmax())]
                    way = self.head_forward - self.eye_place  # and glide there at an even pace
                    l = norm(way)
                    self.eye_place = self.eye_place + way * min(1 - math.exp(-dt * 5), 0.45 * dt / max(l, 1e-6))
                self.eye = np.clip(m + self.head_R @ self.eye_place, low_, rise) - me
                p = p * (1 - lies) + (me + self.eye) * lies
            else:
                self.eye = None
            z = p + b * 5
            fov = 94
        else:
            b = direction(self.yaw, self.pitch)
            self.cam_height += (
                1.28 + self.z * 0.4 - max(self.slide_amount * 0.5, 0.5 * min(1, self.lying)) - self.cam_height
            ) * (1 - math.exp(-dt * 10))
            z = me + [0, 0, self.cam_height]
            if self.resists or self.hook.active:  # over the shoulder: the crosshair stays free
                z = z + np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0]) * 0.55
                z[0] = np.clip(z[0], -self.half_width + 0.5, self.half_width - 0.5)
                z[1] = np.clip(z[1], -self.half_length + 0.5, self.half_length - 0.5) if self.chamber else z[1]
            p = an_wall(z, self.distance_to, -b)
            if self.chamber:  # back to the wall: the camera rises instead of sticking to the character
                wanted = 0.0
                EDGE = 0.44  # the pillars stand out this far
                while wanted < 1.0 and np.linalg.norm(
                    an_wall(z, self.distance_to, -direction(self.yaw, max(-1.35, self.pitch - wanted))) - z
                ) < min(self.distance_to, 1.6):
                    wanted += 0.1
                self.cam_lift += (wanted - self.cam_lift) * (1 - math.exp(-dt * 6))
                b = direction(self.yaw, max(-1.35, self.pitch - self.cam_lift))
                p = an_wall(z, self.distance_to, -b)
                # never inside the body or a pillar: if necessary push the focus point into the room and raise the camera above the character
                p[0], p[1] = np.clip(p[0], -self.half_width + EDGE, self.half_width - EDGE), np.clip(
                    p[1], -self.half_length + EDGE, self.half_length - EDGE
                )
                far = 0.0
                ceiling = lambda: float(
                    np.interp(self.half_width - abs(p[0]), (0.44, 0.6, 0.75, 1.25), (2.70, 2.92, 3.08, HEIGHT - 0.2))
                )  # the ceiling is slanted at the sides
                p[2] = min(p[2], ceiling())
                while far < 1.6 and float(k.distance_to(p - me)[0][0]) < 0.42:
                    far += 0.08
                    p[2] = min(ceiling(), p[2] + 0.08)
                    p[:2] -= (
                        b[:2] / max(0.05, math.hypot(*b[:2])) * 0.02
                        if p[2] < ceiling() - 0.01
                        else -np.sign(p[:2]) * [0.08, 0]
                    )
                    p[0], p[1] = np.clip(p[0], -self.half_width + EDGE, self.half_width - EDGE), np.clip(
                        p[1], -self.half_length + EDGE, self.half_length - EDGE
                    )
                    p[2] = min(p[2], ceiling())
            z = p + b * 5
            fov = 66
        if (
            self.chamber and self.mode == 'running' and not self.pov and not self.hunting
        ):  # if the camera jumps at a wall it glides instead of cutting
            if self.cam_before is not None and 0.25 < np.linalg.norm(p - self.cam_before) < 4:
                self.cam_offset = self.cam_offset + self.cam_before - p
            self.cam_before = p.copy()
            self.cam_offset = self.cam_offset * math.exp(-dt * 9)
            p = p + self.cam_offset
            z = z + self.cam_offset
        else:
            self.cam_before, self.cam_offset = None, np.zeros(3)
        self.cam_t = min(3.0, self.cam_t + dt)
        me_view = self.pov and self.mode in ('running', 'pause', 'end')
        self._head(me_view)
        if self.cam_state is None:
            self.cam_state = [p, z]
        if self.mode in ('running', 'outfit_page', 'photo') or self.mode == 'end' and (self.orbit or self.pov):
            self.cam_state = [p, z]  # the camera follows the mouse without delay
        else:
            g = 1 - math.exp(-dt * 2.6)
            self.cam_state = [
                self.cam_state[0] + (p - self.cam_state[0]) * g,
                self.cam_state[1] + (z - self.cam_state[1]) * g,
            ]
        a = (
            self.cam_state[0]
            + np.array([math.sin(self.time * 61), 0, math.cos(self.time * 53)])
            * (0.0 if self.hunting else 0.008 if me_view else 0.022)  # hunt: hits on her must not shake the shooter's picture
            * self.hits
        )
        self.camera.setPos(*a)
        (
            self.camera.lookAt(Point3(*self.cam_state[1]), Vec3(*head_top))
            if head_top is not None
            else self.camera.lookAt(Point3(*self.cam_state[1]))
        )
        self.camLens.setFov(fov)
        if self.spatial:
            self.spatial.hear(
                np.array(a), self.cam_state[1] - self.cam_state[0], self._sound_place('voice'), me_view or self.hunting
            )  # in the hunt you hear with your own ears: her voice comes from where she stands
            for s_, n in self.following:
                SpatialAudio.apply(s_, self._sound_place(n))
            self.spatial.hissing(
                dt, self.balls.all_items, self.settings['hissing'] * self.sound_on * (1.9 if self.powerless else 1.0)
            )
        self.hook.draw()
        if self.powerless:
            self.darkness.draw(dt, np.array(a, float), self.cam_state[1] - self.cam_state[0])
        elif self.awakening:
            self.trap.shine()
        if self.stealthy or self.custom:
            self.stealth.draw(dt)
        self.sp_cam.setMat(self.cam.getMat(self.render) * Plane(Vec3(0, 0, 1), Point3(0, 0, 0)).getReflectionMat())
        self.wall_mirrors.update(self.mirrored and self.mirror)
        self.render.setShaderInputs(camera_pos=LVector3f(*a), player_pos=sp, n_shadows=min(40, len(S_)))
        # completely stuck: during the last chance, or at 100 % in the sandbox set to "keep playing", the picture pulses in strong red
        at_limit = self.mode == 'running' and (
            self.struggle > 0
            and not self.hunting
            or self.sandbox
            and not self.settings['sandbox']['pinning']
            and bool(self.balls.bonds)
            and self.burden >= 0.995
        )
        self.alarm += (at_limit - self.alarm) * (1 - math.exp(-dt * (6 if at_limit else 3)))
        self.ende_quad.setShaderInput('red', max(self.hits * 0.8, max(0, self.burden - 0.5) * 1.2))
        self.ende_quad.setShaderInput('alarm', self.alarm * (0.62 + 0.20 * math.sin(self.time * 7)))
        # Running direction: the arrow at the top always points forward along the corridor, turning around shows a warning
        playing = self.mode in ('running', 'pause', 'end')
        self.wrong_way = (
            max(0.0, min(1.0, self.wrong_way + dt * (1.6 if self.v[1] < -0.35 else -3.0)))
            if self.mode == 'running' and self.struggle <= 0 and not self.chamber
            else 0.0
        )
        self.compass.setR(math.degrees(self.yaw))
        self.compass.show() if self.mode == 'running' and not self.chamber else self.compass.hide()
        um = math.cos(self.yaw)
        self.t_arrow.setFg((0.35, 1, 0.6, 0.95) if um > -0.2 else (1, 0.42, 0.2, 1))
        self.t_wrong_way.show() if self.wrong_way >= 1 and self.time % 0.7 < 0.5 else self.t_wrong_way.hide()
        self.render.setShaderInput(
            'away', LVector4f(self.time, self.wrong_way, float(self.chamber), float(self.escape))
        )
        for q in [self.t_distance, self.t_best, self.t_stuck, self.t_percent, self.t_bonds] + self.bar:
            q.show() if playing else q.hide()
        # texts
        if self.struggle > 0 and self.mode == 'running':
            self.struggle_frame.show()
            self.struggle_strength_bar.setScale(max(0.001, 1.02 * min(1, self.strength)), 1, 1)
            self.struggle_time_bar.setScale(max(0.001, 1.02 * self.struggle / self.struggle_time), 1, 1)
            self.struggle_time_bar['frameColor'] = (1, 0.25, 0.12, 0.95)
            self.t_struggle.setText(
                'She is trying to break free!'
                if self.hunting
                else 'LAST CHANCE!   A - D - A - D' if self.chamber else 'BREAK FREE!   A - D - A - D'
            )
        elif self.mode == 'running' and self.balls.bonds:  # progress on top, stamina below
            self.struggle_frame.show()
            self.struggle_strength_bar.setScale(max(0.001, 1.02 * min(1, self.strength)), 1, 1)
            self.struggle_time_bar.setScale(max(0.001, 1.02 * self.stamina), 1, 1)
            self.struggle_time_bar['frameColor'] = (0.35, 0.7, 1, 0.95)  # red is only the countdown of the last chance
            self.t_struggle.setText(
                'She is pulling at the balls'
                if self.hunting
                else (
                    'Out of breath - rest a moment'
                    if self.stamina <= 0.22
                    else 'COMPLETELY STUCK!   A - D - A - D' if at_limit else 'Struggle:  A - D - A - D'
                )
            )
        elif self.rescuing and self.rescue.near and self.mode == 'running':
            self.struggle_frame.show()
            self.struggle_strength_bar.setScale(max(0.001, 1.02 * min(1, self.rescue.strength)), 1, 1)
            self.struggle_time_bar.setScale(0.001, 1, 1)
            self.t_struggle.setText(f'Free her:  A - D - A - D      left: {len(self.rescue.balls.on_body())}')
        else:
            self.struggle_frame.hide()
        self.defence.draw(self.resists and self.mode in ('running', 'pause', 'end'), self.mode == 'running')
        self.hunt.draw(self.hunting and self.mode == 'running')
        if self.rival is not None:
            self.rival.draw_cross(self.tagging and self.mode == 'running')
        if self.hunting or self.tagging or self.stealthy or self.custom:
            a_, b_ = (self.level if self.custom else self.hunt if self.hunting else self.rival if self.tagging else self.stealth).text()
            self.t_distance.setText(a_)
            self.t_best.setText(b_)
            self.t_bonds.setText(
                'Stuck:  ' + ', '.join(LIMB_NAMES[g] for g in sorted(self.stuck)) if self.stuck else ''
            )
        elif self.resists:
            a_, b_ = self.defence.text()
            self.t_distance.setText(a_)
            self.t_best.setText(b_)
            self.t_bonds.setText(
                'Stuck:  ' + ', '.join(LIMB_NAMES[g] for g in sorted(self.stuck)) if self.stuck else ''
            )
        elif self.escape:
            a_, b_ = self.escape_room.text()
            self.t_distance.setText(a_)
            self.t_best.setText(b_)
            self.t_bonds.setText(
                'Stuck:  ' + ', '.join(LIMB_NAMES[g] for g in sorted(self.stuck)) if self.stuck else ''
            )
        elif self.chamber:
            self.t_distance.setText(clock_text(self.duration if self.mode == 'end' else self.time))
            self.t_best.setText(
                'SANDBOX'
                if self.sandbox
                else (
                    'Custom room size'
                    if not self.is_default_size
                    else 'BEST '
                    + clock_text(self.best_time)
                    + ('   ·   ' + self.closing_walls.text() if self.shrinking else '')
                )
                + ('   ·   ' + self.trap.text() if self.awakening and self.mode == 'running' else '')
            )
            self.t_bonds.setText(
                'Stuck:  ' + ', '.join(LIMB_NAMES[g] for g in sorted(self.stuck)) if self.stuck else ''
            )
        elif self.rescuing:
            a, b = self.rescue.text()
            self.t_distance.setText(a)
            self.t_best.setText(b)
        else:
            self.t_bonds.setText(
                'Stuck:  ' + ', '.join(LIMB_NAMES[g] for g in sorted(self.stuck)) if self.stuck else ''
            )
            self.t_distance.setText(f'{int(self.distance)} m')
            self.t_best.setText(f'BEST {int(self.best)} m')
        self.t_percent.setText(f'{int(round(self.burden * 100))} %')
        n = round(self.burden * METER_SEGMENTS)
        for i, q in enumerate(self.bar):
            if (i < n) != q.getPythonTag('lit'):  # only when it changes
                q.setPythonTag('lit', i < n)
                q['frameColor'] = (1, 0.18 + 0.25 * (1 - i / METER_SEGMENTS), 0.1, 0.95) if i < n else (0, 0, 0, 0.45)
        self.t_info.show() if self.info_time > 0 else self.t_info.hide()
        aid = self.types.hint() if self.mode == 'running' else ''
        if aid != self.t_aid.raw:
            self.t_aid.setText(aid)
            ready = 'DISCHARGE' in aid or 'Tear off' in aid
            self.t_aid.setFg((0.45, 1, 0.75, 1) if ready else (0.72, 0.8, 0.88, 0.85))
        if self.fps_on:
            self.t_fps.setText(f'{self.clock.getAverageFrameRate():.0f} FPS')


def main():
    """Starts the game, the tailor process (--sew) or the self-test (--selftest)"""
    if '--sew' in sys.argv:  # second process without a window, see tailor.py
        basis, first = sys.argv[sys.argv.index('--sew') + 1 :][:2]
        mesh_ = {k: v for k, v in np.load(os.path.join(DATA, 'body.npz')).items()}
        d = dict(np.load(os.path.join(DATA, 'character.npz')))
        d.update(
            shoes.MeshStore(
                DATA, json.load(open(os.path.join(DATA, 'character.json')))['bones'], d['heads']
            ).base_form()
        )
        body = Body(d, np.load(os.path.join(DATA, 'motion.npz')), mesh_['v'][::6].astype(float))
        body.shape(load_settings(settings_path())['shape'])
        work(CutStore(Tailor(mesh_, body.heads, body.names), basis), body, int(first))
        sys.exit()
    game = Game(store='--selftest' not in sys.argv)
    if '--selftest' in sys.argv:  # starts briefly, saves a picture and quits

        def done(task):
            game.win.saveScreenshot(Filename.fromOsSpecific(os.path.join(os.getcwd(), 'selftest.png')))
            print('SELFTEST OK', round(game.y, 1), 'm', game.win.gsg.getDriverRenderer())
            sys.exit()

        for i in range(1, len(OUTFITS)):
            game.settings['outfit'] = i
            game.wear_outfit()
            game.graphicsEngine.renderFrame()
        game.start_from_menu()
        game.keys['forward'] = 1
        game.taskMgr.doMethodLater(6, done, 'done')
    else:
        game.start_tailor()
    game.run()
