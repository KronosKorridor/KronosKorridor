"""Main menu, outfit editor and settings."""

import colorsys, copy, json, math, os
from direct.gui import DirectGuiGlobals as DGG
from direct.gui.DirectGui import DirectFrame, DirectSlider
from panda3d.core import TextNode

from ball_types import DEFAULTS as TYPE_DEFAULTS
from language import LANGUAGES, Button, Label
from body_shape import SHAPE, NAMES, DEFAULTS
from outfits import SHEER_OUTFIT, MATERIAL, OUTFITS
from hairstyles import HAIRSTYLES
from maps import MAPS
from shoes import LEG_MATERIALS, SHOES, STOCKINGS, chosen, default_style

PANEL, IDLE, ACCENT = (0, 0.015, 0.03, 0.82), (0.07, 0.11, 0.16, 0.95), (0.10, 0.55, 0.38, 1)
brighter = lambda c: (c[0] + 0.05, c[1] + 0.07, c[2] + 0.09, c[3])
PALETTE = [
    '#26282c',
    '#5d626b',
    '#a9afb8',
    '#f1f3f6',
    '#7a1620',
    '#d3202c',
    '#ff6a1f',
    '#f3b61f',
    '#5f7d2a',
    '#1f9d55',
    '#0f7f86',
    '#25b7d8',
    '#1d4fc4',
    '#122a5c',
    '#5a2ca8',
    '#a04be0',
    '#e0479e',
    '#f4a3c4',
    '#6b4226',
    '#c69a6b',
]
SKIN = [
    ('Bright', (1.10, 1.08, 1.08)),
    ('Default', (1, 1, 1)),
    ('Tanned', (0.80, 0.68, 0.58)),
    ('Olive', (0.66, 0.55, 0.42)),
    ('Brown', (0.40, 0.28, 0.20)),
    ('Dark', (0.20, 0.13, 0.095)),
]
HAIR = [
    ('Default', (0.10, 0.05, 0.03, 0)),
    ('Black', (0.045, 0.045, 0.05, 1)),
    ('Brown', (0.16, 0.075, 0.035, 1)),
    ('Copper', (0.50, 0.13, 0.035, 1)),
    ('Blonde', (0.95, 0.62, 0.28, 1)),
    ('Platinum', (1.25, 1.15, 1.0, 1)),
    ('Blue', (0.04, 0.22, 0.75, 1)),
    ('Pink', (1.0, 0.12, 0.45, 1)),
]


def lin(hexa):
    return tuple(round((int(hexa[i : i + 2], 16) / 255) ** 2.2, 4) for i in (1, 3, 5))


def to_screen(c):
    return tuple(min(1, max(0, x)) ** (1 / 2.2) for x in c[:3]) + (1,)


# ball material: base colour, second colour (pattern and glow) and sliders from 0 to 1
PATTERNS = ['Smooth', 'Rings', 'Cells', 'Dots', 'Waves']
MATERIAL_SLIDERS = [
    ('gloss', 'Gloss'),
    ('roughness', 'Roughness'),
    ('metal', 'Metal'),
    ('transparency', 'Transparency'),
    ('iridescence', 'Iridescence'),
    ('glow', 'Glow'),
    ('detail', 'Pattern detail'),
]


def fabric(
    color=(0.010, 0.011, 0.015),
    light=(1.0, 0.05, 0.04),
    gloss=0.5,
    roughness=0.25,
    metal=0.0,
    transparency=0.0,
    iridescence=0.0,
    glow=0.0,
    pattern=0,
    detail=0.35,
):
    return dict(
        color=list(color),
        light=list(light),
        gloss=gloss,
        roughness=roughness,
        metal=metal,
        transparency=transparency,
        iridescence=iridescence,
        glow=glow,
        pattern=pattern,
        detail=detail,
    )


BALL_PRESETS = [
    ('Original', fabric()),
    ('Red latex', fabric((0.42, 0.008, 0.015), gloss=0.6, roughness=0.12)),
    ('Chrome', fabric((0.72, 0.76, 0.82), gloss=0.5, roughness=0.02, metal=1.0)),
    ('Glass', fabric((0.10, 0.28, 0.40), (0.3, 0.8, 1.0), 0.8, 0.02, transparency=0.9)),
    ('Soap bubble', fabric((0.05, 0.08, 0.12), (0.5, 0.8, 1.0), 0.7, 0.0, transparency=0.95, iridescence=1.0)),
    ('Neon', fabric((0.008, 0.009, 0.014), (0.02, 0.55, 1.0), 0.45, 0.2, glow=0.6, pattern=2)),
    ('Slime', fabric((0.06, 0.45, 0.10), (0.15, 1.0, 0.25), 0.75, 0.1, transparency=0.45, glow=0.12)),
    ('Matte', fabric((0.05, 0.055, 0.065), gloss=0.12, roughness=0.9)),
]


SANDBOX_DEFAULTS = dict(
    gravity=1.0, rate=1.0, speed=1.0, size=1.0, growth=1.0, pinning=True, mirror=False, width=7.2, length=9.0
)  # sandbox: everything at default, with a room size of its own
SANDBOX_SLIDERS = [
    ('gravity', 'Gravity', 0.1, 2.0),
    ('rate', 'Fire rate', 0.2, 5.0),
    ('speed', 'Shot speed', 0.5, 2.0),
    ('size', 'Ball size', 0.5, 1.6),
    ('growth', 'Growth', 0.2, 5.0),
]


ROOM = [
    ('width', 'Room width', 5.0, 30.0, 7.2),
    ('length', 'Room length', 5.0, 40.0, 9.0),
]  # in metres; the sandbox has values of its own in settings['sandbox']


DETAILS = (1.0, 0.8, 0.6)  # share of the window size in which the picture is calculated


def default_settings():
    return dict(
        shape={k: 0.0 for k in NAMES},
        oil=0.0,
        sheer=0.5,
        ball=fabric(),
        outfit=0,
        shoe=-1,
        stocking=-1,
        shoe_style=default_style(SHOES),
        stocking_style=default_style(STOCKINGS),
        skin=1,
        hair=0,
        hairstyle=0,
        style=[dict(colors=[list(f) for f in o['colors']], materials=list(o['materials'])) for o in OUTFITS],
        language='en',
        width=7.2,
        length=9.0,
        mouse=1.0,
        volume=0.7,
        hissing=0.4,
        reverb=0.6,
        ears=15.0,
        dissolve=True,
        endless=False,
        direct=True,
        stick_to_walls=False,
        magnet=False,
        ice=False,
        cannons=False,
        hook=False,
        see_through=True,
        own_barrel=True,
        glue=False,
        map='corridor',
        drones=False,
        slime=False,
        barrage=False,
        momentum=True,
        discharge=True,
        types=dict(TYPE_DEFAULTS),
        sandbox=dict(SANDBOX_DEFAULTS),
        headphones=True,
        mirror=True,
        detail=1.0,
        pov=False,
        sway=1.0,
        voice=0.8,
    )


def load_settings(path):
    """Saved settings; anything unknown or broken is replaced by the default."""
    w = default_settings()
    try:
        a = json.load(open(path, encoding='utf-8'))
        for k, n in (
            ('outfit', len(OUTFITS)),
            ('skin', len(SKIN)),
            ('hair', len(HAIR)),
            ('hairstyle', len(HAIRSTYLES)),
        ):
            if isinstance(a.get(k), int) and 0 <= a[k] < n:
                w[k] = a[k]
        for k, lo, hi in (
            *((k, lo, hi) for k, _, lo, hi, _ in ROOM),
            ('mouse', 0.2, 3.0),
            ('volume', 0.0, 1.0),
            ('sway', 0.0, 1.0),
            ('voice', 0.0, 1.0),
            ('hissing', 0.0, 1.0),
            ('reverb', 0.0, 1.0),
            ('oil', 0.0, 1.0),
            ('sheer', 0.0, 1.0),
            ('ears', 11.0, 21.0),
        ):
            if isinstance(a.get(k), (int, float)):
                w[k] = min(hi, max(lo, float(a[k])))
        q = a.get('shape')
        q = q if isinstance(q, dict) else {}
        for k in NAMES:
            if isinstance(q.get(k), (int, float)):
                w['shape'][k] = min(1.0, max(-1.0, float(q[k])))
        w['language'] = a.get('language') if a.get('language') in dict(LANGUAGES) else 'en'
        q = a.get('ball')
        q = q if isinstance(q, dict) else {}
        if q and not any(q.get(k) for k, _ in MATERIAL_SLIDERS) and not any(q.get('color', [1])):
            q = {}  # zeroed by mistake by older versions
        for k, _ in MATERIAL_SLIDERS:
            if isinstance(q.get(k), (int, float)):
                w['ball'][k] = min(1.0, max(0.0, float(q[k])))
        for k in ('color', 'light'):
            if isinstance(q.get(k), list) and len(q[k]) == 3:
                w['ball'][k] = [min(1.0, max(0.0, float(x))) for x in q[k]]
        if q.get('pattern') in range(len(PATTERNS)):
            w['ball']['pattern'] = int(q['pattern'])
        w['dissolve'] = bool(a.get('dissolve', True))
        w['endless'] = bool(a.get('endless', False))
        w['see_through'] = bool(a.get('see_through', True))
        w['glue'] = bool(a.get('glue', False))
        w['map'] = a.get('map') if a.get('map') in MAPS else 'corridor'
        w['direct'] = bool(a.get('direct', True))
        w['stick_to_walls'], w['magnet'], w['ice'], w['cannons'], w['hook'] = (
            bool(a.get(n, False)) for n in ('stick_to_walls', 'magnet', 'ice', 'cannons', 'hook')
        )
        w['drones'], w['slime'] = bool(a.get('drones', False)), bool(a.get('slime', False))
        w['own_barrel'] = bool(a.get('own_barrel', True))
        w['barrage'] = bool(a.get('barrage', False))
        w['momentum'], w['discharge'] = bool(a.get('momentum', True)), bool(a.get('discharge', True))
        q = a.get('types')
        q = q if isinstance(q, dict) else {}
        for k, x in TYPE_DEFAULTS.items():
            if isinstance(x, bool):
                w['types'][k] = bool(q.get(k, x))
            elif q.get(k) in range(4):
                w['types'][k] = int(q[k])
        w['headphones'] = bool(a.get('headphones', True))
        w['detail'] = a.get('detail') if a.get('detail') in DETAILS else 1.0
        w['mirror'], w['pov'] = bool(a.get('mirror', True)), bool(a.get('pov', False))
        q = a.get('sandbox')
        q = q if isinstance(q, dict) else {}
        w['sandbox']['pinning'] = bool(q.get('pinning', True))
        w['sandbox']['mirror'] = bool(q.get('mirror', False))
        for k, _, lo, hi in SANDBOX_SLIDERS + [r[:4] for r in ROOM]:
            if isinstance(q.get(k), (int, float)):
                w['sandbox'][k] = min(hi, max(lo, float(q[k])))
        for k, l in (('shoe', SHOES), ('stocking', STOCKINGS)):
            if isinstance(a.get(k), int) and -1 <= a[k] < len(l):
                w[k] = a[k]
            q = a.get(k + '_style')
            q = (
                {b.get('title'): b for b in q if isinstance(b, dict)} if isinstance(q, list) else {}
            )  # matched by name: new models do not shift anything
            for s, o in zip(w[k + '_style'], l):
                b = q.get(o['title']) or {}
                for i, (f, m) in enumerate(zip(b.get('colors', [])[:4], b.get('materials', [])[:4])):
                    if len(f) == 3 and m in LEG_MATERIALS:
                        s['colors'][i] = [min(1.0, max(0.0, float(x))) for x in f]
                        s['materials'][i] = m
        for s, b in zip(w['style'], a.get('style', [])):
            for i in range(4):
                f, m = b['colors'][i], b['materials'][i]
                if len(f) == 3 and m in MATERIAL:
                    s['colors'][i] = [min(1.0, max(0.0, float(x))) for x in f]
                    s['materials'][i] = m
    except Exception:
        pass
    return w


class Menu:
    IDLE, ACCENT = IDLE, ACCENT
    def __init__(self, game, font):
        self.s, self.f, self.zone, self.locked = game, font, 0, False
        self.operate = []  # all buttons and sliders, for the gamepad
        self.types_page = self._types_page()
        self.rules_page, self.sandbox_page, self.shape_page, self.modes_page, self.shoe_page = (
            self._rules_page(),
            self._sandbox_page(),
            self._shape_page(),
            self._mode_page(),
            self._shoe_page(),
        )
        self.main, self.outfit_page, self.ball, self.sound_page, self.options, self.pause, self.end = (
            self._main_page(),
            self._outfit_page(),
            self._ball_page(),
            self._sound_page(),
            self._settings_page(),
            self._pause_page(),
            self._end_page(),
        )
        game.editor.build_pages(self)
        self.show_page(None)

    # ---- Building blocks
    def text(self, p, t, x, y, gr=0.036, al=TextNode.ALeft, fg=(1, 1, 1, 0.92)):
        return Label(text=t, parent=p, pos=(x, y), scale=gr, align=al, font=self.f, fg=fg, mayChange=True)

    def button(self, p, t, x, y, b, h, action, arg=(), gr=0.034, color=IDLE):
        k = Button(
            parent=p,
            text=t,
            text_font=self.f,
            text_scale=gr,
            text_fg=(1, 1, 1, 0.95),
            text_pos=(b / 2, h / 2 - gr * 0.32),
            frameSize=(0, b, 0, h),
            pos=(x, 0, y),
            relief=DGG.FLAT,
            frameColor=color,
            command=action,
            extraArgs=list(arg),
            clickSound=None,
            rolloverSound=None,
        )
        self.paint(k, color)
        k.main = color == ACCENT
        self.operate.append(k)
        return k

    @staticmethod
    def paint(k, c):
        k['frameColor'] = (c, c, brighter(c), c)

    def slider(self, p, x, y, b, lo, hi, action):
        def color_dragged():
            # Panda also reports values that were set and the initial value, and one frame late: only real changes count, otherwise unused sliders overwrite what was saved
            if abs(r['value'] - r.wanted) > 1e-4:
                r.wanted = float(r['value'])
                action()

        r = DirectSlider(
            parent=p,
            range=(lo, hi),
            value=lo,
            pageSize=(hi - lo) / 20,
            frameSize=(0, b, -0.008, 0.008),
            pos=(x, 0, y),
            relief=DGG.FLAT,
            frameColor=(0.2, 0.26, 0.33, 1),
            thumb_relief=DGG.FLAT,
            thumb_frameSize=(-0.012, 0.012, -0.022, 0.022),
            thumb_frameColor=(0.9, 0.95, 1, 1),
        )
        r.wanted = float(lo)
        r['command'] = color_dragged
        self.operate.append(r)
        return r

    @staticmethod
    def put(r, x):
        r.wanted = float(x)
        r['value'] = x

    def show_page(self, what):
        if getattr(self, 'is_open', None) == 'shape' and what != 'shape':
            self.s.shape_ready()
        for n in (
            'shoe_page',
            'shape_page',
            'modes_page',
            'levels_page',
            'editor_page',
            'main',
            'outfit_page',
            'ball',
            'options',
            'sound_page',
            'rules_page',
            'types_page',
            'sandbox_page',
            'pause',
            'end',
        ):
            getattr(self, n).show() if n in (what, f'{what}_page') else getattr(self, n).hide()
        self.is_open = what
        if what == 'pause':
            self.b_pause_sandbox.show() if self.s.sandbox else self.b_pause_sandbox.hide()
        if what == 'end':
            self.hint()
        if what == 'outfit_page':
            self.refresh()
        if what == 'shoe':
            self.refresh_shoes()
        if what == 'ball':
            self.refresh_ball()
        if what == 'modes':
            self.refresh_modes()

    # ---- Main menu
    def _main_page(self):
        p = DirectFrame(parent=self.s.a2dLeftCenter, frameSize=(0, 0.98, -2, 2), frameColor=(0, 0.012, 0.025, 0.62))
        s = self.s
        self.text(p, 'KRONOS', 0.12, 0.52, 0.15)
        self.text(p, 'CORRIDOR', 0.125, 0.41, 0.083, fg=(1, 0.32, 0.22, 1))
        for i, (t, f, c) in enumerate(
            (
                ('Play', lambda: s.menu.show_page('modes'), ACCENT),
                ('Game Rules', lambda: s.open_page('rules'), IDLE),
                ('Character & Outfit', s.open_outfit_editor, IDLE),
                ('Balls', s.open_ball_editor, IDLE),
                ('Settings', s.open_settings, IDLE),
                ('Quit', s.quit_game, IDLE),
            )
        ):
            self.button(p, t, 0.125, 0.21 - i * 0.125, 0.66, 0.105, f, gr=0.044, color=c)
        self.text(
            p,
            'WASD move   ·   Mouse look around\nShift sprint   ·   Space jump\nC slide   ·   P pause\nV first person / third person\nA - D alternating: tear balls off',
            0.125,
            -0.56,
            0.0295,
            fg=(0.72, 0.8, 0.88, 1),
        )
        return p

    # ---- Mode selection: one button per mode, a one-line description and the best score
    MODES = [
        ('Corridor', 'corridor', 'Run as far as you can, follow the green arrows', 'corridor', 'm'),
        ('Blackout', 'blackout', 'The corridor in the dark, with only a flashlight', 'blackout', 'm'),
        ('Stealth', 'stealth', 'Freeze as soon as a searchlight hits you', 'stealth', 'm'),
        ('Trap Course', 'trap_course', 'Jump, slide, dodge the traps', 'trap_course', 'm'),
        ('Rescue Mission', 'rescue', 'Run to her, free her with A - D, escort her to the gate', 'rescue', 'Rescued'),
        ('Chamber', 'chamber', 'Hold out as long as you can', 'chamber', 't'),
        ('The Trap Awakens', 'awakening', 'Silence, then one eye after another opens', 'awakening', 't'),
        ('Mirror Chamber', 'mirror', 'Balls bounce, reflections everywhere', 'mirror', 't'),
        ('Shrinking Chamber', 'shrinking', 'The walls close in. Tearing balls off stops them', 'shrinking', 't'),
        ('Escape Room', 'escape', 'Switches need balls on your body as weight', 'escape', 'rooms'),
        ('Hunt', 'hunt', 'You are a wall cannon, she dodges', 'hunt', 'rounds'),
        ('Tag', 'tag', 'You against her: throw balls until one is stuck', 'tag', 'rounds'),
        ('Defence', 'defence', 'Shoot down balls and cannons', 'defence', 'pts'),
        ('Sandbox', 'open_page', 'Adjust everything freely', None, ''),
        ('Levels', 'open_levels', 'Build your own levels and play them', None, ''),
    ]

    def _mode_page(self):
        p = DirectFrame(parent=self.s.a2dLeftCenter, frameSize=(0, 1.72, -2, 2), frameColor=PANEL, state=DGG.NORMAL)
        s = self.s
        self.text(p, 'PLAY', 0.125, 0.74, 0.065)
        self.t_mode = {}
        for i, (name, start_from_menu, what, k, _) in enumerate(self.MODES):
            x, y = 0.125 + (i % 2) * 0.79, 0.60 - (i // 2) * 0.160
            self.button(
                p,
                name,
                x,
                y,
                0.70,
                0.076,
                s.open_levels if name == 'Levels' else getattr(s, 'start_' + start_from_menu) if k else lambda: s.open_page('sandbox'),
                gr=0.038,
                color=ACCENT,
            )
            self.text(p, what, x, y - 0.028, 0.0235, fg=(0.72, 0.8, 0.88, 1))
            self.t_mode[name] = self.text(p, '', x, y - 0.056, 0.0235, fg=(0.45, 0.85, 0.75, 1))
        self.button(p, 'Back', 0.125, -0.72, 0.70, 0.095, s.open_main_menu, gr=0.040)
        self.button(p, '<', 0.915, -0.72, 0.09, 0.095, self.next_map, (-1,), 0.045)
        self.button(p, '>', 1.525, -0.72, 0.09, 0.095, self.next_map, (1,), 0.045)
        self.t_map = self.text(p, '', 1.265, -0.685, 0.036, TextNode.ACenter)
        return p

    def next_map(self, step):
        """surroundings for all modes; the picture behind the menu shows them straight away"""
        names = list(MAPS)
        self.s.settings['map'] = names[(names.index(self.s.settings['map']) + step) % len(names)]
        self.s.use_map()
        self.refresh_modes()

    def refresh_modes(self):
        self.t_map.setText('Map:  ' + MAPS[self.s.settings['map']][0])
        for name, _, _, k, kind in self.MODES:
            if k:
                t = self.s.best_scores[k]
                self.t_mode[name].setText(
                    'Best   '
                    + (
                        f'{int(t) // 60}:{int(t) % 60:02d}'
                        if kind == 't'
                        else f'{int(t)} m' if kind == 'm' else f'{int(t)} {kind}'
                    )
                )

    # ---- Body shape
    def _shape_page(self):
        p = self._page('BODY')
        self.r_shape, self.t_shape = {}, {}
        y, limb_of = 0.46, None
        for i, (n, _) in enumerate(DEFAULTS):
            self.button(
                p, n, 0.125 + (i % 2) * 0.335, 0.415 - (i // 2) * 0.072, 0.325, 0.062, self.preset_shape, (i,), 0.029
            )
        y = 0.295
        for k, n, g in SHAPE:
            if g != limb_of:
                self.text(p, g, 0.125, y, 0.029, fg=(0.6, 0.75, 0.85, 1))
                y -= 0.050
                limb_of = g
            self.text(p, n, 0.125, y, 0.028)
            self.r_shape[k] = self.slider(p, 0.40, y + 0.009, 0.385, -1, 1, lambda k=k: self.shape_slider_dragged(k))
            y -= 0.056
        self.text(p, 'Skin', 0.125, y, 0.029, fg=(0.6, 0.75, 0.85, 1))
        y -= 0.050
        self.text(p, 'Oil', 0.125, y, 0.028)
        self.r_oil = self.slider(p, 0.40, y + 0.009, 0.385, 0, 1, self.oil_slider_dragged)
        y -= 0.056
        self.button(p, 'Done', 0.125, y - 0.075, 0.66, 0.085, self.show_page, ('outfit_page',), 0.040, color=ACCENT)
        self.text(
            p,
            'Drag to rotate (360°), mouse wheel zooms.\nClothes and balls adapt.',
            0.125,
            y - 0.125,
            0.026,
            fg=(0.72, 0.8, 0.88, 1),
        )
        self.sync_shape_sliders()
        return p

    def sync_shape_sliders(self):
        for k, r in self.r_shape.items():
            self.put(r, self.s.settings['shape'][k])
        self.put(self.r_oil, self.s.settings['oil'])

    def oil_slider_dragged(self):
        x = round(float(self.r_oil['value']), 2)
        self.s.settings['oil'] = 0.0 if x < 0.02 else x
        self.s.show_shape()

    def shape_slider_dragged(self, k):
        x = round(float(self.r_shape[k]['value']), 2)
        self.s.settings['shape'][k] = 0.0 if abs(x) < 0.04 else x
        self.s.show_shape()

    def preset_shape(self, i):
        self.s.settings['shape'] = {**{k: 0.0 for k in NAMES}, **DEFAULTS[i][1]}
        self.sync_shape_sliders()
        self.s.show_shape()

    def _page(self, title, top=0.52):
        p = DirectFrame(parent=self.s.a2dLeftCenter, frameSize=(0, 0.98, -2, 2), frameColor=PANEL, state=DGG.NORMAL)
        self.text(p, title, 0.125, top, 0.065)
        return p

    def _rules_page(self):
        p = self._page('GAME RULES', 0.86)
        s = self.s
        self.text(p, 'Apply to all modes', 0.125, 0.805, 0.030, fg=(0.6, 0.75, 0.85, 1))
        for i, (k, t) in enumerate(
            (
                ('dissolve', 'Chamber and sandbox only'),
                ('endless', 'Balls that are not stuck to her'),
                ('direct', 'In the corridor only if sticking there is on'),
                ('stick_to_walls', 'Balls on her stick to walls, floor and other balls'),
                ('cannons', 'What the balls are fired from'),
                ('hook', 'Hold right mouse button or F: pull in, tear free'),
                ('drones', 'Two drones follow her and shoot'),
                ('slime', 'Balls leave slime that slows her down'),
                ('glue', 'Whatever touches them gets stuck: struggle with A - D'),
                ('own_barrel', 'What you see of your own cannon (also with V)'),
                ('barrage', 'Chambers: hole after hole fires, run ahead of the wave'),
                ('momentum', 'E in full run: throws up to three balls off, then she stumbles'),
                ('discharge', 'X, once per round: charges when you dodge, hard balls stay'),
            )
        ):
            y = 0.645 - i * 0.0745
            self.b_rule[k] = self.button(p, '', 0.125, y, 0.66, 0.047, self.toggle_rule, (k,), 0.029)
            self.text(p, t, 0.125, y - 0.019, 0.0195, fg=(0.6, 0.75, 0.85, 1))
        self.button(p, 'Ball types ...', 0.125, 0.722, 0.66, 0.060, lambda: s.open_page('types'), gr=0.034, color=ACCENT)
        self.t_room, self.r_room = {}, {}
        self.room_sliders(p, 'rules', -0.33, 0.095, 0.033)
        self.button(p, 'Default room size', 0.125, -0.60, 0.66, 0.075, self.reset_room, gr=0.032)
        self.button(p, 'Back', 0.125, -0.725, 0.66, 0.10, s.go_back, gr=0.044, color=ACCENT)
        self.sync_room_sliders()
        return p

    # ---- Ball types: which special balls occur and how often
    OFTEN = ('off', 'rare', 'normal', 'often')
    FAST = ('off', 'slow', 'normal', 'fast')
    TYPES = (
        ('late', 'Late fuses', 'Land small, swell up all at once after a few seconds'),
        ('mother', 'Mother balls', 'Burst into many small ones when they hit'),
        ('decoy', 'Decoys', 'Lie still and glow: touch one and all cannons aim at you'),
        ('twins', 'Twins', 'Two balls with a tough strand that wraps around you'),
        ('tie', 'Strand ties arms and legs', 'Off: it only slows you down. On: tear off one of the twins to get free'),
        ('harden', 'Hardening', 'Soft at first, harder and harder to tear off'),
        ('merge', 'Merging', 'Balls that touch slowly grow into one'),
        ('awakening', 'Awakening', 'All kinds, one phase at a time - or only what is chosen here'),
    )

    def _types_page(self):
        p = self._page('BALL TYPES', 0.72)
        self.text(p, 'Apply to all modes', 0.125, 0.665, 0.030, fg=(0.6, 0.75, 0.85, 1))
        self.b_rule, self.b_type = {}, {}
        rows = (
            ('ice', 'The floor turns slippery where they land'),
            ('magnet', 'They attract each other, even from walls and floor'),
            *((k, t) for k, _, t in self.TYPES),
        )
        for i, (k, t) in enumerate(rows):
            y = 0.575 - i * 0.097
            simple = k in ('ice', 'magnet')
            b = self.button(p, '', 0.125, y, 0.66, 0.062, self.toggle_rule if simple else self.next_type, (k,), 0.034)
            (self.b_rule if simple else self.b_type)[k] = b
            self.text(p, t, 0.125, y - 0.026, 0.0215, fg=(0.6, 0.75, 0.85, 1))
        self.button(p, 'Everything on', 0.125, -0.415, 0.32, 0.075, self.all_types, (True,), 0.032)
        self.button(p, 'Classic', 0.465, -0.415, 0.32, 0.075, self.all_types, (False,), 0.032)
        self.button(p, 'Back', 0.125, -0.54, 0.66, 0.10, lambda: self.s.open_page('rules'), gr=0.044, color=ACCENT)
        return p

    def next_type(self, k):
        w = self.s.settings['types']
        w[k] = not w[k] if isinstance(TYPE_DEFAULTS[k], bool) else (w[k] + 1) % 4
        self.refresh_values()

    def all_types(self, on):
        w = self.s.settings
        for k, x in TYPE_DEFAULTS.items():
            if k not in ('awakening', 'tie') or k == 'tie' and not on:
                w['types'][k] = x if not on else True if isinstance(x, bool) else 2
        w['ice'] = w['magnet'] = on
        self.refresh_values()

    def room_sliders(self, p, side, y, start, gr):
        for i, (k, _, lo, hi, _) in enumerate(ROOM):
            self.t_room[side, k] = self.text(p, '', 0.125, y - i * start, gr)
            self.r_room[side, k] = self.slider(
                p, 0.125, y - i * start - 0.046, 0.66, lo, hi, lambda k=k, r=(side, k): self.room(k, r)
            )

    def sync_room_sliders(self):
        for (side, k), r in self.r_room.items():
            self.put(r, self.room_choice(side)[k])

    def room_choice(self, side):
        return self.s.settings['sandbox'] if side == 'sandbox' else self.s.settings

    def room(self, k, r):
        self.room_choice(r[0])[k] = round(float(self.r_room[r]['value']) * 5) / 5
        self.refresh_values()  # in steps of 20 cm

    def reset_room(self):
        for k, _, _, _, x in ROOM:
            self.s.settings[k] = x
        self.sync_room_sliders()
        self.refresh_values()

    def toggle_rule(self, k):
        self.s.settings[k] = not self.s.settings[k]
        self.refresh_values()

    def _sandbox_page(self):
        p = self._page('SANDBOX')
        s = self.s
        self.t_sandbox, self.r_sandbox = {}, {}
        for i, (k, _, lo, hi) in enumerate(SANDBOX_SLIDERS):
            y = 0.43 - i * 0.087
            self.t_sandbox[k] = self.text(p, '', 0.125, y, 0.031)
            self.r_sandbox[k] = self.slider(p, 0.125, y - 0.040, 0.66, lo, hi, lambda k=k: self.sandbox(k))
        self.room_sliders(p, 'sandbox', -0.005, 0.087, 0.031)
        self.b_sandbox_mirrors = self.button(p, '', 0.125, -0.235, 0.66, 0.075, self.toggle_sandbox_mirrors, gr=0.032)
        self.b_pinning = self.button(p, '', 0.125, -0.32, 0.66, 0.075, self.toggle_pinning, gr=0.032)
        self.button(p, 'Reset to normal', 0.125, -0.405, 0.66, 0.075, self.reset_sandbox, gr=0.032)
        self.b_sandbox_start = self.button(
            p, 'Start', 0.125, -0.53, 0.66, 0.10, s.start_sandbox, gr=0.044, color=ACCENT
        )
        self.button(p, 'Back', 0.125, -0.625, 0.66, 0.085, s.go_back, gr=0.038)
        self.sync_sandbox_sliders()
        self.sync_room_sliders()
        return p

    def sync_sandbox_sliders(self):
        old, self.locked = self.locked, True
        for k, *_ in SANDBOX_SLIDERS:
            self.put(self.r_sandbox[k], self.s.settings['sandbox'][k])
        self.locked = old

    def sandbox(self, k):
        if not self.locked:
            self.s.settings['sandbox'][k] = round(float(self.r_sandbox[k]['value']), 2)
            self.refresh_values()

    def toggle_pinning(self):
        self.s.settings['sandbox']['pinning'] = not self.s.settings['sandbox']['pinning']
        self.refresh_values()

    def reset_sandbox(self):
        self.s.settings['sandbox'] = dict(SANDBOX_DEFAULTS)
        self.sync_sandbox_sliders()
        self.sync_room_sliders()
        self.refresh_values()
        self.apply_sandbox_mirrors()

    def toggle_sandbox_mirrors(self):
        self.s.settings['sandbox']['mirror'] = not self.s.settings['sandbox']['mirror']
        self.apply_sandbox_mirrors()
        self.refresh_values()

    def apply_sandbox_mirrors(self):
        """also takes effect in a running sandbox round"""
        if self.s.mode == 'pause' and self.s.sandbox:
            self.s.mirrored = self.s.settings['sandbox']['mirror']

    # ---- Editor
    def _outfit_page(self):
        p = DirectFrame(parent=self.s.a2dLeftCenter, frameSize=(0, 1.22, -2, 2), frameColor=PANEL, state=DGG.NORMAL)
        s = self.s
        X = 0.06
        B = 1.10
        self.text(p, 'CHARACTER & OUTFIT', X, 0.905, 0.039)
        self.button(p, 'Body ...', X + 0.87, 0.895, 0.232, 0.070, self.show_page, ('shape',), 0.029, color=ACCENT)
        self.button(
            p, 'Shoes & Stockings', X + 0.53, 0.895, 0.330, 0.070, self.show_page, ('shoe',), 0.029, color=ACCENT
        )
        self.b_outfit = [
            self.button(
                p,
                o['name'],
                X + (i % 5) * 0.222,
                0.820 - (i // 5) * 0.0495,
                0.214,
                0.044,
                self.pick_outfit,
                (i,),
                0.0205,
            )
            for i, o in enumerate(OUTFITS)
        ]
        self.text(p, 'Area', X, 0.645, 0.031, fg=(0.6, 0.75, 0.85, 1))
        self.b_zone = [
            self.button(p, '', X + (i % 2) * 0.555, 0.555 - (i // 2) * 0.076, 0.545, 0.066, self.pick_zone, (i,), 0.031)
            for i in range(3)
        ]
        self.text(p, 'Color', X, 0.42, 0.031, fg=(0.6, 0.75, 0.85, 1))
        self.b_color = [
            self.button(
                p,
                '',
                X + (i % 10) * 0.111,
                0.315 - (i // 10) * 0.092,
                0.101,
                0.08,
                self.color,
                (lin(h),),
                color=to_screen(lin(h)),
            )
            for i, h in enumerate(PALETTE)
        ]
        self.r = []
        for i, n in enumerate(('Hue', 'Saturation', 'Brightness')):
            self.text(p, n, X, 0.160 - i * 0.058, 0.028)
            self.r.append(self.slider(p, X + 0.24, 0.169 - i * 0.058, 0.68, 0, 1, self.color_dragged))
        self.swatch = DirectFrame(
            parent=p, frameSize=(0, 0.13, -0.14, 0), pos=(X + 0.97, 0, 0.19), frameColor=(1, 1, 1, 1)
        )
        self.text(p, 'Material', X, -0.045, 0.031, fg=(0.6, 0.75, 0.85, 1))
        self.b_material = {
            m: self.button(
                p, m, X + (i % 7) * 0.159, -0.135 - (i // 7) * 0.076, 0.151, 0.066, self.material, (m,), 0.022
            )
            for i, m in enumerate(MATERIAL)
        }
        self.text(p, 'Skin', X, -0.285, 0.031, fg=(0.6, 0.75, 0.85, 1))
        self.b_skin = [
            self.button(
                p,
                '',
                X + i * 0.111,
                -0.385,
                0.101,
                0.075,
                self.body,
                ('skin', i),
                color=to_screen([a * b for a, b in zip((0.62, 0.40, 0.30), c)]),
            )
            for i, (_, c) in enumerate(SKIN)
        ]
        self.text(p, 'Hair', X, -0.445, 0.031, fg=(0.6, 0.75, 0.85, 1))
        self.b_hair = [
            self.button(p, '', X + i * 0.111, -0.545, 0.101, 0.075, self.body, ('hair', i), color=to_screen(c))
            for i, (_, c) in enumerate(HAIR)
        ]
        self.text(p, 'Hairstyle', X + 0.70, -0.285, 0.031, fg=(0.6, 0.75, 0.85, 1))
        self.button(p, '<', X + 0.69, -0.385, 0.055, 0.075, self.hairstyle, (-1,))
        self.button(p, '>', X + 1.045, -0.385, 0.055, 0.075, self.hairstyle, (1,))
        self.k_hairstyle = self.button(p, '', X + 0.75, -0.385, 0.29, 0.075, self.hairstyle, (1,), 0.027)
        self.t_wait = Label(
            text='Sewing the outfit ...',
            parent=self.s.aspect2d,
            pos=(0.45, -0.86),
            scale=0.045,
            font=self.f,
            fg=(0.45, 1, 0.65, 1),
            mayChange=True,
        )
        self.t_wait.hide()
        self.t_through = self.text(p, 'Sheer sides', X, -0.645, 0.029, fg=(0.6, 0.75, 0.85, 1))
        self.r_through = self.slider(p, X + 0.36, -0.636, 0.74, 0, 1, self.transparent)
        self.mark_skin, self.mark_hair, self.mark_color = (
            DirectFrame(parent=p, frameSize=(0, 0.101, 0, 0.008), frameColor=(0.3, 1, 0.65, 1)) for _ in range(3)
        )
        self.button(p, 'Reset outfit', X, -0.70, 0.50, 0.085, self.go_back, gr=0.034)
        self.button(p, 'Done', X + 0.52, -0.70, 0.58, 0.085, s.open_main_menu, gr=0.040, color=ACCENT)
        self.text(
            p,
            'Drag to rotate (360°), mouse wheel zooms.\nA / D also rotates.',
            X,
            -0.79,
            0.029,
            fg=(0.72, 0.8, 0.88, 1),
        )
        return p

    # ---- Shoes and stockings: a page of their own, independent of the outfit
    def _shoe_page(self):
        p = DirectFrame(parent=self.s.a2dLeftCenter, frameSize=(0, 1.22, -2, 2), frameColor=PANEL, state=DGG.NORMAL)
        s = self.s
        X = 0.06
        grey = (0.6, 0.75, 0.85, 1)
        self.sz, self.sw = 0, 'shoe'
        self.text(p, 'SHOES & STOCKINGS', X, 0.905, 0.055)
        self.k_shoe_what = {
            k: self.button(p, n, X + i * 0.555, 0.800, 0.545, 0.070, self.shoe_tab, (k,), 0.034)
            for i, (k, n) in enumerate((('shoe', 'Shoes'), ('stocking', 'Stockings')))
        }
        self.k_shoe_match = self.button(p, 'Match the outfit', X, 0.725, 1.10, 0.060, self.pick_shoe, (-1,), 0.030)
        self.k_shoe_model = {
            k: [
                self.button(
                    p,
                    o['title'],
                    X + (i % 5) * 0.222,
                    0.661 - (i // 5) * 0.0475,
                    0.214,
                    0.042,
                    self.pick_shoe,
                    (i,),
                    0.0195,
                )
                for i, o in enumerate(l)
            ]
            for k, l in (('shoe', SHOES), ('stocking', STOCKINGS))
        }
        self.text(p, 'Area', X, 0.375, 0.031, fg=grey)
        self.k_shoe_zone = [
            self.button(
                p, '', X + (i % 2) * 0.555, 0.290 - (i // 2) * 0.068, 0.545, 0.060, self.pick_shoe_zone, (i,), 0.029
            )
            for i in range(4)
        ]
        self.text(p, 'Color', X, 0.165, 0.031, fg=grey)
        for i, h in enumerate(PALETTE):
            self.button(
                p,
                '',
                X + (i % 10) * 0.111,
                0.065 - (i // 10) * 0.088,
                0.101,
                0.077,
                self.pick_shoe_color,
                (lin(h),),
                color=to_screen(lin(h)),
            )
        self.sr = []
        for i, n in enumerate(('Hue', 'Saturation', 'Brightness')):
            self.text(p, n, X, -0.085 - i * 0.058, 0.028)
            self.sr.append(self.slider(p, X + 0.24, -0.076 - i * 0.058, 0.68, 0, 1, self.shoe_color_dragged))
        self.s_sample = DirectFrame(
            parent=p, frameSize=(0, 0.13, -0.14, 0), pos=(X + 0.97, 0, -0.055), frameColor=(1, 1, 1, 1)
        )
        self.text(p, 'Material', X, -0.275, 0.031, fg=grey)
        self.k_shoe_material = {
            m: self.button(
                p, m, X + (i % 7) * 0.159, -0.360 - (i // 7) * 0.070, 0.151, 0.061, self.pick_shoe_material, (m,), 0.022
            )
            for i, m in enumerate(LEG_MATERIALS)
        }
        self.button(p, 'Reset', X, -0.62, 0.50, 0.085, self.reset_shoes, gr=0.034)
        self.button(p, 'Done', X + 0.52, -0.62, 0.58, 0.085, self.show_page, ('outfit_page',), 0.040, color=ACCENT)
        self.text(
            p,
            'Shoes and stockings apply to every outfit.\nDrag to turn the figure (360°), wheel to zoom.',
            X,
            -0.70,
            0.029,
            fg=(0.72, 0.8, 0.88, 1),
        )
        return p

    def current_shoe_style(self):
        return chosen(self.s.settings, self.s.settings['outfit'], self.sw)

    def refresh_shoes(self, slider=True):
        w = self.s.settings
        index, style = self.current_shoe_style()
        l = SHOES if self.sw == 'shoe' else STOCKINGS
        o = l[index]
        if not o['zones'][self.sz]:
            self.sz = 0
        for k, q in self.k_shoe_what.items():
            self.paint(q, ACCENT if k == self.sw else IDLE)
        self.paint(self.k_shoe_match, ACCENT if w[self.sw] < 0 else IDLE)
        for k, m in self.k_shoe_model.items():
            for i, q in enumerate(m):
                (q.show() if k == self.sw else q.hide())
                self.paint(q, ACCENT if i == w[k] else brighter(IDLE) if i == index else IDLE)
        for i, q in enumerate(self.k_shoe_zone):
            n = o['zones'][i]
            q.show() if n else q.hide()
            q.set_text(n or '')
            self.paint(q, ACCENT if i == self.sz else IDLE)
        for m, q in self.k_shoe_material.items():
            self.paint(q, ACCENT if m == style['materials'][self.sz] and index else IDLE)
        c = style['colors'][self.sz]
        self.s_sample['frameColor'] = to_screen(c)
        if slider:
            self.locked = True
            for r, x in zip(self.sr, colorsys.rgb_to_hsv(*to_screen(c)[:3])):
                self.put(r, x)
            self.locked = False

    def shoe_tab(self, k):
        self.sw = k
        self.sz = 0
        self.refresh_shoes()

    def pick_shoe(self, i):
        self.s.settings[self.sw] = i
        self.sz = 0
        self.s.apply_colors()
        self.refresh_shoes()

    def pick_shoe_zone(self, i):
        self.sz = i
        self.refresh_shoes()

    def own_shoe_style(self):
        """Changing the colour also selects the displayed model for good"""
        w = self.s.settings
        index, style = self.current_shoe_style()
        if w[self.sw] < 0:
            w[self.sw + '_style'][index] = copy.deepcopy(style)
            w[self.sw] = index
        return w[self.sw + '_style'][index] if index else None

    def pick_shoe_color(self, c, slider=True):
        q = self.own_shoe_style()
        if q:
            q['colors'][self.sz] = list(c)
            self.s.apply_colors()
        self.refresh_shoes(slider)

    def pick_shoe_material(self, m):
        q = self.own_shoe_style()
        if q:
            q['materials'][self.sz] = m
            self.s.apply_colors()
        self.refresh_shoes()

    def shoe_color_dragged(self):
        if self.locked or len(getattr(self, 'sr', ())) < 3:
            return
        self.pick_shoe_color([x**2.2 for x in colorsys.hsv_to_rgb(*[r['value'] for r in self.sr])], False)

    def reset_shoes(self):
        index, _ = self.current_shoe_style()
        self.s.settings[self.sw + '_style'][index] = default_style(SHOES if self.sw == 'shoe' else STOCKINGS)[index]
        self.s.apply_colors()
        self.refresh_shoes()

    @property
    def style(self):
        return self.s.settings['style'][self.s.settings['outfit']]

    def refresh(self, slider=True):
        w = self.s.settings
        o = OUTFITS[w['outfit']]
        self.zone = self.zone if self.zone < 3 and o['zones'][self.zone] else 0
        c = self.style['colors'][self.zone]
        for i, k in enumerate(self.b_outfit):
            self.paint(k, ACCENT if i == w['outfit'] else IDLE)
        for i, k in enumerate(self.b_zone):
            n = o['zones'][i]
            k.show() if n else k.hide()
            k.set_text(n or '')
            self.paint(k, ACCENT if i == self.zone else IDLE)
        for m, k in self.b_material.items():
            self.paint(k, ACCENT if m == self.style['materials'][self.zone] else IDLE)
        self.mark_skin.setPos(0.06 + w['skin'] * 0.111, 0, -0.397)
        self.mark_hair.setPos(0.06 + w['hair'] * 0.111, 0, -0.557)
        self.k_hairstyle.set_text(HAIRSTYLES[w['hairstyle']][0])
        t = [i for i, h in enumerate(PALETTE) if max(abs(a - b) for a, b in zip(lin(h), c)) < 0.002]
        self.mark_color.show() if t else self.mark_color.hide()
        if t:
            self.mark_color.setPos(0.06 + (t[0] % 10) * 0.111, 0, 0.303 - (t[0] // 10) * 0.092)
        self.swatch['frameColor'] = to_screen(c)
        da = w['outfit'] == SHEER_OUTFIT
        [q.show() if da else q.hide() for q in (self.t_through, self.r_through)]
        self.put(self.r_through, w['sheer'])
        if slider:
            self.locked = True
            for r, x in zip(self.r, colorsys.rgb_to_hsv(*to_screen(c)[:3])):
                self.put(r, x)
            self.locked = False

    def pick_outfit(self, i):
        self.s.settings['outfit'] = i
        self.zone = self.zone if OUTFITS[i]['zones'][self.zone] else 0
        self.s.wear_outfit()
        self.refresh()

    def pick_zone(self, i):
        self.zone = i
        self.refresh()

    def color(self, c):
        self.style['colors'][self.zone] = list(c)
        self.s.apply_colors()
        self.refresh()

    def material(self, m):
        self.style['materials'][self.zone] = m
        self.s.apply_colors()
        self.refresh()

    def hairstyle(self, r):
        self.body('hairstyle', (self.s.settings['hairstyle'] + r) % len(HAIRSTYLES))

    def body(self, what, i):
        self.s.settings[what] = i
        self.s.apply_colors()
        self.refresh()

    def color_dragged(self):
        if self.locked or len(getattr(self, 'r', ())) < 3:
            return
        self.style['colors'][self.zone] = [x**2.2 for x in colorsys.hsv_to_rgb(*[r['value'] for r in self.r])]
        self.s.apply_colors()
        self.refresh(False)

    def transparent(self):
        self.s.settings['sheer'] = float(self.r_through['value'])
        self.s.apply_colors()

    def wait(self, active):
        self.t_wait.show() if active else self.t_wait.hide()

    def go_back(self):
        i = self.s.settings['outfit']
        self.s.settings['style'][i] = default_settings()['style'][i]
        self.s.apply_colors()
        self.refresh()

    # ---- Ball editor
    def _ball_page(self):
        p = DirectFrame(parent=self.s.a2dLeftCenter, frameSize=(0, 1.22, -2, 2), frameColor=PANEL, state=DGG.NORMAL)
        s = self.s
        X = 0.06
        grey = (0.6, 0.75, 0.85, 1)
        self.second_color = 0
        self.kr = []
        self.text(p, 'BALLS', X, 0.905, 0.055)
        self.b_preset = [
            self.button(
                p, n, X + (i % 4) * 0.2775, 0.80 - (i // 4) * 0.076, 0.2675, 0.066, self.pick_preset, (i,), 0.030
            )
            for i, (n, _) in enumerate(BALL_PRESETS)
        ]
        self.b_ball_zone = [
            self.button(p, n, X + i * 0.555, 0.615, 0.545, 0.066, self.pick_ball_zone, (i,), 0.031)
            for i, n in enumerate(('Base color', 'Pattern & Glow'))
        ]
        for i, h in enumerate(PALETTE):
            self.button(
                p,
                '',
                X + (i % 10) * 0.111,
                0.515 - (i // 10) * 0.092,
                0.101,
                0.08,
                self.pick_ball_color,
                (lin(h),),
                color=to_screen(lin(h)),
            )
        self.ball_color_sliders = []
        for i, n in enumerate(('Hue', 'Saturation', 'Brightness')):
            self.text(p, n, X, 0.355 - i * 0.058, 0.028)
            self.ball_color_sliders.append(
                self.slider(p, X + 0.24, 0.364 - i * 0.058, 0.68, 0, 1, self.ball_color_dragged)
            )
        self.ball_swatch = DirectFrame(
            parent=p, frameSize=(0, 0.13, -0.14, 0), pos=(X + 0.97, 0, 0.385), frameColor=(1, 1, 1, 1)
        )
        self.text(p, 'Pattern', X, 0.165, 0.031, fg=grey)
        self.b_ball_pattern = [
            self.button(p, n, X + i * 0.222, 0.075, 0.212, 0.066, self.pick_ball_pattern, (i,), 0.030)
            for i, n in enumerate(PATTERNS)
        ]
        self.material_labels = []
        for i, (_, n) in enumerate(MATERIAL_SLIDERS):
            self.material_labels.append(self.text(p, n, X, 0.005 - i * 0.066, 0.029))
            self.kr.append(self.slider(p, X + 0.46, 0.014 - i * 0.066, 0.64, 0, 1, self.ball_slider_dragged))
        self.button(p, 'Reset', X, -0.58, 0.50, 0.085, self.pick_preset, (0,), 0.034)
        self.button(p, 'Done', X + 0.52, -0.58, 0.58, 0.085, s.open_main_menu, gr=0.040, color=ACCENT)
        self.text(
            p,
            'Drag to rotate the view, mouse wheel zooms.\nApplies to all modes.',
            X,
            -0.67,
            0.029,
            fg=(0.72, 0.8, 0.88, 1),
        )
        return p

    @property
    def ball_color_field(self):
        return ('color', 'light')[self.second_color]

    def refresh_ball(self, slider=True):
        w = self.s.settings['ball']
        c = w[self.ball_color_field]
        self.s.apply_ball_material()
        for k, (_, v) in zip(self.b_preset, BALL_PRESETS):
            self.paint(k, ACCENT if v == w else IDLE)
        for i, k in enumerate(self.b_ball_zone):
            self.paint(k, ACCENT if i == self.second_color else IDLE)
        for i, k in enumerate(self.b_ball_pattern):
            self.paint(k, ACCENT if i == w['pattern'] else IDLE)
        for t, (k, n) in zip(self.material_labels, MATERIAL_SLIDERS):
            t.setText(f'{n}   {w[k] * 100:.0f} %')
        self.ball_swatch['frameColor'] = to_screen(c)
        if slider:
            self.locked = True
            for r, x in zip(self.ball_color_sliders, colorsys.rgb_to_hsv(*to_screen(c)[:3])):
                self.put(r, x)
            for r, (k, _) in zip(self.kr, MATERIAL_SLIDERS):
                self.put(r, w[k])
            self.locked = False

    def pick_preset(self, i):
        self.s.settings['ball'] = copy.deepcopy(BALL_PRESETS[i][1])
        self.refresh_ball()

    def pick_ball_zone(self, i):
        self.second_color = i
        self.refresh_ball()

    def pick_ball_color(self, c):
        self.s.settings['ball'][self.ball_color_field] = list(c)
        self.refresh_ball()

    def pick_ball_pattern(self, i):
        self.s.settings['ball']['pattern'] = i
        self.refresh_ball()

    def ball_color_dragged(self):
        if self.locked or len(getattr(self, 'ball_color_sliders', ())) < 3:
            return
        self.s.settings['ball'][self.ball_color_field] = [
            x**2.2 for x in colorsys.hsv_to_rgb(*[r['value'] for r in self.ball_color_sliders])
        ]
        self.refresh_ball(False)

    def ball_slider_dragged(self):
        if self.locked or len(getattr(self, 'kr', ())) < len(MATERIAL_SLIDERS):
            return
        for r, (k, _) in zip(self.kr, MATERIAL_SLIDERS):
            self.s.settings['ball'][k] = round(float(r['value']), 3)
        self.refresh_ball(False)

    # ---- Settings, pause, end
    def _sound_page(self):
        p = DirectFrame(parent=self.s.a2dLeftCenter, frameSize=(0, 0.98, -2, 2), frameColor=PANEL, state=DGG.NORMAL)
        s = self.s
        self.text(p, 'SOUND', 0.125, 0.52, 0.065)
        self.t_volume = self.text(p, '', 0.125, 0.390, 0.036)
        self.r_volume = self.slider(p, 0.125, 0.335, 0.66, 0, 1.0, self.volume)
        self.t_voice = self.text(p, '', 0.125, 0.250, 0.036)
        self.r_voice = self.slider(p, 0.125, 0.195, 0.66, 0, 1.0, self.voice)
        self.t_hiss = self.text(p, '', 0.125, 0.110, 0.036)
        self.r_hiss = self.slider(p, 0.125, 0.055, 0.66, 0, 1.0, self.hissing)
        self.t_ears = self.text(p, '', 0.125, -0.030, 0.036)
        self.r_ears = self.slider(p, 0.125, -0.085, 0.66, 11, 21, self.ears)
        self.locked = True
        self.put(self.r_volume, s.settings['volume'])
        self.put(self.r_voice, s.settings['voice'])
        self.put(self.r_hiss, s.settings['hissing'])
        self.put(self.r_ears, s.settings['ears'])
        self.t_reverb = self.text(p, '', 0.125, -0.170, 0.036)
        self.r_reverb = self.slider(p, 0.125, -0.225, 0.66, 0, 1.0, self.reverb)
        self.put(self.r_reverb, s.settings['reverb'])
        self.locked = False
        self.b_sound = self.button(p, '', 0.125, -0.36, 0.66, 0.085, self.sound, gr=0.034)
        self.t_sound = self.text(p, '', 0.125, -0.405, 0.028, fg=(1, 0.75, 0.4, 1))
        self.button(p, 'Back', 0.125, -0.56, 0.66, 0.10, s.open_settings, gr=0.044, color=ACCENT)
        return p

    def _settings_page(self):
        p = DirectFrame(parent=self.s.a2dLeftCenter, frameSize=(0, 0.98, -2, 2), frameColor=PANEL, state=DGG.NORMAL)
        s = self.s
        self.text(p, 'SETTINGS', 0.125, 0.52, 0.065)
        self.t_mouse = self.text(p, '', 0.125, 0.390, 0.036)
        self.r_mouse = self.slider(p, 0.125, 0.335, 0.66, 0.2, 3.0, self.mouse)
        self.t_sway = self.text(p, '', 0.125, 0.250, 0.036)
        self.r_sway = self.slider(p, 0.125, 0.195, 0.66, 0, 1.0, self.sway)
        self.locked = True
        self.put(self.r_mouse, s.settings['mouse'])
        self.put(self.r_sway, s.settings['sway'])
        self.locked = False
        self.button(p, 'Sound ...', 0.125, 0.06, 0.66, 0.085, s.open_sound, gr=0.038)
        self.b_reflections = self.button(p, '', 0.125, -0.045, 0.66, 0.085, s.toggle_reflections, gr=0.038)
        self.b_view = self.button(p, '', 0.125, -0.15, 0.66, 0.085, s.toggle_view, gr=0.038)
        self.button(p, 'Fullscreen on/off', 0.125, -0.255, 0.66, 0.085, s.toggle_fullscreen, gr=0.038)
        self.b_language = self.button(p, '', 0.125, -0.36, 0.66, 0.085, s.toggle_language, gr=0.038)
        self.b_detail = self.button(p, '', 0.125, -0.465, 0.66, 0.085, s.toggle_detail, gr=0.038)
        self.button(p, 'Back', 0.125, -0.60, 0.66, 0.10, s.open_main_menu, gr=0.044, color=ACCENT)
        self.refresh_values()
        return p

    def refresh_values(self):
        w = self.s.settings
        self.t_mouse.setText(f"Mouse sensitivity   {w['mouse']:.1f}")
        self.t_volume.setText(f"Volume   {w['volume'] * 100:.0f} %")
        self.t_voice.setText(f"Runner voice   {w['voice'] * 100:.0f} %")
        self.t_reverb.setText(f"Room reverb   {w['reverb'] * 100:.0f} %")
        self.t_hiss.setText(f"Ball hiss   {w['hissing'] * 100:.0f} %")
        self.b_sound.set_text('Sound:  ' + ('Headphones (3D)' if w['headphones'] else 'Speakers'))
        self.t_sound.setText(
            ''
            if (w['headphones'], round(w['ears'], 1)) == self.s.sound_at_start
            else 'Sound & ear distance: after a restart'
        )
        self.t_ears.setText(f"Ear distance (3D sound)   {w['ears']:.1f} cm")
        for k, t, active, off in (
            ('dissolve', 'Chamber balls', 'dissolve', 'stay'),
            ('endless', 'Loose balls', 'grow endlessly', 'grow normally'),
            ('direct', 'Giant balls', 'stick to them directly', 'small ball in between'),
            ('stick_to_walls', 'Sticking in the corridor', 'like in the chamber', 'off'),
            ('magnet', 'Magnetic balls', 'active', 'off'),
            ('ice', 'Ice balls', 'active', 'off'),
            ('cannons', 'Guns', 'swivelling cannons', 'holes in the wall'),
            ('hook', 'Grappling hook', 'active', 'off'),
            ('drones', 'Drones', 'active', 'off'),
            ('slime', 'Slime trails', 'active', 'off'),
            ('glue', 'Glue traps', 'active', 'off'),
            ('own_barrel', 'Barrel in the hunt', 'visible', 'not shown'),
            ('barrage', 'Barrage', 'now and then', 'off'),
            ('momentum', 'Tear off in full run', 'active', 'off'),
            ('discharge', 'Emergency discharge', 'active', 'off'),
        ):
            self.b_rule[k].set_text(f'{t}:  ' + (active if w[k] else off))
            self.paint(self.b_rule[k], ACCENT if w[k] and k != 'dissolve' else IDLE)
        for k, t, _ in self.TYPES:
            x = w['types'][k]
            if k == 'awakening':
                word = 'all kinds' if x else 'as chosen here'
            elif k in ('merge', 'tie'):
                word = 'active' if x else 'off'
            else:
                word = (self.FAST if k == 'harden' else self.OFTEN)[x]
            self.b_type[k].set_text(f'{t}:  {word}')
            self.paint(self.b_type[k], ACCENT if x and k != 'awakening' else IDLE)
        for k, t, *_ in SANDBOX_SLIDERS:
            self.t_sandbox[k].setText(f"{t}   {w['sandbox'][k] * 100:.0f} %")
        later_note = '   from the next round' if getattr(self.s, 'mode', '') == 'pause' and self.s.chamber else ''
        for (side, k), t in self.t_room.items():
            w_ = self.room_choice(side)
            hier = later_note and (side == 'sandbox') == self.s.sandbox
            now = dict(width=self.s.half_width * 2, length=self.s.half_length * 2) if hier else w_
            name = next(q[1] for q in ROOM if q[0] == k)
            t.setText(f'{name}   {w_[k]:.1f} m' + (later_note if abs(w_[k] - now[k]) > 0.01 else ''))
        self.b_sandbox_mirrors.set_text('Walls:  ' + ('Mirror Chamber' if w['sandbox']['mirror'] else 'normal chamber'))
        self.b_pinning.set_text('Fully stuck:  ' + ('round ends' if w['sandbox']['pinning'] else 'keep playing'))
        self.b_sandbox_start.set_text('Continue' if getattr(self.s, 'mode', '') == 'pause' else 'Start')
        self.b_language.set_text('Language:  ' + dict(LANGUAGES)[w['language']])
        self.t_sway.setText(f"Jiggle   {w['sway'] * 100:.0f} %")
        self.b_reflections.set_text('Reflections:  ' + ('on' if w['mirror'] else 'off'))
        self.b_detail.set_text('Picture:  ' + {1.0: 'fine', 0.8: 'faster', 0.6: 'fastest'}[w['detail']])
        self.b_view.set_text('View:  ' + ('First person' if w['pov'] else 'Third person'))

    def mouse(self):
        if not self.locked:
            self.s.settings['mouse'] = float(self.r_mouse['value'])
            self.refresh_values()

    def volume(self):
        if not self.locked:
            self.s.settings['volume'] = float(self.r_volume['value'])
            self.s.apply_volume()
            self.refresh_values()

    def voice(self):
        if not self.locked:
            self.s.settings['voice'] = float(self.r_voice['value'])
            self.refresh_values()

    def ears(self):
        if not self.locked:
            self.s.settings['ears'] = round(float(self.r_ears['value']), 1)
            self.refresh_values()

    def sound(self):
        self.s.settings['headphones'] = not self.s.settings['headphones']
        self.refresh_values()

    def reverb(self):
        if not self.locked:
            self.s.settings['reverb'] = float(self.r_reverb['value'])
            self.refresh_values()

    def hissing(self):
        if not self.locked:
            self.s.settings['hissing'] = float(self.r_hiss['value'])
            self.refresh_values()

    def sway(self):
        if not self.locked:
            self.s.settings['sway'] = float(self.r_sway['value'])
            self.refresh_values()

    def _pause_page(self):
        p = DirectFrame(parent=self.s.aspect2d, frameSize=(-0.45, 0.45, -0.62, 0.36), frameColor=PANEL)
        s = self.s
        self.text(p, 'PAUSED', 0, 0.22, 0.085, TextNode.ACenter)
        for i, (t, f, c) in enumerate(
            (
                ('Continue', s.pause, ACCENT),
                ('Photo mode', s.open_photo_mode, IDLE),
                ('Game Rules', lambda: s.open_page('rules'), IDLE),
                ('Main menu', s.open_main_menu, IDLE),
                ('Quit', s.quit_game, IDLE),
            )
        ):
            self.button(p, t, -0.33, 0.05 - i * 0.125, 0.66, 0.10, f, gr=0.044, color=c)
        self.b_pause_sandbox = self.button(
            p, 'Sandbox sliders', -0.33, -0.565, 0.66, 0.08, lambda: s.open_page('sandbox'), gr=0.036
        )
        return p

    def _end_page(self):
        p = DirectFrame(parent=self.s.aspect2d, frameColor=(0, 0, 0, 0))
        self.button(p, 'Try again', -0.46, -0.945, 0.44, 0.09, self.s.start_from_menu, gr=0.040, color=ACCENT)
        self.button(p, 'Main menu', 0.02, -0.945, 0.44, 0.09, self.s.open_main_menu, gr=0.040)
        self.t_end = self.text(p, '', 0, -0.80, 0.030, al=TextNode.ACenter, fg=(0.72, 0.8, 0.88, 1))
        return p

    def hint(self):
        self.t_end.setText(
            'Hold mouse button and drag: look around   ·   Mouse wheel: distance   ·   V: switch view'
            if not self.s.pov
            else (
                'Click the picture or Esc: look around again   ·   V: switch view'
                if self.s.pointer
                else 'Mouse: look around   ·   Enter: try again   ·   Esc: show mouse pointer   ·   V: switch view'
            )
        )
