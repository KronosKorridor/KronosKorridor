"""Own levels: every level is a small JSON file that can be edited by hand and passed on to friends.
`Level` builds one in the corridor and watches over the run, `LevelEditor` changes it with the mouse.

    {"name": "First steps", "length": 80, "cannons": 1.0, "dark": false,
     "items": [{"kind": "bottom", "x": 0, "y": 14}, ...]}         x: metres to the right of the middle, y: metres from the start"""

import glob
import json
import math
import os
import re
import numpy as np
from direct.gui import DirectGuiGlobals as DGG
from direct.gui.DirectGui import DirectEntry
from panda3d.core import Point3, TextNode
from balls import HALF_WIDTH, Ball
from traps import RED, box

KINDS = [  # name in the file, button text, can be moved sideways, half size of the marker (m)
    ('bottom', 'Low lasers', False, (HALF_WIDTH, 0.3)),
    ('top', 'High lasers', False, (HALF_WIDTH, 0.3)),
    ('blink', 'Blinking lasers', False, (HALF_WIDTH, 0.3)),
    ('gate', 'Laser gap', True, (0.95, 0.3)),
    ('moving_gate', 'Moving laser gap', True, (0.95, 0.3)),
    ('hatch', 'Trapdoor', True, (0.98, 0.80)),
    ('good_plate', 'Green plate', True, (0.78, 0.55)),
    ('bad_plate', 'Red plate', True, (0.78, 0.55)),
    ('glue', 'Glue patch', True, (0.5, 0.5)),
    ('ball', 'Sticky ball', True, (0.3, 0.3)),
    ('light', 'Searchlight', False, (HALF_WIDTH, 0.8)),
    ('checkpoint', 'Checkpoint', False, (HALF_WIDTH, 0.2)),
]
KIND = {k: (text, sideways, size) for k, text, sideways, size in KINDS}
SHORTEST, LONGEST, MAX_ITEMS = 20, 400, 200


def clean(d):
    """Accept only what the game understands - files may come from somebody else"""
    number = lambda x, lo, hi, default: (
        min(hi, max(lo, float(x))) if isinstance(x, (int, float)) and math.isfinite(x) else default
    )
    d = d if isinstance(d, dict) else {}
    length = number(d.get('length'), SHORTEST, LONGEST, 80.0)
    items = d.get('items') if isinstance(d.get('items'), list) else []
    return dict(
        name=(re.sub(r'[^\w \-!?.,]', '', str(d.get('name', '')))[:24].strip() or 'Level'),
        length=length,
        cannons=number(d.get('cannons'), 0.0, 2.0, 1.0),
        dark=d.get('dark') is True,
        items=[
            dict(kind=q['kind'], x=round(number(q.get('x'), -3.3, 3.3, 0.0), 2), y=round(number(q.get('y'), 3, length - 2, 10.0), 2))
            for q in items
            if isinstance(q, dict) and q.get('kind') in KIND
        ][:MAX_ITEMS],
    )


class Level:
    """The level that is being played or edited"""

    def __init__(self, game, folder, examples):
        self.s, self.folder, self.examples = game, folder, examples
        self.done = False
        self.is_new_best = False
        self.index = 0
        self.times = {}
        try:
            t = json.load(open(self._times_path()))
            self.times = {str(k): float(v) for k, v in t.items()}
        except Exception:
            pass
        self.refresh()

    def _times_path(self):
        return os.path.join(os.path.dirname(self.folder), 'level_times.json')

    # ---- Files
    def refresh(self, path=None):
        """read the list of levels again and load the chosen one"""
        self.files = sorted(glob.glob(os.path.join(self.examples, '*.json'))) + sorted(
            glob.glob(os.path.join(self.folder, '*.json'))
        )
        if path in self.files:
            self.index = self.files.index(path)
        self.choose(0)

    def choose(self, step):
        if not self.files:
            self.path, self.data = None, clean({})
            return
        self.index = (self.index + step) % len(self.files)
        self.path = self.files[self.index]
        try:
            self.data = clean(json.load(open(self.path, encoding='utf-8')))
        except Exception:
            self.data = clean(dict(name='Unreadable file'))

    @property
    def is_example(self):
        return self.path is None or os.path.dirname(self.path) != self.folder

    def new(self):
        self.path, self.data = None, clean(dict(name=f'Level {len(glob.glob(os.path.join(self.folder, "*.json"))) + 1}'))

    def save(self):
        """an example or a new level gets a file of its own, everything else keeps its file"""
        path = self.path
        if self.is_example:
            stem = re.sub(r'\W+', '_', self.data['name']).strip('_').lower() or 'level'
            i, path = 1, os.path.join(self.folder, stem + '.json')
            while os.path.exists(path):
                i += 1
                path = os.path.join(self.folder, f'{stem}_{i}.json')
        try:
            os.makedirs(self.folder, exist_ok=True)
            self.data['items'].sort(key=lambda q: q['y'])
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, indent=1, ensure_ascii=False)
        except OSError:
            return False
        self.refresh(path)
        return True

    # ---- Building
    def build(self):
        """put everything into the corridor; the parts are the ones of the other modes"""
        s, d = self.s, self.data
        s.traps.reset()
        s.glue.reset()
        s.stealth.reset()
        s.glue.fixed = True
        s.balls.all_items = [b for b in s.balls.all_items if not b.wall_fixed and b.anchor is None]
        for q in d['items']:
            k, x, y = q['kind'], q['x'], q['y']
            if k == 'glue':
                s.glue.spot(x, y, 0.5)
            elif k == 'light':
                s.stealth.add_light(y)
            elif k == 'ball':
                wall = abs(x) > 2.9
                p = np.array([math.copysign(HALF_WIDTH - 0.07, x), y, 1.1] if wall else [x, y, 0.07])
                b = Ball(p, target=0.40, r=0.11)
                b.anchor = np.array([math.copysign(HALF_WIDTH, x), y, 1.1] if wall else [x, y, 0.0])
                s.balls.all_items.append(b)
            elif k != 'checkpoint':
                s.traps.add_trap(k, y, x)
        s.stealth.dark = 0.42 if d['dark'] else 0.75 if any(q['kind'] == 'light' for q in d['items']) else 1.0
        self.gates = sorted(q['y'] for q in d['items'] if q['kind'] == 'checkpoint') + [d['length']]
        s.gate_y = self.gates.pop(0)

    def reset(self):
        self.done = self.is_new_best = False
        if self.s.custom:
            self.build()

    def pass_gate(self):
        """True: this was the goal"""
        s = self.s
        if self.gates:
            s.gate_y = self.gates.pop(0)
            return False
        self.done = True
        s.gate_y = 1e9
        key = os.path.basename(self.path) if self.path else ''
        old = self.times.get(key)
        if key and (old is None or s.time < old):
            self.is_new_best = True
            self.times[key] = round(s.time, 2)
            try:
                json.dump(self.times, open(self._times_path(), 'w'))
            except OSError:
                pass
        return True

    def best(self):
        return self.times.get(os.path.basename(self.path)) if self.path else None

    def text(self):
        s = self.s
        t = int(s.duration if s.mode == 'end' else s.time)
        return (
            f'{max(0, int(self.data["length"] - s.y))} m',
            f'{self.data["name"]}   ·   {t // 60}:{t % 60:02d}'
            + (f'   ·   spotted {s.stealth.count}' if s.stealth.all_items else ''),
        )


class LevelEditor:
    """Look down into the corridor, choose a part on the left and click it onto the floor"""

    def __init__(self, game):
        self.s = game
        self.kind = 'bottom'
        self.y = 0.0
        self.here = ''
        self.steps = []
        self.changed = False
        self.marker = game.traps.add_mesh(
            game.render,
            [
                box(a, b, RED)
                for a, b in (
                    ((-1, -1, 0), (1, -0.94, 0.02)),
                    ((-1, 0.94, 0), (1, 1, 0.02)),
                    ((-1, -1, 0), (-0.97, 1, 0.02)),
                    ((0.97, -1, 0), (1, 1, 0.02)),
                )
            ],
            green=True,
            glow=3.0,
            mirrored=False,
        )
        self.marker.hide()

    # ---- Pages
    def build_pages(self, menu):
        """`levels` = choose a level, `editor` = the parts"""
        s, m = self.s, menu
        p = m._page('LEVELS')
        self.t_name = m.text(p, '', 0.455, 0.36, 0.048, TextNode.ACenter)
        self.t_info = m.text(p, '', 0.455, 0.305, 0.028, TextNode.ACenter, fg=(0.6, 0.75, 0.85, 1))
        m.button(p, '<', 0.125, 0.33, 0.08, 0.08, self.step, (-1,), 0.05)
        m.button(p, '>', 0.705, 0.33, 0.08, 0.08, self.step, (1,), 0.05)
        for i, (t, f, main) in enumerate(
            (('Play', s.start_level, True), ('Edit', self.open, False), ('New level', self.new, False), ('Back', s.open_modes, False))
        ):
            m.button(p, t, 0.125, 0.14 - i * 0.125, 0.66, 0.105, f, gr=0.044, color=m.ACCENT if main else m.IDLE)
        m.text(
            p,
            'Every level is a file. To share one, pass on\nthe file; to get one, put it into this folder:\n' + self.wrap(s.level.folder),
            0.125,
            -0.36,
            0.024,
            fg=(0.72, 0.8, 0.88, 1),
        )
        menu.levels_page = p
        p = m._page('LEVEL EDITOR', 0.86)
        self.entry = DirectEntry(
            parent=p,
            pos=(0.135, 0, 0.765),
            scale=0.036,
            width=17.8,
            entryFont=m.f,
            frameColor=(0.10, 0.16, 0.22, 1),
            text_fg=(1, 1, 1, 1),
            relief=DGG.FLAT,
            command=self.rename,
            focusOutCommand=self.rename,
            suppressKeys=True,
        )
        self.b_kind = {}
        for i, (k, t, _, _) in enumerate(KINDS):
            self.b_kind[k] = m.button(
                p, t, 0.125 + (i % 2) * 0.335, 0.665 - (i // 2) * 0.078, 0.325, 0.066, self.pick, (k,), 0.027
            )
        self.t_length = m.text(p, '', 0.125, 0.215, 0.031)
        self.r_length = m.slider(p, 0.125, 0.175, 0.66, SHORTEST, LONGEST, self.slide)
        self.t_cannons = m.text(p, '', 0.125, 0.115, 0.031)
        self.r_cannons = m.slider(p, 0.125, 0.075, 0.66, 0, 2, self.slide)
        self.b_dark = m.button(p, '', 0.125, -0.03, 0.66, 0.066, self.toggle_dark, gr=0.031)
        m.button(p, 'Undo', 0.125, -0.115, 0.325, 0.066, self.undo, gr=0.031)
        m.button(p, 'Clear', 0.46, -0.115, 0.325, 0.066, self.clear, gr=0.031)
        m.button(p, 'Try it', 0.125, -0.235, 0.66, 0.095, s.start_level, gr=0.042, color=m.ACCENT)
        m.button(p, 'Save', 0.125, -0.335, 0.66, 0.085, self.save, gr=0.038)
        m.button(p, 'Back', 0.125, -0.435, 0.66, 0.085, self.close, gr=0.038)
        self.t_state = m.text(p, '', 0.125, -0.50, 0.028, fg=(0.45, 1, 0.7, 1))
        m.text(
            p,
            'Left click: place   ·   Right click: remove\nW / S or mouse wheel: along the corridor',
            0.125,
            -0.56,
            0.026,
            fg=(0.72, 0.8, 0.88, 1),
        )
        menu.editor_page = p

    @staticmethod
    def wrap(path, n=44):
        return '\n'.join(path[i : i + n] for i in range(0, len(path), n))

    def refresh(self):
        s, l = self.s, self.s.level
        d, t = l.data, l.best()
        self.t_name.setText(d['name'])
        self.t_info.setText(
            f'{int(d["length"])} m   ·   {len(d["items"])} parts   ·   '
            + (f'Best {int(t) // 60}:{int(t) % 60:02d}' if t else 'not finished yet')
        )
        self.entry.enterText(d['name'])
        self.here = ''
        self.t_cannons.setText('Cannons:  ' + (f'{int(round(d["cannons"] * 100))} %' if d['cannons'] else 'off'))
        s.menu.put(self.r_length, d['length'])
        s.menu.put(self.r_cannons, d['cannons'])
        self.b_dark.set_text('Light:  ' + ('dim' if d['dark'] else 'bright'))
        for k, b in self.b_kind.items():
            s.menu.paint(b, s.menu.ACCENT if k == self.kind else s.menu.IDLE)

    # ---- Buttons
    def step(self, n):
        self.s.level.choose(n)
        self.refresh()

    def new(self):
        self.s.level.new()
        self.y = 0.0
        self.open()

    def pick(self, k):
        self.kind = k
        self.refresh()

    def rename(self, text=None):
        d = self.s.level.data
        name = clean(dict(name=self.entry.get()))['name']
        self.entry['focus'] = 0
        if name != d['name']:
            d['name'], self.changed = name, True

    def slide(self):
        d = self.s.level.data
        d['length'], d['cannons'] = round(float(self.r_length['value'])), round(float(self.r_cannons['value']) * 10) / 10
        d['items'] = [q for q in d['items'] if q['y'] <= d['length'] - 2]
        self.update_level()

    def toggle_dark(self):
        d = self.s.level.data
        d['dark'] = not d['dark']
        self.update_level()

    def undo(self):
        if self.steps:
            self.s.level.data['items'] = self.steps.pop()
            self.update_level()

    def clear(self):
        self.remember()
        self.s.level.data['items'] = []
        self.update_level()

    def save(self):
        self.rename()
        ok = self.s.level.save()
        self.changed = not ok
        self.t_state.setText('Saved' if ok else 'Could not be saved')
        self.refresh()

    def remember(self):
        self.steps = self.steps[-40:] + [[dict(q) for q in self.s.level.data['items']]]

    def update_level(self):
        self.changed = True
        self.t_state.setText('')
        self.s.level.build()
        self.refresh()

    # ---- Flow
    def open(self):
        s = self.s
        s._mode('custom')
        s.reset()
        s.mode = 'editor'
        s.cam_state = None
        self.steps = []
        self.t_state.setText('')
        s.menu.show_page('editor')
        self.refresh()

    def close(self):
        """back to the list; changes are kept"""
        if self.changed:
            self.save()
        self.marker.hide()
        self.s.open_main_menu()
        self.s.open_levels()

    def scroll(self, d):
        self.y = min(self.s.level.data['length'], max(0.0, self.y + d))

    def _pointer(self):
        """Point on the floor below the mouse pointer, snapped to 25 cm"""
        s = self.s
        m = s.mouseWatcherNode
        if m is None or not m.hasMouse() or m.isOverRegion():
            return None
        a, b = Point3(), Point3()
        s.camLens.extrude(m.getMouse(), a, b)
        a, b = s.render.getRelativePoint(s.cam, a), s.render.getRelativePoint(s.cam, b)
        if b.z >= a.z:
            return None
        p = a + (b - a) * (a.z / (a.z - b.z))
        length = s.level.data['length']
        if abs(p.x) > HALF_WIDTH + 0.3 or not 2.5 < p.y < length - 1.5:
            return None
        x = round(min(3.3, max(-3.3, p.x)) * 4) / 4 if KIND[self.kind][1] else 0.0
        return x, min(length - 2, max(3.0, round(p.y * 4) / 4)), p.x, p.y

    def click(self, right):
        p = self._pointer()
        if p is None:
            return
        items = self.s.level.data['items']
        if right:
            near = [
                (math.hypot(max(0.0, abs(q['x'] - p[2]) - KIND[q['kind']][2][0]), q['y'] - p[3]), i) for i, q in enumerate(items)
            ]
            if near and min(near)[0] < 1.0:
                self.remember()
                del items[min(near)[1]]
                self.update_level()
            return
        if len(items) >= MAX_ITEMS:
            self.t_state.setText('The level is full')
            return
        self.remember()
        items.append(dict(kind=self.kind, x=p[0], y=p[1]))
        self.update_level()

    def update(self, dt):
        s = self.s
        t = s.keys.get
        self.scroll(dt * (14 if t('sprint', 0) else 6) * (t('forward', 0) - t('back', 0)))
        s.x, s.y = 0.0, self.y
        s.traps.update(dt, False, False)
        s.stealth.update(dt, False, False)
        s.glue.update(dt, True, False)
        here = f'Length:  {int(s.level.data["length"])} m   ·   here:  {int(self.y)} m'
        if here != self.here:
            self.here = here
            self.t_length.setText(here)
        p = self._pointer()
        if p is None:
            self.marker.hide()
        else:
            a, b = KIND[self.kind][2]
            self.marker.show()
            self.marker.setPos(p[0], p[1], 0.012)
            self.marker.setScale(a, b, 1)

    def camera(self):
        """position and target: from below the ceiling diagonally down, the corridor right of the panel"""
        return np.array([-0.55, self.y - 3.6, 3.35]), np.array([-0.55, self.y + 1.6, 0.0])
