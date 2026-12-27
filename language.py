"""Display language. The program is written with English texts; German comes from this table.
Composed texts such as "38 m to the gate" are translated piece by piece. Every text remembers its original, so the language can be switched at any time.
"""

import functools, re
from direct.gui.DirectGui import DirectButton
from direct.gui.OnscreenText import OnscreenText
from texts_de import GERMAN

LANGUAGES = [('en', 'English'), ('de', 'Deutsch')]
_parts = re.compile(
    '|'.join(
        (r'(?<!\w)' if k[0].isalnum() else '') + re.escape(k) + (r'(?!\w)' if k[-1].isalnum() else '')
        for k in sorted(GERMAN, key=len, reverse=True)
    )
)
_now = 'en'
_all_labels = []
_pad = False
# hints for keyboard and mouse -> for the gamepad
PAD = [
    ('Enter: skip', 'D-pad left: skip'),
    (
        'WASD move   ·   Mouse look around\nShift sprint   ·   Space jump\nC slide   ·   P pause\nV first person / third person\nA - D alternating: tear balls off',
        'Left stick move   ·   Right stick look around\nX sprint   ·   A jump   ·   B slide\nRT shoot   ·   LT grappling hook   ·   Start pause\nY first person / third person\nLB - RB alternating: tear balls off',
    ),
    (
        'WASD fly   ·   E / Q up and down   ·   Wheel zoom   ·   Space pose   ·   Enter save picture   ·   T hide text   ·   P back',
        'Left stick fly   ·   RT / LT up and down   ·   D-pad zoom   ·   A pose   ·   X save picture   ·   Y hide text   ·   B back',
    ),
    (
        'Hold mouse button and drag: look around   ·   Mouse wheel: distance   ·   V: switch view',
        'Right stick: look around   ·   Y: change view   ·   Start: try again',
    ),
    (
        'Mouse: look around   ·   Enter: try again   ·   Esc: show mouse pointer   ·   V: switch view',
        'Right stick: look around   ·   Y: change view   ·   Start: try again',
    ),
    (
        'Click the picture or Esc: look around again   ·   V: switch view',
        'Right stick: look around   ·   Y: change view   ·   Start: try again',
    ),
]


@functools.lru_cache(1024)
def _to_german(t):
    """Whole text if the table has it, otherwise piece by piece; numbers get a decimal comma"""
    return GERMAN.get(t) or re.sub(r'(\d+)\.(\d) (c?m)\b', r'\1,\2 \3', _parts.sub(lambda m: GERMAN[m.group()], t))


def tr(t):
    if _pad:
        for a, b in PAD:
            t = t.replace(a, b)
    t = _to_german(t) if _now == 'de' else t
    return t.replace('A - D - A - D', 'LB - RB').replace('A - D', 'LB - RB') if _pad else t


def gamepad(active):
    """The hints show the gamepad buttons instead of the keys"""
    global _pad
    _pad = active
    for w in _all_labels:
        w.reset()


def set_language(code):
    """Switch the language: show all existing texts again"""
    global _now
    _now = code
    for w in _all_labels:
        w.reset()


class Label(OnscreenText):
    def __init__(self, text='', **k):
        OnscreenText.__init__(self, text=tr(text), **k)
        self.raw = text
        _all_labels.append(self)

    def setText(self, text):
        self.raw = text
        OnscreenText.setText(self, tr(text))

    def reset(self):
        self.setText(self.raw)


class Button(DirectButton):
    def __init__(self, text='', **k):
        self.raw = text
        DirectButton.__init__(self, text=tr(text), **k)
        self.initialiseoptions(Button)
        _all_labels.append(self)

    def reset(self):
        self.set_text(self.raw)

    def set_text(self, text):
        self.raw = text
        self['text'] = tr(text)
