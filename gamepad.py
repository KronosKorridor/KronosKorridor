"""Xbox controllers and other gamepads: running, looking around and all actions, plus the menus with the D-pad or left stick.
Plugging it in is enough, even while the game is running. As soon as the gamepad is touched, the hints show its buttons; with mouse or keyboard they show their keys again.
"""

import numpy as np
from direct.gui.DirectGui import DirectSlider
from panda3d.core import GamepadButton, InputDevice, LineSegs, Point3, TransparencyAttrib
import language

A = InputDevice.Axis
GRAVITY = GamepadButton
AXES = dict(
    lx=(A.left_x,),
    ly=(A.left_y,),
    rx=(A.right_x,),
    ry=(A.right_y,),
    lt=(A.left_trigger, A.brake),
    rt=(A.right_trigger, A.accelerator),
)
BUTTONS = dict(
    a=(GRAVITY.face_a(), GRAVITY.face_1()),
    b=(GRAVITY.face_b(), GRAVITY.face_2()),
    x=(GRAVITY.face_x(),),
    y=(GRAVITY.face_y(),),
    lb=(GRAVITY.lshoulder(),),
    rb=(GRAVITY.rshoulder(),),
    lt=(GRAVITY.ltrigger(),),
    rt=(GRAVITY.rtrigger(),),
    start=(GRAVITY.start(),),
    ls=(GRAVITY.lstick(),),
    rs=(GRAVITY.rstick(),),
    rise=(GRAVITY.dpad_up(), GRAVITY.hat_up()),
    down=(GRAVITY.dpad_down(), GRAVITY.hat_down()),
    left=(GRAVITY.dpad_left(), GRAVITY.hat_left()),
    right=(GRAVITY.dpad_right(), GRAVITY.hat_right()),
)
DIRECTION = dict(rise=(0, 1), down=(0, -1), left=(-1, 0), right=(1, 0))
DEAD = 0.20  # a stick may be this far from the centre without anything happening


class Gamepad:
    def __init__(self, game):
        self.s = game
        self.device = None
        self.find_widget = 0.0
        self.wrong_way = None
        self.enabled = False
        self.rests = True
        self.previous = set()
        self.held = {}
        self.shot = self.hook = self.sprint = False
        self.focus = self.side = None
        self.waiting = 0.0
        self.latest = None
        self.mouse = None
        self.humming = 0.0
        self.old_hit = 0.0
        l = LineSegs()
        l.setThickness(2.5)
        l.setColor(0.45, 1, 0.75, 1)
        l.moveTo(0, 0, 0)
        [l.drawTo(x, 0, z) for x, z in ((1, 0), (1, 1), (0, 1), (0, 0))]
        self.frame = game.aspect2d.attachNewNode(l.create())
        self.frame.setBin('gui-popup', 10)
        self.frame.setTransparency(TransparencyAttrib.MAlpha)
        self.frame.hide()

    # ---- Reading the device
    def _read(self, dt):
        """Axes (-1..1) and pressed buttons; None without a gamepad. fake = simulated device for tests"""
        if self.wrong_way is not None:
            return dict(dict.fromkeys(AXES, 0.0), **self.wrong_way[0]), set(self.wrong_way[1])
        if self.device is None or not self.device.connected:
            self.device = None
            self.find_widget -= dt
            if self.find_widget > 0:
                return None
            self.find_widget = 1.0
            g = self.s.devices.getDevices(InputDevice.DeviceClass.gamepad)
            if not len(g):
                return None
            self.device = g[0]
        d = self.device
        w, k = {}, set()
        for n, q in AXES.items():
            z = [d.findAxis(i) for i in q]
            w[n] = next((float(a.value) for a in z if a), 0.0)
        for n, q in BUTTONS.items():
            if any(b and b.pressed for b in (d.findButton(i) for i in q)):
                k.add(n)
        return w, k

    @staticmethod
    def _stick(x, y):
        """dead zone in the middle, then evenly up to 1"""
        v = np.array([x, y], float)
        l = float(np.hypot(*v))
        return v * 0.0 if l < DEAD else v / l * min(1.0, (l - DEAD) / (0.96 - DEAD))

    def _hold(self, n, w):
        """Press key n that far; only what the gamepad itself has pressed is released"""
        if w > 0:
            self.s.keys[n] = self.held[n] = w
        elif self.held.pop(n, 0):
            self.s.keys[n] = 0

    def release_all(self):
        for n in list(self.held):
            self._hold(n, 0)
        self.shot = self.hook = False
        self._hum(0.0)

    def _hum(self, w):
        if abs(w - self.humming) > 0.03 or w == 0 and self.humming:
            self.humming = w
            self.device is not None and self.device.setVibration(w * 0.55, w * 0.35)

    def _alternate(self, active):
        if active != self.enabled:
            self.enabled = active
            language.gamepad(active)
            self.s.menu.hint()
            self.s.mode == 'photo' and self.s.photo.texts()

    # ---- Every frame
    def update(self, dt):
        s = self.s
        q = self._read(dt)
        if q is None or self.wrong_way is None and not s.win.getProperties().getForeground():
            self.release_all()
            self.frame.hide()
            self.previous = set()
            if q is None:
                self._alternate(False)
            return
        w, k = q
        k = k | {n for n in ('lt', 'rt') if w[n] > 0.35}
        new = k - self.previous
        self.previous = k
        L, R = self._stick(w['lx'], w['ly']), self._stick(w['rx'], w['ry'])
        m = s.mouseWatcherNode
        mouse = (m.getMouseX(), m.getMouseY()) if m is not None and m.hasMouse() else None
        if k or L.any() or R.any():
            self._alternate(True)
        elif (
            self.enabled
            and s.mode not in ('running', 'photo')
            and mouse
            and self.mouse
            and abs(mouse[0] - self.mouse[0]) + abs(mouse[1] - self.mouse[1]) > 0.02
        ):
            self._alternate(False)
        self.mouse = mouse
        if not self.enabled:
            self.frame.hide()
            return
        if R.any():
            r = R * np.abs(R) ** 0.6 * dt * s.settings['mouse']
            if s.mode == 'outfit_page':
                s.editor_view[0] -= r[0] * 2.6
                s.editor_view[2] = min(1.55, max(0.15, s.editor_view[2] + r[1] * 0.8))
            elif s.mode in ('running', 'photo', 'end'):
                s.look_around(r[0] * 2.9, -r[1] * 2.0)
        playing = s.mode in ('running', 'photo')
        if playing:
            self.frame.hide()
            self.focus = None
            self._game(k, new, L)
        else:
            self.release_all()
            self._build_menus(k, new, L, dt)
        t = s.hits
        if t > self.old_hit + 0.2 and s.mode == 'running':
            self._hum(min(1.0, t))
        elif self.humming:
            self._hum(max(0.0, self.humming - dt * 3.5) if self.humming > 0.1 else 0.0)
        self.old_hit = t

    def _game(self, k, new, L):
        s = self.s
        photo = s.mode == 'photo'
        l = float(np.hypot(*L))
        for n, w in (('right', L[0]), ('left', -L[0]), ('forward', L[1]), ('back', -L[1])):
            self._hold(n, max(0.0, float(w)))
        if 'ls' in new:
            self.sprint = not self.sprint
        if l < 0.5:
            self.sprint = False
        self._hold('sprint', float(self.sprint or 'x' in k and not photo))
        self._hold('walk', float(0 < l < 0.55))
        if photo:
            self._hold('rise', float('rt' in k))
            self._hold('down', float('lt' in k))
            self.shot = self.hook = False
            if 'a' in new:
                s.jump()
            if 'x' in new:
                s.photo.save()
            if 'y' in new:
                s.photo.toggle_hints()
            if new & {'b', 'start'}:
                s.pause()
                return
        else:
            self.shot, self.hook = 'rt' in k, 'lt' in k
            if 'a' in new:
                s.jump()
            if 'b' in new:
                s.slide()
            if 'y' in new:
                s.toggle_view()
            if 'rs' in new:
                s.toggle_see_through()
            if s.hunting and new & {'lb', 'rb'} and s.mode == 'running':
                s.hunt.change_cannon()
            if 'left' in new:
                s.trap.skip() if s.awakening and s.time < 26 else s.types.rip()
            if 'right' in new:
                s.types.discharge()
            for t, n in (('lb', 'left'), ('rb', 'right')):
                if t in new:
                    s.tap(n)
            if 'start' in new:
                s.pause()
                return
        for n, d in (('rise', -0.3), ('down', 0.3)):
            if n in new:
                s.zoom_by(d)

    # ---- Menus
    def _place(self, w):
        x0, x1, z0, z1 = w['frameSize']
        a, b = (self.s.aspect2d.getRelativePoint(w, Point3(x, 0, z)) for x, z in ((x0, z0), (x1, z1)))
        return np.array([(a[0] + b[0]) / 2, (a[2] + b[2]) / 2]), a, b

    def visible(self):
        return [w for w in self.s.menu.operate if not w.isHidden()]

    def _build_menus(self, k, new, L, dt):
        s, m = self.s, self.s.menu
        da = self.visible()
        if not da or s.mode == 'end' and s.board.isHidden():
            self.frame.hide()
            return
        if self.focus not in da or self.side != m.is_open:
            self.side = m.is_open
            self.focus = next((w for w in da if getattr(w, 'main', False)), da[0])
        r = next((n for n in DIRECTION if n in k), None) or (
            None
            if np.hypot(*L) < 0.5
            else ('right' if L[0] > 0 else 'left') if abs(L[0]) > abs(L[1]) else 'rise' if L[1] > 0 else 'down'
        )
        self.waiting -= dt
        f = self.focus
        if r and (r != self.latest or self.waiting <= 0):
            slider = isinstance(f, DirectSlider) and r in ('left', 'right')
            self.waiting = 0.35 if r != self.latest else 0.05 if slider else 0.13
            if slider:
                lo, hi = f['range']
                f['value'] = min(hi, max(lo, f['value'] + (hi - lo) * (0.025 if r == 'right' else -0.025)))
            else:
                self.focus = f = self._neighbour(da, f, np.array(DIRECTION[r], float))
        self.latest = r
        if s.mode == 'outfit_page' and k & {'lt', 'rt'}:
            s.zoom_by((0.6 if 'lt' in k else -0.6) * dt)
        if 'a' in new and not isinstance(f, DirectSlider):
            f['command'](*f['extraArgs'])
        elif 'start' in new and s.mode in ('pause', 'end'):
            s._enter()
        elif 'y' in new and s.mode == 'end':
            s.toggle_view()
        elif 'b' in new:
            z = next((w for w in da if getattr(w, 'raw', '') in ('Back', 'Done')), None)
            if z is not None:
                z['command'](*z['extraArgs'])
            elif s.mode == 'pause':
                s.pause()
        if s.mode in ('running', 'photo') or self.focus.isHidden():
            self.frame.hide()
            return
        _, a, b = self._place(self.focus)
        e = 0.008
        self.frame.setPos(a[0] - e, 0, a[2] - e)
        self.frame.setScale(b[0] - a[0] + 2 * e, 1, b[2] - a[2] + 2 * e)
        self.frame.show()

    def _neighbour(self, da, f, d):
        """next control in direction d; at the edge it continues on the other side"""
        o = self._place(f)[0]
        sideways = np.array([d[1], d[0]])
        L = []
        for w in da:
            if w is f:
                continue
            v = self._place(w)[0] - o
            lengthwise, q = float(v @ d), abs(float(v @ sideways))
            L.append((lengthwise, q, w))
        front = [(l + 2.2 * q, i) for i, (l, q, w) in enumerate(L) if l > 0.012 and l > q * 0.25]
        if front:
            return L[min(front)[1]][2]
        um = [(l + 2.2 * q, i) for i, (l, q, w) in enumerate(L) if l < -0.012 and q < 0.15] if d[1] else []
        return L[min(um)[1]][2] if um else f
