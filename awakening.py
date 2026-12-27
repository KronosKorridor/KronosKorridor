"""The Trap Awakens: a chamber that starts in silence and darkness. One hole after another opens its eye, then the attack comes in phases;
each phase brings new kinds of balls and begins with a barrage."""

import math
import numpy as np
from panda3d.core import LVector3f, LVector4f

FIRST_EYE, WANDERS, AWAKE, ATTACK = 8.0, 14.0, 24.0, 30.0  # seconds
PHASES = (  # start, name, new kinds of balls, fire rate
    (30.0, 'Phase 1', ('harden',), 0.9),
    (52.0, 'Phase 2', ('late', 'decoy'), 1.15),
    (74.0, 'Phase 3', ('mother', 'twins'), 1.4),
    (96.0, 'FULL FORCE', ('merge',), 1.9),
)
KINDS = dict(late='late fuses', decoy='decoys', mother='mother balls', twins='twins', merge='balls merge', harden='balls harden')


class Awakening:
    def __init__(self, game):
        self.s = game
        self.seen = False  # after the first awakening it can be skipped
        self.reset()

    def reset(self):
        self.phase = 0
        self.light = 0.0
        self.order = []  # cannons in the order in which they wake up
        self.opened = 0
        self.next_barrage = 1e9
        self.flicker = 0.0

    def brings(self, name):
        """has a phase with this kind of ball begun?"""
        return any(name in new for _, _, new, _ in PHASES[: self.phase])

    def skip(self):
        if self.seen and self.s.time < AWAKE + 2:
            self.s.time = AWAKE + 2

    def _wake_times(self):
        """the first eye is the hole behind her, from there it wanders around the room in both directions"""
        s = self.s
        back = np.array([math.sin(s.yaw), -math.cos(s.yaw)])
        w0 = math.atan2(back[1], back[0])
        turn = lambda k: abs((math.atan2(k['place'][1], k['place'][0]) - w0 + math.pi) % (2 * math.pi) - math.pi)
        self.order = sorted(s.cannons, key=turn)
        n = max(1, len(self.order) - 1)
        for i, k in enumerate(self.order):
            k['wakes'] = FIRST_EYE if i == 0 else WANDERS + (AWAKE - WANDERS) * (i - 1) / n

    def update(self, dt, running):
        s = self.s
        t = s.time
        if running:
            if not self.order:
                self._wake_times()
            if t < ATTACK:
                s.next_shot = 0.6
            else:
                self.seen = True
                rate = PHASES[max(0, self.phase - 1)][3]
                if s.struggle <= 0:
                    s.next_shot -= dt * (rate - 1)
            if self.phase < len(PHASES) and t >= PHASES[self.phase][0]:
                self._next_phase()
            self.next_barrage -= dt
            if self.next_barrage <= 0 and s.struggle <= 0:
                self.next_barrage = 24.0 if self.phase < 4 else 15.0
                s.types.barrage()
        # light: dark, a first glimmer when the trap is awake, then it flickers on
        self.flicker = max(0.0, self.flicker - dt)
        wanted = 0.035 if t < WANDERS else 0.035 + 0.20 * min(1.0, (t - WANDERS) / (AWAKE - WANDERS)) if t < ATTACK else 1.0
        if self.flicker > 0 and math.sin(t * 37) + math.sin(t * 23.3) < 0.2:
            wanted = 0.12
        self.light += (wanted - self.light) * (1 - math.exp(-dt * (30 if self.flicker > 0 else 4)))
        for k in self.order:
            open_for = t - k['wakes']
            k['asleep'] = open_for < 1.2
            if open_for >= 0 and not k.get('greeted') and running:
                k['greeted'] = True
                s.play_sound('wall', 0.35 if open_for < 1 else 0.0, 0.62, place=k['place'])
            if t < ATTACK + 0.5 and k['charging'] <= 0:
                dim = 0.10 + 0.90 * self.light  # the shader dims the rings along with the light
                k['np'].setShaderInput('glow', 0.0 if open_for < 0 else 4.2 / dim * (1 + 1.5 * math.exp(-open_for * 2)))

    def _next_phase(self):
        s = self.s
        _, name, new, _ = PHASES[self.phase]
        self.phase += 1
        self.flicker = 0.9
        kinds = [KINDS[k] for k in new if s.types.level(k)]
        s.info_time = 2.8
        s.t_info.setText(name + (':  ' + ', '.join(kinds) if kinds else ''))
        s.play_sound('gate' if self.phase == 1 else 'wall', 0.6, 0.55 if self.phase == 1 else 0.7)
        if self.phase == 1:
            self.next_barrage = 1e9
        else:
            self.next_barrage = 2.2

    def shine(self):
        """light of the room and the pale lamp above her"""
        s = self.s
        strength = 0.40 * max(0.0, 1 - self.light * 1.6)
        p = np.array([s.x + 0.5, s.y + 1.3, 3.3])
        p[:2] = np.clip(p[:2], [-s.half_width + 0.3, -s.half_length + 0.3], [s.half_width - 0.3, s.half_length - 0.3])
        d = np.array([s.x, s.y, 0.95]) - p
        d /= np.linalg.norm(d)
        s.render.setShaderInputs(
            blackout=float(self.light), lamp=LVector4f(*map(float, p), float(strength)), lamp_dir=LVector3f(*map(float, d))
        )

    def text(self):
        t = self.s.time
        a = 'silence' if t < FIRST_EYE else 'it awakens' if t < ATTACK else PHASES[max(0, self.phase - 1)][1]
        return a + ('   ·   Enter: skip' if self.seen and t < AWAKE + 2 else '')
