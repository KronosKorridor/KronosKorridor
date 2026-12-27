"""Photo mode: the game stands still, the camera flies freely. Unless the character is stuck, her pose can be changed too."""

import math, os, time
import numpy as np
from panda3d.core import Filename
from balls import HEIGHT, ON_BODY

POSES = [
    'As in the game',
    'Standing',
    'Walking',
    'Running',
    'Sprinting',
    'Jumping',
    'Sliding',
    'Stumbling',
    'On all fours',
    'Lying',
]


class PhotoMode:
    def __init__(self, game, font):
        self.s = game
        self.points_to = True
        self.message = 0.0
        m = game.menu
        from panda3d.core import TextNode

        self.helper = m.text(game.a2dBottomCenter, '', 0, 0.105, 0.032, TextNode.ACenter)
        self.new_image = m.text(game.a2dBottomCenter, '', 0, 0.20, 0.034, TextNode.ACenter, fg=(0.45, 1, 0.7, 1))
        self.helper.hide()
        self.new_image.hide()

    def begin(self):
        s = self.s
        a, z = s.cam_state
        self.place = np.array(a, float)
        d = np.array(z, float) - a
        self.yaw, self.pitch = math.atan2(-d[0], d[1]), math.atan2(d[2], math.hypot(d[0], d[1]))
        self.fov = 60.0
        self.pose = 0
        self.points_to = True
        self.v = np.zeros(3)
        k = s.body
        self.old = (
            k.M.copy(),
            k.ka.copy(),
            k.ke.copy(),
            [(b, b.pos.copy(), b.rel.copy()) for b in s.balls.all_items if b.kind == ON_BODY],
        )
        self.stuck = bool(s.balls.bonds) or s.z > 0 or bool(s.falling_in)
        if s.pov:
            self.place = self.place - self.facing() * 1.6
        s.mode = 'photo'
        s.menu.show_page(None)
        self.texts()

    def finish(self):
        self.pose_index(0)
        self.helper.hide()
        self.new_image.hide()
        self.s.cam_state = None
        self.s.mode = 'pause'
        self.s.menu.show_page('pause')

    def texts(self):
        self.helper.setText(
            f'Pose:  {POSES[self.pose]}'
            + ('   (stuck: cannot be changed)' if self.stuck else '')
            + '\nWASD fly   ·   E / Q up and down   ·   Wheel zoom   ·   Space pose   ·   Enter save picture   ·   T hide text   ·   P back'
        )
        self.helper.show() if self.points_to else self.helper.hide()

    def toggle_hints(self):
        self.points_to = not self.points_to
        self.texts()

    def look_around(self, dx, dy):
        f = self.fov / 66
        self.yaw -= dx * f
        self.pitch = min(1.5, max(-1.5, self.pitch - dy * f))

    def zoom(self, d):
        self.fov = min(100.0, max(18.0, self.fov * (1.08 if d > 0 else 1 / 1.08)))

    def facing(self):
        return np.array(
            [
                -math.sin(self.yaw) * math.cos(self.pitch),
                math.cos(self.yaw) * math.cos(self.pitch),
                math.sin(self.pitch),
            ]
        )

    def next_y(self):
        if not self.stuck:
            self.pose_index((self.pose + 1) % len(POSES))
            self.texts()

    def pose_index(self, n):
        """balls on the body move with the bone they stick to"""
        s, k = self.s, self.s.body
        M, ka, ke, ball_list = self.old
        self.pose = n
        if n == 0:
            k.M[:] = M
            k.ka, k.ke = ka.copy(), ke.copy()
        else:
            q, air = (
                (k.fix['stand'], 0.0)
                if n == 1
                else (
                    k.interval(0, 0.12)
                    if n == 2
                    else (
                        k.interval(1, 0.30)
                        if n == 3
                        else (
                            k.interval(2, 0.32)
                            if n == 4
                            else (
                                (k.fix['leap'], 0.32)
                                if n == 5
                                else (
                                    (k.fix['slide'], 0.0)
                                    if n == 6
                                    else (
                                        (k.trail('stumble', 0.45), 0.0)
                                        if n == 7
                                        else (k.trail('crawl', 0.3), 0.0) if n == 8 else (k.trail('lie', 0.0), 0.0)
                                    )
                                )
                            )
                        )
                    )
                )
            )
            k.put(q, air)
        for b, pos, rel in ball_list:
            i = b.bones
            r = rel if n == 0 else k.M[i, :, :3] @ (M[i, :, :3].T @ (rel - M[i, :, 3])) + k.M[i, :, 3]
            b.rel = r.copy()
            b.pos = pos + (r - rel)
            b.pos[2] = max(b.pos[2], b.r * 0.5 if n else b.pos[2])

    def update(self, dt):
        s = self.s
        t = s.keys.get
        u = self.facing()
        r = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        w = (
            u * (t('forward', 0) - t('back', 0))
            + r * (t('right', 0) - t('left', 0))
            + np.array([0, 0, 1.0]) * (s.keys.get('rise', 0) - s.keys.get('down', 0))
        )
        self.v += (w * (4.5 if t('sprint', 0) else 1.8) - self.v) * (1 - math.exp(-dt * 10))
        p = self.place + self.v * dt
        me = np.array([s.x, s.y, s.depth])
        k = s.body
        d, _, n = k.distance_to(p - me)
        if d[0] < 0.30:
            p = p + n[0] * (0.30 - float(d[0]))  # not into the character
        long = s.half_length if s.chamber else 1e9
        self.place = np.clip(
            p, [-s.half_width + 0.15, -long + 0.15, 0.10], [s.half_width - 0.15, long - 0.15, HEIGHT - 0.15]
        )
        self.message = max(0.0, self.message - dt)
        self.new_image.show() if self.message > 0 else self.new_image.hide()

    def save(self):
        s = self.s
        images = os.path.join(os.path.expanduser('~'), 'Pictures')
        folder = os.path.join(images if os.path.isdir(images) else os.path.expanduser('~'), 'KronosKorridor')
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError:
            folder = os.getcwd()
        self.helper.hide()
        self.new_image.hide()
        s.graphicsEngine.renderFrame()
        s.graphicsEngine.renderFrame()
        path = os.path.join(folder, time.strftime('Photo_%Y-%m-%d_%H-%M-%S.png'))
        good = s.win.saveScreenshot(Filename.fromOsSpecific(path))
        self.new_image.setText('Saved:  ' + path if good else 'The picture could not be saved')
        self.message = 4.0
        self.texts()
        s.play_sound('step', 0.4, 2.0, place=s.spatial.own(0.15, 0))
        return path
