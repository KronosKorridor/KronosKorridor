"""Grappling hook (switch in the game rules): hold the right mouse button or F. The hook flies to the crosshair, digs in and pulls her there;
if she is stuck to a wall or the floor, the pull gradually tears the sticky spots open."""

import math
import numpy as np
from direct.gui.DirectGui import DirectFrame
from panda3d.core import MouseButton
import gadgets
from balls import HEIGHT, ON_WALL, FREE
from chamber import WORLD, ARM_L, ARM_R

FLYING, FAR, COST, USE, CHARGING, TEAR_TIME = (
    36.0,
    16.0,
    0.14,
    0.17,
    0.20,
    1.15,
)  # m/s, range (m), supply: per shot, per second of pulling, regained per second; seconds per sticky spot


class GrapplingHook:
    def __init__(self, game, mesh):
        self.pointing = {}
        self.dt = 1 / 60
        self.s = game
        self.pistol, self.anchor, self.rope = (
            gadgets.build_up(game, mesh, t, game.render, 'hook')
            for t in (gadgets.pistol(), gadgets.hook(), gadgets.rope())
        )
        self.cross = DirectFrame(parent=game.aspect2d, frameSize=(0, 0, 0, 0), frameColor=(0, 0, 0, 0))
        F = (0.35, 0.85, 1, 0.9)
        for g in (
            (-0.030, -0.012, -0.002, 0.002),
            (0.012, 0.030, -0.002, 0.002),
            (-0.002, 0.002, -0.030, -0.012),
            (-0.002, 0.002, 0.012, 0.030),
        ):
            DirectFrame(parent=self.cross, frameSize=g, frameColor=F)
        DirectFrame(parent=self.cross, frameSize=(-0.06, 0.06, -0.056, -0.049), frameColor=(0, 0, 0, 0.45))
        self.bar = DirectFrame(parent=self.cross, frameSize=(0, 0.12, -0.056, -0.049), pos=(-0.06, 0, 0), frameColor=F)
        [p.hide() for p in (self.pistol, self.anchor, self.rope, self.cross)]

    def reset(self):
        self.kind, self.ball_pool, self.arm, self.g, self.ripped, self.was_pressed, self.keys = (
            'calm',
            1.0,
            'R',
            0.0,
            0.0,
            False,
            False,
        )
        self.end = self.target = np.zeros(3)
        self.u = np.array([0, 1.0, 0])
        self.pull = np.zeros(2)
        self.holds = False
        self.draw()

    @property
    def active(self):
        return self.s.settings['hook'] and not self.s.hunting

    def _key(self):
        m = self.s.mouseWatcherNode
        return (
            self.keys
            or self.s.pad.hook
            or m is not None
            and (m.isButtonDown(MouseButton.three()) or not self.s.resists and m.isButtonDown('f'))
        )

    def me(self):
        return np.array([self.s.x, self.s.y, self.s.depth])

    def hand(self):
        k = self.s.body
        h = k.index['hand.' + self.arm]
        return k.to_world(h, k.heads[h]) + self.me()

    def _aim(self):
        """Point below the crosshair: giant ball or wall"""
        s = self.s
        o = np.array(s.camera.getPos(s.render))
        q = s.camera.getQuat(s.render).getForward()
        u = np.array([q[0], q[1], q[2]], float)
        rise = np.array([s.half_width, s.half_length if s.chamber else 1e9, HEIGHT])
        low = np.array([-rise[0], -rise[1], 0.0])
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(abs(u) > 1e-6, (np.where(u > 0, rise, low) - o) / u, 1e9)
        t = min(float(t[t > 0].min()) if (t > 0).any() else 5.0, s.pillars.ray(o, u))
        P = o + u * t
        n = u
        for b in s.balls.all_items:
            if b.kind not in (ON_WALL, FREE) or b.r < 0.16 or b.dying:
                continue
            m = b.pos - o
            a = float(m @ u)
            d2 = float(m @ m) - a * a
            if a > 0.5 and d2 < b.r**2 and a - math.sqrt(b.r**2 - d2) < t:
                t = a - math.sqrt(b.r**2 - d2)
                P = o + u * t
        return P

    def update(self, dt, running):
        s = self.s
        self.pull = np.zeros(2)
        self.holds = False
        self.dt = dt
        if not self.active or not running and self.kind == 'calm':
            self.kind = 'calm'
            self.g = 0.0
            return
        t = self._key() and running and not s.falling_in
        new = t and not self.was_pressed
        self.was_pressed = t
        if new and self.kind == 'calm':
            free = [a for a, g in (('R', ARM_R), ('L', ARM_L)) if g not in s.stuck]
            if not free:
                s.info_time = 1.4
                s.t_info.setText('Both arms are stuck!')
            elif self.ball_pool >= COST:
                self.arm = free[0]
                self.ball_pool -= COST
                self.target = self._aim()
                h = self.hand()
                d = self.target - h
                l = float(np.linalg.norm(d))
                self.u = d / max(l, 1e-6)
                self.hits_wall = l < FAR
                if not self.hits_wall:
                    self.target = h + self.u * FAR
                self.end = h + self.u * 0.35
                self.kind = 'flight'
                s.play_sound('shot', 0.45, 1.7, place=h)
        if self.kind == 'flight':
            d = self.target - self.end
            l = float(np.linalg.norm(d))
            w = FLYING * dt
            if l <= w:
                self.end = self.target.copy()
                self.kind = 'stuck' if self.hits_wall and t else 'go_back'
                if self.hits_wall:
                    s.play_sound('step', 0.7, 1.6, place=self.end)
                    s.play_sound('splat', 0.25, 2.0, place=self.end)
            else:
                self.end = self.end + d / l * w
        elif self.kind == 'stuck':
            d = self.end - self.hand()
            l = float(np.linalg.norm(d))
            self.u = d / max(l, 1e-6)
            self.ball_pool = max(0.0, self.ball_pool - USE * dt)
            if not t or self.ball_pool <= 0:
                self.kind = 'go_back'
                s.play_sound('splat', 0.15, 2.2)
            else:
                self._pull(dt, l)
        elif self.kind == 'go_back':
            d = self.hand() - self.end
            l = float(np.linalg.norm(d))
            w = 1.2 * FLYING * dt
            self.u = -d / max(l, 1e-6)
            if l <= w + 0.3:
                self.kind = 'calm'
            else:
                self.end = self.end + d / l * w
        if self.kind == 'calm':
            self.ball_pool = min(1.0, self.ball_pool + CHARGING * dt)
        if self.kind != 'stuck':
            self.ripped = max(0.0, self.ripped - 0.5 * dt)
        self.g += ((self.kind != 'calm') - self.g) * (1 - math.exp(-dt * (13 if self.kind != 'calm' else 6)))

    def _pull(self, dt, l):
        s = self.s
        self.holds = True
        flat = float(np.hypot(*self.u[:2]))
        distance = l * flat
        self.pull = (
            self.u[:2] / max(flat, 1e-6) * 5.4 * min(1.0, max(0.0, (distance - 0.75) / 0.8)) * min(1.0, flat * 1.6)
        )
        if s.z > 0 and self.u[2] > 0.15:
            s.vz += s.balls.g * 0.62 * dt  # while jumping the rope carries part of the weight
        if s.struggle > 0:
            s.strength += 0.24 * dt
            s.jerk_target = max(s.jerk_target, 0.35)
            return
        glue = [f for f in s.balls.bonds if f.gb == WORLD]
        if not glue:
            self.ripped = 0.0
            return
        self.ripped += dt / TEAR_TIME * (0.55 + 0.45 * min(1.0, l))
        if self.ripped >= 1:  # the spot that is most in the way of the pull tears first
            self.ripped = 0.0
            f = min(glue, key=lambda f: float((f.pb - self.me()) @ self.u))
            s.balls.bonds = [g for g in s.balls.bonds if g.ball is not f.ball]
            if f.ball in s.balls.on_body():
                s.balls.drop(f.ball)
            s.play_sound('can_stick', 0.8, 0.8, place=f.pb)
            s.info_time = 1.2
            s.t_info.setText('You broke free!')

    def pose(self):
        """the free arm points at the hook; returns nothing, only changes the pose"""
        g = self.g
        start_from_menu = self.kind == 'calm'
        if getattr(self.s.ragdoll, 'straight_aus', False):
            self.s.ragdoll.straight_aus = False
            self.pointing = {}  # after a fall the arm swings off from where it is right now
        if not self.active or start_from_menu and not self.pointing:
            self.pointing = {}
            return
        k = self.s.body
        n = k.index
        a = ['uarm.' + self.arm, 'larm.' + self.arm, 'hand.' + self.arm]
        place = lambda x: k.to_world(n[x], k.heads[n[x]])
        target = self.end - self.me()

        def aim(parts, from_, to, wanted, strength):
            u = place(to) - place(from_)
            u /= np.linalg.norm(u)
            z = wanted / max(1e-6, float(np.linalg.norm(wanted)))
            x = np.cross(u, z)
            q = float(np.linalg.norm(x))
            if q < 1e-6:
                return
            R = gadgets.spinner(x, math.atan2(q, float(u @ z)) * strength)
            p = place(from_)
            for t in parts:
                i = n[t]
                k.M[i, :, :3] = R @ k.M[i, :, :3]
                k.M[i, :, 3] = R @ (k.M[i, :, 3] - p) + p

        def swing(
            part_load, to, wanted
        ):  # the arm swings at limited speed; if she runs past the hook it does not flip over
            z = wanted / max(1e-6, float(np.linalg.norm(wanted)))
            u = self.pointing.get(part_load)
            if u is None:
                u = place(to) - place(part_load)
                u = u / np.linalg.norm(u)
            x = np.cross(u, z)
            q = float(np.linalg.norm(x))
            w = math.atan2(q, float(u @ z))
            x = x if q > 1e-3 else np.cross(u, [0, 0, 1.0]) + [1e-3, 0, 0]
            u = gadgets.spinner(x, min(w, 9.0 * self.dt)) @ u
            self.pointing[part_load] = u
            return u

        if start_from_menu:  # swing back into the normal movement
            u, w = place(a[1]) - place(a[0]), place(a[2]) - place(a[1])
            away = max(
                (
                    math.acos(max(-1.0, min(1.0, float(x @ self.pointing[t] / np.linalg.norm(x)))))
                    if t in self.pointing
                    else 0.0
                )
                for t, x in ((a[0], u), (a[1], w))
            )
            if away < 0.2:
                self.pointing = {}
                return
            target = None
        d = u if start_from_menu else target - place(a[0])
        near = not start_from_menu and float(np.linalg.norm(d)) < 0.45
        d = d / max(1e-6, float(np.linalg.norm(d)))
        if near and self.pointing:
            d = self.pointing[a[0]]
        aim(a, a[0], a[1], swing(a[0], a[1], d + [0, 0, 0 if near or start_from_menu else -0.16]), 1.0)
        aim(
            a[1:],
            a[1],
            a[2],
            swing(
                a[1],
                a[2],
                (
                    w
                    if start_from_menu
                    else self.pointing[a[1]] if near and a[1] in self.pointing else target - place(a[1])
                ),
            ),
            1.0,
        )
        i, j = n[a[2]], n[a[1]]
        p = place(a[2])
        R = k.M[j, :, :3]
        H_ = k.M[i, :, :3]
        M = R * g + H_ * (1 - g)
        U, _, V = np.linalg.svd(M)
        M = U @ V
        k.M[i, :, :3] = M
        k.M[i, :, 3] = p - M @ k.heads[i]  # hand in line with the forearm
        k.ka, k.ke = k._cones_world()

    def without_arm(self):
        k = self.s.body
        return ~np.isin(
            k.kb,
            [i for i, n in enumerate(k.names) if n in ('uarm.' + self.arm, 'larm.' + self.arm, 'hand.' + self.arm)],
        )

    def force_open_(self, ragdoll):
        """with physics the rope really pulls at the hand"""
        if not self.holds:
            return
        from panda3d.core import LVector3f

        l = float(np.linalg.norm(self.end - self.hand()))
        v = float(np.mean([b.getLinearVelocity() for b in ragdoll.body[:3]], 0) @ self.u)
        pull = min(1.0, max(0.0, (l - 0.35) / 0.9)) * min(
            1.0, max(0.0, 1 - v / 3.2)
        )  # shortly before the hook and at full speed the rope eases off, otherwise it flings her around
        for n, F in (('larm.' + self.arm, 300.0 * pull), ('spine01', 260.0 * pull)):
            for i, b in enumerate(ragdoll.body):
                if ragdoll.k.names[ragdoll.bones[i]] == n:
                    b.applyCentralForce(LVector3f(*map(float, self.u * F)))

    def draw(self):
        s = self.s
        da = self.active and self.g > 0.08 and s.mode in ('running', 'pause', 'end', 'photo')
        out_there = da and self.kind != 'calm'
        self.pistol.show() if da else self.pistol.hide()
        for p in (self.anchor, self.rope):
            p.show() if out_there else p.hide()
        if self.active and s.mode == 'running':
            self.cross.show()
            self.bar.setScale(max(0.001, self.ball_pool), 1, 1)
        else:
            self.cross.hide()
        if not da:
            return
        k = s.body
        i = k.index['hand.' + self.arm]
        u = self.u
        turn = lambda v: (
            math.degrees(math.atan2(-v[0], v[1])),
            math.degrees(math.asin(max(-1.0, min(1.0, float(v[2]))))),
            0.0,
        )
        arm = k.to_world(i, k.heads[i]) - k.to_world(k.index['larm.' + self.arm], k.heads[k.index['larm.' + self.arm]])
        arm /= np.linalg.norm(arm)
        q = np.cross(u, [0, 0, 1.0])
        q /= max(1e-6, float(np.linalg.norm(q)))
        rise = np.cross(q, u)
        p = self.hand() + arm * 0.078 + rise * 0.022
        self.pistol.setPos(*map(float, p))
        self.pistol.setHpr(*turn(u))
        if out_there:
            a = p + u * gadgets.ROPE[1] + rise * gadgets.ROPE[2]
            e = self.end - u * 0.19
            d = e - a
            l = max(0.02, float(np.linalg.norm(d)))
            self.rope.setPos(*map(float, a))
            self.rope.setHpr(*turn(d / l))
            self.rope.setScale(1, l, 1)
            self.anchor.setPos(*map(float, self.end))
            self.anchor.setHpr(*turn(d / l))
