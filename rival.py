"""Tag mode: you and an opponent played by the computer throw sticky balls at each other. Whoever gets completely stuck first loses the round.
She uses the body of the second character from the rescue mission and follows the same rules as the player: balls tie her to floor,
walls and to herself, too many of them make her fall, and her body is real physics from then on."""

import math
import random
import numpy as np
from direct.gui.DirectGui import DirectFrame
from panda3d.core import MouseButton
from types import SimpleNamespace
from balls import Ball, FLYING, HEIGHT, ON_WALL, START_RADIUS, launch
from chamber import ARM_L, ARM_R, HEAD, LEG_L, LEG_R, TORSO, ChamberBalls
from ragdoll import Ragdoll
from rescue import NOTHING_STUCK, Rescue

FLIGHT_SPEED, INTERVAL, COST, CHARGING = 13.0, 0.28, 0.17, 0.26  # throw: m/s, interval (s), supply per ball, regained per second
FULL = 0.9995  # she is caught from this load on, the same as for the player
MOST_BALLS = 30  # this many balls fit on her
KEEP = 3.4  # she likes to keep this distance (m)


class Rival(Rescue):
    def __init__(self, game):
        super().__init__(game)
        self.marker.hide()
        self.ki = random.Random()
        self.wins = 0
        self.cross = DirectFrame(parent=game.aspect2d, frameSize=(0, 0, 0, 0), frameColor=(0, 0, 0, 0))
        F = (0.55, 0.9, 1, 0.95)
        for g in (
            (-0.036, -0.014, -0.0025, 0.0025),
            (0.014, 0.036, -0.0025, 0.0025),
            (-0.0025, 0.0025, -0.036, -0.014),
            (-0.0025, 0.0025, 0.014, 0.036),
        ):
            DirectFrame(parent=self.cross, frameSize=g, frameColor=F)
        DirectFrame(parent=self.cross, frameSize=(-0.08, 0.08, -0.070, -0.060), frameColor=(0, 0, 0, 0.45))
        self.bar = DirectFrame(parent=self.cross, frameSize=(0, 0.16, -0.070, -0.060), pos=(-0.08, 0, 0), frameColor=F)
        self.cross.hide()

    def set_visible(self, active):
        self.character.show() if active else self.character.hide()
        self.marker.hide()

    def reset(self):
        """new round: she stands at the far end of the room"""
        s = self.s
        self.count = self.wins
        self.dress()
        k = self.k
        self.pos = np.array([0.0, s.half_length - 1.3, 0.0])
        s.y = -s.half_length + 1.3
        self.v = np.zeros(2)
        self.free, self.waiting, self.near, self.is_stuck = True, False, False, False
        k.facing = math.pi
        k.push[:] = 0
        k.last = k.hold = k.shown_pose = k.fix['stand']
        k.blend, k.stand_z, k.eyes = 1.0, None, None
        self.jerk = self.target = self.strength = self.time = 0.0
        self.part_load = dict(NOTHING_STUCK)
        k.animate(1 / 60, 0.0, 0.0, self.part_load)
        self.balls = ChamberBalls(k)
        self.balls.w, self.balls.ly = s.half_width, s.half_length
        self.ragdoll = Ragdoll(k, s.half_width, s.half_length)
        self.ragdoll.columns(s.pillars.columns)
        self.balls.columns = s.pillars.columns
        self.previous = None
        self.on_ground = self.rise = False
        self.lying = self.fall_t = self.fall_burden = self.stood_t = self.stand_wait = self.tipping = 0.0
        self.hold = 1.0
        self.pinned, self.locked_facing = set(), None  # what sticks to the room; where she looked at that moment
        self.burden = self.tight = self.most = self.quiet = 0.0
        self.energy, self.empty, self.interval = 1.0, False, 0.6
        self.next_throw, self.think, self.tear = 2.2, 0.0, 0.0
        self.goal = self.pos[:2].copy()
        self.side = 1.0
        self.caught, self.rest = False, 0.0

    # ---- The human player
    def aim_point(self):
        s = self.s
        o, u = np.array(s.cam_state[0], float), np.array(s.cam_state[1] - s.cam_state[0], float)
        u /= np.linalg.norm(u)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(
                abs(u) > 1e-6,
                (np.where(u > 0, [s.half_width, s.half_length, HEIGHT], [-s.half_width, -s.half_length, 0.0]) - o) / u,
                1e9,
            )
        far = max(1.0, float(t[t > 0].min())) if (t > 0).any() else 8.0
        far = min(far, max(1.0, s.pillars.ray(np.array([s.x, s.y]), u) + float((np.array([s.x, s.y, 1.2]) - o) @ u)))
        near = 0.0 if s.pov else max(0.0, float((np.array([s.x, s.y, 1.2]) - o) @ u))
        P = o + u * np.linspace(near + 0.3, max(far, near + 0.4), max(90, int(far / 0.12)))[:, None]
        d = self.k.distance_to(P - self.pos)[0]
        i = int(np.argmin(d))
        if d[i] < 0.22:  # small aim assist, and where she will be when the ball arrives
            time = launch(np.array([s.x, s.y, 1.3]), P[i], FLIGHT_SPEED, s.balls.g)[1]
            return P[i] + [*(self.v * time * 0.8), 0.0]
        return o + u * far

    def throw(self, start, target, by_player):
        s = self.s
        v, _T = launch(start, target, FLIGHT_SPEED, s.balls.g)
        b = Ball(start, v, self.ki.uniform(0.25, 0.29), r=START_RADIUS)
        b.owner = 'player' if by_player else 'rival'
        b.shot = not by_player
        s.types.dress(b, thrown=True)
        s.balls.all_items.append(b)
        s.play_sound('shot', 0.6, 1.25, place=start)

    def _player_throws(self, dt):
        s = self.s
        self.interval = max(0.0, self.interval - dt)
        self.energy = min(1.0, self.energy + CHARGING * dt)
        if self.empty and self.energy > 0.45:
            self.empty = False
        m = s.mouseWatcherNode
        will = s.pad.shot or m is not None and (m.isButtonDown(MouseButton.one()) or m.isButtonDown('f'))
        if not will or self.interval > 0 or self.empty or s.struggle > 0 or s.cam_state is None:
            return
        if self.energy < COST:
            self.empty = True
            return
        target = self.aim_point()
        self.interval = INTERVAL
        self.energy -= COST
        u = target[:2] - [s.x, s.y]
        u = u / max(1e-6, float(np.hypot(*u)))
        start = np.array([s.x + u[0] * 0.45 - u[1] * -0.18, s.y + u[1] * 0.45 - u[0] * 0.18, 1.35 - 0.8 * min(1.0, s.lying)])
        self.throw(start, target, True)

    # ---- The opponent
    def _think(self, dt, burden, stuck):
        s, r = self.s, self.ki
        me, other = self.pos[:2], np.array([s.x, s.y])
        level = min(1.0, self.wins / 6)
        w = np.zeros(2)
        for b in s.balls.all_items:  # dodge what comes flying towards her
            if b.kind != FLYING or b.dying or b.owner == 'rival' or b.age < 0.30 - 0.16 * level:
                continue
            q, v = b.pos[:2] - me, b.v[:2] - self.v
            vv = float(v @ v)
            t = float(-(q @ v) / max(vv, 1e-6))
            if vv < 1 or not 0 < t < 0.9:
                continue
            m = q + v * t
            if float(np.hypot(*m)) < 0.7:
                sideways = np.array([-v[1], v[0]]) / math.sqrt(vv)
                x = float(sideways @ m)
                w -= sideways * (math.copysign(1.0, x) if abs(x) > 0.06 else self.side) * (1.2 - t) * (1.5 + level)
        away = me - other
        d = max(0.1, float(np.hypot(*away)))
        self.think -= dt
        edge = np.array([s.half_width, s.half_length]) - 0.8
        if self.think <= 0 or np.hypot(*(self.goal - me)) < 0.4:
            self.think = r.uniform(0.7, 1.4)
            self.side = r.choice((-1.0, 1.0))
            Z = np.array([[r.uniform(-1, 1), r.uniform(-1, 1)] for _ in range(14)]) * edge
            value = -abs(np.hypot(*(Z - other).T) - KEEP) + 0.6 * np.array([r.random() for _ in Z])
            for b in s.balls.all_items:
                if b.kind != FLYING and not b.dying and b.pos[2] - b.r < 1.8 and b not in stuck:
                    value -= 2.0 * (np.hypot(*(Z - b.pos[:2]).T) < b.r + 0.7)
            if s.pillars.columns:
                value -= 4.0 * np.array([s.pillars.near(q, 0.45) for q in Z])
            self.goal = Z[int(np.argmax(value))]
        z = self.goal - me
        w += z / max(float(np.hypot(*z)), 0.1) * min(1.0, float(np.hypot(*z)) * 2)
        if d < 1.6:
            w += away / d * 1.4
        for b in s.balls.all_items:
            if b.kind != FLYING and not b.dying and b.pos[2] - b.r < 1.8:
                q = me - b.pos[:2]
                e = b.r + 0.60 - float(np.hypot(*q))
                if e > 0:
                    w += q / max(float(np.hypot(*q)), 0.05) * e * 5
        for c in s.pillars.columns:
            q = me - c[:2]
            e = c[2] + 0.55 - float(np.hypot(*q))
            if e > 0:
                q = q / max(float(np.hypot(*q)), 0.05)
                side = np.array([-q[1], q[0]])
                w += q * e * 6 + side * math.copysign(0.7, float(side @ z))
        w += np.where(abs(me) > edge, -np.sign(me), 0) * 1.6
        l = float(np.hypot(*w))
        # throwing: she aims at where you are going, the better the more rounds you have won
        self.next_throw -= dt * (1 - 0.6 * burden)
        if self.next_throw <= 0 and s.struggle <= 0 and len(s.balls.all_items) < s.pause_from:
            self.next_throw = r.uniform(0.65, 1.25) - 0.40 * level
            T = launch(np.zeros(3), np.array([d, 0.0, 0.0]), FLIGHT_SPEED, s.balls.g)[1]
            error = 0.30 - 0.16 * level
            target = np.array(
                [
                    s.x + s.v[0] * T * r.uniform(0.7, 1.05) + r.gauss(0, error),
                    s.y + s.v[1] * T * r.uniform(0.7, 1.05) + r.gauss(0, error),
                    r.uniform(0.35, 1.45) * (1 - 0.6 * min(1.0, s.lying)),
                ]
            )
            u = (target[:2] - me) / d
            self.throw(np.array([*(me + u * 0.45), 1.35 - 0.8 * min(1.0, self.lying)]), target, False)
            self.target = r.choice((-0.5, 0.5))
        # tearing off balls costs her time
        if stuck and burden > 0.2:
            self.tear += dt * (0.16 + 0.10 * level) * (1.5 if l < 0.8 else 0.8)
            if self.tear >= 1:
                self.tear = 0.0
                x = max(stuck, key=lambda x: x.r)
                if self.balls.bonds:
                    self.balls.tear_off()
                else:
                    self.balls.drop(x)
                self.balls.shield = 0.7
                self.jerk = r.choice((-0.8, 0.8))
                s.play_sound('release', 0.7, place=x.pos)
        return w / max(l, 1e-6) * min(1.0, l) * 4.9 * (1 - 0.72 * burden)

    def _movement(self, wanted):
        """What is stuck no longer follows: tied legs only allow tiny steps, on the floor she crawls, stuck to the room she only pulls"""
        speed = max(1e-6, float(np.hypot(*wanted)))
        limit = 9.0
        if any({f.ga, f.gb} == {LEG_L, LEG_R} for f in self.balls.bonds):
            limit = 0.30 + 0.8 * max(0.0, 0.6 - self.burden)
        if self.lying > 0.3:
            limit = min(limit, 0.8 * (1 - 0.5 * self.burden))
        if self.pinned:
            limit = 0.0 if {LEG_L, LEG_R} <= self.pinned or self.pinned & {TORSO, HEAD} else min(limit, 0.5)
        return wanted * min(1.0, limit / speed)

    def _catch_balls(self, stuck):
        """Thrown balls stick to her, and so does what lies on the floor or hangs on the wall when she touches it"""
        s, k, b = self.s, self.k, self.balls
        if b.shield > 0 or len(stuck) >= MOST_BALLS:
            return
        taken = {id(q) for f in s.balls.bonds for q in (f.ball, f.other)}
        for x in list(s.balls.all_items):
            if (
                x.kind not in (FLYING, ON_WALL)
                or x.dying
                or x.kind == FLYING
                and x.owner == 'rival'
                or id(x) in taken
                or float(np.hypot(*(x.pos[:2] - self.pos[:2]))) > 1.3 + x.r
            ):
                continue
            p = x.pos - self.pos
            r = x.r * (0.85 if x.kind == ON_WALL else 1.1)
            direct = k.distance_to(p, True)[0][0] < r
            f = None if direct else next((f for f in stuck if np.linalg.norm(p - f.rel) < (r + f.r) * 0.80), None)
            if direct or f is not None and x.kind == FLYING:
                s.balls.all_items.remove(x)
                b.all_items.append(x)
                b.nudge(x, direct, f, self.pos)
                s.play_sound('can_stick', 0.8, place=x.pos)

    def _fall_or_rise(self, dt, running):
        """0 = stands, 1 = on all fours, 2 = lies"""
        s, k, P = self.s, self.k, self.ragdoll
        if not self.on_ground and (self.burden > 0.72 or self.caught):
            self._fall()
            if running and not self.caught:
                s.info_time = 1.6
                s.t_info.setText('Her legs give way!')
        elif (
            self.on_ground
            and not self.caught
            and self.burden < (0.55 if self.burden > self.fall_burden - 0.10 else 0.66)
            and self.fall_t > 1.2
        ):
            self.on_ground, self.rise = False, True
        if self.on_ground:
            self.fall_t += dt
        old, wanted = self.lying, 2.0 if self.caught else 1.0 if self.on_ground else 0.0
        if wanted > old:
            self.lying = min(wanted, old + dt / (0.6 if old < 1 else 1.1))
        elif (
            not P.active
            or self.hold > 0.5
            and abs(P.missing) < 0.16
            and (old > 0.75 or P.tilt() < k.target_tilt + 0.45 or self.stand_wait > 0.8 and not self.pinned)
        ):
            self.lying = max(wanted, old - dt / 1.3)
        self.stand_wait = self.stand_wait + dt if self.lying == old and 0 < old and not self.on_ground else 0.0

    def _fall(self):
        self.on_ground, self.rise = True, False
        self.fall_t, self.fall_burden = 0.0, self.burden
        self.s.play_sound('step', 0.6, place=self.pos)

    def _physics(self, dt, stuck):
        """Her body as real physics while something holds her or she lies on the floor: the same rules as for the player"""
        s, k, P, bonds = self.s, self.k, self.ragdoll, self.balls.bonds
        need = self.on_ground or self.lying > 0 or bool(bonds)
        if need and not P.active and self.previous is not None:
            P.begin(self.previous[0], self.previous[1], k.M.copy(), self.pos.copy(), dt)
            self.hold, self.stood_t = 1.0, 0.0
        if not P.active:
            return
        room = [
            (np.array(n, float), -w)
            for n, w in (
                ((0, 0, 1), 0.0),
                ((1, 0, 0), s.half_width),
                ((-1, 0, 0), s.half_width),
                ((0, 1, 0), s.half_length),
                ((0, -1, 0), s.half_length),
            )
        ]
        balls = tuple(np.array(x) for x in zip(*((x.bones, x.pos, x.r) for x in stuck))) if stuck else ((), (), ())
        P.set_gravity(s.balls.g)
        P.place = self.pos
        if self.led and not self.on_ground and self.lying <= 0:  # the legs are free: she runs normally
            self.hold, P.firm = 1.0, 0.0
            P.follow(dt, self.pos.copy(), 1.0, balls, bonds, room)
            self._finish_physics(dt, need)
            return
        free = self.caught or self.on_ground and self.fall_t < 1.1  # nothing holds her upright: she falls
        self.hold = max(0.0, self.hold - dt / 0.16) if free else min(0.75 if self.on_ground else 1.0, self.hold + dt / 1.3)
        brace = 0.36 * math.exp(-max(0.0, self.fall_t - 0.45) * 5)
        muscle = max(brace, 0.02) if free else 0.25 + 0.75 * self.hold
        P.obstacles(self._player_as_obstacle())
        away, foot = P.support()
        d = float(np.hypot(*away))
        v, support = self.v, 1.0
        standing = self.lying < 0.3 and not self.on_ground
        leg_stuck = self.pinned & {LEG_L, LEG_R}
        if bonds and self.lying < 0.6 and self.hold > 0:
            hindered = bool(leg_stuck) or any({f.ga, f.gb} == {LEG_L, LEG_R} for f in bonds)
            if hindered:
                support = min(1.0, max(0.0, (0.44 - d) / 0.16)) if standing else min(1.0, max(0.35, (0.60 - d) / 0.2))
            if leg_stuck:  # the foot stays where it sticks: she only leans instead of sliding
                way = 0.08 if len(leg_stuck) == 2 else 0.16
                lean = self.wish / max(1e-6, float(np.hypot(*self.wish)))
                z = (away + lean * way * min(1.0, max(0.0, (0.34 - d) / 0.14))) * 4
                v = z * min(1.0, 0.8 / max(1e-6, float(np.hypot(*z))))
            self.tipping = self.tipping + dt if standing and hindered and d > 0.34 else max(0.0, self.tipping - dt)
            if self.tipping > 0.3:
                self.tipping = 0.0
                self._fall()
        elif leg_stuck and self.hold > 0.25:
            z = away * 2.5
            v = z * min(1.0, 0.7 / max(1e-6, float(np.hypot(*z))))
        firm = min(1.0, max(0.0, (self.burden - 0.80) / 0.15)) if len(self.pinned) >= 2 else 0.0
        P.firm += (firm * (0.35 if abs(self.jerk) > 0.1 else 1.0) - P.firm) * (1 - math.exp(-dt * 5))
        lift = float(np.clip(foot - 0.08, 0, 0.30)) if leg_stuck and self.lying < 0.6 else 0.0
        self.pos[:2] = P.step(dt, self.pos.copy(), v, self.hold, muscle, self.jerk, balls, bonds, room, support, lift)
        if self.hold < 0.1:  # the facing direction follows the falling body, so that she gets up from there
            r = P.P[2] - P.P[0]
            if math.hypot(r[0], r[1]) > 0.22:
                turn = (math.atan2(-r[0], r[1]) - k.facing + math.pi) % (2 * math.pi) - math.pi
                k.facing += float(np.clip(turn, -6 * dt, 6 * dt))
            self.v = P.V[0, :2].copy()
        if P.impact > 0.25:
            s.play_sound('splat', min(0.8, 0.25 + P.impact * 0.35), place=self.pos)
        self._finish_physics(dt, need)

    def _finish_physics(self, dt, need):
        P, k = self.ragdoll, self.k
        self.stood_t = 0.0 if need else self.stood_t + dt
        if self.stood_t > 0.25 and abs(P.missing) < 0.08:
            P.finish()
            k.blend = 0.0
            k.q_old = k.shown_pose.copy()

    @staticmethod
    def _solid(ragdoll, pillar):
        """a body as a few solid balls: upright as a pillar, on the floor along the torso and the legs"""
        if ragdoll.active:
            for q, i in zip(pillar, (0, 2, 3, 6, 11)):
                q.pos = ragdoll.P[i].copy()
                q.r = (0.10 if i in (3, 6, 11) else 0.14) / 0.8
        return pillar

    def _player_as_obstacle(self):
        s = self.s
        if np.hypot(self.pos[0] - s.x, self.pos[1] - s.y) > 2.5:
            return []
        if not hasattr(self, 'other_pillar'):
            self.other_pillar = [SimpleNamespace(pos=np.zeros(3), r=0.2, z=q.z) for q in self.pillar]
        for q in self.other_pillar:
            q.pos, q.r = np.array([s.x, s.y, q.z]), 0.21 / 0.8
        return s.balls.on_body() + self._solid(s.ragdoll, self.other_pillar)

    def obstacles(self):
        """for the player's physics"""
        if np.hypot(self.pos[0] - self.s.x, self.pos[1] - self.s.y) > 2.5:
            return []
        for q in self.pillar:
            q.pos, q.r = self.pos + [0, 0, q.z], 0.21 / 0.8
        return self.balls.on_body() + self._solid(self.ragdoll, self.pillar)

    def limit(self):
        return []

    def _measure_burden(self, dt):
        """As for the player: almost completely stuck and nothing happens any more -> the glue slowly tightens"""
        load = self.balls.burden()
        if load > 0.6 and load > self.most - 0.02 and self.balls.shield <= 0:
            if load > self.most + 0.02:
                self.most, self.quiet = load, 0.0
            self.quiet += dt
            self.tight += 0.025 * dt * (self.quiet > 7 or load > 0.98)
        else:
            self.quiet = self.tight = 0.0
            self.most = load
        self.burden = 1.0 if self.caught else min(1.0, load + self.tight)

    def update(self, dt, running):
        s, k, b, P = self.s, self.k, self.balls, self.ragdoll
        if dt <= 0:
            return self.burden
        s.balls.other = self
        self.time += dt
        b.g, b.factor, b.magnet, b.stay = s.balls.g, s.balls.factor, s.balls.magnet, s.balls.stay
        stuck = b.on_body()
        self._measure_burden(dt)
        burden = self.burden
        self.pinned = b.stuck_to_room()
        for x in s.balls.all_items:  # a thrown ball never sticks to the one who threw it straight away
            if x.kind != FLYING or x.age > 1.5:
                x.owner = ''
        wanted = np.zeros(2)
        if running and not self.caught:
            self._player_throws(dt)
            wanted = self._think(dt, burden, stuck)
        self.wish = wanted
        wanted = self._movement(wanted)
        self.target *= math.exp(-dt * 5)
        self.jerk += (self.target - self.jerk) * (1 - math.exp(-dt * 9))
        self.part_load = dict(NOTHING_STUCK)
        for x in stuck:
            n = k.names[x.bones]
            if '.' in n:
                q = n[-1] + ('leg' if n[:-2] in ('thigh', 'shin', 'foot', 'toe') else 'arm')
                self.part_load[q] = min(1.0, self.part_load[q] + 0.55 * b.weight(x))
        held = b.stuck()
        for g, n in ((ARM_L, 'Larm'), (ARM_R, 'Rarm'), (LEG_L, 'Lleg'), (LEG_R, 'Rleg')):
            if g in held:
                self.part_load[n] = max(self.part_load[n], b.hold(g))
        self.v += (wanted - self.v) * (1 - math.exp(-dt * 7))
        self.led = not (self.on_ground or self.lying > 0 or self.caught) and b.legs_free()
        physics = P.active and not self.led
        if not physics:  # otherwise the physics decide where she is
            p = self.pos[:2] + self.v * dt
            u = p - [s.x, s.y]
            l = float(np.hypot(*u))
            if l < 0.62:
                p = p + u / max(l, 0.01) * min(0.62 - l, 2.5 * dt)
            self.pos[:2] = np.clip(p, [-s.half_width + 0.4, -s.half_length + 0.4], [s.half_width - 0.4, s.half_length - 0.4])
            s.pillars.push_out(self.pos, 0.24)
        speed, turn = float(np.hypot(*self.v)), 0.0
        if self.lying <= 0.3 or speed > 0.3 and not self.on_ground:
            look = math.atan2(-self.v[0], self.v[1]) if speed > 1.2 else math.atan2(self.pos[0] - s.x, s.y - self.pos[1])
            d = (look - k.facing + math.pi) % (2 * math.pi) - math.pi
            turn = d * (1 - math.exp(-dt * 8 * (1 - 0.7 * burden)))
        if self.pinned:  # stuck: the body can only turn a little further
            if self.locked_facing is None:
                self.locked_facing = k.facing
            lim = 0.12 if self.pinned & {TORSO, HEAD} else (0.75, 0.75, 0.35, 0.2, 0.12)[min(4, len(self.pinned))]
            turn = self.locked_facing + float(np.clip(k.facing + turn - self.locked_facing, -lim, lim)) - k.facing
        else:
            self.locked_facing = None
        k.facing += turn
        self._fall_or_rise(dt, running)
        pressure = ((), (), ())
        if stuck and not physics:
            pressure = tuple(np.array(x) for x in zip(*((x.bones, x.rel, x.r) for x in stuck)))
        if physics:
            k.push *= 0
        k.gentle = not physics
        k.animate(dt, speed, burden, self.part_load, 0.0, 0.0, self.lying, 0.0, self.jerk, self.rise, 0.0, pressure)
        self._physics(dt, stuck)
        self.previous = (k.M.copy(), self.pos.copy())
        self._catch_balls(stuck)
        b.update(dt, self.pos, 0.0 if physics else turn)
        b.newly_stuck = []
        self.is_stuck = P.active and (self.on_ground or bool(self.pinned))  # then the player has to give way
        place = self.pos.copy()
        self.separate(dt, running)
        if physics:
            self.pos = place
        else:
            self.pos[:2] = np.clip(self.pos[:2], [-s.half_width + 0.4, -s.half_length + 0.4], [s.half_width - 0.4, s.half_length - 0.4])
            s.pillars.push_out(self.pos, 0.24)
        if self.caught and running:
            self.rest -= dt
        if running and not self.caught and burden >= FULL and b.shield <= 0:
            self.caught = True
            self.wins += 1
            self.rest = 3.5
            s.rival_caught()
        return burden

    def draw_cross(self, playing):
        self.cross.show() if playing else self.cross.hide()
        self.bar['frameColor'] = (1, 0.2, 0.2, 0.9) if self.empty else (0.55, 0.9, 1, 0.95)
        self.bar.setScale(max(0.001, self.energy), 1, 1)

    def text(self):
        return f'Round {self.wins + (not self.caught)}', f'opponent {int(self.burden * 100)} %   ·   BEST {int(self.s.best_scores["tag"])}'
