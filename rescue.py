"""The rescue mission mode: further ahead a second woman is stuck to the wall. Run to her, tear the balls off and escort her to the gate.
She has a body and balls of her own and can be hit again on the way."""

import copy, math, random
from types import SimpleNamespace
import numpy as np
from panda3d.core import LVector3f, LVector4f, NodePath, PTA_LVecBase4f
from balls import Ball, Balls, FLYING, ON_BODY, FREE, HALF_WIDTH
from traps import box, RED
from menu import HAIR, SKIN, default_settings
from runner import hand_over_body
from shoes import Footwear
from outfits import SHEER_OUTFIT, MATERIAL, OUTFITS

REACH, STUCK_FROM = 1.25, 4  # the player has to be this close; with this many balls the rescued woman is stuck again
NOTHING_STUCK = dict(Lleg=0.0, Rleg=0.0, Larm=0.0, Rarm=0.0)


class Rescue:
    def __init__(self, game):
        self.s = s = game
        self.pta, self.cones = PTA_LVecBase4f([LVector4f(0)] * 72), PTA_LVecBase4f([LVector4f(0)] * 96)
        self.character = s.character.copyTo(s.render)
        self.character.setName('rescued')
        for n in ('runner', 'outfit', 'footwear'):
            self.character.find(n).removeNode()
        self.footwear = Footwear(s, self.character)
        self.meshes = self.character.attachNewNode('outfit')
        self.color, self.kind = (PTA_LVecBase4f([LVector4f(0)] * 4) for _ in range(2))
        self.character.setShaderInputs(
            bones=self.pta,
            color=self.color,
            kind=self.kind,
            spring=PTA_LVecBase4f([LVector4f(0)] * 5),
            studio=0.0,
            pov=0.0,
        )
        self.marker = s.traps.add_mesh(
            s.render,
            [
                box(a, b, RED)
                for a, b in (
                    ((-0.75, -0.75, 0), (0.75, -0.70, 0.01)),
                    ((-0.75, 0.70, 0), (0.75, 0.75, 0.01)),
                    ((-0.75, -0.75, 0), (-0.70, 0.75, 0.01)),
                    ((0.70, -0.75, 0), (0.75, 0.75, 0.01)),
                )
            ],
            green=True,
            glow=3.0,
            mirrored=False,
        )
        self.pillar = [
            SimpleNamespace(pos=np.zeros(3), r=0.21 / 0.8, z=z) for z in (0.22, 0.55, 0.9, 1.25, 1.55)
        ]  # her body as an obstacle when the player falls next to her
        self.k = None
        self.outfit = 0
        self.set_visible(False)

    def set_visible(self, active):
        self.character.show() if active else self.character.hide()
        self.marker.show() if active and not self.free else self.marker.hide()

    free = False

    def dress(self):
        """A different outfit, skin and hair colour than the player's"""
        s = self.s
        index = random.choice([i for i in range(1, len(OUTFITS)) if i not in (s.settings['outfit'], self.outfit)])
        self.outfit = index
        for p in self.meshes.getChildren():
            p.removeNode()
        if self.k is None:
            self.k = copy.deepcopy(s.body)
        self.k.set_clothing(None)
        s.sew(index, self.meshes, self.k)
        g = default_settings()
        self.footwear.apply(g, index, self.k)
        style = default_settings()['style'][index]
        for i in range(4):
            m = MATERIAL[style['materials'][i]]
            self.color[i] = LVector4f(*style['colors'][i], m[4])
            self.kind[i] = LVector4f(*m[:4])
        s.hairstyles.apply(s, self.character, random.randrange(5), self.k)
        skin, hair = (random.choice([i for i in range(n) if i != s.settings[w]]) for n, w in ((5, 'skin'), (6, 'hair')))
        self.character.setShaderInputs(
            oil=0.0,
            sheer=0.5 if index == SHEER_OUTFIT else 0.0,
            skin_tone=LVector4f(*SKIN[skin][1], 1),
            hair_tone=LVector4f(*HAIR[hair][1]),
        )

    def reset(self):
        self.count = 0
        self.waiting = False
        self.capture(38.0)

    def capture(self, y):
        """the next one is stuck with her back to the wall"""
        s = self.s
        self.dress()
        q = s.rng.choice((-1, 1))
        k = self.k
        self.pos = np.array([q * (HALF_WIDTH - 0.42), y, 0.0])
        self.v = np.zeros(2)
        self.free = False
        self.waiting = False
        k.facing = q * math.pi / 2
        k.push[:] = 0
        k.last = k.hold = k.shown_pose = k.fix['stand']
        k.blend = 1.0
        k.stand_z = None
        k.eyes = None
        self.jerk = self.target = self.strength = 0.0
        self.last = ''
        self.time = 0.0
        self.part_load = dict(NOTHING_STUCK)
        k.animate(1 / 60, 0.0, 0.3, self.part_load)
        self.balls = b = Balls(k)
        self.rest = max(35.0, 62.0 - 5 * self.count)
        self.near = False
        for n, h in (('hand.L', 0), ('hand.R', 0), ('thigh.L', 0.3), ('shin.R', 0.2), ('spine02', 0), ('shin.L', 0.25))[
            : 5 + (self.count > 1)
        ]:
            p = k.to_world(k.index[n], k.heads[k.index[n]]) + self.pos + [q * 0.16, s.rng.uniform(-0.08, 0.08), -h]
            x = Ball(p, target=s.rng.uniform(0.20, 0.25), r=0.13)
            x.wall_fixed = True
            b.all_items.append(x)
            b.stick(x, self.pos)
        self.marker.setPos(float(self.pos[0] - q * 0.45), y, 0)
        s.gate_y = 1e9
        self.is_stuck = True

    # ---- Flow
    def update(self, dt, running):
        s, k, b = self.s, self.k, self.balls
        self.time += dt
        start = np.array([s.x, s.y]) - self.pos[:2]
        distance = float(np.hypot(*start))
        stuck = b.on_body()
        if self.free and not self.is_stuck and len(stuck) >= STUCK_FROM:
            self.is_stuck = True
            self.strength = 0.0
            s.info_time = 2.2
            s.t_info.setText('She is stuck again - help her!')
        self.near = running and self.is_stuck and distance < REACH and s.struggle <= 0 and not s.on_ground
        if not self.free and running:
            old = self.rest
            self.rest -= dt
            if old > 0 >= self.rest:
                s.info_time = 2.5
                s.t_info.setText("Time's up!  Rapid fire")
                s.play_sound('gate', 0.8, 0.7)
        # Setting free: A and D in turn, each full bar tears off one ball
        if self.near:
            taps, s.taps = s.taps, []
            self.strength = max(0.0, self.strength - 0.08 * dt)
            for n in taps:
                if n != self.last:
                    self.last = n
                    self.strength += s.rng.uniform(0.14, 0.20)
                    s.jerk = -0.7 if n == 'left' else 0.7
                    self.target = -s.jerk
                    s.voice('effort', 0.45, s.voice_rng.uniform(1.2, 2.0))
                    [setattr(x, 'wobble', max(x.wobble, 0.5)) for x in stuck]
            if self.strength >= 1 and stuck:
                x = max(stuck, key=lambda x: x.r)
                b.drop(x)
                self.strength = 0.0
                s.play_sound('release', 0.9, place=x.pos)
                stuck = b.on_body()
        if self.is_stuck and len(stuck) <= (0 if not self.free else 1):
            self.is_stuck = False
            if not self.free:
                self.free = True
                s.gate_y = max(self.pos[1], s.y) + 38.0
                self.marker.hide()
                s.play_sound('gate', 0.7)
                s.info_time = 3.0
                s.t_info.setText('She is free!  Take her to the gate')
            b.shield = 2.0
        elif (
            self.is_stuck
            and not self.near
            and self.time % 2.6 < 0.9
            and int(self.time * 6) != int((self.time - dt) * 6)
        ):
            self.target = random.choice((-0.8, 0.8))  # she tugs herself, too
        self.target *= math.exp(-dt * 5)
        self.jerk += (self.target - self.jerk) * (1 - math.exp(-dt * 9))
        # run along: diagonally behind the player, on the side with more room
        burden = b.burden()
        self.part_load = dict(NOTHING_STUCK)
        for x in stuck:
            n = k.names[x.bones]
            if '.' in n:
                q = n[-1] + ('leg' if n[:-2] in ('thigh', 'shin', 'foot', 'toe') else 'arm')
                self.part_load[q] = min(1.0, self.part_load[q] + 0.55 * b.weight(x))
        wanted = np.zeros(2)
        if not self.is_stuck:
            if self.waiting:
                z = self.target_spot
            else:
                z = np.array(
                    [np.clip(s.x - 0.95 * (np.sign(s.x) or 1), -HALF_WIDTH + 0.5, HALF_WIDTH - 0.5), s.y - 0.7]
                )
            u = z - self.pos[:2]
            l = float(np.hypot(*u))
            wanted = u / max(l, 0.01) * min(5.4 * (1 - 0.5 * burden), max(0.0, l - 0.12) * 3.2)
        elif self.free or True:
            wanted[:] = 0
        self.v += (wanted - self.v) * (1 - math.exp(-dt * 7))
        p = self.pos[:2] + self.v * dt
        u = p - [s.x, s.y]
        l = float(np.hypot(*u))
        if l < 0.62 and not self.is_stuck and s.lying < 0.5:
            p = p + u / max(l, 0.01) * min(0.62 - l, 2.5 * dt)
        self.pos[:2] = np.clip(p[0], -HALF_WIDTH + 0.36, HALF_WIDTH - 0.36), p[1]
        speed = float(np.hypot(*self.v))
        turn = 0.0
        if speed > 0.3:
            d = (math.atan2(-self.v[0], self.v[1]) - k.facing + math.pi) % (2 * math.pi) - math.pi
            turn = d * (1 - math.exp(-dt * 8))
            k.facing += turn
        for _ in range(1):
            wall = max(
                0.0,
                float((abs(np.r_[k.ka[:, 0], k.ke[:, 0]] + self.pos[0]) + np.r_[k.kr[:, 0], k.kr[:, 1]]).max())
                - HALF_WIDTH,
            )
            self.pos[0] -= math.copysign(min(wall, 3 * dt), self.pos[0])
        pressure = (
            (np.array([x.bones for x in stuck]), np.array([x.rel for x in stuck]), np.array([x.r for x in stuck]))
            if stuck
            else ((), (), ())
        )
        k.animate(
            dt,
            speed,
            min(1.0, burden + 0.25 * self.is_stuck),
            self.part_load,
            0.0,
            0.0,
            0.0,
            0.0,
            self.jerk,
            False,
            0.0,
            pressure,
        )
        # shots hit her too
        for x in [
            x
            for x in s.balls.all_items
            if x.kind == FLYING and not x.dying and x.age > 0.08 and abs(x.pos[1] - self.pos[1]) < 1.3
        ]:
            if b.shield <= 0 and len(stuck) < 8 and k.distance_to(x.pos - self.pos, True)[0][0] < x.r * 1.1:
                s.balls.all_items.remove(x)
                b.all_items.append(x)
                b.stick(x, self.pos)
                s.play_sound('can_stick', 0.7, place=x.pos)
                stuck = b.on_body()
        b.g, b.factor, b.size_factor = s.balls.g, s.balls.factor * 0.6, 1.0
        b.update(dt, self.pos, turn)
        self.separate(dt, running)
        if self.waiting and s.y - self.pos[1] > 16:
            self.capture(s.y + 46.0)
        return burden

    def separate(self, dt, running):
        """Bodies and balls of the two do not pass through each other: whoever can move gives way, and where balls touch they flatten each other"""
        s, k, b = self.s, self.k, self.balls
        if abs(s.y - self.pos[1]) > 3:
            return
        me = np.array([s.x, s.y, 0.0])
        is_hers, mine = b.on_body(), s.balls.on_body()
        low, away = 0.0, np.zeros(2)

        def tight(P, r, body, place, vz):
            nonlocal low, away
            if not len(P):
                return
            d, _, n = body.distance_to(np.array(P) - place)
            e = np.array(r) - d
            q = int(e.argmax())
            if e[q] > low:
                low = float(e[q])
                u = n[q][:2] * vz
                away = u / max(float(np.hypot(*u)), 0.01) if np.hypot(*u) > 0.2 else away

        tight([x.pos for x in is_hers], [x.r * 0.92 for x in is_hers], s.body, me, 1.0)  # her balls on the player
        tight([x.pos for x in mine], [x.r * 0.92 for x in mine], k, self.pos, -1.0)  # the player's balls on her
        m = (s.body.ka + s.body.ke) / 2 + me
        tight(list(m), list(s.body.kr.mean(1) + 0.02), k, self.pos, -1.0)  # body against body
        if low > 0:
            if not away.any():
                away = self.pos[:2] - me[:2]
                away = away / max(float(np.hypot(*away)), 0.01)
            if not self.is_stuck or self.free and s.ragdoll.active:  # if the player falls onto her, she slides aside
                p = self.pos[:2] + away * min(low, 5 * dt)
                w = b.w - 0.36
                q = float(np.clip(p[0], -w, w))
                if q != p[0]:
                    p[1] += (np.sign(self.pos[1] - s.y) or 1) * abs(
                        p[0] - q
                    )  # at the wall give way to the front or back
                self.v += away * min(1.0, 12 * dt)
                self.pos[:2] = q, p[1]
            elif running and not s.ragdoll.active:
                s.x -= float(away[0]) * min(low, 4 * dt)
                s.y -= float(away[1]) * min(low, 4 * dt)
                s.v = s.v * (1 - min(1, 8 * dt))
        for x in mine:
            for y in is_hers:
                v = y.pos - x.pos
                l = float(np.linalg.norm(v))
                if 1e-3 < l < x.r + y.r and len(x.planes) < 14 and len(y.planes) < 14:
                    n = v / l
                    w = float(n @ x.pos) + (l + (x.r**2 - y.r**2) / l) / 2
                    x.planes.append((n, w))
                    y.planes.append((-n, -w))

    def obstacles(self):
        """for the player's physics: solid balls while the other one is stuck"""
        if not self.is_stuck or abs(self.pos[1] - self.s.y) > 2.5:
            return []
        for q in self.pillar:
            q.pos = self.pos + [0, 0, q.z]
        return self.balls.on_body() + self.pillar

    def limit(self):
        """plane between the two: the balls of a fallen player stay in front of it"""
        u = np.array([self.s.x, self.s.y]) - self.pos[:2]
        l = float(np.hypot(*u))
        if not self.is_stuck or l > 2 or l < 0.1:
            return []
        n = np.array([*u / l, 0.0])
        return [(n, float(n @ self.pos) + 0.20)]

    def pass_gate(self):
        """At the gate: only counts once both are there"""
        s = self.s
        if self.is_stuck or self.waiting or abs(self.pos[1] - s.y) > 3.5:
            if not self.waiting and s.info_time <= 0:
                s.info_time = 1.2
                s.t_info.setText('Wait for her!' if not self.is_stuck else 'She is stuck - help her!')
            return False
        self.count += 1
        self.waiting = True
        self.target_spot = np.array([math.copysign(HALF_WIDTH - 0.6, self.pos[0]), s.gate_y + 1.6])
        s.t_info.setText(f'Rescued!  Total {self.count}')
        s.info_time = 3.0
        s.play_sound('gate', 0.9)
        for x in self.balls.on_body():
            self.balls.drop(x)
        self.balls.shield = 99.0
        away = sorted(s.balls.on_body(), key=lambda b: -b.r)[:3]
        [s.balls.drop(b) for b in away]
        s.gate_y = 1e9
        return True

    # ---- Drawing
    def draw(self):
        k = self.k
        self.character.setShaderInput('player_pos', LVector3f(*map(float, self.pos)))
        hand_over_body(k, self.pta, self.cones)

    def text(self):
        """(large at the top left, small ones below)"""
        d = self.pos[1] - self.s.y
        if self.waiting:
            return 'Rescued', f'Total {self.count}   -   BEST {int(self.s.best)}'
        if self.free:
            return f'{max(0, int(self.s.gate_y - self.s.y))} m', f'to the gate   -   rescued {self.count}'
        return (
            f'{abs(int(d))} m',
            f'to her   -   left: {int(max(0, self.rest)) // 60}:{int(max(0, self.rest)) % 60:02d}   -   rescued {self.count}',
        )
