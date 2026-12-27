"""Shoes and stockings: selectable independently of the outfit. The meshes (right side only, the left is mirrored) are built by tools/shoemaker.py.
New model: write a function there, build it and add a line to SHOES here."""

import os
import numpy as np
from panda3d.core import LVector4f, PTA_LVecBase4f, TransparencyAttrib
from outfits import MATERIAL, OUTFITS, _ease_in

LEG_MATERIALS = {
    **MATERIAL,
    'Fishnet': (0.75, 0, 0, -7, 0),
    'Nylon': (0.55, 0.1, 0, -8, 0),
    'Snake': (0.40, 0, 0.30, -9, 0),
    'Leopard': (0.28, 0, 0.85, -10, 0),
    'Holo': (0.30, 0, 0.60, -11, 0),
}  # only for shoes and stockings; fishnet and nylon are really see-through
SEE_THROUGH = 'Fishnet', 'Nylon'
S, SILVER = (0.022, 0.023, 0.027), (0.76, 0.77, 0.83)
ALL = ('Upper', 'Heel & Sole', 'Straps & Laces', 'Metal')


def _s(name, title, colors, materials, platform=0.0, zones=ALL, mesh=None):
    return dict(
        name=name, mesh=mesh or name, title=title, zones=zones, colors=colors, materials=materials, platform=platform
    )


OR, RM = (ALL[0], ALL[1], None, None), (ALL[0], ALL[1], None, ALL[3])
SHOES = [
    _s(None, 'Barefoot', [S] * 4, ['Leather'] * 4, zones=(None,) * 4),
    _s('pumps', 'Pointed Pumps', [S, S, S, SILVER], ['Leather', 'Patent', 'Leather', 'Metallic'], zones=OR),
    _s(
        'strappy',
        'Strappy Sandal',
        [(0.62, 0.42, 0.32), (0.60, 0.40, 0.30), S, SILVER],
        ['Leather', 'Leather', 'Leather', 'Metallic'],
        zones=RM,
    ),
    _s('platform', 'Platform Straps', [S, S, S, SILVER], ['Fabric', 'Fabric', 'Leather', 'Metallic'], 0.040, RM),
    _s(
        'maryjane',
        'Mary Jane',
        [S, (0.50, 0.008, 0.015), S, SILVER],
        ['Patent', 'Metallic', 'Patent', 'Metallic'],
        zones=RM,
    ),
    _s(
        'mule',
        'Metallic Mule',
        [(0.010, 0.040, 0.46), (0.010, 0.034, 0.36), S, SILVER],
        ['Metallic', 'Metallic', 'Leather', 'Metallic'],
        zones=RM,
    ),
    _s(
        'gladiator',
        'Glitter Gladiator',
        [(0.62, 0.44, 0.38), (0.42, 0.22, 0.12), (0.60, 0.44, 0.38), SILVER],
        ['Glitter', 'Leather', 'Matte', 'Metallic'],
    ),
    _s('mesh', 'Mesh Bootie', [(0.012, 0.012, 0.014), S, S, SILVER], ['Nylon', 'Patent', 'Matte', 'Metallic']),
    _s(
        'fishnet',
        'Fishnet Bootie',
        [(0.010, 0.010, 0.012), S, S, S],
        ['Fishnet', 'Fabric', 'Matte', 'Fabric'],
        zones=ALL[:3] + (None,),
    ),
    _s('ankle_boot', 'Ankle Boot', [S, S, S, SILVER], ['Leather', 'Patent', 'Leather', 'Metallic'], zones=OR),
    _s('laced', 'Platform Lace-up', [S, S, S, SILVER], ['Patent', 'Patent', 'Matte', 'Metallic'], 0.052),
    _s('ankle', 'Ankle-strap Pumps', [S, S, S, SILVER], ['Leather', 'Patent', 'Leather', 'Metallic'], zones=RM),
    _s('double_strap', 'Double Strap Boot', [S, S, S, SILVER], ['Leather', 'Leather', 'Leather', 'Metallic'], 0.068),
    _s(
        'block_heel',
        'Block Heel Boot',
        [(0.52, 0.006, 0.010), (0.50, 0.006, 0.010), (0.50, 0.006, 0.010), (0.80, 0.56, 0.26)],
        ['Patent', 'Patent', 'Matte', 'Metallic'],
        0.034,
    ),
    _s(
        'peep_strap',
        'Peep-toe Lace-up',
        [(0.040, 0.012, 0.012), (0.030, 0.010, 0.010), S, (0.40, 0.40, 0.43)],
        ['Patent', 'Patent', 'Matte', 'Metallic'],
    ),
    _s(
        'peep_smooth',
        'Peep-toe Bootie',
        [(0.80, 0.80, 0.81), (0.78, 0.78, 0.79), S, SILVER],
        ['Leather', 'Leather', 'Leather', 'Metallic'],
        zones=RM,
    ),
    _s(
        'cross_strap',
        'Cross Strap Boot',
        [S, S, S, (0.80, 0.56, 0.26)],
        ['Leather', 'Leather', 'Leather', 'Metallic'],
        0.036,
    ),
    _s(
        'holo',
        'Holo Bootie',
        [(0.010, 0.010, 0.012), S, S, SILVER],
        ['Fishnet', 'Holo', 'Matte', 'Metallic'],
        mesh='mesh',
    ),
    _s('overknee', 'Over-knee Boots', [S, S, S, SILVER], ['Leather', 'Patent', 'Leather', 'Metallic'], zones=OR),
    _s('buckled', 'Buckle Boots', [S, S, S, SILVER], ['Patent', 'Patent', 'Patent', 'Metallic']),
    _s('high_platform', 'Platform Boots', [S, S, S, SILVER], ['Leather', 'Leather', 'Leather', 'Metallic'], 0.040),
    _s(
        'laced_high',
        'Lace-up Boots',
        [(0.80, 0.80, 0.83), (0.78, 0.78, 0.81), (0.80, 0.80, 0.83), SILVER],
        ['Patent', 'Patent', 'Matte', 'Metallic'],
    ),
    _s(
        'snake',
        'Snake Boots',
        [(0.62, 0.60, 0.58), (0.52, 0.36, 0.24), S, SILVER],
        ['Snake', 'Leather', 'Leather', 'Metallic'],
        zones=OR,
    ),
    _s(
        'snake_platform',
        'Snake Platforms',
        [(0.50, 0.50, 0.51), S, S, SILVER],
        ['Snake', 'Fabric', 'Matte', 'Metallic'],
        0.062,
    ),
    _s(
        'leo_laced',
        'Leopard Lace-up',
        [(0.50, 0.215, 0.065), S, S, SILVER],
        ['Leopard', 'Patent', 'Matte', 'Metallic'],
        0.075,
    ),
    _s(
        'leo_platform',
        'Leopard Platforms',
        [(0.56, 0.20, 0.040), (0.56, 0.20, 0.040), S, SILVER],
        ['Leopard', 'Leopard', 'Matte', 'Metallic'],
        0.055,
        OR,
    ),
    _s('buckled_platform', 'Laces & Buckles', [S, S, S, SILVER], ['Leather', 'Patent', 'Matte', 'Metallic'], 0.040),
]
NR = {s['name']: i for i, s in enumerate(SHOES)}
LEG_ZONE, BU, SN = 'Stocking', 'Band', 'Lacing'
STOCKINGS = [  # top = height of the edge (m), band = width of the band
    dict(title='None', zones=(None,) * 4, colors=[S] * 4, materials=['Matte'] * 4),
    dict(
        title='Ankle Socks',
        top=0.150,
        waistband=0.018,
        zones=(LEG_ZONE, BU, None, None),
        colors=[(0.75, 0.75, 0.78)] * 2 + [S, SILVER],
        materials=['Fabric', 'Ribbed', 'Matte', 'Metallic'],
    ),
    dict(
        title='Knee Socks',
        top=0.470,
        waistband=0.022,
        zones=(LEG_ZONE, BU, None, None),
        colors=[(0.75, 0.75, 0.78)] * 2 + [S, SILVER],
        materials=['Fabric', 'Ribbed', 'Matte', 'Metallic'],
    ),
    dict(
        title='Over-knees',
        top=0.640,
        waistband=0.030,
        zones=(LEG_ZONE, BU, None, None),
        colors=[S, S, S, SILVER],
        materials=['Matte', 'Ribbed', 'Matte', 'Metallic'],
    ),
    dict(
        title='Slanted Over-knees',
        top=0.0,
        waistband=0.004,
        zones=(LEG_ZONE, BU, None, None),
        colors=[S, (0.045, 0.047, 0.053), S, SILVER],
        materials=['Silk', 'Leather', 'Matte', 'Metallic'],
    ),
    dict(
        title='Hold-ups',
        top=0.715,
        waistband=0.060,
        zones=(LEG_ZONE, BU, None, None),
        colors=[(0.012, 0.012, 0.014)] * 2 + [S, SILVER],
        materials=['Nylon', 'Lace', 'Matte', 'Metallic'],
    ),
    dict(
        title='Fishnets',
        top=0.715,
        waistband=0.045,
        zones=(LEG_ZONE, BU, None, None),
        colors=[(0.010, 0.010, 0.012)] * 2 + [S, SILVER],
        materials=['Fishnet', 'Matte', 'Matte', 'Metallic'],
    ),
    dict(
        title='Laced Back',
        top=0.675,
        waistband=0.012,
        zones=(LEG_ZONE, BU, SN, 'Metal'),
        colors=[S, S, S, SILVER],
        materials=['Matte', 'Patent', 'Matte', 'Metallic'],
    ),
]


def default_style(items):
    return [
        dict(title=o['title'], colors=[list(f) for f in o['colors']], materials=list(o['materials'])) for o in items
    ]


def chosen(settings, index, what):
    """What does she wear with outfit number `index`? -> model with its colours and materials. If the choice is -1, the outfit decides"""
    shoe = what == 'shoe'
    items = SHOES if shoe else STOCKINGS
    i = settings[what]
    if i >= 0:
        return i, settings[what + '_style'][i]
    o = OUTFITS[index]
    if not shoe:
        i = o.get('stocking', 0)
        s = default_style(items)[i]
        if i:
            s['colors'][0] = list(settings['style'][index]['colors'][0])
            s['materials'][0] = settings['style'][index]['materials'][0]
            s['colors'][1] = list(settings['style'][index]['colors'][2])
            s['materials'][1] = settings['style'][index]['materials'][2]
        return i, s
    i = NR[o.get('shoe', None if o.get('barefoot') else 'pumps')]
    s = default_style(items)[i]
    if i:
        s['colors'][0], s['materials'][0] = (
            list(settings['style'][index]['colors'][3]),
            settings['style'][index]['materials'][3],
        )
        s['colors'][1] = list(s['colors'][0])
    return i, s


JOINT = 0.200  # height (m) at which the foot part of a stocking ends


class MeshStore:
    """Reads the meshes on demand and adds the left side"""

    def __init__(self, folder, names, heads):
        self.d = np.load(os.path.join(folder, 'shoes.npz'))
        self.da = {}
        self.heads = heads
        self.names = names
        self.um = np.array(
            [
                names.index(n[:-2] + {'.L': '.R', '.R': '.L'}[n[-2:]]) if n[-2:] in ('.L', '.R') else i
                for i, n in enumerate(names)
            ]
        )

    def fetch(self, name):
        if name not in self.da:
            q = {k: self.d[f'{name}.{k}'] for k in ('v', 'n', 'i', 'w', 'kl', 'uv', 't')}
            v, n = q['v'] / 1e5, q['n'] / 127.0
            m = np.array([-1, 1, 1])
            w = q['w'] / 255.0
            w = w / w.sum(1, keepdims=True)
            self.da[name] = dict(
                vertex=np.concatenate([v, v * m]),
                normal=np.concatenate([n, n * m]),
                texcoord=np.concatenate([q['uv'], q['uv'] * [-1, 1]]).astype('f4'),
                gi=np.concatenate([q['i'], self.um[q['i']]]).astype('f4'),
                gw=np.concatenate([w, w]),
                kl=np.concatenate([q['kl'], q['kl']]).astype('f4'),
                t=np.concatenate([q['t'].astype('i8'), q['t'][:, ::-1].astype('i8') + len(v)]),
            )
        return dict(self.da[name])

    def tube(self, name):
        """height up to which the shaft encloses the leg (low shoes: none)"""
        q = self.fetch(name)
        k = (q['kl'][:, 0] < 0.5) & (q['vertex'][:, 0] > 0)
        f = (q['texcoord'][k, 0] * 16).astype(int) % 16
        z = q['vertex'][k, 2]
        top = np.percentile([z[f == i].max() if (f == i).any() else -1.0 for i in range(16)], 20) - 0.014
        return top if top > 0.15 else -9.0

    def base_form(self):
        """the pumps as shoes_* for the body cones"""
        q = self.fetch('pumps')
        return dict(
            shoes_v=q['vertex'].astype('f4'),
            shoes_n=q['normal'].astype('f4'),
            shoes_uv=q['texcoord'],
            shoes_i=q['gi'].astype('u1'),
            shoes_w=q['gw'].astype('f4'),
            shoes_t=q['t'].astype('u4'),
        )

    def _level_with_leg(self, name, q):
        """Moves the top of the foot part in or out until it lies exactly on the continued surface of the leg part and lets it follow the same bones"""
        v, n, z = q['vertex'], q['normal'], q['vertex'][:, 2]
        key = name + ' level'
        if key not in self.da:
            leg = self.fetch('stocking_leg')
            t = leg['t'].astype(int)
            t = t[leg['vertex'][t][:, :, 2].min(1) < JOINT + 0.03]
            T = leg['vertex'][t]
            m = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            C, m = T.mean(1), m / np.maximum(np.linalg.norm(m, axis=1), 1e-12)[:, None]
            out, gi, gw = v.copy(), q['gi'].copy(), q['gw'].copy()
            for i in np.nonzero(z > JOINT - 0.035)[0]:
                k = int(((C - v[i]) ** 2).sum(1).argmin())
                slope = float(m[k] @ n[i])
                way = float(m[k] @ (C[k] - v[i])) / slope if abs(slope) > 0.5 else 0.0
                out[i] += n[i] * np.clip(way, -0.004, 0.004) * np.clip((z[i] - JOINT + 0.035) / 0.028, 0, 1)
                if z[i] > JOINT - 0.004:
                    j = t[k][((T[k] - v[i]) ** 2).sum(1).argmin()]
                    gi[i], gw[i] = leg['gi'][j], leg['gw'][j]
            self.da[key] = out, gi, gw
        return self.da[key]

    def stocking(self, kind, flat, net=False):
        """Parts of the stocking, cut to size: kl = distance to the edge, distance to the band"""
        o = STOCKINGS[kind]
        parts = []
        for name in ('stocking_flat' if flat else 'stocking_heel', 'stocking_leg'):
            q = self.fetch(name)
            v = q['vertex']
            x, z = abs(v[:, 0]), v[:, 2]
            top = np.full(len(v), o['top'])
            if not o['top']:  # for the cutout body: high outside, low inside
                zz = [self.heads[self.names.index(n)] for n in ('foot.R', 'shin.R', 'thigh.R')]
                top = 0.565 + 0.31 * _ease_in(
                    np.clip((x - np.interp(z, [k[2] for k in zz], [abs(k[0]) for k in zz])) / 0.075, -1, 1), -0.9, 1.15
                )
            edge = (top - z) * (0.8 if not o['top'] else 1.0)
            if o['zones'][2]:  # open at the back, the edge swings from eyelet to eyelet
                u = q['texcoord']
                b = u[:, 0] * 2 * np.pi
                there = np.pi - abs((b + np.pi) % (2 * np.pi) - np.pi)
                r = np.interp(z, [0.35, 0.50, 0.68], [0.050, 0.054, 0.068])
                distance = (
                    0.004
                    + 0.018 * np.sqrt(np.clip((z - 0.385) / 0.09, 0, 1))
                    + 0.0022 * np.cos(2 * np.pi * (z - 0.375) / 0.028)
                )
                edge = np.minimum(edge, np.maximum(there * r - distance, 0.385 - z))
            if name != 'stocking_leg' and not net:
                q['vertex'] = (
                    q['vertex'] - q['normal'] * (0.0012 * np.clip((z - 0.194) / 0.008, 0, 1))[:, None]
                )  # the foot is tucked under the leg part
            if net and name != 'stocking_leg':  # nets and nylon: both parts meet at the same height above the skin
                q['vertex'], q['gi'], q['gw'] = self._level_with_leg(name, q)
            joint = (z - JOINT) * (1 if name == 'stocking_leg' else -1)  # foot and leg part meet here, hardly overlapping
            if net:  # soft change-over in the strip that both parts cover
                joint = (z - JOINT - 0.0035) * (1 if name == 'stocking_leg' else -1) + 0.0015
            q['kl'] = np.c_[edge, edge - o['waistband'], np.zeros(len(v)), joint + (0.0 if net else 0.0005)]
            parts.append(q)
        if o['zones'][2]:
            parts.append(dict(self.fetch('stocking_cord'), cord=True))
        return parts


class Footwear:
    """Shoes and stockings of one character"""

    def __init__(self, game, character):
        self.s = game
        self.knot = character.attachNewNode('footwear')
        self.foot_nodes = [character.find('**/' + n) for n in ('foot_high', 'foot_flat')]
        self.support = None
        self.pta = {k: [PTA_LVecBase4f([LVector4f(0)] * 4) for _ in range(2)] for k in ('shoe', 'stocking')}

    def apply(self, settings, index, body=None):
        i, style = chosen(settings, index, 'shoe')
        j, st2 = chosen(settings, index, 'stocking')
        o = OUTFITS[index]
        flat = i == 0
        net = [  # is the main part of shoe and stocking a net?
            bool(n) and s['materials'][0] in SEE_THROUGH for n, s in ((i, style), (j, st2))
        ]
        new = (i, j, bool(o.get('foot')), o.get('shaft_to', 9.0), *net)
        for k, s in (('shoe', style), ('stocking', st2)):
            for n in range(4):
                m = LEG_MATERIALS[s['materials'][n]]
                self.pta[k][0][n] = LVector4f(*s['colors'][n], m[4])
                self.pta[k][1][n] = LVector4f(*m[:4])
        self.step = (
            ('sock' if j or o.get('foot') else 'barefoot')
            if flat
            else 'platform' if SHOES[i]['platform'] else SHOES[i].get('step', 'heels')
        )  # footstep sound; flat shoes: step='step'
        if body is not None:
            q = self.s.shoe_meshes.fetch(SHOES[i]['mesh'])['vertex'] if i else np.zeros((0, 3))
            body.put_on_shoes(flat, SHOES[i]['platform'], q[q[:, 0] > 0].astype(float))
        if new == self.support:
            return
        self.support = new
        S = self.s
        self.knot.getChildren().detach()
        for n, p in enumerate(self.foot_nodes):
            p.show() if n == flat else p.hide()

        def add_mesh(q, fabric, k):
            q = dict(q)
            q.pop('cord', None)
            p = S.make_mesh('footwear', q.pop('t'), **q)
            p.reparentTo(self.knot)
            p.setShader(S.sh['character'])
            p.setTwoSided(True)
            p.setShaderInputs(
                fabric=fabric,
                image=S.skin_tex,
                shaft_to=float(o.get('shaft_to') or (pants + 0.012 if pants and fabric == 9 else 9.0)),
            )
            if k and net[k == 'stocking']:
                p.setTransparency(TransparencyAttrib.MAlpha)
                p.setBin('transparent', 0)
                p.setDepthWrite(False)  # foot and leg part fade into each other
            if k:
                p.setShaderInputs(color=self.pta[k][0], kind=self.pta[k][1])
            S._everywhere(p)

        tube = S.shoe_meshes.tube(SHOES[i]['mesh']) if i else -9.0
        pants = o.get('pants')  # trousers: hem below which stockings disappear
        if j and not pants:
            tube = max(tube, min((STOCKINGS[j]['top'] or 0.57) - 0.012, 0.37 if STOCKINGS[j]['zones'][2] else 9.0))
        if o.get('shaft_to'):
            tube = -9.0
        self.knot.getParent().setShaderInput('boot_to', float(tube))
        self.knot.setShaderInput('foot_bend', LVector4f(*((0.20, 0.16, 1.40, 0.12) if flat else (0.21, 0.06, 0.785, 0.111))))
        self.knot.getParent().setShaderInput(
            'net_to',
            float(
                max(
                    (STOCKINGS[j]['top'] or 0.565) if net[1] else -9.0,
                    S.shoe_meshes.tube(SHOES[i]['mesh']) + 0.02 if net[0] else -9.0,
                )
            ),
        )
        self.knot.getParent().setShaderInput(
            'stocking_to',
            (
                min(
                    (STOCKINGS[j]['top'] or 0.565) - 0.02,
                    0.20 if pants else 0.33 if o.get('shaft_to') else 9.0,
                    0.36 if STOCKINGS[j]['zones'][2] else 9.0,
                )
                if j and not net[1]
                else 0.19 if o.get('foot') else -9.0
            ),
        )  # below that the skin is left out, otherwise it flashes through at the joint
        if j:
            for q in S.shoe_meshes.stocking(j, flat, net[1]):
                add_mesh(q, 3 if q.get('cord') else 9, 'stocking')
        if o.get('foot'):  # the suit reaches into the shoe
            for name in ('stocking_flat' if flat else 'stocking_heel', 'stocking_leg'):
                q = S.shoe_meshes.fetch(name)
                leg = name == 'stocking_leg'
                q['kl'] = np.zeros((len(q['vertex']), 4))
                q['kl'][:, :2] = np.maximum(0.02 * (not leg), 0.285 - q['vertex'][:, 2:3])
                q['vertex'] = q['vertex'] + q['normal'] * (0.0002 if leg else 0.0006)
                add_mesh(q, 9, None)
        if i:
            add_mesh(S.shoe_meshes.fetch(SHOES[i]['mesh']), 3, 'shoe')
