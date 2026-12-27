"""Transfers CMU motion recordings (free to use) to the skeleton -> data/motion.npz"""

import sys, os, math

GAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, GAME)
import numpy as np
from runner import Body, rotation_between

Q = os.path.join(GAME, 'sources', 'cmu', 'data', '')
K = Body(np.load(os.path.join(GAME, 'data', 'character.npz')))
C = np.array(
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0.0]]
)  # recording (Y up, Z forward, X left) -> game (Z up, Y forward, X right)


def axis_rotation(c, a):
    a = np.radians(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    s, k = np.sin(a), np.cos(a)
    m = dict(
        X=[[o, z, z], [z, k, -s], [z, s, k]], Y=[[k, z, s], [z, o, z], [-s, z, k]], Z=[[k, -s, z], [s, k, z], [z, z, o]]
    )[c]
    return np.moveaxis(np.array(m), 2, 0)


def load(f):
    t = open(Q + f).read()
    h, mo = t.split('MOTION')
    st, name_, par, off, can = [], [], {}, {}, []
    for l in h.splitlines():
        p = l.split()
        if not p:
            continue
        if p[0] in ('ROOT', 'JOINT'):
            par[p[1]] = st[-1] if st else None
            st.append(p[1])
            name_.append(p[1])
        elif p[0] == 'End':
            st.append('_')
        elif p[0] == 'OFFSET' and st[-1] != '_':
            off[st[-1]] = np.array(p[1:], float)
        elif p[0] == 'CHANNELS':
            can += [(st[-1], c) for c in p[2:]]
        elif p[0] == '}':
            st.pop()
    z = mo.strip().splitlines()
    dt = float(z[1].split()[-1])
    D = np.array([l.split() for l in z[2:]], float)[1:]  # frame 0 is the T-pose
    GRAVITY, P = {}, {}
    for n in name_:
        R, T = np.tile(np.eye(3), (len(D), 1, 1)), np.tile(off[n], (len(D), 1))
        for i, (b, c) in enumerate(can):
            if b != n:
                continue
            if c.endswith('rotation'):
                R = R @ axis_rotation(c[0], D[:, i])
            elif par[n] is None:
                T[:, 'XYZ'.index(c[0])] = D[:, i]
        if par[n] is None:
            GRAVITY[n], P[n] = R, T
        else:
            GRAVITY[n] = GRAVITY[par[n]] @ R
            P[n] = P[par[n]] + np.einsum('fij,j->fi', GRAVITY[par[n]], off[n])
    return name_, par, off, GRAVITY, P, dt


PAIR = {'root': 'Hips', 'spine03': 'Spine', 'spine01': 'Spine1', 'neck': 'Neck1', 'head': 'Head'}
for s, S in (('.L', 'Left'), ('.R', 'Right')):
    PAIR.update(
        {
            'clav' + s: S + 'Shoulder',
            'uarm' + s: S + 'Arm',
            'larm' + s: S + 'ForeArm',
            'hand' + s: S + 'Hand',
            'thigh' + s: S + 'UpLeg',
            'shin' + s: S + 'Leg',
            'foot' + s: S + 'Foot',
        }
    )
KIND = {
    'uarm': ('larm', 'ForeArm', 'Arm'),
    'larm': ('hand', 'Hand', 'ForeArm'),
    'thigh': ('shin', 'Leg', 'UpLeg'),
    'shin': ('foot', 'Foot', 'Leg'),
}


def quat(R):
    q = np.empty(R.shape[:-2] + (4,))
    for i in np.ndindex(R.shape[:-2]):
        m = R[i]
        w, v = np.linalg.eigh(
            np.array(
                [
                    [m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
                    [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
                    [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
                    [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]],
                ]
            )
        )
        x = v[:, -1]
        q[i] = [x[3], x[0], x[1], x[2]]
    return q


def local_rotations(GRAVITY, off, HEIGHT, settings):
    """Recording -> local bone rotations of the character for the chosen frames"""
    GRAVITY = {k: v[settings] for k, v in GRAVITY.items()}
    to_screen = len(GRAVITY['Hips'])
    # body parts: world rotation of the recording relative to the T-pose, plus compensation A-pose -> T-pose
    world = {}
    for k, q in PAIR.items():
        R = HEIGHT @ (C @ GRAVITY[q] @ C.T)
        kind, side = k.split('.')[0], k[-2:] if '.' in k else ''
        part_load = {'hand': 'larm'}.get(kind, kind)
        if part_load in KIND:
            z, zq, eq = KIND[part_load]
            S = 'Left' if side == '.L' else 'Right'
            u = K.heads[K.index[z + side]] - K.heads[K.index[part_load + side]]
            w = C @ off[S + zq]
            R = R @ rotation_between(u, w)
        world[k] = R
    local = np.tile(np.eye(3), (to_screen, len(K.names), 1, 1))
    whole = [None] * len(K.names)
    for i, k in enumerate(K.names):
        p = K.parents[i]
        whole[i] = world.get(k, whole[p] if p >= 0 else None)
        local[:, i] = whole[i] if p < 0 else np.swapaxes(whole[p], 1, 2) @ whole[i]
    return local


def neckline(f, from_, to, images, heads=None):
    """free section (seconds), facing forward at the start"""
    name_, par, off, GRAVITY, P, dt = load(f)
    w = np.linspace(from_ / dt, min(to / dt, len(GRAVITY['Hips']) - 1), images).round().astype(int)
    v = (GRAVITY['Hips'][w[0]] @ [0, 0, 1.0]) @ C.T
    if heads is not None:
        i = int(heads / dt)
        v = (P['Head'][i] - P['Hips'][i]) @ C.T  # on the floor: the direction hip -> head is forward
    d = math.atan2(v[0], v[1])
    c, s = math.cos(d), math.sin(d)
    q = quat(local_rotations(GRAVITY, off, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), w))
    for i in range(1, len(q)):
        q[i] *= np.where((q[i] * q[i - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    return q


def cycle(f, from_=0, n=40):
    name_, par, off, GRAVITY, P, dt = load(f)
    hip = P['Hips'] @ C.T
    foot = {s: P[S + 'Foot'] @ C.T for s, S in (('L', 'Left'), ('R', 'Right'))}
    running = hip[-1, :2] - hip[0, :2]
    forward = running / np.linalg.norm(running)
    scale = (K.heads[K.index['thigh.L'], 2] - 0.09) / (
        np.median(hip[:, 2] - np.minimum(foot['L'][:, 2], foot['R'][:, 2])) * 1.0
    )
    # beat: left foot furthest in front of the hip
    x = (foot['L'] - foot['R'])[:, :2] @ forward
    x = np.convolve(x, np.ones(5) / 5, 'same')
    find = lambda x: [
        i for i in range(4, len(x) - 4) if x[i] == x[max(0, i - 20) : i + 21].max() and x[i] > 0.5 * x.max()
    ]
    m, mr = find(x), find(-x)  # loop from the left or right step, whichever is in the recording

    def error(a, b):
        return sum(
            np.linalg.norm(GRAVITY[k][a] - GRAVITY[k][b])
            for k in (
                'Hips',
                'Spine1',
                'LeftArm',
                'RightArm',
                'LeftUpLeg',
                'RightUpLeg',
                'LeftLeg',
                'RightLeg',
                'LeftForeArm',
                'RightForeArm',
            )
        )

    a, b, half = min([(*q, 0) for q in zip(m, m[1:])] + [(*q, 1) for q in zip(mr, mr[1:])], key=lambda q: error(*q[:2]))
    L = b - a
    stride = np.linalg.norm(hip[b, :2] - hip[a, :2]) * scale
    duration = L * dt
    rotation_between = math.atan2(forward[0], forward[1])
    c, s = math.cos(rotation_between), math.sin(rotation_between)
    HEIGHT = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])  # looking towards +Y
    local = local_rotations(GRAVITY, off, HEIGHT, slice(None))
    q = quat(local[a : b + 1])
    for f_ in range(1, len(q)):
        q[f_] *= np.where((q[f_] * q[f_ - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    # close the loop: spread the difference between start and end evenly
    e = q[-1] * np.where((q[-1] * q[0]).sum(-1, keepdims=True) < 0, -1, 1)
    t = np.linspace(0, 1, L + 1)[:, None, None]
    q = q + (q[0] - e) * (t - 0.5)
    q[-1] = q[0]
    ground = np.percentile(np.minimum(P['LeftToeBase'] @ C.T[:, 2], P['RightToeBase'] @ C.T[:, 2]), 3)
    air = (
        np.clip(np.minimum(P['LeftToeBase'] @ C.T[:, 2], P['RightToeBase'] @ C.T[:, 2]) - ground, 0, None)[a : b + 1]
        * scale
    )
    air = np.where(air > 0.02, air - 0.02, 0)
    s = np.linspace(0, L, n, endpoint=False)
    i0 = s.astype(int)
    w = (s - i0)[:, None, None]
    q = q[i0] * (1 - w) + q[i0 + 1] * w
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    air = np.interp(s, np.arange(L + 1), air)
    if half:
        q, air = np.roll(q, n // 2, 0), np.roll(air, n // 2)
    print(
        f'{f}: cycles {len(m)}, loop {L} frames = {duration:.2f} s, stride {stride:.2f} m, speed {stride/duration:.2f} m/s, error {error(a,b):.2f}, airborne {air.max():.3f}'
    )
    return q, stride, stride / duration, air


if __name__ == '__main__':
    off = {}
    for name, f in (
        ('walk', '007/07_01.bvh'),
        ('jog', sys.argv[1] if len(sys.argv) > 1 else '035/35_17.bvh'),
        ('sprint', '009/09_02.bvh'),
    ):
        q, stride, speed, air = cycle(f)
        off.update(
            {
                name + '_q': q.astype('f4'),
                name + '_stride': stride,
                name + '_speed': speed,
                name + '_air': air.astype('f4'),
            }
        )
    for name, a in dict(
        fall=('090/90_16.bvh', 2.35, 4.15, 28, 4.0),
        rise=('139/139_17.bvh', 3.3, 5.3, 28, 3.0),
        lie=('139/139_17.bvh', 1.45, 1.5, 1, 1.4),
        stumble=('104/104_13.bvh', 0.45, 1.95, 24, None),
        crawl=('111/111_03.bvh', 4.6, 8.6, 60, 6.0),
    ).items():
        off[name + '_q'] = neckline(*a).astype('f4')
    # close the crawl loop: look for the most similar pair of frames
    q = off['crawl_q']
    d = {
        (i, j): np.minimum(((q[i] - q[j]) ** 2).sum(-1), ((q[i] + q[j]) ** 2).sum(-1)).sum()
        for i in range(30)
        for j in range(i + 22, 60)
    }
    i, j = min(d, key=d.get)
    q = q[i : j + 1]
    e = q[-1] * np.where((q[-1] * q[0]).sum(-1, keepdims=True) < 0, -1, 1)
    t = np.linspace(0, 1, len(q))[:, None, None]
    q = q + (q[0] - e) * t
    off['crawl_q'] = (q / np.linalg.norm(q, axis=-1, keepdims=True))[:-1].astype('f4')
    print('crawl loop', i, j, round(d[i, j], 3), (j - i) * 4 / 59, 's')
    np.savez_compressed(os.path.join(GAME, 'data', 'motion.npz'), **off)
