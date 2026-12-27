"""Fits the runner's fabric tightly to the skin: python3 tools/fit_suit.py
Every fabric point moves to at most FIT above the skin and takes over its joint weights, so nothing stands off in any pose.
At the front of the top and between the legs the fabric stays smoothly stretched. Changes the fabric (suit_*) and the skin below it (skin_v, skin_n) in data/character.npz.
"""

import os
import numpy as np
from scipy.spatial import cKDTree

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
FIT, MIN_COVER = 0.0035, 0.0025  # distance to the skin in m


def level(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def main():
    path = os.path.join(DATA, 'character.npz')
    f = dict(np.load(path))
    k = np.load(os.path.join(DATA, 'body.npz'))
    V, N = k['v'].astype(np.float32), k['n'].astype(np.float32)
    place, zu = np.unique(np.round(f['suit_v'], 5), axis=0, return_inverse=True)
    zu = zu.ravel()
    P = place.astype(np.float32)
    T = zu[f['suit_t']]
    tree = cKDTree(V)
    kn = len(f['heads'])
    HALF_WIDTH = np.zeros((len(V), kn), np.float32)
    np.add.at(HALF_WIDTH, (np.arange(len(V))[:, None], k['i'].astype(int)), k['w'])
    edges = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    a, b = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    grad = np.maximum(np.bincount(a, minlength=len(P)), 1)
    x = abs(P[:, 0])
    front = (
        level(P[:, 1], 0.09, 0.15) * level(P[:, 2], 1.145, 1.20) * (1 - level(P[:, 2], 1.34, 1.42))
    )  # stretched: front of the top ...
    front = np.maximum(
        front, (1 - level(x, 0.05, 0.11)) * level(P[:, 2], 0.68, 0.76) * (1 - level(P[:, 2], 0.90, 0.97))
    )  # ... and the trousers between the legs
    old = P.copy()
    for _ in range(4):  # fit and lightly smooth in turn
        d, i = tree.query(P, k=6)
        g = 1 / np.maximum(d, 1e-4) ** 2
        g /= g.sum(1, keepdims=True)
        n = (N[i] * g[..., None]).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        h = ((P - (V[i] * g[..., None]).sum(1)) * n).sum(1)
        P = P + n * ((np.clip(h, MIN_COVER, FIT) - h) * np.where(h > FIT, 1 - front, 1))[:, None]
        m = np.stack([np.bincount(a, P[b, c], len(P)) for c in range(3)], 1) / grad[:, None]
        P = P + (m - P) * 0.25 * (np.bincount(a, minlength=len(P)) > 4)[:, None]
    away = (P - old) * (1 - front)[:, None]  # smooth the displacement, not the fabric: seams and hems stay clean
    for _ in range(12):
        away = away * 0.4 + 0.6 * np.stack([np.bincount(a, away[b, c], len(P)) for c in range(3)], 1) / grad[:, None]
    P = old + away
    d, i = tree.query(P, k=6)
    g = 1 / np.maximum(d, 1e-4) ** 2
    g /= g.sum(1, keepdims=True)
    n = (N[i] * g[..., None]).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    h = ((P - (V[i] * g[..., None]).sum(1)) * n).sum(1)
    P = P + n * np.maximum(0, MIN_COVER - h)[:, None]
    GRAVITY = (HALF_WIDTH[i] * g[..., None]).sum(1)
    for _ in range(3):
        GRAVITY = (
            GRAVITY * 0.5
            + 0.5 * np.stack([np.bincount(a, GRAVITY[b, c], len(P)) for c in range(kn)], 1) / grad[:, None]
        )
    im = np.argsort(-GRAVITY, 1)[:, :4]
    wm = np.take_along_axis(GRAVITY, im, 1)
    wm /= wm.sum(1, keepdims=True)
    F = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    nn = np.zeros_like(P)
    for c in range(3):
        np.add.at(nn, T[:, c], F)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    print(
        'moved by mm (median, 95 %%, max): %.1f %.1f %.1f'
        % tuple(np.percentile(np.linalg.norm(P - old, axis=1) * 1000, [50, 95, 100]))
    )
    for n_, x in (('v', P[zu]), ('n', nn[zu]), ('i', im[zu]), ('w', wm[zu])):
        f['suit_' + n_] = x.astype(f['suit_' + n_].dtype)
    # the skin of this character was pulled in below the fabric, even at the waistband: back to the body shape, just a touch below it
    HEIGHT = f['skin_v'].astype(float)
    d, i = tree.query(HEIGHT, k=1)
    low = d > 0.0005
    f['skin_v'] = np.where(low[:, None], V[i] - N[i] * 0.0008, HEIGHT).astype(f['skin_v'].dtype)
    f['skin_n'] = np.where(low[:, None], N[i], f['skin_n']).astype(f['skin_n'].dtype)
    np.savez_compressed(path, **f)


if __name__ == '__main__':
    main()
