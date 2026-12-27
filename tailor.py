"""Sews the outfits in the background and stores them on disk so that changing clothes never freezes the picture.
On first launch a second, invisible process with low priority does this:  main.py --sew <folder> <first outfit>"""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import numpy as np
from body_shape import FIELD, dodge
from outfits import OUTFITS, VERSION

CONES = (
    'kb',
    'kb2',
    'ka0',
    'ke0',
    'kr',
    'kr_tight',
    'ground_r',
    'sole',
)  # this is how the clothing changes the body shape
START_RADIUS = dict(vertex='f4', normal='f2', gi='u1', gw='f2', kl='f2', t='u4')  # stored like this, computed with f4


def write_pose(path, **fields):
    new = f'{path}.{os.getpid()}.new.npz'
    np.savez(new, **fields)
    os.replace(new, path)


def apply_body_shape(body, meshes, index):
    """Fits the body cones to the clothing and returns them as a table"""
    body.set_clothing(
        np.concatenate([q['vertex'][q['kl'][:, 0] > 0] for q in meshes]).astype(float),
        OUTFITS[index].get('skirt'),
        OUTFITS[index].get('barefoot', False),
    )
    return {n: getattr(body, n).copy() for n in CONES}


def cut_field(v, mask, meshes):
    """Distance to the fabric edge and forward shift as a small front view image (width x height as in body_shape.FIELD), so the cut stays in place when the body underneath changes shape"""
    b, u, o = FIELD
    P = [np.c_[v, mask]] + [np.c_[q['vertex'], q['kl'][:, 0]] for q in meshes if len(q['vertex']) > 4000]
    P = np.concatenate(P)
    P = P[(abs(P[:, 0]) < b + 0.02) & (P[:, 1] > 0.10) & (P[:, 2] > u - 0.02) & (P[:, 2] < o + 0.02)]
    nx, nz = 88, 112
    X = (np.arange(nx) + 0.5) / nx * 2 * b - b
    Z = u + (np.arange(nz) + 0.5) / nz * (o - u)
    # first merge dense points on a fine grid, then spread them smoothly
    g = 0.0015
    s, z = np.unique(np.round(P[:, [0, 2]] / g).astype(int), axis=0, return_inverse=True)
    z = z.ravel()
    n = np.bincount(z)
    P = np.c_[s * g, np.bincount(z, P[:, 3]) / n]
    field = np.zeros((nz, nx, 4), 'f4')
    field[..., 1:] = dodge(v)
    for i, h in enumerate(Z):
        q = P[abs(P[:, 1] - h) < 0.016]
        d = (q[:, 0][None] - X[:, None]) ** 2 + (q[:, 1] - h)[None] ** 2
        w = np.exp(-(d - d.min(1, keepdims=True)) / (2 * 0.0022**2))
        field[i, :, 0] = (w @ q[:, 2]) / w.sum(1)
    return field


class CutStore:
    """Finished cuts: in memory and, if folder is set, on disk as well"""

    def __init__(self, tailor, basis=None):
        self.tailor = tailor
        self.meshes, self.cones, self.fields = {}, {}, {}
        self.folder = None
        self.process = None
        self.thread = None
        if basis is None:
            return
        try:
            self.folder = os.path.join(basis, VERSION)
            os.makedirs(self.folder, exist_ok=True)
            for n in os.listdir(basis):  # cuts of older versions
                if n.startswith('cut') and n != VERSION:
                    shutil.rmtree(os.path.join(basis, n), ignore_errors=True)
        except OSError:
            self.folder = None

    # ---- Meshes
    def path(self, index):
        return self.folder and os.path.join(self.folder, f'{index:02d}.npz')

    def da(self, index):
        return index in self.meshes or bool(self.folder) and os.path.exists(self.path(index))

    def fetch(self, index):
        """-> skin mask and fabric meshes; sews them itself if nothing is there yet"""
        if index not in self.meshes:
            try:
                self.meshes[index] = self._read(index)
            except Exception:
                self.meshes[index] = self.tailor.build(index)
                self.fields[index] = cut_field(self.tailor.v, *self.meshes[index])
                self._remember(index)
        m, meshes = self.meshes[index]
        return m, [dict(q) for q in meshes]

    def _read(self, index):
        with np.load(self.path(index)) as d:
            self.fields[index] = d['field']
            return d['mask'], [
                {n: d[f'{i}_{n}'].astype('f4' if a in ('f2', 'u1') else a) for n, a in START_RADIUS.items()}
                for i in range(int(d['count']))
            ]

    def _remember(self, index):
        if not self.folder:
            return
        m, meshes = self.meshes[index]
        try:
            write_pose(
                self.path(index),
                field=self.fields[index],
                mask=np.asarray(m, 'f4'),
                count=len(meshes),
                **{f'{i}_{n}': np.asarray(q[n], a) for i, q in enumerate(meshes) for n, a in START_RADIUS.items()},
            )
        except OSError as f:
            print('Cut not saved:', f)
            self.folder = None

    # ---- Body shape under the clothing
    @staticmethod
    def marker(index, body_form):
        return (
            index,
            hashlib.md5(
                json.dumps({k: round(float(v), 3) for k, v in sorted(body_form.items()) if v}).encode()
            ).hexdigest()[:10],
        )

    def cones_path(self, m):
        return self.folder and os.path.join(self.folder, f'k{m[0]:02d}_{m[1]}.npz')

    def cones_da(self, index, body_form):
        m = self.marker(index, body_form)
        if m not in self.cones and self.folder:
            try:
                with np.load(self.cones_path(m)) as d:
                    self.cones[m] = {n: d[n] for n in CONES}
            except Exception:
                pass
        return self.cones.get(m)

    def cones_compute(self, index, body):
        k = copy.copy(body)
        m = self.marker(index, k.body_form)
        w = apply_body_shape(k, self.fetch(index)[1], index)
        self.cones[m] = w
        if self.folder:
            try:
                write_pose(self.cones_path(m), **w)
            except OSError:
                pass
        return w

    def cones_background(self, index, body):
        """computes in a thread next to the game; what the second process is about to deliver anyway is only waited for"""
        if self.working() and self.marker(index, body.body_form) == self.marker(index, self.body_form):
            return
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self.cones_compute, args=(index, body), daemon=True)
            self.thread.start()

    # ---- Second process
    def start(self, first, body_form):
        """sew everything that is still missing in the background"""
        if not self.folder or all(self.da(i) for i in range(1, len(OUTFITS))):
            return
        self.body_form = dict(body_form)
        call = (
            [sys.executable]
            + (
                []
                if getattr(sys, 'frozen', False)
                else [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'main.py')]
            )
            + ['--sew', os.path.dirname(self.folder), str(first)]
        )
        empty = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.process = (
                subprocess.Popen(call, creationflags=0x08004000, **empty)
                if os.name == 'nt'
                else subprocess.Popen(['nice', '-n', '10'] + call, **empty)
            )  # no window, low priority
        except OSError as f:
            print('The tailor does not start:', f)

    def wish(self, index):
        """this outfit next"""
        try:
            open(os.path.join(self.folder, 'wish.txt'), 'w').write(str(index))
        except (OSError, TypeError):
            pass

    def working(self):
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if self.working():
            self.process.terminate()


def work(store, body, first):
    """The second process: sews everything that is missing, the requested outfit first"""
    is_open = sorted(range(1, len(OUTFITS)), key=lambda i: (i - first) % len(OUTFITS))
    job_list = os.path.join(store.folder, 'wish.txt')
    while is_open:
        try:
            index = int(open(job_list).read())
            os.remove(job_list)
            index = index if index in is_open else is_open[0]
        except (OSError, ValueError):
            index = is_open[0]
        is_open.remove(index)
        store.fetch(index)
        if store.cones_da(index, body.body_form) is None:
            store.cones_compute(index, body)
        store.meshes.clear()
        store.tailor.done.clear()
