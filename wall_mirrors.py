"""Real mirrors on the four walls of the mirror chamber: one mirrored camera per wall whose near clipping plane lies exactly in the mirror surface."""

import numpy as np
from panda3d.core import (
    BitMask32,
    CullFaceAttrib,
    FrameBufferProperties,
    LMatrix4f,
    LVector3f,
    LVector4f,
    MatrixLens,
    OmniBoundingVolume,
    Plane,
    Point3,
    RenderState,
    SamplerState,
    ShaderAttrib,
    ShaderInput,
    Texture,
    Vec3,
)

MIRROR_SIZE = 960, 540


def count(m):
    return np.array([[m.getCell(i, j) for j in range(4)] for i in range(4)])


class WallMirrors:
    def __init__(self, game):
        self.s = game
        self.walls = []
        self.active = False
        black = Texture('empty')
        black.setup2dTexture(1, 1, Texture.T_unsigned_byte, Texture.F_rgb)
        black.setRamImage(bytes((60, 45, 30)))
        self.empty = black
        fb = FrameBufferProperties()
        fb.setFloatColor(True)
        fb.setRgbaBits(16, 16, 16, 16)
        fb.setDepthBits(24)
        for i, n in enumerate(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))):  # n points into the room
            t = Texture(f'wall{i}')
            t.setWrapU(SamplerState.WM_clamp)
            t.setWrapV(SamplerState.WM_clamp)
            t.setMinfilter(SamplerState.FT_linear)
            b = game.win.makeTextureBuffer(f'wall{i}', *MIRROR_SIZE, t, False, fb)
            b.setSort(-40 + i)
            b.setClearColor((0.012, 0.026, 0.045, 1))
            b.setActive(False)
            l = MatrixLens()
            l.setFilmSize(2, 2)
            c = game.makeCamera(b, lens=l)
            c.reparentTo(game.render)
            c.node().setCameraMask(BitMask32.bit(5))
            c.node().setCullBounds(OmniBoundingVolume())
            c.node().setFinal(True)
            self.walls.append(dict(n=np.array(n, float), tex=t, buf=b, cam=c, lens=l))
            game.render.setShaderInput(f'wall{i}', t)
        game.render.setShaderInput('wall_mirrors', 0.0)

    def size(self, lx, ly):
        """Distance of the mirror surfaces from the centre of the room"""
        for w, d in zip(self.walls, (lx, lx, ly, ly)):
            w['w'] = d
            w['reflection'] = Plane(Vec3(*w['n']), Point3(*(-w['n'] * d))).getReflectionMat()

    def _state(self, camera_pos):
        """what differs in the mirror image: no mirrors in the mirror, highlights from the mirror eye, the head is visible"""
        a = ShaderAttrib.make()
        for n, x in (
            ('pov', LVector4f(0)),
            ('with_reflection', LVector4f(0)),
            ('wall_mirrors', LVector4f(0)),
            ('flipped', LVector4f(1)),
            ('camera_pos', LVector4f(*camera_pos, 0)),
        ):
            a = a.setShaderInput(ShaderInput(n, x, 10))
        for i in range(4):
            a = a.setShaderInput(ShaderInput(f'wall{i}', self.empty, 10))
        return RenderState.make(CullFaceAttrib.makeReverse(), a)

    def update(self, active):
        s = self.s
        if not active:
            if self.active:
                [w['buf'].setActive(False) for w in self.walls]
                s.render.setShaderInput('wall_mirrors', 0.0)
                self.active = False
            return
        if not self.active:
            s.render.setShaderInput('wall_mirrors', 1.0)
            self.active = True
        M = s.cam.getMat(s.render)
        P = s.camLens.getProjectionMat()
        C, p = count(M), count(P)
        corners = np.array([(x, y, 1, 1) for x in (-1, 1) for y in (-1, 1)], float) @ np.linalg.inv(p) @ C
        corners = corners[:, :3] / corners[:, 3:] - C[3, :3]
        for w in self.walls:
            view_list = bool((corners @ w['n'] < 0).any())
            w['buf'].setActive(view_list)  # only compute walls that can be in the picture
            if not view_list:
                continue
            m = M * w['reflection']
            w['cam'].setMat(m)
            V = count(m)
            e = V @ np.append(w['n'], w['w'] - 0.004)  # mirror surface seen from the mirror eye
            q = np.linalg.inv(p) @ e
            Q = np.array([np.sign(q[0]) or 1, np.sign(q[1]) or 1, 1, 1]) @ np.linalg.inv(p)
            N = p.copy()
            N[:, 2] = e * 2 / float(e @ Q) - p[:, 3]
            w['lens'].setUserMat(LMatrix4f(*map(float, N.ravel())))
            w['cam'].node().setInitialState(self._state(V[3, :3]))
