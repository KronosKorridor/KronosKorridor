"""Adjustable body shape: a smooth displacement field in the rest pose.
The graphics card applies it in the vertex shader (GLSL), the CPU uses the same formula on the cones for balls and falling (deform).
Skin, clothing and shoes lie in the same field and therefore fit together in every setting. If you change one of the formulas, change the other one too.
"""

import numpy as np

# key, label, group; all values from -1 to 1, 0 = original shape
SHAPE = [
    ('bust', 'Size', 'Breasts'),
    ('spacing', 'Separation', 'Breasts'),
    ('fill', 'Upper fullness', 'Breasts'),
    ('hanging', 'Sag', 'Breasts'),
    ('waist', 'Waist', 'Waist & hips'),
    ('hip', 'Hips', 'Waist & hips'),
    ('buttocks', 'Bottom size', 'Buttocks'),
    ('firm', 'Firmness', 'Buttocks'),
    ('thighs', 'Thighs', 'Legs'),
    ('calves', 'Calves', 'Legs'),
]
NAMES = [k for k, _, _ in SHAPE]
DEFAULTS = [
    ('Default', {}),
    ('Slim', dict(bust=-0.45, fill=0.2, waist=-0.6, hip=-0.5, buttocks=-0.4, firm=0.5, thighs=-0.6, calves=-0.4)),
    ('Athletic', dict(bust=-0.3, fill=0.2, waist=-0.2, hip=-0.1, buttocks=0.35, firm=0.9, thighs=0.45, calves=0.5)),
    (
        'Curvy',
        dict(
            bust=0.55, spacing=0.2, hanging=0.2, waist=-0.3, hip=0.75, buttocks=0.7, firm=0.3, thighs=0.45, calves=0.2
        ),
    ),
]

FIELD = 0.11, 1.10, 1.38  # part covered by the cut field: half width, bottom, top
GLSL = (
    f'''
#define FIELD_B {FIELD[0]:.3f}
#define FIELD_U {FIELD[1]:.3f}
#define FIELD_O {FIELD[2]:.3f}
'''
    + '''
uniform vec4 shape[3];     // (breasts, spacing, fullness, sag) (waist, hips, bottom, firmness) (thighs, calves, -, -)
float ramp(float a,float b,float x){ float t=clamp((x-a)/(b-a),0.,1.); return t*t*(3.-2.*t); }
uniform int fabric; uniform float tightness_to; uniform sampler2D cut_field;     // seen from the front: distance to the fabric edge (r) and how far the fabric moves forward (gba), see tailor.py
float to_middle(float x,float k){ return .5*(x+sqrt(x*x+.07*k*k)); }      // soft stop: never beyond the middle
vec4 field(vec2 p){ return textureLod(cut_field,vec2(p.x/FIELD_B*.5+.5,(p.y-FIELD_U)/(FIELD_O-FIELD_U)),0.); }
float tightness(vec3 q){     // together: how far both sides move to the middle until they touch; the bottom of the valley and the outer sides stay
    float valley=q.y-mix(mix(.208,.213,ramp(1.18,1.22,q.z)),.184,ramp(1.25,1.345,q.z));
    return min(max(-shape[0].y,0.),tightness_to)*.033*ramp(.098,.034,q.x)*ramp(.0,.024,valley)*ramp(.135,.050,distance(q,vec3(.060,.225,1.240)));
}
float furrow(float x){ return exp(-x*x/.000170); }
float side(float a,float k){ return to_middle(a-k,k)-to_middle(-k,k); }
vec3 tight_shape(vec3 p){
    if(shape[0].y>=0. || abs(p.x)>.105 || p.y<.11) return p;
    float a=abs(p.x), k;
    if(fabric!=8){ k=tightness(vec3(a,p.yz)); float x=side(a,k); return vec3(p.x<0.?-x:x,p.y+.12*k-.50*k*furrow(x),p.z+.25*k); }
    // clothing stays where it is sideways and only moves forward tautly (precomputed for one third, two thirds and full)
    vec3 v=field(p.xz).gba; float s=min(-shape[0].y,tightness_to)*3., forward=s<1.?v.x*s:s<2.?mix(v.x,v.y,s-1.):mix(v.y,v.z,s-2.); return vec3(p.x,p.y+forward*ramp(.105,.090,a)*ramp(.11,.15,p.y),p.z);
}
float cut_edge(vec3 p,float old){     // skin: is it below the fabric after moving together?
    if(fabric==8) return old; vec3 q=tight_shape(p); return old+field(q.xz).r-field(p.xz).r;
}
float shadows(vec3 p){ float a=abs(p.x), k=tightness(vec3(a,p.yz)), x=side(a,k); return fabric==8?0.:smoothstep(.004,.024,k)*exp(-x*x/.000022); }      // dark line in the groove
vec3 body_shape(vec3 p){
    float a=abs(p.x), y=p.y, z=p.z, w, k; vec3 q=vec3(a,y,z), d=vec3(0.);
    float torso=ramp(.25,.20,a), center=ramp(0.,.045,a);
    w=ramp(.128,.035,distance(q,vec3(.072,.205,1.232)))*ramp(.10,.175,y); k=.36*shape[0].x;
    d+=w*vec3(((a-.074)*k*.8+max(shape[0].y,0.)*.026)*center,(y-.150)*k-.004*shape[0].w,(z-1.236)*k*.8-.022*shape[0].w);
    d.y+=.016*shape[0].z*ramp(.075,.015,distance(q,vec3(.070,.195,1.300)));
    w=ramp(.94,1.07,z)*ramp(1.21,1.10,z)*torso*shape[1].x; d.x+=a*.16*w; d.y+=(y-.115)*.11*w;
    w=ramp(.68,.90,z)*ramp(1.06,.95,z)*torso*shape[1].y; d.x+=a*.13*w*ramp(.02,.10,a); d.y+=(y-.085)*.05*w;
    w=ramp(.145,.04,distance(q,vec3(.070,-.010,.890)))*ramp(.07,.0,y); k=.38*shape[1].z;
    d+=w*vec3((a-.070)*k*.6*center,(y-.060)*k-.005*shape[1].w,(z-.890)*k*.5+.020*shape[1].w);
    float t=clamp((.900-z)/.399,0.,1.), u=clamp((.501-z)/.418,0.,1.); vec2 h=mix(mix(vec2(.097,.082),vec2(.139,.114),t),vec2(.169,.090),u);
    w=ramp(.50,.66,z)*ramp(.90,.76,z)*torso*.15*shape[2].x+ramp(.14,.30,z)*ramp(.50,.38,z)*torso*.15*shape[2].y; d.xy+=(vec2(a,y)-h)*w;
    return p+vec3(p.x<0.?-d.x:d.x,d.yz);
}
'''
)


def _r(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def items(shape):
    return [float(shape.get(k, 0.0)) for k in NAMES]


def _tight_shape(p, s, low=1.0):
    """like tight_shape() in the shader, for points on the skin"""
    if not s:
        return p
    x, y, z = p.T
    a = abs(x)
    valley = y - ((0.208 + 0.005 * _r(1.18, 1.22, z)) * (1 - _r(1.25, 1.345, z)) + 0.184 * _r(1.25, 1.345, z))
    k = (
        s
        * 0.033
        * _r(0.098, 0.034, a)
        * _r(0, 0.024, valley)
        * _r(0.135, 0.050, np.linalg.norm(np.c_[a, y, z] - (0.060, 0.225, 1.240), axis=1))
        * (y > 0.11)
    )
    to_middle = lambda q: 0.5 * (q + np.sqrt(q * q + 0.07 * k * k))
    n = to_middle(a - k) - to_middle(-k)
    return np.c_[np.where(x < 0, -n, n), y + 0.12 * k - 0.50 * low * k * np.exp(-n * n / 0.000170), z + 0.25 * k]


def dodge(v):
    """How far taut fabric moves forward when the skin v is pushed together: image (height, width, 3) for one third, two thirds and full"""
    b, u, o = FIELD
    g = 0.0025
    nx, nz = round(2 * b / g), round((o - u) / g)
    A = (np.arange(nx // 2 + 8) + 0.5) * g
    Z = u + (np.arange(nz) + 0.5) * g
    q = v[(abs(v[:, 0]) < b + 0.03) & (v[:, 1] > 0.10) & (v[:, 2] > u - 0.02) & (v[:, 2] < o + 0.02)]
    depth = np.zeros((nz, len(A)))
    for i, h in enumerate(Z):
        r = q[abs(q[:, 2] - h) < 0.016]
        d = (abs(r[:, 0])[None] - A[:, None]) ** 2 + (r[:, 2] - h)[None] ** 2
        w = np.exp(-(d - d.min(1, keepdims=True)) / (2 * 0.003**2))
        depth[i] = (w @ r[:, 1]) / w.sum(1)
    fa, fz = np.arange(0.0002, A[-1], 0.0005), np.arange(u + g / 2, o - g / 2, 0.001)
    t = np.stack([np.interp(fa, A, z) for z in depth])
    j = np.clip((fz - Z[0]) / g, 0, nz - 1.001)
    n = j.astype(int)
    t = t[n] * (1 - (j - n))[:, None] + t[n + 1] * (j - n)[:, None]
    P = np.stack([np.broadcast_to(fa, t.shape), t, np.broadcast_to(fz[:, None], t.shape)], 2).reshape(-1, 3)
    m = nx // 2
    off = np.zeros((nz, nx, 3), 'f4')

    def core(sig):
        x = np.arange(-9, 10) * g
        w = np.exp(-x * x / (2 * sig * sig))
        return w / w.sum()

    def smooth_shape(f, w):  # first across, then up, with mirrored or extended edge
        f = np.stack([np.convolve(np.pad(z, 9, mode='edge'), w, 'valid') for z in f])
        return np.stack([np.convolve(np.pad(z, 9, mode='edge'), w, 'valid') for z in f.T]).T

    for c, st in enumerate((1 / 3, 2 / 3, 1.0)):
        q = []
        for s in (0.0, st):
            e = _tight_shape(P, s, 0.0)
            i, k = ((e[:, 2] - u) / g).astype(int), (e[:, 0] / g).astype(int)
            good = (i >= 0) & (i < nz) & (k >= 0) & (k < m)
            f = np.full((nz, m), -1.0)
            np.maximum.at(f, (i[good], k[good]), e[good, 1])
            q.append(f)
        d = np.where((q[0] > 0) & (q[1] > 0), np.maximum(q[1] - q[0], 0), 0)
        d = np.concatenate([d[:, ::-1], d], 1)
        size_factor = np.max(
            [
                np.roll(np.roll(d, i, 0), k, 1)
                for i in (-2, -1, 0, 1, 2)
                for k in (-2, -1, 0, 1, 2)
                if i * i + k * k < 6
            ],
            axis=0,
        )
        off[..., c] = smooth_shape(size_factor, core(0.0065))
    return off


def deform(p, shape):
    """The same shift as body_shape() in the shader, for points (n, 3) in the rest pose"""
    br, start, fu, hg, ta, hu, po, st, scale_color, wa = items(shape)
    p = _tight_shape(np.asarray(p, float), max(-start, 0))
    x, y, z = p.T
    a = abs(x)
    place = lambda c: np.linalg.norm(np.c_[a, y, z] - c, axis=1)
    torso, center = _r(0.25, 0.20, a), _r(0, 0.045, a)
    dx, dy, dz = (np.zeros(len(p)) for _ in range(3))
    w = _r(0.128, 0.035, place((0.072, 0.205, 1.232))) * _r(0.10, 0.175, y)
    k = 0.36 * br
    dx += w * ((a - 0.074) * k * 0.8 + max(start, 0) * 0.026) * center
    dy += w * ((y - 0.150) * k - 0.004 * hg)
    dz += w * ((z - 1.236) * k * 0.8 - 0.022 * hg)
    dy += 0.016 * fu * _r(0.075, 0.015, place((0.070, 0.195, 1.300)))
    w = _r(0.94, 1.07, z) * _r(1.21, 1.10, z) * torso * ta
    dx += a * 0.16 * w
    dy += (y - 0.115) * 0.11 * w
    w = _r(0.68, 0.90, z) * _r(1.06, 0.95, z) * torso * hu
    dx += a * 0.13 * w * _r(0.02, 0.10, a)
    dy += (y - 0.085) * 0.05 * w
    w = _r(0.145, 0.04, place((0.070, -0.010, 0.890))) * _r(0.07, 0, y)
    k = 0.38 * po
    dx += w * (a - 0.070) * k * 0.6 * center
    dy += w * ((y - 0.060) * k - 0.005 * st)
    dz += w * ((z - 0.890) * k * 0.5 + 0.020 * st)
    t, u = np.clip((0.900 - z) / 0.399, 0, 1), np.clip((0.501 - z) / 0.418, 0, 1)
    hx, hy = ((1 - u) * ((1 - t) * o + t * m) + u * f for o, m, f in ((0.097, 0.139, 0.169), (0.082, 0.114, 0.090)))
    w = (
        _r(0.50, 0.66, z) * _r(0.90, 0.76, z) * torso * 0.15 * scale_color
        + _r(0.14, 0.30, z) * _r(0.50, 0.38, z) * torso * 0.15 * wa
    )
    dx += (a - hx) * w
    dy += (y - hy) * w
    return p + np.c_[np.where(x < 0, -dx, dx), dy, dz]
