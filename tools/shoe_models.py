"""The individual models. Read by shoemaker.py, which holds the building blocks and the explanation of the zones.
colors / materials: defaults for the four zones shoe, heel & sole, straps & laces, metal."""

KN = np.array([0.169, 0.094, 0.100])  # centre of the ankle


# ---- Building blocks shared by several models
def neckline(k, throat=0.146, side=0.026, heel=0.050, round_toe=8.0):
    """Edge of a pump: high at the back, low at the sides, a round neckline at the front"""
    r = k.r
    l = r.y - r.y0
    rise = heel * (1 - on(l, 0.015, 0.075)) + side * on(l, 0.015, 0.075)
    return smax(rise - r.hs, (l - throat + round_toe * (r.x - r.mx.astype('f4')[None, :, None]) ** 2) * 0.85, 0.030)


def strap(k, p, n, width, a=0.0004, b=0.0026, wo=None):
    g = k.strap_plane(p, n, width)
    return g if wo is None else np.minimum(g, wo)


def boot(k, top, slant=0.0, is_open=0.0):
    """everything below the shaft edge; open > 0: toe opening from this distance in front of the heel"""
    r = k.r
    g = top + slant * (r.y - 0.09) - r.z
    if is_open:
        g = np.minimum(g, peep_hole(k, is_open + 0.006))
    return g


def toe_hole(k, start):
    r = k.r
    return (start - (r.y - r.y0) - 6.0 * (r.x - 0.160) ** 2) * 0.9


def peep_hole(k, start, tightness=32.0):
    """narrow round opening at the front: only the front toes show, at the sides the material runs up to the tip"""
    r = k.r
    d = r.x - 0.163
    return (start - (r.y - r.y0) + tightness * d**2) / np.sqrt(1 + (2 * tightness * d) ** 2)


def front_slit(k, width_, from_, to=9.0):
    """Open front edge: half width (m) around the centre line, starting at the distance `start`. > 0 = fabric"""
    V, L, F = k.r.field_lying()
    return np.maximum(abs(np.arctan2(L, F)) * np.maximum(np.hypot(L, F), 0.030) - width_, np.maximum(from_ - V, V - to))


def folds(k, intensity, wo, interval=0.016):
    """creases in the shaft: irregular cross folds"""
    r = k.r
    V, L, F = r.field_lying()
    HALF_WIDTH = np.arctan2(L, F)
    z = np.random.default_rng(3).uniform(-1, 1, (9, 4))
    q = (
        sum(
            np.sin(
                2 * np.pi * V / (interval * (1 + 0.5 * a))
                + b * 3
                + (1.2 + c) * np.sin(HALF_WIDTH + d * 3)
                + 1.4 * np.sin(2 * HALF_WIDTH + b * 5)
            )
            for a, b, c, d in z[:4]
        )
        / 4
    )
    m = 0.55 + 0.45 * np.sin(HALF_WIDTH * 1.5 + 9 * V + 1.0)
    return (intensity * np.clip(q + 0.25, 0, 1) ** 1.5 * m * wo).astype('f4')


def shaft(k, top, zone=0, thick=0.0030, fold=None, slant=0.0, g_extra=None, below=0.0, share=0.10):
    """boot shaft up to well above the knee: a coarser grid of its own from the ankle up"""
    bottom = k.r
    k.r = r = room(k.m['kind'], True)
    g = top + slant * (r.y - 0.09) - r.z
    b = thick + (fold(k) if fold else 0.0) + 0.0012 * on(g, 0.010, 0.004) * on(g, 0.0, 0.003)
    if g_extra is not None:
        g = np.minimum(g, g_extra(k))
    f = np.maximum(k.sheet(g, -0.0045, b), 0.150 - r.z)
    k.part(f, zone, edge=g, share=share, lining=0.0)
    k.r = bottom
    return r


# ---- Models
@model('pumps', 'Pointed Pumps', 'pointed')
def pumps(k):
    g = neckline(k)
    k.part(k.sheet(g), 0, edge=g, lining=0.0010)
    k.part(k.sole(), 1)
    k.part(k.heel(), 1)


@model('strappy', 'Strappy Sandal', 'peep')
def strappy(k):
    r = k.r
    toe = np.minimum(np.minimum(r.hs + 0.002, -0.012 - r.z), toe_hole(k, 0.176))
    low = np.minimum(r.hs + 0.002, np.minimum(toe_hole(k, 0.140), 0.112 - r.z))
    g = np.maximum.reduce(
        [
            strap(k, (0.172, 0.163, -0.032), (0.24, 1.0, 0.55), 0.0085, wo=toe),
            strap(
                k, (0.172, 0.156, -0.030), (-0.24, 1.0, 0.55), 0.0085, wo=toe
            ),  # two narrow straps over the ball of the foot
            strap(k, (0.170, 0.128, 0.010), (0.62, 0.55, 0.75), 0.0070, wo=low),
            strap(k, (0.170, 0.128, 0.010), (-0.62, 0.55, 0.75), 0.0070, wo=low),  # crossed over the instep
            strap(k, (0.169, 0.094, 0.108), (0.0, -0.10, 1.0), 0.0080),
        ]
    )  # around the ankle
    rear = smin(0.034 - r.hs, 0.036 - (r.y - r.y0), 0.012)
    bridge = np.minimum(np.where(r.y < 0.06, 0.0050 - abs(r.x - 0.172), -1.0), 0.112 - r.z)
    g = np.maximum(np.maximum(g, rear), bridge)
    k.part(k.sheet(g, b=0.0028), 0, edge=g)
    k.part(k.sole(edge=0.0020), 1)
    k.part(k.heel(center=(0.0050, 0.0056), bottom=(0.0040, 0.0043)), 1)
    m = k.empty()
    p, n = r.meet((0.169, 0.094, 0.108), (0, -0.10, 1.0), 1.35)
    k.buckle(m, p, n, np.array([0, 1.0, 0.1]), 0.0060, 0.0056, 0.0010)
    k.part(m, 3, share=0.35)


@model('platform', 'Strappy platform sandal', 'peep', platform=0.040)
def platform(k):
    r = k.r
    front = r.hs + 0.002
    hole = peep_hole(k, 0.168, 15.0)  # round opening for the front toes, the sides run down to the sole
    low = np.minimum(np.minimum(front, 0.100 - r.z), hole)
    rear_edge = ((r.y - 0.166) + 0.45 * (r.z + 0.036)) / 1.097 + 0.034  # > 0: in front of the slanted rear edge
    band = smin(rear_edge, 0.004 - r.z, 0.016)
    g = np.minimum(np.minimum(band, front), hole)
    for q in (
        strap(k, (0.170, 0.126, 0.012), (0.75, 0.35, 0.62), 0.0125, wo=low),
        strap(k, (0.170, 0.126, 0.012), (-0.75, 0.35, 0.62), 0.0125, wo=low),
        strap(k, (0.169, 0.110, 0.062), (0.45, 0.10, 0.8), 0.0115, wo=low),
        strap(k, (0.169, 0.110, 0.062), (-0.45, 0.10, 0.8), 0.0115, wo=low),
        strap(k, (0.169, 0.094, 0.112), (0, -0.08, 1.0), 0.020),
    ):
        g = smax(g, q, 0.007)  # rounded where straps and band meet
    g = np.maximum(
        g, np.minimum(0.118 - r.z, 0.040 - (r.y - r.y0) + 0.10 * np.clip(r.z - 0.02, 0, 1))
    )  # closed heel cap up to the ankle strap
    k.part(k.sheet(g, b=0.0032), 0, edge=g)
    k.part(k.sole(edge=0.0026, slant=0.03), 1)
    k.part(k.heel(top=(0.021, 0.026), center=(0.0080, 0.0088), bottom=(0.0060, 0.0066), waist=0.34), 1)
    m = k.empty()
    p, n = r.meet((0.169, 0.094, 0.112), (0, -0.08, 1.0), 1.35, 0.0036)
    k.buckle(m, p, n, np.array([0, 1.0, 0.1]), 0.0070, 0.0090, 0.0012)
    k.part(m, 3, share=0.35)


@model('maryjane', 'Mary Jane with steel heel', 'pointed')
def maryjane(k):
    r = k.r
    g = neckline(k, 0.150, 0.030, 0.054)
    k.part(k.sheet(g, b=0.0026), 0, edge=g, lining=0.0011)
    k.part(k.sole(), 0, rigid=True)
    E = (0.170, 0.118, 0.026), (0, 0.62, 0.80)
    b = strap(k, *E, 0.0105, wo=np.minimum(r.hs - 0.016, 0.150 - r.y))
    k.part(k.sheet(b, 0.0010, 0.0036), 0, edge=b, lining=0.0016)
    k.part(k.heel(top=(0.0045, 0.0045), center=(0.0030, 0.0030), bottom=(0.0036, 0.0036), waist=0.12), 1)
    f = np.maximum(
        k.heel(top=(0.0190, 0.0230), center=(0.0050, 0.0050), bottom=(0.003, 0.003), waist=0.24),
        r.zs[np.searchsorted(r.g[1], r.y0 + 0.03)] - 0.030 - r.z,
    )
    k.part(f, 0, rigid=True)
    m = k.empty()
    p, n = r.meet(*E, 0.95, 0.0042)
    k.buckle(m, p, n, np.cross(n, E[1]), 0.0075, 0.0068, 0.0012)
    k.part(m, 3, share=0.35)


@model('laced', 'Platform lace-up ankle boot', 'round_toe', platform=0.052)
def laced(k):
    r = k.r
    g = boot(k, 0.190, 0.10)
    s = np.minimum(g, front_slit(k, 0.0100, 0.150))
    tongue = np.minimum(boot(k, 0.204, 0.10), 0.016 - front_slit(k, 0.0, 0.140))
    V, L, F = r.field_lying()
    seam = np.minimum(
        abs(V - 0.128 - 0.5 * np.clip(-F, 0, 1) - 0.3 * abs(L)), abs(r.y - r.y0 - 0.040 - 0.20 * np.clip(r.z, -0.05, 1))
    )
    f = folds(k, 0.0016, on(r.z, 0.02, 0.07) * on(r.z, 0.14, 0.10), 0.020)
    k.part(k.sheet(s, 0.0010, 0.0036 + f + 0.0010 * on(s, 0.008, 0.004)), 0, edge=s, seam=seam, lining=0.0018)
    k.part(k.sheet(tongue, -0.002, 0.0016), 0, edge=tongue)
    k.part(k.sole(edge=0.0036, slant=0.04), 1)
    k.part(k.heel(top=(0.022, 0.027), center=(0.0090, 0.0100), bottom=(0.0070, 0.0078), waist=0.36), 1)
    m, c = k.empty(), k.empty()
    k.lacing(np.linspace(0.158, 0.345, 10), lambda s: 0.0145, m, c, 0.0013, height=0.0044)
    k.part(m, 3, share=0.35)
    k.part(c, 2, share=0.35)


@model('mesh', 'Lace-up bootie with mesh fabric', 'peep')
def mesh(k):
    r = k.r
    g = boot(k, 0.175, 0.08, is_open=0.166)
    s = np.minimum(g, np.where(r.hs < 0.004, 1.0, front_slit(k, 0.0100, 0.112)))
    V, L, F = r.field_lying()
    patent = np.maximum.reduce(
        np.broadcast_arrays(
            0.014 - s, 0.012 - g, (r.y - r.y0) - 0.150, 0.034 - (r.y - r.y0) - 0.15 * np.clip(r.z - 0.02, 0, 1)
        )
    )  # patent edges: front facing, shaft edge, toes, heel
    patent = np.maximum(patent, 0.010 - r.hs)
    k.part(
        k.sheet(np.minimum(s, patent), 0.0004, 0.0030), 1, edge=np.minimum(s, patent), lining=0.0010, share=0.12
    )
    k.part(k.sheet(np.minimum(s, 0.004 - patent), 0.0008, 0.0024), 0)
    k.part(k.sole(edge=0.0026), 1)
    k.part(k.heel(), 1)
    m, c = k.empty(), k.empty()
    k.lacing(np.linspace(0.124, 0.325, 9), lambda s: 0.0140, m, c, 0.0012, height=0.0036)
    k.part(m, 3, share=0.35)
    k.part(c, 2, share=0.35)


@model('gladiator', 'Glitter Gladiator', 'peep')
def gladiator(k):
    r = k.r
    V, L, F = r.field_lying()
    g = boot(k, 0.180, 0.08, is_open=0.166)
    s = np.minimum(g, np.where(r.hs < 0.004, 1.0, front_slit(k, 0.0080, 0.112)))
    q = (V + 0.35 * np.clip(-F, 0, 1) - 0.078) / 0.0265
    band = (0.30 - abs(q - np.round(q))) * 0.0265
    groin = 0.0150 - s
    heel = 0.032 - (r.y - r.y0) + 0.10 * np.clip(r.z - 0.03, 0, 1)
    b = np.maximum.reduce(np.broadcast_arrays(band, groin, heel, 0.008 - r.hs, 0.016 - g))
    b = np.minimum(s, b)
    k.part(k.sheet(b, 0.0004, 0.0028), 0, edge=b, lining=0.0010, share=0.12)
    k.part(k.sole(edge=0.0026), 1)
    k.part(k.heel(), 0)
    m, c = k.empty(), k.empty()
    k.lacing(np.linspace(0.122, 0.330, 10), lambda s: 0.0120, m, c, 0.0011, height=0.0034)
    k.part(m, 3, share=0.35)
    k.part(c, 2, share=0.35)


@model('mule', 'Metallic Mule', 'peep')
def mule(k):
    r = k.r
    front = r.hs + 0.002
    g = np.minimum(
        strap(k, (0.172, 0.152, -0.030), (0.05, 1.0, 0.60), 0.050),
        np.minimum(np.minimum(front, 0.012 - r.z), toe_hole(k, 0.178)),
    )
    k.part(k.sheet(g, 0.0006, 0.0034), 0, edge=g, lining=0.0012, share=0.12)
    um = np.minimum(strap(k, (0.169, 0.090, 0.098), (0.0, -0.30, 1.0), 0.0095), 1.0)
    cross = np.maximum(
        strap(
            k,
            (0.169, 0.112, 0.050),
            (0.50, 0.62, 0.62),
            0.0095,
            wo=np.minimum(np.minimum(front, 0.092 - r.z), toe_hole(k, 0.150)),
        ),
        strap(
            k,
            (0.169, 0.112, 0.050),
            (-0.50, 0.62, 0.62),
            0.0095,
            wo=np.minimum(np.minimum(front, 0.092 - r.z), toe_hole(k, 0.150)),
        ),
    )
    g = np.maximum(um, cross)
    k.part(k.sheet(g, 0.0004, 0.0028), 0, edge=g)
    k.part(k.sole(edge=0.0038), 1)
    k.part(k.heel(top=(0.0195, 0.0220), center=(0.0068, 0.0076), bottom=(0.0046, 0.0050), waist=0.40), 1)
    m = k.empty()
    p, n = r.meet((0.169, 0.090, 0.098), (0.0, -0.30, 1.0), 1.2, 0.0032)
    k.buckle(m, p, n, np.array([0, 1.0, 0.3]), 0.0070, 0.0066, 0.0012)
    k.part(m, 3, share=0.35)


@model('fishnet', 'Fishnet Bootie', 'peep')
def fishnet(k):
    r = k.r
    g = boot(k, 0.175, 0.08, is_open=0.166)
    s = np.minimum(g, np.where(r.hs < 0.004, 1.0, front_slit(k, 0.0120, 0.112)))
    edge = np.maximum.reduce(
        np.broadcast_arrays(
            0.013 - s,
            0.010 - g,
            (r.y - r.y0) - 0.148,
            0.030 - (r.y - r.y0) - 0.12 * np.clip(r.z - 0.02, 0, 1),
            0.007 - r.hs,
        )
    )
    k.part(k.sheet(np.minimum(s, edge), 0.0004, 0.0028), 1, edge=np.minimum(s, edge), lining=0.0010, share=0.12)
    k.part(k.sheet(np.minimum(s, 0.004 - edge), 0.0008, 0.0024), 0)
    k.part(k.sole(edge=0.0024), 1)
    k.part(k.heel(center=(0.0050, 0.0056)), 1)
    m, c = k.empty(), k.empty()
    k.lacing(np.linspace(0.124, 0.325, 8), lambda s: 0.0160, m, c, 0.0013, height=0.0034)
    k.part(m, 1, share=0.35)
    k.part(c, 2, share=0.35)


@model('ankle_boot', 'Ankle Boot', 'pointed')
def ankle_boot(k):
    r = k.r
    g = boot(k, 0.180, 0.0)
    V, L, F = r.field_lying()
    f = folds(k, 0.0007, on(r.z, 0.015, 0.06) * on(r.z, 0.14, 0.10), 0.022)
    seam = abs(L)
    k.part(k.sheet(g, -0.004, 0.0030 + f), 0, edge=g, seam=seam)
    k.part(k.sole(), 1)
    k.part(k.heel(), 1)


def foot_part(k, fold=None, thick=0.0030, seam=None):
    """Foot of a long boot, the shaft joins on top"""
    r = k.r
    f = fold(k) if fold else 0.0
    k.part(np.maximum(k.sheet(0.20 - r.z, -0.004, thick + f), r.z - 0.160), 0, seam=seam)


@model('overknee', 'Over-knee leather boots', 'pointed')
def overknee(k):
    fa = lambda k: folds(
        k,
        0.0042,
        on(k.r.z, 0.045, 0.10)
        * (0.45 + 0.55 * np.maximum(on(k.r.z, 0.30, 0.14), on(k.r.z, 0.40, 0.48)))
        * on(k.r.z, 0.655, 0.60),
        0.021,
    )
    r = k.r
    foot_part(k, fa, seam=abs(r.z - 0.030 - 0.5 * (r.y - 0.1)))
    shaft(k, 0.655, fold=fa, slant=0.10)
    k.part(k.sole(), 1)
    k.part(k.heel(), 1)


@model('buckled', 'Patent boots with buckles', 'pointed')
def buckled(k):
    fa = lambda k: folds(
        k, 0.0016, on(k.r.z, 0.05, 0.10) * on(k.r.z, 0.24, 0.16) + on(k.r.z, 0.42, 0.48) * on(k.r.z, 0.58, 0.54), 0.030
    )
    foot_part(k, fa)
    shaft(k, 0.720, fold=fa, slant=0.06)
    k.part(k.sole(), 1)
    k.part(k.heel(), 1)
    bottom = k.r
    m = k.empty()
    GRAVITY = -1.0
    for z, n in ((0.128, (0.03, -0.14, 1.0)), (0.146, (-0.04, -0.06, 1.0))):
        GRAVITY = np.maximum(GRAVITY, k.strap_plane((0.168, 0.095, z), n, 0.0085))
        p, q = bottom.meet((0.168, 0.095, z), n, 0.9, 0.0075)
        k.buckle(m, p, q, np.cross(q, n), 0.0070, 0.0062, 0.0012)
    k.part(k.sheet(GRAVITY, 0.0010, 0.0056), 2, edge=GRAVITY)
    k.part(m, 3, share=0.35)
    k.r = r = room('pointed', True)
    m = k.empty()
    GRAVITY = -1.0
    for z, n in ((0.545, (0.06, -0.10, 1.0)), (0.570, (-0.05, 0.04, 1.0)), (0.595, (0.05, 0.12, 1.0))):
        GRAVITY = np.maximum(GRAVITY, k.strap_plane((0.139, 0.10, z), n, 0.0125))
        p, q = r.meet((0.139, 0.10, z), n, 0.9, 0.0068)
        k.buckle(m, p, q, np.cross(q, n), 0.0105, 0.0092, 0.0019)
    k.part(k.sheet(GRAVITY, 0.0014, 0.0060), 2, edge=GRAVITY, share=0.3)
    k.part(m, 3, share=0.6)
    k.r = bottom


@model('high_platform', 'Platform boots, thigh-high', 'round_toe', platform=0.040)
def high_platform(k):
    fa = lambda k: folds(
        k,
        0.0022,
        on(k.r.z, 0.045, 0.09)
        * (0.25 + 0.75 * np.maximum(on(k.r.z, 0.24, 0.15), on(k.r.z, 0.43, 0.49) * on(k.r.z, 0.60, 0.55))),
        0.026,
    )
    r = k.r
    foot_part(k, fa)
    shaft(k, 0.710, fold=fa, slant=0.0)
    k.part(k.sole(edge=0.0040, slant=0.02), 0, rigid=True)
    k.part(
        k.heel(top=(0.022, 0.027), center=(0.0100, 0.0115), bottom=(0.0095, 0.0110), waist=0.34, squareness=2.6), 1
    )
    k.r = r = room('round_toe', True)
    m = k.empty()
    GRAVITY = k.strap_plane((0.112, 0.09, 0.690), (0, 0.0, 1.0), 0.018)
    p, q = r.meet((0.112, 0.09, 0.690), (0, 0, 1.0), 0.8, 0.0070)
    k.buckle(m, p, q, np.cross(q, (0, 0, 1.0)), 0.0120, 0.0125, 0.0020)
    k.part(k.sheet(GRAVITY, 0.0014, 0.0058), 2, edge=GRAVITY, share=0.3)
    k.part(m, 3, share=0.6)
    k.r = room('round_toe')


@model('laced_high', 'Lace-up boots, thigh-high', 'pointed')
def laced_high(k, edge=0.0014, heel={}, sole=1):
    bottom = k.r
    HALF_WIDTH = lambda k: front_slit(k, 0.0075, 0.145)
    fa = lambda k: folds(
        k, 0.0012, on(k.r.z, 0.05, 0.10) * on(k.r.z, 0.24, 0.16) + on(k.r.z, 0.44, 0.49) * on(k.r.z, 0.56, 0.53), 0.030
    )
    g = HALF_WIDTH(k)
    r = k.r
    V, L, F = r.field_lying()
    k.part(
        np.maximum(k.sheet(np.minimum(g, 0.2 - r.z), 0.0004, 0.0034 + fa(k)), r.z - 0.160),
        0,
        edge=g,
        seam=abs(V - 0.135 - 0.4 * np.clip(-F, 0, 1)),
        lining=0.0016,
    )
    l = 0.013 - front_slit(k, 0.0, 0.13)
    k.part(np.maximum(k.sheet(l, -0.003, 0.0014), r.z - 0.185), 0)
    shaft(k, 0.720, thick=0.0034, fold=fa, g_extra=HALF_WIDTH)
    k.r = h = room(k.m['kind'], True)
    l = np.minimum(0.013 - front_slit(k, 0.0, 0.13), 0.742 - h.z)
    k.part(np.maximum(k.sheet(l, -0.004, 0.0020), 0.150 - h.z), 0)
    k.r = bottom
    s0, s1 = bottom.lying(np.array([[0.17, 0.12, 0.150]]))[0][0], bottom.lying(np.array([[0.11, 0.15, 0.705]]))[0][0]
    interval = (s1 - 0.158) / 27
    all_items = 0.158 + interval * np.arange(28)
    low = all_items[all_items < s0]
    rise = all_items[all_items > s0 - interval * 1.01]
    m, c = k.empty(), k.empty()
    k.lacing(low, lambda s: 0.0120, m, c, 0.0012, height=0.0044, bow=False)
    k.part(m, 3, share=0.35)
    k.part(c, 2, share=0.35)
    k.r = h
    m, c = k.empty(), k.empty()
    k.lacing(rise, lambda s: 0.0125, m, c, 0.0016, height=0.0046)
    k.part(m, 3, share=0.5)
    k.part(c, 2, share=0.5)
    k.r = bottom
    k.part(k.sole(edge=edge), sole, rigid=sole == 0)
    k.part(k.heel(**heel), 1)


@model('ankle', 'Pumps with ankle strap', 'pointed')
def ankle(k):
    r = k.r
    g = neckline(k, 0.144, 0.024, 0.046)
    bridge = np.minimum(np.minimum(0.118 - r.z, 0.014 - (r.y - r.y0) + 0.55 * np.clip(r.z - 0.055, 0, 1)), 1.0)
    b = strap(k, (0.169, 0.094, 0.112), (0, -0.06, 1.0), 0.0100)
    g = np.maximum(g, b)
    st = np.minimum(np.where(r.y < 0.06, 0.0070 - abs(r.x - 0.172), -1.0), 0.114 - r.z)
    g = np.maximum(g, st)
    k.part(k.sheet(g), 0, edge=g, lining=0.0010)
    k.part(k.sole(), 1)
    k.part(k.heel(), 1)
    m = k.empty()
    p, n = r.meet((0.169, 0.094, 0.112), (0, -0.06, 1.0), 1.3, 0.0030)
    k.buckle(m, p, n, np.array([0, 1.0, 0.1]), 0.0066, 0.0064, 0.0011)
    k.part(m, 3, share=0.35)


@model('buckled_platform', 'Platform lace-up boots with buckles', 'round_toe', platform=0.040)
def buckled_platform(k):
    laced_high(k, 0.0040, dict(top=(0.022, 0.027), center=(0.0080, 0.0088), bottom=(0.0060, 0.0066), waist=0.34))
    bottom = k.r
    k.r = r = room('round_toe', True)
    m = k.empty()
    GRAVITY = -1.0
    for p, n, b in (
        ((0.166, 0.092, 0.165), (0, -0.05, 1.0), 0.016),
        ((0.139, 0.105, 0.490), (0, -0.04, 1.0), 0.017),
        ((0.112, 0.09, 0.685), (0, 0.03, 1.0), 0.018),
    ):
        GRAVITY = np.maximum(GRAVITY, np.minimum(k.strap_plane(p, n, b), front_slit(k, 0.0180, 0.145)))
        q, w = r.meet(p, n, 1.15, 0.0072)
        k.buckle(m, q, w, np.cross(w, n), 0.0115, 0.0115, 0.0020)
    k.part(k.sheet(GRAVITY, 0.0020, 0.0062), 0, edge=GRAVITY, share=0.3)
    k.part(m, 3, share=0.6)
    k.r = bottom


@model('snake', 'Snake skin boots', 'pointed')
def snake(k):
    fa = lambda k: folds(
        k, 0.0013, on(k.r.z, 0.05, 0.10) * on(k.r.z, 0.24, 0.16) + on(k.r.z, 0.42, 0.48) * on(k.r.z, 0.58, 0.54), 0.030
    )
    foot_part(k, fa)
    shaft(k, 0.715, fold=fa, slant=0.22)
    k.part(k.sole(), 1)
    k.part(k.heel(), 1)


@model('snake_platform', 'Snake skin with platform', 'round_toe', platform=0.062)
def snake_platform(k):
    fa = lambda k: folds(
        k, 0.0013, on(k.r.z, 0.05, 0.10) * on(k.r.z, 0.24, 0.16) + on(k.r.z, 0.43, 0.49) * on(k.r.z, 0.60, 0.55), 0.028
    )
    foot_part(k, fa)
    shaft(k, 0.725, fold=fa, slant=0.0)
    k.part(k.sole(edge=0.0040, slant=0.02), 1, rigid=True)
    k.part(k.heel(top=(0.021, 0.026), center=(0.0074, 0.0084), bottom=(0.0076, 0.0086), waist=0.34), 1)
    bottom = k.r
    k.r = h = room('round_toe', True)
    a, b = (h.lying(np.array([q]))[0][0] for q in ((0.112, 0.03, 0.672), (0.110, 0.03, 0.712)))
    m, c = k.empty(), k.empty()
    k.lacing(np.linspace(a, b, 3), lambda s: 0.0095, m, c, 0.0013, height=0.0052, center=np.pi)
    k.part(m, 3, share=0.4)
    k.part(c, 2, share=0.4)
    k.r = bottom


HIGH_HEEL = dict(top=(0.022, 0.027), center=(0.0076, 0.0086), bottom=(0.0078, 0.0088), waist=0.34)


@model('leo_laced', 'Patent boots, laced at the front, high platform', 'round_toe', platform=0.075)
def leo_laced(k):
    laced_high(k, 0.0040, HIGH_HEEL, 0)


@model('leo_platform', 'Patent boots, ruched, platform', 'round_toe', platform=0.055)
def leo_platform(k):
    fa = lambda k: folds(
        k,
        0.0034,
        on(k.r.z, 0.045, 0.09)
        * (0.30 + 0.70 * np.maximum(on(k.r.z, 0.24, 0.15), on(k.r.z, 0.40, 0.47) * on(k.r.z, 0.64, 0.57))),
        0.027,
    )
    foot_part(k, fa)
    shaft(k, 0.725, fold=fa, slant=0.05)
    k.part(k.sole(edge=0.0040, slant=0.02), 0, rigid=True)
    k.part(k.heel(**HIGH_HEEL), 1)


def laced_shaft(k, top, zone_sole=1, platform_edge=0.0038, width_=0.0105, to=0.345, n=10, heel=HIGH_HEEL, slant=0.08):
    """Ankle boot laced at the front with a tongue behind it; basis of the models with straps"""
    r = k.r
    g = boot(k, top, slant)
    s = np.minimum(g, front_slit(k, width_, 0.150))
    tongue = np.minimum(boot(k, top + 0.012, slant), 0.017 - front_slit(k, 0.0, 0.140))
    V, L, F = r.field_lying()
    seam = np.minimum(
        abs(V - 0.128 - 0.5 * np.clip(-F, 0, 1) - 0.3 * abs(L)), abs(r.y - r.y0 - 0.040 - 0.20 * np.clip(r.z, -0.05, 1))
    )
    f = folds(k, 0.0012, on(r.z, 0.02, 0.07) * on(r.z, 0.14, 0.10), 0.022)
    k.part(k.sheet(s, 0.0010, 0.0036 + f + 0.0010 * on(s, 0.008, 0.004)), 0, edge=s, seam=seam, lining=0.0018)
    k.part(k.sheet(tongue, -0.002, 0.0016), 0, edge=tongue)
    k.part(k.sole(edge=platform_edge, slant=0.03), zone_sole, rigid=zone_sole == 0)
    k.part(k.heel(**heel), 1)
    m, c = k.empty(), k.empty()
    k.lacing(np.linspace(0.158, to, n), lambda s: width_ + 0.0045, m, c, 0.0013, height=0.0044)
    k.part(m, 3, share=0.35)
    k.part(c, 2, share=0.35)


def add_straps(k, items, zone=2, height=0.0080, size_factor=(0.0095, 0.0100, 0.0016), wo=None):
    """Straps (point, normal, width, angle of the buckle) over the shaft, each with a buckle"""
    m = k.empty()
    GRAVITY = -1.0
    for p, n, b, w in items:
        q = k.strap_plane(p, n, b)
        GRAVITY = np.maximum(GRAVITY, q if wo is None else np.minimum(q, wo))
        a, u = k.r.meet(p, n, w, height)
        k.buckle(m, a, u, np.cross(u, n), *size_factor)
    k.part(k.sheet(GRAVITY, 0.0040, 0.0074), zone, edge=GRAVITY, share=0.3)
    k.part(m, 3, share=0.6)


@model('double_strap', 'Platform ankle boot with double strap', 'round_toe', platform=0.068)
def double_strap(k):
    laced_shaft(k, 0.205, 0, to=0.345, n=9)
    add_straps(
        k,
        [
            ((0.167, 0.092, 0.150), (0, -0.10, 1.0), 0.0145, 1.25),
            ((0.165, 0.092, 0.176), (0, -0.04, 1.0), 0.0145, 1.25),
        ],
    )


@model('block_heel', 'Platform ankle boot with block heel', 'round_toe', platform=0.034)
def block_heel(k):
    laced_shaft(
        k,
        0.205,
        0,
        to=0.335,
        n=8,
        heel=dict(top=(0.0225, 0.0270), center=(0.0165, 0.0185), bottom=(0.0195, 0.0215), waist=0.55, squareness=3.2),
    )
    add_straps(
        k,
        [((0.164, 0.092, 0.180), (0, -0.03, 1.0), 0.0170, 1.15)],
        0,
        size_factor=(0.0125, 0.0125, 0.0021),
        wo=front_slit(k, 0.0190, 0.15),
    )


@model('peep_strap', 'Peep-toe lace-up bootie with strap', 'peep')
def peep_strap(k):
    r = k.r
    g = boot(k, 0.200, 0.08, is_open=0.166)
    s = np.minimum(g, np.where(r.hs < 0.004, 1.0, front_slit(k, 0.0105, 0.112)))
    V, L, F = r.field_lying()
    seam = np.minimum(abs(s - 0.014), abs(r.y - r.y0 - 0.036 - 0.16 * np.clip(r.z - 0.02, 0, 1)))
    k.part(k.sheet(s, 0.0004, 0.0030), 0, edge=s, seam=seam, lining=0.0010)
    k.part(k.sole(edge=0.0026), 1)
    k.part(k.heel(center=(0.0068, 0.0080), bottom=(0.0062, 0.0070)), 1)
    m, c = k.empty(), k.empty()
    k.lacing(np.linspace(0.124, 0.345, 10), lambda s: 0.0145, m, c, 0.0012, height=0.0036)
    k.part(m, 3, share=0.35)
    k.part(c, 2, share=0.35)
    add_straps(
        k,
        [((0.168, 0.092, 0.140), (0, -0.10, 1.0), 0.0135, 1.2)],
        0,
        height=0.0076,
        size_factor=(0.0088, 0.0088, 0.0014),
    )


@model('peep_smooth', 'Peep-toe ankle boot with zipper', 'peep')
def peep_smooth(k):
    r = k.r
    g = boot(k, 0.185, 0.06, is_open=0.166)
    V, L, F = r.field_lying()
    f = folds(k, 0.0006, on(r.z, 0.015, 0.06) * on(r.z, 0.14, 0.10), 0.024)
    k.part(
        k.sheet(g, 0.0004, 0.0030 + f),
        0,
        edge=g,
        seam=abs(r.y - r.y0 - 0.052 - 0.10 * np.clip(r.z, 0, 1)),
        lining=0.0010,
    )
    k.part(k.sole(edge=0.0022), 1)
    k.part(k.heel(center=(0.0060, 0.0070), bottom=(0.0048, 0.0054)), 1)
    inside = np.where(r.x < 0.168, 1.0, -1.0)
    zip_ = np.minimum.reduce(np.broadcast_arrays(0.0022 - abs(r.y - 0.098), r.z - 0.050, 0.172 - r.z, inside))
    k.part(k.sheet(zip_, 0.0024, 0.0042), 3, share=0.4)


@model('cross_strap', 'Platform ankle boot with crossed straps', 'pointed', platform=0.036)
def cross_strap(k):
    r = k.r
    g = boot(k, 0.185, 0.05)
    f = folds(k, 0.0010, on(r.z, 0.015, 0.06) * on(r.z, 0.14, 0.10), 0.022)
    k.part(k.sheet(g, -0.004, 0.0032 + f), 0, edge=g, seam=abs(r.y - r.y0 - 0.046 - 0.16 * np.clip(r.z, -0.05, 1)))
    s = k.sole(edge=0.0034)
    ribs = 0.0011 * np.cos(2 * np.pi * (r.z - r.ground) / 0.0095) * on(r.ground - 0.001 - r.z, 0.0, 0.003)
    k.part(s + ribs, 1, rigid=True)
    k.part(k.heel(**HIGH_HEEL), 1)
    add_straps(
        k,
        [
            ((0.168, 0.096, 0.118), (0.05, -0.62, 1.0), 0.0135, 1.25),
            ((0.168, 0.096, 0.124), (-0.05, 0.46, 1.0), 0.0135, 0.95),
        ],
        2,
        height=0.0078,
        size_factor=(0.0090, 0.0090, 0.0015),
    )
