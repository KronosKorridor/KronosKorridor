"""Cuts and mixes the recordings from sources/sounds (origin: LICENSES.md) -> data/breath_*.ogg, data/sfx_*.ogg, data/voice_*.ogg. Needs ffmpeg."""

import glob, os, subprocess
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
Q, Z, SR = ROOT + '/sources/sounds/', ROOT + '/data/', 32000
R = np.random.default_rng(5)


def load(name, filt='anull', speed=1.0):
    b = subprocess.run(
        [
            'ffmpeg',
            '-v',
            'error',
            '-i',
            Q + name,
            '-af',
            f'aresample={SR},asetrate={int(SR * speed)},aresample={SR},{filt}',
            '-ac',
            '1',
            '-f',
            'f32le',
            '-',
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(b, '<f4').copy()


def save(name, a):
    subprocess.run(
        [
            'ffmpeg',
            '-v',
            'error',
            '-y',
            '-f',
            'f32le',
            '-ar',
            str(SR),
            '-ac',
            '1',
            '-i',
            '-',
            '-map_metadata',
            '-1',
            '-c:a',
            'libvorbis',
            '-q:a',
            '5',
            f'{Z}{name}.ogg',
        ],
        input=a.astype('<f4').tobytes(),
        check=True,
    )
    print(
        name,
        round(len(a) / SR, 2),
        's peak',
        round(float(abs(a).max()), 2),
        'RMS',
        round(float(np.sqrt((a * a).mean())), 3),
    )


def blend(a, on=0.02, off=0.05):
    n, m = int(on * SR), int(off * SR)
    a = a.copy()
    a[:n] *= np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    a[-m:] *= np.cos(np.linspace(0, np.pi / 2, m)) ** 2
    return a


def room(a, share=0.10, duration=0.55):
    """Short reverb of a corridor: a few wall reflections and a dark tail"""
    n = int(duration * SR)
    x = np.arange(n) / SR
    k = np.convolve(np.random.default_rng(1).normal(size=n), np.hanning(12) / 6, 'same') * np.exp(-x * 9) * (x > 0.012)
    for t, g in ((0.011, 5), (0.019, 4), (0.031, 3)):
        k[int(t * SR)] += g
    k *= share / np.sqrt((k * k).sum())
    l = len(a) + n
    h = np.fft.irfft(np.fft.rfft(a, l) * np.fft.rfft(k, l), l)
    h[: len(a)] += a
    return blend(h, 0.001, 0.12)


def mixdown(*parts):
    a = np.zeros(max(int(t * SR) + len(x) for x, _, t in parts))
    for x, volume, t in parts:
        a[int(t * SR) : int(t * SR) + len(x)] += x / max(abs(x).max(), 1e-6) * volume
    return a


def level(a, rms, tip=0.9):
    e = np.sqrt(np.convolve(a * a, np.ones(1600) / 1600, 'same')).max()
    a = a * rms / e
    return np.tanh(a / tip) * tip


def valley(a, t, um=0.09):
    """quietest spot near t: that is where two breaths are cut apart"""
    e = np.convolve(a * a, np.ones(640) / 640, 'same')
    i, j = max(0, int((t - um) * SR)), min(len(a), int((t + um) * SR))
    return i + int(e[i:j].argmin())


# Breath: always whole breaths (in and out) from one take, so the transition stays real
for f in glob.glob(Z + 'breath_*.ogg') + glob.glob(Z + 'sound_*.ogg') + glob.glob(Z + 'voice_*.ogg'):
    os.remove(f)
INSIDE = 'highpass=f=160,afftdn=nr=14:nf=-42,lowpass=f=9500'
for kind, name, cuts in (
    ('calm', '2-95567-A-23.wav', (0.04, 1.29, 2.46, 3.65)),
    ('heavy', '3-108160-A-23.wav', (0.55, 1.64, 3.01, 3.99, 4.99)),
    ('heavy', '724211.mp3', (35.85, 36.98, 38.09)),
    ('medium', '724211.mp3', (17.13, 18.20, 19.75, 21.75)),
):
    a = load(name, INSIDE)
    s = [valley(a, t, 0.06) for t in cuts]
    for i, (p, q) in enumerate(zip(s, s[1:]), 1 + len(glob.glob(Z + f'breath_{kind}*.ogg'))):
        save(f'breath_{kind}{i}', room(blend(level(a[p:q], 0.16), 0.03, 0.06), 0.05))
for i, f in enumerate(sorted(glob.glob(Q + 'R3W*.ogg')), 4):
    save(f'breath_medium{i}', room(blend(level(load(os.path.basename(f), INSIDE), 0.16), 0.03, 0.06), 0.05))

# Voice. All of it must sound clearly female: nobody is played slower than recorded, the lower voice is raised a little,
# and only passages whose pitch stays above about 200 Hz are used (measure before you add something new).
# HURT 4.8 - 6.5 s is a spoken announcement ("female fighting ..."): never cut anything from there.
FIRST, SHORT_CALLS, HURT, EXERTION, CALL = (
    '724211.mp3',
    '570114_11058236.mp3',
    '482814_2524442.mp3',
    '536750_1415754.mp3',
    '218908_84709.mp3',
)
CLEAN = 'adeclick,highpass=f=150,afftdn=nr=12:nf=-46,lowpass=f=10000'
RAISED = 1.13  # the first recording is the lowest voice
for kind, parts in dict(
    short=(
        (FIRST, 5.37, 5.72, RAISED),
        (FIRST, 9.02, 9.45, RAISED),
        (FIRST, 54.42, 54.78, 1.18),
        (EXERTION, 0.34, 0.90, 1.0),
        (CALL, 4.84, 5.24, 1.0),
    ),
    effort=(
        (FIRST, 45.60, 46.08, RAISED),
        (FIRST, 52.20, 52.78, 1.20),
        (FIRST, 66.68, 67.25, RAISED),
        (SHORT_CALLS, 4.14, 4.76, 1.0),
        (SHORT_CALLS, 5.58, 6.22, 1.0),
        (SHORT_CALLS, 7.20, 8.02, 1.0),
        (HURT, 6.70, 7.28, 1.0),
    ),
    long=((FIRST, 72.07, 72.88, RAISED), (HURT, 19.10, 19.82, 1.0), (SHORT_CALLS, 7.20, 8.02, 1.03)),
    startle=(
        (FIRST, 8.58, 8.95, RAISED),
        (FIRST, 48.45, 49.08, RAISED),
        (FIRST, 62.98, 63.38, RAISED),
        (FIRST, 45.60, 45.95, 1.18),
    ),
    groan=(
        (HURT, 8.05, 8.78, 1.0),
        (HURT, 15.76, 16.36, 1.0),
        (HURT, 19.10, 19.82, 1.04),
        (SHORT_CALLS, 7.20, 8.02, 1.0),
    ),
    weary=((FIRST, 40.30, 41.85, RAISED), (FIRST, 59.58, 60.50, 1.15), (HURT, 9.45, 10.06, 1.0)),
).items():
    for i, (n, p, q, speed) in enumerate(parts, 1):
        x = load(n, CLEAN, speed)[int(p / speed * SR) : int(q / speed * SR)]
        loud = 0.13 if kind == 'weary' else 0.19
        save(f'voice_{kind}{i}', room(blend(level(x, loud), 0.015, 0.11), 0.08))

# a ball hits the body: a dull soft thud, right after it the wet sticking, and finally the mass settles
wet = [f'small_bash_flesh_{i}.ogg' for i in (1, 2, 3, 4)] + ['small_stabbing_flesh_2.ogg', 'small_stabbing_flesh_6.ogg']
for i, n in enumerate(wet, 1):
    s = load(f'impact_soft_medium_00{i % 5}.ogg', 'lowpass=f=900', 0.9)
    p = load(f'impact_punch_medium_00{(i + 2) % 5}.ogg', 'highpass=f=70,lowpass=f=1500', 0.95)
    w = blend(load(n, 'highpass=f=180,lowpass=f=3400', R.uniform(0.74, 0.86)), 0.002, 0.06)
    g = blend(load('slime_squish_2.ogg', 'highpass=f=150,lowpass=f=2400', R.uniform(0.55, 0.7)), 0.03, 0.15)
    save(
        f'sound_stick{i}',
        room(level(mixdown((s, 0.8, 0), (p, 0.55, 0.002), (w, 0.5, 0.010), (g, 0.17, 0.07)), 0.20), 0.09),
    )
# a ball hits a wall or the floor: just the soft thud, hardly wet
for i in range(1, 5):
    s = load(f'impact_soft_heavy_00{i}.ogg', 'lowpass=f=700', 1.05)
    w = blend(load(wet[i % 4], 'highpass=f=150,lowpass=f=1900', 0.66), 0.002, 0.08)
    save(f'sound_splat{i}', room(level(mixdown((s, 0.8, 0), (w, 0.28, 0.008)), 0.17), 0.2))
# A ball comes off: a sluggish peel; the recording runs backwards towards the snap for this
for i, n in enumerate(('small_bash_flesh_1.ogg', 'small_bash_flesh_2.ogg', 'small_stabbing_flesh_4.ogg'), 1):
    z = blend(load('slime_squish_2.ogg', 'highpass=f=200,lowpass=f=3000', 0.62 + 0.08 * i)[::-1], 0.06, 0.02)
    w = blend(load(n, 'highpass=f=220,lowpass=f=4200', 0.9), 0.002, 0.06)
    save(f'sound_release{i}', room(level(mixdown((z, 0.5, 0), (w, 0.6, len(z) / SR - 0.05)), 0.17), 0.1))
# nozzle: a dull puff of air
for i in range(1, 4):
    n = int(0.26 * SR)
    x = np.arange(n) / SR
    air = (
        np.fft.irfft(np.fft.rfft(R.normal(size=n)) * np.exp(-(((np.fft.rfftfreq(n, 1 / SR) - 420) / 520) ** 2)), n)
        * np.exp(-x * 17)
        * np.clip(x / 0.006, 0, 1)
    )
    save(
        f'sound_shot{i}',
        room(
            level(
                mixdown((load(f'impact_soft_heavy_00{i}.ogg', 'lowpass=f=600', 1.25), 0.8, 0), (air, 0.45, 0.002)), 0.16
            ),
            0.2,
        ),
    )
for i in range(5):
    save(
        f'sound_step{i + 1}',
        room(level(load(f'footstep_concrete_00{i}.ogg', 'highpass=f=60,lowpass=f=6500'), 0.13), 0.1),
    )

for i, speed in enumerate((0.62, 0.68, 0.74), 1):  # shrinking chamber: a very short, heavy steel wall, dull and without any ringing
    steel = load('614063.mp3', 'highpass=f=90,lowpass=f=2200', speed)[: int(0.30 * SR)]
    steel = steel * np.exp(-np.arange(len(steel)) / SR * 14)
    weight = load('381591.mp3', 'lowpass=f=300', 1.15)
    weight = weight[max(0, int(abs(weight).argmax()) - 500) :][: int(0.34 * SR)]
    save(f'sound_wall{i}', room(level(mixdown((blend(steel, 0.001, 0.1), 0.95, 0), (blend(weight, 0.003, 0.12), 0.6, 0)), 0.24), 0.12, 0.3))


# footsteps to match the shoe: single steps from walking recordings, the cleanest and most even ones
def steps(name, filt, count, duration, speed=1.0, start=0.0, to=99.0):
    x = load(name, filt, speed)[int(start * SR) : int(to * SR)]
    h = 160
    e = np.sqrt(np.convolve(x * x, np.ones(2 * h) / (2 * h), 'same'))[::h]
    ground_y = np.percentile(e, 20)
    L = []
    i = 25
    while i < len(e) - int(duration * 200):
        if e[i] > max(ground_y * 5, np.percentile(e, 97) * 0.35) and e[i] > e[i - 6] * 2.2:
            j = i + int(e[i : i + 24].argmax())
            s = max(i - 3, j - 6)  # the thud must come at once, otherwise the sound lags behind the picture
            L.append((s * h, e[j], e[s - 14 : s - 3].mean() / e[j]))
            i = j + int(0.32 * 200)
        else:
            i += 1
    center = np.median([q[1] for q in L])
    L = sorted(L, key=lambda q: q[2] * 4 + abs(np.log(q[1] / center)))[:count]
    print(name, len(L), 'steps')
    return [blend(x[max(0, a - int(0.006 * SR)) : a + int(duration * SR)], 0.003, duration * 0.5) for a, _, _ in L]


HEEL, STONE = '272262_4181170-hq.mp3', '565705_1971023-hq.mp3'
for i, x in enumerate(steps(HEEL, 'highpass=f=420,afftdn=nr=10:nf=-50,treble=g=6:f=2500,lowpass=f=11000', 8, 0.22), 1):
    save(f'sound_heels{i}', room(level(x, 0.11), 0.14))
for i, x in enumerate(
    steps(STONE, 'highpass=f=50,afftdn=nr=10:nf=-50,lowpass=f=5200', 7, 0.34, 0.80), 1
):  # platform: thick sole, deeper and heavier
    s = load(f'impact_soft_medium_00{i % 5}.ogg', 'lowpass=f=420', 0.8)
    save(f'sound_platform{i}', room(level(mixdown((x, 0.8, 0), (s, 0.55, 0.001)), 0.15), 0.14))
for i, x in enumerate(steps('614628_5790048-hq.mp3', 'highpass=f=45,afftdn=nr=12:nf=-50,lowpass=f=1500', 8, 0.22), 1):
    save(f'sound_barefoot{i}', room(level(x, 0.11), 0.10))
for i, x in enumerate(steps('471077_3248005-hq.mp3', 'highpass=f=45,afftdn=nr=12:nf=-50,lowpass=f=2600', 7, 0.26), 1):
    save(f'sound_sock{i}', room(level(x, 0.08), 0.08))
