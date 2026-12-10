"""trace.py side s0 s1 step mode ea eb [flight] : per-station edge position inside [ea, eb] (ea/eb may be 'a:b' pairs
interpolated linearly over s0..s1). modes: sat (half-rise of saturation), drop (half-drop of luminance from inner),
rise (half-rise of luminance), dmin (darkest), bmax (brightest), h=X (first height >= X m)"""
import sys
import numpy as np
X = np.load(__import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + '/spa/strips.npz')
s, e = X['s'], X['e']
a = sys.argv[1:]
side, s0, s1, step, mode = a[0], float(a[1]), float(a[2]), float(a[3]), a[4]
def rng(v):
    p = [float(x) for x in v.split(':')]
    return p if len(p) == 2 else [p[0], p[0]]
EA, EB = rng(a[5]), rng(a[6])
f = a[7] if len(a) > 7 else '2024'
res = []
for st in np.arange(s0, s1 + 1e-9, step):
    u = 0 if s1 == s0 else (st - s0) / (s1 - s0)
    ea = EA[0] + (EA[1] - EA[0]) * u; eb = EB[0] + (EB[1] - EB[0]) * u
    i = int(np.argmin(abs(s - st)))
    c = np.flatnonzero((e >= ea - 1e-6) & (e <= eb + 1e-6))
    A = X[f'{f}{side}'][i, c].astype(float)
    if mode == 'sat': v = A.max(-1) - A.min(-1)
    elif mode.startswith('h='): v = X[f's21{side}'][i, c] - X[f't21{side}'][i, c]
    else: v = A.mean(-1)
    v = np.convolve(np.pad(v, 1, mode='edge'), [0.25, 0.5, 0.25], 'valid')
    ee = e[c]
    r = None
    if mode in ('sat', 'rise'):
        lo = np.median(v[:3]); hi = v.max(); thr = (lo + hi) / 2
        k = np.flatnonzero(v >= thr)
        if len(k): k = k[0]; r = ee[k - 1] + (thr - v[k - 1]) / (v[k] - v[k - 1]) * 0.25 if k > 0 else ee[0]
    elif mode == 'drop':
        hi = np.median(v[:3]); lo = v.min(); thr = (lo + hi) / 2
        k = np.flatnonzero(v <= thr)
        if len(k): k = k[0]; r = ee[k - 1] + (v[k - 1] - thr) / (v[k - 1] - v[k]) * 0.25 if k > 0 else ee[0]
    elif mode == 'dmin': r = ee[np.argmin(v)]
    elif mode == 'dkrise':
        k0 = int(np.argmin(v)); hi = v[k0:].max(); thr = (v[k0] + hi) / 2
        k = k0 + np.flatnonzero(v[k0:] >= thr)[0]
        r = ee[k - 1] + (thr - v[k - 1]) / (v[k] - v[k - 1]) * 0.25
    elif mode == 'bmax': r = ee[np.argmax(v)]
    elif mode == 'tyre':
        R, G, B = A[:, 0], A[:, 1], A[:, 2]
        m = (R - B > 70) & (R >= G - 10)
        k = np.flatnonzero(m[:-1] & m[1:])
        if len(k): r = ee[k[0]] - 0.125
    elif mode.startswith('h='):
        k = np.flatnonzero(v >= float(mode[2:]))
        if len(k): r = ee[k[0]]
    res.append((round(float(st), 1), None if r is None else round(float(r), 2)))
print(' '.join(f'{p}:{q}' for p, q in res))
