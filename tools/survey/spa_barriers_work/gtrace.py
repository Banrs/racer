"""gtrace.py side mode flight lo hi step  s,e s,e ... : run trace.py logic with a window [g-lo, g+hi] around a guide polyline"""
import sys, subprocess
import numpy as np
a = sys.argv[1:]
side, mode, f, lo, hi, step = a[0], a[1], a[2], float(a[3]), float(a[4]), float(a[5])
G = np.array([[float(x) for x in p.split(',')] for p in a[6:]])
sys.argv = ['x']
X = np.load(__import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + '/spa/strips.npz')
s, e = X['s'], X['e']
out = []
for st in np.arange(G[0, 0], G[-1, 0] + 1e-9, step):
    g = np.interp(st, G[:, 0], G[:, 1]); ea, eb = g - lo, g + hi
    i = int(np.argmin(abs(s - st)))
    c = np.flatnonzero((e >= ea - 1e-6) & (e <= eb + 1e-6))
    A = X[f'{f}{side}'][i, c].astype(float)
    ee = e[c]
    if mode == 'sat': v = A.max(-1) - A.min(-1)
    elif mode.startswith('h'): v = X[f's21{side}'][i, c] - X[f't21{side}'][i, c]
    else: v = A.mean(-1)
    v = np.convolve(np.pad(v, 1, mode='edge'), [0.25, 0.5, 0.25], 'valid')
    r = None
    try:
        if mode in ('sat', 'rise'):
            l0 = np.median(v[:3]); h0 = v.max(); thr = (l0 + h0) / 2
            k = np.flatnonzero(v >= thr)[0]; r = ee[k - 1] + (thr - v[k - 1]) / (v[k] - v[k - 1]) * 0.25 if k > 0 else ee[0]
        elif mode == 'drop':
            h0 = np.median(v[:3]); l0 = v.min(); thr = (l0 + h0) / 2
            k = np.flatnonzero(v <= thr)[0]; r = ee[k - 1] + (v[k - 1] - thr) / (v[k - 1] - v[k]) * 0.25 if k > 0 else ee[0]
        elif mode == 'dmin': r = ee[np.argmin(v)]
        elif mode == 'bmax': r = ee[np.argmax(v)]
        elif mode == 'hmax': r = ee[np.argmax(v)]
        elif mode == 'dkrise':
            k0 = int(np.argmin(v)); h0 = v[k0:].max(); thr = (v[k0] + h0) / 2
            k = k0 + np.flatnonzero(v[k0:] >= thr)[0]; r = ee[k - 1] + (thr - v[k - 1]) / (v[k] - v[k - 1]) * 0.25
        elif mode == 'tyre':
            R, Gc, B = A[:, 0], A[:, 1], A[:, 2]; m = (R - B > 60) & (R >= Gc - 10)
            k = np.flatnonzero(m[:-1] & m[1:])[0]; r = ee[k] - 0.125
    except Exception:
        r = None
    out.append(f'{st:g}:{"-" if r is None else round(float(r), 2)}')
print(' '.join(out))
