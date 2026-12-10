"""rail.py side flight dl lo hi step s,e s,e ...: scan outward from (guide - lo) for the first pixel brighter than the
median of the first 4 px + dl (a sunlit rail/wall top after grass/run-off); window ends at guide + hi"""
import sys
import numpy as np
X = np.load(__import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + '/spa/strips.npz')
s, e = X['s'], X['e']
a = sys.argv[1:]
side, f, dl, lo, hi, step = a[0], a[1], float(a[2]), float(a[3]), float(a[4]), float(a[5])
G = np.array([[float(x) for x in p.split(',')] for p in a[6:]])
out = []
for st in np.arange(G[0, 0], G[-1, 0] + 1e-9, step):
    g = np.interp(st, G[:, 0], G[:, 1])
    c = np.flatnonzero((e >= g - lo - 1e-6) & (e <= g + hi + 1e-6))
    L = X[f'{f}{side}'][int(round(st * 2))][c].astype(float).mean(-1)
    base = np.median(L[:4])
    k = np.flatnonzero(L[2:] > base + dl)
    r = None if not len(k) else e[c[k[0] + 2]] - 0.125
    out.append(f'{st:g}:{"-" if r is None else round(float(r), 2)}')
print(' '.join(out))
