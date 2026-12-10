"""peaks.py side s0 s1 step e0 e1 [thr] [--dark flight]: local maxima of height (or local minima of luminance) per station"""
import sys
import numpy as np
X = np.load(__import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + '/spa/strips.npz')
s, e = X['s'], X['e']
a = [x for x in sys.argv[1:] if not x.startswith('--')]
side = a[0]; s0, s1, step, e0, e1 = map(float, a[1:6]); thr = float(a[6]) if len(a) > 6 else 0.3
c = np.flatnonzero((e >= e0) & (e <= e1))
dark = '--dark' in sys.argv
f = sys.argv[sys.argv.index('--dark') + 1] if dark else None
for st in np.arange(s0, s1 + 1e-9, step):
    i = int(np.argmin(abs(s - st)))
    if dark:
        v = -X[f'{f}{side}'][i, c].astype(float).mean(-1)
        v = np.convolve(np.pad(v, 1, mode='edge'), [0.25, .5, .25], 'valid')
        pk = [k for k in range(1, len(v) - 1) if v[k] >= v[k - 1] and v[k] > v[k + 1] and v[k] - min(v[max(0, k - 4):k + 5]) > thr]
        print(f'{st:7.1f} ' + ' '.join(f'{e[c[k]]:.2f}({-v[k]:.0f})' for k in pk))
    else:
        v = X[f's21{side}'][i, c] - X[f't21{side}'][i, c]
        pk = [k for k in range(1, len(v) - 1) if v[k] >= v[k - 1] and v[k] > v[k + 1] and v[k] > thr]
        print(f'{st:7.1f} ' + ' '.join(f'{e[c[k]]:.2f}({v[k]:.2f})' for k in pk))
