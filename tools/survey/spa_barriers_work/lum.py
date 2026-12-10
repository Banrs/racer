"""lum.py side e0 e1 s0 s1 step [flight] [--h]: luminance profile table (and optionally heights x100)"""
import sys
import numpy as np
X = np.load(__import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + '/spa/strips.npz')
s, e = X['s'], X['e']
a = [x for x in sys.argv[1:] if not x.startswith('--')]
side, e0, e1, s0, s1, step = a[0], *map(float, a[1:6])
f = a[6] if len(a) > 6 else '2024'
c = np.flatnonzero((e >= e0 - 1e-6) & (e <= e1 + 1e-6))
print('e     ' + ''.join(f'{v:4.0f}' if v == int(v) else '   .' for v in e[c]))
for st in np.arange(s0, s1 + 1e-9, step):
    i = int(np.argmin(abs(s - st)))
    if '--h' in sys.argv:
        V = (X[f's21{side}'][i, c] - X[f't21{side}'][i, c]) * 100
    else:
        V = X[f'{f}{side}'][i, c].astype(float).mean(-1)
    print(f'{st:6.1f}' + ''.join(f'{int(np.nan_to_num(v)):4d}' for v in V))
