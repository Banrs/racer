"""grassend.py side s0 s1 step e0 e1 [flight]: e where a grass run (G-R>8) ends, scanning outward from the first grass px after e0"""
import sys
import numpy as np
X = np.load(__import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + '/spa/strips.npz')
s, e = X['s'], X['e']
side = sys.argv[1]; s0, s1, step, e0, e1 = map(float, sys.argv[2:7]); f = sys.argv[7] if len(sys.argv) > 7 else '2024'
c = np.flatnonzero((e >= e0) & (e <= e1))
out = []
for st in np.arange(s0, s1 + 1e-9, step):
    A = X[f'{f}{side}'][int(round(st * 2))][c].astype(int)
    m = (A[:, 1] - A[:, 0]) > (8 if f == '2024' else 4)
    k = np.flatnonzero(m)
    r = None
    if len(k):
        j = k[0]
        while j + 2 < len(m) and (m[j + 1] or m[j + 2]): j += 1
        r = e[c[j]] + 0.125
    out.append(f'{st:g}:{r}')
print(' '.join(out))
