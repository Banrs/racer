"""sat.py side e0 e1 s0 s1 step [flight]: saturation (max-min) profile, to find coloured tyre faces"""
import sys
import numpy as np
X = np.load(__import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + '/spa/strips.npz')
s, e = X['s'], X['e']
side, e0, e1, s0, s1, step = sys.argv[1], *map(float, sys.argv[2:7])
f = sys.argv[7] if len(sys.argv) > 7 else '2024'
c = np.flatnonzero((e >= e0) & (e <= e1))
print('e     ' + ''.join(f'{v:4.0f}' if v == int(v) else '   .' for v in e[c]))
for st in np.arange(s0, s1 + 1e-9, step):
    i = int(np.argmin(abs(s - st)))
    A = X[f'{f}{side}'][i, c].astype(int)
    S = A.max(-1) - A.min(-1)
    print(f'{st:6.1f}' + ''.join(f'{v:4d}' for v in S))
