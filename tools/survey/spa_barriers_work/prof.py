"""prof.py side e0 e1 s1 s2 ... : print height & luminance (2024, 2026) profile across e for given stations"""
import sys
import numpy as np
X = np.load(__import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + '/spa/strips.npz')
s, e = X['s'], X['e']
side, e0, e1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
c = np.flatnonzero((e >= e0) & (e <= e1))
print('e    ' + ' '.join(f'{v:5.2f}' for v in e[c]))
for st in map(float, sys.argv[4:]):
    i = int(np.argmin(abs(s - st)))
    h = X[f's21{side}'][i, c] - X[f't21{side}'][i, c]
    print(f'{st:6.1f} h ' + ' '.join(f'{v:5.2f}' for v in h))
    for f in ('2024', '2026'):
        L = X[f'{f}{side}'][i, c].astype(float).mean(-1)
        print(f'    {f} ' + ' '.join(f'{v:5.0f}' for v in L))
