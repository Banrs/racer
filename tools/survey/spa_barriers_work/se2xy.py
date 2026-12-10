"""se2xy.py side s e : local-frame coordinates of strip point"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import numpy as np
from common import DATA
from spa_strips import row_frames
P = np.load(DATA / 'spa' / 'planform.npz')
s, cc, nn, wl, wr = row_frames(P['centre'], P['wl'], P['wr'], 0.5)
side, st, e = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
i = int(round(st / 0.5)) % len(s)
sg = 1 if side == 'L' else -1; w = wl if side == 'L' else wr
p = cc[i] + sg * nn[i] * (w[i] + e)
t = np.array([nn[i][1], -nn[i][0]])
print(f'{p[0]:.2f} {p[1]:.2f}  heading_az={np.degrees(np.arctan2(t[0], t[1])) % 360:.0f}')
