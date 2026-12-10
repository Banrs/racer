"""w2se.py plan_png side s0 s1 step x,y x,y ... : pixel polyline in a plan image -> (s, e) along that side's normals"""
import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import numpy as np
from common import DATA
from spa_strips import row_frames
a = sys.argv[1:]
g = json.load(open(a[0][:-4] + '.geo.json'))
side = a[1]; s0, s1, step = float(a[2]), float(a[3]), float(a[4])
px = np.array([[float(v) for v in q.split(',')] for q in a[5:]])
W = np.column_stack([g['x0'] + px[:, 0] * g['mpp'], g['y1'] - px[:, 1] * g['mpp']])
P = np.load(DATA / 'spa' / 'planform.npz')
s, cc, nn, wl, wr = row_frames(P['centre'], P['wl'], P['wr'], 0.5)
n = len(s)
sg = 1 if side == 'L' else -1
w = wl if side == 'L' else wr
out = []
for st in np.arange(s0, s1 + 1e-9, step):
    i = int(round(st / 0.5)) % n
    o = cc[i] + sg * nn[i] * w[i]; d = sg * nn[i]
    best = None
    for k in range(len(W) - 1):
        A, B = W[k], W[k + 1]
        M = np.array([d, A - B]).T
        if abs(np.linalg.det(M)) < 1e-9: continue
        t, u = np.linalg.solve(M, A - o)
        if 0 <= u <= 1 and t > -2:
            if best is None or t < best: best = t
    out.append((round(float(st), 1), None if best is None else round(float(best), 2)))
print(out)
